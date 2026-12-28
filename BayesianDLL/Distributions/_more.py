"""Survival, extreme-value, ordinal probit, circular, and multivariate Student-t distributions."""

import math

import torch

from .._batching import bsum as _bsum
from .._parameters import VariationalParameter
from ._distributions import (
    Distribution, _as_float, _check_exactly_one, _discrete_grad_error, _expand, _in_support,
    _is_integer, _restrict, _sample_shape, _standard_gamma, _uniform, _zero_outside,
)
from ._resolve import resolve
from ._state_space import ContinuousPositive, ContinuousRange, ContinuousReal, ContinuousSimplex, DiscreteRange
from ._transforms import IdentityTransform, LogTransform, LogitTransform, StickBreakingTransform, log_sigmoid

_LOG_2PI = math.log(2 * math.pi)
_LOG_PI = math.log(math.pi)
_EULER_GAMMA = 0.5772156649015329


# ========================= Survival & Extreme-Value =========================
class Weibull(Distribution):
    r"""Weibull distribution on :math:`(0, \infty)`.

    The probability density function parameterized by concentration (shape) :math:`k > 0`
    and scale :math:`\lambda > 0` is:

    .. math::

        f(x \mid k, \lambda) = \frac{k}{\lambda} \left(\frac{x}{\lambda}\right)^{k - 1}
        \exp\!\left(-\left(\frac{x}{\lambda}\right)^k\right) \quad \text{for } x > 0.

    Parameters
    ----------
    concentration : float or torch.Tensor or Parameter
        Shape (concentration) parameter :math:`k > 0`.
    scale : float or torch.Tensor or Parameter
        Scale parameter :math:`\lambda > 0`.
    """

    has_rsample = True

    def __init__(self, concentration, scale):
        super().__init__(LogTransform(border=0, side="larger"), ContinuousPositive(), ContinuousReal())
        self.concentration = concentration
        self.scale = scale
        self.add_dependency(concentration)
        self.add_dependency(scale)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.concentration).shape, resolve(self.scale).shape)

    def _parts(self, x):
        k, lam = _as_float(self.concentration, self.scale)
        log_u = torch.log(x) - torch.log(lam)
        u_k = torch.exp(k * log_u)
        return k, lam, log_u, u_k

    def log_pdf(self, x):
        k, lam, log_u, u_k = self._parts(x)
        return torch.log(k) - torch.log(lam) + (k - 1) * log_u - u_k

    def log_pdf_grad(self, x):
        k, _, _, u_k = self._parts(x)
        return (k - 1 - k * u_k) / x

    def log_pdf_param_grads(self, x):
        k, lam, log_u, u_k = self._parts(x)
        grad_k = 1 / k + (1 - u_k) * log_u
        grad_lam = k * (u_k - 1) / lam
        return {
            self.resolve_name("concentration", self.concentration): grad_k,
            self.resolve_name("scale", self.scale): grad_lam,
        }

    def _log_prob_unconstrained(self, x_unconstrained):
        k, lam = _as_float(self.concentration, self.scale)
        log_u = x_unconstrained - torch.log(lam)
        return _bsum(torch.log(k) + k * log_u - torch.exp(k * log_u))

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        k, lam = _as_float(self.concentration, self.scale)
        u_k = torch.exp(k * (x_unconstrained - torch.log(lam)))
        return k * (1 - u_k)

    def log_pdf_and_grad(self, x):
        k, lam, log_u, u_k = self._parts(x)
        lp = torch.log(k) - torch.log(lam) + (k - 1) * log_u - u_k
        return lp, (k - 1 - k * u_k) / x

    def log_pdf_and_param_grads(self, x):
        k, lam, log_u, u_k = self._parts(x)
        lp = torch.log(k) - torch.log(lam) + (k - 1) * log_u - u_k
        grads = {
            self.resolve_name("concentration", self.concentration): 1 / k + (1 - u_k) * log_u,
            self.resolve_name("scale", self.scale): k * (u_k - 1) / lam,
        }
        return lp, grads

    def _log_prob_and_grad_unconstrained(self, x_unconstrained):
        k, lam = _as_float(self.concentration, self.scale)
        log_u = x_unconstrained - torch.log(lam)
        u_k = torch.exp(k * log_u)
        return _bsum(torch.log(k) + k * log_u - u_k), k * (1 - u_k)

    def cdf(self, x):
        _, _, _, u_k = self._parts(x)
        return -torch.expm1(-u_k)

    def sf(self, x):
        _, _, _, u_k = self._parts(x)
        return torch.exp(-u_k)

    def log_cdf(self, x):
        _, _, _, u_k = self._parts(x)
        return torch.where(u_k < math.log(2.0), torch.log(-torch.expm1(-u_k)), torch.log1p(-torch.exp(-u_k)))

    def log_sf(self, x):
        _, _, _, u_k = self._parts(x)
        return -u_k

    def icdf(self, u):
        k, lam = _as_float(self.concentration, self.scale)
        return lam * (-torch.log1p(-u)) ** (1 / k)

    def cdf_param_grads(self, x):
        k, lam, log_u, u_k = self._parts(x)
        s = torch.exp(-u_k)
        return {
            self.resolve_name("concentration", self.concentration): s * u_k * log_u,
            self.resolve_name("scale", self.scale): -s * k * u_k / lam,
        }

    def mean(self):
        k, lam = _as_float(self.concentration, self.scale)
        return _expand(lam * torch.exp(torch.lgamma(1 + 1 / k)), self.batch_shape)

    def variance(self):
        k, lam = _as_float(self.concentration, self.scale)
        m1_sq = torch.exp(2 * torch.lgamma(1 + 1 / k))
        m2 = torch.exp(torch.lgamma(1 + 2 / k))
        return _expand(lam ** 2 * (m2 - m1_sq), self.batch_shape)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        k, lam = _as_float(self.concentration, self.scale)
        u = _uniform(_sample_shape(n_samples, self.batch_shape), lam.dtype, lam.device)
        log_e = torch.log(-torch.log(u))
        unit = torch.exp(log_e / k)
        samples = lam * unit
        if _reparametrization_trick_grad:
            return samples, {
                self.resolve_name("concentration", self.concentration): -samples * log_e / (k ** 2),
                self.resolve_name("scale", self.scale): unit,
            }
        return samples


class LogLogistic(Distribution):
    r"""Log-logistic (Fisk) distribution on :math:`(0, \infty)`.

    If :math:`\log X \sim \mathrm{Logistic}(\log \alpha, 1/\beta)`, then :math:`X`
    has probability density function:

    .. math::

        f(x \mid \alpha, \beta) = \frac{(\beta / \alpha)(x / \alpha)^{\beta - 1}}
        {\left(1 + (x / \alpha)^\beta\right)^2} \quad \text{for } x > 0.

    Parameters
    ----------
    scale : float or torch.Tensor or Parameter
        Scale parameter (median) :math:`\alpha > 0`.
    shape : float or torch.Tensor or Parameter
        Shape parameter :math:`\beta > 0`.
    """

    has_rsample = True

    def __init__(self, scale, shape):
        super().__init__(LogTransform(border=0, side="larger"), ContinuousPositive(), ContinuousReal())
        self.scale = scale
        self.shape = shape
        self.add_dependency(scale)
        self.add_dependency(shape)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.scale).shape, resolve(self.shape).shape)

    def _parts(self, x):
        alpha, beta = _as_float(self.scale, self.shape)
        z = torch.log(x) - torch.log(alpha)
        w = beta * z
        return alpha, beta, z, w

    def log_pdf(self, x):
        _, beta, _, w = self._parts(x)
        return torch.log(beta) - torch.log(x) + log_sigmoid(w) + log_sigmoid(-w)

    def log_pdf_grad(self, x):
        _, beta, _, w = self._parts(x)
        s = torch.sigmoid(w)
        return (beta * (1 - 2 * s) - 1) / x

    def log_pdf_param_grads(self, x):
        alpha, beta, z, w = self._parts(x)
        s = torch.sigmoid(w)
        return {
            self.resolve_name("scale", self.scale): beta * (2 * s - 1) / alpha,
            self.resolve_name("shape", self.shape): 1 / beta + (1 - 2 * s) * z,
        }

    def _log_prob_unconstrained(self, x_unconstrained):
        alpha, beta = _as_float(self.scale, self.shape)
        w = beta * (x_unconstrained - torch.log(alpha))
        return _bsum(torch.log(beta) + log_sigmoid(w) + log_sigmoid(-w))

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        alpha, beta = _as_float(self.scale, self.shape)
        w = beta * (x_unconstrained - torch.log(alpha))
        return beta * (1 - 2 * torch.sigmoid(w))

    def cdf(self, x):
        _, _, _, w = self._parts(x)
        return torch.sigmoid(w)

    def sf(self, x):
        _, _, _, w = self._parts(x)
        return torch.sigmoid(-w)

    def log_cdf(self, x):
        _, _, _, w = self._parts(x)
        return log_sigmoid(w)

    def log_sf(self, x):
        _, _, _, w = self._parts(x)
        return log_sigmoid(-w)

    def icdf(self, u):
        alpha, beta = _as_float(self.scale, self.shape)
        return alpha * torch.exp((torch.log(u) - torch.log1p(-u)) / beta)

    def cdf_param_grads(self, x):
        alpha, beta, z, w = self._parts(x)
        ds = torch.sigmoid(w) * torch.sigmoid(-w)
        return {
            self.resolve_name("scale", self.scale): -ds * beta / alpha,
            self.resolve_name("shape", self.shape): ds * z,
        }

    def mean(self):
        """``alpha * (pi / beta) / sin(pi / beta)`` for ``beta > 1``, ``inf`` otherwise."""
        alpha, beta = _as_float(self.scale, self.shape)
        b = math.pi / torch.where(beta > 1, beta, torch.full_like(beta, 2.0))
        finite = alpha * b / torch.sin(b)
        return _expand(torch.where(beta > 1, finite, torch.full_like(finite, math.inf)), self.batch_shape)

    def variance(self):
        """Finite variance for ``beta > 2``, ``inf`` otherwise."""
        alpha, beta = _as_float(self.scale, self.shape)
        b = math.pi / torch.where(beta > 2, beta, torch.full_like(beta, 4.0))
        finite = alpha ** 2 * (2 * b / torch.sin(2 * b) - (b / torch.sin(b)) ** 2)
        return _expand(torch.where(beta > 2, finite, torch.full_like(finite, math.inf)), self.batch_shape)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        alpha, beta = _as_float(self.scale, self.shape)
        eps = torch.finfo(alpha.dtype).eps
        u = _uniform(_sample_shape(n_samples, self.batch_shape), alpha.dtype, alpha.device).clamp(max=1 - eps)
        logit = torch.log(u) - torch.log1p(-u)
        unit = torch.exp(logit / beta)
        samples = alpha * unit
        if _reparametrization_trick_grad:
            return samples, {
                self.resolve_name("scale", self.scale): unit,
                self.resolve_name("shape", self.shape): -samples * logit / (beta ** 2),
            }
        return samples


class Gumbel(Distribution):
    r"""Gumbel (type-I extreme value) distribution on :math:`\mathbb{R}`.

    The probability density function is:

    .. math::

        f(x \mid \mu, \beta) = \frac{1}{\beta} \exp\!\left(-\left(z + e^{-z}\right)\right),
        \qquad z = \frac{x - \mu}{\beta}.

    Parameters
    ----------
    loc : float or torch.Tensor or Parameter
        Location (mode) parameter :math:`\mu`.
    scale : float or torch.Tensor or Parameter
        Scale parameter :math:`\beta > 0`.
    """

    has_rsample = True

    def __init__(self, loc, scale):
        super().__init__(IdentityTransform(), ContinuousReal(), ContinuousReal())
        self.loc = loc
        self.scale = scale
        self.add_dependency(loc)
        self.add_dependency(scale)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.loc).shape, resolve(self.scale).shape)

    def _parts(self, x):
        mu, beta = _as_float(self.loc, self.scale)
        z = (x - mu) / beta
        return mu, beta, z, torch.exp(-z)

    def log_pdf(self, x):
        _, beta, z, ez = self._parts(x)
        return -torch.log(beta) - z - ez

    def log_pdf_grad(self, x):
        _, beta, _, ez = self._parts(x)
        return (ez - 1) / beta

    def log_pdf_param_grads(self, x):
        _, beta, z, ez = self._parts(x)
        return {
            self.resolve_name("loc", self.loc): (1 - ez) / beta,
            self.resolve_name("scale", self.scale): (z * (1 - ez) - 1) / beta,
        }

    def cdf(self, x):
        _, _, _, ez = self._parts(x)
        return torch.exp(-ez)

    def log_cdf(self, x):
        _, _, _, ez = self._parts(x)
        return -ez

    def sf(self, x):
        _, _, _, ez = self._parts(x)
        return -torch.expm1(-ez)

    def log_sf(self, x):
        _, _, _, ez = self._parts(x)
        return torch.where(ez < math.log(2.0), torch.log(-torch.expm1(-ez)), torch.log1p(-torch.exp(-ez)))

    def icdf(self, u):
        mu, beta = _as_float(self.loc, self.scale)
        return mu - beta * torch.log(-torch.log(u))

    def cdf_param_grads(self, x):
        _, beta, z, ez = self._parts(x)
        pdf = torch.exp(-torch.log(beta) - z - ez)
        return {
            self.resolve_name("loc", self.loc): -pdf,
            self.resolve_name("scale", self.scale): -z * pdf,
        }

    def mean(self):
        mu, beta = _as_float(self.loc, self.scale)
        return _expand(mu + _EULER_GAMMA * beta, self.batch_shape)

    def variance(self):
        _, beta = _as_float(self.loc, self.scale)
        return _expand((math.pi ** 2 / 6.0) * (beta ** 2), self.batch_shape)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        mu, beta = _as_float(self.loc, self.scale)
        u = _uniform(_sample_shape(n_samples, self.batch_shape), mu.dtype, mu.device)
        g = -torch.log(-torch.log(u))
        samples = mu + beta * g
        if _reparametrization_trick_grad:
            return samples, {
                self.resolve_name("loc", self.loc): torch.ones_like(g),
                self.resolve_name("scale", self.scale): g,
            }
        return samples


# ========================= Ordered Probit =========================
class OrderedProbit(Distribution):
    r"""Ordered probit distribution for ordinal outcomes.

    An ordinal outcome :math:`y \in \{0, 1, \dots, K\}` arises from a standard normal
    latent variable with mean :math:`\eta` falling between consecutive cutpoints
    :math:`c_1 < \dots < c_K` (:math:`c_0 = -\infty`, :math:`c_{K+1} = \infty`):

    .. math::

        P(y = k \mid \eta, c) = \Phi(c_{k+1} - \eta) - \Phi(c_k - \eta)

    where :math:`\Phi` is the standard normal cumulative distribution function.

    Parameters
    ----------
    eta : float or torch.Tensor or Parameter
        Linear predictor (location of the latent standard normal variable).
    cutpoints : torch.Tensor or Parameter
        Increasing cutpoints of shape ``(..., K)``; there are ``K + 1`` categories.
    """

    _param_event_ndims = {"cutpoints": 1}

    def __init__(self, eta, cutpoints):
        n_cut = resolve(cutpoints).shape[-1]
        super().__init__(IdentityTransform(), DiscreteRange(0, n_cut), DiscreteRange(0, n_cut))
        self.eta = eta
        self.cutpoints = cutpoints
        self.add_dependency(eta)
        self.add_dependency(cutpoints)

    @property
    def n_categories(self):
        return resolve(self.cutpoints).shape[-1] + 1

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.eta).shape, resolve(self.cutpoints).shape[:-1])

    def _support(self, y):
        y = torch.as_tensor(y)
        inside = (y >= 0) & (y <= self.n_categories - 1) & _is_integer(y)
        return _in_support(y, inside)

    def _edges(self, y):
        eta, cuts = _as_float(self.eta, self.cutpoints)
        K = cuts.shape[-1]
        shape = torch.broadcast_shapes(y.shape, eta.shape, cuts.shape[:-1])
        cuts = cuts.expand(*shape, K)
        inf = torch.full((*shape, 1), math.inf, dtype=cuts.dtype, device=cuts.device)
        padded = torch.cat([-inf, cuts, inf], dim=-1)
        idx = y.long().expand(shape).unsqueeze(-1)
        return padded.gather(-1, idx + 1).squeeze(-1) - eta, padded.gather(-1, idx).squeeze(-1) - eta, idx.squeeze(-1), K

    @staticmethod
    def _log_prob(a, b):
        """Numerically stable ``log(Phi(a) - Phi(b))`` for ``a > b`` (including ``+-inf``)."""
        a_inf = torch.isposinf(a)
        b_inf = torch.isneginf(b)
        zero = torch.zeros_like(a)
        a_safe = torch.where(torch.isfinite(a), a, zero)
        b_safe = torch.where(torch.isfinite(b), b, zero)

        # Lower tail (a <= 0): log Phi(a) + log(1 - exp(log Phi(b) - log Phi(a)))
        la = torch.special.log_ndtr(a_safe)
        lb = torch.special.log_ndtr(b_safe)
        lower_val = la + torch.log(-torch.expm1((lb - la).clamp(max=-torch.finfo(a.dtype).tiny)))

        # Upper tail (b >= 0): symmetry Phi(a) - Phi(b) = Phi(-b) - Phi(-a)
        lna = torch.special.log_ndtr(-a_safe)
        lnb = torch.special.log_ndtr(-b_safe)
        upper_val = lnb + torch.log(-torch.expm1((lna - lnb).clamp(max=-torch.finfo(a.dtype).tiny)))

        # Straddling zero (b < 0 < a): no catastrophic cancellation
        tiny = torch.finfo(a.dtype).tiny
        straddle_small = torch.log((torch.special.ndtr(a_safe) - torch.special.ndtr(b_safe)).clamp(min=tiny))
        straddle_wide = torch.log1p(-(torch.special.ndtr(-a_safe) + torch.special.ndtr(b_safe)).clamp(max=1 - tiny))
        straddle_val = torch.where(a_safe - b_safe < 1.0, straddle_small, straddle_wide)

        finite_val = torch.where(a_safe <= 0, lower_val, torch.where(b_safe >= 0, upper_val, straddle_val))
        out = torch.where(b_inf, la, torch.where(a_inf, lnb, finite_val))
        return torch.where(a_inf & b_inf, zero, out)

    def log_pdf(self, y):
        inside, y = self._support(y)
        a, b, _, _ = self._edges(y)
        return _restrict(self._log_prob(a, b), inside)

    def log_pdf_grad(self, y):
        raise _discrete_grad_error()

    def log_pdf_param_grads(self, y):
        inside, y = self._support(y)
        a, b, idx, K = self._edges(y)
        lp = self._log_prob(a, b)
        a_fin = torch.isfinite(a)
        b_fin = torch.isfinite(b)
        a_safe = torch.where(a_fin, a, torch.zeros_like(a))
        b_safe = torch.where(b_fin, b, torch.zeros_like(b))
        up = torch.where(a_fin, torch.exp(-0.5 * a_safe ** 2 - 0.5 * _LOG_2PI - lp), torch.zeros_like(lp))
        down = torch.where(b_fin, torch.exp(-0.5 * b_safe ** 2 - 0.5 * _LOG_2PI - lp), torch.zeros_like(lp))
        grad_eta = _zero_outside(down - up, inside)
        ar = torch.arange(K, device=idx.device)
        grad_c = up.unsqueeze(-1) * (ar == idx.unsqueeze(-1)) - down.unsqueeze(-1) * (ar == idx.unsqueeze(-1) - 1)
        grad_c = _zero_outside(grad_c, inside.unsqueeze(-1))
        return {
            self.resolve_name("eta", self.eta): grad_eta,
            self.resolve_name("cutpoints", self.cutpoints): grad_c,
        }

    def probs(self):
        """Category probabilities of shape ``(*batch_shape, K + 1)``."""
        eta, cuts = _as_float(self.eta, self.cutpoints)
        shape = torch.broadcast_shapes(eta.shape, cuts.shape[:-1])
        cdf = torch.special.ndtr(cuts.expand(*shape, cuts.shape[-1]) - eta.expand(shape).unsqueeze(-1))
        cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf, torch.ones_like(cdf[..., :1])], dim=-1)
        return cdf[..., 1:] - cdf[..., :-1]

    def mean(self):
        p = self.probs()
        return (p * torch.arange(p.shape[-1], dtype=p.dtype, device=p.device)).sum(-1)

    def variance(self):
        p = self.probs()
        k = torch.arange(p.shape[-1], dtype=p.dtype, device=p.device)
        return (p * k ** 2).sum(-1) - self.mean() ** 2

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        eta, cuts = _as_float(self.eta, self.cutpoints)
        shape = _sample_shape(n_samples, self.batch_shape)
        latent = eta + torch.randn(shape, dtype=eta.dtype, device=eta.device)
        cuts = cuts.expand(*self.batch_shape, cuts.shape[-1])
        return (latent.unsqueeze(-1) > cuts).sum(-1).to(eta.dtype)


# ========================= Multivariate Student-t =========================
class MultivariateStudentT(Distribution):
    r"""Multivariate Student's t-distribution.

    For degrees of freedom :math:`\nu > 0`, location :math:`\boldsymbol{\mu} \in \mathbb{R}^D`,
    and positive-definite scale matrix :math:`\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top`:

    .. math::

        f(\mathbf{x} \mid \nu, \boldsymbol{\mu}, \boldsymbol{\Sigma}) =
        \frac{\Gamma\!\left(\frac{\nu + D}{2}\right)}{\Gamma\!\left(\frac{\nu}{2}\right) (\nu\pi)^{D/2} |\boldsymbol{\Sigma}|^{1/2}}
        \left(1 + \frac{1}{\nu}(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1}(\mathbf{x} - \boldsymbol{\mu})\right)^{-(\nu + D)/2}.

    Parameters
    ----------
    df : float or torch.Tensor or Parameter
        Degrees of freedom :math:`\nu > 0`.
    loc : torch.Tensor or Parameter
        Location vector :math:`\boldsymbol{\mu}`, shape ``(..., D)`` or broadcastable.
    scale_tril : torch.Tensor or Parameter, optional
        Lower-triangular Cholesky factor :math:`\mathbf{L}` of the scale matrix
        such that :math:`\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top`.
        Exactly one of ``scale_tril`` or ``covariance_matrix`` must be specified.
    covariance_matrix : torch.Tensor or Parameter, optional
        Positive-definite scale matrix :math:`\boldsymbol{\Sigma}`, shape ``(..., D, D)``.
        Exactly one of ``scale_tril`` or ``covariance_matrix`` must be specified.
    """

    _param_event_ndims = {"loc": 1, "scale_tril": 2, "covariance_matrix": 2}

    def __init__(self, df, loc, scale_tril=None, covariance_matrix=None):
        super().__init__()
        _check_exactly_one(["scale_tril", "covariance_matrix"], [scale_tril, covariance_matrix])
        self.df = df
        self.loc = loc
        self.scale_tril = scale_tril
        self.covariance_matrix = covariance_matrix
        self.add_dependency(df)
        self.add_dependency(loc)
        self.add_dependency(scale_tril if scale_tril is not None else covariance_matrix)

    def _matrix_param(self):
        return self.scale_tril if self.scale_tril is not None else self.covariance_matrix

    @property
    def has_rsample(self):
        return not isinstance(self.df, VariationalParameter) and not isinstance(self._matrix_param(), VariationalParameter)

    def _params(self):
        if self.covariance_matrix is not None:
            nu, loc, cov = _as_float(self.df, self.loc, self.covariance_matrix)
            L = torch.linalg.cholesky(cov)
        else:
            nu, loc, L = _as_float(self.df, self.loc, self.scale_tril)
        if loc.ndim == 0:
            loc = loc.expand(L.shape[-1])
        return nu, loc, L

    def _matrix(self):
        return resolve(self._matrix_param())

    @property
    def event_shape(self):
        return self._matrix().shape[-1:]

    @property
    def batch_shape(self):
        df = resolve(self.df)
        loc = resolve(self.loc)
        return torch.broadcast_shapes(df.shape, loc.shape[:-1], self._matrix().shape[:-2])

    def _whiten(self, x):
        nu, loc, L = self._params()
        diff = x - loc
        batch = torch.broadcast_shapes(diff.shape[:-1], L.shape[:-2], nu.shape)
        D = L.shape[-1]
        L = L.expand(*batch, D, D)
        diff = diff.expand(*batch, D)
        nu = nu.expand(batch)
        y = torch.linalg.solve_triangular(L, diff.unsqueeze(-1), upper=False).squeeze(-1)
        a = torch.linalg.solve_triangular(L.transpose(-2, -1), y.unsqueeze(-1), upper=True).squeeze(-1)
        m = (y ** 2).sum(-1)
        return nu, y, a, L, m

    def log_pdf(self, x):
        nu, _, _, L, m = self._whiten(x)
        D = L.shape[-1]
        log_det = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
        return (
            torch.lgamma(0.5 * (nu + D)) - torch.lgamma(0.5 * nu)
            - 0.5 * D * torch.log(nu * math.pi) - log_det
            - 0.5 * (nu + D) * torch.log1p(m / nu)
        )

    def log_pdf_grad(self, x):
        nu, _, a, L, m = self._whiten(x)
        D = L.shape[-1]
        w = (nu + D) / (nu + m)
        return -w.unsqueeze(-1) * a

    def log_pdf_param_grads(self, x):
        nu, y, a, L, m = self._whiten(x)
        D = L.shape[-1]
        w = (nu + D) / (nu + m)
        grad_df = (
            0.5 * torch.digamma(0.5 * (nu + D)) - 0.5 * torch.digamma(0.5 * nu)
            - 0.5 * D / nu - 0.5 * torch.log1p(m / nu)
            + 0.5 * (nu + D) * m / (nu * (nu + m))
        )
        grads = {
            self.resolve_name("df", self.df): grad_df,
            self.resolve_name("loc", self.loc): w.unsqueeze(-1) * a,
        }
        w2 = w[..., None, None]
        if self.covariance_matrix is not None:
            precision = torch.cholesky_inverse(L)
            grads[self.resolve_name("covariance_matrix", self.covariance_matrix)] = 0.5 * (
                w2 * a.unsqueeze(-1) * a.unsqueeze(-2) - precision
            )
        else:
            diag = torch.diagonal(L, dim1=-2, dim2=-1)
            grads[self.resolve_name("scale_tril", self.scale_tril)] = (
                torch.tril(w2 * a.unsqueeze(-1) * y.unsqueeze(-2)) - torch.diag_embed(1 / diag)
            )
        return grads

    def mean(self):
        """``loc`` for ``df > 1``, ``nan`` otherwise."""
        nu, loc, L = self._params()
        D = L.shape[-1]
        loc = _expand(loc, (*self.batch_shape, D))
        nu = _expand(nu, self.batch_shape).unsqueeze(-1)
        return torch.where(nu > 1, loc, torch.full_like(loc, math.nan))

    def covariance(self):
        """``Sigma * df / (df - 2)`` for ``df > 2``, ``inf`` for ``1 < df <= 2`` and ``nan`` for ``df <= 1``."""
        nu, _, L = self._params()
        D = L.shape[-1]
        sigma = _expand(L @ L.transpose(-2, -1), (*self.batch_shape, D, D))
        nu = _expand(nu, self.batch_shape)[..., None, None]
        finite = sigma * nu / torch.where(nu > 2, nu - 2, torch.ones_like(nu))
        return torch.where(nu > 2, finite, torch.where(nu > 1, torch.full_like(finite, math.inf), torch.full_like(finite, math.nan)))

    def variance(self):
        return torch.diagonal(self.covariance(), dim1=-2, dim2=-1)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad and not self.has_rsample:
            raise NotImplementedError("Reparameterised gradients w.r.t. variational df / covariance / scale_tril are not implemented.")
        nu, loc, L = self._params()
        shape = _sample_shape(n_samples, self.batch_shape, self.event_shape)
        z = torch.randn(shape, dtype=loc.dtype, device=loc.device)
        chi2 = 2 * _standard_gamma((0.5 * nu).expand((n_samples, *self.batch_shape)))
        scale = torch.rsqrt(chi2 / nu).unsqueeze(-1)
        samples = loc + (L @ z.unsqueeze(-1)).squeeze(-1) * scale
        if _reparametrization_trick_grad:
            return samples, {self.resolve_name("loc", self.loc): torch.ones_like(samples)}
        return samples


# ========================= Circular =========================
class VonMises(Distribution):
    r"""Von Mises circular distribution on :math:`[-\pi, \pi]`.

    The probability density function is:

    .. math::

        f(x \mid \mu, \kappa) = \frac{\exp\left(\kappa \cos(x - \mu)\right)}{2\pi I_0(\kappa)}
        \quad \text{for } x \in [-\pi, \pi]

    where :math:`I_0` is the modified Bessel function of the first kind of order 0.
    The density and parameter gradients use the exponentially scaled Bessel
    functions ``i0e`` and ``i1e`` for numerical stability at large :math:`\kappa`.
    Sampling uses the Best & Fisher (1979) wrapped-Cauchy rejection algorithm.

    Parameters
    ----------
    loc : float or torch.Tensor or Parameter
        Circular mean (location) parameter :math:`\mu`.
    concentration : float or torch.Tensor or Parameter
        Concentration parameter :math:`\kappa \ge 0`.
    """

    def __init__(self, loc, concentration):
        super().__init__(LogitTransform(low=-math.pi, high=math.pi), ContinuousRange(-math.pi, math.pi), ContinuousReal())
        self.loc = loc
        self.concentration = concentration
        self.add_dependency(loc)
        self.add_dependency(concentration)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.loc).shape, resolve(self.concentration).shape)

    def log_pdf(self, x):
        loc, kappa = _as_float(self.loc, self.concentration)
        return kappa * (torch.cos(x - loc) - 1) - _LOG_2PI - torch.log(torch.special.i0e(kappa))

    def log_pdf_grad(self, x):
        loc, kappa = _as_float(self.loc, self.concentration)
        return -kappa * torch.sin(x - loc)

    def log_pdf_param_grads(self, x):
        loc, kappa = _as_float(self.loc, self.concentration)
        ratio = torch.special.i1e(kappa) / torch.special.i0e(kappa)
        return {
            self.resolve_name("loc", self.loc): kappa * torch.sin(x - loc),
            self.resolve_name("concentration", self.concentration): torch.cos(x - loc) - ratio,
        }

    def mean(self):
        """Circular mean ``loc`` wrapped to ``[-pi, pi]``."""
        loc, _ = _as_float(self.loc, self.concentration)
        return _expand(((loc + math.pi) % (2 * math.pi)) - math.pi, self.batch_shape)

    def circular_variance(self):
        """Circular variance :math:`1 - I_1(\\kappa) / I_0(\\kappa)`."""
        _, kappa = _as_float(self.loc, self.concentration)
        return _expand(1 - torch.special.i1e(kappa) / torch.special.i0e(kappa), self.batch_shape)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        loc, kappa = _as_float(self.loc, self.concentration)
        shape = _sample_shape(n_samples, self.batch_shape)
        loc_e = loc.expand(shape)
        kappa_e = kappa.expand(shape)
        small = kappa_e < 1e-6
        kappa_safe = torch.where(small, torch.ones_like(kappa_e), kappa_e)

        tau = 1 + torch.sqrt(1 + 4 * kappa_safe ** 2)
        rho = (tau - torch.sqrt(2 * tau)) / (2 * kappa_safe)
        r = (1 + rho ** 2) / (2 * rho)

        theta = torch.zeros(shape, dtype=loc.dtype, device=loc.device)
        undone = ~small
        tiny = torch.finfo(loc.dtype).tiny
        while bool(undone.any()):
            u1 = torch.rand(shape, dtype=loc.dtype, device=loc.device)
            u2 = torch.rand(shape, dtype=loc.dtype, device=loc.device).clamp(min=tiny)
            u3 = torch.rand(shape, dtype=loc.dtype, device=loc.device)
            z = torch.cos(math.pi * u1)
            f = (1 + r * z) / (r + z)
            c = kappa_safe * (r - f)
            accept = undone & ((c * (2 - c) - u2 > 0) | (torch.log(c / u2) + 1 - c >= 0))
            cand = torch.sign(u3 - 0.5) * torch.acos(f.clamp(-1.0, 1.0))
            theta = torch.where(accept, cand, theta)
            undone = undone & ~accept

        if bool(small.any()):
            unif = (2 * torch.rand(shape, dtype=loc.dtype, device=loc.device) - 1) * math.pi
            theta = torch.where(small, unif, theta)

        return ((loc_e + theta + math.pi) % (2 * math.pi)) - math.pi


class RelaxedOneHotCategorical(Distribution):
    r"""Gumbel-Softmax / Concrete distribution on the probability simplex.

    A continuous relaxation of a :math:`K`-way categorical distribution
    (Maddison et al., 2017; Jang et al., 2017) with temperature
    :math:`\tau > 0`. Samples are drawn via the Gumbel-Softmax
    reparameterisation:

    .. math::

        g_k \stackrel{\text{i.i.d.}}{\sim} \mathrm{Gumbel}(0, 1), \qquad
        y = \mathrm{softmax}\!\left(\frac{\ell + g}{\tau}\right) \in \Delta^{K-1},

    where :math:`\ell_k = \log p_k` are the category logits. As
    :math:`\tau \to 0`, samples approach one-hot categorical vectors; larger
    :math:`\tau` yields smoother simplex distributions. Supports reparameterised
    gradients through :meth:`rsample_vjp` for amortized discrete VAEs under
    :func:`~BayesianDLL.bbvi`.

    Parameters
    ----------
    temperature : float or torch.Tensor or Parameter
        Positive temperature :math:`\tau > 0`.
    probs : torch.Tensor or Parameter, optional
        Event probabilities of shape ``(..., K)``. Exactly one of ``probs`` or
        ``logits`` must be given.
    logits : torch.Tensor or Parameter, optional
        Unnormalized log-probabilities of shape ``(..., K)``. Exactly one of
        ``probs`` or ``logits`` must be given.
    """

    has_rsample = True
    _param_event_ndims = {"probs": 1, "logits": 1}

    def __init__(self, temperature, probs=None, logits=None):
        _check_exactly_one(["probs", "logits"], [probs, logits])
        super().__init__(
            transform=StickBreakingTransform(),
            state_space=ContinuousSimplex(),
            transformed_state_space=ContinuousReal(),
        )
        self.temperature = temperature
        self.probs = probs
        self.logits = logits
        self.n_categories = int(resolve(probs if probs is not None else logits).shape[-1])
        if self.n_categories < 2:
            raise ValueError(f"RelaxedOneHotCategorical requires at least 2 categories, got {self.n_categories}.")
        self.add_dependency(temperature)
        self.add_dependency(probs if probs is not None else logits)

    @property
    def _param(self):
        return self.probs if self.probs is not None else self.logits

    @property
    def event_shape(self):
        return (self.n_categories,)

    @property
    def batch_shape(self):
        tau_shape = resolve(self.temperature).shape
        param_batch = resolve(self._param).shape[:-1]
        return torch.broadcast_shapes(tau_shape, param_batch)

    def _tau_and_logits(self):
        tau, param = _as_float(self.temperature, self._param)
        if tau.ndim > 0 and tau.shape[-1] == 1 and param.ndim > 1:
            pass
        tau_col = tau.unsqueeze(-1)
        if self.logits is not None:
            logits = param
        else:
            logits = torch.log(param.clamp(min=torch.finfo(param.dtype).tiny))
        return tau, tau_col, logits, param

    def _log_pdf_from_log_x(self, log_x, tau, tau_col, logits):
        K = self.n_categories
        u = logits - tau_col * log_x
        lse = torch.logsumexp(u, dim=-1)
        log_norm = math.lgamma(K) + (K - 1) * torch.log(tau)
        return log_norm + u.sum(dim=-1) - log_x.sum(dim=-1) - K * lse

    def log_pdf(self, x):
        x = torch.as_tensor(x)
        tau, tau_col, logits, _ = self._tau_and_logits()
        x_safe = x.to(dtype=logits.dtype, device=logits.device).clamp(min=torch.finfo(logits.dtype).tiny)
        return self._log_pdf_from_log_x(torch.log(x_safe), tau, tau_col, logits)

    def log_pdf_grad(self, x):
        x = torch.as_tensor(x)
        tau, tau_col, logits, _ = self._tau_and_logits()
        K = self.n_categories
        x_safe = x.to(dtype=logits.dtype, device=logits.device).clamp(min=torch.finfo(logits.dtype).tiny)
        u = logits - tau_col * torch.log(x_safe)
        w = torch.softmax(u, dim=-1)
        return (-(tau_col + 1.0) + K * tau_col * w) / x_safe

    def log_pdf_param_grads(self, x):
        x = torch.as_tensor(x)
        tau, tau_col, logits, param = self._tau_and_logits()
        K = self.n_categories
        x_safe = x.to(dtype=logits.dtype, device=logits.device).clamp(min=torch.finfo(logits.dtype).tiny)
        log_x = torch.log(x_safe)
        u = logits - tau_col * log_x
        w = torch.softmax(u, dim=-1)

        grad_logits = 1.0 - K * w
        grads = {}
        if self.logits is not None:
            grads[self.resolve_name("logits", self.logits)] = grad_logits
        else:
            grads[self.resolve_name("probs", self.probs)] = grad_logits / param.clamp(min=torch.finfo(param.dtype).tiny)

        grad_tau = (K - 1) / tau - log_x.sum(dim=-1) + K * (w * log_x).sum(dim=-1)
        grads[self.resolve_name("temperature", self.temperature)] = grad_tau
        return grads

    def _log_prob_unconstrained(self, x_unconstrained):
        tau, tau_col, logits, _ = self._tau_and_logits()
        log_x = self.transform.log_simplex(x_unconstrained)
        return _bsum(self._log_pdf_from_log_x(log_x, tau, tau_col, logits)) + self.transform.log_abs_det_jacobian(x_unconstrained)

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        tau, tau_col, logits, _ = self._tau_and_logits()
        K = self.n_categories
        z = x_unconstrained
        _, log_x, sb_y = self.transform._parts(z)
        u = logits - tau_col * log_x
        w = torch.softmax(u, dim=-1)
        a1 = -(tau_col + 1.0) + K * tau_col * w
        tail = torch.flip(torch.cumsum(torch.flip(a1, dims=[-1]), dim=-1), dims=[-1])[..., 1:]
        grad = a1[..., :-1] * (1.0 - sb_y) - sb_y * tail
        return grad + self.transform.grad_log_abs_det_jacobian(z)

    def rsample_vjp(self, grad_y, y):
        """Vector-Jacobian product of the Gumbel-Softmax sample ``y`` w.r.t. ``logits`` or ``probs``."""
        _, tau_col, _, param = self._tau_and_logits()
        y = y.to(dtype=param.dtype, device=param.device)
        grad_y = grad_y.to(dtype=param.dtype, device=param.device)
        dot = (y * grad_y).sum(dim=-1, keepdim=True)
        grad_logits = y * (grad_y - dot) / tau_col
        if self.logits is not None:
            return {self.resolve_name("logits", self.logits): grad_logits}
        return {self.resolve_name("probs", self.probs): grad_logits / param.clamp(min=torch.finfo(param.dtype).tiny)}

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise NotImplementedError(
                "RelaxedOneHotCategorical uses vector reparameterisation via rsample_vjp."
            )
        _, tau_col, logits, _ = self._tau_and_logits()
        shape = _sample_shape(n_samples, self.batch_shape, self.event_shape)
        logits_e = logits.expand(shape)
        eps = torch.finfo(logits.dtype).eps
        u = torch.rand(shape, dtype=logits.dtype, device=logits.device).clamp(min=eps, max=1.0 - eps)
        gumbel = -torch.log(-torch.log(u))
        y = torch.softmax((logits_e + gumbel) / tau_col, dim=-1)
        # Keep samples strictly inside the open simplex for stable log-density / stick-breaking.
        floor = 1e-12 if logits.dtype == torch.float64 else 1e-6
        y = y.clamp(min=floor)
        return y / y.sum(dim=-1, keepdim=True)
