import torch
import torch.nn.functional as F
import math
from functools import reduce
from abc import ABC, abstractmethod

from ._transforms import (
    IdentityTransform, LogitTransform, LogTransform, InverseSoftPlusTransform,
    StickBreakingTransform, CorrCholeskyTransform, ChainTransform, _apply_jacobian_transpose, _log1m_tanh_sq,
    PositiveDefiniteTransform, OrderedTransform, log_sigmoid,
)
from ._state_space import (
    ContinuousReal, ContinuousPositive, ContinuousRange, ContinuousSimplex, DiscretePositive, DiscreteRange, Union,
    DiscreteNonNegative, ContinuousCorrCholesky, ContinuousPositiveDefinite, ContinuousOrdered,
)
from .._parameters import RandomParameter, DeterministicParameter, ObservedParameter, VariationalParameter
from .._data import Data
from ._resolve import resolve
from .._batching import bsum as _bsum


_LOG_2PI = math.log(2 * math.pi)
_LOG_PI = math.log(math.pi)


# ========================= helpers =========================
def _float_dtype(*values):
    """Promoted floating dtype of the given tensors (default dtype if none is floating)."""
    floats = [v.dtype for v in values if isinstance(v, torch.Tensor) and v.is_floating_point()]
    if not floats:
        return torch.get_default_dtype()
    return reduce(torch.promote_types, floats)


def _device(*values):
    for v in values:
        if isinstance(v, torch.Tensor):
            return v.device
    return None


def _as_float(*values):
    """Resolve parameters to tensors of one common floating dtype and device."""
    tensors = [resolve(v) for v in values]
    # Python numbers adopt the dtype of the tensor-valued parameters.
    typed = [r for v, r in zip(values, tensors) if not isinstance(v, int | float)]
    dtype = _float_dtype(*typed)
    device = _device(*typed)
    out = [t.to(dtype=dtype, device=device) for t in tensors]
    return out if len(out) > 1 else out[0]


def _sample_shape(n_samples, batch_shape, event_shape=()):
    return (n_samples, *tuple(batch_shape), *tuple(event_shape))


def _standard_gamma(alpha):
    """Exact Gamma(alpha, 1) draws with one draw per element of ``alpha``.

    Marsaglia & Tsang (2000) squeeze/rejection method; ``alpha < 1`` uses the
    boost ``G(alpha) = G(alpha + 1) * U^(1/alpha)``.
    """
    boost = alpha < 1
    a = torch.where(boost, alpha + 1, alpha)
    d = a - 1.0 / 3.0
    c = 1.0 / torch.sqrt(9.0 * d)
    out = torch.zeros_like(a)
    undone = torch.ones_like(a, dtype=torch.bool)
    while bool(undone.any()):
        x = torch.randn_like(a)
        v = (1 + c * x) ** 3
        u = torch.rand_like(a)
        positive = v > 0
        log_v = torch.log(torch.where(positive, v, torch.ones_like(v)))
        accept = undone & positive & (torch.log(u) < 0.5 * x ** 2 + d - d * v + d * log_v)
        out = torch.where(accept, d * v, out)
        undone = undone & ~accept
    if bool(boost.any()):
        u = torch.rand_like(a)
        log_out = torch.log(out) + torch.log(u) / torch.where(boost, alpha, torch.ones_like(alpha))
        out = torch.where(boost, torch.exp(log_out), out)
    return out


def _sample_gamma(alpha, rate, shape):
    alpha = alpha.expand(shape)
    return _standard_gamma(alpha) / rate


def _sample_beta(a, b, shape):
    x = _standard_gamma(a.expand(shape))
    y = _standard_gamma(b.expand(shape))
    return x / (x + y)


def _uniform(shape, dtype, device):
    """Uniform draws on the open interval (0, 1)."""
    u = torch.rand(shape, dtype=dtype, device=device)
    tiny = torch.finfo(dtype).tiny
    return u.clamp(min=tiny)


def _expand(value, shape):
    """``value`` broadcast to ``shape`` (a contiguous copy)."""
    return value.expand(torch.broadcast_shapes(value.shape, tuple(shape))).clone()


def _discrete_grad_error():
    return NotImplementedError("Gradient w.r.t. x is undefined for discrete distributions.")


def _is_integer(x):
    if not x.is_floating_point():
        return torch.ones_like(x, dtype=torch.bool)
    return x == torch.floor(x)


def _in_support(x, inside, fill=0):
    """``(inside, x_safe)``: the support mask and ``x`` with ``fill`` outside the support.

    The density is evaluated at ``x_safe`` and masked afterwards, so values
    outside the support (e.g. ``lgamma`` of a negative count) never produce
    NaNs in the selected branch or in its gradients.
    """
    if x.shape != inside.shape:
        x = x.expand(inside.shape)
    return inside, torch.where(inside, x, torch.full_like(x, fill))


def _restrict(log_p, inside):
    """``log_p`` inside the support and ``-inf`` outside."""
    return torch.where(inside, log_p, torch.full_like(log_p, -math.inf))


def _zero_outside(grad, inside):
    """A parameter gradient of ``log_p``: zero where ``log_p`` is a constant ``-inf``."""
    return torch.where(inside, grad, torch.zeros_like(grad))


def _check_exactly_one(names, values):
    given = [n for n, v in zip(names, values) if v is not None]
    if len(given) != 1:
        raise ValueError(f"Specify exactly one of {' / '.join(names)} (got {given or 'none'}).")


def _mvlgamma(a, p):
    j = torch.arange(1, p + 1, dtype=a.dtype, device=a.device)
    return p * (p - 1) / 4 * _LOG_PI + torch.lgamma(a.unsqueeze(-1) + (1 - j) / 2).sum(-1)


def _mvdigamma(a, p):
    j = torch.arange(1, p + 1, dtype=a.dtype, device=a.device)
    return torch.digamma(a.unsqueeze(-1) + (1 - j) / 2).sum(-1)


def _betainc(a, b, x, n_iter=300):
    """Regularised incomplete beta function ``I_x(a, b)`` (modified Lentz continued fraction)."""
    dtype = torch.promote_types(torch.promote_types(a.dtype, b.dtype), x.dtype)
    a, b, x = torch.broadcast_tensors(a.to(torch.float64), b.to(torch.float64), x.to(torch.float64))
    x0 = x.clamp(0, 1)
    swap = x0 > (a + 1) / (a + b + 2)
    aa, bb, xx = torch.where(swap, b, a), torch.where(swap, a, b), torch.where(swap, 1 - x0, x0)
    tiny = 1e-300
    xs = xx.clamp(min=tiny)
    log_front = (torch.lgamma(aa + bb) - torch.lgamma(aa) - torch.lgamma(bb)
                 + aa * torch.log(xs) + bb * torch.log1p(-xx.clamp(max=1 - 1e-16)))
    c = torch.ones_like(xx)
    d = 1 - (aa + bb) * xx / (aa + 1)
    d = 1 / torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
    h = d.clone()
    for m in range(1, n_iter + 1):
        for step in (0, 1):
            if step == 0:
                num = m * (bb - m) * xx / ((aa + 2 * m - 1) * (aa + 2 * m))
            else:
                num = -(aa + m) * (aa + bb + m) * xx / ((aa + 2 * m) * (aa + 2 * m + 1))
            d = 1 + num * d
            d = 1 / torch.where(d.abs() < tiny, torch.full_like(d, tiny), d)
            c = 1 + num / c
            c = torch.where(c.abs() < tiny, torch.full_like(c, tiny), c)
            h = h * d * c
        if m % 20 == 0 and bool(((d * c - 1).abs() < 1e-15).all()):
            break
    val = torch.exp(log_front) * h / aa
    val = torch.where(swap, 1 - val, val)
    val = torch.where(x0 <= 0, torch.zeros_like(val), torch.where(x0 >= 1, torch.ones_like(val), val))
    return val.to(dtype)


def _fd_derivative(f, theta, rel_step=1e-6):
    """Central finite difference of ``f`` at ``theta`` (float64 internally).

    Used only for derivatives of cumulative distribution functions with respect to shape
    parameters, which have no closed form (the incomplete gamma and beta functions).
    """
    t = theta.to(torch.float64)
    h = rel_step * t.abs().clamp(min=1.0)
    return ((f(t + h) - f(t - h)) / (2 * h)).to(theta.dtype)


class Distribution(ABC):
    r"""Base class for all probability distributions.

    Parameters
    ----------
    transform : Transform, optional
        Bijection between the support and the unconstrained space: ``forward`` maps a
        value to the unconstrained space the samplers work in, ``inverse`` maps back.
        Default is :class:`~BayesianDLL.Distributions.IdentityTransform`.
    state_space : StateSpace, optional
        Support of the distribution in constrained space. Default is :class:`~BayesianDLL.Distributions.ContinuousReal`.
    transformed_state_space : StateSpace, optional
        Support in unconstrained space. Default is :class:`~BayesianDLL.Distributions.ContinuousReal`.
    """

    #: ``True`` when ``sample(..., _reparametrization_trick_grad=True)`` is supported.
    has_rsample = False

    def __init__(self, transform=IdentityTransform(), state_space=ContinuousReal(), transformed_state_space=ContinuousReal()):
        self.transform = transform
        self.state_space = state_space
        self.transformed_state_space = transformed_state_space
        self.parameters = set()
        self.variational_parameters = dict()

    @property
    def event_shape(self):
        """Shape of a single draw from this distribution."""
        return ()

    @property
    def batch_shape(self):
        """Shape of independent (batch) dimensions from parameter broadcasting."""
        return ()

    def pdf(self, x):
        """Density (or probability mass) ``exp(log_pdf(x))``."""
        return torch.exp(self.log_pdf(x))

    @abstractmethod
    def log_pdf(self, x):
        """
        Log probability density (or mass) of ``x`` in the constrained space.
        Returns a tensor with the broadcast shape of ``x`` and the batch
        dimensions, without the event dimensions (they are summed out).
        Values outside the support give ``-inf``.
        """
        pass

    @abstractmethod
    def log_pdf_grad(self, x):
        """Gradient of :meth:`log_pdf` w.r.t. ``x`` (same shape as ``x``).

        Discrete distributions raise ``NotImplementedError``.
        """
        pass

    @abstractmethod
    def log_pdf_param_grads(self, x):
        """Gradients of :meth:`log_pdf` w.r.t. the distribution's parameters.

        Returns a dict keyed by the name of each parameter (the node's name
        for model nodes and variational parameters, a fixed key such as
        ``"mean"`` or ``"sigma"`` for constants). Each value has the
        broadcast shape of ``log_pdf(x)`` (plus the parameter's event
        dimensions for vector or matrix parameters); the caller sums it onto
        the parameter's shape.
        """
        pass

    def log_pdf_and_grad(self, x):
        """Return ``(log_pdf(x), log_pdf_grad(x))`` in a single pass.

        Subclasses may override this to reuse intermediates shared between the
        log density and its derivative w.r.t. ``x``.
        """
        return self.log_pdf(x), self.log_pdf_grad(x)

    def log_pdf_and_param_grads(self, x):
        """Return ``(log_pdf(x), log_pdf_param_grads(x))`` in a single pass.

        Subclasses may override this to reuse intermediates (such as Cholesky
        factors or standardized residuals) shared between the log density and
        its parameter gradients.
        """
        return self.log_pdf(x), self.log_pdf_param_grads(x)

    def log_pdf_param_curvature(self, x):
        """Fisher information of :meth:`log_pdf` w.r.t. the parameters (positive semi-definite blocks).

        Returns ``{(name_a, name_b): block}`` with the names of
        :meth:`log_pdf_param_grads`, one entry per unordered pair of parameters
        (zero blocks are left out); a block has the broadcast shape of
        ``log_pdf(x)`` followed by the event dimensions of parameter ``a`` and
        of parameter ``b``. Used by the Gauss-Newton Laplace approximation;
        ``NotImplementedError`` for distributions without it.
        """
        from ._curvature import parameter_curvature
        return parameter_curvature(self, x)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        """Draw ``n_samples`` samples of shape ``(n_samples, *batch_shape, *event_shape)``.

        With ``_reparametrization_trick_grad=True`` (only when
        :attr:`has_rsample`) the result is ``(samples, grads)`` with
        ``grads[name]`` the derivative of the samples w.r.t. each parameter.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement sampling.")

    def cdf(self, x):
        """Cumulative distribution function ``P(X <= x)`` (where available)."""
        raise NotImplementedError(f"{type(self).__name__} has no closed-form cdf.")

    def sf(self, x):
        """Survival function ``P(X > x)`` (``1 - cdf`` unless a subclass is more accurate in the tail)."""
        return 1 - self.cdf(x)

    def icdf(self, u):
        """Inverse of :meth:`cdf` for ``u`` in ``(0, 1)`` (where available)."""
        raise NotImplementedError(f"{type(self).__name__} has no closed-form inverse cdf.")

    def mean(self):
        """Closed-form mean, broadcast to ``batch_shape + event_shape``.

        Raises ``NotImplementedError`` when the distribution has no closed
        form, and ``ValueError`` when the mean does not exist (Cauchy).
        """
        raise NotImplementedError(f"{type(self).__name__} has no closed-form mean.")

    def variance(self):
        """Closed-form elementwise variance (see :meth:`mean`)."""
        raise NotImplementedError(f"{type(self).__name__} has no closed-form variance.")

    def _no_reparam(self):
        return NotImplementedError(f"{type(self).__name__} has no reparameterised sampler; call sample() without _reparametrization_trick_grad.")

    def _log_prob_unconstrained(self, x_unconstrained):
        """
        Log probability in unconstrained space, including the Jacobian
        correction.  *x_unconstrained* has the same shape as the parameter's
        unconstrained value.  Returns a **scalar**.
        """
        x_constrained = self.transform.inverse(x_unconstrained)
        log_det = self.transform.log_abs_det_jacobian(x_unconstrained)
        return _bsum(self.log_pdf(x_constrained)) + log_det

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        """
        Gradient of ``_log_prob_unconstrained`` w.r.t. *x_unconstrained*.
        Returns a tensor with the same shape as *x_unconstrained*.
        """
        if type(self.transform) is IdentityTransform:
            return self.log_pdf_grad(x_unconstrained)
        log_pdf_grad_x = self.log_pdf_grad(self.transform.inverse(x_unconstrained))
        term1 = _apply_jacobian_transpose(self.transform, x_unconstrained, log_pdf_grad_x)
        d_log_det = self.transform.grad_log_abs_det_jacobian(x_unconstrained)
        return term1 + d_log_det

    def _log_prob_and_grad_unconstrained(self, x_unconstrained):
        """Return ``(_log_prob_unconstrained(z), _log_prob_grad_unconstrained(z))`` in one pass."""
        if type(self.transform) is IdentityTransform:
            lp, grad = self.log_pdf_and_grad(x_unconstrained)
            return _bsum(lp), grad
        x_constrained = self.transform.inverse(x_unconstrained)
        lp, grad_x = self.log_pdf_and_grad(x_constrained)
        log_det = self.transform.log_abs_det_jacobian(x_unconstrained)
        term1 = _apply_jacobian_transpose(self.transform, x_unconstrained, grad_x)
        d_log_det = self.transform.grad_log_abs_det_jacobian(x_unconstrained)
        return _bsum(lp) + log_det, term1 + d_log_det

    def resolve_name(self, name, parameter):
        if isinstance(parameter, RandomParameter | DeterministicParameter | ObservedParameter | VariationalParameter | Data):
            return parameter.name
        return name

    def add_dependency(self, parameter):
        if isinstance(parameter, RandomParameter | DeterministicParameter | ObservedParameter | Data):
            self.parameters.add(parameter.name)
        if isinstance(parameter, VariationalParameter):
            self.variational_parameters[parameter.name] = parameter

    def _add_dependencies_of(self, distribution):
        self.parameters |= set(distribution.parameters)
        self.variational_parameters.update(distribution.variational_parameters)


# ========================= CONTINUOUS =========================
class Normal(Distribution):
    r"""Normal (Gaussian) distribution.

    The probability density function is given by:

    .. math::

        f(x \mid \mu, \sigma) = \frac{1}{\sigma \sqrt{2\pi}} \exp\left( -\frac{(x - \mu)^2}{2\sigma^2} \right)

    Parameters
    ----------
    mu : float or torch.Tensor or Parameter
        Mean parameter :math:`\mu`.
    sigma : float or torch.Tensor or Parameter
        Standard deviation parameter :math:`\sigma > 0`.
    """

    has_rsample = True

    def __init__(self, mu, sigma):
        super().__init__()
        self.mu = mu
        self.sigma = sigma
        self.add_dependency(mu)
        self.add_dependency(sigma)
        self._const_scalar = (
            isinstance(mu, (int, float)) and isinstance(sigma, (int, float)) and sigma > 0
        )
        if self._const_scalar:
            self._c_mu = float(mu)
            self._c_inv_sigma = 1.0 / float(sigma)
            self._c_log_norm = math.log(float(sigma)) + 0.5 * _LOG_2PI
        self._const_sigma_scalar = isinstance(sigma, (int, float)) and sigma > 0
        if self._const_sigma_scalar:
            self._s_inv = 1.0 / float(sigma)
            self._s_log_norm = math.log(float(sigma)) + 0.5 * _LOG_2PI

    @property
    def event_shape(self):
        return ()

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.mu).shape, resolve(self.sigma).shape)

    def log_pdf(self, x):
        if self._const_scalar and isinstance(x, torch.Tensor):
            z = (x - self._c_mu) * self._c_inv_sigma
            return -0.5 * z * z - self._c_log_norm
        if self._const_sigma_scalar:
            mu = _as_float(self.mu)
            z = (x - mu) * self._s_inv
            return -0.5 * z * z - self._s_log_norm
        mu, sigma = _as_float(self.mu, self.sigma)
        z = (x - mu) / sigma
        return -0.5 * z ** 2 - torch.log(sigma) - 0.5 * _LOG_2PI

    def log_pdf_grad(self, x):
        if self._const_scalar and isinstance(x, torch.Tensor):
            return -(x - self._c_mu) * (self._c_inv_sigma * self._c_inv_sigma)
        if self._const_sigma_scalar:
            mu = _as_float(self.mu)
            return -(x - mu) * (self._s_inv * self._s_inv)
        mu, sigma = _as_float(self.mu, self.sigma)
        return -(x - mu) / sigma ** 2

    def log_pdf_param_grads(self, x):
        if self._const_sigma_scalar:
            mu = _as_float(self.mu)
            z = (x - mu) * self._s_inv
            return {
                self.resolve_name("mean", self.mu): z * self._s_inv,
                self.resolve_name("sigma", self.sigma): (z * z - 1.0) * self._s_inv,
            }
        mu, sigma = _as_float(self.mu, self.sigma)
        diff = x - mu
        inv_sigma = 1.0 / sigma
        z = diff * inv_sigma
        grad_mu = z * inv_sigma
        grad_sigma = (z * z - 1.0) * inv_sigma
        return {self.resolve_name("mean", self.mu): grad_mu, self.resolve_name("sigma", self.sigma): grad_sigma}

    def log_pdf_and_grad(self, x):
        if self._const_scalar and isinstance(x, torch.Tensor):
            z = (x - self._c_mu) * self._c_inv_sigma
            return -0.5 * z * z - self._c_log_norm, -z * self._c_inv_sigma
        if self._const_sigma_scalar:
            mu = _as_float(self.mu)
            z = (x - mu) * self._s_inv
            return -0.5 * z * z - self._s_log_norm, -z * self._s_inv
        mu, sigma = _as_float(self.mu, self.sigma)
        inv_sigma = 1.0 / sigma
        z = (x - mu) * inv_sigma
        lp = -0.5 * z * z - torch.log(sigma) - 0.5 * _LOG_2PI
        return lp, -z * inv_sigma

    def log_pdf_and_param_grads(self, x):
        if self._const_sigma_scalar:
            mu = _as_float(self.mu)
            z = (x - mu) * self._s_inv
            z2 = z * z
            lp = -0.5 * z2 - self._s_log_norm
            grads = {
                self.resolve_name("mean", self.mu): z * self._s_inv,
                self.resolve_name("sigma", self.sigma): (z2 - 1.0) * self._s_inv,
            }
            return lp, grads
        mu, sigma = _as_float(self.mu, self.sigma)
        inv_sigma = 1.0 / sigma
        z = (x - mu) * inv_sigma
        z2 = z * z
        lp = -0.5 * z2 - torch.log(sigma) - 0.5 * _LOG_2PI
        grads = {
            self.resolve_name("mean", self.mu): z * inv_sigma,
            self.resolve_name("sigma", self.sigma): (z2 - 1.0) * inv_sigma,
        }
        return lp, grads

    def cdf(self, x):
        mu, sigma = _as_float(self.mu, self.sigma)
        return torch.special.ndtr((x - mu) / sigma)

    def sf(self, x):
        mu, sigma = _as_float(self.mu, self.sigma)
        return torch.special.ndtr(-(x - mu) / sigma)

    def icdf(self, u):
        mu, sigma = _as_float(self.mu, self.sigma)
        return mu + sigma * torch.special.ndtri(u)

    def cdf_param_grads(self, x):
        mu, sigma = _as_float(self.mu, self.sigma)
        t = (x - mu) / sigma
        phi = torch.exp(-0.5 * t ** 2 - 0.5 * _LOG_2PI)
        return {self.resolve_name("mean", self.mu): -phi / sigma, self.resolve_name("sigma", self.sigma): -phi * t / sigma}


    def mean(self):
        mu, sigma = _as_float(self.mu, self.sigma)
        return _expand(mu, self.batch_shape)

    def variance(self):
        mu, sigma = _as_float(self.mu, self.sigma)
        return _expand(sigma ** 2, self.batch_shape)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        mu, sigma = _as_float(self.mu, self.sigma)
        shape = _sample_shape(n_samples, self.batch_shape)
        eps = torch.randn(shape, dtype=mu.dtype, device=mu.device)
        samples = mu + eps * sigma
        if _reparametrization_trick_grad:
            return samples, {self.resolve_name("mean", self.mu): torch.ones_like(eps), self.resolve_name("sigma", self.sigma): eps}
        return samples


class HalfNormal(Distribution):
    r"""Half-normal distribution :math:`|N(0, \sigma^2)|`.

    The probability density function is given by:

    .. math::

        f(x \mid \sigma) = \frac{\sqrt{2}}{\sigma \sqrt{\pi}} \exp\left( -\frac{x^2}{2\sigma^2} \right) \quad \text{for } x > 0

    Parameters
    ----------
    sigma : float or torch.Tensor or Parameter
        Scale (standard deviation of the underlying normal) :math:`\sigma > 0`.
    """

    has_rsample = True

    def __init__(self, sigma):
        super().__init__(LogTransform(border=0, side="larger"), ContinuousPositive(), ContinuousReal())
        self.sigma = sigma
        self.add_dependency(sigma)
        self._const_scalar = isinstance(sigma, (int, float)) and sigma > 0
        if self._const_scalar:
            self._c_inv_sigma2 = 1.0 / (float(sigma) * float(sigma))
            self._c_log_norm = 0.5 * math.log(2 / math.pi) - math.log(float(sigma))

    @property
    def batch_shape(self):
        return resolve(self.sigma).shape

    def log_pdf(self, x):
        sigma = _as_float(self.sigma)
        return 0.5 * math.log(2 / math.pi) - torch.log(sigma) - 0.5 * (x / sigma) ** 2

    def log_pdf_grad(self, x):
        sigma = _as_float(self.sigma)
        return -x / sigma ** 2

    def log_pdf_param_grads(self, x):
        sigma = _as_float(self.sigma)
        return {self.resolve_name("sigma", self.sigma): -1 / sigma + x ** 2 / sigma ** 3}

    def _log_prob_unconstrained(self, x_unconstrained):
        sigma = _as_float(self.sigma)
        z = x_unconstrained
        return _bsum(0.5 * math.log(2 / math.pi) - torch.log(sigma) - 0.5 * torch.exp(2 * z) / sigma ** 2 + z)

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        sigma = _as_float(self.sigma)
        return 1 - torch.exp(2 * x_unconstrained) / sigma ** 2

    def log_pdf_and_grad(self, x):
        sigma = _as_float(self.sigma)
        inv_sigma = 1.0 / sigma
        z = x * inv_sigma
        lp = 0.5 * math.log(2 / math.pi) - torch.log(sigma) - 0.5 * z * z
        return lp, -z * inv_sigma

    def log_pdf_and_param_grads(self, x):
        sigma = _as_float(self.sigma)
        inv_sigma = 1.0 / sigma
        z = x * inv_sigma
        z2 = z * z
        lp = 0.5 * math.log(2 / math.pi) - torch.log(sigma) - 0.5 * z2
        return lp, {self.resolve_name("sigma", self.sigma): (z2 - 1.0) * inv_sigma}

    def _log_prob_and_grad_unconstrained(self, x_unconstrained):
        if self._const_scalar and isinstance(x_unconstrained, torch.Tensor):
            z = x_unconstrained
            ratio = torch.exp(2.0 * z) * self._c_inv_sigma2
            lp = _bsum(self._c_log_norm - 0.5 * ratio + z)
            return lp, 1.0 - ratio
        sigma = _as_float(self.sigma)
        z = x_unconstrained
        ratio = torch.exp(2 * z) / (sigma * sigma)
        lp = _bsum(0.5 * math.log(2 / math.pi) - torch.log(sigma) - 0.5 * ratio + z)
        return lp, 1.0 - ratio

    def cdf(self, x):
        sigma = _as_float(self.sigma)
        return torch.erf(x / (sigma * math.sqrt(2)))

    def icdf(self, u):
        sigma = _as_float(self.sigma)
        return sigma * torch.special.ndtri((1 + u) / 2)

    def cdf_param_grads(self, x):
        sigma = _as_float(self.sigma)
        t = x / sigma
        return {self.resolve_name("sigma", self.sigma): -2 * torch.exp(-0.5 * t ** 2 - 0.5 * _LOG_2PI) * t / sigma}


    def mean(self):
        return _as_float(self.sigma) * math.sqrt(2 / math.pi)

    def variance(self):
        return _as_float(self.sigma) ** 2 * (1 - 2 / math.pi)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        sigma = _as_float(self.sigma)
        eps = torch.randn(_sample_shape(n_samples, self.batch_shape), dtype=sigma.dtype, device=sigma.device).abs()
        samples = sigma * eps
        if _reparametrization_trick_grad:
            return samples, {self.resolve_name("sigma", self.sigma): eps}
        return samples


class LogNormal(Distribution):
    r"""Log-normal distribution :math:`\exp(N(\mu, \sigma^2))`.

    The probability density function is given by:

    .. math::

        f(x \mid \mu, \sigma) = \frac{1}{x \sigma \sqrt{2\pi}} \exp\left( -\frac{(\ln x - \mu)^2}{2\sigma^2} \right) \quad \text{for } x > 0

    Parameters
    ----------
    mu : float or torch.Tensor or Parameter
        Mean of the underlying normal distribution :math:`\mu`.
    sigma : float or torch.Tensor or Parameter
        Standard deviation of the underlying normal distribution :math:`\sigma > 0`.
    """

    has_rsample = True

    def __init__(self, mu, sigma):
        super().__init__(LogTransform(border=0, side="larger"), ContinuousPositive(), ContinuousReal())
        self.mu = mu
        self.sigma = sigma
        self.add_dependency(mu)
        self.add_dependency(sigma)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.mu).shape, resolve(self.sigma).shape)

    def log_pdf(self, x):
        mu, sigma = _as_float(self.mu, self.sigma)
        log_x = torch.log(x)
        return -log_x - torch.log(sigma) - 0.5 * _LOG_2PI - 0.5 * ((log_x - mu) / sigma) ** 2

    def log_pdf_grad(self, x):
        mu, sigma = _as_float(self.mu, self.sigma)
        return -(1 + (torch.log(x) - mu) / sigma ** 2) / x

    def log_pdf_param_grads(self, x):
        mu, sigma = _as_float(self.mu, self.sigma)
        diff = torch.log(x) - mu
        return {self.resolve_name("mean", self.mu): diff / sigma ** 2,
                self.resolve_name("sigma", self.sigma): -1 / sigma + diff ** 2 / sigma ** 3}

    def _log_prob_unconstrained(self, x_unconstrained):
        mu, sigma = _as_float(self.mu, self.sigma)
        z = x_unconstrained
        return _bsum(-torch.log(sigma) - 0.5 * _LOG_2PI - 0.5 * ((z - mu) / sigma) ** 2)

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        mu, sigma = _as_float(self.mu, self.sigma)
        return -(x_unconstrained - mu) / sigma ** 2

    def log_pdf_and_param_grads(self, x):
        mu, sigma = _as_float(self.mu, self.sigma)
        log_x = torch.log(x)
        inv_sigma = 1.0 / sigma
        z = (log_x - mu) * inv_sigma
        z2 = z * z
        lp = -log_x - torch.log(sigma) - 0.5 * _LOG_2PI - 0.5 * z2
        return lp, {
            self.resolve_name("mean", self.mu): z * inv_sigma,
            self.resolve_name("sigma", self.sigma): (z2 - 1.0) * inv_sigma,
        }

    def _log_prob_and_grad_unconstrained(self, x_unconstrained):
        mu, sigma = _as_float(self.mu, self.sigma)
        inv_sigma = 1.0 / sigma
        z = (x_unconstrained - mu) * inv_sigma
        lp = _bsum(-torch.log(sigma) - 0.5 * _LOG_2PI - 0.5 * z * z)
        return lp, -z * inv_sigma

    def cdf(self, x):
        mu, sigma = _as_float(self.mu, self.sigma)
        return torch.special.ndtr((torch.log(x) - mu) / sigma)

    def icdf(self, u):
        mu, sigma = _as_float(self.mu, self.sigma)
        return torch.exp(mu + sigma * torch.special.ndtri(u))

    def sf(self, x):
        mu, sigma = _as_float(self.mu, self.sigma)
        return torch.special.ndtr(-(torch.log(x) - mu) / sigma)

    def cdf_param_grads(self, x):
        mu, sigma = _as_float(self.mu, self.sigma)
        t = (torch.log(x) - mu) / sigma
        phi = torch.exp(-0.5 * t ** 2 - 0.5 * _LOG_2PI)
        return {self.resolve_name("mean", self.mu): -phi / sigma, self.resolve_name("sigma", self.sigma): -phi * t / sigma}


    def mean(self):
        mu, sigma = _as_float(self.mu, self.sigma)
        return _expand(torch.exp(mu + sigma ** 2 / 2), self.batch_shape)

    def variance(self):
        mu, sigma = _as_float(self.mu, self.sigma)
        return _expand(torch.expm1(sigma ** 2) * torch.exp(2 * mu + sigma ** 2), self.batch_shape)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        mu, sigma = _as_float(self.mu, self.sigma)
        eps = torch.randn(_sample_shape(n_samples, self.batch_shape), dtype=mu.dtype, device=mu.device)
        samples = torch.exp(mu + sigma * eps)
        if _reparametrization_trick_grad:
            return samples, {self.resolve_name("mean", self.mu): samples, self.resolve_name("sigma", self.sigma): samples * eps}
        return samples


class MultivariateNormal(Distribution):
    r"""Multivariate normal (Gaussian) distribution.

    The probability density function for a :math:`D`-dimensional vector :math:`\mathbf{x}` is:

    .. math::

        f(\mathbf{x} \mid \boldsymbol{\mu}, \boldsymbol{\Sigma}) = (2\pi)^{-D/2} |\boldsymbol{\Sigma}|^{-1/2} \exp\left( -\frac{1}{2}(\mathbf{x} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{x} - \boldsymbol{\mu}) \right)

    Parameters
    ----------
    mu : torch.Tensor or Parameter
        Mean vector :math:`\boldsymbol{\mu}`, shape ``(..., D)`` or broadcastable.
    covariance : torch.Tensor or Parameter, optional
        Covariance matrix :math:`\boldsymbol{\Sigma}`, shape ``(..., D, D)``.
        Exactly one of ``covariance`` or ``scale_tril`` must be specified.
    scale_tril : torch.Tensor or Parameter, optional
        Lower-triangular Cholesky factor :math:`\mathbf{L}` of the covariance matrix
        such that :math:`\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top`.
        Exactly one of ``covariance`` or ``scale_tril`` must be specified.
    """

    _param_event_ndims = {"mu": 1, "covariance_matrix": 2, "scale_tril": 2}

    def __init__(self, mu, covariance=None, scale_tril=None):
        super().__init__()
        _check_exactly_one(["covariance", "scale_tril"], [covariance, scale_tril])
        self.mu = mu
        self.covariance_matrix = covariance
        self.scale_tril = scale_tril
        self.add_dependency(mu)
        self.add_dependency(covariance if covariance is not None else scale_tril)

    @property
    def has_rsample(self):
        return not isinstance(self.covariance_matrix if self.covariance_matrix is not None else self.scale_tril, VariationalParameter)

    def _params(self):
        if self.covariance_matrix is not None:
            mu, cov = _as_float(self.mu, self.covariance_matrix)
            L = torch.linalg.cholesky(cov)
        else:
            mu, L = _as_float(self.mu, self.scale_tril)
        if mu.ndim == 0:
            mu = mu.expand(L.shape[-1])
        return mu, L

    def _matrix(self):
        return resolve(self.covariance_matrix if self.covariance_matrix is not None else self.scale_tril)

    @property
    def event_shape(self):
        return self._matrix().shape[-1:]

    @property
    def batch_shape(self):
        mu = resolve(self.mu)
        return torch.broadcast_shapes(mu.shape[:-1], self._matrix().shape[:-2])

    def _whiten(self, x):
        """Return (y, a, L) with y = L^-1 (x - mu), a = Sigma^-1 (x - mu)."""
        mu, L = self._params()
        diff = x - mu
        batch = torch.broadcast_shapes(diff.shape[:-1], L.shape[:-2])
        D = L.shape[-1]
        L = L.expand(*batch, D, D)
        diff = diff.expand(*batch, D)
        y = torch.linalg.solve_triangular(L, diff.unsqueeze(-1), upper=False)
        a = torch.linalg.solve_triangular(L.transpose(-2, -1), y, upper=True)
        return y.squeeze(-1), a.squeeze(-1), L

    def log_pdf(self, x):
        y, _, L = self._whiten(x)
        D = L.shape[-1]
        log_det = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
        return -0.5 * (y ** 2).sum(-1) - log_det - 0.5 * D * _LOG_2PI

    def log_pdf_grad(self, x):
        _, a, _ = self._whiten(x)
        return -a

    def log_pdf_param_grads(self, x):
        y, a, L = self._whiten(x)
        grads = {self.resolve_name("mean", self.mu): a}
        if self.covariance_matrix is not None:
            precision = torch.cholesky_inverse(L)
            grads[self.resolve_name("covariance", self.covariance_matrix)] = 0.5 * (a.unsqueeze(-1) * a.unsqueeze(-2) - precision)
        else:
            diag = torch.diagonal(L, dim1=-2, dim2=-1)
            grads[self.resolve_name("scale_tril", self.scale_tril)] = torch.tril(a.unsqueeze(-1) * y.unsqueeze(-2)) - torch.diag_embed(1 / diag)
        return grads

    def log_pdf_and_grad(self, x):
        y, a, L = self._whiten(x)
        D = L.shape[-1]
        log_det = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
        lp = -0.5 * (y ** 2).sum(-1) - log_det - 0.5 * D * _LOG_2PI
        return lp, -a

    def log_pdf_and_param_grads(self, x):
        y, a, L = self._whiten(x)
        D = L.shape[-1]
        diag = torch.diagonal(L, dim1=-2, dim2=-1)
        log_det = torch.log(diag).sum(-1)
        lp = -0.5 * (y ** 2).sum(-1) - log_det - 0.5 * D * _LOG_2PI
        grads = {self.resolve_name("mean", self.mu): a}
        if self.covariance_matrix is not None:
            precision = torch.cholesky_inverse(L)
            grads[self.resolve_name("covariance", self.covariance_matrix)] = 0.5 * (a.unsqueeze(-1) * a.unsqueeze(-2) - precision)
        else:
            grads[self.resolve_name("scale_tril", self.scale_tril)] = torch.tril(a.unsqueeze(-1) * y.unsqueeze(-2)) - torch.diag_embed(1 / diag)
        return lp, grads


    def mean(self):
        mu, L = self._params()
        return _expand(mu, (*self.batch_shape, *self.event_shape))

    def covariance(self):
        """The covariance matrix ``L L^T``, shape ``(*batch_shape, D, D)``."""
        mu, L = self._params()
        D = self.event_shape[0]
        return _expand(L @ L.transpose(-2, -1), (*self.batch_shape, D, D))

    def variance(self):
        return torch.diagonal(self.covariance(), dim1=-2, dim2=-1)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad and not self.has_rsample:
            raise NotImplementedError("Reparameterised gradients w.r.t. a variational covariance / scale_tril are not implemented.")
        mu, L = self._params()
        shape = _sample_shape(n_samples, self.batch_shape, self.event_shape)
        eps = torch.randn(shape, dtype=mu.dtype, device=mu.device)
        samples = mu + (L @ eps.unsqueeze(-1)).squeeze(-1)
        if _reparametrization_trick_grad:
            return samples, {self.resolve_name("mean", self.mu): torch.ones_like(samples)}
        return samples


class Beta(Distribution):
    r"""Beta distribution on the open interval :math:`(0, 1)`.

    The probability density function is given by:

    .. math::

        f(x \mid a, b) = \frac{x^{a - 1}(1 - x)^{b - 1}}{\mathrm{B}(a, b)} \quad \text{for } 0 < x < 1

    where :math:`\mathrm{B}(a, b) = \frac{\Gamma(a)\Gamma(b)}{\Gamma(a + b)}`.

    Parameters
    ----------
    a : float or torch.Tensor or Parameter
        First shape parameter :math:`a > 0`.
    b : float or torch.Tensor or Parameter
        Second shape parameter :math:`b > 0`.
    """

    def __init__(self, a, b):
        super().__init__(LogitTransform(low=0, high=1), ContinuousRange(0, 1), ContinuousReal())
        self.a = a
        self.b = b
        self.add_dependency(a)
        self.add_dependency(b)

    @property
    def event_shape(self):
        return ()

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.a).shape, resolve(self.b).shape)

    def log_pdf(self, x):
        a, b = _as_float(self.a, self.b)
        return torch.xlogy(a - 1, x) + torch.special.xlog1py(b - 1, -x) - (torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b))

    def log_pdf_grad(self, x):
        a, b = _as_float(self.a, self.b)
        return (a - 1) / x - (b - 1) / (1 - x)

    def log_pdf_param_grads(self, x):
        a, b = _as_float(self.a, self.b)
        grad_a = torch.log(x) - torch.digamma(a) + torch.digamma(a + b)
        grad_b = torch.log1p(-x) - torch.digamma(b) + torch.digamma(a + b)
        return {self.resolve_name("a", self.a): grad_a, self.resolve_name("b", self.b): grad_b}

    def _log_prob_unconstrained(self, x_unconstrained):
        a, b = _as_float(self.a, self.b)
        log_x = log_sigmoid(x_unconstrained)
        log_1_minus_x = log_sigmoid(-x_unconstrained)
        log_prob = a * log_x + b * log_1_minus_x - (torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b))
        return _bsum(log_prob)

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        a, b = _as_float(self.a, self.b)
        return a * torch.sigmoid(-x_unconstrained) - b * torch.sigmoid(x_unconstrained)

    def log_pdf_and_grad(self, x):
        a, b = _as_float(self.a, self.b)
        lp = torch.xlogy(a - 1, x) + torch.special.xlog1py(b - 1, -x) - (torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b))
        return lp, (a - 1) / x - (b - 1) / (1 - x)

    def log_pdf_and_param_grads(self, x):
        a, b = _as_float(self.a, self.b)
        log_x = torch.log(x)
        log_1mx = torch.log1p(-x)
        lp = (a - 1) * log_x + (b - 1) * log_1mx - (torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b))
        dig_ab = torch.digamma(a + b)
        grads = {
            self.resolve_name("a", self.a): log_x - torch.digamma(a) + dig_ab,
            self.resolve_name("b", self.b): log_1mx - torch.digamma(b) + dig_ab,
        }
        return lp, grads

    def _log_prob_and_grad_unconstrained(self, x_unconstrained):
        a, b = _as_float(self.a, self.b)
        log_x = log_sigmoid(x_unconstrained)
        log_1_minus_x = log_sigmoid(-x_unconstrained)
        lp = _bsum(a * log_x + b * log_1_minus_x - (torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b)))
        sig = torch.sigmoid(x_unconstrained)
        return lp, a * (1 - sig) - b * sig

    def cdf(self, x):
        a, b = _as_float(self.a, self.b)
        return _betainc(a, b, x)

    def cdf_param_grads(self, x):
        """Shape derivatives of the incomplete beta function by central finite differences."""
        a, b = _as_float(self.a, self.b)
        xx = torch.as_tensor(x)
        return {self.resolve_name("a", self.a): _fd_derivative(lambda t: _betainc(t, b.to(t.dtype), xx), a),
                self.resolve_name("b", self.b): _fd_derivative(lambda t: _betainc(a.to(t.dtype), t, xx), b)}


    def mean(self):
        a, b = _as_float(self.a, self.b)
        return _expand(a / (a + b), self.batch_shape)

    def variance(self):
        a, b = _as_float(self.a, self.b)
        total = a + b
        return _expand(a * b / (total ** 2 * (total + 1)), self.batch_shape)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        a, b = _as_float(self.a, self.b)
        return _sample_beta(a, b, _sample_shape(n_samples, self.batch_shape))


class Exponential(Distribution):
    r"""Exponential distribution.

    The probability density function is given by:

    .. math::

        f(x \mid \lambda) = \lambda \exp(-\lambda x) \quad \text{for } x > 0

    Parameters
    ----------
    rate : float or torch.Tensor or Parameter
        Rate parameter :math:`\lambda > 0` (mean is :math:`1/\lambda`).
    """

    has_rsample = True

    def __init__(self, rate):
        super().__init__(LogTransform(border=0, side="larger"), ContinuousPositive(), ContinuousReal())
        self.rate = rate
        self.add_dependency(rate)

    @property
    def event_shape(self):
        return ()

    @property
    def batch_shape(self):
        return resolve(self.rate).shape

    def log_pdf(self, x):
        rate = _as_float(self.rate)
        return torch.log(rate) - rate * x

    def log_pdf_grad(self, x):
        rate = _as_float(self.rate)
        return -rate * torch.ones_like(x)

    def log_pdf_param_grads(self, x):
        rate = _as_float(self.rate)
        grad_rate = 1 / rate - x
        return {self.resolve_name("rate", self.rate): grad_rate}

    def _log_prob_unconstrained(self, x_unconstrained):
        if not isinstance(self.transform, LogTransform):
            raise RuntimeError("Exponential._log_prob_unconstrained can only be used if the transform is a log transform")
        rate = _as_float(self.rate)
        z = x_unconstrained
        return _bsum(torch.log(rate) - rate * torch.exp(z) + z)

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        if not isinstance(self.transform, LogTransform):
            raise RuntimeError("Exponential._log_prob_unconstrained can only be used if the transform is a log transform")
        rate = _as_float(self.rate)
        return 1 - rate * torch.exp(x_unconstrained)

    def log_pdf_and_grad(self, x):
        rate = _as_float(self.rate)
        return torch.log(rate) - rate * x, -rate * torch.ones_like(x)

    def log_pdf_and_param_grads(self, x):
        rate = _as_float(self.rate)
        return torch.log(rate) - rate * x, {self.resolve_name("rate", self.rate): 1 / rate - x}

    def _log_prob_and_grad_unconstrained(self, x_unconstrained):
        if not isinstance(self.transform, LogTransform):
            raise RuntimeError("Exponential._log_prob_unconstrained can only be used if the transform is a log transform")
        rate = _as_float(self.rate)
        z = x_unconstrained
        rx = rate * torch.exp(z)
        return _bsum(torch.log(rate) - rx + z), 1 - rx

    def cdf(self, x):
        rate = _as_float(self.rate)
        return -torch.expm1(-rate * x)

    def icdf(self, u):
        rate = _as_float(self.rate)
        return -torch.log1p(-u) / rate

    def cdf_param_grads(self, x):
        rate = _as_float(self.rate)
        return {self.resolve_name("rate", self.rate): x * torch.exp(-rate * x)}


    def mean(self):
        return 1 / _as_float(self.rate)

    def variance(self):
        return 1 / _as_float(self.rate) ** 2

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        rate = _as_float(self.rate)
        eps = _uniform(_sample_shape(n_samples, self.batch_shape), rate.dtype, rate.device)
        log_eps = torch.log(eps)
        samples = -log_eps / rate
        if _reparametrization_trick_grad:
            grad_rate = log_eps / rate ** 2
            return samples, {self.resolve_name("rate", self.rate): grad_rate}
        return samples


class Gamma(Distribution):
    r"""Gamma distribution.

    The probability density function is parameterized by shape :math:`\alpha` and rate :math:`\beta`:

    .. math::

        f(x \mid \alpha, \beta) = \frac{\beta^\alpha}{\Gamma(\alpha)} x^{\alpha - 1} \exp(-\beta x) \quad \text{for } x > 0

    Parameters
    ----------
    alpha : float or torch.Tensor or Parameter
        Shape parameter :math:`\alpha > 0`.
    beta : float or torch.Tensor or Parameter
        Rate parameter :math:`\beta > 0` (inverse scale, mean is :math:`\alpha / \beta`).
    """

    def __init__(self, alpha, beta):
        super().__init__(LogTransform(border=0, side="larger"), ContinuousPositive(), ContinuousReal())
        self.alpha = alpha
        self.beta = beta
        self.add_dependency(alpha)
        self.add_dependency(beta)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.alpha).shape, resolve(self.beta).shape)

    def log_pdf(self, x):
        alpha, beta = _as_float(self.alpha, self.beta)
        return alpha * torch.log(beta) - torch.lgamma(alpha) + torch.xlogy(alpha - 1, x) - beta * x

    def log_pdf_grad(self, x):
        alpha, beta = _as_float(self.alpha, self.beta)
        return (alpha - 1) / x - beta

    def log_pdf_param_grads(self, x):
        alpha, beta = _as_float(self.alpha, self.beta)
        return {self.resolve_name("alpha", self.alpha): torch.log(beta) - torch.digamma(alpha) + torch.log(x),
                self.resolve_name("beta", self.beta): alpha / beta - x}

    def _log_prob_unconstrained(self, x_unconstrained):
        alpha, beta = _as_float(self.alpha, self.beta)
        z = x_unconstrained
        return _bsum(alpha * torch.log(beta) - torch.lgamma(alpha) + alpha * z - beta * torch.exp(z))

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        alpha, beta = _as_float(self.alpha, self.beta)
        return alpha - beta * torch.exp(x_unconstrained)

    def log_pdf_and_grad(self, x):
        alpha, beta = _as_float(self.alpha, self.beta)
        lp = alpha * torch.log(beta) - torch.lgamma(alpha) + torch.xlogy(alpha - 1, x) - beta * x
        return lp, (alpha - 1) / x - beta

    def log_pdf_and_param_grads(self, x):
        alpha, beta = _as_float(self.alpha, self.beta)
        log_b = torch.log(beta)
        log_x = torch.log(x)
        lp = alpha * log_b - torch.lgamma(alpha) + (alpha - 1) * log_x - beta * x
        grads = {
            self.resolve_name("alpha", self.alpha): log_b - torch.digamma(alpha) + log_x,
            self.resolve_name("beta", self.beta): alpha / beta - x,
        }
        return lp, grads

    def _log_prob_and_grad_unconstrained(self, x_unconstrained):
        alpha, beta = _as_float(self.alpha, self.beta)
        z = x_unconstrained
        bx = beta * torch.exp(z)
        lp = _bsum(alpha * torch.log(beta) - torch.lgamma(alpha) + alpha * z - bx)
        return lp, alpha - bx

    def cdf(self, x):
        alpha, beta = _as_float(self.alpha, self.beta)
        return torch.special.gammainc(alpha, beta * x)

    def sf(self, x):
        alpha, beta = _as_float(self.alpha, self.beta)
        return torch.special.gammaincc(alpha, beta * x)

    def cdf_param_grads(self, x):
        """Rate derivative in closed form; the shape derivative by a central finite difference."""
        alpha, beta = _as_float(self.alpha, self.beta)
        bx = beta * x
        pdf = torch.exp(alpha * torch.log(beta) - torch.lgamma(alpha) + torch.xlogy(alpha - 1, x) - bx)
        d_alpha = _fd_derivative(lambda a: torch.special.gammainc(a, bx.to(a.dtype)), alpha)
        return {self.resolve_name("alpha", self.alpha): d_alpha + torch.zeros_like(pdf),
                self.resolve_name("beta", self.beta): pdf * x / beta}


    def mean(self):
        alpha, beta = _as_float(self.alpha, self.beta)
        return _expand(alpha / beta, self.batch_shape)

    def variance(self):
        alpha, beta = _as_float(self.alpha, self.beta)
        return _expand(alpha / beta ** 2, self.batch_shape)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        alpha, beta = _as_float(self.alpha, self.beta)
        return _sample_gamma(alpha, beta, _sample_shape(n_samples, self.batch_shape))


class Uniform(Distribution):
    r"""Continuous uniform distribution on a bounded interval :math:`[a, b]`.

    The probability density function is given by:

    .. math::

        f(x \mid a, b) = \frac{1}{b - a} \quad \text{for } a \le x \le b

    Parameters
    ----------
    low : float or torch.Tensor or Parameter
        Lower bound :math:`a`.
    high : float or torch.Tensor or Parameter
        Upper bound :math:`b > a`.
    """

    has_rsample = True

    def __init__(self, low, high):
        super().__init__(LogitTransform(low=low, high=high), ContinuousRange(low=low, high=high), ContinuousReal())
        self.low = low
        self.high = high
        self.add_dependency(low)
        self.add_dependency(high)

    @property
    def event_shape(self):
        return ()

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.low).shape, resolve(self.high).shape)

    def _inside(self, x, low, high):
        return (x >= low) & (x <= high)

    def pdf(self, x):
        low, high = _as_float(self.low, self.high)
        return torch.where(self._inside(x, low, high), 1.0 / (high - low), torch.zeros_like(x))

    def log_pdf(self, x):
        low, high = _as_float(self.low, self.high)
        return torch.where(self._inside(x, low, high), -torch.log(high - low), torch.full_like(x, -torch.inf))

    def log_pdf_grad(self, x):
        return torch.zeros_like(x)

    def log_pdf_param_grads(self, x):
        low, high = _as_float(self.low, self.high)
        inside = self._inside(x, low, high)
        inv = torch.where(inside, 1.0 / (high - low), torch.zeros_like(x))
        return {self.resolve_name("low", self.low): inv, self.resolve_name("high", self.high): -inv}

    def _log_prob_unconstrained(self, x_unconstrained):
        # log(1/(high-low)) + log|dx/dz| = log sigmoid(z) + log sigmoid(-z): independent of the bounds.
        z = x_unconstrained
        return _bsum(log_sigmoid(z) + log_sigmoid(-z))

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        z = x_unconstrained
        return torch.sigmoid(-z) - torch.sigmoid(z)

    def cdf(self, x):
        low, high = _as_float(self.low, self.high)
        return ((x - low) / (high - low)).clamp(0, 1)

    def icdf(self, u):
        low, high = _as_float(self.low, self.high)
        return low + (high - low) * u


    def mean(self):
        low, high = _as_float(self.low, self.high)
        return _expand((low + high) / 2, self.batch_shape)

    def variance(self):
        low, high = _as_float(self.low, self.high)
        return _expand((high - low) ** 2 / 12, self.batch_shape)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        low, high = _as_float(self.low, self.high)
        u = torch.rand(_sample_shape(n_samples, self.batch_shape), dtype=low.dtype, device=low.device)
        samples = low + (high - low) * u
        if _reparametrization_trick_grad:
            return samples, {self.resolve_name("low", self.low): 1 - u, self.resolve_name("high", self.high): u}
        return samples


class InvGamma(Distribution):
    r"""Inverse-gamma distribution.

    If :math:`X \sim \mathrm{Gamma}(\alpha, \beta)`, then :math:`1/X \sim \mathrm{InvGamma}(\alpha, \beta)`.
    The probability density function is given by:

    .. math::

        f(x \mid \alpha, \beta) = \frac{\beta^\alpha}{\Gamma(\alpha)} x^{-(\alpha + 1)} \exp\left(-\frac{\beta}{x}\right) \quad \text{for } x > 0

    Parameters
    ----------
    alpha : float or torch.Tensor or Parameter
        Shape parameter :math:`\alpha > 0`.
    beta : float or torch.Tensor or Parameter
        Scale parameter :math:`\beta > 0`.
    """

    def __init__(self, alpha, beta):
        super().__init__(LogTransform(border=0, side="larger"), ContinuousPositive(), ContinuousReal())
        self.alpha = alpha
        self.beta = beta
        self.add_dependency(alpha)
        self.add_dependency(beta)

    @property
    def event_shape(self):
        return ()

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.alpha).shape, resolve(self.beta).shape)

    def log_pdf(self, x):
        alpha, beta = _as_float(self.alpha, self.beta)
        return alpha * torch.log(beta) - torch.lgamma(alpha) - (alpha + 1) * torch.log(x) - beta / x

    def log_pdf_grad(self, x):
        alpha, beta = _as_float(self.alpha, self.beta)
        return -(alpha + 1) / x + beta / x ** 2

    def log_pdf_param_grads(self, x):
        alpha, beta = _as_float(self.alpha, self.beta)
        grad_alpha = torch.log(beta) - torch.digamma(alpha) - torch.log(x)
        grad_beta = alpha / beta - 1 / x
        return {self.resolve_name("alpha", self.alpha): grad_alpha, self.resolve_name("beta", self.beta): grad_beta}

    def _log_prob_unconstrained(self, x_unconstrained):
        alpha, beta = _as_float(self.alpha, self.beta)
        z = x_unconstrained
        return _bsum(alpha * torch.log(beta) - torch.lgamma(alpha) - alpha * z - beta * torch.exp(-z))

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        alpha, beta = _as_float(self.alpha, self.beta)
        return -alpha + beta * torch.exp(-x_unconstrained)

    def cdf(self, x):
        alpha, beta = _as_float(self.alpha, self.beta)
        return torch.special.gammaincc(alpha, beta / x)


    def mean(self):
        """``beta / (alpha - 1)`` for ``alpha > 1``, ``inf`` otherwise."""
        alpha, beta = _as_float(self.alpha, self.beta)
        safe = torch.where(alpha > 1, alpha - 1, torch.ones_like(alpha))
        mean = torch.where(alpha > 1, beta / safe, torch.full_like(alpha * beta, math.inf))
        return _expand(mean, self.batch_shape)

    def variance(self):
        """``beta^2 / ((alpha - 1)^2 (alpha - 2))`` for ``alpha > 2``, ``inf`` otherwise."""
        alpha, beta = _as_float(self.alpha, self.beta)
        safe = torch.where(alpha > 2, alpha, torch.full_like(alpha, 3.0))
        variance = torch.where(alpha > 2, beta ** 2 / ((safe - 1) ** 2 * (safe - 2)), torch.full_like(alpha * beta, math.inf))
        return _expand(variance, self.batch_shape)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        alpha, beta = _as_float(self.alpha, self.beta)
        shape = _sample_shape(n_samples, self.batch_shape)
        return beta / _standard_gamma(alpha.expand(shape))


class HalfCauchy(Distribution):
    r"""Half-Cauchy distribution :math:`|\mathrm{Cauchy}(0, \gamma)|`.

    The probability density function is given by:

    .. math::

        f(x \mid \gamma) = \frac{2}{\pi \gamma \left( 1 + (x/\gamma)^2 \right)} \quad \text{for } x > 0

    Parameters
    ----------
    scale : float or torch.Tensor or Parameter
        Scale parameter :math:`\gamma > 0`.
    """

    has_rsample = True

    def __init__(self, scale):
        super().__init__(LogTransform(border=0, side="larger"), ContinuousPositive(), ContinuousReal())
        self.scale = scale
        self.add_dependency(scale)

    @property
    def event_shape(self):
        return ()

    @property
    def batch_shape(self):
        return resolve(self.scale).shape

    def log_pdf(self, x):
        scale = _as_float(self.scale)
        return math.log(2.0) - _LOG_PI - torch.log(scale) - torch.log1p((x / scale) ** 2)

    def log_pdf_grad(self, x):
        scale = _as_float(self.scale)
        return -2 * x / (scale ** 2 + x ** 2)

    def log_pdf_param_grads(self, x):
        scale = _as_float(self.scale)
        grad_scale = -1 / scale + 2 * x ** 2 / (scale * (x ** 2 + scale ** 2))
        return {self.resolve_name("scale", self.scale): grad_scale}

    def _log_prob_unconstrained(self, x_unconstrained):
        scale = _as_float(self.scale)
        z = x_unconstrained
        x = torch.exp(z)
        return _bsum(math.log(2.0) - _LOG_PI - torch.log(scale) + z - torch.log1p((x / scale) ** 2))

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        scale = _as_float(self.scale)
        x = torch.exp(x_unconstrained)
        return (scale ** 2 - x ** 2) / (scale ** 2 + x ** 2)

    def log_pdf_and_grad(self, x):
        scale = _as_float(self.scale)
        s2 = scale * scale
        x2 = x * x
        lp = math.log(2.0) - _LOG_PI - torch.log(scale) - torch.log1p(x2 / s2)
        return lp, -2 * x / (s2 + x2)

    def log_pdf_and_param_grads(self, x):
        scale = _as_float(self.scale)
        s2 = scale * scale
        x2 = x * x
        lp = math.log(2.0) - _LOG_PI - torch.log(scale) - torch.log1p(x2 / s2)
        grad_scale = -1 / scale + 2 * x2 / (scale * (x2 + s2))
        return lp, {self.resolve_name("scale", self.scale): grad_scale}

    def _log_prob_and_grad_unconstrained(self, x_unconstrained):
        scale = _as_float(self.scale)
        z = x_unconstrained
        s2 = scale * scale
        x2 = torch.exp(2.0 * z)
        lp = _bsum(math.log(2.0) - _LOG_PI - torch.log(scale) + z - torch.log1p(x2 / s2))
        return lp, (s2 - x2) / (s2 + x2)

    def cdf(self, x):
        scale = _as_float(self.scale)
        return 2 / math.pi * torch.atan(x / scale)

    def icdf(self, u):
        scale = _as_float(self.scale)
        return scale * torch.tan(math.pi / 2 * u)


    def mean(self):
        raise ValueError("The half-Cauchy distribution has no finite mean.")

    def variance(self):
        raise ValueError("The half-Cauchy distribution has no finite variance.")

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        scale = _as_float(self.scale)
        u = torch.rand(_sample_shape(n_samples, self.batch_shape), dtype=scale.dtype, device=scale.device)
        unit = torch.tan(math.pi / 2 * u)
        samples = scale * unit
        if _reparametrization_trick_grad:
            return samples, {self.resolve_name("scale", self.scale): unit}
        return samples


class Cauchy(Distribution):
    r"""Cauchy (Lorentz) distribution.

    The probability density function is given by:

    .. math::

        f(x \mid \mu, \gamma) = \frac{1}{\pi \gamma \left( 1 + ((x - \mu)/\gamma)^2 \right)}

    Parameters
    ----------
    mu : float or torch.Tensor or Parameter
        Location parameter :math:`\mu`.
    scale : float or torch.Tensor or Parameter
        Scale parameter :math:`\gamma > 0`.
    """

    has_rsample = True

    def __init__(self, mu, scale):
        super().__init__()
        self.mu = mu
        self.scale = scale
        self.add_dependency(mu)
        self.add_dependency(scale)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.mu).shape, resolve(self.scale).shape)

    def log_pdf(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        return -_LOG_PI - torch.log(scale) - torch.log1p(((x - mu) / scale) ** 2)

    def log_pdf_grad(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        diff = x - mu
        return -2 * diff / (scale ** 2 + diff ** 2)

    def log_pdf_param_grads(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        diff = x - mu
        denom = scale ** 2 + diff ** 2
        return {self.resolve_name("mean", self.mu): 2 * diff / denom,
                self.resolve_name("scale", self.scale): -1 / scale + 2 * diff ** 2 / (scale * denom)}

    def log_pdf_and_grad(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        diff = x - mu
        s2 = scale * scale
        d2 = diff * diff
        lp = -_LOG_PI - torch.log(scale) - torch.log1p(d2 / s2)
        return lp, -2 * diff / (s2 + d2)

    def log_pdf_and_param_grads(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        diff = x - mu
        s2 = scale * scale
        d2 = diff * diff
        denom = s2 + d2
        lp = -_LOG_PI - torch.log(scale) - torch.log1p(d2 / s2)
        return lp, {
            self.resolve_name("mean", self.mu): 2 * diff / denom,
            self.resolve_name("scale", self.scale): -1 / scale + 2 * d2 / (scale * denom),
        }

    def cdf(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        return 0.5 + torch.atan((x - mu) / scale) / math.pi

    def icdf(self, u):
        mu, scale = _as_float(self.mu, self.scale)
        return mu + scale * torch.tan(math.pi * (u - 0.5))

    def cdf_param_grads(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        t = (x - mu) / scale
        dens = 1 / (math.pi * (1 + t ** 2))
        return {self.resolve_name("mean", self.mu): -dens / scale, self.resolve_name("scale", self.scale): -dens * t / scale}


    def mean(self):
        raise ValueError("The Cauchy distribution has no mean.")

    def variance(self):
        raise ValueError("The Cauchy distribution has no variance.")

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        mu, scale = _as_float(self.mu, self.scale)
        u = _uniform(_sample_shape(n_samples, self.batch_shape), mu.dtype, mu.device)
        unit = torch.tan(math.pi * (u - 0.5))
        samples = mu + scale * unit
        if _reparametrization_trick_grad:
            return samples, {self.resolve_name("mean", self.mu): torch.ones_like(unit), self.resolve_name("scale", self.scale): unit}
        return samples


class Laplace(Distribution):
    r"""Laplace (double-exponential) distribution.

    The probability density function is given by:

    .. math::

        f(x \mid \mu, b) = \frac{1}{2b} \exp\left( -\frac{|x - \mu|}{b} \right)

    Parameters
    ----------
    mu : float or torch.Tensor or Parameter
        Location parameter :math:`\mu`.
    scale : float or torch.Tensor or Parameter
        Scale parameter :math:`b > 0` (variance is :math:`2b^2`).
    """

    has_rsample = True

    def __init__(self, mu, scale):
        super().__init__()
        self.mu = mu
        self.scale = scale
        self.add_dependency(mu)
        self.add_dependency(scale)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.mu).shape, resolve(self.scale).shape)

    def log_pdf(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        return -math.log(2.0) - torch.log(scale) - (x - mu).abs() / scale

    def log_pdf_grad(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        return -torch.sign(x - mu) / scale

    def log_pdf_param_grads(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        diff = x - mu
        return {self.resolve_name("mean", self.mu): torch.sign(diff) / scale,
                self.resolve_name("scale", self.scale): -1 / scale + diff.abs() / scale ** 2}

    def log_pdf_and_grad(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        diff = x - mu
        inv_scale = 1.0 / scale
        lp = -math.log(2.0) - torch.log(scale) - diff.abs() * inv_scale
        return lp, -torch.sign(diff) * inv_scale

    def log_pdf_and_param_grads(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        diff = x - mu
        abs_diff = diff.abs()
        inv_scale = 1.0 / scale
        lp = -math.log(2.0) - torch.log(scale) - abs_diff * inv_scale
        grads = {
            self.resolve_name("mean", self.mu): torch.sign(diff) * inv_scale,
            self.resolve_name("scale", self.scale): (abs_diff * inv_scale - 1.0) * inv_scale,
        }
        return lp, grads

    def cdf(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        t = (x - mu) / scale
        return 0.5 - 0.5 * torch.sign(t) * torch.expm1(-t.abs())

    def icdf(self, u):
        mu, scale = _as_float(self.mu, self.scale)
        v = u - 0.5
        return mu - scale * torch.sign(v) * torch.log1p(-2 * v.abs())

    def cdf_param_grads(self, x):
        mu, scale = _as_float(self.mu, self.scale)
        t = (x - mu) / scale
        dens = 0.5 * torch.exp(-t.abs())
        return {self.resolve_name("mean", self.mu): -dens / scale, self.resolve_name("scale", self.scale): -dens * t / scale}


    def mean(self):
        mu, scale = _as_float(self.mu, self.scale)
        return _expand(mu, self.batch_shape)

    def variance(self):
        mu, scale = _as_float(self.mu, self.scale)
        return _expand(2 * scale ** 2, self.batch_shape)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        mu, scale = _as_float(self.mu, self.scale)
        u = _uniform(_sample_shape(n_samples, self.batch_shape), mu.dtype, mu.device)
        v = u - 0.5
        unit = -torch.sign(v) * torch.log1p(-2 * v.abs())
        samples = mu + scale * unit
        if _reparametrization_trick_grad:
            return samples, {self.resolve_name("mean", self.mu): torch.ones_like(unit), self.resolve_name("scale", self.scale): unit}
        return samples


class StudentT(Distribution):
    r"""Student's t-distribution.

    The probability density function is given by:

    .. math::

        f(x \mid \nu, \mu, \sigma) = \frac{\Gamma((\nu + 1)/2)}{\Gamma(\nu/2)\sqrt{\pi\nu}\sigma} \left( 1 + \frac{1}{\nu}\left(\frac{x - \mu}{\sigma}\right)^2 \right)^{-(\nu + 1)/2}

    Parameters
    ----------
    nu : float or torch.Tensor or Parameter
        Degrees of freedom :math:`\nu > 0`.
    mu : float or torch.Tensor or Parameter, default 0.0
        Location parameter :math:`\mu`.
    sigma : float or torch.Tensor or Parameter, default 1.0
        Scale parameter :math:`\sigma > 0`.
    """

    def __init__(self, nu, mu=0.0, sigma=1.0):
        super().__init__()
        self.nu = nu
        self.mu = mu
        self.sigma = sigma
        self.add_dependency(nu)
        self.add_dependency(mu)
        self.add_dependency(sigma)

    @property
    def has_rsample(self):
        return not isinstance(self.nu, VariationalParameter)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.nu).shape, resolve(self.mu).shape, resolve(self.sigma).shape)

    def log_pdf(self, x):
        nu, mu, sigma = _as_float(self.nu, self.mu, self.sigma)
        t = (x - mu) / sigma
        return (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * math.pi)
                - torch.log(sigma) - (nu + 1) / 2 * torch.log1p(t ** 2 / nu))

    def log_pdf_grad(self, x):
        nu, mu, sigma = _as_float(self.nu, self.mu, self.sigma)
        diff = x - mu
        return -(nu + 1) * diff / (nu * sigma ** 2 + diff ** 2)

    def log_pdf_param_grads(self, x):
        nu, mu, sigma = _as_float(self.nu, self.mu, self.sigma)
        diff = x - mu
        t2 = (diff / sigma) ** 2
        grad_nu = (0.5 * torch.digamma((nu + 1) / 2) - 0.5 * torch.digamma(nu / 2) - 0.5 / nu
                   - 0.5 * torch.log1p(t2 / nu) + (nu + 1) * t2 / (2 * nu * (nu + t2)))
        grad_mu = (nu + 1) * diff / (nu * sigma ** 2 + diff ** 2)
        grad_sigma = -1 / sigma + (nu + 1) * t2 / (sigma * (nu + t2))
        return {self.resolve_name("nu", self.nu): grad_nu, self.resolve_name("mean", self.mu): grad_mu,
                self.resolve_name("sigma", self.sigma): grad_sigma}

    def log_pdf_and_grad(self, x):
        nu, mu, sigma = _as_float(self.nu, self.mu, self.sigma)
        diff = x - mu
        sigma2 = sigma * sigma
        t2 = (diff * diff) / sigma2
        lp = (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * math.pi)
              - torch.log(sigma) - 0.5 * (nu + 1) * torch.log1p(t2 / nu))
        grad = -(nu + 1) * diff / (nu * sigma2 + diff * diff)
        return lp, grad

    def log_pdf_and_param_grads(self, x):
        nu, mu, sigma = _as_float(self.nu, self.mu, self.sigma)
        diff = x - mu
        sigma2 = sigma * sigma
        t2 = (diff * diff) / sigma2
        log1p_term = torch.log1p(t2 / nu)
        lp = (torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * math.pi)
              - torch.log(sigma) - 0.5 * (nu + 1) * log1p_term)
        grad_nu = (0.5 * torch.digamma((nu + 1) / 2) - 0.5 * torch.digamma(nu / 2) - 0.5 / nu
                   - 0.5 * log1p_term + (nu + 1) * t2 / (2 * nu * (nu + t2)))
        grad_mu = (nu + 1) * diff / (nu * sigma2 + diff * diff)
        grad_sigma = -1 / sigma + (nu + 1) * t2 / (sigma * (nu + t2))
        return lp, {self.resolve_name("nu", self.nu): grad_nu, self.resolve_name("mean", self.mu): grad_mu,
                    self.resolve_name("sigma", self.sigma): grad_sigma}

    @staticmethod
    def _std_cdf(t, nu):
        tail = 0.5 * _betainc(nu / 2, torch.full_like(nu, 0.5), nu / (nu + t ** 2))
        return torch.where(t > 0, 1 - tail, tail)

    def cdf(self, x):
        nu, mu, sigma = _as_float(self.nu, self.mu, self.sigma)
        return self._std_cdf((x - mu) / sigma, nu)

    def cdf_param_grads(self, x):
        """Location and scale derivatives in closed form; the degrees-of-freedom derivative by a central finite difference."""
        nu, mu, sigma = _as_float(self.nu, self.mu, self.sigma)
        t = (x - mu) / sigma
        pdf = torch.exp(self.log_pdf(x))
        d_nu = _fd_derivative(lambda n: self._std_cdf(t.to(n.dtype), n), nu)
        return {self.resolve_name("nu", self.nu): d_nu + torch.zeros_like(pdf),
                self.resolve_name("mean", self.mu): -pdf, self.resolve_name("sigma", self.sigma): -pdf * t}


    def mean(self):
        """``mu`` for ``nu > 1``, ``nan`` otherwise (the mean does not exist)."""
        nu, mu, sigma = _as_float(self.nu, self.mu, self.sigma)
        mu = _expand(mu, self.batch_shape)
        return torch.where(_expand(nu, self.batch_shape) > 1, mu, torch.full_like(mu, math.nan))

    def variance(self):
        """``sigma^2 nu / (nu - 2)`` for ``nu > 2``, ``inf`` for ``1 < nu <= 2`` and ``nan`` for ``nu <= 1``."""
        nu, mu, sigma = _as_float(self.nu, self.mu, self.sigma)
        nu, sigma = _expand(nu, self.batch_shape), _expand(sigma, self.batch_shape)
        finite = sigma ** 2 * nu / torch.where(nu > 2, nu - 2, torch.ones_like(nu))
        return torch.where(nu > 2, finite, torch.where(nu > 1, torch.full_like(nu, math.inf), torch.full_like(nu, math.nan)))

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad and not self.has_rsample:
            raise self._no_reparam()
        nu, mu, sigma = _as_float(self.nu, self.mu, self.sigma)
        shape = _sample_shape(n_samples, self.batch_shape)
        z = torch.randn(shape, dtype=mu.dtype, device=mu.device)
        chi2 = 2 * _standard_gamma((nu / 2).expand(shape))
        unit = z / torch.sqrt(chi2 / nu)
        samples = mu + sigma * unit
        if _reparametrization_trick_grad:
            return samples, {self.resolve_name("mean", self.mu): torch.ones_like(unit), self.resolve_name("sigma", self.sigma): unit}
        return samples


class Dirichlet(Distribution):
    r"""Dirichlet distribution on the probability simplex.

    For :math:`\mathbf{x} = (x_1, \dots, x_K)` such that :math:`x_k \ge 0` and :math:`\sum_{k=1}^K x_k = 1`:

    .. math::

        f(\mathbf{x} \mid \boldsymbol{\alpha}) = \frac{1}{\mathrm{B}(\boldsymbol{\alpha})} \prod_{k=1}^K x_k^{\alpha_k - 1}

    where :math:`\mathrm{B}(\boldsymbol{\alpha}) = \frac{\prod_{k=1}^K \Gamma(\alpha_k)}{\Gamma\left(\sum_{k=1}^K \alpha_k\right)}`.

    Parameters
    ----------
    alpha : torch.Tensor or Parameter
        Concentration parameters :math:`\boldsymbol{\alpha}`, shape ``(..., K)`` with positive entries.
    """

    _param_event_ndims = {"alpha": 1}

    def __init__(self, alpha):
        super().__init__(transform=StickBreakingTransform(), state_space=ContinuousSimplex(), transformed_state_space=ContinuousReal())
        self.alpha = alpha
        self.add_dependency(alpha)

    @property
    def event_shape(self):
        return resolve(self.alpha).shape[-1:]

    @property
    def batch_shape(self):
        return resolve(self.alpha).shape[:-1]

    def _log_norm(self, alpha):
        return torch.lgamma(alpha).sum(-1) - torch.lgamma(alpha.sum(-1))

    def log_pdf(self, x):
        alpha = _as_float(self.alpha)
        return torch.xlogy(alpha - 1, x).sum(-1) - self._log_norm(alpha)

    def log_pdf_grad(self, x):
        alpha = _as_float(self.alpha)
        return (alpha - 1) / x

    def log_pdf_param_grads(self, x):
        alpha = _as_float(self.alpha)
        digamma_alpha = torch.digamma(alpha)
        digamma_alpha_sum = torch.digamma(alpha.sum(-1, keepdim=True))
        grad_alpha = x.log() - digamma_alpha + digamma_alpha_sum
        return {self.resolve_name("alpha", self.alpha): grad_alpha}

    def _log_prob_unconstrained(self, x_unconstrained):
        alpha = _as_float(self.alpha)
        log_x = self.transform.log_simplex(x_unconstrained)
        log_prob = ((alpha - 1) * log_x).sum(-1) - self._log_norm(alpha)
        return _bsum(log_prob) + self.transform.log_abs_det_jacobian(x_unconstrained)

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        alpha = _as_float(self.alpha)
        z = x_unconstrained
        a1 = alpha - 1
        batch = torch.broadcast_shapes(a1.shape[:-1], z.shape[:-1])
        a1 = a1.expand(*batch, a1.shape[-1])
        y = torch.sigmoid(z - StickBreakingTransform._offset(z))
        # sum_{i>k} (alpha_i - 1)
        tail = torch.flip(torch.cumsum(torch.flip(a1, dims=[-1]), dim=-1), dims=[-1])[..., 1:]
        grad = a1[..., :-1] * (1 - y) - y * tail
        return grad + self.transform.grad_log_abs_det_jacobian(z)

    def log_pdf_and_grad(self, x):
        alpha = _as_float(self.alpha)
        a1 = alpha - 1
        lp = torch.xlogy(a1, x).sum(-1) - self._log_norm(alpha)
        return lp, a1 / x

    def log_pdf_and_param_grads(self, x):
        alpha = _as_float(self.alpha)
        log_x = torch.log(x)
        lp = ((alpha - 1) * log_x).sum(-1) - self._log_norm(alpha)
        grad_alpha = log_x - torch.digamma(alpha) + torch.digamma(alpha.sum(-1, keepdim=True))
        return lp, {self.resolve_name("alpha", self.alpha): grad_alpha}

    def _log_prob_and_grad_unconstrained(self, x_unconstrained):
        alpha = _as_float(self.alpha)
        z = x_unconstrained
        a1 = alpha - 1
        offset = StickBreakingTransform._offset(z)
        shifted = z - offset
        log_y = log_sigmoid(shifted)
        log_1my = log_sigmoid(-shifted)
        # Reuses log_y, log_1my for both log_simplex and log_abs_det_jacobian
        cum = torch.cumsum(log_1my, dim=-1)
        zeros = torch.zeros_like(cum[..., :1])
        prefix = torch.cat([zeros, cum[..., :-1]], dim=-1)
        log_x = torch.cat([log_y + prefix, cum[..., -1:]], dim=-1)
        log_prob = (a1 * log_x).sum(-1) - self._log_norm(alpha)
        log_det = _bsum((log_y + log_1my + prefix).sum(-1))
        batch = torch.broadcast_shapes(a1.shape[:-1], z.shape[:-1])
        a1_b = a1.expand(*batch, a1.shape[-1])
        y = torch.sigmoid(shifted)
        tail = torch.flip(torch.cumsum(torch.flip(a1_b, dims=[-1]), dim=-1), dims=[-1])[..., 1:]
        # grad of log_det = (1 - y) - y * (K - 1 - k)
        k_tail = torch.arange(z.shape[-1], 0, -1, dtype=z.dtype, device=z.device)
        grad = (a1_b[..., :-1] + 1) * (1 - y) - y * (tail + k_tail)
        return _bsum(log_prob) + log_det, grad


    def mean(self):
        alpha = _as_float(self.alpha)
        return alpha / alpha.sum(-1, keepdim=True)

    def variance(self):
        return torch.diagonal(self.covariance(), dim1=-2, dim2=-1)

    def covariance(self):
        """``(diag(m) - m m^T) / (alpha_0 + 1)`` with ``m = alpha / alpha_0``, shape ``(*batch_shape, K, K)``."""
        alpha = _as_float(self.alpha)
        total = alpha.sum(-1, keepdim=True)
        m = alpha / total
        return (torch.diag_embed(m) - m.unsqueeze(-1) * m.unsqueeze(-2)) / (total.unsqueeze(-1) + 1)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        alpha = _as_float(self.alpha)
        g = _standard_gamma(alpha.expand(_sample_shape(n_samples, self.batch_shape, self.event_shape)))
        return g / g.sum(-1, keepdim=True)


class LKJCholesky(Distribution):
    r"""LKJ distribution over Cholesky factors of correlation matrices.

    For a :math:`D \times D` lower-triangular Cholesky factor :math:`\mathbf{L}` with positive diagonal
    and unit-norm rows (:math:`\mathbf{L}\mathbf{L}^\top` is a correlation matrix):

    .. math::

        p(\mathbf{L} \mid \eta) \propto \prod_{i=2}^D L_{ii}^{D - i + 2\eta - 2}

    Parameters
    ----------
    dim : int
        Dimension :math:`D \ge 2` of the correlation matrix.
    eta : float or torch.Tensor or Parameter, default 1.0
        Shape parameter :math:`\eta > 0`. When :math:`\eta = 1`, the distribution is uniform
        over correlation matrices; :math:`\eta > 1` concentrates density toward the identity.
    """

    def __init__(self, dim, eta=1.0):
        dim = int(dim)
        if dim < 2:
            raise ValueError("LKJCholesky needs dim >= 2.")
        super().__init__(CorrCholeskyTransform(dim), ContinuousCorrCholesky(), ContinuousReal())
        self.dim = dim
        self.eta = eta
        self.add_dependency(eta)

    @property
    def event_shape(self):
        return (self.dim, self.dim)

    @property
    def batch_shape(self):
        return resolve(self.eta).shape

    def _coefficients(self, eta):
        i = torch.arange(1, self.dim, dtype=eta.dtype, device=eta.device)
        return 2 * (eta.unsqueeze(-1) - 1) + (self.dim - 1 - i)

    def _log_norm(self, eta):
        dm1 = self.dim - 1
        alpha = eta + 0.5 * dm1
        return 0.5 * dm1 * _LOG_PI + _mvlgamma(alpha - 0.5, dm1) - dm1 * torch.lgamma(alpha)

    def log_pdf(self, x):
        eta = _as_float(self.eta)
        diag = torch.diagonal(x, dim1=-2, dim2=-1)[..., 1:]
        return (self._coefficients(eta) * torch.log(diag)).sum(-1) - self._log_norm(eta)

    def log_pdf_grad(self, x):
        eta = _as_float(self.eta)
        diag = torch.diagonal(x, dim1=-2, dim2=-1)
        coef = torch.cat([torch.zeros_like(eta).unsqueeze(-1), self._coefficients(eta)], dim=-1)
        return torch.diag_embed(coef / diag)

    def log_pdf_param_grads(self, x):
        eta = _as_float(self.eta)
        dm1 = self.dim - 1
        alpha = eta + 0.5 * dm1
        diag = torch.diagonal(x, dim1=-2, dim2=-1)[..., 1:]
        d_norm = _mvdigamma(alpha - 0.5, dm1) - dm1 * torch.digamma(alpha)
        return {self.resolve_name("eta", self.eta): 2 * torch.log(diag).sum(-1) - d_norm}

    def _log_prob_unconstrained(self, x_unconstrained):
        eta = _as_float(self.eta)
        z = x_unconstrained
        T = self.transform
        ell = T._to_matrix(_log1m_tanh_sq(z))
        log_diag = 0.5 * ell.sum(-1)[..., 1:]  # log L_ii, i >= 1
        log_prob = (self._coefficients(eta) * log_diag).sum(-1) - self._log_norm(eta)
        return _bsum(log_prob) + T.log_abs_det_jacobian(z)

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        eta = _as_float(self.eta)
        z = x_unconstrained
        rows, cols = self.transform._indices(z.device)
        coef = self._coefficients(eta)[..., rows - 1]
        return -torch.tanh(z) * (coef + (rows - cols + 1).to(z.dtype))

    def log_pdf_and_grad(self, x):
        eta = _as_float(self.eta)
        diag = torch.diagonal(x, dim1=-2, dim2=-1)
        coefs = self._coefficients(eta)
        lp = (coefs * torch.log(diag[..., 1:])).sum(-1) - self._log_norm(eta)
        coef_full = torch.cat([torch.zeros_like(eta).unsqueeze(-1), coefs], dim=-1)
        return lp, torch.diag_embed(coef_full / diag)

    def log_pdf_and_param_grads(self, x):
        eta = _as_float(self.eta)
        dm1 = self.dim - 1
        alpha = eta + 0.5 * dm1
        log_diag = torch.log(torch.diagonal(x, dim1=-2, dim2=-1)[..., 1:])
        lp = (self._coefficients(eta) * log_diag).sum(-1) - self._log_norm(eta)
        d_norm = _mvdigamma(alpha - 0.5, dm1) - dm1 * torch.digamma(alpha)
        return lp, {self.resolve_name("eta", self.eta): 2 * log_diag.sum(-1) - d_norm}

    def _log_prob_and_grad_unconstrained(self, x_unconstrained):
        eta = _as_float(self.eta)
        z = x_unconstrained
        T = self.transform
        rows, cols = T._indices(z.device)
        coefs_all = self._coefficients(eta)
        ell_flat = _log1m_tanh_sq(z)
        ell = T._to_matrix(ell_flat)
        log_diag = 0.5 * ell.sum(-1)[..., 1:]
        log_prob = (coefs_all * log_diag).sum(-1) - self._log_norm(eta)
        weights = (rows - cols + 1).to(z.dtype)
        log_det = _bsum((0.5 * weights * ell_flat).sum(-1))
        coef = coefs_all[..., rows - 1]
        grad = -torch.tanh(z) * (coef + weights)
        return _bsum(log_prob) + log_det, grad

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        """Onion method (Lewandowski, Kurowicka & Joe, 2009)."""
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        eta = _as_float(self.eta)
        D = self.dim
        batch = (n_samples, *self.batch_shape)
        # Row k >= 1: squared norm of its off-diagonal part ~ Beta(k / 2, eta + (D - 2) / 2 - (k - 1) / 2).
        # (Row 0 has no off-diagonal part; its draw is discarded.)
        marginal = eta + 0.5 * (D - 2)
        k = torch.arange(D, dtype=eta.dtype, device=eta.device).clamp(min=1)
        conc1 = (0.5 * k).expand(*batch, D)
        conc0 = (marginal.unsqueeze(-1) - 0.5 * (k - 1)).expand(*batch, D)
        y = _sample_beta(conc1, conc0, (*batch, D)).unsqueeze(-1)
        u = torch.tril(torch.randn(*batch, D, D, dtype=eta.dtype, device=eta.device), diagonal=-1)
        norm = u.norm(dim=-1, keepdim=True)
        u = u / torch.where(norm > 0, norm, torch.ones_like(norm))
        w = torch.sqrt(y) * u
        diag = (1 - (w ** 2).sum(-1)).clamp(min=torch.finfo(eta.dtype).tiny).sqrt()
        return w + torch.diag_embed(diag)


def _spd_parts(X):
    """Cholesky factor, inverse and log-determinant of SPD matrices."""
    L = torch.linalg.cholesky(X)
    inv = torch.cholesky_inverse(L)
    logdet = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
    return L, inv, logdet


def _bartlett(df, shape, D, dtype, device):
    """Lower-triangular Bartlett factor ``A`` with ``A A^T ~ Wishart(df, I)``."""
    i = torch.arange(D, dtype=dtype, device=device)
    chi2 = 2 * _standard_gamma((0.5 * (df.unsqueeze(-1) - i)).expand(*shape, D))
    A = torch.tril(torch.randn(*shape, D, D, dtype=dtype, device=device), diagonal=-1)
    return A + torch.diag_embed(torch.sqrt(chi2))


class _WishartFamily(Distribution):
    """Shared parameter handling of :class:`Wishart` and :class:`InverseWishart`."""

    _param_event_ndims = {"scale": 2, "scale_tril": 2}

    def __init__(self, df, scale=None, scale_tril=None):
        _check_exactly_one(["scale", "scale_tril"], [scale, scale_tril])
        D = resolve(scale if scale is not None else scale_tril).shape[-1]
        super().__init__(PositiveDefiniteTransform(D), ContinuousPositiveDefinite(), ContinuousReal())
        self.dim = D
        self.df = df
        self.scale = scale
        self.scale_tril = scale_tril
        self.add_dependency(df)
        self.add_dependency(scale if scale is not None else scale_tril)

    @property
    def event_shape(self):
        return (self.dim, self.dim)

    @property
    def batch_shape(self):
        matrix = resolve(self.scale if self.scale is not None else self.scale_tril)
        return torch.broadcast_shapes(resolve(self.df).shape, matrix.shape[:-2])

    def _params(self):
        """(df, L_S, S^-1, log det S)."""
        if self.scale is not None:
            df, S = _as_float(self.df, self.scale)
            L, S_inv, logdet = _spd_parts(S)
        else:
            df, L = _as_float(self.df, self.scale_tril)
            S_inv = torch.cholesky_inverse(L)
            logdet = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
        return df, L, S_inv, logdet

    def _log_mvgamma(self, df):
        return _mvlgamma(0.5 * df, self.dim)

    def _matrix_grads(self, grad_scale, L):
        """Return the param-grad entry for ``scale`` (full symmetric) or ``scale_tril``."""
        if self.scale is not None:
            return {self.resolve_name("scale", self.scale): grad_scale}
        return {self.resolve_name("scale_tril", self.scale_tril): torch.tril(2 * grad_scale @ L)}

    def _no_rsample(self, flag):
        if flag:
            raise self._no_reparam()


class Wishart(_WishartFamily):
    r"""Wishart distribution over :math:`D \times D` symmetric positive-definite matrices.

    The probability density function for a :math:`D \times D` SPD matrix :math:`\mathbf{X}` is:

    .. math::

        f(\mathbf{X} \mid \nu, \mathbf{S}) = \frac{|\mathbf{X}|^{(\nu - D - 1)/2} \exp\left( -\frac{1}{2}\mathrm{tr}(\mathbf{S}^{-1}\mathbf{X}) \right)}{2^{\nu D/2} |\mathbf{S}|^{\nu/2} \Gamma_D(\nu/2)}

    Parameters
    ----------
    df : float or torch.Tensor or Parameter
        Degrees of freedom :math:`\nu > D - 1`.
    scale : torch.Tensor or Parameter, optional
        Scale matrix :math:`\mathbf{S}`, shape ``(..., D, D)``. Exactly one of ``scale`` or ``scale_tril`` must be given.
    scale_tril : torch.Tensor or Parameter, optional
        Lower-triangular Cholesky factor :math:`\mathbf{L}` of the scale matrix such that :math:`\mathbf{S} = \mathbf{L}\mathbf{L}^\top`.
        Exactly one of ``scale`` or ``scale_tril`` must be given.
    """

    def log_pdf(self, x):
        df, _, S_inv, logdet_S = self._params()
        _, _, logdet_X = _spd_parts(x)
        D = self.dim
        trace = (S_inv * x).sum((-2, -1))
        return (0.5 * (df - D - 1) * logdet_X - 0.5 * trace - 0.5 * df * D * math.log(2.0)
                - 0.5 * df * logdet_S - self._log_mvgamma(df))

    def log_pdf_grad(self, x):
        df, _, S_inv, _ = self._params()
        _, X_inv, _ = _spd_parts(x)
        return 0.5 * (df - self.dim - 1)[..., None, None] * X_inv - 0.5 * S_inv

    def log_pdf_param_grads(self, x):
        df, L, S_inv, logdet_S = self._params()
        _, _, logdet_X = _spd_parts(x)
        D = self.dim
        grad_df = 0.5 * logdet_X - 0.5 * D * math.log(2.0) - 0.5 * logdet_S - 0.5 * _mvdigamma(0.5 * df, D)
        grad_scale = 0.5 * S_inv @ x @ S_inv - 0.5 * df[..., None, None] * S_inv
        grads = {self.resolve_name("df", self.df): grad_df}
        grads.update(self._matrix_grads(grad_scale, L))
        return grads

    def _log_prob_unconstrained(self, x_unconstrained):
        df, L_S, _, logdet_S = self._params()
        T = self.transform
        L = T.cholesky(x_unconstrained)
        D = self.dim
        diag_z = torch.log(torch.diagonal(L, dim1=-2, dim2=-1))
        batch = torch.broadcast_shapes(L.shape[:-2], L_S.shape[:-2])
        A = torch.linalg.solve_triangular(L_S.expand(*batch, D, D), L.expand(*batch, D, D), upper=False)
        log_prob = ((df - D - 1)[..., None] * diag_z).sum(-1) - 0.5 * (A ** 2).sum((-2, -1)) \
            - 0.5 * df * D * math.log(2.0) - 0.5 * df * logdet_S - self._log_mvgamma(df)
        return _bsum(log_prob) + T.log_abs_det_jacobian(x_unconstrained)

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        df, _, S_inv, _ = self._params()
        T = self.transform
        z = x_unconstrained
        L = T.cholesky(z)
        rows, cols = T._indices(z.device)
        bar_L = -(S_inv @ L)[..., rows, cols]
        grad = torch.where(rows == cols, bar_L * L[..., rows, cols], bar_L)
        diag = torch.where(rows == cols, torch.ones((), dtype=z.dtype, device=z.device), torch.zeros((), dtype=z.dtype, device=z.device))
        return grad + (df - self.dim - 1)[..., None] * diag + T.grad_log_abs_det_jacobian(z)


    def mean(self):
        """``df * scale``."""
        df, L, _, _ = self._params()
        df = df[..., None, None] if df.ndim else df
        return df * (L @ L.transpose(-2, -1))

    def variance(self):
        """Elementwise variances ``df (S_ij^2 + S_ii S_jj)``."""
        df, L, _, _ = self._params()
        S = L @ L.transpose(-2, -1)
        diagonal = torch.diagonal(S, dim1=-2, dim2=-1)
        df = df[..., None, None] if df.ndim else df
        return df * (S ** 2 + diagonal.unsqueeze(-1) * diagonal.unsqueeze(-2))

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        """Bartlett decomposition: ``X = L_S A A^T L_S^T``."""
        self._no_rsample(_reparametrization_trick_grad)
        df, L, _, _ = self._params()
        shape = (n_samples, *self.batch_shape)
        A = _bartlett(df.expand(shape), shape, self.dim, df.dtype, df.device)
        B = L @ A
        return B @ B.transpose(-2, -1)


class InverseWishart(_WishartFamily):
    r"""Inverse-Wishart distribution over :math:`D \times D` symmetric positive-definite matrices.

    If :math:`\mathbf{X} \sim \mathrm{Wishart}(\nu, \mathbf{S}^{-1})`, then :math:`\mathbf{X}^{-1} \sim \mathrm{InverseWishart}(\nu, \mathbf{S})`.
    The probability density function is:

    .. math::

        f(\mathbf{X} \mid \nu, \boldsymbol{\Psi}) = \frac{|\boldsymbol{\Psi}|^{\nu/2} |\mathbf{X}|^{-(\nu + D + 1)/2} \exp\left( -\frac{1}{2}\mathrm{tr}(\boldsymbol{\Psi}\mathbf{X}^{-1}) \right)}{2^{\nu D/2} \Gamma_D(\nu/2)}

    Parameters
    ----------
    df : float or torch.Tensor or Parameter
        Degrees of freedom :math:`\nu > D - 1`.
    scale : torch.Tensor or Parameter, optional
        Scale matrix :math:`\boldsymbol{\Psi}`, shape ``(..., D, D)``. Exactly one of ``scale`` or ``scale_tril`` must be given.
    scale_tril : torch.Tensor or Parameter, optional
        Lower-triangular Cholesky factor :math:`\mathbf{L}` such that :math:`\boldsymbol{\Psi} = \mathbf{L}\mathbf{L}^\top`.
        Exactly one of ``scale`` or ``scale_tril`` must be given.
    """

    def log_pdf(self, x):
        df, _, S, logdet_S = self._scale_params()
        _, X_inv, logdet_X = _spd_parts(x)
        D = self.dim
        trace = (S * X_inv).sum((-2, -1))
        return (0.5 * df * logdet_S - 0.5 * df * D * math.log(2.0) - self._log_mvgamma(df)
                - 0.5 * (df + D + 1) * logdet_X - 0.5 * trace)

    def _scale_params(self):
        """(df, L_S, S, log det S)."""
        df, L, _, logdet = self._params()
        return df, L, L @ L.transpose(-2, -1), logdet

    def log_pdf_grad(self, x):
        df, _, S, _ = self._scale_params()
        _, X_inv, _ = _spd_parts(x)
        return -0.5 * (df + self.dim + 1)[..., None, None] * X_inv + 0.5 * X_inv @ S @ X_inv

    def log_pdf_param_grads(self, x):
        df, L, S_inv, logdet_S = self._params()
        _, X_inv, logdet_X = _spd_parts(x)
        D = self.dim
        grad_df = 0.5 * logdet_S - 0.5 * D * math.log(2.0) - 0.5 * _mvdigamma(0.5 * df, D) - 0.5 * logdet_X
        grad_scale = 0.5 * df[..., None, None] * S_inv - 0.5 * X_inv
        grads = {self.resolve_name("df", self.df): grad_df}
        grads.update(self._matrix_grads(grad_scale, L))
        return grads


    def mean(self):
        """``scale / (df - D - 1)`` for ``df > D + 1``, ``inf`` otherwise."""
        df, _, S, _ = self._scale_params()
        df = df[..., None, None] if df.ndim else df
        denominator = df - self.dim - 1
        safe = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
        return torch.where(denominator > 0, S / safe, torch.full_like(S, math.inf))

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        """``X = L_S A^-T A^-1 L_S^T`` with a Bartlett factor ``A``."""
        self._no_rsample(_reparametrization_trick_grad)
        df, L, _, _ = self._params()
        shape = (n_samples, *self.batch_shape)
        A = _bartlett(df.expand(shape), shape, self.dim, df.dtype, df.device)
        # B = L A^-T  <=>  B^T = A^-1 L^T
        Bt = torch.linalg.solve_triangular(A, L.transpose(-2, -1).expand(*shape, self.dim, self.dim), upper=False)
        return Bt.transpose(-2, -1) @ Bt


# ========================= DISCRETE =========================
class _ProbsOrLogits:
    """Mixin for distributions parameterised by a probability ``probs`` or by ``logits``."""

    def _init_probs(self, probs, logits):
        _check_exactly_one(["probs", "logits"], [probs, logits])
        self.probs = probs
        self.logits = logits
        self.add_dependency(probs if probs is not None else logits)

    @property
    def _param(self):
        return self.probs if self.probs is not None else self.logits

    def _log_p_log_q(self):
        """(log p, log(1-p)) computed stably."""
        if self.logits is not None:
            logits = _as_float(self.logits)
            return log_sigmoid(logits), log_sigmoid(-logits)
        p = _as_float(self.probs)
        return torch.log(p), torch.log1p(-p)

    def _probs_float(self):
        if self.probs is not None:
            return _as_float(self.probs)
        return torch.sigmoid(_as_float(self.logits))


class Geometric(_ProbsOrLogits, Distribution):
    r"""Geometric distribution for the number of trials until the first success.

    The probability mass function on :math:`\{1, 2, \dots\}` is:

    .. math::

        P(X = k \mid p) = (1 - p)^{k - 1} p

    Parameters
    ----------
    probs : float or torch.Tensor or Parameter, optional
        Success probability :math:`p \in (0, 1]`. Exactly one of ``probs`` or ``logits`` must be given.
    logits : float or torch.Tensor or Parameter, optional
        Log-odds of success :math:`\mathrm{logit}(p) = \ln(p / (1 - p))`. Exactly one of ``probs`` or ``logits`` must be given.
    """

    def __init__(self, probs=None, logits=None):
        Distribution.__init__(self, IdentityTransform(), DiscretePositive(), DiscretePositive())
        self._init_probs(probs, logits)

    @property
    def batch_shape(self):
        return resolve(self._param).shape

    @staticmethod
    def _support(x):
        x = torch.as_tensor(x)
        return _in_support(x, (x >= 1) & _is_integer(x), fill=1)

    def log_pdf(self, x):
        inside, x = self._support(x)
        if self.logits is not None:
            logits = _as_float(self.logits)
            return _restrict(log_sigmoid(logits) + (x - 1) * log_sigmoid(-logits), inside)
        p = _as_float(self.probs)
        return _restrict(torch.log(p) + torch.special.xlog1py(x - 1, -p), inside)

    def log_pdf_grad(self, x):
        raise _discrete_grad_error()

    def log_pdf_param_grads(self, x):
        inside, x = self._support(x)
        if self.logits is not None:
            s = torch.sigmoid(_as_float(self.logits))
            return {self.resolve_name("logits", self.logits): _zero_outside(1 - x * s, inside)}
        p = _as_float(self.probs)
        return {self.resolve_name("probs", self.probs): _zero_outside(1 / p - (x - 1) / (1 - p), inside)}


    def mean(self):
        """``1 / p`` (number of trials, support 1, 2, ...)."""
        return 1 / self._probs_float()

    def variance(self):
        p = self._probs_float()
        return (1 - p) / p ** 2

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        _, log_q = self._log_p_log_q()
        u = _uniform(_sample_shape(n_samples, self.batch_shape), log_q.dtype, log_q.device)
        return torch.ceil(torch.log(u) / log_q).clamp(min=1)


class Bernoulli(_ProbsOrLogits, Distribution):
    r"""Bernoulli distribution on :math:`\{0, 1\}`.

    The probability mass function is:

    .. math::

        P(X = 1 \mid p) = p, \quad P(X = 0 \mid p) = 1 - p

    Parameters
    ----------
    probs : float or torch.Tensor or Parameter, optional
        Success probability :math:`p \in [0, 1]`. Exactly one of ``probs`` or ``logits`` must be given.
    logits : float or torch.Tensor or Parameter, optional
        Log-odds of success :math:`\mathrm{logit}(p)`. Exactly one of ``probs`` or ``logits`` must be given.
    """

    def __init__(self, probs=None, logits=None):
        Distribution.__init__(self, IdentityTransform(), DiscreteRange(0, 1), DiscreteRange(0, 1))
        self._init_probs(probs, logits)

    @property
    def batch_shape(self):
        return resolve(self._param).shape

    @staticmethod
    def _support(x):
        x = torch.as_tensor(x)
        return _in_support(x, (x == 0) | (x == 1))

    def log_pdf(self, x):
        inside, x = self._support(x)
        if self.logits is not None:
            logits = _as_float(self.logits)
            return _restrict(x * logits - F.softplus(logits), inside)
        p = _as_float(self.probs)
        return _restrict(torch.xlogy(x, p) + torch.special.xlog1py(1 - x, -p), inside)

    def log_pdf_grad(self, x):
        raise _discrete_grad_error()

    def log_pdf_param_grads(self, x):
        inside, x = self._support(x)
        if self.logits is not None:
            grad = x - torch.sigmoid(_as_float(self.logits))
            return {self.resolve_name("logits", self.logits): _zero_outside(grad, inside)}
        p = _as_float(self.probs)
        return {self.resolve_name("probs", self.probs): _zero_outside(x / p - (1 - x) / (1 - p), inside)}

    def log_pdf_and_param_grads(self, x):
        inside, x = self._support(x)
        if self.logits is not None:
            logits = _as_float(self.logits)
            lp = _restrict(x * logits - F.softplus(logits), inside)
            grad = _zero_outside(x - torch.sigmoid(logits), inside)
            return lp, {self.resolve_name("logits", self.logits): grad}
        p = _as_float(self.probs)
        lp = _restrict(torch.xlogy(x, p) + torch.special.xlog1py(1 - x, -p), inside)
        grad = _zero_outside(x / p - (1 - x) / (1 - p), inside)
        return lp, {self.resolve_name("probs", self.probs): grad}


    def mean(self):
        return self._probs_float()

    def variance(self):
        p = self._probs_float()
        return p * (1 - p)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        p = self._probs_float()
        u = torch.rand(_sample_shape(n_samples, self.batch_shape), dtype=p.dtype, device=p.device)
        return (u < p).to(p.dtype)


class Binomial(_ProbsOrLogits, Distribution):
    r"""Binomial distribution for the number of successes in :math:`n` independent trials.

    The probability mass function on :math:`\{0, 1, \dots, n\}` is:

    .. math::

        P(X = k \mid n, p) = \binom{n}{k} p^k (1 - p)^{n - k}

    Parameters
    ----------
    n : int or torch.Tensor or Parameter
        Number of independent trials :math:`n \ge 0`.
    probs : float or torch.Tensor or Parameter, optional
        Success probability :math:`p \in [0, 1]`. Exactly one of ``probs`` or ``logits`` must be given.
    logits : float or torch.Tensor or Parameter, optional
        Log-odds of success :math:`\mathrm{logit}(p)`. Exactly one of ``probs`` or ``logits`` must be given.
    """

    def __init__(self, n, probs=None, logits=None):
        Distribution.__init__(self, IdentityTransform(), DiscreteRange(0, n), DiscreteRange(0, n))
        self.n = n
        self.add_dependency(n)
        self._init_probs(probs, logits)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.n).shape, resolve(self._param).shape)

    def _count(self, *like):
        n = resolve(self.n)
        dtype = _float_dtype(*like, resolve(self._param))
        return n.to(dtype=dtype, device=_device(*like, n))

    def _log_binom_coeff(self, x):
        n = self._count(x)
        return torch.lgamma(n + 1) - torch.lgamma(x + 1) - torch.lgamma(n - x + 1)

    def _support(self, x):
        x = torch.as_tensor(x)
        return _in_support(x, (x >= 0) & (x <= self._count(x)) & _is_integer(x))

    def log_pdf(self, x):
        inside, x = self._support(x)
        n = self._count(x)
        if self.logits is not None:
            logits = _as_float(self.logits)
            log_p = self._log_binom_coeff(x) + x * logits - n * F.softplus(logits)
        else:
            p = _as_float(self.probs)
            log_p = self._log_binom_coeff(x) + torch.xlogy(x, p) + torch.special.xlog1py(n - x, -p)
        return _restrict(log_p, inside)

    def log_pdf_grad(self, x):
        raise _discrete_grad_error()

    def log_pdf_param_grads(self, x):
        inside, x = self._support(x)
        n = self._count(x)
        if self.logits is not None:
            grad = x - n * torch.sigmoid(_as_float(self.logits))
            return {self.resolve_name("logits", self.logits): _zero_outside(grad, inside)}
        p = _as_float(self.probs)
        return {self.resolve_name("probs", self.probs): _zero_outside(x / p - (n - x) / (1 - p), inside)}


    def mean(self):
        p = self._probs_float()
        return self._count(p) * p

    def variance(self):
        p = self._probs_float()
        return self._count(p) * p * (1 - p)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        p = self._probs_float()
        shape = _sample_shape(n_samples, self.batch_shape)
        n = self._count(p).expand(shape).contiguous()
        return torch.binomial(n, p.expand(shape).contiguous())


class DiscreteUniform(Distribution):
    r"""Discrete uniform distribution on the contiguous integers :math:`\{\mathrm{low}, \dots, \mathrm{high}\}`.

    The probability mass function is:

    .. math::

        P(X = k) = \frac{1}{\mathrm{high} - \mathrm{low} + 1} \quad \text{for } k \in \{\mathrm{low}, \dots, \mathrm{high}\}

    Parameters
    ----------
    low : int or torch.Tensor or Parameter
        Lower bound (inclusive).
    high : int or torch.Tensor or Parameter
        Upper bound (inclusive, :math:`\mathrm{high} \ge \mathrm{low}`).
    """

    def __init__(self, low, high):
        super().__init__(IdentityTransform(), DiscreteRange(low=low, high=high), DiscreteRange(low=low, high=high))
        self.low = low
        self.high = high
        self.add_dependency(low)
        self.add_dependency(high)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.low).shape, resolve(self.high).shape)

    def _bounds(self, x):
        low, high = resolve(self.low), resolve(self.high)
        dtype = _float_dtype(x, low, high)
        return low.to(dtype), high.to(dtype)

    def log_pdf(self, x):
        x = torch.as_tensor(x)
        low, high = self._bounds(x)
        inside = (x >= low) & (x <= high) & _is_integer(x)
        return torch.where(inside, -torch.log(high - low + 1), torch.full_like(x, -torch.inf, dtype=low.dtype))

    def log_pdf_grad(self, x):
        raise _discrete_grad_error()

    def log_pdf_param_grads(self, x):
        x = torch.as_tensor(x)
        low, high = self._bounds(x)
        inside = (x >= low) & (x <= high) & _is_integer(x)
        inv = torch.where(inside, 1 / (high - low + 1), torch.zeros_like(x))
        return {self.resolve_name("low", self.low): inv, self.resolve_name("high", self.high): -inv}


    def mean(self):
        low, high = self._bounds(torch.empty(0))
        return _expand((low + high) / 2, self.batch_shape)

    def variance(self):
        low, high = self._bounds(torch.empty(0))
        return _expand(((high - low + 1) ** 2 - 1) / 12, self.batch_shape)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        low, high = self._bounds(torch.empty(0))
        u = torch.rand(_sample_shape(n_samples, self.batch_shape), dtype=low.dtype, device=low.device)
        return low + torch.floor(u * (high - low + 1))


class Poisson(Distribution):
    r"""Poisson distribution.

    The probability mass function on :math:`\{0, 1, 2, \dots\}` is:

    .. math::

        P(X = k \mid \lambda) = \frac{\lambda^k \exp(-\lambda)}{k!}

    Parameters
    ----------
    rate : float or torch.Tensor or Parameter
        Rate (mean) parameter :math:`\lambda > 0`.
    """

    def __init__(self, rate):
        super().__init__(IdentityTransform(), DiscreteNonNegative(), DiscreteNonNegative())
        self.rate = rate
        self.add_dependency(rate)

    @property
    def batch_shape(self):
        return resolve(self.rate).shape

    @staticmethod
    def _support(x):
        x = torch.as_tensor(x)
        return _in_support(x, (x >= 0) & _is_integer(x))

    def log_pdf(self, x):
        inside, x = self._support(x)
        rate = _as_float(self.rate)
        return _restrict(torch.xlogy(x, rate) - rate - torch.lgamma(x + 1), inside)

    def log_pdf_grad(self, x):
        raise _discrete_grad_error()

    def log_pdf_param_grads(self, x):
        inside, x = self._support(x)
        rate = _as_float(self.rate)
        return {self.resolve_name("rate", self.rate): _zero_outside(x / rate - 1, inside)}

    def log_pdf_and_param_grads(self, x):
        inside, x = self._support(x)
        rate = _as_float(self.rate)
        lp = _restrict(torch.xlogy(x, rate) - rate - torch.lgamma(x + 1), inside)
        grad = _zero_outside(x / rate - 1, inside)
        return lp, {self.resolve_name("rate", self.rate): grad}


    def mean(self):
        return _as_float(self.rate)

    def variance(self):
        return _as_float(self.rate)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        rate = _as_float(self.rate)
        return torch.poisson(rate.expand(_sample_shape(n_samples, self.batch_shape)).contiguous())


class NegativeBinomial(_ProbsOrLogits, Distribution):
    r"""Negative binomial distribution.

    Number of successes before :math:`r` failures with success probability :math:`p`.
    The probability mass function on :math:`\{0, 1, 2, \dots\}` is:

    .. math::

        P(X = k \mid r, p) = \binom{k + r - 1}{k} (1 - p)^r p^k

    Parameters
    ----------
    total_count : float or torch.Tensor or Parameter
        Number of failures :math:`r > 0` until the process is stopped.
    probs : float or torch.Tensor or Parameter, optional
        Success probability :math:`p \in [0, 1)`. Exactly one of ``probs`` or ``logits`` must be given.
    logits : float or torch.Tensor or Parameter, optional
        Log-odds of success :math:`\mathrm{logit}(p)`. Exactly one of ``probs`` or ``logits`` must be given.
    """

    def __init__(self, total_count, probs=None, logits=None):
        Distribution.__init__(self, IdentityTransform(), DiscreteNonNegative(), DiscreteNonNegative())
        self.total_count = total_count
        self.add_dependency(total_count)
        self._init_probs(probs, logits)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(resolve(self.total_count).shape, resolve(self._param).shape)

    @staticmethod
    def _support(x):
        x = torch.as_tensor(x)
        return _in_support(x, (x >= 0) & _is_integer(x))

    def log_pdf(self, x):
        inside, x = self._support(x)
        r = _as_float(self.total_count).to(_float_dtype(x, resolve(self._param)))
        log_norm = torch.lgamma(x + r) - torch.lgamma(r) - torch.lgamma(x + 1)
        if self.logits is not None:
            logits = _as_float(self.logits)
            return _restrict(log_norm + x * log_sigmoid(logits) + r * log_sigmoid(-logits), inside)
        p = _as_float(self.probs)
        return _restrict(log_norm + torch.xlogy(x, p) + r * torch.log1p(-p), inside)

    def log_pdf_grad(self, x):
        raise _discrete_grad_error()

    def log_pdf_param_grads(self, x):
        inside, x = self._support(x)
        r = _as_float(self.total_count).to(_float_dtype(x, resolve(self._param)))
        _, log_q = self._log_p_log_q()
        grads = {self.resolve_name("total_count", self.total_count): torch.digamma(x + r) - torch.digamma(r) + log_q}
        if self.logits is not None:
            grads[self.resolve_name("logits", self.logits)] = x - (x + r) * torch.sigmoid(_as_float(self.logits))
        else:
            p = _as_float(self.probs)
            grads[self.resolve_name("probs", self.probs)] = x / p - r / (1 - p)
        return {name: _zero_outside(grad, inside) for name, grad in grads.items()}

    def log_pdf_and_param_grads(self, x):
        inside, x = self._support(x)
        r = _as_float(self.total_count).to(_float_dtype(x, resolve(self._param)))
        log_norm = torch.lgamma(x + r) - torch.lgamma(r) - torch.lgamma(x + 1)
        if self.logits is not None:
            logits = _as_float(self.logits)
            log_p = log_sigmoid(logits)
            log_q = log_sigmoid(-logits)
            lp = _restrict(log_norm + x * log_p + r * log_q, inside)
            grads = {
                self.resolve_name("total_count", self.total_count): _zero_outside(torch.digamma(x + r) - torch.digamma(r) + log_q, inside),
                self.resolve_name("logits", self.logits): _zero_outside(x - (x + r) * torch.sigmoid(logits), inside),
            }
            return lp, grads
        p = _as_float(self.probs)
        log_q = torch.log1p(-p)
        lp = _restrict(log_norm + torch.xlogy(x, p) + r * log_q, inside)
        grads = {
            self.resolve_name("total_count", self.total_count): _zero_outside(torch.digamma(x + r) - torch.digamma(r) + log_q, inside),
            self.resolve_name("probs", self.probs): _zero_outside(x / p - r / (1 - p), inside),
        }
        return lp, grads


    def _odds(self):
        if self.logits is not None:
            return torch.exp(_as_float(self.logits))
        p = _as_float(self.probs)
        return p / (1 - p)

    def mean(self):
        """``r p / (1 - p)`` (number of successes before ``total_count`` failures)."""
        odds = self._odds()
        return _as_float(self.total_count).to(odds.dtype) * odds

    def variance(self):
        odds = self._odds()
        return _as_float(self.total_count).to(odds.dtype) * odds * (1 + odds)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        if self.logits is not None:
            odds = torch.exp(_as_float(self.logits))
        else:
            p = _as_float(self.probs)
            odds = p / (1 - p)
        r = _as_float(self.total_count).to(odds.dtype)
        shape = _sample_shape(n_samples, self.batch_shape)
        rate = _standard_gamma(r.expand(shape)) * odds
        return torch.poisson(rate.contiguous())


class Categorical(Distribution):
    r"""Categorical distribution over :math:`\{0, 1, \dots, K-1\}`.

    The probability mass function is:

    .. math::

        P(X = k \mid \mathbf{p}) = \frac{p_k}{\sum_{j=0}^{K-1} p_j}

    Parameters
    ----------
    probs : torch.Tensor or Parameter, optional
        Event probabilities of shape ``(..., K)``. Exactly one of ``probs`` or ``logits`` must be given.
    logits : torch.Tensor or Parameter, optional
        Unnormalized log probabilities (logits) of shape ``(..., K)``. Exactly one of ``probs`` or ``logits`` must be given.
    """

    _param_event_ndims = {"probs": 1, "logits": 1}

    def __init__(self, probs=None, logits=None):
        _check_exactly_one(["probs", "logits"], [probs, logits])
        self.probs = probs
        self.logits = logits
        K = resolve(probs if probs is not None else logits).shape[-1]
        self.n_categories = K
        super().__init__(IdentityTransform(), DiscreteRange(0, K - 1), DiscreteRange(0, K - 1))
        self.add_dependency(probs if probs is not None else logits)

    @property
    def _param(self):
        return self.probs if self.probs is not None else self.logits

    @property
    def batch_shape(self):
        return resolve(self._param).shape[:-1]

    def _log_probs(self):
        if self.logits is not None:
            return torch.log_softmax(_as_float(self.logits), dim=-1)
        p = _as_float(self.probs)
        return torch.log(p) - torch.log(p.sum(-1, keepdim=True))

    def _support(self, x):
        """The support mask and the category indices (0 outside the support)."""
        x = torch.as_tensor(x)
        inside = (x >= 0) & (x <= self.n_categories - 1) & _is_integer(x)
        return inside, torch.where(inside, x, torch.zeros_like(x)).long()

    def _one_hot(self, idx, like):
        shape = torch.broadcast_shapes(idx.shape, like.shape[:-1])
        return F.one_hot(idx.expand(shape), self.n_categories).to(like.dtype)

    def log_pdf(self, x):
        inside, idx = self._support(x)
        logp = self._log_probs()
        shape = torch.broadcast_shapes(idx.shape, logp.shape[:-1])
        log_p = logp.expand(*shape, self.n_categories).gather(-1, idx.expand(shape).unsqueeze(-1)).squeeze(-1)
        return _restrict(log_p, inside)

    def log_pdf_grad(self, x):
        raise _discrete_grad_error()

    def log_pdf_param_grads(self, x):
        inside, idx = self._support(x)
        if self.logits is not None:
            logits = _as_float(self.logits)
            grad = self._one_hot(idx, logits) - torch.softmax(logits, dim=-1)
            return {self.resolve_name("logits", self.logits): _zero_outside(grad, inside.unsqueeze(-1))}
        p = _as_float(self.probs)
        onehot = self._one_hot(idx, p)
        grad = torch.where(onehot > 0, 1 / p, torch.zeros_like(p)) - 1 / p.sum(-1, keepdim=True)
        return {self.resolve_name("probs", self.probs): _zero_outside(grad, inside.unsqueeze(-1))}

    def log_pdf_and_param_grads(self, x):
        inside, idx = self._support(x)
        if self.logits is not None:
            logits = _as_float(self.logits)
            logp = torch.log_softmax(logits, dim=-1)
            shape = torch.broadcast_shapes(idx.shape, logp.shape[:-1])
            lp = _restrict(logp.expand(*shape, self.n_categories).gather(-1, idx.expand(shape).unsqueeze(-1)).squeeze(-1), inside)
            grad = self._one_hot(idx, logits) - torch.exp(logp)
            return lp, {self.resolve_name("logits", self.logits): _zero_outside(grad, inside.unsqueeze(-1))}
        p = _as_float(self.probs)
        p_sum = p.sum(-1, keepdim=True)
        logp = torch.log(p) - torch.log(p_sum)
        shape = torch.broadcast_shapes(idx.shape, logp.shape[:-1])
        lp = _restrict(logp.expand(*shape, self.n_categories).gather(-1, idx.expand(shape).unsqueeze(-1)).squeeze(-1), inside)
        onehot = self._one_hot(idx, p)
        grad = torch.where(onehot > 0, 1 / p, torch.zeros_like(p)) - 1 / p_sum
        return lp, {self.resolve_name("probs", self.probs): _zero_outside(grad, inside.unsqueeze(-1))}


    def mean(self):
        """Mean of the category index ``sum_k k p_k``."""
        p = torch.exp(self._log_probs())
        k = torch.arange(self.n_categories, dtype=p.dtype, device=p.device)
        return (p * k).sum(-1)

    def variance(self):
        p = torch.exp(self._log_probs())
        k = torch.arange(self.n_categories, dtype=p.dtype, device=p.device)
        mean = (p * k).sum(-1)
        return (p * k ** 2).sum(-1) - mean ** 2

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        p = torch.exp(self._log_probs())
        cdf = torch.cumsum(p, dim=-1)
        u = torch.rand((n_samples, *self.batch_shape, 1), dtype=p.dtype, device=p.device)
        idx = (cdf < u).sum(-1).clamp(max=self.n_categories - 1)
        return idx.to(p.dtype)


class Multinomial(Distribution):
    r"""Multinomial distribution over :math:`K` categories with :math:`n` trials.

    For count vector :math:`\mathbf{k} = (k_1, \dots, k_K)` such that :math:`\sum_{j=1}^K k_j = n`:

    .. math::

        P(\mathbf{X} = \mathbf{k} \mid n, \mathbf{p}) = \frac{n!}{\prod_{j=1}^K k_j!} \prod_{j=1}^K p_j^{k_j}

    Parameters
    ----------
    total_count : int or torch.Tensor or Parameter
        Total number of trials :math:`n`.
    probs : torch.Tensor or Parameter, optional
        Event probabilities of shape ``(..., K)``. Exactly one of ``probs`` or ``logits`` must be given.
    logits : torch.Tensor or Parameter, optional
        Logits of shape ``(..., K)``. Exactly one of ``probs`` or ``logits`` must be given.
    """

    _param_event_ndims = {"probs": 1, "logits": 1}

    def __init__(self, total_count, probs=None, logits=None):
        _check_exactly_one(["probs", "logits"], [probs, logits])
        super().__init__(IdentityTransform(), DiscreteRange(0, total_count), DiscreteRange(0, total_count))
        self.total_count = total_count
        self.probs = probs
        self.logits = logits
        self.add_dependency(probs if probs is not None else logits)

    @property
    def _param(self):
        return self.probs if self.probs is not None else self.logits

    @property
    def event_shape(self):
        return resolve(self._param).shape[-1:]

    @property
    def batch_shape(self):
        return resolve(self._param).shape[:-1]

    def _log_probs(self):
        if self.logits is not None:
            return torch.log_softmax(_as_float(self.logits), dim=-1)
        p = _as_float(self.probs)
        return torch.log(p) - torch.log(p.sum(-1, keepdim=True))

    def _support(self, x):
        """Counts are non-negative integers that sum to ``total_count`` (zeros outside the support)."""
        x = torch.as_tensor(x)
        n = torch.as_tensor(resolve(self.total_count), device=x.device)
        inside = ((x >= 0) & _is_integer(x)).all(-1) & (x.sum(-1) == n)
        return inside, torch.where(inside.unsqueeze(-1), x, torch.zeros_like(x))

    def log_pdf(self, x):
        inside, x = self._support(x)
        logp = self._log_probs()
        n = resolve(self.total_count).to(logp.dtype)
        log_terms = torch.where(x > 0, x * logp, torch.zeros_like(x * logp))
        return _restrict(torch.lgamma(n + 1) - torch.lgamma(x + 1).sum(-1) + log_terms.sum(-1), inside)

    def log_pdf_grad(self, x):
        raise _discrete_grad_error()

    def log_pdf_param_grads(self, x):
        inside, x = self._support(x)
        n = x.sum(-1, keepdim=True)
        if self.logits is not None:
            logits = _as_float(self.logits)
            grad = x - n * torch.softmax(logits, dim=-1)
            return {self.resolve_name("logits", self.logits): _zero_outside(grad, inside.unsqueeze(-1))}
        p = _as_float(self.probs)
        grad = torch.where(x > 0, x / p, torch.zeros_like(x * p)) - n / p.sum(-1, keepdim=True)
        return {self.resolve_name("probs", self.probs): _zero_outside(grad, inside.unsqueeze(-1))}


    def mean(self):
        p = torch.exp(self._log_probs())
        return _as_float(self.total_count).to(p.dtype) * p

    def variance(self):
        p = torch.exp(self._log_probs())
        return _as_float(self.total_count).to(p.dtype) * p * (1 - p)

    def covariance(self):
        """``n (diag(p) - p p^T)``, shape ``(*batch_shape, K, K)``."""
        p = torch.exp(self._log_probs())
        n = _as_float(self.total_count).to(p.dtype)
        n = n[..., None, None] if n.ndim else n
        return n * (torch.diag_embed(p) - p.unsqueeze(-1) * p.unsqueeze(-2))

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        """Sequential conditional binomial draws."""
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        p = torch.exp(self._log_probs())
        K = p.shape[-1]
        shape = (n_samples, *self.batch_shape)
        p = p.expand(*shape, K)
        tail = torch.flip(torch.cumsum(torch.flip(p, dims=[-1]), dim=-1), dims=[-1])
        remaining = resolve(self.total_count).to(p.dtype).expand(shape).clone()
        counts = []
        for k in range(K - 1):
            q = (p[..., k] / tail[..., k]).clamp(0, 1).nan_to_num(0.0)
            c = torch.binomial(remaining.contiguous(), q.contiguous())
            counts.append(c)
            remaining = remaining - c
        counts.append(remaining)
        return torch.stack(counts, dim=-1)


class ZeroInflated(Distribution):
    r"""Zero-inflated discrete distribution.

    Mixture of a point mass at zero and a discrete base distribution:

    .. math::

        P(X = 0 \mid \pi) = \pi + (1 - \pi) P_{\text{base}}(0)

        P(X = k \mid \pi) = (1 - \pi) P_{\text{base}}(k) \quad \text{for } k \neq 0

    Parameters
    ----------
    base : Distribution
        Discrete base distribution (such as :class:`Poisson` or :class:`NegativeBinomial`).
    gate : float or torch.Tensor or Parameter
        Zero-inflation probability :math:`\pi \in (0, 1)`.
    """

    def __init__(self, base, gate):
        super().__init__(base.transform, base.state_space, base.transformed_state_space)
        self.base = base
        self.gate = gate
        self._add_dependencies_of(base)
        self.add_dependency(gate)

    @property
    def event_shape(self):
        return self.base.event_shape

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(self.base.batch_shape, resolve(self.gate).shape)

    def _parts(self, x):
        gate = _as_float(self.gate)
        base_lp = self.base.log_pdf(x)
        log_keep = torch.log1p(-gate) + base_lp
        log_zero = torch.logaddexp(torch.log(gate) + torch.zeros_like(log_keep), log_keep)
        is_zero = x == 0
        return gate, base_lp, log_keep, log_zero, is_zero

    def log_pdf(self, x):
        _, _, log_keep, log_zero, is_zero = self._parts(x)
        return torch.where(is_zero, log_zero, log_keep)

    def log_pdf_grad(self, x):
        raise _discrete_grad_error()

    def log_pdf_param_grads(self, x):
        gate, base_lp, log_keep, log_zero, is_zero = self._parts(x)
        b0 = torch.exp(base_lp)
        grad_gate = torch.where(is_zero, (1 - b0) * torch.exp(-log_zero), -1 / (1 - gate))
        grad_gate = _zero_outside(grad_gate, is_zero | torch.isfinite(base_lp))
        weight = torch.where(is_zero, torch.exp(log_keep - log_zero), torch.ones_like(log_keep))
        grads = {}
        for name, g in self.base.log_pdf_param_grads(x).items():
            w = weight
            if isinstance(g, torch.Tensor) and g.ndim > w.ndim:
                w = w.reshape(*w.shape, *([1] * (g.ndim - w.ndim)))
            grads[name] = w * g
        gate_name = self.resolve_name("gate", self.gate)
        grads[gate_name] = grads.get(gate_name, 0) + grad_gate
        return grads


    def mean(self):
        gate = _as_float(self.gate)
        return (1 - gate) * self.base.mean()

    def variance(self):
        gate = _as_float(self.gate)
        mean = self.base.mean()
        return (1 - gate) * (self.base.variance() + mean ** 2) - ((1 - gate) * mean) ** 2

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        gate = _as_float(self.gate)
        base = self.base.sample(n_samples)
        shape = _sample_shape(n_samples, self.batch_shape)
        base = base.expand(shape)
        u = torch.rand(shape, dtype=base.dtype, device=base.device)
        return torch.where(u < gate, torch.zeros_like(base), base)


class Truncated(Distribution):
    r"""Continuous distribution truncated to an interval :math:`[a, b]`.

    The probability density function is given by:

    .. math::

        f(x \mid a, b) = \frac{f_{\text{base}}(x)}{F_{\text{base}}(b) - F_{\text{base}}(a)} \quad \text{for } a \le x \le b

    where :math:`F_{\text{base}}` is the cumulative distribution function of the base distribution.

    Parameters
    ----------
    base : Distribution
        Continuous base distribution providing ``cdf`` (and ``icdf`` for sampling).
    low : float or torch.Tensor or Parameter, optional
        Lower truncation bound :math:`a`. If ``None``, the support is unbounded below.
    high : float or torch.Tensor or Parameter, optional
        Upper truncation bound :math:`b`. If ``None``, the support is unbounded above.
    """

    def __init__(self, base, low=None, high=None):
        if low is None and high is None:
            transform = base.transform
        elif low is None:
            transform = LogTransform(border=high, side="smaller")
        elif high is None:
            transform = LogTransform(border=low, side="larger")
        else:
            transform = LogitTransform(low=low, high=high)
        state_space = ContinuousRange(low=-math.inf if low is None else low, high=math.inf if high is None else high)
        super().__init__(transform, state_space, ContinuousReal())
        self.base = base
        self.low = low
        self.high = high
        self._add_dependencies_of(base)
        if low is not None:
            self.add_dependency(low)
        if high is not None:
            self.add_dependency(high)

    @property
    def has_rsample(self):
        return False

    @property
    def event_shape(self):
        return self.base.event_shape

    @property
    def batch_shape(self):
        shapes = [self.base.batch_shape]
        shapes += [resolve(b).shape for b in (self.low, self.high) if b is not None]
        return torch.broadcast_shapes(*shapes)

    def _cdf_bounds(self, like):
        F_low = self.base.cdf(_as_float(self.low).to(like.dtype)) if self.low is not None else torch.zeros((), dtype=like.dtype, device=like.device)
        F_high = self.base.cdf(_as_float(self.high).to(like.dtype)) if self.high is not None else torch.ones((), dtype=like.dtype, device=like.device)
        return F_low, F_high

    def _inside(self, x):
        inside = torch.ones_like(x, dtype=torch.bool)
        if self.low is not None:
            inside = inside & (x >= _as_float(self.low))
        if self.high is not None:
            inside = inside & (x <= _as_float(self.high))
        return inside

    def log_pdf(self, x):
        F_low, F_high = self._cdf_bounds(x)
        log_z = torch.log(F_high - F_low)
        return torch.where(self._inside(x), self.base.log_pdf(x) - log_z, torch.full_like(x, -torch.inf))

    def log_pdf_grad(self, x):
        return torch.where(self._inside(x), self.base.log_pdf_grad(x), torch.zeros_like(x))

    def log_pdf_param_grads(self, x):
        F_low, F_high = self._cdf_bounds(x)
        Z = F_high - F_low
        grads = dict(self.base.log_pdf_param_grads(x))
        if hasattr(self.base, "cdf_param_grads"):
            dF_high = self.base.cdf_param_grads(_as_float(self.high).to(x.dtype)) if self.high is not None else {}
            dF_low = self.base.cdf_param_grads(_as_float(self.low).to(x.dtype)) if self.low is not None else {}
            for name in set(dF_high) | set(dF_low):
                dZ = dF_high.get(name, 0) - dF_low.get(name, 0)
                grads[name] = grads.get(name, 0) - dZ / Z
        elif self.base.parameters or self.base.variational_parameters:
            raise NotImplementedError(f"Truncated({type(self.base).__name__}) parameter gradients need {type(self.base).__name__}.cdf_param_grads.")
        else:
            grads = {}  # constant base parameters: only the bound gradients are meaningful
        if self.low is not None:
            name = self.resolve_name("low", self.low)
            grads[name] = grads.get(name, 0) + self.base.pdf(_as_float(self.low).to(x.dtype)) / Z * torch.ones_like(x)
        if self.high is not None:
            name = self.resolve_name("high", self.high)
            grads[name] = grads.get(name, 0) - self.base.pdf(_as_float(self.high).to(x.dtype)) / Z * torch.ones_like(x)
        inside = self._inside(x)
        return {k: torch.where(inside, v, torch.zeros_like(v)) if isinstance(v, torch.Tensor) and v.shape == inside.shape else v
                for k, v in grads.items()}

    def cdf(self, x):
        F_low, F_high = self._cdf_bounds(x)
        return ((self.base.cdf(x) - F_low) / (F_high - F_low)).clamp(0, 1)

    def icdf(self, u):
        F_low, F_high = self._cdf_bounds(u)
        return self._clamp(self.base.icdf(F_low + u * (F_high - F_low)))

    def _clamp(self, x):
        if self.low is not None:
            x = torch.maximum(x, _as_float(self.low).to(x.dtype))
        if self.high is not None:
            x = torch.minimum(x, _as_float(self.high).to(x.dtype))
        return x

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        ref = self.base.sample(1)
        u = _uniform(_sample_shape(n_samples, self.batch_shape, self.event_shape), ref.dtype, ref.device)
        return self.icdf(u)


class TransformedDistribution(Distribution):
    r"""Distribution of a transformed random variable :math:`Y = T^{-1}(X)` where :math:`X \sim \text{base}`.

    The density is computed via the change-of-variables formula:

    .. math::

        p_Y(y) = p_X(T(y)) \cdot \left| \det \frac{d T(y)}{dy} \right|

    Parameters
    ----------
    base : Distribution
        Base distribution of :math:`X`.
    transform : Transform
        Bijection :math:`T` mapping constrained values to unconstrained values.
    state_space : StateSpace, optional
        Support of the transformed variable. Default is :class:`~BayesianDLL.Distributions.ContinuousReal`.
    """

    def __init__(self, base, transform, state_space=None):
        super().__init__(ChainTransform(base.transform, transform), state_space or ContinuousReal(), base.transformed_state_space)
        self.base = base
        self.outer = transform
        self._add_dependencies_of(base)

    @property
    def event_shape(self):
        return self.outer.constrained_shape(self.base.event_shape) if self.base.event_shape else ()

    @property
    def batch_shape(self):
        return self.base.batch_shape

    def _log_det(self, x):
        d = self.outer.derivative(x)
        n_event = len(self.base.event_shape)
        if d.shape == x.shape:
            log_d = torch.log(d.abs())
            return log_d.sum(tuple(range(-n_event, 0))) if n_event else log_d
        return torch.linalg.slogdet(d)[1]

    def log_pdf(self, x_y):
        x = self.outer.forward(x_y)
        return self.base.log_pdf(x) - self._log_det(x)

    def log_pdf_grad(self, x_y):
        x = self.outer.forward(x_y)
        g = self.base.log_pdf_grad(x) - self.outer.grad_log_abs_det_jacobian(x)
        d = self.outer.derivative(x)
        if d.shape == x.shape:
            return g / d
        return torch.linalg.solve(d.transpose(-2, -1), g.unsqueeze(-1)).squeeze(-1)

    def log_pdf_param_grads(self, x_y):
        return self.base.log_pdf_param_grads(self.outer.forward(x_y))

    def _log_prob_unconstrained(self, x_unconstrained):
        return self.base._log_prob_unconstrained(x_unconstrained)

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        return self.base._log_prob_grad_unconstrained(x_unconstrained)

    @property
    def has_rsample(self):
        return self.base.has_rsample

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            x, grads = self.base.sample(n_samples, _reparametrization_trick_grad=True)
            d = self.outer.derivative(x)
            if d.shape != x.shape:
                raise NotImplementedError("Reparameterised gradients need an element-wise transform.")
            return self.outer.inverse(x), {k: v * d for k, v in grads.items()}
        return self.outer.inverse(self.base.sample(n_samples))

    def cdf(self, x_y):
        # valid for increasing element-wise transforms
        return self.base.cdf(self.outer.forward(x_y))

    def icdf(self, u):
        return self.outer.inverse(self.base.icdf(u))


class Ordered(Distribution):
    r"""Distribution over sorted vectors :math:`x_1 < x_2 < \dots < x_K`.

    The (unnormalised) density is that of the elementwise base distribution restricted to
    the strictly ordered region:

    .. math::

        \ln p(\mathbf{x}) = \sum_{k=1}^K \ln p_{\text{base}}(x_k) + \text{const} \quad \text{for } x_1 < x_2 < \dots < x_K

    Parameters
    ----------
    base : Distribution
        Univariate continuous base distribution; its parameters may hold one value per element.
    K : int
        Length of the ordered vector (:math:`K \ge 1`).
    """

    _param_event_ndims = {"base": 1}

    def __init__(self, base, K):
        if base.event_shape != ():
            raise ValueError("Ordered needs a univariate base distribution.")
        if not base.state_space.is_continuous():
            raise ValueError("Ordered needs a continuous base distribution.")
        base_transform = base.transform
        if isinstance(base_transform, IdentityTransform):
            transform = OrderedTransform()
        elif isinstance(base_transform, (LogTransform, InverseSoftPlusTransform)) and base_transform.side == "larger" or isinstance(base_transform, LogitTransform):
            # Increasing elementwise maps keep the order of the ordered vector.
            transform = ChainTransform(OrderedTransform(), base_transform)
        else:
            raise ValueError(f"Ordered does not support a base with the transform {type(base_transform).__name__}.")
        super().__init__(transform, ContinuousOrdered(base.state_space), ContinuousReal())
        self.base = base
        self.K = int(K)
        if self.K < 1:
            raise ValueError("K must be positive.")
        self._add_dependencies_of(base)

    @property
    def event_shape(self):
        return (self.K,)

    @property
    def batch_shape(self):
        return torch.broadcast_shapes(tuple(self.base.batch_shape), (self.K,))[:-1]

    def log_pdf(self, x):
        log_p = self.base.log_pdf(x)
        return log_p.expand(torch.broadcast_shapes(log_p.shape, x.shape)).sum(-1)

    def log_pdf_grad(self, x):
        grad = self.base.log_pdf_grad(x)
        return grad.expand(torch.broadcast_shapes(grad.shape, x.shape))

    def log_pdf_param_grads(self, x):
        # Elementwise in x; the model sums them onto the shapes of the parameters.
        return self.base.log_pdf_param_grads(x)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        base_batch = tuple(self.base.batch_shape)
        if base_batch[-1:] == (self.K,):
            draws = self.base.sample(n_samples)
        else:
            draws = self.base.sample(n_samples * self.K)
            draws = draws.reshape(n_samples, self.K, *base_batch).movedim(1, -1)
            draws = draws.expand(n_samples, *self.batch_shape, self.K)
        return torch.sort(draws, dim=-1).values


# ========================= Miscellaneous distributions =========================
class Mixture(Distribution):
    r"""Finite mixture distribution over :math:`K` components.

    The probability density (or mass) function is:

    .. math::

        p(x) = \sum_{k=1}^K w_k p_k(x)

    where :math:`w_k \ge 0` and :math:`\sum_{k=1}^K w_k = 1`.

    Parameters
    ----------
    components : list of Distribution
        Component distributions sharing the same event shape.
    weights : torch.Tensor or Parameter
        Mixture weights :math:`\mathbf{w}` of shape ``(..., K)`` summing to 1 along the last dimension.
    """

    _param_event_ndims = {"weights": 1}

    def __init__(self, components, weights):
        if components and all(isinstance(component.state_space, ContinuousReal) for component in components):
            # A mixture of real-line components lives on the real line (so it can, e.g., be a guide family).
            state_space, transformed_state_space = ContinuousReal(), ContinuousReal()
        else:
            state_space = Union(*[component.state_space for component in components])
            transformed_state_space = Union(*[component.transformed_state_space for component in components])
        super().__init__(IdentityTransform(), state_space, transformed_state_space)
        self.components = components
        self.weights = weights
        self.add_dependency(weights)
        for component in components:
            self._add_dependencies_of(component)

    @property
    def event_shape(self):
        return self.components[0].event_shape if self.components else ()

    @property
    def batch_shape(self):
        shapes = [c.batch_shape for c in self.components]
        shapes.append(self._weights().shape[:-1])
        return torch.broadcast_shapes(*shapes)

    def _weights(self):
        weights = resolve(self.weights)
        if not isinstance(weights, torch.Tensor):
            weights = torch.as_tensor(weights)
        if weights.ndim == 0:
            weights = weights.unsqueeze(0)
        return weights

    def pdf(self, x):
        weights = self._weights()
        return sum(weights[..., k] * component.pdf(x) for k, component in enumerate(self.components))

    def log_pdf(self, x):
        weights = self._weights()
        log_pdfs = [(weights[..., k] + 1e-12).log() + component.log_pdf(x) for k, component in enumerate(self.components)]
        shape = torch.broadcast_shapes(*(t.shape for t in log_pdfs))
        log_pdfs = torch.stack([t.expand(shape) for t in log_pdfs])
        return _logsumexp(log_pdfs, dim=0)

    def log_pdf_grad(self, x):
        weights = self._weights()
        log_weighted = [torch.log(weights[..., k] + 1e-12) + component.log_pdf(x) for k, component in enumerate(self.components)]
        grads = [component.log_pdf_grad(x) for component in self.components]
        shape = torch.broadcast_shapes(*(t.shape for t in log_weighted))
        log_weighted = torch.stack([t.expand(shape) for t in log_weighted], dim=0)  # (K, *batch)
        grad_shape = torch.broadcast_shapes(*(g.shape for g in grads))
        grads = torch.stack([g.expand(grad_shape) for g in grads], dim=0)  # (K, *batch, ...)
        log_mixture_pdf = _logsumexp(log_weighted, dim=0)
        posterior_weights = torch.exp(log_weighted - log_mixture_pdf)
        if grads.ndim > posterior_weights.ndim:
            posterior_weights = posterior_weights.reshape(*posterior_weights.shape, *([1] * (grads.ndim - posterior_weights.ndim)))
        return (posterior_weights * grads).sum(dim=0)

    def log_pdf_param_grads(self, x):
        weights = self._weights()
        grads = {}
        log_pdfs = torch.stack([component.log_pdf(x) for component in self.components], dim=-1)
        log_w = torch.log(weights + 1e-12)
        log_weighted = log_w + log_pdfs
        log_mixture_pdf = torch.logsumexp(log_weighted, dim=-1, keepdim=True)

        grads[self.resolve_name("weights", self.weights)] = torch.exp(log_pdfs - log_mixture_pdf)
        posterior_weights = torch.exp(log_weighted - log_mixture_pdf)

        for i, component in enumerate(self.components):
            param_grads = component.log_pdf_param_grads(x)
            coefficient = posterior_weights[..., i]
            for name, gradient in param_grads.items():
                if not isinstance(gradient, torch.Tensor):
                    gradient = torch.as_tensor(gradient, dtype=coefficient.dtype)
                coeff = coefficient
                if gradient.ndim > coefficient.ndim:
                    coeff = coeff.reshape(*coeff.shape, *([1] * (gradient.ndim - coefficient.ndim)))
                grads[name] = grads.get(name, 0) + coeff * gradient
        return grads


    def _component_weight(self, k, like):
        weight = self._weights()[..., k].to(dtype=like.dtype, device=like.device)
        return weight.reshape(tuple(weight.shape) + (1,) * len(self.event_shape))

    def mean(self):
        """``sum_k w_k mean_k``."""
        means = [component.mean() for component in self.components]
        return sum(self._component_weight(k, m) * m for k, m in enumerate(means))

    def variance(self):
        """Law of total variance: ``sum_k w_k (var_k + mean_k^2) - mean^2``."""
        means = [component.mean() for component in self.components]
        second = sum(
            self._component_weight(k, m) * (component.variance() + m ** 2)
            for k, (component, m) in enumerate(zip(self.components, means))
        )
        return second - self.mean() ** 2

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        weights = self._weights()
        shape = _sample_shape(n_samples, self.batch_shape, self.event_shape)
        def _draw(component):
            s = component.sample(n_samples)
            missing = len(shape) - s.ndim
            return s.reshape(n_samples, *([1] * missing), *s.shape[1:]).expand(shape)
        draws = torch.stack([_draw(c) for c in self.components], dim=0)  # (K, *shape)
        index_shape = (n_samples, *self.batch_shape)
        weights = weights.to(dtype=draws.dtype, device=draws.device)
        probs = weights / weights.sum(-1, keepdim=True)
        cdf = torch.cumsum(probs, dim=-1)  # (*weight_batch, K), broadcasts against index_shape
        u = torch.rand((*index_shape, 1), dtype=draws.dtype, device=draws.device)
        idx = (cdf < u).sum(-1).clamp(max=len(self.components) - 1)
        idx = idx.reshape(1, *index_shape, *([1] * len(self.event_shape))).expand(1, *shape)
        return draws.gather(0, idx).squeeze(0)


def _logsumexp(log_values, dim=0):
    max_val = torch.amax(log_values, dim=dim, keepdim=True)
    sum_exp = torch.sum(torch.exp(log_values - max_val), dim=dim, keepdim=True)
    return (max_val + torch.log(sum_exp)).squeeze(dim)
