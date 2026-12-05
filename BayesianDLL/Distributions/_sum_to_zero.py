"""Zero-sum constrained prior and hierarchical horseshoe shrinkage priors."""

import math

import torch

from .._batching import bsum as _bsum
from .._parameters import DeterministicParameter, RandomParameter
from .._plate import _get_plate_stack
from ._distributions import Distribution, InvGamma, Normal, _as_float, _sample_shape
from ._resolve import resolve
from ._state_space import ContinuousPositive, ContinuousReal, ContinuousSumToZero
from ._transforms import InverseSoftPlusTransform, SumToZeroTransform, log_sigmoid

_LOG_2PI = math.log(2 * math.pi)


def _norm_sq_and_scale(vec, scale, event_size):
    """Squared L2 norm along the last axis aligned with ``scale``."""
    if event_size is None and scale.ndim >= vec.ndim:
        norm_sq = (vec ** 2).sum(-1, keepdim=True)
    else:
        norm_sq = (vec ** 2).sum(-1)
    return norm_sq, scale


def _elementwise_scale(vec, scale):
    """Broadcast ``scale`` onto ``vec`` (whose last axis is the event axis)."""
    if scale.ndim == 0:
        return scale
    if scale.shape[-1] == 1 and scale.ndim >= vec.ndim:
        return scale
    return scale.unsqueeze(-1)


class ZeroSumNormal(Distribution):
    r"""Normal prior constrained to the zero-sum hyperplane :math:`\sum_{i=1}^K x_i = 0`.

    Constructed via the isometric Helmert transform :class:`SumToZeroTransform`:
    if :math:`\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \sigma^2 I_{K-1})` in the
    unconstrained :math:`(K-1)`-dimensional subspace and :math:`\mathbf{x} = Q\mathbf{z}`,
    then :math:`\sum_{i=1}^K x_i = 0`, :math:`\|\mathbf{x}\|_2^2 = \|\mathbf{z}\|_2^2`,
    and the density on the :math:`(K-1)`-dimensional hyperplane is

    .. math::

        \log p(\mathbf{x} \mid \sigma) = -\frac{1}{2\sigma^2} \sum_{i=1}^K x_i^2
        - (K - 1) \log \sigma - \frac{K - 1}{2} \log(2\pi).

    Notice the :math:`(K - 1)` degrees of freedom in :math:`-(K - 1)\log\sigma`,
    which keeps hierarchical variance estimation unbiased.

    **Eliminating additive non-identifiability:** In hierarchical ANOVA or
    varying-intercept models such as :math:`y_{ij} \sim \mathcal{N}(\mu + \alpha_j, \sigma_y^2)`,
    the likelihood is invariant under :math:`\mu \mapsto \mu + c`,
    :math:`\alpha_j \mapsto \alpha_j - c` for any constant :math:`c`. With
    unconstrained normal priors on :math:`\mu` and :math:`\alpha_j`, this creates
    a strong posterior ridge (slow MCMC mixing and inflated marginal variance for
    both :math:`\mu` and :math:`\alpha_j`). Constraining :math:`\sum_{j=1}^K \alpha_j = 0`
    removes that redundant degree of freedom: :math:`\mu` becomes the grand mean
    and :math:`\alpha_j` are zero-centered group deviations.

    Parameters
    ----------
    scale : float or torch.Tensor or Parameter, default 1.0
        Scale parameter :math:`\sigma > 0` in the :math:`(K-1)`-dimensional
        Helmert space (marginal component variance is :math:`\sigma^2 (1 - 1/K)`).
    event_size : int, optional
        Event length :math:`K \ge 2`. Optional when ``shape=K`` is passed to
        :class:`~BayesianDLL.RandomParameter`; required for :meth:`sample`,
        :meth:`mean`, :meth:`variance`, :meth:`covariance`, or when ``scale``
        has batch/plate dimensions.
    """

    has_rsample = True

    def __init__(self, scale=1.0, event_size=None):
        if event_size is not None:
            event_size = int(event_size)
            if event_size < 2:
                raise ValueError(f"ZeroSumNormal requires event_size >= 2, got {event_size}.")
        super().__init__(SumToZeroTransform(), ContinuousSumToZero(), ContinuousReal())
        self.scale = scale
        self.event_size = event_size
        self.add_dependency(scale)

    @property
    def event_shape(self):
        return () if self.event_size is None else (self.event_size,)

    @property
    def batch_shape(self):
        return resolve(self.scale).shape

    def _require_event_size(self, method):
        if self.event_size is None:
            raise ValueError(f"ZeroSumNormal.{method}() requires event_size (K >= 2) to be specified.")
        return self.event_size

    def log_pdf(self, x):
        x = torch.as_tensor(x)
        K = x.shape[-1]
        if K < 2:
            raise ValueError(f"ZeroSumNormal requires event size K >= 2, got {K}.")
        scale = _as_float(self.scale)
        x2_sum, scale = _norm_sq_and_scale(x, scale, self.event_size)
        return -0.5 * x2_sum / (scale ** 2) - (K - 1) * torch.log(scale) - 0.5 * (K - 1) * _LOG_2PI

    def log_pdf_grad(self, x):
        x = torch.as_tensor(x)
        scale = _as_float(self.scale)
        scale_u = _elementwise_scale(x, scale)
        grad = -x / (scale_u ** 2)
        if grad.shape != x.shape and grad.numel() == x.numel():
            grad = grad.reshape(x.shape)
        return grad

    def log_pdf_param_grads(self, x):
        x = torch.as_tensor(x)
        K = x.shape[-1]
        scale = _as_float(self.scale)
        x2_sum, scale = _norm_sq_and_scale(x, scale, self.event_size)
        grad_scale = -(K - 1) / scale + x2_sum / (scale ** 3)
        return {self.resolve_name("scale", self.scale): grad_scale}

    def _log_prob_unconstrained(self, x_unconstrained):
        z = torch.as_tensor(x_unconstrained)
        K = z.shape[-1] + 1
        scale = _as_float(self.scale)
        z2_sum, scale = _norm_sq_and_scale(z, scale, self.event_size)
        return _bsum(-0.5 * z2_sum / (scale ** 2) - (K - 1) * torch.log(scale) - 0.5 * (K - 1) * _LOG_2PI)

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        z = torch.as_tensor(x_unconstrained)
        scale = _as_float(self.scale)
        scale_u = _elementwise_scale(z, scale)
        grad = -z / (scale_u ** 2)
        if grad.shape != z.shape and grad.numel() == z.numel():
            grad = grad.reshape(z.shape)
        return grad

    def mean(self):
        K = self._require_event_size("mean")
        scale = _as_float(self.scale)
        return torch.zeros(*self.batch_shape, K, dtype=scale.dtype, device=scale.device)

    def covariance(self):
        """Covariance matrix :math:`\\sigma^2 (I_K - \\frac{1}{K}\\mathbf{1}\\mathbf{1}^\\top)`."""
        K = self._require_event_size("covariance")
        scale = _as_float(self.scale).expand(self.batch_shape)
        proj = torch.eye(K, dtype=scale.dtype, device=scale.device) - 1.0 / K
        return (scale ** 2)[..., None, None] * proj

    def variance(self):
        """Marginal component variance :math:`\\sigma^2 (1 - 1/K)`."""
        K = self._require_event_size("variance")
        scale = _as_float(self.scale).expand(self.batch_shape)
        return (scale ** 2).unsqueeze(-1).expand(*self.batch_shape, K) * (1.0 - 1.0 / K)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        K = self._require_event_size("sample")
        scale = _as_float(self.scale)
        shape = _sample_shape(n_samples, self.batch_shape, (K - 1,))
        eps = torch.randn(shape, dtype=scale.dtype, device=scale.device)
        scale_u = scale.unsqueeze(-1) if scale.ndim > 0 else scale
        samples = self.transform.inverse(eps * scale_u)
        if _reparametrization_trick_grad:
            return samples, {self.resolve_name("scale", self.scale): self.transform.inverse(eps)}
        return samples


def _without_plates(fn):
    """Run ``fn()`` with the active plate stack temporarily empty."""
    stack = _get_plate_stack()
    saved = list(stack)
    stack.clear()
    try:
        return fn()
    finally:
        stack.extend(saved)


def _is_model_node(value):
    return isinstance(value, (RandomParameter, DeterministicParameter))


class _SoftplusHalfNormal(Distribution):
    """Unit HalfNormal(1) using ``InverseSoftPlusTransform`` for bounded unconstrained curvature."""

    has_rsample = True

    def __init__(self):
        super().__init__(InverseSoftPlusTransform(), ContinuousPositive(), ContinuousReal())

    def log_pdf(self, x):
        x = torch.as_tensor(x)
        return 0.5 * math.log(2.0 / math.pi) - 0.5 * (x ** 2)

    def log_pdf_grad(self, x):
        return -torch.as_tensor(x)

    def log_pdf_param_grads(self, x):
        return {}

    def _log_prob_unconstrained(self, x_unconstrained):
        z = torch.as_tensor(x_unconstrained)
        x = self.transform.inverse(z)
        return _bsum(0.5 * math.log(2.0 / math.pi) - 0.5 * (x ** 2) + log_sigmoid(z))

    def _log_prob_grad_unconstrained(self, x_unconstrained):
        z = torch.as_tensor(x_unconstrained)
        x = self.transform.inverse(z)
        return -x * torch.sigmoid(z) + torch.sigmoid(-z)

    def cdf(self, x):
        return torch.erf(torch.as_tensor(x) / math.sqrt(2.0))

    def icdf(self, u):
        return torch.special.ndtri((1.0 + torch.as_tensor(u)) / 2.0)

    def mean(self):
        return torch.tensor(math.sqrt(2.0 / math.pi))

    def variance(self):
        return torch.tensor(1.0 - 2.0 / math.pi)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        samples = torch.randn(_sample_shape(n_samples, ())).abs()
        if _reparametrization_trick_grad:
            return samples, {}
        return samples


class Horseshoe(DeterministicParameter):
    r"""Non-centered hierarchical Horseshoe prior (Carvalho et al., 2010).

    Constructs the scale-mixture prior inside the active :class:`~BayesianDLL.Model`:

    .. math::

        z_j \sim \mathcal{N}(0, 1), \quad
        \lambda_j \sim \mathrm{HalfCauchy}(\gamma_{\text{local}}), \quad
        \tau \sim \mathrm{HalfCauchy}(\tau_0), \quad
        \beta_j = \tau \lambda_j z_j.

    To avoid the heavy-tailed funnel geometry of direct :class:`HalfCauchy`
    variables in unconstrained log space, each half-Cauchy scale is represented
    via its exact Normal–Inverse-Gamma scale mixture (Piironen & Vehtari, 2017):
    with :math:`a_j, c_j \stackrel{\text{i.i.d.}}{\sim} \mathrm{HalfNormal}(1)`,
    the inverse-gamma scale :math:`b_j = c_j^{-2} \sim \mathrm{InvGamma}(1/2, 1/2)`
    gives

    .. math::

        \lambda_j = \gamma_{\text{local}}\, a_j \sqrt{b_j}
        = \gamma_{\text{local}}\, \frac{a_j}{c_j}
        \sim \mathrm{HalfCauchy}(\gamma_{\text{local}}),

    and analogously :math:`\tau = \tau_0\, a_\tau / c_\tau \sim \mathrm{HalfCauchy}(\tau_0)`.
    Each positive half-normal auxiliary uses a softplus bijection so its
    unconstrained log-density has bounded curvature everywhere.

    Parameters
    ----------
    name : str
        Name of the resulting :class:`~BayesianDLL.DeterministicParameter` node
        holding :math:`\boldsymbol{\beta}`. Auxiliary random parameters are
        registered as ``f"{name}_z"``, ``f"{name}_local_a"``,
        ``f"{name}_local_c"``, ``f"{name}_global_a"``, and ``f"{name}_global_c"``.
    shape : int or tuple of int, optional
        Event shape of :math:`\boldsymbol{\beta}` (e.g. number of regression
        coefficients ``P``). Defaults to ``(1,)`` (or enclosing plate shape).
    scale : float or torch.Tensor or Parameter, default 1.0
        Global hyperprior scale :math:`\tau_0 > 0` for :math:`\tau \sim \mathrm{HalfCauchy}(\tau_0)`.
    local_scale : float or torch.Tensor or Parameter, default 1.0
        Local hyperprior scale :math:`\gamma_{\text{local}} > 0`.
    """

    def __init__(self, name, shape=None, scale=1.0, local_scale=1.0):
        z = RandomParameter(f"{name}_z", Normal(0.0, 1.0), shape=shape)
        local_a = RandomParameter(f"{name}_local_a", _SoftplusHalfNormal(), shape=shape)
        local_c = RandomParameter(f"{name}_local_c", _SoftplusHalfNormal(), shape=shape)
        global_a = _without_plates(lambda: RandomParameter(f"{name}_global_a", _SoftplusHalfNormal()))
        global_c = _without_plates(lambda: RandomParameter(f"{name}_global_c", _SoftplusHalfNormal()))

        scale_is_node = _is_model_node(scale)
        local_is_node = _is_model_node(local_scale)
        inputs = [z, local_a, local_c, global_a, global_c]
        if scale_is_node:
            inputs.append(scale)
        if local_is_node:
            inputs.append(local_scale)

        def _unpack_scales(extra, ref):
            idx = 0
            if scale_is_node:
                s_val = extra[idx]
                idx += 1
            else:
                s_val = torch.as_tensor(scale, dtype=ref.dtype, device=ref.device)
            if local_is_node:
                ls_val = extra[idx]
            else:
                ls_val = torch.as_tensor(local_scale, dtype=ref.dtype, device=ref.device)
            return s_val, ls_val

        def forward(z_val, la_val, lc_val, ga_val, gc_val, *extra):
            s_val, ls_val = _unpack_scales(extra, z_val)
            lam = ls_val * (la_val / lc_val)
            tau = s_val * (ga_val / gc_val)
            return z_val * lam * tau

        def vjp(cotangent, z_val, la_val, lc_val, ga_val, gc_val, *extra):
            s_val, ls_val = _unpack_scales(extra, z_val)
            lam_unit = la_val / lc_val
            tau_unit = ga_val / gc_val
            lam = ls_val * lam_unit
            tau = s_val * tau_unit
            grads = {
                z.name: cotangent * lam * tau,
                local_a.name: cotangent * z_val * tau * ls_val / lc_val,
                local_c.name: -cotangent * z_val * tau * lam / lc_val,
                global_a.name: cotangent * z_val * lam * s_val / gc_val,
                global_c.name: -cotangent * z_val * lam * tau / gc_val,
            }
            if scale_is_node:
                grads[scale.name] = cotangent * z_val * lam * tau_unit
            if local_is_node:
                grads[local_scale.name] = cotangent * z_val * tau * lam_unit
            return grads

        super().__init__(name, forward, inputs=inputs, vjp_func=vjp)
        self.z = z
        self.local_a = local_a
        self.local_c = local_c
        self.global_a = global_a
        self.global_c = global_c


class RegularizedHorseshoe(DeterministicParameter):
    r"""Non-centered Regularized (Finnish) Horseshoe prior (Piironen & Vehtari, 2017).

    Extends :class:`Horseshoe` with a finite Student-t slab for large signals so
    weakly identified large coefficients are gently regularized instead of
    escaping to infinity:

    .. math::

        z_j \sim \mathcal{N}(0, 1), \quad
        \lambda_j \sim \mathrm{HalfCauchy}(1), \quad
        \tau \sim \mathrm{HalfCauchy}(\tau_0), \quad
        c^2 \sim \mathrm{InvGamma}\!\left(\frac{\nu}{2}, \frac{\nu s^2}{2}\right),

    .. math::

        \tilde{\lambda}_j = \frac{c \lambda_j}{\sqrt{c^2 + \tau^2 \lambda_j^2}}, \qquad
        \beta_j = \tau \tilde{\lambda}_j z_j.

    Both half-Cauchy scales use the exact unit-scale Normal–Inverse-Gamma
    decomposition (:math:`\lambda_j = a_j / c_j`, :math:`\tau = \tau_0\, a_\tau / c_\tau`
    with :math:`a, c \sim \mathrm{HalfNormal}(1)` under a softplus bijection,
    so :math:`c^{-2} \sim \mathrm{InvGamma}(1/2, 1/2)`) and the slab uses
    :math:`c_{\text{slab}}^2 = s^2 c_{\text{aux}}` with
    :math:`c_{\text{aux}} \sim \mathrm{InvGamma}(\nu/2, \nu/2)`.

    Parameters
    ----------
    name : str
        Name of the resulting :class:`~BayesianDLL.DeterministicParameter` node
        holding :math:`\boldsymbol{\beta}`. Auxiliary random parameters are
        registered as ``f"{name}_z"``, ``f"{name}_local_a"``,
        ``f"{name}_local_c"``, ``f"{name}_global_a"``, ``f"{name}_global_c"``,
        and ``f"{name}_slab_aux"``.
    shape : int or tuple of int, optional
        Event shape of :math:`\boldsymbol{\beta}` (e.g. number of predictors ``P``).
    scale_global : float or torch.Tensor or Parameter, default 1.0
        Global hyperprior scale :math:`\tau_0 > 0` for :math:`\tau \sim \mathrm{HalfCauchy}(\tau_0)`.
    slab_scale : float or torch.Tensor or Parameter, default 2.0
        Slab scale :math:`s > 0` controlling the Student-t tail regularization.
    slab_df : float or torch.Tensor or Parameter, default 4.0
        Slab degrees of freedom :math:`\nu > 0`.
    """

    def __init__(self, name, shape=None, scale_global=1.0, slab_scale=2.0, slab_df=4.0):
        z = RandomParameter(f"{name}_z", Normal(0.0, 1.0), shape=shape)
        local_a = RandomParameter(f"{name}_local_a", _SoftplusHalfNormal(), shape=shape)
        local_c = RandomParameter(f"{name}_local_c", _SoftplusHalfNormal(), shape=shape)
        global_a = _without_plates(lambda: RandomParameter(f"{name}_global_a", _SoftplusHalfNormal()))
        global_c = _without_plates(lambda: RandomParameter(f"{name}_global_c", _SoftplusHalfNormal()))
        half_df = 0.5 * slab_df
        slab_aux = _without_plates(lambda: RandomParameter(f"{name}_slab_aux", InvGamma(half_df, half_df)))

        sg_is_node = _is_model_node(scale_global)
        ss_is_node = _is_model_node(slab_scale)
        inputs = [z, local_a, local_c, global_a, global_c, slab_aux]
        if sg_is_node:
            inputs.append(scale_global)
        if ss_is_node:
            inputs.append(slab_scale)

        def _unpack_scales(extra, ref):
            idx = 0
            if sg_is_node:
                sg_val = extra[idx]
                idx += 1
            else:
                sg_val = torch.as_tensor(scale_global, dtype=ref.dtype, device=ref.device)
            if ss_is_node:
                ss_val = extra[idx]
            else:
                ss_val = torch.as_tensor(slab_scale, dtype=ref.dtype, device=ref.device)
            return sg_val, ss_val

        def forward(z_val, la_val, lc_val, ga_val, gc_val, caux_val, *extra):
            sg_val, ss_val = _unpack_scales(extra, z_val)
            lam = la_val / lc_val
            tau = sg_val * (ga_val / gc_val)
            u = tau * lam
            c = ss_val * torch.sqrt(caux_val)
            c2 = c ** 2
            return z_val * u * c / torch.sqrt(c2 + u ** 2)

        def vjp(cotangent, z_val, la_val, lc_val, ga_val, gc_val, caux_val, *extra):
            sg_val, ss_val = _unpack_scales(extra, z_val)
            lam = la_val / lc_val
            tau_unit = ga_val / gc_val
            tau = sg_val * tau_unit
            u = tau * lam
            sqrt_caux = torch.sqrt(caux_val)
            c = ss_val * sqrt_caux
            c2 = c ** 2
            denom = c2 + u ** 2
            sqrt_denom = torch.sqrt(denom)
            inv_denom_32 = 1.0 / (denom * sqrt_denom)
            d_u = cotangent * z_val * (c2 * c) * inv_denom_32
            d_c = cotangent * z_val * (u ** 3) * inv_denom_32
            grads = {
                z.name: cotangent * u * c / sqrt_denom,
                local_a.name: d_u * tau / lc_val,
                local_c.name: -d_u * u / lc_val,
                global_a.name: d_u * lam * sg_val / gc_val,
                global_c.name: -d_u * u / gc_val,
                slab_aux.name: d_c * ss_val / (2.0 * sqrt_caux),
            }
            if sg_is_node:
                grads[scale_global.name] = d_u * lam * tau_unit
            if ss_is_node:
                grads[slab_scale.name] = d_c * sqrt_caux
            return grads

        super().__init__(name, forward, inputs=inputs, vjp_func=vjp)
        self.z = z
        self.local_a = local_a
        self.local_c = local_c
        self.global_a = global_a
        self.global_c = global_c
        self.slab_aux = slab_aux
