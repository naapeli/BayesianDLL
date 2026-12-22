"""Composable Gaussian time series models with exact likelihoods and gradients."""

from __future__ import annotations

import math

import torch

from ..Distributions._distributions import Distribution, _float_dtype, _device, _sample_shape
from ..Distributions._resolve import resolve
from ..Distributions._state_space import ContinuousReal
from ..Distributions._transforms import IdentityTransform
from . import _kalman
from ._kalman import _mv, _t
from ._lyapunov import _companion, _solve_lyapunov
from ._statespace import StateSpace, _detach, _psd_sqrt, _tt, spectral_radius

_LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _to_tensor(value, dtype, device):
    return resolve(value).to(dtype=dtype, device=device)


def _param_ndim(value):
    """Unbatched ndim of a parameter/tensor/scalar at construction time."""
    if isinstance(value, (int, float)):
        return 0
    return resolve(value).ndim


def _batch_of(tensor, event_ndim):
    if event_ndim == 0:
        return tuple(tensor.shape)
    return tuple(tensor.shape[: tensor.ndim - event_ndim])


def _expand_batch(tensor, batch, event_ndim):
    if event_ndim == 0:
        return tensor.expand(batch)
    return tensor.expand(*batch, *tensor.shape[tensor.ndim - event_ndim :])


def _common_dtype_device(nodes, extra_tensors=()):
    typed = []
    for node in nodes:
        if node is None or isinstance(node, (int, float)):
            continue
        typed.append(resolve(node))
    for tensor in extra_tensors:
        if tensor is not None:
            typed.append(tensor)
    dtype = _float_dtype(*typed)
    device = _device(*typed)
    return dtype, device


def _trace_last2(A):
    return torch.diagonal(A, dim1=-2, dim2=-1).sum(-1)


def _is_stationary(phi, tol=1e-9):
    """Whether the AR polynomial :math:`1 - \\sum_j \\phi_j z^j` has all roots outside the unit circle."""
    if phi.ndim == 0:
        return phi.abs() < 1.0 - tol
    radius = torch.linalg.eigvals(_companion(phi)).abs().amax(-1)
    return radius < 1.0 - tol


def _is_model_node(obj):
    from .._parameters import RandomParameter, DeterministicParameter, ObservedParameter, VariationalParameter
    from .._data import Data
    return isinstance(obj, (RandomParameter, DeterministicParameter, ObservedParameter, VariationalParameter, Data))


# ---------------------------------------------------------------------------
# Lag-polynomial and differencing helpers (from Harvey's ARMA / SARIMA form)
# ---------------------------------------------------------------------------
def _ar_polynomial(phi, Phi, s):
    """Coefficients ``c_1..c_{p+sP}`` of ``1 - sum c_k L^k = (1 - sum phi_i L^i)(1 - sum Phi_j L^{sj})``."""
    p, P = phi.shape[-1], Phi.shape[-1]
    batch = torch.broadcast_shapes(phi.shape[:-1], Phi.shape[:-1])
    c = torch.zeros(*batch, p + s * P, dtype=phi.dtype, device=phi.device)
    c[..., :p] += phi
    for j in range(P):
        c[..., s * (j + 1) - 1] += Phi[..., j]
        c[..., s * (j + 1) : s * (j + 1) + p] -= Phi[..., j : j + 1] * phi
    return c


def _ar_polynomial_vjp(g, phi, Phi, s):
    p, P = phi.shape[-1], Phi.shape[-1]
    g_phi = g[..., :p].clone()
    g_Phi = []
    for j in range(P):
        block = g[..., s * (j + 1) : s * (j + 1) + p]
        g_phi = g_phi - Phi[..., j : j + 1] * block
        g_Phi.append(g[..., s * (j + 1) - 1] - (phi * block).sum(-1))
    return g_phi, (torch.stack(g_Phi, dim=-1) if P else Phi.new_zeros(*g.shape[:-1], 0))


def _ma_polynomial(theta, Theta, s):
    """Coefficients ``e_1..e_{q+sQ}`` of ``1 + sum e_k L^k = (1 + sum theta_i L^i)(1 + sum Theta_j L^{sj})``."""
    q, Q = theta.shape[-1], Theta.shape[-1]
    batch = torch.broadcast_shapes(theta.shape[:-1], Theta.shape[:-1])
    e = torch.zeros(*batch, q + s * Q, dtype=theta.dtype, device=theta.device)
    e[..., :q] += theta
    for j in range(Q):
        e[..., s * (j + 1) - 1] += Theta[..., j]
        e[..., s * (j + 1) : s * (j + 1) + q] += Theta[..., j : j + 1] * theta
    return e


def _ma_polynomial_vjp(g, theta, Theta, s):
    q, Q = theta.shape[-1], Theta.shape[-1]
    g_theta = g[..., :q].clone()
    g_Theta = []
    for j in range(Q):
        block = g[..., s * (j + 1) : s * (j + 1) + q]
        g_theta = g_theta + Theta[..., j : j + 1] * block
        g_Theta.append(g[..., s * (j + 1) - 1] + (theta * block).sum(-1))
    return g_theta, (torch.stack(g_Theta, dim=-1) if Q else Theta.new_zeros(*g.shape[:-1], 0))


def _difference_coefficients(d, D, s):
    """Coefficients ``c_0 = 1, c_1, ...`` of ``(1 - L)^d (1 - L^s)^D``."""
    c = [1.0]
    for _ in range(d):
        c = [a - b for a, b in zip(c + [0.0], [0.0] + c)]
    for _ in range(D):
        shifted = [0.0] * s + c
        c = [a - b for a, b in zip(c + [0.0] * s, shifted)]
    return c


_difference_matrices = {}


def _difference_matrix(N, coefficients, dtype, device):
    """Matrix ``(N - n, N)`` applying the differencing filter."""
    n = len(coefficients) - 1
    key = (N, tuple(coefficients), dtype, device)
    if key not in _difference_matrices:
        D = torch.zeros(N - n, N, dtype=dtype, device=device)
        for k, c in enumerate(coefficients):
            if c != 0:
                D[torch.arange(N - n), torch.arange(N - n) + n - k] = c
        if len(_difference_matrices) > 64:
            _difference_matrices.clear()
        _difference_matrices[key] = D
    return _difference_matrices[key]


def _integrate(w, history, coefficients, keep_history=False):
    """Undo differencing: ``y_t = w_t - sum_{k>=1} c_k y_{t-k}`` started from raw ``history`` (last dim)."""
    n = len(coefficients) - 1
    if n == 0:
        return w
    y = list(history.unbind(-1))
    for t in range(w.shape[-1]):
        nxt = w[..., t]
        for k in range(1, n + 1):
            nxt = nxt - coefficients[k] * y[-k]
        y.append(nxt)
    return torch.stack(y if keep_history else y[n:], dim=-1)


# ---------------------------------------------------------------------------
# Base Component & Composition Algebra
# ---------------------------------------------------------------------------
class Component:
    """Base class for composable Gaussian time series components.

    Components combine additively with ``+`` (producing a :class:`SumComponent`)
    and are passed to :class:`TimeSeries` or wrapped in :class:`Integrated`.
    Each component's ``name`` is used as its key in :meth:`TimeSeries.decompose`.
    """

    def __init__(self, name):
        if not isinstance(name, str) or not name:
            raise ValueError("Component name must be a non-empty string.")
        self.name = name

    def __add__(self, other):
        if isinstance(other, Integrated):
            raise ValueError(
                "Cannot add components outside Integrated(...). "
                "Put all components inside Integrated(comp1 + comp2, ...)."
            )
        if isinstance(other, Component):
            return SumComponent(self, other)
        return NotImplemented

    def __radd__(self, other):
        if isinstance(other, Integrated):
            raise ValueError(
                "Cannot add components outside Integrated(...). "
                "Put all components inside Integrated(comp1 + comp2, ...)."
            )
        if isinstance(other, Component):
            return SumComponent(other, self)
        return NotImplemented

    def _param_specs(self):
        """Yield ``(attr_name, node, event_ndim)`` for every non-None parameter."""
        return ()

    @property
    def is_exogenous(self):
        return False

    @property
    def is_constant(self):
        return False

    @property
    def is_noise(self):
        return False

    @property
    def n_states(self):
        return 0

    def _state_block(self, batch, dtype, device):
        raise NotImplementedError

    def _backward_block(self, Tbar, Zbar, RQRbar, a1bar, P1bar, cache, add):
        raise NotImplementedError


class SumComponent(Component):
    """Additive combination of two or more time series components."""

    def __init__(self, *components):
        flat = []
        for comp in components:
            if isinstance(comp, Integrated):
                raise ValueError(
                    "Cannot add components outside Integrated(...). "
                    "Put all components inside Integrated(comp1 + comp2, ...)."
                )
            elif isinstance(comp, SumComponent):
                flat.extend(comp.components)
            elif isinstance(comp, Component):
                flat.append(comp)
            else:
                raise TypeError(f"Expected a Component, got {type(comp).__name__}.")
        if not flat:
            raise ValueError("SumComponent requires at least one component.")
        super().__init__(name="+".join(c.name for c in flat))
        self.components = tuple(flat)

    def __iter__(self):
        return iter(self.components)

    def __len__(self):
        return len(self.components)

    def __getitem__(self, index):
        return self.components[index]

    def __repr__(self):
        return " + ".join(repr(c) for c in self.components)


# ---------------------------------------------------------------------------
# Noise, Constant & Exogenous Components (0 extra states)
# ---------------------------------------------------------------------------
class WhiteNoise(Component):
    r"""Independent Gaussian observation noise :math:`\varepsilon_t \sim \mathcal{N}(0, \sigma^2)`.

    Multiple :class:`WhiteNoise` components sum their variances
    (:math:`\sum_i \sigma_i^2`).

    Parameters
    ----------
    scale : float or torch.Tensor or Parameter
        Noise standard deviation :math:`\sigma \ge 0`.
    name : str, default "noise"
        Component name.
    """

    def __init__(self, scale, name="noise"):
        super().__init__(name=name)
        self.scale = scale

    def _param_specs(self):
        yield ("scale", self.scale, 0)

    @property
    def is_noise(self):
        return True

    def _eval_var(self, batch, dtype, device):
        scale = _expand_batch(_to_tensor(self.scale, dtype, device), batch, 0)
        return scale ** 2, {"scale": scale}

    def _backward_var(self, Hbar, cache, add):
        add("scale", self.scale, 2.0 * cache["scale"] * Hbar[..., 0, 0])


class Constant(Component):
    r"""Constant mean offset :math:`\mu`.

    Not allowed inside :class:`Integrated` (use ``drift=`` on :class:`Integrated`
    instead).

    Parameters
    ----------
    value : float or torch.Tensor or Parameter
        Constant mean :math:`\mu`.
    name : str, default "constant"
        Component name for :meth:`TimeSeries.decompose`.
    """

    def __init__(self, value, name="constant"):
        super().__init__(name=name)
        self.value = value

    def _param_specs(self):
        yield ("value", self.value, 0)

    @property
    def is_constant(self):
        return True

    def _eval_offset(self, batch, dtype, device, n_steps):
        val = _expand_batch(_to_tensor(self.value, dtype, device), batch, 0)
        steps = 1 if n_steps is None else n_steps
        return val.unsqueeze(-1).expand(*batch, steps), {"val": val}

    def _backward_offset(self, dbar, cache, add):
        add("value", self.value, dbar.sum(-1))


class Exogenous(Component):
    r"""Linear regression component :math:`X_t \beta`.

    Inside :class:`Integrated`, ``features`` are differenced with the same filter
    :math:`(1 - L)^d (1 - L^s)^D` as the observed series.

    Parameters
    ----------
    features : torch.Tensor or Data or Parameter
        Design matrix of shape ``(..., T, p)`` or 1-D vector ``(..., T)``.
    coefs : float or torch.Tensor or Parameter
        Regression coefficients of shape ``(..., p)`` (or scalar for 1 feature).
    name : str, default "exogenous"
        Component name for :meth:`TimeSeries.decompose`.
    """

    def __init__(self, features, coefs, name="exogenous"):
        super().__init__(name=name)
        self.features = features
        self.coefs = coefs
        f_ndim = _param_ndim(features)
        if f_ndim < 1:
            raise ValueError("Exogenous features must be at least 1-D (shape (..., T) or (..., T, p)).")
        c_ndim = _param_ndim(coefs)
        if f_ndim == 1:
            self._features_event_ndim = 1
            self._coefs_event_ndim = 0
        else:
            self._features_event_ndim = 2
            self._coefs_event_ndim = 0 if c_ndim == 0 else 1

    def _param_specs(self):
        yield ("features", self.features, self._features_event_ndim)
        yield ("coefs", self.coefs, self._coefs_event_ndim)

    @property
    def is_exogenous(self):
        return True

    def _eval_offset(self, batch, dtype, device, features_override=None):
        """Return ``(offset, cache)`` with ``offset`` of shape ``(*batch, T)``."""
        if features_override is None:
            X = _expand_batch(_to_tensor(self.features, dtype, device), batch, self._features_event_ndim)
        else:
            X_raw = torch.as_tensor(features_override, dtype=dtype, device=device)
            if self._features_event_ndim == 1:
                if X_raw.ndim == 2 and X_raw.shape[-1] == 1:
                    X_raw = X_raw[..., 0]
                X = _expand_batch(X_raw, batch, 1)
            else:
                if X_raw.ndim == 1:
                    X_raw = X_raw.unsqueeze(-1)
                X = _expand_batch(X_raw, batch, 2)

        beta = _expand_batch(_to_tensor(self.coefs, dtype, device), batch, self._coefs_event_ndim)

        if self._features_event_ndim == 1:
            offset = X * beta[..., None]
        elif self._coefs_event_ndim == 0:
            if X.shape[-1] != 1:
                raise ValueError(f"Scalar coefs requires 1 feature column; got {X.shape[-1]}.")
            offset = X[..., 0] * beta[..., None]
        else:
            if X.shape[-1] != beta.shape[-1]:
                raise ValueError(f"Feature dimension {X.shape[-1]} does not match coefs dimension {beta.shape[-1]}.")
            offset = (X @ beta[..., None])[..., 0]
        return offset, {"X": X, "beta": beta}

    def _backward_offset(self, dbar, cache, add):
        """``dbar`` has shape ``(*B, T)``."""
        X, beta = cache["X"], cache["beta"]
        if self._features_event_ndim == 1:
            add("coefs", self.coefs, (dbar * X).sum(-1))
            add("features", self.features, dbar * beta[..., None])
        elif self._coefs_event_ndim == 0:
            add("coefs", self.coefs, (dbar * X[..., 0]).sum(-1))
            add("features", self.features, (dbar * beta[..., None])[..., None])
        else:
            add("coefs", self.coefs, (X.transpose(-1, -2) @ dbar[..., None])[..., 0])
            add("features", self.features, dbar[..., None] * beta[..., None, :])


# ---------------------------------------------------------------------------
# State-Space Components
# ---------------------------------------------------------------------------
class Level(Component):
    r"""Local level (Gaussian random walk) component.

    .. math::

        \mu_{t+1} = \mu_t + c + \eta_t, \qquad \eta_t \sim \mathcal{N}(0, \sigma_\mu^2), \qquad
        \mu_1 \sim \mathcal{N}(m_1, v_1)

    with optional constant drift :math:`c` per step.

    Parameters
    ----------
    scale : float or torch.Tensor or Parameter
        Innovation standard deviation :math:`\sigma_\mu \ge 0`.
    init_mean : float or torch.Tensor or Parameter, default 0.0
        Initial level mean :math:`m_1`.
    init_var : float or torch.Tensor or Parameter, optional
        Initial level variance :math:`v_1 > 0` (defaults to ``100.0`` when
        neither ``init_var`` nor ``init_scale`` is given).
    init_scale : float or torch.Tensor or Parameter, optional
        Initial level standard deviation :math:`s_1 > 0` (:math:`v_1 = s_1^2`).
        Mutually exclusive with ``init_var``.
    drift : float or torch.Tensor or Parameter, optional
        Optional constant drift :math:`c` per step.
    name : str, default "level"
        Component name for :meth:`TimeSeries.decompose`.
    """

    def __init__(self, scale, init_mean=0.0, init_var=None, init_scale=None, drift=None, name="level"):
        super().__init__(name=name)
        if init_var is not None and init_scale is not None:
            raise ValueError("Give at most one of init_var and init_scale for Level.")
        self.scale = scale
        self.init_mean = init_mean
        if init_scale is not None:
            self.init_scale = init_scale
            self.init_var = None
        else:
            self.init_scale = None
            self.init_var = 1e2 if init_var is None else init_var
        self.drift = drift

    def _param_specs(self):
        yield ("scale", self.scale, 0)
        yield ("init_mean", self.init_mean, 0)
        if self.init_scale is not None:
            yield ("init_scale", self.init_scale, 0)
        else:
            yield ("init_var", self.init_var, 0)
        if self.drift is not None:
            yield ("drift", self.drift, 0)

    @property
    def n_states(self):
        return 2 if self.drift is not None else 1

    def _resolve_init_var(self, batch, dtype, device):
        if self.init_scale is not None:
            s0 = _expand_batch(_to_tensor(self.init_scale, dtype, device), batch, 0)
            return s0 ** 2, s0, s0 > 0
        v0 = _expand_batch(_to_tensor(self.init_var, dtype, device), batch, 0)
        return v0, None, v0 > 0

    def _state_block(self, batch, dtype, device):
        scale = _expand_batch(_to_tensor(self.scale, dtype, device), batch, 0)
        init_mean = _expand_batch(_to_tensor(self.init_mean, dtype, device), batch, 0)
        v0, s0, stable = self._resolve_init_var(batch, dtype, device)
        v0_safe = torch.where(stable, v0, torch.ones_like(v0))

        if self.drift is None:
            T = torch.ones(*batch, 1, 1, dtype=dtype, device=device)
            Z = torch.ones(*batch, 1, 1, dtype=dtype, device=device)
            R = torch.ones(*batch, 1, 1, dtype=dtype, device=device)
            Q = (scale ** 2)[..., None, None]
            RQR = Q
            a1 = init_mean[..., None]
            P1 = v0_safe[..., None, None]
            cache = {"scale": scale, "init_scale": s0}
            return T, Z, R, Q, RQR, a1, P1, stable, cache

        drift = _expand_batch(_to_tensor(self.drift, dtype, device), batch, 0)
        T = torch.zeros(*batch, 2, 2, dtype=dtype, device=device)
        T[..., 0, 0] = 1.0
        T[..., 0, 1] = 1.0
        T[..., 1, 1] = 1.0
        Z = torch.zeros(*batch, 1, 2, dtype=dtype, device=device)
        Z[..., 0, 0] = 1.0
        R = torch.zeros(*batch, 2, 1, dtype=dtype, device=device)
        R[..., 0, 0] = 1.0
        Q = (scale ** 2)[..., None, None]
        RQR = torch.zeros(*batch, 2, 2, dtype=dtype, device=device)
        RQR[..., 0, 0] = scale ** 2
        a1 = torch.stack([init_mean, drift], dim=-1)
        P1 = torch.zeros(*batch, 2, 2, dtype=dtype, device=device)
        P1[..., 0, 0] = v0_safe
        cache = {"scale": scale, "init_scale": s0}
        return T, Z, R, Q, RQR, a1, P1, stable, cache

    def _backward_block(self, Tbar, Zbar, RQRbar, a1bar, P1bar, cache, add):
        add("scale", self.scale, 2.0 * cache["scale"] * RQRbar[..., 0, 0])
        add("init_mean", self.init_mean, a1bar[..., 0])
        if self.init_scale is not None:
            add("init_scale", self.init_scale, 2.0 * cache["init_scale"] * P1bar[..., 0, 0])
        else:
            add("init_var", self.init_var, P1bar[..., 0, 0])
        if self.drift is not None:
            add("drift", self.drift, a1bar[..., 1])


class Trend(Component):
    r"""Local linear, smooth, or damped trend component.

    .. math::

        \mu_{t+1} = \mu_t + \beta_t + \eta_{\mu,t}, \qquad
        \beta_{t+1} = \phi \beta_t + \eta_{\beta,t}

    with :math:`\eta_{\mu,t} \sim \mathcal{N}(0, \sigma_\mu^2)` and
    :math:`\eta_{\beta,t} \sim \mathcal{N}(0, \sigma_\beta^2)`. When
    ``level_scale=None`` (default), :math:`\eta_{\mu,t} \equiv 0` (smooth trend);
    when :math:`\phi \in (0, 1)`, the slope decays toward zero.

    Parameters
    ----------
    slope_scale : float or torch.Tensor or Parameter
        Slope innovation standard deviation :math:`\sigma_\beta \ge 0`.
    level_scale : float or torch.Tensor or Parameter, optional
        Level innovation standard deviation :math:`\sigma_\mu \ge 0` (``None`` for smooth trend).
    damping : float or torch.Tensor or Parameter, default 1.0
        Slope persistence :math:`\phi`.
    init_mean : torch.Tensor or Parameter, optional
        Initial state mean :math:`(\mu_1, \beta_1)` of shape ``(..., 2)`` (default: zeros).
    init_cov : float or torch.Tensor or Parameter, optional
        Initial covariance of shape ``(..., 2, 2)`` or scalar variance
        (``init_cov * I_2``). Defaults to ``100 * I_2``.
    name : str, default "trend"
        Component name for :meth:`TimeSeries.decompose`.
    """

    def __init__(self, slope_scale, level_scale=None, damping=1.0, init_mean=None, init_cov=None, name="trend"):
        super().__init__(name=name)
        self.slope_scale = slope_scale
        self.level_scale = level_scale
        self.damping = damping
        self.init_mean = init_mean
        self.init_cov = init_cov
        self._init_cov_scalar = init_cov is not None and _param_ndim(init_cov) == 0

    def _param_specs(self):
        yield ("slope_scale", self.slope_scale, 0)
        if self.level_scale is not None:
            yield ("level_scale", self.level_scale, 0)
        yield ("damping", self.damping, 0)
        if self.init_mean is not None:
            yield ("init_mean", self.init_mean, 1)
        if self.init_cov is not None:
            yield ("init_cov", self.init_cov, 0 if self._init_cov_scalar else 2)

    @property
    def n_states(self):
        return 2

    def _state_block(self, batch, dtype, device):
        slope_scale = _expand_batch(_to_tensor(self.slope_scale, dtype, device), batch, 0)
        damping = _expand_batch(_to_tensor(self.damping, dtype, device), batch, 0)

        T = torch.zeros(*batch, 2, 2, dtype=dtype, device=device)
        T[..., 0, 0] = 1.0
        T[..., 0, 1] = 1.0
        T[..., 1, 1] = damping

        Z = torch.zeros(*batch, 1, 2, dtype=dtype, device=device)
        Z[..., 0, 0] = 1.0

        if self.level_scale is None:
            level_scale = None
            R = torch.zeros(*batch, 2, 1, dtype=dtype, device=device)
            R[..., 1, 0] = 1.0
            Q = (slope_scale ** 2)[..., None, None]
            RQR = torch.zeros(*batch, 2, 2, dtype=dtype, device=device)
            RQR[..., 1, 1] = slope_scale ** 2
        else:
            level_scale = _expand_batch(_to_tensor(self.level_scale, dtype, device), batch, 0)
            R = torch.eye(2, dtype=dtype, device=device).expand(*batch, 2, 2)
            Q = torch.zeros(*batch, 2, 2, dtype=dtype, device=device)
            Q[..., 0, 0] = level_scale ** 2
            Q[..., 1, 1] = slope_scale ** 2
            RQR = Q

        if self.init_mean is None:
            a1 = torch.zeros(*batch, 2, dtype=dtype, device=device)
        else:
            a1 = _expand_batch(_to_tensor(self.init_mean, dtype, device), batch, 1)

        eye2 = torch.eye(2, dtype=dtype, device=device)
        if self.init_cov is None:
            P1 = (1e2 * eye2).expand(*batch, 2, 2)
            stable = torch.ones(batch, dtype=torch.bool, device=device)
        elif self._init_cov_scalar:
            iv = _expand_batch(_to_tensor(self.init_cov, dtype, device), batch, 0)
            stable = iv > 0
            iv_safe = torch.where(stable, iv, torch.ones_like(iv))
            P1 = iv_safe[..., None, None] * eye2
        else:
            P1 = _expand_batch(_to_tensor(self.init_cov, dtype, device), batch, 2)
            stable = torch.ones(batch, dtype=torch.bool, device=device)

        cache = {"slope_scale": slope_scale, "level_scale": level_scale}
        return T, Z, R, Q, RQR, a1, P1, stable, cache

    def _backward_block(self, Tbar, Zbar, RQRbar, a1bar, P1bar, cache, add):
        add("slope_scale", self.slope_scale, 2.0 * cache["slope_scale"] * RQRbar[..., 1, 1])
        if self.level_scale is not None:
            add("level_scale", self.level_scale, 2.0 * cache["level_scale"] * RQRbar[..., 0, 0])
        add("damping", self.damping, Tbar[..., 1, 1])
        if self.init_mean is not None:
            add("init_mean", self.init_mean, a1bar)
        if self.init_cov is not None:
            if self._init_cov_scalar:
                add("init_cov", self.init_cov, _trace_last2(P1bar))
            else:
                add("init_cov", self.init_cov, P1bar)


class Seasonal(Component):
    r"""Periodic seasonal component (dummy-variable or trigonometric form).

    * ``method="dummy"``: :math:`s - 1` states summing to zero over period :math:`s`.
    * ``method="trigonometric"``: harmonic pairs rotated by :math:`2\pi j / s`
      for :math:`j = 1, \dots, H` (plus an alternating Nyquist state if :math:`2H = s`).

    Parameters
    ----------
    period : int
        Seasonal period :math:`s \ge 2`.
    scale : float or torch.Tensor or Parameter, optional
        Seasonal innovation standard deviation :math:`\sigma_s \ge 0` (``None`` for deterministic).
    method : {"dummy", "trigonometric"}, default "dummy"
        State-space parameterisation.
    harmonics : int, optional
        Number of harmonics :math:`H \in \{1, \dots, \lfloor s / 2 \rfloor\}` for
        ``method="trigonometric"`` (default: :math:`\lfloor s / 2 \rfloor`).
    init_var : float or torch.Tensor or Parameter, default 100.0
        Initial variance on each seasonal state.
    name : str, default "seasonal"
        Component name for :meth:`TimeSeries.decompose`.
    """

    def __init__(self, period, scale=None, method="dummy", harmonics=None, init_var=1e2, name="seasonal"):
        super().__init__(name=name)
        period = int(period)
        if period < 2:
            raise ValueError("Seasonal period must be an integer >= 2.")
        if method not in ("dummy", "trigonometric"):
            raise ValueError("Seasonal method must be 'dummy' or 'trigonometric'.")
        max_harmonics = period // 2
        if method == "dummy":
            if harmonics is not None:
                raise ValueError("harmonics is only supported for method='trigonometric'.")
            self.harmonics = None
            self._n_states = period - 1
        else:
            if harmonics is None:
                harmonics = max_harmonics
            else:
                harmonics = int(harmonics)
                if harmonics < 1 or harmonics > max_harmonics:
                    raise ValueError(f"harmonics must be between 1 and {max_harmonics} for period={period}.")
            self.harmonics = harmonics
            self._n_states = 2 * harmonics - (1 if 2 * harmonics == period else 0)
        self.period = period
        self.scale = scale
        self.method = method
        self.init_var = init_var

    def _param_specs(self):
        if self.scale is not None:
            yield ("scale", self.scale, 0)
        yield ("init_var", self.init_var, 0)

    @property
    def n_states(self):
        return self._n_states

    def _base_matrices(self, dtype, device):
        m = self._n_states
        T = torch.zeros(m, m, dtype=dtype, device=device)
        Z = torch.zeros(1, m, dtype=dtype, device=device)
        if self.method == "dummy":
            T[0, :] = -1.0
            if m > 1:
                idx = torch.arange(m - 1, device=device)
                T[idx + 1, idx] = 1.0
            Z[0, 0] = 1.0
        else:
            pos = 0
            for j in range(1, self.harmonics + 1):
                if 2 * j == self.period:
                    T[pos, pos] = -1.0
                    Z[0, pos] = 1.0
                    pos += 1
                else:
                    freq = 2.0 * math.pi * j / self.period
                    c, s = math.cos(freq), math.sin(freq)
                    T[pos, pos] = c
                    T[pos, pos + 1] = s
                    T[pos + 1, pos] = -s
                    T[pos + 1, pos + 1] = c
                    Z[0, pos] = 1.0
                    pos += 2
        return T, Z

    def _state_block(self, batch, dtype, device):
        m = self._n_states
        T0, Z0 = self._base_matrices(dtype, device)
        T = T0.expand(*batch, m, m)
        Z = Z0.expand(*batch, 1, m)
        init_var = _expand_batch(_to_tensor(self.init_var, dtype, device), batch, 0)
        stable = init_var > 0
        iv_safe = torch.where(stable, init_var, torch.ones_like(init_var))
        eye_m = torch.eye(m, dtype=dtype, device=device)
        a1 = torch.zeros(*batch, m, dtype=dtype, device=device)
        P1 = iv_safe[..., None, None] * eye_m

        if self.scale is None:
            scale = None
            R = torch.zeros(*batch, m, 0, dtype=dtype, device=device)
            Q = torch.zeros(*batch, 0, 0, dtype=dtype, device=device)
            RQR = torch.zeros(*batch, m, m, dtype=dtype, device=device)
        else:
            scale = _expand_batch(_to_tensor(self.scale, dtype, device), batch, 0)
            s2 = scale ** 2
            if self.method == "dummy":
                R = torch.zeros(*batch, m, 1, dtype=dtype, device=device)
                R[..., 0, 0] = 1.0
                Q = s2[..., None, None]
                RQR = torch.zeros(*batch, m, m, dtype=dtype, device=device)
                RQR[..., 0, 0] = s2
            else:
                R = eye_m.expand(*batch, m, m)
                Q = s2[..., None, None] * eye_m
                RQR = Q

        cache = {"scale": scale}
        return T, Z, R, Q, RQR, a1, P1, stable, cache

    def _backward_block(self, Tbar, Zbar, RQRbar, a1bar, P1bar, cache, add):
        if self.scale is not None:
            if self.method == "dummy":
                g_scale = 2.0 * cache["scale"] * RQRbar[..., 0, 0]
            else:
                g_scale = 2.0 * cache["scale"] * _trace_last2(RQRbar)
            add("scale", self.scale, g_scale)
        add("init_var", self.init_var, _trace_last2(P1bar))


class Cycle(Component):
    r"""Damped stochastic trigonometric cycle component.

    .. math::

        \begin{pmatrix} \psi_{t+1} \\ \psi^*_{t+1} \end{pmatrix}
        = \rho \begin{pmatrix} \cos\lambda & \sin\lambda \\ -\sin\lambda & \cos\lambda \end{pmatrix}
          \begin{pmatrix} \psi_t \\ \psi^*_t \end{pmatrix}
        + \begin{pmatrix} \kappa_t \\ \kappa^*_t \end{pmatrix},
        \qquad \lambda = \frac{2\pi}{\text{period}},
        \qquad \kappa_t, \kappa^*_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_\kappa^2)

    When ``init_var=None`` (default), starts from the exact stationary
    covariance :math:`P_1 = \frac{\sigma_\kappa^2}{1 - \rho^2} I_2`, requiring
    :math:`|\rho| < 1`.

    Parameters
    ----------
    period : float or torch.Tensor or Parameter
        Cycle period :math:`p > 0`.
    damping : float or torch.Tensor or Parameter
        Damping factor :math:`\rho`.
    scale : float or torch.Tensor or Parameter
        Cycle innovation standard deviation :math:`\sigma_\kappa \ge 0`.
    init_var : float or torch.Tensor or Parameter, optional
        Initial state variance (``None`` for stationary covariance).
    name : str, default "cycle"
        Component name for :meth:`TimeSeries.decompose`.
    """

    def __init__(self, period, damping, scale, init_var=None, name="cycle"):
        super().__init__(name=name)
        self.period = period
        self.damping = damping
        self.scale = scale
        self.init_var = init_var

    def _param_specs(self):
        yield ("period", self.period, 0)
        yield ("damping", self.damping, 0)
        yield ("scale", self.scale, 0)
        if self.init_var is not None:
            yield ("init_var", self.init_var, 0)

    @property
    def n_states(self):
        return 2

    def _state_block(self, batch, dtype, device):
        period = _expand_batch(_to_tensor(self.period, dtype, device), batch, 0)
        damping = _expand_batch(_to_tensor(self.damping, dtype, device), batch, 0)
        scale = _expand_batch(_to_tensor(self.scale, dtype, device), batch, 0)

        stable = period > 0
        period_safe = torch.where(period > 0, period, torch.ones_like(period))
        freq = (2.0 * math.pi) / period_safe
        c, s = torch.cos(freq), torch.sin(freq)

        T = torch.zeros(*batch, 2, 2, dtype=dtype, device=device)
        T[..., 0, 0] = damping * c
        T[..., 0, 1] = damping * s
        T[..., 1, 0] = -damping * s
        T[..., 1, 1] = damping * c

        Z = torch.zeros(*batch, 1, 2, dtype=dtype, device=device)
        Z[..., 0, 0] = 1.0

        eye2 = torch.eye(2, dtype=dtype, device=device)
        s2 = scale ** 2
        R = eye2.expand(*batch, 2, 2)
        Q = s2[..., None, None] * eye2
        RQR = Q
        a1 = torch.zeros(*batch, 2, dtype=dtype, device=device)

        if self.init_var is None:
            stat_ok = damping.abs() < 1.0 - 1e-9
            stable = stable & stat_ok
            denom = torch.where(stat_ok, 1.0 - damping ** 2, torch.ones_like(damping))
            p0 = s2 / denom
            P1 = p0[..., None, None] * eye2
            cache = {"period": period_safe, "damping": damping, "scale": scale, "c": c, "s": s, "denom": denom}
        else:
            init_var = _expand_batch(_to_tensor(self.init_var, dtype, device), batch, 0)
            stable = stable & (init_var > 0)
            iv_safe = torch.where(init_var > 0, init_var, torch.ones_like(init_var))
            P1 = iv_safe[..., None, None] * eye2
            cache = {"period": period_safe, "damping": damping, "scale": scale, "c": c, "s": s, "denom": None}

        return T, Z, R, Q, RQR, a1, P1, stable, cache

    def _backward_block(self, Tbar, Zbar, RQRbar, a1bar, P1bar, cache, add):
        period = cache["period"]
        damping = cache["damping"]
        scale = cache["scale"]
        c, s = cache["c"], cache["s"]

        diag_sum = Tbar[..., 0, 0] + Tbar[..., 1, 1]
        skew_diff = Tbar[..., 0, 1] - Tbar[..., 1, 0]

        g_damping = c * diag_sum + s * skew_diff
        g_freq = damping * (-s * diag_sum + c * skew_diff)
        g_period = -(2.0 * math.pi / (period ** 2)) * g_freq
        g_scale = 2.0 * scale * _trace_last2(RQRbar)

        tr_P = _trace_last2(P1bar)
        if self.init_var is None:
            denom = cache["denom"]
            g_scale = g_scale + (2.0 * scale / denom) * tr_P
            g_damping = g_damping + (2.0 * damping * (scale ** 2) / (denom ** 2)) * tr_P
        else:
            add("init_var", self.init_var, tr_P)

        add("period", self.period, g_period)
        add("damping", self.damping, g_damping)
        add("scale", self.scale, g_scale)


class AR(Component):
    r"""Autoregressive AR(:math:`p`) component.

    .. math::

        u_t = \sum_{j=1}^p \phi_j u_{t-j} + \sigma \eta_t, \qquad \eta_t \sim \mathcal{N}(0, 1)

    Combine with :class:`Constant` for a non-zero mean.

    * ``init="stationary"`` (default): exact stationary initial distribution
      (non-stationary coefficients yield log density ``-inf``).
    * ``init="normal"``: Gaussian initial state :math:`\mathcal{N}(\text{init\_mean}, P_1)`
      via ``init_scale``, ``init_var``, or ``init_cov`` (default ``init_var=100.0``),
      allowing non-stationary coefficients.

    Parameters
    ----------
    phi : float or torch.Tensor or Parameter
        AR coefficients :math:`(\phi_1, \dots, \phi_p)` of shape ``(..., p)``,
        or a scalar for unbatched AR(1) (use shape ``(..., 1)`` for batched AR(1)).
    scale : float or torch.Tensor or Parameter, default 1.0
        Innovation standard deviation :math:`\sigma \ge 0`.
    init : {"stationary", "normal"}, default "stationary"
        Initial state distribution mode.
    init_mean : float or torch.Tensor or Parameter, default 0.0
        Initial state mean when ``init="normal"``; scalar or shape ``(..., p)``.
    init_scale : float or torch.Tensor or Parameter, optional
        Initial state standard deviation when ``init="normal"``; scalar or ``(..., p)``.
    init_var : float or torch.Tensor or Parameter, optional
        Initial state variance when ``init="normal"``; scalar or ``(..., p)``.
    init_cov : torch.Tensor or Parameter, optional
        Full initial state covariance ``(..., p, p)`` when ``init="normal"``.
    name : str, default "ar"
        Component name for :meth:`TimeSeries.decompose`.
    """

    def __init__(
        self,
        phi,
        scale=1.0,
        init="stationary",
        init_mean=0.0,
        init_scale=None,
        init_var=None,
        init_cov=None,
        name="ar",
    ):
        super().__init__(name=name)
        if init not in ("stationary", "normal"):
            raise ValueError("AR init must be 'stationary' or 'normal'.")
        n_cov_args = sum(x is not None for x in (init_scale, init_var, init_cov))
        if init == "stationary":
            if n_cov_args > 0:
                raise ValueError("init_scale, init_var, and init_cov require init='normal'.")
        else:
            if n_cov_args > 1:
                raise ValueError("Give at most one of init_scale, init_var, and init_cov for AR.")

        self.phi = phi
        self.scale = scale
        self.init = init
        self._phi_scalar = _param_ndim(phi) == 0
        self._order = 1 if self._phi_scalar else int(resolve(phi).shape[-1])
        if self._order < 1:
            raise ValueError("AR phi must have at least one coefficient.")

        if init == "normal":
            self.init_mean = init_mean
            self._init_mean_scalar = self._is_scalar_for_order(init_mean)
            self.init_scale = init_scale
            self.init_cov = init_cov
            self.init_var = 1e2 if (init_scale is None and init_var is None and init_cov is None) else init_var
            self._init_scale_scalar = None if init_scale is None else self._is_scalar_for_order(init_scale)
            self._init_var_scalar = None if self.init_var is None else self._is_scalar_for_order(self.init_var)
        else:
            self.init_mean = None
            self.init_scale = None
            self.init_var = None
            self.init_cov = None
            self._init_mean_scalar = True
            self._init_scale_scalar = None
            self._init_var_scalar = None

    def _is_scalar_for_order(self, value):
        ndim = _param_ndim(value)
        if ndim == 0:
            return True
        last = int(resolve(value).shape[-1])
        if self._order > 1 and last == 1:
            return True
        if last != self._order:
            raise ValueError(f"Expected scalar or trailing dimension {self._order} for AR({self._order}); got {last}.")
        return False

    def _param_specs(self):
        yield ("phi", self.phi, 0 if self._phi_scalar else 1)
        yield ("scale", self.scale, 0)
        if self.init == "normal":
            yield ("init_mean", self.init_mean, 0 if self._init_mean_scalar else 1)
            if self.init_scale is not None:
                yield ("init_scale", self.init_scale, 0 if self._init_scale_scalar else 1)
            elif self.init_var is not None:
                yield ("init_var", self.init_var, 0 if self._init_var_scalar else 1)
            elif self.init_cov is not None:
                yield ("init_cov", self.init_cov, 2)

    @property
    def order(self):
        return self._order

    @property
    def n_states(self):
        return self._order

    def _state_block(self, batch, dtype, device):
        p = self._order
        if self._phi_scalar:
            phi = _expand_batch(_to_tensor(self.phi, dtype, device), batch, 0)[..., None]
        else:
            phi = _expand_batch(_to_tensor(self.phi, dtype, device), batch, 1)
        scale = _expand_batch(_to_tensor(self.scale, dtype, device), batch, 0)

        T = torch.zeros(*batch, p, p, dtype=dtype, device=device)
        T[..., 0, :] = phi
        if p > 1:
            idx = torch.arange(p - 1, device=device)
            T[..., idx + 1, idx] = 1.0

        Z = torch.zeros(*batch, 1, p, dtype=dtype, device=device)
        Z[..., 0, 0] = 1.0
        R = torch.zeros(*batch, p, 1, dtype=dtype, device=device)
        R[..., 0, 0] = 1.0
        s2 = scale ** 2
        Q = s2[..., None, None]
        RQR = torch.zeros(*batch, p, p, dtype=dtype, device=device)
        RQR[..., 0, 0] = s2

        if self.init == "stationary":
            a1 = torch.zeros(*batch, p, dtype=dtype, device=device)
            stable = spectral_radius(T) < 1.0 - 1e-9
            T_safe = torch.where(stable[..., None, None], T, torch.zeros_like(T))
            P1 = _solve_lyapunov(T_safe, RQR)
            P1 = 0.5 * (P1 + _t(P1))
            cache = {"scale": scale, "T_safe": T_safe, "P1": P1, "stationary": True}
            return T_safe, Z, R, Q, RQR, a1, P1, stable, cache

        # init == "normal"
        if self._init_mean_scalar:
            m0 = _expand_batch(_to_tensor(self.init_mean, dtype, device), batch, 0)
            a1 = m0[..., None].expand(*batch, p)
        else:
            a1 = _expand_batch(_to_tensor(self.init_mean, dtype, device), batch, 1)

        eye_p = torch.eye(p, dtype=dtype, device=device)
        s0_cache = None
        if self.init_scale is not None:
            if self._init_scale_scalar:
                s0 = _expand_batch(_to_tensor(self.init_scale, dtype, device), batch, 0)
                stable = s0 > 0
                s0_safe = torch.where(stable, s0, torch.ones_like(s0))
                P1 = (s0_safe ** 2)[..., None, None] * eye_p
            else:
                s0 = _expand_batch(_to_tensor(self.init_scale, dtype, device), batch, 1)
                stable = (s0 > 0).all(-1)
                s0_safe = torch.where(stable[..., None], s0, torch.ones_like(s0))
                P1 = torch.diag_embed(s0_safe ** 2)
            s0_cache = s0
        elif self.init_var is not None:
            if self._init_var_scalar:
                v0 = _expand_batch(_to_tensor(self.init_var, dtype, device), batch, 0)
                stable = v0 > 0
                v0_safe = torch.where(stable, v0, torch.ones_like(v0))
                P1 = v0_safe[..., None, None] * eye_p
            else:
                v0 = _expand_batch(_to_tensor(self.init_var, dtype, device), batch, 1)
                stable = (v0 > 0).all(-1)
                v0_safe = torch.where(stable[..., None], v0, torch.ones_like(v0))
                P1 = torch.diag_embed(v0_safe)
        else:
            P1 = _expand_batch(_to_tensor(self.init_cov, dtype, device), batch, 2)
            stable = torch.ones(batch, dtype=torch.bool, device=device)

        cache = {"scale": scale, "T_safe": T, "P1": P1, "stationary": False, "init_scale": s0_cache}
        return T, Z, R, Q, RQR, a1, P1, stable, cache

    def _backward_block(self, Tbar, Zbar, RQRbar, a1bar, P1bar, cache, add):
        if cache["stationary"]:
            Lam = _solve_lyapunov(cache["T_safe"], P1bar, transpose=True)
            Tbar = Tbar + 2.0 * Lam @ cache["T_safe"] @ cache["P1"]
            RQRbar = RQRbar + Lam
        g_phi = Tbar[..., 0, :]
        if self._phi_scalar:
            g_phi = g_phi[..., 0]
        add("phi", self.phi, g_phi)
        add("scale", self.scale, 2.0 * cache["scale"] * RQRbar[..., 0, 0])

        if self.init == "normal":
            add("init_mean", self.init_mean, a1bar.sum(-1) if self._init_mean_scalar else a1bar)
            diag_P = torch.diagonal(P1bar, dim1=-2, dim2=-1)
            if self.init_scale is not None:
                s0 = cache["init_scale"]
                if self._init_scale_scalar:
                    add("init_scale", self.init_scale, 2.0 * s0 * diag_P.sum(-1))
                else:
                    add("init_scale", self.init_scale, 2.0 * s0 * diag_P)
            elif self.init_var is not None:
                add("init_var", self.init_var, diag_P.sum(-1) if self._init_var_scalar else diag_P)
            elif self.init_cov is not None:
                add("init_cov", self.init_cov, P1bar)


class ARMA(Component):
    r"""Stationary :math:`\mathrm{ARMA}(p, q)` / :math:`\mathrm{SARMA}(p, q)(P, Q)_s` component.

    .. math::

        \phi(L)\,\Phi(L^s)\, u_t = \theta(L)\,\Theta(L^s)\, \sigma \varepsilon_t,
        \qquad \varepsilon_t \sim \mathcal{N}(0, 1)

    with :math:`\phi(L) = 1 - \sum_i \phi_i L^i`,
    :math:`\Phi(L^s) = 1 - \sum_j \Phi_j L^{sj}`,
    :math:`\theta(L) = 1 + \sum_i \theta_i L^i`, and
    :math:`\Theta(L^s) = 1 + \sum_j \Theta_j L^{sj}`. Starts from its exact
    stationary distribution (non-stationary AR polynomials yield log density
    ``-inf``). Wrap in :class:`Integrated` for ARIMA/SARIMA.

    Parameters
    ----------
    ar : float or torch.Tensor or Parameter, optional
        AR coefficients :math:`(\phi_1, \dots, \phi_p)` of shape ``(..., p)`` or scalar.
    ma : float or torch.Tensor or Parameter, optional
        MA coefficients :math:`(\theta_1, \dots, \theta_q)` of shape ``(..., q)`` or scalar.
    scale : float or torch.Tensor or Parameter, default 1.0
        Innovation standard deviation :math:`\sigma > 0`.
    seasonal_ar : float or torch.Tensor or Parameter, optional
        Seasonal AR coefficients :math:`(\Phi_1, \dots, \Phi_P)` of shape ``(..., P)`` or scalar.
    seasonal_ma : float or torch.Tensor or Parameter, optional
        Seasonal MA coefficients :math:`(\Theta_1, \dots, \Theta_Q)` of shape ``(..., Q)`` or scalar.
    period : int, optional
        Seasonal period :math:`s \ge 2` (required for seasonal terms).
    name : str, default "arma"
        Component name for :meth:`TimeSeries.decompose`.
    """

    def __init__(self, ar=None, ma=None, scale=1.0, seasonal_ar=None, seasonal_ma=None, period=None, name="arma"):
        super().__init__(name=name)
        if (seasonal_ar is not None or seasonal_ma is not None) and (period is None or int(period) < 2):
            raise ValueError("Seasonal AR/MA terms require period >= 2.")
        self.ar = ar
        self.ma = ma
        self.scale = scale
        self.seasonal_ar = seasonal_ar
        self.seasonal_ma = seasonal_ma
        self.period = None if period is None else int(period)

        self._ar_scalar = ar is not None and _param_ndim(ar) == 0
        self._ma_scalar = ma is not None and _param_ndim(ma) == 0
        self._sar_scalar = seasonal_ar is not None and _param_ndim(seasonal_ar) == 0
        self._sma_scalar = seasonal_ma is not None and _param_ndim(seasonal_ma) == 0

        self._p = 0 if ar is None else (1 if self._ar_scalar else int(resolve(ar).shape[-1]))
        self._q = 0 if ma is None else (1 if self._ma_scalar else int(resolve(ma).shape[-1]))
        self._P = 0 if seasonal_ar is None else (1 if self._sar_scalar else int(resolve(seasonal_ar).shape[-1]))
        self._Q = 0 if seasonal_ma is None else (1 if self._sma_scalar else int(resolve(seasonal_ma).shape[-1]))
        s = self.period or 1
        self._p_tot = self._p + s * self._P
        self._q_tot = self._q + s * self._Q
        self._n_states = max(self._p_tot, self._q_tot + 1)

    def _param_specs(self):
        if self.ar is not None:
            yield ("ar", self.ar, 0 if self._ar_scalar else 1)
        if self.ma is not None:
            yield ("ma", self.ma, 0 if self._ma_scalar else 1)
        yield ("scale", self.scale, 0)
        if self.seasonal_ar is not None:
            yield ("seasonal_ar", self.seasonal_ar, 0 if self._sar_scalar else 1)
        if self.seasonal_ma is not None:
            yield ("seasonal_ma", self.seasonal_ma, 0 if self._sma_scalar else 1)

    @property
    def n_states(self):
        return self._n_states

    def _vec(self, node, is_scalar, batch, dtype, device):
        if node is None:
            return torch.zeros(*batch, 0, dtype=dtype, device=device)
        if is_scalar:
            return _expand_batch(_to_tensor(node, dtype, device), batch, 0)[..., None]
        return _expand_batch(_to_tensor(node, dtype, device), batch, 1)

    def _state_block(self, batch, dtype, device):
        m = self._n_states
        s = self.period or 1
        phi = self._vec(self.ar, self._ar_scalar, batch, dtype, device)
        Phi = self._vec(self.seasonal_ar, self._sar_scalar, batch, dtype, device)
        theta = self._vec(self.ma, self._ma_scalar, batch, dtype, device)
        Theta = self._vec(self.seasonal_ma, self._sma_scalar, batch, dtype, device)
        scale = _expand_batch(_to_tensor(self.scale, dtype, device), batch, 0)

        c = _ar_polynomial(phi, Phi, s)
        e = _ma_polynomial(theta, Theta, s)
        p_tot, q_tot = self._p_tot, self._q_tot

        T = torch.zeros(*batch, m, m, dtype=dtype, device=device)
        if p_tot > 0:
            T[..., :p_tot, 0] = c
        if m > 1:
            idx = torch.arange(m - 1, device=device)
            T[..., idx, idx + 1] = 1.0

        Z = torch.zeros(*batch, 1, m, dtype=dtype, device=device)
        Z[..., 0, 0] = 1.0

        R = torch.zeros(*batch, m, 1, dtype=dtype, device=device)
        R[..., 0, 0] = 1.0
        if q_tot > 0:
            R[..., 1 : 1 + q_tot, 0] = e

        s2 = scale ** 2
        Q = s2[..., None, None]
        RQR = R @ Q @ _t(R)
        a1 = torch.zeros(*batch, m, dtype=dtype, device=device)

        if p_tot > 0:
            stable = (spectral_radius(T) < 1.0 - 1e-9) & (scale > 0)
        else:
            stable = scale > 0
        T_safe = torch.where(stable[..., None, None], T, torch.zeros_like(T))
        P1 = _solve_lyapunov(T_safe, RQR)
        P1 = 0.5 * (P1 + _t(P1))

        cache = {
            "phi": phi,
            "Phi": Phi,
            "theta": theta,
            "Theta": Theta,
            "scale": scale,
            "T_safe": T_safe,
            "R": R,
            "Q": Q,
            "P1": P1,
        }
        return T_safe, Z, R, Q, RQR, a1, P1, stable, cache

    def _backward_block(self, Tbar, Zbar, RQRbar, a1bar, P1bar, cache, add):
        T_safe = cache["T_safe"]
        R = cache["R"]
        Q = cache["Q"]
        P1 = cache["P1"]
        scale = cache["scale"]
        s = self.period or 1

        Lam = _solve_lyapunov(T_safe, P1bar, transpose=True)
        Tbar = Tbar + 2.0 * Lam @ T_safe @ P1
        RQRbar = RQRbar + Lam
        RQRbar = 0.5 * (RQRbar + _t(RQRbar))

        p_tot, q_tot = self._p_tot, self._q_tot
        if p_tot > 0:
            g_c = Tbar[..., :p_tot, 0]
            g_phi, g_Phi = _ar_polynomial_vjp(g_c, cache["phi"], cache["Phi"], s)
            if self.ar is not None:
                add("ar", self.ar, g_phi[..., 0] if self._ar_scalar else g_phi)
            if self.seasonal_ar is not None:
                add("seasonal_ar", self.seasonal_ar, g_Phi[..., 0] if self._sar_scalar else g_Phi)

        Qbar = (_t(R) @ RQRbar @ R)[..., 0, 0]
        add("scale", self.scale, 2.0 * scale * Qbar)

        if q_tot > 0:
            Rbar = 2.0 * RQRbar @ R @ Q
            g_e = Rbar[..., 1 : 1 + q_tot, 0]
            g_theta, g_Theta = _ma_polynomial_vjp(g_e, cache["theta"], cache["Theta"], s)
            if self.ma is not None:
                add("ma", self.ma, g_theta[..., 0] if self._ma_scalar else g_theta)
            if self.seasonal_ma is not None:
                add("seasonal_ma", self.seasonal_ma, g_Theta[..., 0] if self._sma_scalar else g_Theta)


# ---------------------------------------------------------------------------
# Differencing wrapper
# ---------------------------------------------------------------------------
class Integrated(Component):
    r"""Differencing wrapper applying :math:`w_t = (1 - L)^d (1 - L^s)^D y_t`.

    Models the differenced series :math:`w_t`, conditioning on the first
    :math:`d + s D` observations. Inner :class:`Exogenous` features are
    differenced identically, and forecasts/samples are integrated back to the
    original level. Combine all components inside ``Integrated(...)``, and use
    ``drift=`` instead of :class:`Constant`.

    Parameters
    ----------
    component : Component or SumComponent or sequence of Component
        Inner component(s) for the differenced series :math:`w_t`.
    d : int, default 1
        Ordinary differencing order (:math:`d \ge 0`).
    D : int, default 0
        Seasonal differencing order (:math:`D \ge 0`).
    period : int, optional
        Seasonal period :math:`s \ge 2` (required when ``D > 0``).
    drift : float or torch.Tensor or Parameter, optional
        Constant :math:`\delta` of the differenced series :math:`w_t`.
    name : str, default "integrated"
        Wrapper name.
    """

    def __init__(self, component, d=1, D=0, period=None, drift=None, name="integrated"):
        super().__init__(name=name)
        d = int(d)
        D = int(D)
        if d < 0 or D < 0:
            raise ValueError("Differencing orders d and D must be non-negative integers.")
        if d == 0 and D == 0:
            raise ValueError("Integrated requires d >= 1 or D >= 1.")
        if D > 0 and (period is None or int(period) < 2):
            raise ValueError("Seasonal differencing (D > 0) requires period >= 2.")

        inner = _flatten_inner_components(component)
        for comp in inner:
            if isinstance(comp, Integrated):
                raise ValueError("Cannot nest Integrated inside Integrated; combine d and D in one Integrated.")
            if comp.is_constant:
                raise ValueError(
                    "Constant cannot be used inside Integrated(...): a differenced series has no "
                    "identifiable level. Use Integrated(..., drift=...) instead."
                )

        self.inner_components = inner
        self.d = d
        self.D = D
        self.period = None if period is None else int(period)
        self.drift = drift
        self.difference_coefficients = _difference_coefficients(d, D, self.period or 1)

    @property
    def n_differences(self):
        return len(self.difference_coefficients) - 1

    def _param_specs(self):
        if self.drift is not None:
            yield ("drift", self.drift, 0)

    def __add__(self, other):
        raise ValueError(
            "Cannot add components outside Integrated(...). "
            "Put all components inside Integrated(comp1 + comp2, ...)."
        )

    def __radd__(self, other):
        raise ValueError(
            "Cannot add components outside Integrated(...). "
            "Put all components inside Integrated(comp1 + comp2, ...)."
        )

    def __repr__(self):
        inner_str = " + ".join(repr(c) for c in self.inner_components)
        parts = [inner_str, f"d={self.d}"]
        if self.D:
            parts.append(f"D={self.D}")
        if self.period is not None:
            parts.append(f"period={self.period}")
        if self.drift is not None:
            parts.append(f"drift={self.drift!r}")
        return f"Integrated({', '.join(parts)})"


# ---------------------------------------------------------------------------
# Component flattening & name uniquification
# ---------------------------------------------------------------------------
def _flatten_inner_components(components):
    if isinstance(components, SumComponent):
        items = list(components.components)
    elif isinstance(components, Component):
        items = [components]
    elif isinstance(components, (list, tuple)):
        items = []
        for item in components:
            if isinstance(item, SumComponent):
                items.extend(item.components)
            elif isinstance(item, Component):
                items.append(item)
            else:
                raise TypeError(f"Expected Component instances, got {type(item).__name__}.")
    else:
        raise TypeError(
            f"components must be a Component, SumComponent, or sequence of Components; "
            f"got {type(components).__name__}."
        )
    if not items:
        raise ValueError("TimeSeries requires at least one component.")
    return tuple(items)


def _unpack_top_level(components):
    """Return ``(integrated_or_None, flat_components)``."""
    if isinstance(components, Integrated):
        return components, components.inner_components
    if isinstance(components, (list, tuple)):
        if len(components) == 1 and isinstance(components[0], Integrated):
            return components[0], components[0].inner_components
        for item in components:
            if isinstance(item, Integrated):
                raise ValueError(
                    "Cannot combine Integrated(...) with other components outside it. "
                    "Put all components inside Integrated(comp1 + comp2, ...)."
                )
    items = _flatten_inner_components(components)
    for item in items:
        if isinstance(item, Integrated):
            raise ValueError(
                "Cannot combine Integrated(...) with other components outside it. "
                "Put all components inside Integrated(comp1 + comp2, ...)."
            )
    return None, items


def _unique_names(components):
    counts = {}
    used = set()
    names = []
    for comp in components:
        base = comp.name
        if base not in used:
            used.add(base)
            counts[base] = 1
            names.append(base)
        else:
            k = counts[base] + 1
            while f"{base}_{k}" in used:
                k += 1
            counts[base] = k
            name = f"{base}_{k}"
            used.add(name)
            names.append(name)
    return tuple(names)


# ---------------------------------------------------------------------------
# Unified TimeSeries Distribution
# ---------------------------------------------------------------------------
class TimeSeries(Distribution):
    r"""Composable univariate Gaussian time series distribution.

    Builds exact Gaussian time series models by combining :class:`Component`
    objects with ``+`` (and optionally wrapping them in :class:`Integrated`):

    * **Random walk / local level**: ``TimeSeries(Level(scale))``
    * **AR(p) with mean**: ``TimeSeries(AR(phi, scale) + Constant(mu))``
    * **SARIMAX**:
      ``TimeSeries(Integrated(ARMA(ar, ma, scale, seasonal_ar, seasonal_ma, period=12) + Exogenous(X, beta), d=1, D=1, period=12, drift=c))``
    * **Structural**:
      ``TimeSeries(Trend(slope_sd) + Seasonal(12, seas_sd) + Exogenous(X, beta) + WhiteNoise(obs_sd))``

    Supports missing values (``nan``), exact filtering, smoothing,
    decomposition, and forecasting.

    Parameters
    ----------
    components : Component or SumComponent or Integrated or sequence of Component
        One or more time series components.
    n_steps : int, optional
        Series length, required for unconditional :meth:`sample` or using the
        distribution as a prior on a latent series.
    """

    _param_event_ndims = {"_params_0d": 0, "_params_1d": 1, "_params_2d": 2}

    def __init__(self, components, n_steps=None):
        super().__init__(IdentityTransform(), ContinuousReal(), ContinuousReal())
        integrated, flat = _unpack_top_level(components)
        self._integrated = integrated
        self.components = flat
        self.component_names = _unique_names(flat)
        self.n_steps = None if n_steps is None else int(n_steps)

        self._state_components = []
        self._exog_components = []
        self._const_components = []
        self._noise_components = []
        self._state_slices = {}

        pos = 0
        for cname, comp in zip(self.component_names, self.components):
            if comp.is_noise:
                self._noise_components.append((cname, comp))
            elif comp.is_constant:
                self._const_components.append((cname, comp))
            elif comp.is_exogenous:
                self._exog_components.append((cname, comp))
            else:
                m_c = comp.n_states
                self._state_components.append((cname, comp, slice(pos, pos + m_c)))
                self._state_slices[cname] = slice(pos, pos + m_c)
                pos += m_c

        if not self._state_components and not self._noise_components:
            raise ValueError(
                "TimeSeries requires at least one stochastic component "
                "(e.g. Level, Trend, Seasonal, Cycle, AR, ARMA, or WhiteNoise)."
            )
        self._n_states = pos

        # Detect eligibility for exact O(T) direct Markov fast path
        self._fast_kind = None
        if (
            self._integrated is None
            and not self._noise_components
            and not self._exog_components
            and len(self._state_components) == 1
        ):
            _, single_comp, _ = self._state_components[0]
            if isinstance(single_comp, Level):
                self._fast_kind = "level"
            elif isinstance(single_comp, AR) and (
                single_comp.init == "stationary" or single_comp.order == 1
            ):
                self._fast_kind = "ar"

        # Register all parameter dependencies grouped by event_ndim for Model DAG & batching
        p0, p1, p2 = [], [], []
        all_spec_sources = list(self.components)
        if self._integrated is not None:
            all_spec_sources.append(self._integrated)
        for src in all_spec_sources:
            for _, node, event_ndim in src._param_specs():
                if node is None:
                    continue
                self.add_dependency(node)
                if event_ndim == 0:
                    p0.append(node)
                elif event_ndim == 1:
                    p1.append(node)
                elif event_ndim == 2:
                    p2.append(node)
                else:
                    raise ValueError(f"Unsupported event_ndim {event_ndim}.")
        self._params_0d = tuple(p0)
        self._params_1d = tuple(p1)
        self._params_2d = tuple(p2)

    # ------------------------------------------------------------------ shapes
    @property
    def n_states(self):
        return self._n_states

    @property
    def n_differences(self):
        return 0 if self._integrated is None else self._integrated.n_differences

    @property
    def event_shape(self):
        return () if self.n_steps is None else (self.n_steps,)

    @property
    def batch_shape(self):
        shapes = []
        sources = list(self.components)
        if self._integrated is not None:
            sources.append(self._integrated)
        for src in sources:
            for _, node, event_ndim in src._param_specs():
                if node is not None:
                    shapes.append(_batch_of(resolve(node), event_ndim))
        return torch.broadcast_shapes(*shapes) if shapes else ()

    def _length(self):
        if self.n_steps is None:
            raise ValueError(
                "TimeSeries: give the series length n_steps to sample or to use it as a latent parameter."
            )
        return self.n_steps

    @staticmethod
    def _normalize_y(y):
        """Accept ``(..., T)`` or ``(..., T, 1)``; return ``(y_3d, had_obs_dim)``."""
        y = torch.as_tensor(y)
        if y.ndim >= 2 and y.shape[-1] == 1:
            return y, True
        if y.ndim >= 1:
            return y.unsqueeze(-1), False
        raise ValueError(f"Series y must be at least 1-D with shape (..., T) or (..., T, 1); got {tuple(y.shape)}.")

    # ------------------------------------------------------------------ fast O(T) Markov path
    def _can_use_fast_path(self, y_3d):
        if self._fast_kind is None:
            return False
        if bool(torch.isnan(y_3d).any()):
            return False
        T = y_3d.shape[-2]
        if self._fast_kind == "ar":
            _, comp, _ = self._state_components[0]
            if comp.init == "stationary" and T <= comp.order:
                return False
        return True

    def _fast_batch_dtype_device(self, y_3d):
        all_nodes = self._params_0d + self._params_1d + self._params_2d
        dtype, device = _common_dtype_device(all_nodes, extra_tensors=(y_3d,))
        shapes = [tuple(y_3d.shape[:-2])]
        for comp in self.components:
            for _, node, event_ndim in comp._param_specs():
                if node is not None:
                    shapes.append(_batch_of(resolve(node), event_ndim))
        B = torch.broadcast_shapes(*shapes) if shapes else ()
        return B, dtype, device

    def _fast_const_sum(self, B, dtype, device):
        if not self._const_components:
            return torch.zeros(B, dtype=dtype, device=device)
        total = None
        for _, comp in self._const_components:
            v = _expand_batch(_to_tensor(comp.value, dtype, device), B, 0)
            total = v if total is None else total + v
        return total

    def _fast_level_eval(self, y_3d, need_grads):
        cname, comp, _ = self._state_components[0]
        B, dtype, device = self._fast_batch_dtype_device(y_3d)
        y = y_3d[..., 0].to(dtype=dtype, device=device).expand(*B, y_3d.shape[-2])
        T = y.shape[-1]

        scale = _expand_batch(_to_tensor(comp.scale, dtype, device), B, 0)
        init_mean = _expand_batch(_to_tensor(comp.init_mean, dtype, device), B, 0)
        v0, s0, v0_ok = comp._resolve_init_var(B, dtype, device)
        drift = (
            _expand_batch(_to_tensor(comp.drift, dtype, device), B, 0)
            if comp.drift is not None
            else torch.zeros(B, dtype=dtype, device=device)
        )
        const_mu = self._fast_const_sum(B, dtype, device)

        ok = v0_ok & (scale > 0 if T > 1 else torch.ones(B, dtype=torch.bool, device=device))
        v0_safe = torch.where(ok, v0, torch.ones_like(v0))
        scale_safe = torch.where(ok, scale, torch.ones_like(scale))
        s0_safe = None if s0 is None else torch.where(ok, s0, torch.ones_like(s0))

        r0 = y[..., 0] - init_mean - const_mu
        lp = -0.5 * T * _LOG_2PI - 0.5 * torch.log(v0_safe) - 0.5 * (r0 ** 2) / v0_safe
        if T > 1:
            d = y[..., 1:] - y[..., :-1] - drift.unsqueeze(-1)
            s2 = scale_safe ** 2
            lp = lp - (T - 1) * torch.log(scale_safe) - 0.5 * (d ** 2).sum(-1) / s2
        else:
            d = None
            s2 = scale_safe ** 2

        lp = torch.where(ok, lp, torch.full_like(lp, -math.inf))
        if not need_grads:
            return lp, None, None

        # Gradients w.r.t. y
        g_y = torch.zeros_like(y)
        g_y[..., 0] = -r0 / v0_safe
        if T > 1:
            scaled = d / s2.unsqueeze(-1)
            g_y[..., 1:] -= scaled
            g_y[..., :-1] += scaled
        g_y = torch.where(ok.unsqueeze(-1), g_y, torch.zeros_like(g_y))

        # Gradients w.r.t. parameters
        out = {}

        def add(prefix, param_name, node, value):
            if node is None:
                return
            mask = ok.reshape(ok.shape + (1,) * (value.ndim - ok.ndim))
            masked = torch.where(mask, value, torch.zeros_like(value))
            key = self.resolve_name(f"{prefix}.{param_name}", node)
            out[key] = out[key] + masked if key in out else masked

        if T > 1:
            g_scale = -(T - 1) / scale_safe + (d ** 2).sum(-1) / (scale_safe ** 3)
        else:
            g_scale = torch.zeros_like(scale_safe)
        add(cname, "scale", comp.scale, g_scale)
        g_m0 = r0 / v0_safe
        add(cname, "init_mean", comp.init_mean, g_m0)
        if comp.init_scale is not None:
            add(cname, "init_scale", comp.init_scale, -1.0 / s0_safe + (r0 ** 2) / (s0_safe ** 3))
        else:
            add(cname, "init_var", comp.init_var, -0.5 / v0_safe + 0.5 * (r0 ** 2) / (v0_safe ** 2))
        if comp.drift is not None:
            g_drift = d.sum(-1) / s2 if T > 1 else torch.zeros_like(drift)
            add(cname, "drift", comp.drift, g_drift)
        for const_name, const_comp in self._const_components:
            add(const_name, "value", const_comp.value, g_m0)

        return lp, g_y, out

    def _fast_ar_eval(self, y_3d, need_grads):
        cname, comp, _ = self._state_components[0]
        B, dtype, device = self._fast_batch_dtype_device(y_3d)
        y = y_3d[..., 0].to(dtype=dtype, device=device).expand(*B, y_3d.shape[-2])
        n = y.shape[-1]
        p = comp.order

        if comp._phi_scalar:
            phi = _expand_batch(_to_tensor(comp.phi, dtype, device), B, 0)[..., None]
        else:
            phi = _expand_batch(_to_tensor(comp.phi, dtype, device), B, 1)
        scale = _expand_batch(_to_tensor(comp.scale, dtype, device), B, 0)
        const_mu = self._fast_const_sum(B, dtype, device)
        z = y - const_mu.unsqueeze(-1)

        out = {}

        def add(prefix, param_name, node, value, valid):
            if node is None:
                return
            mask = valid.reshape(valid.shape + (1,) * (value.ndim - valid.ndim))
            masked = torch.where(mask, value, torch.zeros_like(value))
            key = self.resolve_name(f"{prefix}.{param_name}", node)
            out[key] = out[key] + masked if key in out else masked

        if comp.init == "stationary":
            ok = _is_stationary(phi) & (scale > 0)
            phi_safe = torch.where(ok.unsqueeze(-1), phi, torch.zeros_like(phi))
            scale_safe = torch.where(ok, scale, torch.ones_like(scale))
            s2 = scale_safe ** 2

            windows = z.unfold(-1, p + 1, 1)  # (*B, n - p, p + 1)
            lagged = windows[..., :p].flip(-1)  # z_{t-1}, ..., z_{t-p}
            e = windows[..., p] - (lagged * phi_safe.unsqueeze(-2)).sum(-1)
            m = n - p
            lp = -0.5 * m * _LOG_2PI - m * torch.log(scale_safe) - 0.5 * (e ** 2).sum(-1) / s2

            Tmat = _companion(phi_safe)
            Q1 = torch.zeros_like(Tmat)
            Q1[..., 0, 0] = 1.0
            G1 = _solve_lyapunov(Tmat, Q1)
            G1 = 0.5 * (G1 + _t(G1))
            Gam = G1 * s2[..., None, None]
            eye_p = torch.eye(p, dtype=dtype, device=device)
            Gam_safe = torch.where(ok[..., None, None], Gam, eye_p)
            chol, info = torch.linalg.cholesky_ex(Gam_safe)
            ok = ok & (info == 0)
            chol = torch.where(ok[..., None, None], chol, eye_p)

            z0 = z[..., :p]
            sol = torch.cholesky_solve(z0.unsqueeze(-1).contiguous(), chol.contiguous())
            quad = (z0.unsqueeze(-1) * sol).sum((-1, -2))
            logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
            lp = lp - 0.5 * p * _LOG_2PI - 0.5 * logdet - 0.5 * quad
            lp = torch.where(ok, lp, torch.full_like(lp, -math.inf))
            if not need_grads:
                return lp, None, None

            g_phi = (e.unsqueeze(-1) * lagged).sum(-2) / s2.unsqueeze(-1)
            g_sigma = -m / scale_safe + (e ** 2).sum(-1) / (scale_safe ** 3)
            g_mu = e.sum(-1) * (1.0 - phi_safe.sum(-1)) / s2
            E = torch.cat([torch.zeros(*B, p, dtype=dtype, device=device), e], dim=-1)
            g_z = -E
            for j in range(1, p + 1):
                g_z[..., : n - j] += phi_safe[..., j - 1].unsqueeze(-1) * E[..., j:]
            g_z = g_z / s2.unsqueeze(-1)

            A = torch.cholesky_inverse(chol)
            u = sol.squeeze(-1)
            g_z0 = -u
            g_mu = g_mu + u.sum(-1)
            G = 0.5 * (u.unsqueeze(-1) * u.unsqueeze(-2) - A)
            Lam = _solve_lyapunov(Tmat, G, transpose=True)
            g_T = 2.0 * Lam @ Tmat @ Gam_safe
            g_phi = g_phi + g_T[..., 0, :]
            g_sigma = g_sigma + 2.0 * scale_safe * Lam[..., 0, 0]
            pad = torch.cat([g_z0, torch.zeros(*B, n - p, dtype=dtype, device=device)], dim=-1)
            g_z = torch.where(ok.unsqueeze(-1), g_z + pad, torch.zeros_like(g_z))

            add(cname, "phi", comp.phi, g_phi[..., 0] if comp._phi_scalar else g_phi, ok)
            add(cname, "scale", comp.scale, g_sigma, ok)
            for const_name, const_comp in self._const_components:
                add(const_name, "value", const_comp.value, g_mu, ok)
            return lp, g_z, out

        # init == "normal" with p == 1
        phi1 = phi[..., 0]
        if comp._init_mean_scalar:
            m0 = _expand_batch(_to_tensor(comp.init_mean, dtype, device), B, 0)
        else:
            m0 = _expand_batch(_to_tensor(comp.init_mean, dtype, device), B, 1)[..., 0]

        s0 = None
        if comp.init_scale is not None:
            if comp._init_scale_scalar:
                s0 = _expand_batch(_to_tensor(comp.init_scale, dtype, device), B, 0)
            else:
                s0 = _expand_batch(_to_tensor(comp.init_scale, dtype, device), B, 1)[..., 0]
            v0 = s0 ** 2
            v0_ok = s0 > 0
        elif comp.init_var is not None:
            if comp._init_var_scalar:
                v0 = _expand_batch(_to_tensor(comp.init_var, dtype, device), B, 0)
            else:
                v0 = _expand_batch(_to_tensor(comp.init_var, dtype, device), B, 1)[..., 0]
            v0_ok = v0 > 0
        else:
            v0 = _expand_batch(_to_tensor(comp.init_cov, dtype, device), B, 2)[..., 0, 0]
            v0_ok = v0 > 0

        ok = v0_ok & (scale > 0 if n > 1 else torch.ones(B, dtype=torch.bool, device=device))
        v0_safe = torch.where(ok, v0, torch.ones_like(v0))
        scale_safe = torch.where(ok, scale, torch.ones_like(scale))
        s0_safe = None if s0 is None else torch.where(ok, s0, torch.ones_like(s0))
        s2 = scale_safe ** 2

        r0 = z[..., 0] - m0
        lp = -0.5 * n * _LOG_2PI - 0.5 * torch.log(v0_safe) - 0.5 * (r0 ** 2) / v0_safe
        if n > 1:
            e = z[..., 1:] - phi1.unsqueeze(-1) * z[..., :-1]
            lp = lp - (n - 1) * torch.log(scale_safe) - 0.5 * (e ** 2).sum(-1) / s2
        else:
            e = None

        lp = torch.where(ok, lp, torch.full_like(lp, -math.inf))
        if not need_grads:
            return lp, None, None

        g_z = torch.zeros_like(z)
        g_z[..., 0] = -r0 / v0_safe
        if n > 1:
            scaled = e / s2.unsqueeze(-1)
            g_z[..., 1:] -= scaled
            g_z[..., :-1] += phi1.unsqueeze(-1) * scaled
        g_z = torch.where(ok.unsqueeze(-1), g_z, torch.zeros_like(g_z))

        g_phi1 = (e * z[..., :-1]).sum(-1) / s2 if n > 1 else torch.zeros_like(phi1)
        g_sigma = (-(n - 1) / scale_safe + (e ** 2).sum(-1) / (scale_safe ** 3)) if n > 1 else torch.zeros_like(scale_safe)
        g_m0 = r0 / v0_safe
        g_mu = g_m0 + ((1.0 - phi1) * e.sum(-1) / s2 if n > 1 else torch.zeros_like(g_m0))

        add(cname, "phi", comp.phi, g_phi1 if comp._phi_scalar else g_phi1.unsqueeze(-1), ok)
        add(cname, "scale", comp.scale, g_sigma, ok)
        add(cname, "init_mean", comp.init_mean, g_m0 if comp._init_mean_scalar else g_m0.unsqueeze(-1), ok)
        if comp.init_scale is not None:
            g_s0 = -1.0 / s0_safe + (r0 ** 2) / (s0_safe ** 3)
            add(cname, "init_scale", comp.init_scale, g_s0 if comp._init_scale_scalar else g_s0.unsqueeze(-1), ok)
        elif comp.init_var is not None:
            g_v0 = -0.5 / v0_safe + 0.5 * (r0 ** 2) / (v0_safe ** 2)
            add(cname, "init_var", comp.init_var, g_v0 if comp._init_var_scalar else g_v0.unsqueeze(-1), ok)
        elif comp.init_cov is not None:
            g_v0 = -0.5 / v0_safe + 0.5 * (r0 ** 2) / (v0_safe ** 2)
            add(cname, "init_cov", comp.init_cov, g_v0[..., None, None], ok)
        for const_name, const_comp in self._const_components:
            add(const_name, "value", const_comp.value, g_mu, ok)
        return lp, g_z, out

    # ---------------------------------------------------------------- assembly
    def _assemble(self, batch_extra=(), extra_tensors=(), n_steps=None):
        """Build the block-diagonal state-space matrices, observation covariance, and offset."""
        all_nodes = self._params_0d + self._params_1d + self._params_2d
        dtype, device = _common_dtype_device(all_nodes, extra_tensors=extra_tensors)

        shapes = [tuple(batch_extra)]
        sources = list(self.components)
        if self._integrated is not None:
            sources.append(self._integrated)
        for src in sources:
            for _, node, event_ndim in src._param_specs():
                if node is not None:
                    shapes.append(_batch_of(resolve(node), event_ndim))
        B = torch.broadcast_shapes(*shapes) if shapes else ()

        m = self._n_states
        m_sys = max(m, 1)
        T = torch.zeros(*B, m_sys, m_sys, dtype=dtype, device=device)
        Z = torch.zeros(*B, 1, m_sys, dtype=dtype, device=device)
        RQR = torch.zeros(*B, m_sys, m_sys, dtype=dtype, device=device)
        a1 = torch.zeros(*B, m_sys, dtype=dtype, device=device)
        P1 = torch.zeros(*B, m_sys, m_sys, dtype=dtype, device=device)
        stable = torch.ones(B, dtype=torch.bool, device=device)

        R_blocks = []
        Q_blocks = []
        state_caches = []
        total_r = 0

        for cname, comp, sl in self._state_components:
            Tc, Zc, Rc, Qc, RQRc, a1c, P1c, stable_c, cache_c = comp._state_block(B, dtype, device)
            T[..., sl, sl] = Tc
            Z[..., :, sl] = Zc
            RQR[..., sl, sl] = RQRc
            a1[..., sl] = a1c
            P1[..., sl, sl] = P1c
            stable = stable & stable_c
            r_c = Qc.shape[-1]
            if r_c > 0:
                R_blocks.append((sl, slice(total_r, total_r + r_c), Rc))
                Q_blocks.append((slice(total_r, total_r + r_c), Qc))
                total_r += r_c
            state_caches.append((cname, comp, sl, cache_c))

        P1 = 0.5 * (P1 + _t(P1))
        if total_r == 0:
            R = torch.zeros(*B, m_sys, 1, dtype=dtype, device=device)
            Q = torch.zeros(*B, 1, 1, dtype=dtype, device=device)
        else:
            R = torch.zeros(*B, m_sys, total_r, dtype=dtype, device=device)
            Q = torch.zeros(*B, total_r, total_r, dtype=dtype, device=device)
            for sl_m, sl_r, Rc in R_blocks:
                R[..., sl_m, sl_r] = Rc
            for sl_r, Qc in Q_blocks:
                Q[..., sl_r, sl_r] = Qc

        # Observation noise H from WhiteNoise components
        noise_caches = []
        if not self._noise_components:
            H = torch.zeros(*B, 1, 1, dtype=dtype, device=device)
        else:
            h_var = None
            for cname, comp in self._noise_components:
                vc, cache_c = comp._eval_var(B, dtype, device)
                h_var = vc if h_var is None else h_var + vc
                noise_caches.append((cname, comp, cache_c))
            H = h_var[..., None, None]

        # Exogenous offsets (in raw / undifferenced time coordinates)
        exog_caches = []
        d_exog_raw = None
        for cname, comp in self._exog_components:
            dc, cache_c = comp._eval_offset(B, dtype, device)
            if n_steps is not None and dc.shape[-1] not in (1, n_steps):
                raise ValueError(f"Exogenous features for '{cname}' have length {dc.shape[-1]}, expected {n_steps}.")
            d_exog_raw = dc if d_exog_raw is None else d_exog_raw + dc
            exog_caches.append((cname, comp, dc, cache_c))

        # Apply differencing matrix if Integrated
        Dm = None
        eff_steps = n_steps
        if self._integrated is not None:
            n_diff = self._integrated.n_differences
            raw_len = n_steps
            if raw_len is None and d_exog_raw is not None:
                raw_len = d_exog_raw.shape[-1]
            if raw_len is not None:
                if raw_len <= n_diff:
                    raise ValueError(
                        f"Series length {raw_len} is too short for differencing order {n_diff}."
                    )
                Dm = _difference_matrix(raw_len, self._integrated.difference_coefficients, dtype, device)
                eff_steps = raw_len - n_diff
            d_exog = (d_exog_raw @ Dm.T) if (d_exog_raw is not None and Dm is not None) else None
        else:
            d_exog = d_exog_raw

        # Constant offsets (undifferenced only)
        const_caches = []
        d_total = d_exog
        offset_len = eff_steps if eff_steps is not None else (d_exog.shape[-1] if d_exog is not None else 1)
        for cname, comp in self._const_components:
            dc, cache_c = comp._eval_offset(B, dtype, device, offset_len)
            d_total = dc if d_total is None else d_total + dc
            const_caches.append((cname, comp, dc, cache_c))

        # Drift offset (Integrated only)
        drift_val = None
        if self._integrated is not None and self._integrated.drift is not None:
            drift_val = _expand_batch(_to_tensor(self._integrated.drift, dtype, device), B, 0)
            dc = drift_val.unsqueeze(-1).expand(*B, offset_len)
            d_total = dc if d_total is None else d_total + dc

        return {
            "T": T,
            "Z": Z,
            "R": R,
            "Q": Q,
            "RQR": RQR,
            "H": H,
            "a1": a1,
            "P1": P1,
            "d": d_total,
            "Dm": Dm,
            "B": B,
            "dtype": dtype,
            "device": device,
            "stable": stable,
            "state_caches": state_caches,
            "noise_caches": noise_caches,
            "exog_caches": exog_caches,
            "const_caches": const_caches,
            "drift_val": drift_val,
            "eff_steps": eff_steps,
        }

    def to_state_space(self, y=None):
        """Compile this model into an equivalent :class:`StateSpace` instance.

        For :class:`Integrated` models, returns the state-space representation
        of the differenced series :math:`w_t = (1 - L)^d (1 - L^s)^D y_t`.
        """
        if y is not None:
            y_3d, _ = self._normalize_y(y)
            N = y_3d.shape[-2]
            s = self._assemble(batch_extra=y_3d.shape[:-2], extra_tensors=(y_3d,), n_steps=N)
            steps = s["eff_steps"]
        else:
            s = self._assemble(n_steps=self.n_steps)
            steps = s["eff_steps"]
        d = None if s["d"] is None else s["d"].unsqueeze(-1)
        return StateSpace(
            transition=s["T"],
            design=s["Z"],
            state_cov=s["Q"],
            observation_cov=s["H"],
            selection=s["R"],
            init_mean=s["a1"],
            init_cov=s["P1"],
            observation_offset=d,
            n_steps=steps,
        )

    # ------------------------------------------------------------ Kalman run
    def _run_kalman(self, y):
        y_3d, had_obs_dim = self._normalize_y(y)
        N_raw = y_3d.shape[-2]
        s = self._assemble(batch_extra=y_3d.shape[:-2], extra_tensors=(y_3d,), n_steps=N_raw)
        B = s["B"]
        dtype, device = s["dtype"], s["device"]
        y_raw_3d = y_3d.to(dtype=dtype, device=device)

        Dm = s["Dm"]
        if Dm is not None:
            w_2d = y_raw_3d[..., 0] @ Dm.T
            y_eff_3d = w_2d.unsqueeze(-1)
        else:
            y_eff_3d = y_raw_3d
        N_eff = y_eff_3d.shape[-2]

        observed = ~torch.isnan(y_eff_3d)
        y0 = torch.where(observed, y_eff_3d, torch.zeros_like(y_eff_3d))

        def to_tm(v):
            return (
                v.movedim(-2, 0)
                .reshape(N_eff, *([1] * (len(B) - (v.ndim - 2))), *v.shape[:-2], v.shape[-1])
                .expand(N_eff, *B, v.shape[-1])
            )

        y_tm = to_tm(y0)
        mask_tm = to_tm(observed.to(dtype))
        if s["d"] is not None:
            d_tm = to_tm(s["d"].expand(*B, N_eff).unsqueeze(-1))
        else:
            d_tm = torch.zeros_like(y_tm)

        arrays = [_detach(x) for x in (y_tm, mask_tm, d_tm, s["T"], s["Z"], s["H"], s["RQR"], s["a1"], s["P1"])]
        ll, cache, a_end, P_end = _kalman.kalman_forward(*arrays)
        like = s["T"]
        ll, a_end, P_end = _tt(ll, like), _tt(a_end, like), _tt(P_end, like)
        ok = s["stable"] & torch.isfinite(ll)
        s.update(
            N_raw=N_raw,
            N=N_eff,
            y_raw=y_raw_3d[..., 0],
            y_eff_3d=y_eff_3d,
            had_obs_dim=had_obs_dim,
            cache=cache,
            a_end=a_end,
            P_end=P_end,
            ok=ok,
            k_mask=arrays[1],
            k_T=arrays[3],
        )
        return torch.where(ok, ll, torch.full_like(ll, -math.inf)), s

    # ---------------------------------------------------------------- density
    def log_pdf(self, y):
        y_3d, _ = self._normalize_y(y)
        if self._can_use_fast_path(y_3d):
            if self._fast_kind == "level":
                return self._fast_level_eval(y_3d, need_grads=False)[0]
            return self._fast_ar_eval(y_3d, need_grads=False)[0]
        return self._run_kalman(y)[0]

    def _kalman_gradients(self, y):
        ll, s = self._run_kalman(y)
        g = {k: _tt(v, s["T"]) for k, v in _kalman.kalman_backward(s["cache"], s["k_mask"], s["k_T"]).items()}
        Tbar = g["T"]
        Zbar = g["Z"]
        Hbar = g["H"]
        RQRbar = 0.5 * (g["RQR"] + _t(g["RQR"]))
        a1bar = g["a"]
        P1bar = g["P"]
        dbar = g["d"].movedim(0, -2)[..., 0]  # (*B, N_eff)
        ok = s["ok"]

        out = {}

        def _make_adder(prefix):
            def add(param_name, node, value):
                if node is None:
                    return
                mask = ok.reshape(ok.shape + (1,) * (value.ndim - ok.ndim))
                masked = torch.where(mask, value, torch.zeros_like(value))
                fallback = f"{prefix}.{param_name}" if prefix else param_name
                key = self.resolve_name(fallback, node)
                out[key] = out[key] + masked if key in out else masked

            return add

        for cname, comp, cache_c in s["noise_caches"]:
            comp._backward_var(Hbar, cache_c, _make_adder(cname))

        for cname, comp, sl, cache_c in s["state_caches"]:
            comp._backward_block(
                Tbar[..., sl, sl],
                Zbar[..., :, sl],
                RQRbar[..., sl, sl],
                a1bar[..., sl],
                P1bar[..., sl, sl],
                cache_c,
                _make_adder(cname),
            )

        for cname, comp, _, cache_c in s["const_caches"]:
            comp._backward_offset(dbar, cache_c, _make_adder(cname))

        if s["exog_caches"]:
            dbar_raw = dbar @ s["Dm"] if s["Dm"] is not None else dbar
            for cname, comp, _, cache_c in s["exog_caches"]:
                comp._backward_offset(dbar_raw, cache_c, _make_adder(cname))

        if self._integrated is not None and self._integrated.drift is not None:
            _make_adder(self._integrated.name)("drift", self._integrated.drift, dbar.sum(-1))

        return out, g, ok, s

    def log_pdf_param_grads(self, y):
        y_3d, _ = self._normalize_y(y)
        if self._can_use_fast_path(y_3d):
            if self._fast_kind == "level":
                return self._fast_level_eval(y_3d, need_grads=True)[2]
            return self._fast_ar_eval(y_3d, need_grads=True)[2]
        return self._kalman_gradients(y)[0]

    def log_pdf_grad(self, y):
        y_orig = torch.as_tensor(y)
        y_3d, had_obs_dim = self._normalize_y(y_orig)
        if self._can_use_fast_path(y_3d):
            if self._fast_kind == "level":
                g_y = self._fast_level_eval(y_3d, need_grads=True)[1]
            else:
                g_y = self._fast_ar_eval(y_3d, need_grads=True)[1]
            if had_obs_dim:
                g_y = g_y.unsqueeze(-1)
            return g_y.sum_to_size(y_orig.shape) if g_y.shape != y_orig.shape else g_y

        _, g, ok, s = self._kalman_gradients(y_orig)
        grad_eff = g["y"].movedim(0, -2)[..., 0]  # (*B, N_eff)
        grad_eff = torch.where(ok.unsqueeze(-1), grad_eff, torch.zeros_like(grad_eff))
        grad = grad_eff @ s["Dm"] if s["Dm"] is not None else grad_eff
        if s["had_obs_dim"]:
            grad = grad.unsqueeze(-1)
        return grad.sum_to_size(y_orig.shape) if grad.shape != y_orig.shape else grad

    # ------------------------------------------ moments (undifferenced)
    def mean(self):
        """Marginal mean of shape ``(*batch_shape, n_steps)`` for an undifferenced model."""
        if self._integrated is not None:
            raise ValueError("mean() is only defined for undifferenced TimeSeries models.")
        T = self._length()
        s = self._assemble(n_steps=T)
        B, dtype, device = s["B"], s["dtype"], s["device"]
        Tm, Z, a = s["T"], s["Z"], s["a1"]
        means = []
        for _ in range(T):
            means.append(_mv(Z, a)[..., 0])
            a = _mv(Tm, a)
        out = torch.stack(means, dim=-1)
        if s["d"] is not None:
            out = out + s["d"].expand(*B, T)
        return out

    def variance(self):
        """Marginal variance of shape ``(*batch_shape, n_steps)`` for an undifferenced model."""
        if self._integrated is not None:
            raise ValueError("variance() is only defined for undifferenced TimeSeries models.")
        T = self._length()
        s = self._assemble(n_steps=T)
        B = s["B"]
        Tm, Z, RQR, H, P = s["T"], s["Z"], s["RQR"], s["H"], s["P1"]
        Tt, Zt = _t(Tm), _t(Z)
        variances = []
        for _ in range(T):
            v = (Z @ P @ Zt + H)[..., 0, 0]
            variances.append(v)
            P = Tm @ P @ Tt + RQR
            P = 0.5 * (P + _t(P))
        out = torch.stack(variances, dim=-1)
        return torch.where(s["stable"].unsqueeze(-1), out, torch.full_like(out, math.nan))

    # ------------------------------------------ filtering, smoothing, sampling
    def filter(self, y):
        """Run the Kalman filter on ``y`` of shape ``(..., N)`` or ``(..., N, 1)``.

        For :class:`Integrated` models, filters the differenced series.
        """
        ll, s = self._run_kalman(y)
        a_list, P_list, Finv_list, u_list = s["cache"][0], s["cache"][1], s["cache"][4], s["cache"][5]
        like = s["T"]
        mean = torch.stack([_tt(a, like) for a in a_list] + [s["a_end"]], dim=-2)
        cov = torch.stack([_tt(P, like) for P in P_list] + [s["P_end"]], dim=-3)
        if self._n_states == 0:
            mean = mean[..., :0]
            cov = cov[..., :0, :0]
        Finv = torch.stack([_tt(f, like) for f in Finv_list], dim=-3)
        F = torch.linalg.inv(Finv)
        u = torch.stack([_tt(x, like) for x in u_list], dim=-2)
        return {
            "log_likelihood": ll,
            "predicted_mean": mean,
            "predicted_cov": cov,
            "innovations": (F @ u.unsqueeze(-1)).squeeze(-1),
            "innovation_cov": F,
        }

    def smooth(self, y):
        """Run the Rauch-Tung-Striebel Kalman smoother on ``y`` of shape ``(..., N)`` or ``(..., N, 1)``.

        For :class:`Integrated` models, smooths the differenced series.
        """
        ll, s = self._run_kalman(y)
        sm_mean, sm_cov, filt_mean, filt_cov = _kalman.kalman_smooth(s["cache"], s["k_T"])
        if self._n_states == 0:
            sm_mean = sm_mean[..., :0]
            sm_cov = sm_cov[..., :0, :0]
            filt_mean = filt_mean[..., :0]
            filt_cov = filt_cov[..., :0, :0]
        return {
            "log_likelihood": ll,
            "smoothed_mean": sm_mean,
            "smoothed_cov": sm_cov,
            "filtered_mean": filt_mean,
            "filtered_cov": filt_cov,
        }

    def sample_states(self, y, n_samples=1):
        r"""Draw exact joint posterior state trajectories :math:`\alpha_{1:N} \mid y_{1:N}` (Durbin-Koopman)."""
        _, s = self._run_kalman(y)
        if not bool(s["stable"].all()):
            raise ValueError("Sampling states requires valid/stationary component parameters.")
        ss = StateSpace(
            s["T"], s["Z"], s["Q"], observation_cov=s["H"], selection=s["R"],
            init_mean=s["a1"], init_cov=s["P1"],
            observation_offset=None if s["d"] is None else s["d"].unsqueeze(-1),
        )
        draws = ss.sample_states(s["y_eff_3d"], n_samples=n_samples)
        return draws[..., : self._n_states] if self._n_states == 0 else draws

    def decompose(self, y, method="smooth", n_samples=1):
        """Split the inferred signal into each component's additive contribution.

        For :class:`Integrated` models, decomposes the differenced series
        :math:`w_t = (1 - L)^d (1 - L^s)^D y_t` (including ``"drift"`` if
        present).

        Parameters
        ----------
        y : torch.Tensor
            Observed series of shape ``(..., N)`` or ``(..., N, 1)`` (``nan`` entries allowed).
        method : {"smooth", "filter", "sample"}, default "smooth"
            * ``"smooth"``: RTS-smoothed marginal moments per component.
            * ``"filter"``: forward-filtered marginal moments per component.
            * ``"sample"``: joint Durbin-Koopman simulated trajectories per component.
        n_samples : int, default 1
            Number of simulated draws per batch element when ``method="sample"``.

        Returns
        -------
        dict
            Keyed by component name (plus ``"drift"`` for :class:`Integrated`
            with drift). For ``"smooth"`` and ``"filter"``, each value is
            ``{"mean": (*B, N_eff), "variance": (*B, N_eff), "std": (*B, N_eff)}``.
            For ``"sample"``, each value is a tensor of shape ``(n_samples, *B, N_eff)``.
        """
        if method not in ("smooth", "filter", "sample"):
            raise ValueError("method must be 'smooth', 'filter', or 'sample'.")
        _, s = self._run_kalman(y)
        B, N = s["B"], s["N"]
        Z = s["Z"]
        Dm = s["Dm"]
        result = {}

        def _det_entry(vals):
            exp = vals.expand(*B, N)
            if method == "sample":
                return exp.unsqueeze(0).expand(n_samples, *B, N).clone()
            zeros = torch.zeros_like(exp)
            return {"mean": exp, "variance": zeros, "std": zeros}

        if method in ("smooth", "filter"):
            sm_mean, sm_cov, filt_mean, filt_cov = _kalman.kalman_smooth(s["cache"], s["k_T"])
            mean_all = sm_mean if method == "smooth" else filt_mean
            cov_all = sm_cov if method == "smooth" else filt_cov
            for cname, _, sl, _ in s["state_caches"]:
                zc = Z[..., 0, sl]
                ac = mean_all[..., sl]
                Pc = cov_all[..., sl, sl]
                comp_mean = (ac * zc[..., None, :]).sum(-1)
                Pz = (Pc @ zc[..., None, :, None])[..., 0]
                comp_var = (Pz * zc[..., None, :]).sum(-1).clamp(min=0.0)
                result[cname] = {"mean": comp_mean, "variance": comp_var, "std": torch.sqrt(comp_var)}
        else:
            if not bool(s["stable"].all()):
                raise ValueError("Sampling states requires valid/stationary component parameters.")
            ss = StateSpace(
                s["T"], s["Z"], s["Q"], observation_cov=s["H"], selection=s["R"],
                init_mean=s["a1"], init_cov=s["P1"],
                observation_offset=None if s["d"] is None else s["d"].unsqueeze(-1),
            )
            draws = ss.sample_states(s["y_eff_3d"], n_samples=n_samples)
            for cname, _, sl, _ in s["state_caches"]:
                zc = Z[..., 0, sl]
                result[cname] = (draws[..., sl] * zc[None, ..., None, :]).sum(-1)

        for cname, _, dc, _ in s["const_caches"]:
            result[cname] = _det_entry(dc)

        for cname, _, dc_raw, _ in s["exog_caches"]:
            dc_eff = (dc_raw @ Dm.T) if Dm is not None else dc_raw
            result[cname] = _det_entry(dc_eff)

        if s["drift_val"] is not None:
            drift_key = "drift" if "drift" not in result else f"{self._integrated.name}_drift"
            result[drift_key] = _det_entry(s["drift_val"].unsqueeze(-1))

        return result

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        """Simulate series of shape ``(n_samples, *batch_shape, n_steps)`` unconditionally."""
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        N = self._length()

        # Fast direct simulation for pure Level / stationary AR (+ optional Constant)
        if self._fast_kind == "level":
            _, comp, _ = self._state_components[0]
            all_nodes = self._params_0d + self._params_1d + self._params_2d
            dtype, device = _common_dtype_device(all_nodes)
            B = self.batch_shape
            scale = _expand_batch(_to_tensor(comp.scale, dtype, device), B, 0)
            init_mean = _expand_batch(_to_tensor(comp.init_mean, dtype, device), B, 0)
            v0, s0, v0_ok = comp._resolve_init_var(B, dtype, device)
            if not bool(v0_ok.all()):
                raise ValueError("Level sampling requires positive initial variance/scale.")
            s0_val = s0 if s0 is not None else torch.sqrt(v0)
            drift = (
                _expand_batch(_to_tensor(comp.drift, dtype, device), B, 0)
                if comp.drift is not None
                else torch.zeros(B, dtype=dtype, device=device)
            )
            const_mu = self._fast_const_sum(B, dtype, device)
            shape = _sample_shape(n_samples, B, (N,))
            eps = torch.randn(shape, dtype=dtype, device=device)
            if N == 1:
                return (init_mean + const_mu).unsqueeze(-1) + s0_val.unsqueeze(-1) * eps
            scales = torch.cat(
                [s0_val.unsqueeze(-1).expand(*shape[:-1], 1), scale.unsqueeze(-1).expand(*shape[:-1], N - 1)],
                dim=-1,
            )
            shifts = torch.cat(
                [(init_mean + const_mu).unsqueeze(-1).expand(*shape[:-1], 1), drift.unsqueeze(-1).expand(*shape[:-1], N - 1)],
                dim=-1,
            )
            return torch.cumsum(shifts + scales * eps, dim=-1)

        if self._fast_kind == "ar":
            _, comp, _ = self._state_components[0]
            all_nodes = self._params_0d + self._params_1d + self._params_2d
            dtype, device = _common_dtype_device(all_nodes)
            B = self.batch_shape
            p = comp.order
            phi = (
                _expand_batch(_to_tensor(comp.phi, dtype, device), B, 0)[..., None]
                if comp._phi_scalar
                else _expand_batch(_to_tensor(comp.phi, dtype, device), B, 1)
            )
            scale = _expand_batch(_to_tensor(comp.scale, dtype, device), B, 0)
            const_mu = self._fast_const_sum(B, dtype, device)
            if comp.init == "stationary":
                ok = _is_stationary(phi) & (scale > 0)
                if not bool(ok.all()):
                    raise ValueError("AR sampling with init='stationary' requires stationary coefficients and positive scale.")
                Tmat = _companion(phi)
                Q1 = torch.zeros_like(Tmat)
                Q1[..., 0, 0] = 1.0
                Gam = _solve_lyapunov(Tmat, Q1)
                Gam = 0.5 * (Gam + _t(Gam)) * (scale ** 2)[..., None, None]
                chol = torch.linalg.cholesky(Gam).expand(*B, p, p)
                eps0 = torch.randn(n_samples, *B, p, 1, dtype=dtype, device=device)
                z = [(chol @ eps0).squeeze(-1)[..., i] for i in range(p)][:N]
                for _ in range(p, N):
                    nxt = sum(phi[..., j] * z[-1 - j] for j in range(p)) + scale * torch.randn(
                        n_samples, *B, dtype=dtype, device=device
                    )
                    z.append(nxt)
                return torch.stack(z, dim=-1) + const_mu.unsqueeze(-1)

        # General StateSpace simulation (including Integrated)
        s = self._assemble(n_steps=N)
        if not bool(s["stable"].all()):
            raise ValueError("Sampling requires valid/stationary component parameters.")
        Nw = s["eff_steps"]
        ss = StateSpace(
            s["T"], s["Z"], s["Q"], observation_cov=s["H"], selection=s["R"],
            init_mean=s["a1"], init_cov=s["P1"],
            observation_offset=None if s["d"] is None else s["d"].unsqueeze(-1),
            n_steps=Nw,
        )
        w = ss.sample(n_samples)[..., 0]
        if self._integrated is None:
            return w
        n_diff = self._integrated.n_differences
        history = torch.zeros(*w.shape[:-1], n_diff, dtype=w.dtype, device=w.device)
        return _integrate(w, history, self._integrated.difference_coefficients, keep_history=True)

    def forecast(self, y, steps, n_samples=1, future_features=None):
        """Draw future observations given ``y`` of shape ``(..., N)`` or ``(..., N, 1)``.

        For :class:`Integrated` models, forecasts the differenced series and
        integrates back to the original scale using the trailing observations
        of ``y``.

        Parameters
        ----------
        y : torch.Tensor
            Observed series (``nan`` entries allowed).
        steps : int
            Forecast horizon.
        n_samples : int, default 1
            Number of simulated futures per batch element.
        future_features : torch.Tensor or dict[str, torch.Tensor], optional
            Future exogenous features for the forecast period. Required when the
            model contains :class:`Exogenous` components. Pass a single tensor
            when there is one exogenous component, or a dict ``{name: tensor}``.

        Returns
        -------
        torch.Tensor
            Simulated futures of shape ``(n_samples, *batch_shape, steps)`` when ``y``
            has shape ``(..., N)``, or ``(n_samples, *batch_shape, steps, 1)`` when
            ``y`` has shape ``(..., N, 1)``.
        """
        n_exog = len(self._exog_components)
        if n_exog > 0 and future_features is None:
            raise ValueError("The model has Exogenous components: give future_features for the forecast period.")
        if n_exog == 0 and future_features is not None:
            raise ValueError("future_features was given, but the model has no Exogenous components.")

        _, s = self._run_kalman(y)
        if not bool(s["stable"].all()):
            raise ValueError("Forecasting requires valid/stationary component parameters.")
        B, dtype, device = s["B"], s["dtype"], s["device"]

        d_fut = None
        if n_exog > 0:
            if isinstance(future_features, dict):
                feat_map = future_features
            elif n_exog == 1:
                feat_map = {self._exog_components[0][0]: future_features}
            else:
                raise ValueError(
                    "With multiple Exogenous components, pass future_features as a dict keyed by component name."
                )
            d_exog_fut_raw = None
            for cname, comp in self._exog_components:
                if cname not in feat_map:
                    raise ValueError(f"Missing future_features entry for Exogenous component '{cname}'.")
                dc, _ = comp._eval_offset(B, dtype, device, features_override=feat_map[cname])
                if dc.shape[-1] != steps:
                    raise ValueError(
                        f"future_features for '{cname}' has {dc.shape[-1]} steps, expected {steps}."
                    )
                d_exog_fut_raw = dc if d_exog_fut_raw is None else d_exog_fut_raw + dc

            if self._integrated is not None:
                d_exog_obs_raw = sum(dc_raw for _, _, dc_raw, _ in s["exog_caches"])
                d_all = torch.cat([d_exog_obs_raw.expand(*B, s["N_raw"]), d_exog_fut_raw.expand(*B, steps)], dim=-1)
                D_all = _difference_matrix(
                    s["N_raw"] + steps, self._integrated.difference_coefficients, dtype, device
                )
                d_fut = (d_all @ D_all.T)[..., -steps:]
            else:
                d_fut = d_exog_fut_raw

        for _, comp in self._const_components:
            dc, _ = comp._eval_offset(B, dtype, device, steps)
            d_fut = dc if d_fut is None else d_fut + dc

        if s["drift_val"] is not None:
            dc = s["drift_val"].unsqueeze(-1).expand(*B, steps)
            d_fut = dc if d_fut is None else d_fut + dc

        future_offset = None if d_fut is None else d_fut.unsqueeze(-1)
        ss = StateSpace(
            s["T"], s["Z"], s["Q"], observation_cov=s["H"], selection=s["R"],
            init_mean=s["a1"], init_cov=s["P1"],
            observation_offset=None if s["d"] is None else s["d"].unsqueeze(-1),
        )
        out = ss._simulate_states(s, n_samples, steps, s["a_end"], s["P_end"], future_offset, None)
        if self._integrated is None:
            return out if s["had_obs_dim"] else out[..., 0]

        n_diff = self._integrated.n_differences
        wf = out[..., 0]  # (n_samples, *B, steps)
        history = s["y_raw"][..., -n_diff:].expand(*wf.shape[:-1], n_diff)
        integrated = _integrate(wf, history, self._integrated.difference_coefficients)
        return integrated.unsqueeze(-1) if s["had_obs_dim"] else integrated

    # ------------------------------------------ EllipticalSlice prior support
    def _ess_validation_error(self, param_name):
        """Return an error string if this TimeSeries cannot be used as an ESS prior, else None."""
        if self._integrated is not None:
            return (
                f"The elliptical slice sampler cannot be used with a differenced (Integrated) "
                f"TimeSeries prior for '{param_name}'."
            )
        for cname, comp, _ in self._state_components:
            if isinstance(comp, AR) and comp.init == "stationary" and not _is_model_node(comp.phi):
                phi = resolve(comp.phi)
                if not bool(_is_stationary(phi).all()):
                    return (
                        f"The elliptical slice sampler requires stationary AR coefficients "
                        f"for '{param_name}' (component '{cname}')."
                    )
            if isinstance(comp, ARMA) and not _is_model_node(comp.ar) and not _is_model_node(comp.seasonal_ar):
                if comp._p_tot > 0:
                    s_tmp = self._assemble()
                    if not bool(s_tmp["stable"].all()):
                        return (
                            f"The elliptical slice sampler requires stationary ARMA coefficients "
                            f"for '{param_name}' (component '{cname}')."
                        )
            if isinstance(comp, Cycle) and comp.init_var is None and not _is_model_node(comp.damping):
                d = resolve(comp.damping)
                if not bool((d.abs() < 1.0 - 1e-9).all()):
                    return (
                        f"The elliptical slice sampler requires stationary Cycle damping (|damping| < 1) "
                        f"for '{param_name}' (component '{cname}')."
                    )
        return None

    def _ess_prior_draw(self, shape, dtype, device, cache=None, cache_key=None):
        """Return ``(mu, nu)`` of shape ``shape`` with ``nu ~ N(0, Cov)`` for EllipticalSlice."""
        if self._integrated is not None:
            raise ValueError("EllipticalSlice does not support differenced (Integrated) TimeSeries priors.")
        T = shape[-1]
        batch = shape[:-1]

        def _bcast0(node):
            t = _to_tensor(node, dtype, device)
            if t.numel() == 1:
                return t.reshape(()).expand(batch)
            return t.expand(batch)

        if self._fast_kind == "level":
            _, comp, _ = self._state_components[0]
            scale = _bcast0(comp.scale)
            init_mean = _bcast0(comp.init_mean)
            if comp.init_scale is not None:
                s0 = _bcast0(comp.init_scale)
                if not bool((s0 > 0).all()):
                    raise ValueError("Level prior requires positive init_scale.")
            else:
                v0 = _bcast0(comp.init_var)
                if not bool((v0 > 0).all()):
                    raise ValueError("Level prior requires positive init_var.")
                s0 = torch.sqrt(v0)
            drift = _bcast0(comp.drift) if comp.drift is not None else torch.zeros(batch, dtype=dtype, device=device)
            const_mu = torch.zeros(batch, dtype=dtype, device=device)
            for _, c_comp in self._const_components:
                const_mu = const_mu + _bcast0(c_comp.value)

            t_idx = torch.arange(T, dtype=dtype, device=device)
            mu = ((init_mean + const_mu).unsqueeze(-1) + drift.unsqueeze(-1) * t_idx).expand(shape)
            eps = torch.randn(*batch, T, dtype=dtype, device=device)
            if T == 1:
                nu = s0.unsqueeze(-1) * eps
            else:
                scales = torch.cat(
                    [s0.unsqueeze(-1).expand(*batch, 1), scale.unsqueeze(-1).expand(*batch, T - 1)],
                    dim=-1,
                )
                nu = torch.cumsum(scales * eps, dim=-1)
            return mu, nu

        if self._fast_kind == "ar":
            _, comp, _ = self._state_components[0]
            p = comp.order
            if comp.init == "stationary":
                use_cache = cache is not None and not self.parameters and cache_key in cache
                if use_cache:
                    phi_b, sig_b, mu, chol = cache[cache_key]
                else:
                    if comp._phi_scalar:
                        phi_b = _bcast0(comp.phi).unsqueeze(-1)
                    else:
                        phi_b = _to_tensor(comp.phi, dtype, device).expand(*batch, p)
                    sig_b = _bcast0(comp.scale)
                    ok = _is_stationary(phi_b) & (sig_b > 0)
                    if not bool(ok.all()):
                        raise ValueError("AR prior requires stationary coefficients and positive scale.")
                    Tmat = _companion(phi_b)
                    Q1 = torch.zeros_like(Tmat)
                    Q1[..., 0, 0] = 1.0
                    Gam = _solve_lyapunov(Tmat, Q1)
                    Gam = 0.5 * (Gam + _t(Gam)) * (sig_b ** 2)[..., None, None]
                    chol = torch.linalg.cholesky(Gam).expand(*batch, p, p)
                    const_mu = torch.zeros(batch, dtype=dtype, device=device)
                    for _, c_comp in self._const_components:
                        const_mu = const_mu + _bcast0(c_comp.value)
                    mu = const_mu.unsqueeze(-1).expand(shape)
                    if cache is not None and not self.parameters:
                        cache[cache_key] = (phi_b, sig_b, mu, chol)
                eps0 = torch.randn(*batch, p, 1, dtype=dtype, device=device)
                z = [(chol @ eps0).squeeze(-1)[..., i] for i in range(p)][:T]
                for _ in range(p, T):
                    nxt = sum(phi_b[..., j] * z[-1 - j] for j in range(p)) + sig_b * torch.randn(
                        batch, dtype=dtype, device=device
                    )
                    z.append(nxt)
                return mu, torch.stack(z, dim=-1)

        # General undifferenced TimeSeries (composite structural / ARMA / AR(init="normal"))
        use_cache = cache is not None and not self.parameters and cache_key in cache
        if use_cache:
            mu, Tm, Z, R, Lp, Lq, Lh = cache[cache_key]
        else:
            s = self._assemble(batch_extra=batch, n_steps=T)
            if not bool(s["stable"].all()):
                raise ValueError("TimeSeries prior requires valid/stationary component parameters.")
            Tm = s["T"].to(dtype=dtype, device=device).expand(*batch, s["T"].shape[-2], s["T"].shape[-1])
            Z = s["Z"].to(dtype=dtype, device=device).expand(*batch, 1, s["Z"].shape[-1])
            R = s["R"].to(dtype=dtype, device=device).expand(*batch, s["R"].shape[-2], s["R"].shape[-1])
            Q = s["Q"].to(dtype=dtype, device=device).expand(*batch, s["Q"].shape[-2], s["Q"].shape[-1])
            H = s["H"].to(dtype=dtype, device=device).expand(*batch, 1, 1)
            a1 = s["a1"].to(dtype=dtype, device=device).expand(*batch, s["a1"].shape[-1])
            P1 = s["P1"].to(dtype=dtype, device=device).expand(*batch, s["P1"].shape[-2], s["P1"].shape[-1])
            a = a1
            means = []
            for _ in range(T):
                means.append(_mv(Z, a)[..., 0])
                a = _mv(Tm, a)
            mu = torch.stack(means, dim=-1)
            if s["d"] is not None:
                mu = mu + s["d"].to(dtype=dtype, device=device).expand(*batch, T)
            Lp, Lq, Lh = _psd_sqrt(P1), _psd_sqrt(Q), _psd_sqrt(H)
            if cache is not None and not self.parameters:
                cache[cache_key] = (mu, Tm, Z, R, Lp, Lq, Lh)

        m = Tm.shape[-1]
        r = Lq.shape[-1]
        alpha = _mv(Lp, torch.randn(*batch, m, dtype=dtype, device=device))
        RLq = R @ Lq
        ys = []
        for _ in range(T):
            y_t = _mv(Z, alpha)[..., 0] + Lh[..., 0, 0] * torch.randn(batch, dtype=dtype, device=device)
            ys.append(y_t)
            alpha = _mv(Tm, alpha) + _mv(RLq, torch.randn(*batch, r, dtype=dtype, device=device))
        return mu, torch.stack(ys, dim=-1)
