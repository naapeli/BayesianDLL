"""Composable Gaussian structural time series models with exact likelihoods and gradients."""

from __future__ import annotations

import math
from numbers import Number

import torch

from ..Distributions._distributions import Distribution, _sample_shape
from ..Distributions._resolve import resolve
from ..Distributions._state_space import ContinuousReal
from ..Distributions._transforms import IdentityTransform
from . import _kalman
from ._kalman import _mv, _t
from ._sarima import (
    _batch_of,
    _common_dtype_device,
    _expand_batch,
    _is_model_node,
    _is_time_varying_offset,
    _param_ndim,
    _to_tensor,
    _trace_last2,
)
from ._statespace import StateSpace, _detach, _psd_sqrt, _tt

_LOG_2PI = math.log(2.0 * math.pi)


def _is_offset_operand(obj):
    if isinstance(obj, torch.Tensor):
        return True
    if isinstance(obj, Number) and not isinstance(obj, bool):
        return True
    return _is_model_node(obj)


def _offset_name(value):
    name = getattr(value, "name", None)
    if isinstance(name, str) and name and not getattr(value, "_auto_named", False):
        return name
    return "offset"


# ---------------------------------------------------------------------------
# Base Component & Composition Algebra
# ---------------------------------------------------------------------------
class Component:
    """Base class for composable Gaussian time series components.

    Components combine additively with ``+`` (producing a :class:`SumComponent`)
    and can also be added directly to normal ``BayesianDLL`` parameters,
    deterministic expressions (e.g. ``alpha + X @ beta``), tensors, or numbers.
    Each component's ``name`` is used as its key in :meth:`TimeSeries.decompose`.
    """

    def __init__(self, name):
        if not isinstance(name, str) or not name:
            raise ValueError("Component name must be a non-empty string.")
        self.name = name

    def __add__(self, other):
        if isinstance(other, Component):
            return SumComponent(self, other)
        if _is_offset_operand(other):
            return SumComponent(self, _Offset(other))
        return NotImplemented

    def __radd__(self, other):
        if isinstance(other, Component):
            return SumComponent(other, self)
        if _is_offset_operand(other):
            return SumComponent(_Offset(other), self)
        return NotImplemented

    def __sub__(self, other):
        if _is_offset_operand(other):
            return SumComponent(self, _Offset(other, sign=-1.0))
        return NotImplemented

    def _param_specs(self):
        """Yield ``(attr_name, node, event_ndim)`` for every non-None parameter."""
        return ()

    @property
    def is_offset(self):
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
            if isinstance(comp, SumComponent):
                flat.extend(comp.components)
            elif isinstance(comp, Component):
                flat.append(comp)
            elif _is_offset_operand(comp):
                flat.append(_Offset(comp))
            else:
                raise TypeError(f"Expected a Component or parameter/tensor offset, got {type(comp).__name__}.")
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
# Internal Deterministic Offset Component (created via comp + expr)
# ---------------------------------------------------------------------------
class _Offset(Component):
    """Internal deterministic offset component wrapping a parameter, expression, tensor, or number."""

    def __init__(self, value, sign=1.0, name=None):
        super().__init__(name=_offset_name(value) if name is None else name)
        self.value = value
        self.sign = float(sign)
        self._time_varying = False  # finalized by TimeSeries.__init__

    @property
    def is_offset(self):
        return True

    def _param_specs(self):
        yield ("value", self.value, 1 if self._time_varying else 0)

    def _eval_offset(self, batch, dtype, device, n_steps):
        if self._time_varying:
            val = _expand_batch(_to_tensor(self.value, dtype, device), batch, 1)
            if n_steps is not None and val.shape[-1] != n_steps:
                raise ValueError(f"Offset '{self.name}' has length {val.shape[-1]}, expected {n_steps}.")
            return self.sign * val, {}
        val = _expand_batch(_to_tensor(self.value, dtype, device), batch, 0)
        steps = 1 if n_steps is None else n_steps
        return (self.sign * val).unsqueeze(-1).expand(*batch, steps), {}

    def _backward_offset(self, dbar, cache, add):
        if self._time_varying:
            add("value", self.value, self.sign * dbar)
        else:
            add("value", self.value, self.sign * dbar.sum(-1))


# ---------------------------------------------------------------------------
# Observation Noise Component (0 extra states)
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


# ---------------------------------------------------------------------------
# Component flattening & name uniquification
# ---------------------------------------------------------------------------
def _flatten_components(components):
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
            elif _is_offset_operand(item):
                items.append(_Offset(item))
            else:
                raise TypeError(f"Expected Component instances or parameter offsets, got {type(item).__name__}.")
    else:
        raise TypeError(
            f"components must be a Component, SumComponent, or sequence of Components; "
            f"got {type(components).__name__}."
        )
    if not items:
        raise ValueError("TimeSeries requires at least one component.")
    return tuple(items)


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
# Unified Structural TimeSeries Distribution
# ---------------------------------------------------------------------------
class TimeSeries(Distribution):
    r"""Composable univariate Gaussian structural time series distribution.

    Builds exact Gaussian state-space models by combining :class:`Component`
    objects with ``+``, and also accepts normal ``BayesianDLL`` parameters,
    deterministic expressions (e.g. ``alpha + X @ beta``), tensors, or numbers
    directly via ``+``:

    * **Random walk / local level**: ``TimeSeries(Level(scale))``
    * **Structural + regressors**:
      ``TimeSeries(Trend(slope_sd) + Seasonal(12, seas_sd) + alpha + X @ beta + WhiteNoise(obs_sd))``

    For AR, MA, ARMA, ARIMA, SARIMA, and SARIMAX models, see :class:`SARIMA`.

    Supports missing values (``nan``), exact Kalman filtering, RTS smoothing,
    component decomposition, forecasting, and :class:`~BayesianDLL.Samplers.EllipticalSlice`
    priors.

    Parameters
    ----------
    components : Component or SumComponent or sequence of Component
        One or more time series components (and optional deterministic offsets).
    n_steps : int, optional
        Series length, required for unconditional :meth:`sample`, :meth:`mean`,
        :meth:`variance`, or using the distribution as a prior on a latent series.
    """

    _param_event_ndims = {"_params_0d": 0, "_params_1d": 1, "_params_2d": 2}

    def __init__(self, components, n_steps=None):
        super().__init__(IdentityTransform(), ContinuousReal(), ContinuousReal())
        flat = _flatten_components(components)
        self.components = flat
        self.component_names = _unique_names(flat)
        self.n_steps = None if n_steps is None else int(n_steps)

        self._state_components = []
        self._offset_components = []
        self._noise_components = []
        self._state_slices = {}

        pos = 0
        for cname, comp in zip(self.component_names, self.components):
            if comp.is_noise:
                self._noise_components.append((cname, comp))
            elif comp.is_offset:
                self._offset_components.append((cname, comp))
            else:
                m_c = comp.n_states
                self._state_components.append((cname, comp, slice(pos, pos + m_c)))
                self._state_slices[cname] = slice(pos, pos + m_c)
                pos += m_c

        if not self._state_components and not self._noise_components:
            raise ValueError(
                "TimeSeries requires at least one stochastic component "
                "(e.g. Level, Trend, Seasonal, Cycle, or WhiteNoise)."
            )
        self._n_states = pos

        # Finalize scalar vs time-varying classification for each deterministic offset
        stochastic_shapes = []
        for _, comp, _ in self._state_components:
            for _, node, ev in comp._param_specs():
                if node is not None:
                    stochastic_shapes.append(_batch_of(resolve(node), ev))
        for _, comp in self._noise_components:
            for _, node, ev in comp._param_specs():
                if node is not None:
                    stochastic_shapes.append(_batch_of(resolve(node), ev))
        other_batch = torch.broadcast_shapes(*stochastic_shapes) if stochastic_shapes else ()
        for _, comp in self._offset_components:
            comp._time_varying = _is_time_varying_offset(comp.value, other_batch, self.n_steps)

        # Detect eligibility for exact O(T) direct Markov fast path (pure Level + optional scalar offsets)
        self._fast_kind = None
        if (
            not self._noise_components
            and len(self._state_components) == 1
            and all(not comp._time_varying for _, comp in self._offset_components)
        ):
            _, single_comp, _ = self._state_components[0]
            if isinstance(single_comp, Level):
                self._fast_kind = "level"

        # Register all parameter dependencies grouped by event_ndim for Model DAG & batching
        p0, p1, p2 = [], [], []
        for comp in self.components:
            for _, node, event_ndim in comp._param_specs():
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
    def event_shape(self):
        return () if self.n_steps is None else (self.n_steps,)

    @property
    def batch_shape(self):
        shapes = []
        for comp in self.components:
            for _, node, event_ndim in comp._param_specs():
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
        if not self._offset_components:
            return torch.zeros(B, dtype=dtype, device=device)
        total = None
        for _, comp in self._offset_components:
            v = comp.sign * _expand_batch(_to_tensor(comp.value, dtype, device), B, 0)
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

        g_y = torch.zeros_like(y)
        g_y[..., 0] = -r0 / v0_safe
        if T > 1:
            scaled = d / s2.unsqueeze(-1)
            g_y[..., 1:] -= scaled
            g_y[..., :-1] += scaled
        g_y = torch.where(ok.unsqueeze(-1), g_y, torch.zeros_like(g_y))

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
        for off_name, off_comp in self._offset_components:
            add(off_name, "value", off_comp.value, off_comp.sign * g_m0)

        return lp, g_y, out

    # ---------------------------------------------------------------- assembly
    def _assemble(self, batch_extra=(), extra_tensors=(), n_steps=None):
        """Build the block-diagonal state-space matrices, observation covariance, and offset."""
        all_nodes = self._params_0d + self._params_1d + self._params_2d
        dtype, device = _common_dtype_device(all_nodes, extra_tensors=extra_tensors)

        shapes = [tuple(batch_extra)]
        for comp in self.components:
            for _, node, event_ndim in comp._param_specs():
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

        # Deterministic offsets (scalar and time-varying expressions added via +)
        offset_caches = []
        d_total = None
        eff_steps = n_steps
        if eff_steps is None:
            for _, comp in self._offset_components:
                if comp._time_varying:
                    eff_steps = int(resolve(comp.value).shape[-1])
                    break
        for cname, comp in self._offset_components:
            dc, cache_c = comp._eval_offset(B, dtype, device, eff_steps)
            d_total = dc if d_total is None else d_total + dc
            offset_caches.append((cname, comp, dc, cache_c))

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
            "B": B,
            "dtype": dtype,
            "device": device,
            "stable": stable,
            "state_caches": state_caches,
            "noise_caches": noise_caches,
            "offset_caches": offset_caches,
            "eff_steps": eff_steps,
        }

    def to_state_space(self, y=None):
        """Compile this model into an equivalent :class:`StateSpace` instance."""
        if y is not None:
            y_3d, _ = self._normalize_y(y)
            N = y_3d.shape[-2]
            s = self._assemble(batch_extra=y_3d.shape[:-2], extra_tensors=(y_3d,), n_steps=N)
            steps = N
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
        N = y_3d.shape[-2]
        s = self._assemble(batch_extra=y_3d.shape[:-2], extra_tensors=(y_3d,), n_steps=N)
        B = s["B"]
        dtype, device = s["dtype"], s["device"]
        y_dev = y_3d.to(dtype=dtype, device=device)

        observed = ~torch.isnan(y_dev)
        y0 = torch.where(observed, y_dev, torch.zeros_like(y_dev))

        def to_tm(v):
            return (
                v.movedim(-2, 0)
                .reshape(N, *([1] * (len(B) - (v.ndim - 2))), *v.shape[:-2], v.shape[-1])
                .expand(N, *B, v.shape[-1])
            )

        y_tm = to_tm(y0)
        mask_tm = to_tm(observed.to(dtype))
        if s["d"] is not None:
            d_tm = to_tm(s["d"].expand(*B, N).unsqueeze(-1))
        else:
            d_tm = torch.zeros_like(y_tm)

        arrays = [_detach(x) for x in (y_tm, mask_tm, d_tm, s["T"], s["Z"], s["H"], s["RQR"], s["a1"], s["P1"])]
        ll, cache, a_end, P_end = _kalman.kalman_forward(*arrays)
        like = s["T"]
        ll, a_end, P_end = _tt(ll, like), _tt(a_end, like), _tt(P_end, like)
        ok = s["stable"] & torch.isfinite(ll)
        s.update(
            N=N,
            y_dev=y_dev,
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
            return self._fast_level_eval(y_3d, need_grads=False)[0]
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
        dbar = g["d"].movedim(0, -2)[..., 0]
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

        for cname, comp, _, cache_c in s["offset_caches"]:
            comp._backward_offset(dbar, cache_c, _make_adder(cname))

        return out, g, ok, s

    def log_pdf_param_grads(self, y):
        y_3d, _ = self._normalize_y(y)
        if self._can_use_fast_path(y_3d):
            return self._fast_level_eval(y_3d, need_grads=True)[2]
        return self._kalman_gradients(y)[0]

    def log_pdf_grad(self, y):
        y_orig = torch.as_tensor(y)
        y_3d, had_obs_dim = self._normalize_y(y_orig)
        if self._can_use_fast_path(y_3d):
            g_y = self._fast_level_eval(y_3d, need_grads=True)[1]
            if had_obs_dim:
                g_y = g_y.unsqueeze(-1)
            return g_y.sum_to_size(y_orig.shape) if g_y.shape != y_orig.shape else g_y

        _, g, ok, s = self._kalman_gradients(y_orig)
        grad = g["y"].movedim(0, -2)[..., 0]
        grad = torch.where(ok.unsqueeze(-1), grad, torch.zeros_like(grad))
        if s["had_obs_dim"]:
            grad = grad.unsqueeze(-1)
        return grad.sum_to_size(y_orig.shape) if grad.shape != y_orig.shape else grad

    # --------------------------------------------------------------- moments
    def mean(self):
        """Marginal mean of shape ``(*batch_shape, n_steps)``."""
        T = self._length()
        s = self._assemble(n_steps=T)
        B = s["B"]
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
        """Marginal variance of shape ``(*batch_shape, n_steps)``."""
        T = self._length()
        s = self._assemble(n_steps=T)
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

    # ------------------------------------ filtering, smoothing, sampling
    def filter(self, y):
        """Run the Kalman filter on ``y`` of shape ``(..., N)`` or ``(..., N, 1)``."""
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
        """Run the Rauch-Tung-Striebel Kalman smoother on ``y`` of shape ``(..., N)`` or ``(..., N, 1)``."""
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
        draws = ss.sample_states(s["y_dev"], n_samples=n_samples)
        return draws[..., : self._n_states] if self._n_states == 0 else draws

    def decompose(self, y, method="smooth", n_samples=1):
        """Split the inferred signal into each component's additive contribution.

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
            Keyed by component name (named parameters added via ``+`` keep their
            node name; anonymous expressions use ``"offset"``). For ``"smooth"``
            and ``"filter"``, each value is
            ``{"mean": (*B, N), "variance": (*B, N), "std": (*B, N)}``.
            For ``"sample"``, each value is a tensor of shape ``(n_samples, *B, N)``.
        """
        if method not in ("smooth", "filter", "sample"):
            raise ValueError("method must be 'smooth', 'filter', or 'sample'.")
        _, s = self._run_kalman(y)
        B, N = s["B"], s["N"]
        Z = s["Z"]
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
            draws = ss.sample_states(s["y_dev"], n_samples=n_samples)
            for cname, _, sl, _ in s["state_caches"]:
                zc = Z[..., 0, sl]
                result[cname] = (draws[..., sl] * zc[None, ..., None, :]).sum(-1)

        for cname, _, dc, _ in s["offset_caches"]:
            result[cname] = _det_entry(dc)

        return result

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        """Simulate series of shape ``(n_samples, *batch_shape, n_steps)`` unconditionally."""
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        N = self._length()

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

        s = self._assemble(n_steps=N)
        if not bool(s["stable"].all()):
            raise ValueError("Sampling requires valid/stationary component parameters.")
        ss = StateSpace(
            s["T"], s["Z"], s["Q"], observation_cov=s["H"], selection=s["R"],
            init_mean=s["a1"], init_cov=s["P1"],
            observation_offset=None if s["d"] is None else s["d"].unsqueeze(-1),
            n_steps=N,
        )
        return ss.sample(n_samples)[..., 0]

    def forecast(self, y, steps, n_samples=1, future_offset=None):
        """Draw future observations given ``y`` of shape ``(..., N)`` or ``(..., N, 1)``.

        Parameters
        ----------
        y : torch.Tensor
            Observed series (``nan`` entries allowed).
        steps : int
            Forecast horizon.
        n_samples : int, default 1
            Number of simulated futures per batch element.
        future_offset : torch.Tensor or dict[str, torch.Tensor], optional
            Future values of any time-varying deterministic offsets added via ``+``
            (shape ``(..., steps)`` for the total time-varying offset, or a dict
            ``{name: tensor}`` keyed by offset name). Scalar offsets carry forward
            automatically and do not require ``future_offset``.

        Returns
        -------
        torch.Tensor
            Simulated futures of shape ``(n_samples, *batch_shape, steps)`` when ``y``
            has shape ``(..., N)``, or ``(n_samples, *batch_shape, steps, 1)`` when
            ``y`` has shape ``(..., N, 1)``.
        """
        tv_offsets = [(cname, comp) for cname, comp in self._offset_components if comp._time_varying]
        scalar_offsets = [(cname, comp) for cname, comp in self._offset_components if not comp._time_varying]

        if tv_offsets and future_offset is None:
            raise ValueError("The model has time-varying offset(s): give future_offset for the forecast period.")
        if not tv_offsets and future_offset is not None:
            raise ValueError("future_offset was given, but the model has no time-varying offsets.")

        _, s = self._run_kalman(y)
        if not bool(s["stable"].all()):
            raise ValueError("Forecasting requires valid/stationary component parameters.")
        B, dtype, device = s["B"], s["dtype"], s["device"]

        d_fut = None
        if tv_offsets:
            if isinstance(future_offset, dict):
                for cname, comp in tv_offsets:
                    if cname not in future_offset:
                        raise ValueError(f"Missing future_offset entry for '{cname}'.")
                    ft = torch.as_tensor(future_offset[cname], dtype=dtype, device=device)
                    if ft.shape[-1] != steps:
                        raise ValueError(f"future_offset for '{cname}' has {ft.shape[-1]} steps, expected {steps}.")
                    dc = comp.sign * _expand_batch(ft, B, 1)
                    d_fut = dc if d_fut is None else d_fut + dc
            else:
                ft = torch.as_tensor(future_offset, dtype=dtype, device=device)
                if ft.ndim == 2 and ft.shape[-1] == 1 and steps != 1:
                    ft = ft[..., 0]
                if ft.shape[-1] != steps:
                    raise ValueError(f"future_offset has {ft.shape[-1]} steps, expected {steps}.")
                d_fut = _expand_batch(ft, B, 1)

        for _, comp in scalar_offsets:
            dc, _ = comp._eval_offset(B, dtype, device, steps)
            d_fut = dc if d_fut is None else d_fut + dc

        future_offset_3d = None if d_fut is None else d_fut.unsqueeze(-1)
        ss = StateSpace(
            s["T"], s["Z"], s["Q"], observation_cov=s["H"], selection=s["R"],
            init_mean=s["a1"], init_cov=s["P1"],
            observation_offset=None if s["d"] is None else s["d"].unsqueeze(-1),
        )
        out = ss._simulate_states(s, n_samples, steps, s["a_end"], s["P_end"], future_offset_3d, None)
        return out if s["had_obs_dim"] else out[..., 0]

    # ------------------------------------------ EllipticalSlice prior support
    def _ess_validation_error(self, param_name):
        for cname, comp, _ in self._state_components:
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
            for _, off_comp in self._offset_components:
                const_mu = const_mu + off_comp.sign * _bcast0(off_comp.value)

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

        use_cache = cache is not None and not self.parameters and cache_key in cache
        if use_cache:
            mu, Tm, Z, R, Lp, Lq, Lh, B_eff = cache[cache_key]
        else:
            s = self._assemble(batch_extra=batch, n_steps=T)
            if not bool(s["stable"].all()):
                raise ValueError("TimeSeries prior requires valid/stationary component parameters.")
            B_eff = s["B"]
            Tm = s["T"].to(dtype=dtype, device=device)
            Z = s["Z"].to(dtype=dtype, device=device)
            R = s["R"].to(dtype=dtype, device=device)
            Q = s["Q"].to(dtype=dtype, device=device)
            H = s["H"].to(dtype=dtype, device=device)
            a1 = s["a1"].to(dtype=dtype, device=device)
            P1 = s["P1"].to(dtype=dtype, device=device)
            a = a1
            means = []
            for _ in range(T):
                means.append(_mv(Z, a)[..., 0])
                a = _mv(Tm, a)
            mu = torch.stack(means, dim=-1)
            if s["d"] is not None:
                mu = mu + s["d"].to(dtype=dtype, device=device).expand(*B_eff, T)
            Lp, Lq, Lh = _psd_sqrt(P1), _psd_sqrt(Q), _psd_sqrt(H)
            if cache is not None and not self.parameters:
                cache[cache_key] = (mu, Tm, Z, R, Lp, Lq, Lh, B_eff)

        m = Tm.shape[-1]
        r = Lq.shape[-1]
        alpha = _mv(Lp, torch.randn(*B_eff, m, dtype=dtype, device=device))
        RLq = R @ Lq
        ys = []
        for _ in range(T):
            y_t = _mv(Z, alpha)[..., 0] + Lh[..., 0, 0] * torch.randn(B_eff, dtype=dtype, device=device)
            ys.append(y_t)
            alpha = _mv(Tm, alpha) + _mv(RLq, torch.randn(*B_eff, r, dtype=dtype, device=device))
        return mu.reshape(shape), torch.stack(ys, dim=-1).reshape(shape)
