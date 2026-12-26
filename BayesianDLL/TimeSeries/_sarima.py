"""Standalone Gaussian SARIMA / SARIMAX distribution with state-space integration."""

from __future__ import annotations

import math

import torch

from ..Distributions._distributions import Distribution, _float_dtype, _device
from ..Distributions._resolve import resolve
from ..Distributions._state_space import ContinuousReal
from ..Distributions._transforms import IdentityTransform
from . import _kalman
from ._kalman import _mv, _t
from ._lyapunov import _solve_lyapunov
from ._statespace import StateSpace, _detach, _psd_sqrt, _tt, spectral_radius


# ---------------------------------------------------------------------------
# Helpers (shared with TimeSeries / SARIMAFilter)
# ---------------------------------------------------------------------------
def _to_tensor(value, dtype, device):
    return resolve(value).to(dtype=dtype, device=device)


def _param_ndim(value):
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


def _is_model_node(obj):
    from .._parameters import RandomParameter, DeterministicParameter, ObservedParameter, VariationalParameter
    from .._data import Data
    return isinstance(obj, (RandomParameter, DeterministicParameter, ObservedParameter, VariationalParameter, Data))


def _is_time_varying_offset(value, other_batch, n_steps=None):
    """Determine whether a mean/offset parameter is time-varying ``(..., T)`` or scalar ``(...)``."""
    shape = tuple(resolve(value).shape)
    if len(shape) == 0 or shape[-1] == 1:
        return False
    if len(other_batch) > 0 and shape == other_batch:
        return False
    if n_steps is not None and shape[-1] == n_steps:
        return True
    if not any(d != 1 for d in other_batch):
        return True
    return len(shape) > len(other_batch)


# ---------------------------------------------------------------------------
# Lag-polynomial and differencing helpers (Harvey's SARIMA form)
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
    """Coefficients ``a_0 = 1, a_1, ...`` of ``(1 - L)^d (1 - L^s)^D``."""
    c = [1.0]
    for _ in range(d):
        c = [a - b for a, b in zip(c + [0.0], [0.0] + c)]
    for _ in range(D):
        shifted = [0.0] * s + c
        c = [a - b for a, b in zip(c + [0.0] * s, shifted)]
    return c


# ---------------------------------------------------------------------------
# Standalone SARIMA / SARIMAX Distribution
# ---------------------------------------------------------------------------
class SARIMA(Distribution):
    r"""Gaussian :math:`\mathrm{SARIMA}(p, d, q)(P, D, Q)_s` / SARIMAX distribution.

    Models a univariate series :math:`y_1, \dots, y_T` with optional
    deterministic mean :math:`\mu_t` (for example ``alpha + X @ beta``) and
    optional Gaussian observation noise :math:`\nu_t`:

    .. math::

        y_t = \mu_t + z_t + \nu_t, \qquad \nu_t \sim \mathcal{N}(0, \sigma_{\text{obs}}^2),

    .. math::

        (1 - L)^d (1 - L^s)^D z_t = \delta + u_t, \qquad
        \phi(L)\,\Phi(L^s)\, u_t = \theta(L)\,\Theta(L^s)\, \sigma \varepsilon_t,
        \qquad \varepsilon_t \sim \mathcal{N}(0, 1)

    where :math:`\phi(L) = 1 - \sum_{i=1}^p \phi_i L^i`,
    :math:`\Phi(L^s) = 1 - \sum_{j=1}^P \Phi_j L^{sj}`,
    :math:`\theta(L) = 1 + \sum_{i=1}^q \theta_i L^i`, and
    :math:`\Theta(L^s) = 1 + \sum_{j=1}^Q \Theta_j L^{sj}`.

    Covers AR(:math:`p`), MA(:math:`q`), ARMA(:math:`p, q`), ARIMA, SARIMA,
    and SARIMAX in a single state-space distribution. Integration
    :math:`(1 - L)^d (1 - L^s)^D` is embedded directly into the state-space
    transition matrix with initial variance ``init_var`` on the :math:`d + s D`
    integrated states (mirroring Durbin-Koopman / ``statsmodels``' default
    state-space formulation), while the stationary ARMA block starts from its
    exact Lyapunov stationary distribution (non-stationary AR polynomials yield
    log density ``-inf``).

    Because the filter runs on the raw observed series :math:`y_t`, missing
    values (``nan``), optional observation noise (``obs_scale``), and
    arbitrary deterministic means (``mean = alpha + X @ beta``) are all handled
    exactly with hand-written adjoint gradients.

    Parameters
    ----------
    ar : float or torch.Tensor or Parameter, optional
        AR coefficients :math:`(\phi_1, \dots, \phi_p)` of shape ``(..., p)`` or scalar.
    ma : float or torch.Tensor or Parameter, optional
        MA coefficients :math:`(\theta_1, \dots, \theta_q)` of shape ``(..., q)`` or scalar.
    d : int, default 0
        Ordinary differencing order (:math:`d \ge 0`).
    seasonal_ar : float or torch.Tensor or Parameter, optional
        Seasonal AR coefficients :math:`(\Phi_1, \dots, \Phi_P)` of shape ``(..., P)`` or scalar.
    seasonal_ma : float or torch.Tensor or Parameter, optional
        Seasonal MA coefficients :math:`(\Theta_1, \dots, \Theta_Q)` of shape ``(..., Q)`` or scalar.
    D : int, default 0
        Seasonal differencing order (:math:`D \ge 0`).
    period : int, optional
        Seasonal period :math:`s \ge 2` (required when ``seasonal_ar``, ``seasonal_ma``,
        or ``D > 0`` is given).
    scale : float or torch.Tensor or Parameter, default 1.0
        Innovation standard deviation :math:`\sigma > 0`.
    mean : float or torch.Tensor or Parameter, optional
        Deterministic observation mean :math:`\mu_t` (scalar or shape ``(..., T)``,
        e.g. ``alpha + X @ beta``).
    drift : float or torch.Tensor or Parameter, optional
        Constant drift :math:`\delta` of the differenced process (only valid when
        ``d > 0`` or ``D > 0``).
    obs_scale : float or torch.Tensor or Parameter, optional
        Optional additive observation noise standard deviation :math:`\sigma_{\text{obs}} \ge 0`.
    init_var : float or torch.Tensor or Parameter, default 100.0
        Initial variance :math:`v_0 > 0` on each of the :math:`d + s D` integrated
        initial states (used when ``d > 0`` or ``D > 0``).
    n_steps : int, optional
        Series length, required for unconditional :meth:`sample`, :meth:`mean`,
        :meth:`variance`, or using ``SARIMA`` as a latent prior.
    """

    def __init__(
        self,
        ar=None,
        ma=None,
        d=0,
        seasonal_ar=None,
        seasonal_ma=None,
        D=0,
        period=None,
        scale=1.0,
        mean=None,
        drift=None,
        obs_scale=None,
        init_var=1e2,
        n_steps=None,
    ):
        super().__init__(IdentityTransform(), ContinuousReal(), ContinuousReal())
        d = int(d)
        D = int(D)
        if d < 0 or D < 0:
            raise ValueError("Differencing orders d and D must be non-negative integers.")
        has_seasonal = seasonal_ar is not None or seasonal_ma is not None or D > 0
        if has_seasonal and (period is None or int(period) < 2):
            raise ValueError("Seasonal AR/MA/differencing terms require period >= 2.")
        if drift is not None and d == 0 and D == 0:
            raise ValueError(
                "drift is only valid for integrated models (d > 0 or D > 0); "
                "use mean= for undifferenced models."
            )

        self.ar = ar
        self.ma = ma
        self.d = d
        self.seasonal_ar = seasonal_ar
        self.seasonal_ma = seasonal_ma
        self.D = D
        self.period = None if period is None else int(period)
        self.scale = scale
        self._mean = mean
        self.drift = drift
        self.obs_scale = obs_scale
        self.n_steps = None if n_steps is None else int(n_steps)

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
        self._m_arma = max(self._p_tot, self._q_tot + 1)

        self._diff_coeffs = _difference_coefficients(d, D, s)
        self._n_diff = len(self._diff_coeffs) - 1
        self._has_drift = drift is not None
        self._u_offset = self._n_diff + (1 if self._has_drift else 0)
        self._n_states = self._u_offset + self._m_arma

        # Only track init_var as an active parameter when integrated states exist
        self.init_var = init_var if self._n_diff > 0 else None

        # Determine whether mean is scalar or time-varying (..., T)
        other_shapes = []
        for node, ev_ndim in self._non_mean_specs():
            other_shapes.append(_batch_of(resolve(node), ev_ndim))
        other_batch = torch.broadcast_shapes(*other_shapes) if other_shapes else ()
        self._mean_time_varying = (
            False if mean is None else _is_time_varying_offset(mean, other_batch, self.n_steps)
        )

        self._param_event_ndims = {
            "ar": 0 if self._ar_scalar else 1,
            "ma": 0 if self._ma_scalar else 1,
            "seasonal_ar": 0 if self._sar_scalar else 1,
            "seasonal_ma": 0 if self._sma_scalar else 1,
            "scale": 0,
            "_mean": 1 if self._mean_time_varying else 0,
            "drift": 0,
            "obs_scale": 0,
            "init_var": 0,
        }

        for name in self._param_names():
            node = getattr(self, name)
            if node is not None:
                self.add_dependency(node)

    def _non_mean_specs(self):
        specs = [("scale", self.scale, 0)]
        if self.ar is not None:
            specs.append(("ar", self.ar, 0 if self._ar_scalar else 1))
        if self.ma is not None:
            specs.append(("ma", self.ma, 0 if self._ma_scalar else 1))
        if self.seasonal_ar is not None:
            specs.append(("seasonal_ar", self.seasonal_ar, 0 if self._sar_scalar else 1))
        if self.seasonal_ma is not None:
            specs.append(("seasonal_ma", self.seasonal_ma, 0 if self._sma_scalar else 1))
        if self.drift is not None:
            specs.append(("drift", self.drift, 0))
        if self.obs_scale is not None:
            specs.append(("obs_scale", self.obs_scale, 0))
        if self.init_var is not None:
            specs.append(("init_var", self.init_var, 0))
        return [(node, ev) for _, node, ev in specs]

    @staticmethod
    def _param_names():
        return ("ar", "ma", "seasonal_ar", "seasonal_ma", "scale", "_mean", "drift", "obs_scale", "init_var")

    # ------------------------------------------------------------------ shapes
    @property
    def p(self):
        return self._p

    @property
    def q(self):
        return self._q

    @property
    def P(self):
        return self._P

    @property
    def Q(self):
        return self._Q

    @property
    def n_differences(self):
        return self._n_diff

    @property
    def n_states(self):
        return self._n_states

    @property
    def event_shape(self):
        return () if self.n_steps is None else (self.n_steps,)

    @property
    def batch_shape(self):
        shapes = []
        for name in self._param_names():
            node = getattr(self, name)
            if node is not None:
                shapes.append(_batch_of(resolve(node), self._param_event_ndims[name]))
        return torch.broadcast_shapes(*shapes) if shapes else ()

    def _length(self):
        if self.n_steps is None:
            raise ValueError(
                "SARIMA: give the series length n_steps to sample or to use it as a latent parameter."
            )
        return self.n_steps

    @staticmethod
    def _normalize_y(y):
        y = torch.as_tensor(y)
        if y.ndim >= 2 and y.shape[-1] == 1:
            return y, True
        if y.ndim >= 1:
            return y.unsqueeze(-1), False
        raise ValueError(f"Series y must be at least 1-D with shape (..., T) or (..., T, 1); got {tuple(y.shape)}.")

    def _vec(self, node, is_scalar, batch, dtype, device):
        if node is None:
            return torch.zeros(*batch, 0, dtype=dtype, device=device)
        if is_scalar:
            return _expand_batch(_to_tensor(node, dtype, device), batch, 0)[..., None]
        return _expand_batch(_to_tensor(node, dtype, device), batch, 1)

    # ---------------------------------------------------------------- assembly
    def _assemble(self, batch_extra=(), extra_tensors=(), n_steps=None):
        nodes = [getattr(self, name) for name in self._param_names()]
        dtype, device = _common_dtype_device(nodes, extra_tensors=extra_tensors)

        shapes = [tuple(batch_extra)]
        for name in self._param_names():
            node = getattr(self, name)
            if node is not None:
                shapes.append(_batch_of(resolve(node), self._param_event_ndims[name]))
        B = torch.broadcast_shapes(*shapes) if shapes else ()

        s = self.period or 1
        phi = self._vec(self.ar, self._ar_scalar, B, dtype, device)
        Phi = self._vec(self.seasonal_ar, self._sar_scalar, B, dtype, device)
        theta = self._vec(self.ma, self._ma_scalar, B, dtype, device)
        Theta = self._vec(self.seasonal_ma, self._sma_scalar, B, dtype, device)
        scale = _expand_batch(_to_tensor(self.scale, dtype, device), B, 0)

        c = _ar_polynomial(phi, Phi, s)
        e = _ma_polynomial(theta, Theta, s)
        p_tot, q_tot = self._p_tot, self._q_tot
        m_u = self._m_arma
        k = self._n_diff
        u_off = self._u_offset
        m = self._n_states

        # Stationary Harvey SARMA block
        T_u = torch.zeros(*B, m_u, m_u, dtype=dtype, device=device)
        if p_tot > 0:
            T_u[..., :p_tot, 0] = c
        if m_u > 1:
            idx_u = torch.arange(m_u - 1, device=device)
            T_u[..., idx_u, idx_u + 1] = 1.0

        R_u = torch.zeros(*B, m_u, 1, dtype=dtype, device=device)
        R_u[..., 0, 0] = 1.0
        if q_tot > 0:
            R_u[..., 1 : 1 + q_tot, 0] = e

        s2 = scale ** 2
        Q = s2[..., None, None]
        RQR_u = R_u @ Q @ _t(R_u)

        if p_tot > 0:
            stable = (spectral_radius(T_u) < 1.0 - 1e-9) & (scale > 0)
        else:
            stable = scale > 0

        T_u_safe = torch.where(stable[..., None, None], T_u, torch.zeros_like(T_u))
        P1_u = _solve_lyapunov(T_u_safe, RQR_u)
        P1_u = 0.5 * (P1_u + _t(P1_u))

        # Full system matrices (stationary or state-space integrated)
        if k == 0:
            T = T_u_safe
            R = R_u
            RQR = RQR_u
            Z = torch.zeros(*B, 1, m, dtype=dtype, device=device)
            Z[..., 0, 0] = 1.0
            a1 = torch.zeros(*B, m, dtype=dtype, device=device)
            P1 = P1_u
        else:
            init_var = _expand_batch(_to_tensor(self.init_var, dtype, device), B, 0)
            iv_ok = init_var > 0
            stable = stable & iv_ok
            iv_safe = torch.where(iv_ok, init_var, torch.ones_like(init_var))

            T = torch.zeros(*B, m, m, dtype=dtype, device=device)
            # Companion block for integrated states: z_{t+1} = sum_{j=1}^k (-a_j) z_{t+1-j} + [drift] + u_{t+1}
            b_coeffs = torch.tensor([-a for a in self._diff_coeffs[1:]], dtype=dtype, device=device)
            T[..., 0, :k] = b_coeffs
            if k > 1:
                idx_k = torch.arange(k - 1, device=device)
                T[..., idx_k + 1, idx_k] = 1.0
            # Coupling from stationary SARMA block: u_{t+1} = Z_u T_u u_t^* + Z_u R_u eta_t = T_u[0, :] u_t^* + eta_t
            T[..., 0, u_off:] = T_u_safe[..., 0, :]
            T[..., u_off:, u_off:] = T_u_safe

            if self._has_drift:
                T[..., 0, k] = 1.0
                T[..., k, k] = 1.0

            Z = torch.zeros(*B, 1, m, dtype=dtype, device=device)
            Z[..., 0, 0] = 1.0

            R = torch.zeros(*B, m, 1, dtype=dtype, device=device)
            R[..., 0, 0] = 1.0
            R[..., u_off:, :] = R_u
            RQR = R @ Q @ _t(R)

            a1 = torch.zeros(*B, m, dtype=dtype, device=device)
            if self._has_drift:
                a1[..., k] = _expand_batch(_to_tensor(self.drift, dtype, device), B, 0)

            P1 = torch.zeros(*B, m, m, dtype=dtype, device=device)
            eye_k = torch.eye(k, dtype=dtype, device=device)
            P1[..., :k, :k] = iv_safe[..., None, None] * eye_k
            P1[..., u_off:, u_off:] = P1_u

        # Observation noise H
        obs_scale = None
        if self.obs_scale is None:
            H = torch.zeros(*B, 1, 1, dtype=dtype, device=device)
        else:
            obs_scale = _expand_batch(_to_tensor(self.obs_scale, dtype, device), B, 0)
            stable = stable & (obs_scale >= 0)
            H = (obs_scale ** 2)[..., None, None]

        # Deterministic observation mean d_t
        d_total = None
        if self._mean is not None:
            if self._mean_time_varying:
                d_total = _expand_batch(_to_tensor(self._mean, dtype, device), B, 1)
                if n_steps is not None and d_total.shape[-1] != n_steps:
                    raise ValueError(f"SARIMA mean has length {d_total.shape[-1]}, expected {n_steps}.")
            else:
                m_val = _expand_batch(_to_tensor(self._mean, dtype, device), B, 0)
                steps = 1 if n_steps is None else n_steps
                d_total = m_val.unsqueeze(-1).expand(*B, steps)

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
            "phi": phi,
            "Phi": Phi,
            "theta": theta,
            "Theta": Theta,
            "scale": scale,
            "obs_scale": obs_scale,
            "T_u_safe": T_u_safe,
            "R_u": R_u,
            "P1_u": P1_u,
        }

    def to_state_space(self, y=None):
        """Compile this SARIMA model into an equivalent :class:`StateSpace` instance."""
        if y is not None:
            y_3d, _ = self._normalize_y(y)
            N = y_3d.shape[-2]
            s = self._assemble(batch_extra=y_3d.shape[:-2], extra_tensors=(y_3d,), n_steps=N)
            steps = N
        else:
            s = self._assemble(n_steps=self.n_steps)
            steps = self.n_steps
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
        return self._run_kalman(y)[0]

    def _kalman_gradients(self, y):
        ll, s = self._run_kalman(y)
        g = {k: _tt(v, s["T"]) for k, v in _kalman.kalman_backward(s["cache"], s["k_mask"], s["k_T"]).items()}
        Tbar = g["T"]
        Hbar = g["H"]
        RQRbar = 0.5 * (g["RQR"] + _t(g["RQR"]))
        a1bar = g["a"]
        P1bar = g["P"]
        dbar = g["d"].movedim(0, -2)[..., 0]  # (*B, N)
        ok = s["ok"]

        k = self._n_diff
        u_off = self._u_offset
        period = self.period or 1

        T_u_safe = s["T_u_safe"]
        R_u = s["R_u"]
        P1_u = s["P1_u"]
        R = s["R"]
        Q = s["Q"]
        scale = s["scale"]

        # Stationary Lyapunov adjoint for P1_u = T_u P1_u T_u' + R_u Q R_u'
        P1_u_bar = P1bar[..., u_off:, u_off:]
        Lam = _solve_lyapunov(T_u_safe, P1_u_bar, transpose=True)
        Lam = 0.5 * (Lam + _t(Lam))

        # Adjoint for T_u
        T_u_bar = Tbar[..., u_off:, u_off:].clone()
        if k > 0:
            T_u_bar[..., 0, :] = T_u_bar[..., 0, :] + Tbar[..., 0, u_off:]
        T_u_bar = T_u_bar + 2.0 * Lam @ T_u_safe @ P1_u

        # Adjoint for Q (scale) and R_u (MA coefficients)
        Qbar = (_t(R) @ RQRbar @ R)[..., 0, 0] + (_t(R_u) @ Lam @ R_u)[..., 0, 0]
        Rbar_full = 2.0 * (RQRbar @ R @ Q)
        R_u_bar = Rbar_full[..., u_off:, :] + 2.0 * (Lam @ R_u @ Q)

        out = {}

        def add(param_name, node, value):
            if node is None:
                return
            mask = ok.reshape(ok.shape + (1,) * (value.ndim - ok.ndim))
            masked = torch.where(mask, value, torch.zeros_like(value))
            key = self.resolve_name(param_name, node)
            out[key] = out[key] + masked if key in out else masked

        if self._p_tot > 0:
            g_c = T_u_bar[..., : self._p_tot, 0]
            g_phi, g_Phi = _ar_polynomial_vjp(g_c, s["phi"], s["Phi"], period)
            if self.ar is not None:
                add("ar", self.ar, g_phi[..., 0] if self._ar_scalar else g_phi)
            if self.seasonal_ar is not None:
                add("seasonal_ar", self.seasonal_ar, g_Phi[..., 0] if self._sar_scalar else g_Phi)

        add("scale", self.scale, 2.0 * scale * Qbar)

        if self._q_tot > 0:
            g_e = R_u_bar[..., 1 : 1 + self._q_tot, 0]
            g_theta, g_Theta = _ma_polynomial_vjp(g_e, s["theta"], s["Theta"], period)
            if self.ma is not None:
                add("ma", self.ma, g_theta[..., 0] if self._ma_scalar else g_theta)
            if self.seasonal_ma is not None:
                add("seasonal_ma", self.seasonal_ma, g_Theta[..., 0] if self._sma_scalar else g_Theta)

        if self._mean is not None:
            add("mean", self._mean, dbar if self._mean_time_varying else dbar.sum(-1))

        if self._has_drift:
            add("drift", self.drift, a1bar[..., k])

        if self.obs_scale is not None:
            add("obs_scale", self.obs_scale, 2.0 * s["obs_scale"] * Hbar[..., 0, 0])

        if self.init_var is not None:
            add("init_var", self.init_var, _trace_last2(P1bar[..., :k, :k]))

        return out, g, ok, s

    def log_pdf_param_grads(self, y):
        return self._kalman_gradients(y)[0]

    def log_pdf_grad(self, y):
        y_orig = torch.as_tensor(y)
        _, g, ok, s = self._kalman_gradients(y_orig)
        grad = g["y"].movedim(0, -2)[..., 0]
        grad = torch.where(ok.unsqueeze(-1), grad, torch.zeros_like(grad))
        if s["had_obs_dim"]:
            grad = grad.unsqueeze(-1)
        return grad.sum_to_size(y_orig.shape) if grad.shape != y_orig.shape else grad

    # --------------------------------------------------------------- moments
    def mean(self):
        """Marginal mean of shape ``(*batch_shape, n_steps)``."""
        T_len = self._length()
        s = self._assemble(n_steps=T_len)
        B = s["B"]
        Tm, Z, a = s["T"], s["Z"], s["a1"]
        means = []
        for _ in range(T_len):
            means.append(_mv(Z, a)[..., 0])
            a = _mv(Tm, a)
        out = torch.stack(means, dim=-1)
        if s["d"] is not None:
            out = out + s["d"].expand(*B, T_len)
        return out

    def variance(self):
        """Marginal variance of shape ``(*batch_shape, n_steps)``."""
        T_len = self._length()
        s = self._assemble(n_steps=T_len)
        Tm, Z, RQR, H, P = s["T"], s["Z"], s["RQR"], s["H"], s["P1"]
        Tt, Zt = _t(Tm), _t(Z)
        variances = []
        for _ in range(T_len):
            v = (Z @ P @ Zt + H)[..., 0, 0]
            variances.append(v)
            P = Tm @ P @ Tt + RQR
            P = 0.5 * (P + _t(P))
        out = torch.stack(variances, dim=-1)
        return torch.where(s["stable"].unsqueeze(-1), out, torch.full_like(out, math.nan))

    # ------------------------------------ filtering, smoothing, forecasting
    def filter(self, y):
        """Run the Kalman filter on ``y`` of shape ``(..., N)`` or ``(..., N, 1)``."""
        ll, s = self._run_kalman(y)
        a_list, P_list, Finv_list, u_list = s["cache"][0], s["cache"][1], s["cache"][4], s["cache"][5]
        like = s["T"]
        mean = torch.stack([_tt(a, like) for a in a_list] + [s["a_end"]], dim=-2)
        cov = torch.stack([_tt(P, like) for P in P_list] + [s["P_end"]], dim=-3)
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
            raise ValueError("Sampling states requires valid/stationary SARIMA parameters.")
        ss = StateSpace(
            s["T"], s["Z"], s["Q"], observation_cov=s["H"], selection=s["R"],
            init_mean=s["a1"], init_cov=s["P1"],
            observation_offset=None if s["d"] is None else s["d"].unsqueeze(-1),
        )
        return ss.sample_states(s["y_dev"], n_samples=n_samples)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        """Simulate series of shape ``(n_samples, *batch_shape, n_steps)`` unconditionally."""
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        N = self._length()
        s = self._assemble(n_steps=N)
        if not bool(s["stable"].all()):
            raise ValueError("SARIMA sampling requires valid/stationary parameters.")
        ss = StateSpace(
            s["T"], s["Z"], s["Q"], observation_cov=s["H"], selection=s["R"],
            init_mean=s["a1"], init_cov=s["P1"],
            observation_offset=None if s["d"] is None else s["d"].unsqueeze(-1),
            n_steps=N,
        )
        return ss.sample(n_samples)[..., 0]

    def forecast(self, y, steps, n_samples=1, future_mean=None):
        """Draw future observations given ``y`` of shape ``(..., N)`` or ``(..., N, 1)``.

        Parameters
        ----------
        y : torch.Tensor
            Observed series (``nan`` entries allowed, including at the end).
        steps : int
            Forecast horizon.
        n_samples : int, default 1
            Number of simulated futures per batch element.
        future_mean : float or torch.Tensor, optional
            Future deterministic mean values of shape ``(..., steps)`` (or scalar).
            Required when ``mean`` is time-varying. When ``mean`` is scalar and
            ``future_mean`` is omitted, the same constant mean is used for the
            forecast period.

        Returns
        -------
        torch.Tensor
            Simulated futures of shape ``(n_samples, *batch_shape, steps)`` when ``y``
            has shape ``(..., N)``, or ``(n_samples, *batch_shape, steps, 1)`` when
            ``y`` has shape ``(..., N, 1)``.
        """
        if self._mean_time_varying and future_mean is None:
            raise ValueError("SARIMA has a time-varying mean: give future_mean for the forecast period.")
        if self._mean is None and future_mean is not None:
            raise ValueError("future_mean was given, but this SARIMA model has no mean.")

        _, s = self._run_kalman(y)
        if not bool(s["stable"].all()):
            raise ValueError("Forecasting requires valid/stationary SARIMA parameters.")
        B, dtype, device = s["B"], s["dtype"], s["device"]

        d_fut = None
        if future_mean is not None:
            fm = torch.as_tensor(future_mean, dtype=dtype, device=device)
            if fm.ndim == 0 or (fm.shape[-1] == 1 and steps != 1):
                fm_b = _expand_batch(fm.squeeze(-1) if fm.ndim > 0 else fm, B, 0)
                d_fut = fm_b.unsqueeze(-1).expand(*B, steps)
            else:
                if fm.shape[-1] != steps:
                    raise ValueError(f"future_mean has {fm.shape[-1]} steps, expected {steps}.")
                d_fut = _expand_batch(fm, B, 1)
        elif self._mean is not None:
            # Scalar mean automatically carries forward
            m_val = _expand_batch(_to_tensor(self._mean, dtype, device), B, 0)
            d_fut = m_val.unsqueeze(-1).expand(*B, steps)

        future_offset = None if d_fut is None else d_fut.unsqueeze(-1)
        ss = StateSpace(
            s["T"], s["Z"], s["Q"], observation_cov=s["H"], selection=s["R"],
            init_mean=s["a1"], init_cov=s["P1"],
            observation_offset=None if s["d"] is None else s["d"].unsqueeze(-1),
        )
        out = ss._simulate_states(s, n_samples, steps, s["a_end"], s["P_end"], future_offset, None)
        return out if s["had_obs_dim"] else out[..., 0]

    # ------------------------------------ explicit latent trajectory (filter)
    def latent(self, name, innovations, init=None, dims=None):
        r"""Build a deterministic latent trajectory driven by ``innovations``.

        Applies this SARIMA model's recursion deterministically to an arbitrary
        innovation sequence :math:`\varepsilon` of shape ``(..., T)`` (from any
        distribution such as :class:`~BayesianDLL.Distributions.StudentT`,
        :class:`~BayesianDLL.Distributions.Laplace`, or
        :class:`~BayesianDLL.Distributions.Normal`), returning a
        :class:`~BayesianDLL.DeterministicParameter` node with exact :math:`O(T)`
        reverse-mode gradients:

        .. math::

            \eta_t = \sigma \varepsilon_t, \qquad
            \phi(L)\,\Phi(L^s)\, u_t = \theta(L)\,\Theta(L^s)\, \eta_t, \qquad
            (1 - L)^d (1 - L^s)^D z_t = \delta + u_t, \qquad
            f_t = \mu_t + z_t.

        Use this for **non-Gaussian SARIMA / SARIMAX** models (heavy-tailed
        innovations or non-Gaussian observation likelihoods) in a non-centered
        parameterization.

        Parameters
        ----------
        name : str
            Name of the resulting deterministic node in the active model.
        innovations : Parameter or Data or torch.Tensor
            Input innovation sequence of shape ``(..., T)``.
        init : float or torch.Tensor or Parameter, optional
            Pre-sample integrated values :math:`(z_{-k}, \dots, z_{-1})` where
            :math:`k = d + s D` (scalar or shape ``(..., k)``; only valid when
            ``d > 0`` or ``D > 0``; defaults to zeros).
        dims : str or sequence of str, optional
            Optional named dimensions for the node.

        Returns
        -------
        DeterministicParameter
            Differentiable trajectory node of shape ``(..., T)``.
        """
        if self.obs_scale is not None:
            raise ValueError(
                "SARIMA.latent() creates a noise-free latent trajectory; omit obs_scale on SARIMA "
                "and add observation noise in the ObservedParameter likelihood instead."
            )
        from ._sarima_filter import _SARIMAFilter

        return _SARIMAFilter(
            name,
            innovations,
            ar=self.ar,
            ma=self.ma,
            d=self.d,
            seasonal_ar=self.seasonal_ar,
            seasonal_ma=self.seasonal_ma,
            D=self.D,
            period=self.period,
            scale=self.scale,
            mean=self._mean,
            mean_time_varying=self._mean_time_varying,
            drift=self.drift,
            init=init,
            dims=dims,
        )

    # ------------------------------------------ EllipticalSlice prior support
    def _ess_validation_error(self, param_name):
        if self._p_tot > 0 and not _is_model_node(self.ar) and not _is_model_node(self.seasonal_ar):
            s_tmp = self._assemble()
            if not bool(s_tmp["stable"].all()):
                return (
                    f"The elliptical slice sampler requires stationary SARIMA AR coefficients "
                    f"for '{param_name}'."
                )
        return None

    def _ess_prior_draw(self, shape, dtype, device, cache=None, cache_key=None):
        """Return ``(mu, nu)`` of shape ``shape`` with ``nu ~ N(0, Cov)`` for EllipticalSlice."""
        T_len = shape[-1]
        batch = shape[:-1]

        use_cache = cache is not None and not self.parameters and cache_key in cache
        if use_cache:
            mu, Tm, Z, R, Lp, Lq, Lh, B_eff = cache[cache_key]
        else:
            s = self._assemble(batch_extra=batch, n_steps=T_len)
            if not bool(s["stable"].all()):
                raise ValueError("SARIMA prior requires valid/stationary parameters.")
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
            for _ in range(T_len):
                means.append(_mv(Z, a)[..., 0])
                a = _mv(Tm, a)
            mu = torch.stack(means, dim=-1)
            if s["d"] is not None:
                mu = mu + s["d"].to(dtype=dtype, device=device).expand(*B_eff, T_len)
            Lp, Lq, Lh = _psd_sqrt(P1), _psd_sqrt(Q), _psd_sqrt(H)
            if cache is not None and not self.parameters:
                cache[cache_key] = (mu, Tm, Z, R, Lp, Lq, Lh, B_eff)

        m = Tm.shape[-1]
        r = Lq.shape[-1]
        alpha = _mv(Lp, torch.randn(*B_eff, m, dtype=dtype, device=device))
        RLq = R @ Lq
        ys = []
        for _ in range(T_len):
            y_t = _mv(Z, alpha)[..., 0] + Lh[..., 0, 0] * torch.randn(B_eff, dtype=dtype, device=device)
            ys.append(y_t)
            alpha = _mv(Tm, alpha) + _mv(RLq, torch.randn(*B_eff, r, dtype=dtype, device=device))
        return mu.reshape(shape), torch.stack(ys, dim=-1).reshape(shape)
