"""GARCH(p, q) conditional volatility distribution."""

from __future__ import annotations

import math

import numpy as np
import torch

from ..Distributions._distributions import Distribution, _float_dtype, _device, _standard_gamma
from ..Distributions._resolve import resolve
from ..Distributions._state_space import ContinuousReal
from ..Distributions._transforms import IdentityTransform

_LOG_2PI = math.log(2.0 * math.pi)
_LOG_PI = math.log(math.pi)


# ---------------------------------------------------------------------------
# NumPy / Torch recursion backends (CPU runs in NumPy for low loop overhead)
# ---------------------------------------------------------------------------
class _NumPyBackend:
    @staticmethod
    def zeros(shape, like):
        return np.zeros(shape, dtype=like.dtype)

    zeros_like = staticmethod(np.zeros_like)

    @staticmethod
    def stack(xs, axis=0):
        return np.stack(xs, axis=axis)

    @staticmethod
    def quiet():
        return np.errstate(all="ignore")


class _TorchBackend:
    @staticmethod
    def zeros(shape, like):
        return torch.zeros(shape, dtype=like.dtype, device=like.device)

    zeros_like = staticmethod(torch.zeros_like)

    @staticmethod
    def stack(xs, axis=0):
        return torch.stack(xs, dim=axis)

    @staticmethod
    def quiet():
        return torch.no_grad()


def _select_backend(tensors):
    if all(x.device.type == "cpu" for x in tensors):
        return [x.detach().numpy() for x in tensors], _NumPyBackend
    return [x.detach() for x in tensors], _TorchBackend


def _to_torch(x, like):
    return torch.as_tensor(x, dtype=like.dtype, device=like.device)


def _garch_forward_loop(xp, eps2, omega, alpha, beta, h_init):
    """Run ``h_t = omega + sum_i alpha_i e_{t-i} + sum_j beta_j h_{t-j}`` for ``t = 0..T-1``.

    ``eps2`` has shape ``(T, *B)``, ``omega`` & ``h_init`` have shape ``(*B,)``,
    ``alpha`` has shape ``(*B, q)``, ``beta`` has shape ``(*B, p)``.
    Returns ``h`` of shape ``(T, *B)``.
    """
    T = eps2.shape[0]
    q = alpha.shape[-1]
    p = beta.shape[-1]
    h_list = [None] * T
    with xp.quiet():
        for t in range(T):
            ht = omega
            for i in range(1, q + 1):
                e_lag = eps2[t - i] if t - i >= 0 else h_init
                ht = ht + alpha[..., i - 1] * e_lag
            for j in range(1, p + 1):
                h_lag = h_list[t - j] if t - j >= 0 else h_init
                ht = ht + beta[..., j - 1] * h_lag
            h_list[t] = ht
    return xp.stack(h_list, axis=0)


def _garch_backward_loop(xp, eps, eps2, h, dh_direct, deps_direct, alpha, beta, h_init):
    """Exact reverse-mode adjoint recursion through GARCH(p, q).

    Returns ``(g_omega_direct, g_alpha_direct, g_beta_direct, g_h_init, g_eps)``.
    """
    T = h.shape[0]
    q = alpha.shape[-1]
    p = beta.shape[-1]
    hbar = [None] * T
    with xp.quiet():
        for t in range(T - 1, -1, -1):
            val = dh_direct[t]
            for j in range(1, p + 1):
                if t + j < T:
                    val = val + beta[..., j - 1] * hbar[t + j]
            hbar[t] = val
        hbar_arr = xp.stack(hbar, axis=0)  # (T, *B)

        g_omega = hbar_arr.sum(axis=0)

        g_alpha_list = []
        g_h_init = xp.zeros_like(h_init)
        for i in range(1, q + 1):
            k = min(i, T)
            head_sum = hbar_arr[:k].sum(axis=0)
            gi = head_sum * h_init
            if i < T:
                gi = gi + (hbar_arr[i:] * eps2[: T - i]).sum(axis=0)
            g_alpha_list.append(gi)
            g_h_init = g_h_init + alpha[..., i - 1] * head_sum
        g_alpha = xp.stack(g_alpha_list, axis=-1) if q > 0 else xp.zeros((*h_init.shape, 0), h_init)

        g_beta_list = []
        for j in range(1, p + 1):
            k = min(j, T)
            head_sum = hbar_arr[:k].sum(axis=0)
            gj = head_sum * h_init
            if j < T:
                gj = gj + (hbar_arr[j:] * h[: T - j]).sum(axis=0)
            g_beta_list.append(gj)
            g_h_init = g_h_init + beta[..., j - 1] * head_sum
        g_beta = xp.stack(g_beta_list, axis=-1) if p > 0 else xp.zeros((*h_init.shape, 0), h_init)

        g_eps_indirect = xp.zeros_like(eps)
        for i in range(1, q + 1):
            if i < T:
                g_eps_indirect[: T - i] = g_eps_indirect[: T - i] + alpha[..., i - 1] * hbar_arr[i:]
        g_eps = deps_direct + 2.0 * eps * g_eps_indirect

    return g_omega, g_alpha, g_beta, g_h_init, g_eps


_last_garch_forward = None


def _run_garch_forward(eps2, omega, alpha, beta, h_init):
    """Cached forward variance recursion ``(T, *B)``."""
    global _last_garch_forward
    inputs = (eps2, omega, alpha, beta, h_init)
    if _last_garch_forward is not None and all(
        x.shape == c.shape and x.dtype == c.dtype and x.device == c.device and torch.equal(x, c)
        for x, c in zip(inputs, _last_garch_forward[0])
    ):
        return _last_garch_forward[1]
    arrays, xp = _select_backend(inputs)
    h = _to_torch(_garch_forward_loop(xp, *arrays), omega)
    _last_garch_forward = (tuple(x.detach().clone() for x in inputs), h)
    return h


# ---------------------------------------------------------------------------
# Helpers for parameter resolution
# ---------------------------------------------------------------------------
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
    return _float_dtype(*typed), _device(*typed)


# ---------------------------------------------------------------------------
# GARCH Distribution
# ---------------------------------------------------------------------------
class GARCH(Distribution):
    r"""GARCH(:math:`p, q`) conditional volatility distribution over a univariate series.

    Models :math:`y_1, \dots, y_T` with conditional mean :math:`\mu_t` and
    conditional variance :math:`\sigma_t^2`:

    .. math::

        \varepsilon_t = y_t - \mu_t, \qquad
        \sigma_t^2 = \omega + \sum_{i=1}^q \alpha_i \varepsilon_{t-i}^2
                            + \sum_{j=1}^p \beta_j \sigma_{t-j}^2

    with Gaussian (``dist="normal"``) or unit-variance Student-:math:`t`
    innovations (``dist="student_t"``, :math:`\nu > 2`, scale
    :math:`\sigma_t \sqrt{(\nu - 2)/\nu}`).

    When ``init_var=None`` (default), pre-sample squared residuals and variances
    start at the stationary variance
    :math:`\omega / (1 - \sum_i \alpha_i - \sum_j \beta_j)`, requiring
    :math:`\sum \alpha + \sum \beta < 1` (otherwise log density is ``-inf``).
    Pass ``init_var`` explicitly to condition on a given initial variance.

    Parameters
    ----------
    omega : float or torch.Tensor or Parameter
        Variance intercept :math:`\omega > 0`.
    alpha : float or torch.Tensor or Parameter
        ARCH weights :math:`\alpha_1, \dots, \alpha_q \ge 0` (scalar or ``(..., q)``).
    beta : float or torch.Tensor or Parameter
        GARCH weights :math:`\beta_1, \dots, \beta_p \ge 0` (scalar or ``(..., p)``).
    mu : float or torch.Tensor or Parameter, default 0.0
        Conditional mean (scalar or ``(..., T)``).
    dist : {"normal", "student_t"}, default "normal"
        Conditional innovation distribution.
    df : float or torch.Tensor or Parameter, optional
        Student-:math:`t` degrees of freedom :math:`\nu > 2` (required for ``"student_t"``).
    init_var : float or torch.Tensor or Parameter, optional
        Initial conditional variance :math:`\sigma_0^2 > 0` (``None`` for stationary).
    n_steps : int, optional
        Series length, required for unconditional :meth:`sample` or using
        ``GARCH`` as a latent prior.
    """

    _batchable = True

    def __init__(self, omega, alpha, beta, mu=0.0, dist="normal", df=None, init_var=None, n_steps=None):
        if dist not in ("normal", "student_t"):
            raise ValueError("dist must be 'normal' or 'student_t'.")
        if dist == "student_t" and df is None:
            raise ValueError("df (> 2) is required when dist='student_t'.")
        if dist == "normal" and df is not None:
            raise ValueError("df is only valid when dist='student_t'.")
        super().__init__(IdentityTransform(), ContinuousReal(), ContinuousReal())

        self.omega = omega
        self.alpha = alpha
        self.beta = beta
        self.mu = mu
        self.dist = dist
        self.df = df
        self.init_var = init_var
        self.n_steps = None if n_steps is None else int(n_steps)

        self._alpha_scalar = _param_ndim(alpha) == 0
        self._beta_scalar = _param_ndim(beta) == 0
        self._q = 1 if self._alpha_scalar else int(resolve(alpha).shape[-1])
        self._p = 1 if self._beta_scalar else int(resolve(beta).shape[-1])

        # Determine whether mu is scalar or time-varying (..., T).
        other_shapes = [tuple(resolve(omega).shape)]
        other_shapes.append(_batch_of(resolve(alpha), 0 if self._alpha_scalar else 1))
        other_shapes.append(_batch_of(resolve(beta), 0 if self._beta_scalar else 1))
        if df is not None:
            other_shapes.append(tuple(resolve(df).shape))
        if init_var is not None:
            other_shapes.append(tuple(resolve(init_var).shape))
        other_batch = torch.broadcast_shapes(*other_shapes)
        mu_shape = tuple(resolve(mu).shape)
        if len(mu_shape) == 0 or mu_shape[-1] == 1:
            self._mu_time_varying = False
        elif len(other_batch) > 0 and mu_shape == other_batch:
            self._mu_time_varying = False
        elif self.n_steps is not None and mu_shape[-1] == self.n_steps:
            self._mu_time_varying = True
        elif len(other_batch) == 0 or len(mu_shape) > len(other_batch):
            self._mu_time_varying = True
        else:
            self._mu_time_varying = False

        self._param_event_ndims = {
            "omega": 0,
            "alpha": 0 if self._alpha_scalar else 1,
            "beta": 0 if self._beta_scalar else 1,
            "mu": 1 if self._mu_time_varying else 0,
            "df": 0,
            "init_var": 0,
        }

        for param in (omega, alpha, beta, mu, df, init_var):
            if param is not None:
                self.add_dependency(param)

    # ------------------------------------------------------------------ shapes
    @property
    def p(self):
        return self._p

    @property
    def q(self):
        return self._q

    @property
    def event_shape(self):
        return () if self.n_steps is None else (self.n_steps,)

    @property
    def batch_shape(self):
        shapes = []
        for name in ("omega", "alpha", "beta", "mu", "df", "init_var"):
            node = getattr(self, name)
            if node is not None:
                shapes.append(_batch_of(resolve(node), self._param_event_ndims[name]))
        return torch.broadcast_shapes(*shapes)

    def _length(self):
        if self.n_steps is None:
            raise ValueError("GARCH: give the series length n_steps to sample or to use it as a latent parameter.")
        return self.n_steps

    # ------------------------------------------------------------- preparation
    def _resolve_params(self, batch_extra=(), extra_tensors=(), T=None):
        nodes = (self.omega, self.alpha, self.beta, self.mu, self.df, self.init_var)
        dtype, device = _common_dtype_device(nodes, extra_tensors=extra_tensors)

        shapes = [tuple(batch_extra)]
        for name in ("omega", "alpha", "beta", "mu", "df", "init_var"):
            node = getattr(self, name)
            if node is not None:
                shapes.append(_batch_of(resolve(node), self._param_event_ndims[name]))
        B = torch.broadcast_shapes(*shapes)

        to_t = lambda v: resolve(v).to(dtype=dtype, device=device)
        omega = _expand_batch(to_t(self.omega), B, 0)
        if self._alpha_scalar:
            alpha = _expand_batch(to_t(self.alpha), B, 0)[..., None]
        else:
            alpha = _expand_batch(to_t(self.alpha), B, 1)
        if self._beta_scalar:
            beta = _expand_batch(to_t(self.beta), B, 0)[..., None]
        else:
            beta = _expand_batch(to_t(self.beta), B, 1)

        if self._mu_time_varying:
            mu = _expand_batch(to_t(self.mu), B, 1)
            if T is not None and mu.shape[-1] not in (1, T):
                raise ValueError(f"Time-varying mu has length {mu.shape[-1]}, expected {T}.")
        else:
            mu = _expand_batch(to_t(self.mu), B, 0)[..., None]

        df = _expand_batch(to_t(self.df), B, 0) if self.df is not None else None
        init_var = _expand_batch(to_t(self.init_var), B, 0) if self.init_var is not None else None

        return {
            "omega": omega,
            "alpha": alpha,
            "beta": beta,
            "mu": mu,
            "df": df,
            "init_var": init_var,
            "B": B,
            "dtype": dtype,
            "device": device,
        }

    def _evaluate(self, y, allow_sample_var_fallback=False):
        y = torch.as_tensor(y)
        if y.ndim < 1:
            raise ValueError(f"GARCH expects a series of shape (..., T); got {tuple(y.shape)}.")
        T = y.shape[-1]
        if T < 1:
            raise ValueError("GARCH requires a series of length at least 1.")

        p = self._resolve_params(batch_extra=y.shape[:-1], extra_tensors=(y,), T=T)
        B, dtype, device = p["B"], p["dtype"], p["device"]
        omega, alpha, beta, mu, df, init_var = p["omega"], p["alpha"], p["beta"], p["mu"], p["df"], p["init_var"]

        y_t = y.to(dtype=dtype, device=device)
        y_exp = y_t.expand(*B, T)
        eps = y_exp - mu  # (*B, T)
        eps2 = eps ** 2

        ok = (omega > 0) & (alpha >= 0).all(-1) & (beta >= 0).all(-1)
        if df is not None:
            ok = ok & (df > 2.0)

        persistence = alpha.sum(-1) + beta.sum(-1)
        if init_var is not None:
            ok = ok & (init_var > 0)
            h_init = torch.where(init_var > 0, init_var, torch.ones_like(omega))
            used_uncond = False
            denom = None
        else:
            stationary = persistence < 1.0 - 1e-9
            if allow_sample_var_fallback:
                denom = torch.where(stationary, 1.0 - persistence, torch.ones_like(omega))
                sample_var = eps2.mean(-1).clamp(min=1e-12)
                h_init = torch.where(stationary, omega / denom, sample_var)
                h_init = torch.where(omega > 0, h_init, sample_var)
                used_uncond = False
            else:
                ok = ok & stationary
                denom = torch.where(stationary, 1.0 - persistence, torch.ones_like(omega))
                h_init = torch.where(ok, omega / denom, torch.ones_like(omega))
                used_uncond = True

        omega_safe = torch.where(ok, omega, torch.ones_like(omega))
        alpha_safe = torch.where(ok[..., None], alpha, torch.zeros_like(alpha))
        beta_safe = torch.where(ok[..., None], beta, torch.zeros_like(beta))
        h_init_safe = torch.where(ok, h_init, torch.ones_like(h_init))

        eps2_tm = eps2.movedim(-1, 0)  # (T, *B)
        h_tm = _run_garch_forward(eps2_tm, omega_safe, alpha_safe, beta_safe, h_init_safe)
        ok = ok & (h_tm > 0).all(0) & torch.isfinite(h_tm).all(0)
        h_safe = torch.where(h_tm > 0, h_tm, torch.ones_like(h_tm))

        if self.dist == "normal":
            ll = -0.5 * (T * _LOG_2PI + torch.log(h_safe).sum(0) + (eps2_tm / h_safe).sum(0))
        else:
            df_safe = torch.where(df > 2.0, df, torch.full_like(df, 3.0))
            nu_m2 = df_safe - 2.0  # (*B,)
            const_t = (
                torch.lgamma(0.5 * (df_safe + 1.0))
                - torch.lgamma(0.5 * df_safe)
                - 0.5 * (_LOG_PI + torch.log(nu_m2))
            )
            ratio = eps2_tm / (nu_m2[None] * h_safe)
            ll = T * const_t - 0.5 * torch.log(h_safe).sum(0) - 0.5 * (df_safe + 1.0) * torch.log1p(ratio).sum(0)

        ok = ok & torch.isfinite(ll)
        ll = torch.where(ok, ll, torch.full_like(ll, -math.inf))

        p.update(
            T=T,
            eps=eps,
            eps2=eps2,
            eps_tm=eps.movedim(-1, 0),
            eps2_tm=eps2_tm,
            h_tm=h_safe,
            h=h_safe.movedim(0, -1),
            h_init=h_init_safe,
            omega_safe=omega_safe,
            alpha_safe=alpha_safe,
            beta_safe=beta_safe,
            used_uncond=used_uncond,
            denom=denom,
            ok=ok,
            ll=ll,
        )
        return p

    # ---------------------------------------------------------------- density
    def log_pdf(self, y):
        return self._evaluate(y)["ll"]

    def _gradients(self, y):
        s = self._evaluate(y)
        eps_tm, eps2_tm, h_tm = s["eps_tm"], s["eps2_tm"], s["h_tm"]
        omega, alpha, beta, h_init = s["omega_safe"], s["alpha_safe"], s["beta_safe"], s["h_init"]
        ok = s["ok"]

        if self.dist == "normal":
            deps_direct = -eps_tm / h_tm
            dh_direct = 0.5 * (eps2_tm - h_tm) / (h_tm ** 2)
            g_df = None
        else:
            df = s["df"]
            df_safe = torch.where(df > 2.0, df, torch.full_like(df, 3.0))
            nu_m2 = df_safe - 2.0
            D = nu_m2[None] * h_tm + eps2_tm
            deps_direct = -(df_safe + 1.0)[None] * eps_tm / D
            dh_direct = (df_safe[None] * eps2_tm - nu_m2[None] * h_tm) / (2.0 * h_tm * D)
            ratio = eps2_tm / (nu_m2[None] * h_tm)
            g_df_const = (
                0.5 * torch.digamma(0.5 * (df_safe + 1.0))
                - 0.5 * torch.digamma(0.5 * df_safe)
                - 0.5 / nu_m2
            )
            g_df = (
                s["T"] * g_df_const
                - 0.5 * torch.log1p(ratio).sum(0)
                + 0.5 * (df_safe + 1.0) * (eps2_tm / (nu_m2[None] * D)).sum(0)
            )

        arrays, xp = _select_backend((eps_tm, eps2_tm, h_tm, dh_direct, deps_direct, alpha, beta, h_init))
        g_omega_np, g_alpha_np, g_beta_np, g_h_init_np, g_eps_np = _garch_backward_loop(xp, *arrays)

        like = omega
        g_omega = _to_torch(g_omega_np, like)
        g_alpha = _to_torch(g_alpha_np, like)
        g_beta = _to_torch(g_beta_np, like)
        g_h_init = _to_torch(g_h_init_np, like)
        g_eps = _to_torch(g_eps_np, like).movedim(0, -1)  # (*B, T)

        if s["used_uncond"]:
            denom = s["denom"]
            g_omega = g_omega + g_h_init / denom
            extra_ab = (omega / (denom ** 2)) * g_h_init
            g_alpha = g_alpha + extra_ab[..., None]
            g_beta = g_beta + extra_ab[..., None]

        if self._alpha_scalar:
            g_alpha = g_alpha[..., 0]
        if self._beta_scalar:
            g_beta = g_beta[..., 0]

        if self._mu_time_varying:
            g_mu = -g_eps
        else:
            g_mu = -g_eps.sum(-1)

        def mask_zero(val):
            m = ok.reshape(ok.shape + (1,) * (val.ndim - ok.ndim))
            return torch.where(m, val, torch.zeros_like(val))

        out = {}

        def add(name, node, value):
            if node is None:
                return
            masked = mask_zero(value)
            key = self.resolve_name(name, node)
            out[key] = out[key] + masked if key in out else masked

        add("omega", self.omega, g_omega)
        add("alpha", self.alpha, g_alpha)
        add("beta", self.beta, g_beta)
        add("mu", self.mu, g_mu)
        if self.df is not None:
            add("df", self.df, g_df)
        if self.init_var is not None:
            add("init_var", self.init_var, g_h_init)

        return out, mask_zero(g_eps)

    def log_pdf_param_grads(self, y):
        return self._gradients(y)[0]

    def log_pdf_grad(self, y):
        y_t = torch.as_tensor(y)
        _, g_y = self._gradients(y_t)
        return g_y.sum_to_size(y_t.shape) if g_y.shape != y_t.shape else g_y

    # ------------------------------------------------------- companion methods
    def volatility(self, y):
        """Compute conditional variance, volatility (std), and standardized residuals for ``y``.

        Returns
        -------
        dict
            ``{"variance": (*B, T), "std": (*B, T), "standardized_residuals": (*B, T)}``.
        """
        s = self._evaluate(y, allow_sample_var_fallback=True)
        h = s["h"]
        std = torch.sqrt(h)
        return {
            "variance": h,
            "std": std,
            "standardized_residuals": s["eps"] / std,
        }

    def _draw_unit_innovations(self, shape, df, dtype, device):
        z = torch.randn(shape, dtype=dtype, device=device)
        if self.dist == "normal":
            return z
        # Standardized Student-t with unit variance: t_nu * sqrt((nu - 2) / nu)
        df_exp = df.expand(shape)
        chi2 = 2.0 * _standard_gamma(0.5 * df_exp)
        scale = torch.sqrt((df_exp - 2.0) / chi2)
        return z * scale

    def _simulate_paths(self, n_samples, steps, omega, alpha, beta, mu_steps, df, e2_hist, h_hist):
        """Simulate ``steps`` future observations and variances.

        ``e2_hist`` has ``q`` entries (oldest to newest, shape ``(*B,)``),
        ``h_hist`` has ``p`` entries (oldest to newest, shape ``(*B,)``).
        """
        B = omega.shape
        dtype, device = omega.dtype, omega.device
        if steps == 0:
            empty = torch.empty(n_samples, *B, 0, dtype=dtype, device=device)
            return empty, empty, empty

        q, p = self._q, self._p
        e2_buf = [e.unsqueeze(0).expand(n_samples, *B) for e in e2_hist]
        h_buf = [h.unsqueeze(0).expand(n_samples, *B) for h in h_hist]

        omega_s = omega.unsqueeze(0)
        alpha_s = alpha.unsqueeze(0)
        beta_s = beta.unsqueeze(0)
        df_s = None if df is None else df.unsqueeze(0)

        ys, hs = [], []
        for t in range(steps):
            ht = omega_s
            for i in range(1, q + 1):
                ht = ht + alpha_s[..., i - 1] * e2_buf[-i]
            for j in range(1, p + 1):
                ht = ht + beta_s[..., j - 1] * h_buf[-j]
            ht = ht.clamp(min=torch.finfo(dtype).tiny)
            z = self._draw_unit_innovations((n_samples, *B), df_s, dtype, device)
            eps_t = torch.sqrt(ht) * z
            mu_t = mu_steps[..., t] if mu_steps.shape[-1] == steps else mu_steps[..., 0]
            yt = mu_t.unsqueeze(0) + eps_t
            ys.append(yt)
            hs.append(ht)
            if q > 0:
                e2_buf.append(eps_t ** 2)
                if len(e2_buf) > q:
                    e2_buf.pop(0)
            if p > 0:
                h_buf.append(ht)
                if len(h_buf) > p:
                    h_buf.pop(0)

        y_out = torch.stack(ys, dim=-1)
        h_out = torch.stack(hs, dim=-1)
        return y_out, h_out, torch.sqrt(h_out)

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        """Simulate series of shape ``(n_samples, *batch_shape, n_steps)`` from the GARCH process."""
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        N = self._length()
        p = self._resolve_params(T=N)
        omega, alpha, beta, mu, df, init_var = p["omega"], p["alpha"], p["beta"], p["mu"], p["df"], p["init_var"]

        if not bool(((omega > 0) & (alpha >= 0).all(-1) & (beta >= 0).all(-1)).all()):
            raise ValueError("GARCH sampling requires omega > 0, alpha >= 0, beta >= 0.")
        if df is not None and not bool((df > 2.0).all()):
            raise ValueError("GARCH Student-t sampling requires df > 2.")

        if init_var is not None:
            if not bool((init_var > 0).all()):
                raise ValueError("GARCH sampling requires init_var > 0.")
            h_init = init_var
        else:
            persistence = alpha.sum(-1) + beta.sum(-1)
            if not bool((persistence < 1.0 - 1e-9).all()):
                raise ValueError("GARCH sampling without init_var requires stationarity (sum(alpha) + sum(beta) < 1).")
            h_init = omega / (1.0 - persistence)

        e2_hist = [h_init] * self._q
        h_hist = [h_init] * self._p
        y_out, _, _ = self._simulate_paths(n_samples, N, omega, alpha, beta, mu, df, e2_hist, h_hist)
        return y_out

    def forecast(self, y, steps, n_samples=1, future_mu=None):
        """Simulate future observations and conditional volatility paths given ``y``.

        Parameters
        ----------
        y : torch.Tensor
            Observed series of shape ``(..., T)``.
        steps : int
            Forecast horizon.
        n_samples : int, default 1
            Number of simulated futures per batch element.
        future_mu : float or torch.Tensor, optional
            Conditional mean for the forecast period, scalar or shape ``(..., steps)``
            (required when the model has a time-varying ``mu``).

        Returns
        -------
        dict
            ``{"observations": (n_samples, *B, steps), "variance": (n_samples, *B, steps),
            "std": (n_samples, *B, steps)}``.
        """
        if self._mu_time_varying and future_mu is None:
            raise ValueError("The model has a time-varying mu: give future_mu for the forecast period.")

        s = self._evaluate(y, allow_sample_var_fallback=True)
        B, dtype, device = s["B"], s["dtype"], s["device"]
        omega, alpha, beta, df = s["omega"], s["alpha"], s["beta"], s["df"]

        if not bool(((omega > 0) & (alpha >= 0).all(-1) & (beta >= 0).all(-1)).all()):
            raise ValueError("GARCH forecast requires omega > 0, alpha >= 0, beta >= 0.")
        if df is not None and not bool((df > 2.0).all()):
            raise ValueError("GARCH Student-t forecast requires df > 2.")

        if future_mu is not None:
            fmu = torch.as_tensor(future_mu, dtype=dtype, device=device)
            if fmu.ndim == 0 or fmu.shape[-1] == 1:
                mu_steps = fmu.expand(*B, 1) if fmu.ndim > 0 else fmu.reshape(*([1] * len(B)), 1).expand(*B, 1)
            else:
                if fmu.shape[-1] != steps:
                    raise ValueError(f"future_mu has length {fmu.shape[-1]}, expected {steps}.")
                mu_steps = _expand_batch(fmu, B, 1)
        else:
            mu_steps = s["mu"]  # (*B, 1)

        T = s["T"]
        h_init = s["h_init"]
        e2_hist = [s["eps2"][..., T - i] if T - i >= 0 else h_init for i in range(self._q, 0, -1)]
        h_hist = [s["h"][..., T - j] if T - j >= 0 else h_init for j in range(self._p, 0, -1)]

        y_out, h_out, std_out = self._simulate_paths(
            n_samples, steps, omega, alpha, beta, mu_steps, df, e2_hist, h_hist
        )
        return {"observations": y_out, "variance": h_out, "std": std_out}
