"""Vector autoregressive (VAR) distribution with exact stationary likelihood and adjoint gradients."""
import math
import torch

from ..Distributions._distributions import Distribution, _as_float
from ..Distributions._resolve import resolve
from ..Distributions._state_space import ContinuousReal
from ..Distributions._transforms import IdentityTransform
from ._kalman import _t
from ._lyapunov import _solve_lyapunov
from ._statespace import spectral_radius

_LOG_2PI = math.log(2 * math.pi)


def _var_companion(A):
    """Companion matrix ``(..., pk, pk)`` for lag matrices ``A`` of shape ``(..., p, k, k)``."""
    p, k = A.shape[-3], A.shape[-1]
    pk = p * k
    F = A.new_zeros(*A.shape[:-3], pk, pk)
    F[..., :k, :] = A.transpose(-3, -2).reshape(*A.shape[:-3], k, pk)
    if p > 1:
        idx = torch.arange((p - 1) * k, device=A.device)
        F[..., k + idx, idx] = 1
    return F


def _is_var_stationary(A, tol=1e-9):
    """Whether all eigenvalues of the VAR companion matrix lie strictly inside the unit circle."""
    return spectral_radius(_var_companion(A)) < 1 - tol


def _stationary_var_cov(A, Sigma):
    """Stationary covariance ``Gam`` ``(..., pk, pk)`` and stability mask for zero-mean VAR(p)."""
    p, k = A.shape[-3], A.shape[-1]
    pk = p * k
    F = _var_companion(A)
    ok = spectral_radius(F) < 1 - 1e-9
    F_safe = torch.where(ok[..., None, None], F, torch.zeros_like(F))
    Q_F = Sigma.new_zeros(*Sigma.shape[:-2], pk, pk)
    Q_F[..., :k, :k] = Sigma
    Gam = _solve_lyapunov(F_safe, Q_F)
    Gam = 0.5 * (Gam + _t(Gam))
    return F_safe, Gam, ok


def _is_var_mean_time_varying(mean, other_batch, n_steps, k):
    """Determine whether ``mean`` is time-varying ``(..., N, k)`` or constant ``(..., k)``."""
    shape = tuple(resolve(mean).shape)
    if len(shape) < 1 or shape[-1] != k:
        raise ValueError(f"VAR mean must have shape (..., {k}) or (..., N, {k}); got {shape}.")
    if len(shape) == 1:
        return False
    if len(other_batch) > 0 and shape[:-1] == other_batch:
        return False
    if n_steps is not None and shape[-2] == n_steps:
        return True
    if not any(d != 1 for d in other_batch):
        return True
    return len(shape) - 1 > len(other_batch)


class VAR(Distribution):
    r"""Vector autoregressive process VAR(:math:`p`) over a :math:`k`-dimensional series :math:`y_1, \dots, y_N`.

    .. math::

        y_t - \mu_t = \sum_{\ell=1}^p A_\ell (y_{t-\ell} - \mu_{t-\ell}) + \varepsilon_t,
        \qquad \varepsilon_t \sim \mathcal{N}(0, \Sigma)

    The value of the distribution has shape ``(..., N, k)`` (time on axis ``-2``, variables on axis ``-1``).
    The optional deterministic ``mean`` :math:`\mu_t` may be constant (shape ``(..., k)``) or
    time-varying (shape ``(..., N, k)``, for example ``X @ B`` for VARX).

    Initial-state behaviour follows :class:`StateSpace` and :class:`GARCH`:

    * **Stationary (default, ``init_cov=None``, ``conditional=False``):** exact joint Gaussian density
      where :math:`(y_p - \mu_p, \dots, y_1 - \mu_1) \sim \mathcal{N}(0, \Gamma)` with :math:`\Gamma`
      solving the discrete Lyapunov equation of the :math:`pk \times pk` companion matrix. Requires
      stability (all eigenvalues strictly inside the unit circle; returns ``-inf`` otherwise).
    * **Given Gaussian initial state (``init_cov`` provided):** exact joint density where
      :math:`(y_p - \mu_p, \dots, y_1 - \mu_1) \sim \mathcal{N}(a_0, P_0)` with user-supplied
      ``init_cov`` (and optional ``init_mean``, defaulting to zero). Requires no stationarity.
    * **Conditional (``conditional=True``):** conditional density of :math:`y_{p+1}, \dots, y_N`
      given the first :math:`p` observations :math:`y_1, \dots, y_p`. Requires no stationarity.

    ``coefficients`` has shape ``(..., p, k, k)`` containing the lag matrices :math:`A_1, \dots, A_p` in order
    (for batched VAR(1) tensors use shape ``(..., 1, k, k)``); a 2-D matrix or ``Parameter`` of shape ``(k, k)``
    is also accepted as shorthand for VAR(1).

    Parameters
    ----------
    coefficients : torch.Tensor or Parameter
        Lag transition matrices :math:`A_1, \dots, A_p` of shape ``(..., p, k, k)``, or ``(k, k)`` for VAR(1).
    noise_cov : torch.Tensor or Parameter
        Innovation covariance :math:`\Sigma` of shape ``(..., k, k)`` (symmetric positive definite).
    mean : torch.Tensor or Parameter, optional
        Deterministic mean :math:`\mu_t` of shape ``(..., k)`` (constant) or ``(..., N, k)`` (time-varying).
    init_mean : torch.Tensor or Parameter, optional
        Initial stacked demeaned state mean :math:`a_0` of shape ``(..., p * k)`` (requires ``init_cov``).
    init_cov : torch.Tensor or Parameter, optional
        Initial stacked demeaned state covariance :math:`P_0` of shape ``(..., p * k, p * k)``
        (``None`` for exact stationary covariance).
    conditional : bool, default False
        If ``True``, evaluate the conditional likelihood given the first ``p`` observations.
    n_steps : int, optional
        Series length :math:`N`. Needed for sampling, :meth:`mean`, :meth:`variance`, or using ``VAR`` as a latent prior.
    """

    _PARAMS = ("coefficients", "noise_cov", "_mean", "init_mean", "init_cov")

    def __init__(
        self,
        coefficients,
        noise_cov,
        mean=None,
        init_mean=None,
        init_cov=None,
        conditional=False,
        n_steps=None,
    ):
        conditional = bool(conditional)
        if conditional and (init_mean is not None or init_cov is not None):
            raise ValueError("init_mean and init_cov cannot be used when conditional=True.")
        if init_mean is not None and init_cov is None:
            raise ValueError("init_mean requires init_cov.")
        super().__init__(IdentityTransform(), ContinuousReal(), ContinuousReal())

        c_val = resolve(coefficients)
        if c_val.ndim < 2 or c_val.shape[-2] != c_val.shape[-1]:
            raise ValueError(f"coefficients must have shape (..., p, k, k) or (k, k); got {tuple(c_val.shape)}.")
        self._coeff_event_ndim = 2 if c_val.ndim == 2 else 3
        k = c_val.shape[-1]
        p = 1 if self._coeff_event_ndim == 2 else c_val.shape[-3]
        if p < 1 or k < 1:
            raise ValueError(f"VAR order p and dimension k must be >= 1; got p={p}, k={k}.")

        cov_val = resolve(noise_cov)
        if cov_val.ndim < 2 or cov_val.shape[-2:] != (k, k):
            raise ValueError(f"noise_cov must have shape (..., {k}, {k}); got {tuple(cov_val.shape)}.")
        if init_mean is not None:
            m_val = resolve(init_mean)
            if m_val.ndim < 1 or m_val.shape[-1] != p * k:
                raise ValueError(f"init_mean must have shape (..., {p * k}); got {tuple(m_val.shape)}.")
        if init_cov is not None:
            p_val = resolve(init_cov)
            if p_val.ndim < 2 or p_val.shape[-2:] != (p * k, p * k):
                raise ValueError(f"init_cov must have shape (..., {p * k}, {p * k}); got {tuple(p_val.shape)}.")

        self.n_steps = None if n_steps is None else int(n_steps)
        other_shapes = [
            tuple(c_val.shape[: c_val.ndim - self._coeff_event_ndim]),
            tuple(cov_val.shape[: cov_val.ndim - 2]),
        ]
        if init_mean is not None:
            im = resolve(init_mean)
            other_shapes.append(tuple(im.shape[: im.ndim - 1]))
        if init_cov is not None:
            ic = resolve(init_cov)
            other_shapes.append(tuple(ic.shape[: ic.ndim - 2]))
        other_batch = torch.broadcast_shapes(*other_shapes)
        self._mean_time_varying = (
            False if mean is None else _is_var_mean_time_varying(mean, other_batch, self.n_steps, k)
        )

        self._param_event_ndims = {
            "coefficients": self._coeff_event_ndim,
            "noise_cov": 2,
            "_mean": 2 if self._mean_time_varying else 1,
            "init_mean": 1,
            "init_cov": 2,
        }
        self.coefficients = coefficients
        self.noise_cov = noise_cov
        self._mean = mean
        self.init_mean = init_mean
        self.init_cov = init_cov
        self.conditional = conditional
        for node in (coefficients, noise_cov, mean, init_mean, init_cov):
            if node is not None:
                self.add_dependency(node)

    # ------------------------------------------------------------ shapes
    @property
    def order(self):
        return 1 if self._coeff_event_ndim == 2 else resolve(self.coefficients).shape[-3]

    @property
    def n_dims(self):
        return resolve(self.noise_cov).shape[-1]

    @property
    def n_obs_dims(self):
        return self.n_dims

    @property
    def event_shape(self):
        return () if self.n_steps is None else (self.n_steps, self.n_dims)

    @property
    def batch_shape(self):
        shapes = []
        for name in self._PARAMS:
            node = getattr(self, name)
            if node is not None:
                shape = resolve(node).shape
                shapes.append(tuple(shape[: len(shape) - self._param_event_ndims[name]]))
        return torch.broadcast_shapes(*shapes)

    def _length(self):
        if self.n_steps is None:
            raise ValueError(f"{type(self).__name__}: give the series length n_steps to sample or to use it as a latent parameter.")
        return self.n_steps

    def _normalize_A(self, A):
        return A.unsqueeze(-3) if self._coeff_event_ndim == 2 else A

    def _values(self):
        present = [n for n in self._PARAMS if getattr(self, n) is not None]
        tensors = _as_float(*[getattr(self, n) for n in present]) if len(present) > 1 else [_as_float(getattr(self, present[0]))]
        return dict(zip(present, tensors))

    # ------------------------------------------------------------ density & adjoints
    def _evaluate(self, y, need_grads):
        values = self._values()
        A = self._normalize_A(values["coefficients"])
        Sigma = values["noise_cov"]
        mu = values.get("_mean")
        a0 = values.get("init_mean")
        P0 = values.get("init_cov")
        p, k = A.shape[-3], A.shape[-1]

        y = torch.as_tensor(y)
        if y.ndim < 2 or y.shape[-1] != k:
            raise ValueError(f"The series must have shape (..., N, {k}); got {tuple(y.shape)}.")
        N = y.shape[-2]
        if N < 1 or (self.conditional and N <= p):
            raise ValueError(f"A series of length {N} is too short for a VAR({p}) with conditional={self.conditional}.")

        dtype, device = Sigma.dtype, Sigma.device
        y = y.to(dtype=dtype, device=device)

        mean_ev = self._param_event_ndims["_mean"]
        param_batches = [
            A.shape[:-3],
            Sigma.shape[:-2],
            *([] if mu is None else [mu.shape[: mu.ndim - mean_ev]]),
            *([] if a0 is None else [a0.shape[:-1]]),
            *([] if P0 is None else [P0.shape[:-2]]),
            y.shape[:-2],
        ]
        B = torch.broadcast_shapes(*param_batches)
        y = y.expand(*B, N, k)
        A = A.expand(*B, p, k, k)
        Sigma = Sigma.expand(*B, k, k)
        if mu is not None:
            if self._mean_time_varying:
                if mu.shape[-2] != N:
                    raise ValueError(f"VAR mean has length {mu.shape[-2]}, expected {N}.")
                mu_exp = mu.expand(*B, N, k)
            else:
                mu_exp = mu.expand(*B, k).unsqueeze(-2).expand(*B, N, k)
            z = y - mu_exp
        else:
            z = y
        if a0 is not None:
            a0 = a0.expand(*B, p * k)
        if P0 is not None:
            P0 = P0.expand(*B, p * k, p * k)

        eye_k = torch.eye(k, dtype=dtype, device=device)
        Sigma_sym = 0.5 * (Sigma + _t(Sigma))
        chol_sig, info_sig = torch.linalg.cholesky_ex(Sigma_sym)
        ok = info_sig == 0
        chol_sig = torch.where(ok[..., None, None], chol_sig, eye_k)

        lp = torch.zeros(B, dtype=dtype, device=device)
        g_A = torch.zeros(*B, p, k, k, dtype=dtype, device=device) if need_grads else None
        g_Sigma = torch.zeros(*B, k, k, dtype=dtype, device=device) if need_grads else None
        g_z = torch.zeros(*B, N, k, dtype=dtype, device=device) if need_grads else None
        g_a0 = torch.zeros(*B, p * k, dtype=dtype, device=device) if (need_grads and a0 is not None) else None
        g_P0 = torch.zeros(*B, p * k, p * k, dtype=dtype, device=device) if (need_grads and P0 is not None) else None

        # Conditional transitions for t = p, ..., N - 1 on demeaned z_t
        if N > p:
            m = N - p
            windows = z.unfold(-2, p + 1, 1)  # (*B, m, k, p + 1)
            lagged = windows[..., :p].flip(-1).transpose(-1, -2)  # (*B, m, p, k)
            pred = torch.einsum("...pkj,...mpj->...mk", A, lagged)
            e = windows[..., p] - pred  # (*B, m, k)
            w = torch.linalg.solve_triangular(chol_sig, e.transpose(-1, -2), upper=False)  # (*B, k, m)
            logdet_sig = 2.0 * torch.log(torch.diagonal(chol_sig, dim1=-2, dim2=-1)).sum(-1)
            lp = lp - 0.5 * m * k * _LOG_2PI - 0.5 * m * logdet_sig - 0.5 * (w ** 2).sum((-1, -2))
            if need_grads:
                u = torch.linalg.solve_triangular(_t(chol_sig), w, upper=True).transpose(-1, -2)  # (*B, m, k)
                sig_inv = torch.cholesky_inverse(chol_sig)
                g_A = g_A + torch.einsum("...mi,...mpj->...pij", u, lagged)
                g_Sigma = g_Sigma + 0.5 * (torch.einsum("...mi,...mj->...ij", u, u) - m * sig_inv)
                U_pad = torch.cat([torch.zeros(*B, p, k, dtype=dtype, device=device), u], dim=-2)
                g_z = g_z - U_pad
                for j in range(1, p + 1):
                    AjT = _t(A[..., j - 1, :, :])
                    g_z[..., : N - j, :] += (AjT.unsqueeze(-3) @ U_pad[..., j:, :].unsqueeze(-1)).squeeze(-1)

        # Initial distribution for (z_q, ..., z_1), q = min(N, p)
        if not self.conditional:
            q = min(N, p)
            qk = q * k
            z0_raw = z[..., :q, :].flip(-2).reshape(*B, qk)
            eye_qk = torch.eye(qk, dtype=dtype, device=device)

            if self.init_cov is None:
                Sigma_safe = torch.where(ok[..., None, None], Sigma_sym, eye_k)
                F_safe, Gam, ok_stat = _stationary_var_cov(A, Sigma_safe)
                ok = ok & ok_stat
                Gam0 = torch.where(ok[..., None, None], Gam[..., :qk, :qk], eye_qk)
                chol_init, info_init = torch.linalg.cholesky_ex(Gam0)
                ok = ok & (info_init == 0)
                chol_init = torch.where(ok[..., None, None], chol_init, eye_qk)
                sol = torch.cholesky_solve(z0_raw.unsqueeze(-1), chol_init).squeeze(-1)
                logdet_init = 2.0 * torch.log(torch.diagonal(chol_init, dim1=-2, dim2=-1)).sum(-1)
                lp = lp - 0.5 * qk * _LOG_2PI - 0.5 * logdet_init - 0.5 * (z0_raw * sol).sum(-1)
                if need_grads:
                    Gam0_inv = torch.cholesky_inverse(chol_init)
                    g_z[..., :q, :] += (-sol).reshape(*B, q, k).flip(-2)
                    G0 = 0.5 * (sol.unsqueeze(-1) * sol.unsqueeze(-2) - Gam0_inv)
                    if q < p:
                        G = torch.zeros(*B, p * k, p * k, dtype=dtype, device=device)
                        G[..., :qk, :qk] = G0
                    else:
                        G = G0
                    Lam = _solve_lyapunov(F_safe, G, transpose=True)
                    g_F = 2.0 * Lam @ F_safe @ Gam
                    g_A = g_A + g_F[..., :k, :].reshape(*B, k, p, k).transpose(-3, -2)
                    g_Sigma = g_Sigma + 0.5 * (Lam[..., :k, :k] + _t(Lam[..., :k, :k]))
            else:
                P0_sym = 0.5 * (P0 + _t(P0))
                P0_sub = torch.where(ok[..., None, None], P0_sym[..., -qk:, -qk:], eye_qk)
                a0_sub = torch.zeros(*B, qk, dtype=dtype, device=device) if a0 is None else a0[..., -qk:]
                z0 = z0_raw - a0_sub
                chol_init, info_init = torch.linalg.cholesky_ex(P0_sub)
                ok = ok & (info_init == 0)
                chol_init = torch.where(ok[..., None, None], chol_init, eye_qk)
                sol = torch.cholesky_solve(z0.unsqueeze(-1), chol_init).squeeze(-1)
                logdet_init = 2.0 * torch.log(torch.diagonal(chol_init, dim1=-2, dim2=-1)).sum(-1)
                lp = lp - 0.5 * qk * _LOG_2PI - 0.5 * logdet_init - 0.5 * (z0 * sol).sum(-1)
                if need_grads:
                    P0_inv = torch.cholesky_inverse(chol_init)
                    g_z[..., :q, :] += (-sol).reshape(*B, q, k).flip(-2)
                    if g_a0 is not None:
                        g_a0[..., -qk:] += sol
                    g_P0[..., -qk:, -qk:] += 0.5 * (sol.unsqueeze(-1) * sol.unsqueeze(-2) - P0_inv)

        lp = torch.where(ok, lp, torch.full_like(lp, -math.inf))
        if not need_grads:
            return {"lp": lp}

        def mask_invalid(t):
            if t is None:
                return None
            return torch.where(ok.reshape(ok.shape + (1,) * (t.ndim - ok.ndim)), t, torch.zeros_like(t))

        if self._coeff_event_ndim == 2:
            g_A = g_A.squeeze(-3)
        g_mean = None
        if mu is not None:
            g_mean = -g_z if self._mean_time_varying else -g_z.sum(-2)
        raw_grads = {
            "coefficients": mask_invalid(g_A),
            "noise_cov": mask_invalid(g_Sigma),
            "_mean": mask_invalid(g_mean),
            "init_mean": mask_invalid(g_a0),
            "init_cov": mask_invalid(g_P0),
        }
        param_grads = {}
        for name in self._PARAMS:
            node = getattr(self, name)
            val = raw_grads[name]
            if node is None or val is None:
                continue
            fallback = "mean" if name == "_mean" else name
            key = self.resolve_name(fallback, node)
            param_grads[key] = param_grads[key] + val if key in param_grads else val
        return {"lp": lp, "g_y": mask_invalid(g_z), "param_grads": param_grads}

    def log_pdf(self, y):
        return self._evaluate(y, False)["lp"]

    def log_pdf_grad(self, y):
        y = torch.as_tensor(y)
        grad = self._evaluate(y, True)["g_y"]
        return grad.sum_to_size(y.shape) if grad.shape != y.shape else grad

    def log_pdf_param_grads(self, y):
        return self._evaluate(y, True)["param_grads"]

    # ------------------------------------------------------------ moments, sampling & forecasting
    def _stationary_cov(self):
        values = self._values()
        A = self._normalize_A(values["coefficients"])
        Sigma = values["noise_cov"]
        batch = self.batch_shape
        p, k = A.shape[-3], A.shape[-1]
        A = A.expand(*batch, p, k, k)
        Sigma = 0.5 * (Sigma + _t(Sigma)).expand(*batch, k, k)
        _, Gam, ok = _stationary_var_cov(A, Sigma)
        return Gam, ok

    def mean(self):
        """Marginal mean, broadcast to ``(*batch_shape, n_steps, k)``."""
        if self.init_cov is not None:
            raise NotImplementedError("Closed-form mean is only implemented for stationary VAR.")
        N = self._length()
        values = self._values()
        Sigma = values["noise_cov"]
        k = Sigma.shape[-1]
        B = self.batch_shape
        _, ok = self._stationary_cov()
        mu = values.get("_mean")
        if mu is None:
            out = torch.zeros(*B, N, k, dtype=Sigma.dtype, device=Sigma.device)
        elif self._mean_time_varying:
            out = mu.expand(*B, N, k).clone()
        else:
            out = mu.expand(*B, k).unsqueeze(-2).expand(*B, N, k).clone()
        return torch.where(ok[..., None, None], out, torch.full_like(out, math.nan))

    def variance(self):
        """Stationary marginal variance per component (constant over time), shape ``(*batch_shape, n_steps, k)``."""
        if self.init_cov is not None:
            raise NotImplementedError("Closed-form variance is only implemented for stationary VAR.")
        N = self._length()
        Gam, ok = self._stationary_cov()
        k = self.n_dims
        var = torch.diagonal(Gam[..., :k, :k], dim1=-2, dim2=-1)
        var = torch.where(ok.unsqueeze(-1), var, torch.full_like(var, math.nan))
        return var.unsqueeze(-2).expand(*self.batch_shape, N, k).clone()

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        """Simulate series of shape ``(n_samples, *batch_shape, N, k)`` from the VAR model."""
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        N = self._length()
        values = self._values()
        A = self._normalize_A(values["coefficients"])
        Sigma = values["noise_cov"]
        mu = values.get("_mean")
        batch = self.batch_shape
        p, k = A.shape[-3], A.shape[-1]
        dtype, device = Sigma.dtype, Sigma.device
        A = A.expand(*batch, p, k, k)
        Sigma = 0.5 * (Sigma + _t(Sigma)).expand(*batch, k, k)

        if self.init_cov is not None:
            P0 = 0.5 * (values["init_cov"] + _t(values["init_cov"])).expand(*batch, p * k, p * k)
            a0 = values.get("init_mean")
            mu_init = torch.zeros(*batch, p * k, dtype=dtype, device=device) if a0 is None else a0.expand(*batch, p * k)
            chol_init = torch.linalg.cholesky(P0)
        else:
            _, Gam, ok = _stationary_var_cov(A, Sigma)
            if not bool(ok.all()):
                raise ValueError("VAR sampling requires stationary coefficients.")
            mu_init = torch.zeros(*batch, p * k, dtype=dtype, device=device)
            chol_init = torch.linalg.cholesky(Gam)

        z0 = torch.randn(n_samples, *batch, p * k, 1, dtype=dtype, device=device)
        z_init = (mu_init + (chol_init @ z0).squeeze(-1)).reshape(n_samples, *batch, p, k).flip(-2)
        if N <= p:
            z_out = z_init[..., :N, :]
        else:
            L_sig = torch.linalg.cholesky(Sigma)
            eps = (L_sig.unsqueeze(-3) @ torch.randn(n_samples, *batch, N - p, k, 1, dtype=dtype, device=device)).squeeze(-1)
            series = [z_init[..., t, :] for t in range(p)]
            for t in range(p, N):
                nxt = eps[..., t - p, :]
                for ell in range(p):
                    nxt = nxt + (A[..., ell, :, :] @ series[t - 1 - ell].unsqueeze(-1)).squeeze(-1)
                series.append(nxt)
            z_out = torch.stack(series, dim=-2)

        if mu is None:
            return z_out
        if self._mean_time_varying:
            return z_out + mu.expand(*batch, N, k).unsqueeze(0)
        return z_out + mu.expand(*batch, k).unsqueeze(-2).unsqueeze(0)

    def forecast(self, y, steps, n_samples=1, future_mean=None):
        """Simulate ``steps`` future observations given observed history ``y`` of shape ``(..., N, k)``.

        Parameters
        ----------
        y : torch.Tensor
            Observed history of shape ``(..., N, k)``.
        steps : int
            Forecast horizon.
        n_samples : int, default 1
            Number of simulated futures per batch element.
        future_mean : torch.Tensor, optional
            Future deterministic mean of shape ``(..., steps, k)`` or ``(..., k)``
            (required when ``mean`` is time-varying; when ``mean`` is constant and
            ``future_mean`` is omitted, the same constant mean is reused).

        Returns
        -------
        torch.Tensor
            Simulated futures of shape ``(n_samples, *batch_shape, steps, k)``.
        """
        if self._mean_time_varying and future_mean is None:
            raise ValueError("VAR has a time-varying mean: give future_mean for the forecast period.")
        if self._mean is None and future_mean is not None:
            raise ValueError("future_mean was given, but this VAR model has no mean.")

        values = self._values()
        A = self._normalize_A(values["coefficients"])
        Sigma = values["noise_cov"]
        mu = values.get("_mean")
        p, k = A.shape[-3], A.shape[-1]
        y = torch.as_tensor(y)
        if y.ndim < 2 or y.shape[-1] != k:
            raise ValueError(f"The series must have shape (..., N, {k}); got {tuple(y.shape)}.")
        N = y.shape[-2]
        if N < p:
            raise ValueError(f"Need at least {p} observations to forecast VAR({p}); got {N}.")

        dtype, device = Sigma.dtype, Sigma.device
        y = y.to(dtype=dtype, device=device)
        B = torch.broadcast_shapes(self.batch_shape, y.shape[:-2])
        A = A.expand(*B, p, k, k)
        Sigma = 0.5 * (Sigma + _t(Sigma)).expand(*B, k, k)
        y = y.expand(*B, N, k)

        if steps == 0:
            return torch.empty(n_samples, *B, 0, k, dtype=dtype, device=device)

        if mu is not None:
            if self._mean_time_varying:
                if mu.shape[-2] != N:
                    raise ValueError(f"VAR mean has length {mu.shape[-2]}, expected {N}.")
                z_hist_all = y - mu.expand(*B, N, k)
            else:
                z_hist_all = y - mu.expand(*B, k).unsqueeze(-2)
        else:
            z_hist_all = y

        if future_mean is not None:
            fm = torch.as_tensor(future_mean, dtype=dtype, device=device)
            if fm.shape[-1] != k:
                raise ValueError(f"future_mean must end with dimension {k}; got shape {tuple(fm.shape)}.")
            if fm.ndim == 1 or (fm.ndim >= 2 and fm.shape[:-1] == B):
                mu_fut = fm.expand(*B, k).unsqueeze(-2).expand(*B, steps, k)
            else:
                if fm.shape[-2] != steps:
                    raise ValueError(f"future_mean has {fm.shape[-2]} steps, expected {steps}.")
                mu_fut = fm.expand(*B, steps, k)
        elif mu is not None:
            mu_fut = mu.expand(*B, k).unsqueeze(-2).expand(*B, steps, k)
        else:
            mu_fut = None

        L_sig = torch.linalg.cholesky(Sigma)
        eps = (L_sig.unsqueeze(-3) @ torch.randn(n_samples, *B, steps, k, 1, dtype=dtype, device=device)).squeeze(-1)
        history = [z_hist_all[..., -p + t, :].expand(n_samples, *B, k) for t in range(p)]
        out = []
        for s in range(steps):
            nxt = eps[..., s, :]
            for ell in range(p):
                nxt = nxt + (A[..., ell, :, :] @ history[-1 - ell].unsqueeze(-1)).squeeze(-1)
            history.append(nxt)
            out.append(nxt)
        z_fut = torch.stack(out, dim=-2)
        return z_fut if mu_fut is None else z_fut + mu_fut.unsqueeze(0)
