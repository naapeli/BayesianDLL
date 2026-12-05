"""Vector autoregressive (VAR(p)) distribution over multivariate time series."""
import math
import torch

from ..Distributions._distributions import Distribution, _as_float, _sample_shape
from ..Distributions._resolve import resolve
from ..Distributions._transforms import IdentityTransform
from ..Distributions._state_space import ContinuousReal
from ._kalman import _t
from ._lyapunov import _solve_lyapunov

_LOG_2PI = math.log(2 * math.pi)


def _var_companion(A):
    """Companion matrix ``(..., p*k, p*k)`` of VAR lag matrices ``A`` of shape ``(..., p, k, k)``."""
    *batch, p, k, _ = A.shape
    pk = p * k
    F = torch.zeros(*batch, pk, pk, dtype=A.dtype, device=A.device)
    F[..., :k, :] = A.transpose(-3, -2).reshape(*batch, k, pk)
    if p > 1:
        idx = torch.arange((p - 1) * k, device=A.device)
        F[..., k + idx, idx] = 1.0
    return F


def _is_var_stationary(A, tol=1e-9):
    """Whether the VAR companion matrix has spectral radius strictly inside the unit circle."""
    if A.ndim == 2:
        A = A.unsqueeze(-3)
    return torch.linalg.eigvals(_var_companion(A)).abs().amax(-1) < 1 - tol


def _stationary_var(A, Sigma, c=None):
    """Stationary companion transition, state covariance ``Gamma``, mean ``mu``, ``I - sum A``, and validity mask."""
    *batch, p, k, _ = A.shape
    F = _var_companion(A)
    ok = torch.linalg.eigvals(F).abs().amax(-1) < 1 - 1e-9
    A_safe = torch.where(ok[..., None, None, None], A, torch.zeros_like(A))
    F_safe = _var_companion(A_safe)
    Q_F = torch.zeros_like(F_safe)
    eye_k = torch.eye(k, dtype=Sigma.dtype, device=Sigma.device)
    Q_F[..., :k, :k] = torch.where(ok[..., None, None], Sigma, eye_k)
    Gam = _solve_lyapunov(F_safe, Q_F)
    Gam = 0.5 * (Gam + _t(Gam))
    M = eye_k - A_safe.sum(-3)
    if c is not None:
        mu = torch.linalg.solve(M, c.unsqueeze(-1)).squeeze(-1)
    else:
        mu = torch.zeros(*batch, k, dtype=A.dtype, device=A.device)
    return F_safe, Gam, mu, M, ok


class VAR(Distribution):
    r"""Vector autoregressive process VAR(:math:`p`) over a :math:`k`-dimensional series :math:`y_1, \dots, y_N`.

    .. math::

        y_t = c + \sum_{\ell=1}^p A_\ell y_{t-\ell} + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \Sigma)

    The value of the distribution has shape ``(..., N, k)`` (time on axis ``-2``, variables on axis ``-1``).
    Three initial-state treatments are supported via ``init_dist``:

    * ``"stationary"`` (default): exact joint Gaussian density where the initial state
      :math:`(y_p, \dots, y_1)` follows the stationary distribution :math:`\mathcal{N}(\mathbf{1}_p \otimes \mu, \Gamma)`
      with :math:`\mu = (I_k - \sum_{\ell=1}^p A_\ell)^{-1} c` and :math:`\Gamma` solving the discrete Lyapunov
      equation of the :math:`pk \times pk` companion matrix. Requires all eigenvalues of the companion matrix
      to lie inside the unit circle (returns ``-inf`` with zero gradients otherwise). Proper prior for latent series.
    * ``"conditional"``: conditional density of :math:`y_{p+1}, \dots, y_N` given the first :math:`p` observations
      :math:`y_1, \dots, y_p`. Requires no stationarity; useful as a likelihood for observed series.
    * ``"given"``: exact joint density where :math:`(y_p, \dots, y_1) \sim \mathcal{N}(a_0, P_0)` with user-supplied
      ``init_cov`` (and optional ``init_mean``, defaulting to zero).

    ``coefficients`` has shape ``(..., p, k, k)`` containing the lag matrices :math:`A_1, \dots, A_p` in order
    (for batched VAR(1) tensors use shape ``(..., 1, k, k)``); a 2-D matrix or ``Parameter`` of shape ``(k, k)``
    is also accepted as shorthand for VAR(1).

    Parameters
    ----------
    coefficients : torch.Tensor or Parameter
        Lag transition matrices :math:`A_1, \dots, A_p` of shape ``(..., p, k, k)``, or ``(k, k)`` for VAR(1).
    noise_cov : torch.Tensor or Parameter
        Innovation covariance :math:`\Sigma` of shape ``(..., k, k)`` (symmetric positive definite).
    intercept : torch.Tensor or Parameter, optional
        Intercept vector :math:`c` of shape ``(..., k)`` (default: zero).
    init_dist : {"stationary", "conditional", "given"}, default "stationary"
        Initial state distribution.
    n_steps : int, optional
        Series length :math:`N`. Needed for sampling and to give a latent series its shape.
    init_mean : torch.Tensor or Parameter, optional
        Initial stacked state mean :math:`a_0` of shape ``(..., p * k)`` for ``init_dist="given"`` (default: zero).
    init_cov : torch.Tensor or Parameter, optional
        Initial stacked state covariance :math:`P_0` of shape ``(..., p * k, p * k)`` for ``init_dist="given"``.
    """

    _PARAMS = ("coefficients", "noise_cov", "intercept", "init_mean", "init_cov")

    def __init__(self, coefficients, noise_cov, intercept=None, init_dist="stationary", n_steps=None,
                 init_mean=None, init_cov=None):
        if init_dist not in ("stationary", "conditional", "given"):
            raise ValueError("init_dist must be 'stationary', 'conditional', or 'given'.")
        if init_dist == "given" and init_cov is None:
            raise ValueError("init_dist='given' requires init_cov.")
        if init_dist != "given" and (init_mean is not None or init_cov is not None):
            raise ValueError("init_mean and init_cov are only used when init_dist='given'.")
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
        if intercept is not None:
            int_val = resolve(intercept)
            if int_val.ndim < 1 or int_val.shape[-1] != k:
                raise ValueError(f"intercept must have shape (..., {k}); got {tuple(int_val.shape)}.")
        if init_mean is not None:
            m_val = resolve(init_mean)
            if m_val.ndim < 1 or m_val.shape[-1] != p * k:
                raise ValueError(f"init_mean must have shape (..., {p * k}); got {tuple(m_val.shape)}.")
        if init_cov is not None:
            p_val = resolve(init_cov)
            if p_val.ndim < 2 or p_val.shape[-2:] != (p * k, p * k):
                raise ValueError(f"init_cov must have shape (..., {p * k}, {p * k}); got {tuple(p_val.shape)}.")

        self._param_event_ndims = {
            "coefficients": self._coeff_event_ndim,
            "noise_cov": 2,
            "intercept": 1,
            "init_mean": 1,
            "init_cov": 2,
        }
        self.coefficients = coefficients
        self.noise_cov = noise_cov
        self.intercept = intercept
        self.init_dist = init_dist
        self.n_steps = None if n_steps is None else int(n_steps)
        self.init_mean = init_mean
        self.init_cov = init_cov
        for node in (coefficients, noise_cov, intercept, init_mean, init_cov):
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
        c = values.get("intercept")
        a0 = values.get("init_mean")
        P0 = values.get("init_cov")
        p, k = A.shape[-3], A.shape[-1]

        y = torch.as_tensor(y)
        if y.ndim < 2 or y.shape[-1] != k:
            raise ValueError(f"The series must have shape (..., N, {k}); got {tuple(y.shape)}.")
        N = y.shape[-2]
        if N < 1 or (self.init_dist == "conditional" and N <= p):
            raise ValueError(f"A series of length {N} is too short for a VAR({p}) with init_dist='{self.init_dist}'.")

        dtype, device = Sigma.dtype, Sigma.device
        y = y.to(dtype=dtype, device=device)

        param_batches = [
            A.shape[:-3],
            Sigma.shape[:-2],
            *([] if c is None else [c.shape[:-1]]),
            *([] if a0 is None else [a0.shape[:-1]]),
            *([] if P0 is None else [P0.shape[:-2]]),
            y.shape[:-2],
        ]
        B = torch.broadcast_shapes(*param_batches)
        y = y.expand(*B, N, k)
        A = A.expand(*B, p, k, k)
        Sigma = Sigma.expand(*B, k, k)
        if c is not None:
            c = c.expand(*B, k)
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
        g_c = torch.zeros(*B, k, dtype=dtype, device=device) if (need_grads and c is not None) else None
        g_y = torch.zeros(*B, N, k, dtype=dtype, device=device) if need_grads else None
        g_a0 = torch.zeros(*B, p * k, dtype=dtype, device=device) if (need_grads and a0 is not None) else None
        g_P0 = torch.zeros(*B, p * k, p * k, dtype=dtype, device=device) if (need_grads and P0 is not None) else None

        # Conditional transitions for t = p, ..., N - 1
        if N > p:
            m = N - p
            windows = y.unfold(-2, p + 1, 1)  # (*B, m, k, p + 1)
            lagged = windows[..., :p].flip(-1).transpose(-1, -2)  # (*B, m, p, k)
            pred = torch.einsum("...pkj,...mpj->...mk", A, lagged)
            if c is not None:
                pred = pred + c.unsqueeze(-2)
            e = windows[..., p] - pred  # (*B, m, k)
            w = torch.linalg.solve_triangular(chol_sig, e.transpose(-1, -2), upper=False)  # (*B, k, m)
            logdet_sig = 2.0 * torch.log(torch.diagonal(chol_sig, dim1=-2, dim2=-1)).sum(-1)
            lp = lp - 0.5 * m * k * _LOG_2PI - 0.5 * m * logdet_sig - 0.5 * (w ** 2).sum((-1, -2))
            if need_grads:
                u = torch.linalg.solve_triangular(_t(chol_sig), w, upper=True).transpose(-1, -2)  # (*B, m, k)
                sig_inv = torch.cholesky_inverse(chol_sig)
                g_A = g_A + torch.einsum("...mi,...mpj->...pij", u, lagged)
                g_Sigma = g_Sigma + 0.5 * (torch.einsum("...mi,...mj->...ij", u, u) - m * sig_inv)
                if g_c is not None:
                    g_c = g_c + u.sum(-2)
                U_pad = torch.cat([torch.zeros(*B, p, k, dtype=dtype, device=device), u], dim=-2)
                g_y = g_y - U_pad
                for j in range(1, p + 1):
                    AjT = _t(A[..., j - 1, :, :])
                    g_y[..., : N - j, :] += (AjT.unsqueeze(-3) @ U_pad[..., j:, :].unsqueeze(-1)).squeeze(-1)

        # Initial distribution for (y_q, ..., y_1), q = min(N, p)
        if self.init_dist != "conditional":
            q = min(N, p)
            qk = q * k
            y0 = y[..., :q, :].flip(-2).reshape(*B, qk)
            eye_qk = torch.eye(qk, dtype=dtype, device=device)

            if self.init_dist == "stationary":
                Sigma_safe = torch.where(ok[..., None, None], Sigma_sym, eye_k)
                F_safe, Gam, mu, M, ok_stat = _stationary_var(A, Sigma_safe, c)
                ok = ok & ok_stat
                z0 = y0 - mu.unsqueeze(-2).expand(*B, q, k).reshape(*B, qk)
                Gam0 = torch.where(ok[..., None, None], Gam[..., :qk, :qk], eye_qk)
                chol_init, info_init = torch.linalg.cholesky_ex(Gam0)
                ok = ok & (info_init == 0)
                chol_init = torch.where(ok[..., None, None], chol_init, eye_qk)
                sol = torch.cholesky_solve(z0.unsqueeze(-1), chol_init).squeeze(-1)
                logdet_init = 2.0 * torch.log(torch.diagonal(chol_init, dim1=-2, dim2=-1)).sum(-1)
                lp = lp - 0.5 * qk * _LOG_2PI - 0.5 * logdet_init - 0.5 * (z0 * sol).sum(-1)
                if need_grads:
                    Gam0_inv = torch.cholesky_inverse(chol_init)
                    g_y[..., :q, :] += (-sol).reshape(*B, q, k).flip(-2)
                    if g_c is not None:
                        g_mu = sol.reshape(*B, q, k).sum(-2)
                        w_c = torch.linalg.solve(_t(M), g_mu.unsqueeze(-1)).squeeze(-1)
                        g_c = g_c + w_c
                        g_A = g_A + (w_c.unsqueeze(-1) * mu.unsqueeze(-2)).unsqueeze(-3)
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
                z0 = y0 - a0_sub
                chol_init, info_init = torch.linalg.cholesky_ex(P0_sub)
                ok = ok & (info_init == 0)
                chol_init = torch.where(ok[..., None, None], chol_init, eye_qk)
                sol = torch.cholesky_solve(z0.unsqueeze(-1), chol_init).squeeze(-1)
                logdet_init = 2.0 * torch.log(torch.diagonal(chol_init, dim1=-2, dim2=-1)).sum(-1)
                lp = lp - 0.5 * qk * _LOG_2PI - 0.5 * logdet_init - 0.5 * (z0 * sol).sum(-1)
                if need_grads:
                    P0_inv = torch.cholesky_inverse(chol_init)
                    g_y[..., :q, :] += (-sol).reshape(*B, q, k).flip(-2)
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
        raw_grads = {
            "coefficients": mask_invalid(g_A),
            "noise_cov": mask_invalid(g_Sigma),
            "intercept": mask_invalid(g_c),
            "init_mean": mask_invalid(g_a0),
            "init_cov": mask_invalid(g_P0),
        }
        param_grads = {}
        for name in self._PARAMS:
            node = getattr(self, name)
            val = raw_grads[name]
            if node is None or val is None:
                continue
            key = self.resolve_name(name, node)
            param_grads[key] = param_grads[key] + val if key in param_grads else val
        return {"lp": lp, "g_y": mask_invalid(g_y), "param_grads": param_grads}

    def log_pdf(self, y):
        return self._evaluate(y, False)["lp"]

    def log_pdf_grad(self, y):
        y = torch.as_tensor(y)
        grad = self._evaluate(y, True)["g_y"]
        return grad.sum_to_size(y.shape) if grad.shape != y.shape else grad

    def log_pdf_param_grads(self, y):
        return self._evaluate(y, True)["param_grads"]

    # ------------------------------------------------------------ moments, sampling & forecasting
    def _stationary_moments(self):
        values = self._values()
        A = self._normalize_A(values["coefficients"])
        Sigma = values["noise_cov"]
        c = values.get("intercept")
        batch = self.batch_shape
        p, k = A.shape[-3], A.shape[-1]
        A = A.expand(*batch, p, k, k)
        Sigma = 0.5 * (Sigma + _t(Sigma)).expand(*batch, k, k)
        if c is not None:
            c = c.expand(*batch, k)
        _, Gam, mu, _, ok = _stationary_var(A, Sigma, c)
        return Gam, mu, ok

    def mean(self):
        """Stationary mean, broadcast to ``(*batch_shape, n_steps, k)``."""
        if self.init_dist == "given":
            raise NotImplementedError("Closed-form mean is only implemented for stationary VAR.")
        N = self._length()
        _, mu, ok = self._stationary_moments()
        k = mu.shape[-1]
        mu_safe = torch.where(ok.unsqueeze(-1), mu, torch.full_like(mu, math.nan))
        return mu_safe.unsqueeze(-2).expand(*self.batch_shape, N, k).clone()

    def variance(self):
        """Stationary marginal variance per component (constant over time), shape ``(*batch_shape, n_steps, k)``."""
        if self.init_dist == "given":
            raise NotImplementedError("Closed-form variance is only implemented for stationary VAR.")
        N = self._length()
        Gam, _, ok = self._stationary_moments()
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
        c = values.get("intercept")
        batch = self.batch_shape
        p, k = A.shape[-3], A.shape[-1]
        dtype, device = Sigma.dtype, Sigma.device
        A = A.expand(*batch, p, k, k)
        Sigma = 0.5 * (Sigma + _t(Sigma)).expand(*batch, k, k)
        c = torch.zeros(*batch, k, dtype=dtype, device=device) if c is None else c.expand(*batch, k)

        if self.init_dist == "given":
            P0 = 0.5 * (values["init_cov"] + _t(values["init_cov"])).expand(*batch, p * k, p * k)
            a0 = values.get("init_mean")
            mu_init = torch.zeros(*batch, p * k, dtype=dtype, device=device) if a0 is None else a0.expand(*batch, p * k)
            chol_init = torch.linalg.cholesky(P0)
        else:
            _, Gam, mu, _, ok = _stationary_var(A, Sigma, c)
            if not bool(ok.all()):
                raise ValueError("VAR sampling requires stationary coefficients.")
            mu_init = mu.unsqueeze(-2).expand(*batch, p, k).reshape(*batch, p * k)
            chol_init = torch.linalg.cholesky(Gam)

        z0 = torch.randn(n_samples, *batch, p * k, 1, dtype=dtype, device=device)
        y_init = (mu_init + (chol_init @ z0).squeeze(-1)).reshape(n_samples, *batch, p, k).flip(-2)
        if N <= p:
            return y_init[..., :N, :]

        L_sig = torch.linalg.cholesky(Sigma)
        eps = (L_sig.unsqueeze(-3) @ torch.randn(n_samples, *batch, N - p, k, 1, dtype=dtype, device=device)).squeeze(-1)
        series = [y_init[..., t, :] for t in range(p)]
        for t in range(p, N):
            nxt = c + eps[..., t - p, :]
            for ell in range(p):
                nxt = nxt + (A[..., ell, :, :] @ series[t - 1 - ell].unsqueeze(-1)).squeeze(-1)
            series.append(nxt)
        return torch.stack(series, dim=-2)

    def forecast(self, y, steps, n_samples=1):
        """Simulate ``steps`` future observations given observed history ``y`` of shape ``(..., N, k)``.

        Returns a tensor of shape ``(n_samples, *batch_shape, steps, k)``.
        """
        values = self._values()
        A = self._normalize_A(values["coefficients"])
        Sigma = values["noise_cov"]
        c = values.get("intercept")
        p, k = A.shape[-3], A.shape[-1]
        y = torch.as_tensor(y)
        if y.ndim < 2 or y.shape[-1] != k:
            raise ValueError(f"The series must have shape (..., N, {k}); got {tuple(y.shape)}.")
        if y.shape[-2] < p:
            raise ValueError(f"Need at least {p} observations to forecast VAR({p}); got {y.shape[-2]}.")

        dtype, device = Sigma.dtype, Sigma.device
        y = y.to(dtype=dtype, device=device)
        B = torch.broadcast_shapes(self.batch_shape, y.shape[:-2])
        A = A.expand(*B, p, k, k)
        Sigma = 0.5 * (Sigma + _t(Sigma)).expand(*B, k, k)
        c = torch.zeros(*B, k, dtype=dtype, device=device) if c is None else c.expand(*B, k)
        y = y.expand(*B, y.shape[-2], k)

        if steps == 0:
            return torch.empty(n_samples, *B, 0, k, dtype=dtype, device=device)
        L_sig = torch.linalg.cholesky(Sigma)
        eps = (L_sig.unsqueeze(-3) @ torch.randn(n_samples, *B, steps, k, 1, dtype=dtype, device=device)).squeeze(-1)
        history = [y[..., -p + t, :].expand(n_samples, *B, k) for t in range(p)]
        out = []
        for s in range(steps):
            nxt = c + eps[..., s, :]
            for ell in range(p):
                nxt = nxt + (A[..., ell, :, :] @ history[-1 - ell].unsqueeze(-1)).squeeze(-1)
            history.append(nxt)
            out.append(nxt)
        return torch.stack(out, dim=-2)
