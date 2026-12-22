"""Hidden Markov Model (HMM) distribution with exact forward-backward inference."""

import math
import threading
import numpy as np
import torch

from ..Distributions._distributions import Distribution, _as_float, _discrete_grad_error
from ..Distributions._resolve import resolve
from ..Distributions._transforms import IdentityTransform
from ..Distributions._state_space import ContinuousReal, Union


_cache = threading.local()


def _safe_log(p):
    """Elementwise ``log(p)`` returning ``-inf`` where ``p <= 0`` without producing NaNs."""
    tiny = torch.finfo(p.dtype).tiny
    return torch.where(p > 0, torch.log(p.clamp(min=tiny)), torch.full_like(p, -math.inf))


def _logsumexp(x, dim, keepdim=False):
    """Numerically stable ``logsumexp`` that returns ``-inf`` (not NaN) when all entries are ``-inf``."""
    m = torch.amax(x, dim=dim, keepdim=True)
    finite = torch.isfinite(m)
    m_safe = torch.where(finite, m, torch.zeros_like(m))
    s = torch.exp(x - m_safe).sum(dim=dim, keepdim=True)
    out = torch.where(finite, m_safe + torch.log(s), m)
    return out if keepdim else out.squeeze(dim)


def _log_normalize(log_p, dim=-1):
    """Normalize log-probabilities along ``dim``; returns ``-inf`` where all entries are ``-inf``."""
    log_z = _logsumexp(log_p, dim=dim, keepdim=True)
    finite = torch.isfinite(log_z)
    log_z_safe = torch.where(finite, log_z, torch.zeros_like(log_z))
    return torch.where(finite, log_p - log_z_safe, torch.full_like(log_p, -math.inf))


def _sample_categorical_probs(probs):
    """Draw categorical indices along the last dimension of ``probs`` (exact even with exact zeros)."""
    total = probs.sum(dim=-1, keepdim=True)
    cdf = torch.cumsum(probs, dim=-1)
    cdf = cdf / total.clamp(min=torch.finfo(probs.dtype).tiny)
    u = torch.rand((*probs.shape[:-1], 1), dtype=probs.dtype, device=probs.device)
    return (cdf <= u).sum(dim=-1).clamp(max=probs.shape[-1] - 1).long()


# ------------------------------------------------------------ CPU NumPy recursions
def _forward_np(log_pi, log_A, log_B, keep_predicted):
    """Log-space forward pass in NumPy (low per-step dispatch overhead on CPU)."""
    T = log_B.shape[0]
    log_alpha = np.empty_like(log_B)
    log_pred = np.empty_like(log_B) if keep_predicted else None

    la = log_pi + log_B[0]
    log_alpha[0] = la
    if keep_predicted:
        log_pred[0] = log_pi

    all_finite = bool(np.isfinite(log_pi).all() and np.isfinite(log_A).all() and np.isfinite(log_B).all())
    if all_finite:
        for t in range(1, T):
            x = la[..., :, None] + log_A
            m = x.max(axis=-2)
            lp = m + np.log(np.exp(x - m[..., None, :]).sum(axis=-2))
            la = lp + log_B[t]
            log_alpha[t] = la
            if keep_predicted:
                log_pred[t] = lp
        m_end = la.max(axis=-1)
        ll = m_end + np.log(np.exp(la - m_end[..., None]).sum(axis=-1))
    else:
        with np.errstate(all="ignore"):
            for t in range(1, T):
                x = la[..., :, None] + log_A
                m = x.max(axis=-2, keepdims=True)
                fin = np.isfinite(m)
                m_safe = np.where(fin, m, 0.0)
                s = np.exp(x - m_safe).sum(axis=-2, keepdims=True)
                lp = np.where(fin, m_safe + np.log(s), m)[..., 0, :]
                la = lp + log_B[t]
                log_alpha[t] = la
                if keep_predicted:
                    log_pred[t] = lp
            m_end = la.max(axis=-1, keepdims=True)
            fin_end = np.isfinite(m_end)
            m_safe = np.where(fin_end, m_end, 0.0)
            s_end = np.exp(la - m_safe).sum(axis=-1, keepdims=True)
            ll = np.where(fin_end, m_safe + np.log(s_end), m_end)[..., 0]
    return ll, log_alpha, log_pred


def _backward_np(log_A, log_B):
    """Log-space backward pass in NumPy."""
    T = log_B.shape[0]
    log_beta = np.zeros_like(log_B)
    lb = log_beta[T - 1]
    all_finite = bool(np.isfinite(log_A).all() and np.isfinite(log_B).all())
    if all_finite:
        for t in range(T - 2, -1, -1):
            x = log_A + (log_B[t + 1] + lb)[..., None, :]
            m = x.max(axis=-1)
            lb = m + np.log(np.exp(x - m[..., None]).sum(axis=-1))
            log_beta[t] = lb
    else:
        with np.errstate(all="ignore"):
            for t in range(T - 2, -1, -1):
                x = log_A + (log_B[t + 1] + lb)[..., None, :]
                m = x.max(axis=-1, keepdims=True)
                fin = np.isfinite(m)
                m_safe = np.where(fin, m, 0.0)
                s = np.exp(x - m_safe).sum(axis=-1, keepdims=True)
                lb = np.where(fin, m_safe + np.log(s), m)[..., 0]
                log_beta[t] = lb
    return log_beta


def _viterbi_np(log_pi, log_A, log_B):
    """Log-space Viterbi decoding in NumPy."""
    T = log_B.shape[0]
    B_shape = log_B.shape[1:-1]
    K = log_B.shape[-1]
    delta = log_pi + log_B[0]
    backpointers = np.empty((max(T - 1, 0), *B_shape, K), dtype=np.int64)
    for t in range(1, T):
        scores = delta[..., :, None] + log_A
        bp = scores.argmax(axis=-2)
        backpointers[t - 1] = bp
        delta = np.take_along_axis(scores, bp[..., None, :], axis=-2)[..., 0, :] + log_B[t]
    best_last = delta.argmax(axis=-1)
    log_prob = np.take_along_axis(delta, best_last[..., None], axis=-1)[..., 0]
    states = np.empty((*B_shape, T), dtype=np.int64)
    states[..., T - 1] = best_last
    curr = best_last
    for t in range(T - 2, -1, -1):
        curr = np.take_along_axis(backpointers[t], curr[..., None], axis=-1)[..., 0]
        states[..., t] = curr
    return states, log_prob


class HMM(Distribution):
    r"""Discrete-state Hidden Markov Model with exact marginal likelihood.

    A latent Markov chain :math:`z_0, \dots, z_{T-1} \in \{0, \dots, K-1\}`
    evolves as

    .. math::

        z_0 \sim \mathrm{Categorical}(\boldsymbol{\pi}), \qquad
        z_{t+1} \mid z_t = i \sim \mathrm{Categorical}(\mathbf{A}_{i, \cdot}), \qquad
        y_t \mid z_t = k \sim p_k(\cdot),

    where :math:`\boldsymbol{\pi}` has shape ``(..., K)`` and :math:`\mathbf{A}`
    is row-stochastic of shape ``(..., K, K)``.

    :meth:`log_pdf` marginalizes out :math:`z_{0:T-1}` exactly in
    :math:`O(T K^2)` time via the forward algorithm, with exact forward-backward
    gradients. Observations have shape ``(..., T)`` or
    ``(..., T, *emission_event_shape)``; ``nan`` entries at time ``t`` are
    marginalized out exactly.

    Parameters
    ----------
    initial_probs : torch.Tensor or Parameter
        Initial state probabilities :math:`\boldsymbol{\pi}` of shape ``(..., K)``.
    transition_matrix : torch.Tensor or Parameter
        Row-stochastic transition matrix :math:`\mathbf{A}` of shape ``(..., K, K)``.
    emissions : Distribution or sequence of Distribution
        Either a single vectorized :class:`~BayesianDLL.Distributions.Distribution`
        with trailing batch dimension ``K`` (or ``1``), or a sequence of ``K``
        distributions sharing the same ``event_shape``.
    n_steps : int, optional
        Series length :math:`T`, required for unconditional :meth:`sample` or
        using ``HMM`` as a latent prior.
    """

    def __init__(self, initial_probs, transition_matrix, emissions, n_steps=None):
        pi = resolve(initial_probs)
        A = resolve(transition_matrix)
        if pi.ndim < 1 or pi.shape[-1] < 1:
            raise ValueError(f"initial_probs must have shape (..., K) with K >= 1; got {tuple(pi.shape)}.")
        K = pi.shape[-1]
        if A.ndim < 2 or A.shape[-2:] != (K, K):
            raise ValueError(f"transition_matrix must have shape (..., {K}, {K}); got {tuple(A.shape)}.")
        if n_steps is not None:
            n_steps = int(n_steps)
            if n_steps < 1:
                raise ValueError(f"n_steps must be positive; got {n_steps}.")

        if isinstance(emissions, Distribution):
            em_batch = tuple(emissions.batch_shape)
            if len(em_batch) > 0 and em_batch[-1] not in (1, K):
                raise ValueError(
                    f"Vectorized emission distribution must have trailing batch dimension {K} (or 1); "
                    f"got batch_shape={em_batch}."
                )
            vectorized = True
            stored_emissions = emissions
            if isinstance(emissions.state_space, ContinuousReal):
                state_space, transformed_state_space = ContinuousReal(), ContinuousReal()
            else:
                state_space, transformed_state_space = emissions.state_space, emissions.transformed_state_space
            param_event_ndims = {"initial_probs": 1, "transition_matrix": 2, "emissions": 1}
        elif isinstance(emissions, (list, tuple)):
            stored_emissions = tuple(emissions)
            if len(stored_emissions) != K:
                raise ValueError(f"Expected {K} emission distributions; got {len(stored_emissions)}.")
            if not all(isinstance(e, Distribution) for e in stored_emissions):
                raise TypeError("Every element of emissions must be a Distribution instance.")
            ev_shape = tuple(stored_emissions[0].event_shape)
            if any(tuple(e.event_shape) != ev_shape for e in stored_emissions[1:]):
                raise ValueError("All emission distributions must share the same event_shape.")
            vectorized = False
            if all(isinstance(e.state_space, ContinuousReal) for e in stored_emissions):
                state_space, transformed_state_space = ContinuousReal(), ContinuousReal()
            else:
                state_space = Union(*[e.state_space for e in stored_emissions])
                transformed_state_space = Union(*[e.transformed_state_space for e in stored_emissions])
            param_event_ndims = {"initial_probs": 1, "transition_matrix": 2}
        else:
            raise TypeError(
                f"emissions must be a Distribution or a sequence of Distribution objects; "
                f"got {type(emissions).__name__}."
            )

        super().__init__(IdentityTransform(), state_space, transformed_state_space)
        self._vectorized_emissions = vectorized
        self._param_event_ndims = param_event_ndims
        self.initial_probs = initial_probs
        self.transition_matrix = transition_matrix
        self.emissions = stored_emissions
        self.n_steps = n_steps

        self.add_dependency(initial_probs)
        self.add_dependency(transition_matrix)
        if vectorized:
            self._add_dependencies_of(stored_emissions)
        else:
            for e in stored_emissions:
                self._add_dependencies_of(e)

    # ------------------------------------------------------------ shapes
    @property
    def n_states(self):
        """Number of discrete hidden states :math:`K`."""
        return resolve(self.initial_probs).shape[-1]

    @property
    def emission_event_shape(self):
        """Event shape of a single observation :math:`y_t`."""
        if self._vectorized_emissions:
            return tuple(self.emissions.event_shape)
        return tuple(self.emissions[0].event_shape)

    @property
    def event_shape(self):
        return () if self.n_steps is None else (self.n_steps, *self.emission_event_shape)

    @property
    def batch_shape(self):
        pi_batch = tuple(resolve(self.initial_probs).shape[:-1])
        A_batch = tuple(resolve(self.transition_matrix).shape[:-2])
        if self._vectorized_emissions:
            eb = tuple(self.emissions.batch_shape)
            em_batches = [eb[:-1]] if len(eb) > 0 else [()]
        else:
            em_batches = [tuple(e.batch_shape) for e in self.emissions]
        return torch.broadcast_shapes(pi_batch, A_batch, *em_batches)

    def _length(self):
        if self.n_steps is None:
            raise ValueError(
                f"{type(self).__name__}: specify n_steps to sample unconditionally or to use as a latent prior."
            )
        return self.n_steps

    # ------------------------------------------------------------ preparation & emissions
    def _prepare(self, y):
        """Validate ``y``, compute time-major emission log-likelihoods ``log_B`` ``(T, *B, K)``, and unpack state."""
        pi, A = _as_float(self.initial_probs, self.transition_matrix)
        K = pi.shape[-1]
        if A.ndim < 2 or A.shape[-2:] != (K, K):
            raise ValueError(f"transition_matrix must have shape (..., {K}, {K}); got {tuple(A.shape)}.")

        y_orig = torch.as_tensor(y)
        ev_shape = self.emission_event_shape
        E = len(ev_shape)
        if y_orig.ndim < 1 + E or (E > 0 and tuple(y_orig.shape[-E:]) != ev_shape):
            expected = f"(..., T, {', '.join(map(str, ev_shape))})" if E > 0 else "(..., T)"
            raise ValueError(f"Observations must have shape {expected}; got {tuple(y_orig.shape)}.")

        T = y_orig.shape[-(E + 1)]
        if T < 1:
            raise ValueError(f"Observation sequence length T must be at least 1; got {T}.")
        y_batch = tuple(y_orig.shape[: -(E + 1)])

        dtype = torch.promote_types(pi.dtype, y_orig.dtype) if y_orig.is_floating_point() else pi.dtype
        device = pi.device
        pi = pi.to(dtype=dtype, device=device)
        A = A.to(dtype=dtype, device=device)
        y_t = y_orig.to(dtype=dtype, device=device) if y_orig.is_floating_point() else y_orig.to(device=device)

        B = torch.broadcast_shapes(self.batch_shape, y_batch)

        if y_t.is_floating_point():
            missing = torch.isnan(y_t).reshape(*y_batch, T, -1).any(dim=-1) if E > 0 else torch.isnan(y_t)
        else:
            missing = torch.zeros((*y_batch, T), dtype=torch.bool, device=device)
        observed = ~missing  # (*y_batch, T)
        any_observed = bool(observed.any())

        pad_dims = (1,) * (len(B) - len(y_batch))
        obs_time = observed.movedim(-1, 0).reshape(T, *pad_dims, *y_batch).expand(T, *B)  # (T, *B)

        if not any_observed:
            y_eval = None
            log_B = torch.zeros((T, *B, K), dtype=dtype, device=device)
        else:
            if bool(missing.any()):
                y_flat = y_t.reshape(-1, *ev_shape)
                first_obs = torch.nonzero(observed.reshape(-1), as_tuple=False)[0, 0]
                fill = y_flat[first_obs]
                obs_y_mask = observed.reshape(*y_batch, T, *([1] * E))
                y_safe = torch.where(obs_y_mask, y_t, fill)
            else:
                y_safe = y_t

            y_time = y_safe.movedim(-(E + 1), 0).reshape(T, *pad_dims, *y_batch, *ev_shape)
            if self._vectorized_emissions:
                y_eval = y_time.unsqueeze(-(E + 1))  # (T, *pad_dims, *y_batch, 1, *ev_shape)
                raw = self.emissions.log_pdf(y_eval)
                dtype = torch.promote_types(dtype, raw.dtype)
                pi, A = pi.to(dtype), A.to(dtype)
                raw = raw.to(dtype=dtype, device=device).expand(T, *B, K)
            else:
                y_eval = y_time  # (T, *pad_dims, *y_batch, *ev_shape)
                raw_list = [e.log_pdf(y_eval) for e in self.emissions]
                for r in raw_list:
                    dtype = torch.promote_types(dtype, r.dtype)
                pi, A = pi.to(dtype), A.to(dtype)
                raw = torch.stack([r.to(dtype=dtype, device=device).expand(T, *B) for r in raw_list], dim=-1)
            log_B = torch.where(obs_time.unsqueeze(-1), raw, torch.zeros_like(raw))

        pi = pi.expand(*B, K)
        A = A.expand(*B, K, K)
        valid_params = (pi >= 0).all(dim=-1) & (A >= 0).all(dim=(-2, -1))
        log_pi = _safe_log(pi)
        log_A = _safe_log(A)
        return {
            "pi": pi,
            "A": A,
            "log_pi": log_pi,
            "log_A": log_A,
            "log_B": log_B,
            "obs_time": obs_time,
            "any_observed": any_observed,
            "y_eval": y_eval,
            "y_orig": y_orig,
            "valid_params": valid_params,
            "B": B,
            "T": T,
            "K": K,
            "E": E,
            "ev_shape": ev_shape,
            "dtype": dtype,
            "device": device,
        }

    # ------------------------------------------------------------ forward & backward recursions
    @staticmethod
    def _forward(state, keep_predicted=False):
        """Log-space forward pass returning ``(ll, log_alpha, ok, log_pred)`` (time-major)."""
        log_pi, log_A, log_B = state["log_pi"], state["log_A"], state["log_B"]
        valid_params = state["valid_params"]

        # Cache the last forward pass (when keep_predicted=False): a log_pdf followed by
        # log_pdf_param_grads at the same values (as in every NUTS leapfrog step) runs forward once.
        if not keep_predicted:
            last = getattr(_cache, "last_forward", None)
            if last is not None:
                c_inputs, c_result = last
                cur_inputs = (log_pi, log_A, log_B, valid_params)
                if all(
                    a.shape == b.shape and a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)
                    for a, b in zip(cur_inputs, c_inputs)
                ):
                    return c_result

        if log_B.device.type == "cpu":
            ll_np, la_np, lp_np = _forward_np(
                log_pi.detach().numpy(), log_A.detach().numpy(), log_B.detach().numpy(), keep_predicted
            )
            ll = torch.as_tensor(ll_np, dtype=state["dtype"], device=state["device"])
            log_alpha_all = torch.as_tensor(la_np, dtype=state["dtype"], device=state["device"])
            log_pred_all = (
                torch.as_tensor(lp_np, dtype=state["dtype"], device=state["device"]) if keep_predicted else None
            )
        else:
            T = state["T"]
            log_alpha_list = []
            log_pred_list = [] if keep_predicted else None
            log_pred = log_pi
            log_alpha = log_pred + log_B[0]
            log_alpha_list.append(log_alpha)
            if keep_predicted:
                log_pred_list.append(log_pred)
            for t in range(1, T):
                log_pred = _logsumexp(log_alpha.unsqueeze(-1) + log_A, dim=-2)
                log_alpha = log_pred + log_B[t]
                log_alpha_list.append(log_alpha)
                if keep_predicted:
                    log_pred_list.append(log_pred)
            log_alpha_all = torch.stack(log_alpha_list, dim=0)
            log_pred_all = torch.stack(log_pred_list, dim=0) if keep_predicted else None
            ll = _logsumexp(log_alpha_all[-1], dim=-1)

        ok = valid_params & torch.isfinite(ll)
        ll = torch.where(ok, ll, torch.full_like(ll, -math.inf))
        result = (ll, log_alpha_all, ok, log_pred_all)
        if not keep_predicted:
            _cache.last_forward = (
                (log_pi.detach().clone(), log_A.detach().clone(), log_B.detach().clone(), valid_params.detach().clone()),
                result,
            )
        return result

    @staticmethod
    def _backward(state):
        """Log-space backward pass returning ``log_beta`` of shape ``(T, *B, K)``."""
        log_A, log_B = state["log_A"], state["log_B"]
        if log_B.device.type == "cpu":
            lb_np = _backward_np(log_A.detach().numpy(), log_B.detach().numpy())
            return torch.as_tensor(lb_np, dtype=state["dtype"], device=state["device"])

        T, B, K = state["T"], state["B"], state["K"]
        log_beta = torch.zeros((*B, K), dtype=state["dtype"], device=state["device"])
        log_beta_list = [log_beta]
        for t in range(T - 2, -1, -1):
            term = log_B[t + 1] + log_beta
            log_beta = _logsumexp(log_A + term.unsqueeze(-2), dim=-1)
            log_beta_list.append(log_beta)
        log_beta_list.reverse()
        return torch.stack(log_beta_list, dim=0)

    def _forward_backward(self, y):
        """Run forward and backward recursions and return smoothed quantities (time-major)."""
        s = self._prepare(y)
        ll, log_alpha, ok, _ = self._forward(s, keep_predicted=False)
        log_beta = self._backward(s)
        log_gamma = _log_normalize(log_alpha + log_beta, dim=-1)
        ok_t = ok.unsqueeze(0).unsqueeze(-1)
        gamma = torch.where(ok_t, torch.exp(log_gamma), torch.zeros_like(log_gamma))
        return s, ll, log_alpha, log_beta, gamma, ok

    # ------------------------------------------------------------ density & gradients
    def log_pdf(self, y):
        s = self._prepare(y)
        ll, _, _, _ = self._forward(s, keep_predicted=False)
        return ll

    def log_pdf_param_grads(self, y):
        s, ll, log_alpha, log_beta, gamma, ok = self._forward_backward(y)
        T, B, K = s["T"], s["B"], s["K"]
        log_B = s["log_B"]
        dtype, device = s["dtype"], s["device"]

        ll_safe = torch.where(ok, ll, torch.zeros_like(ll))

        # Exact derivative w.r.t. initial_probs without dividing by pi_k (safe even at pi_k = 0):
        # d log L / d pi_k = exp(log B_{0, k} + log beta_0(k) - log L)
        grad_pi = torch.exp(log_B[0] + log_beta[0] - ll_safe.unsqueeze(-1))
        grad_pi = torch.where(ok.unsqueeze(-1), grad_pi, torch.zeros_like(grad_pi))

        # Exact derivative w.r.t. transition_matrix without dividing by A_{i, j} (safe even at A_{i, j} = 0):
        # d log L / d A_{i, j} = sum_{t=0}^{T-2} exp(log alpha_t(i) + log B_{t+1, j} + log beta_{t+1}(j) - log L)
        if T > 1:
            log_dA = (
                log_alpha[:-1].unsqueeze(-1)
                + (log_B[1:] + log_beta[1:]).unsqueeze(-2)
                - ll_safe.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            )
            grad_A = torch.exp(log_dA).sum(dim=0)
            grad_A = torch.where(ok.unsqueeze(-1).unsqueeze(-1), grad_A, torch.zeros_like(grad_A))
        else:
            grad_A = torch.zeros((*B, K, K), dtype=dtype, device=device)

        grads = {}
        key_pi = self.resolve_name("initial_probs", self.initial_probs)
        grads[key_pi] = grad_pi
        key_A = self.resolve_name("transition_matrix", self.transition_matrix)
        grads[key_A] = grads[key_A] + grad_A if key_A in grads else grad_A

        if s["any_observed"]:
            obs_time = s["obs_time"]  # (T, *B)
            gamma_obs = torch.where(obs_time.unsqueeze(-1), gamma, torch.zeros_like(gamma))  # (T, *B, K)
            y_eval = s["y_eval"]

            if self._vectorized_emissions:
                em_grads = self.emissions.log_pdf_param_grads(y_eval)
                obs_base = obs_time.unsqueeze(-1)  # (T, *B, 1)
                for name, gradient in em_grads.items():
                    if not isinstance(gradient, torch.Tensor):
                        gradient = torch.as_tensor(gradient, dtype=dtype, device=device)
                    else:
                        gradient = gradient.to(dtype=dtype, device=device)
                    coeff = gamma_obs
                    obs_m = obs_base
                    if gradient.ndim > coeff.ndim:
                        extra = (1,) * (gradient.ndim - coeff.ndim)
                        coeff = coeff.reshape(*coeff.shape, *extra)
                        obs_m = obs_m.reshape(*obs_m.shape, *extra)
                    g_safe = torch.where(obs_m, gradient, torch.zeros_like(gradient))
                    total = (coeff * g_safe).sum(dim=0)
                    grads[name] = grads[name] + total if name in grads else total
            else:
                for k, emission in enumerate(self.emissions):
                    em_grads = emission.log_pdf_param_grads(y_eval)
                    coeff_k = gamma_obs[..., k]  # (T, *B)
                    for name, gradient in em_grads.items():
                        if not isinstance(gradient, torch.Tensor):
                            gradient = torch.as_tensor(gradient, dtype=dtype, device=device)
                        else:
                            gradient = gradient.to(dtype=dtype, device=device)
                        coeff = coeff_k
                        obs_m = obs_time
                        if gradient.ndim > coeff.ndim:
                            extra = (1,) * (gradient.ndim - coeff.ndim)
                            coeff = coeff.reshape(*coeff.shape, *extra)
                            obs_m = obs_m.reshape(*obs_m.shape, *extra)
                        g_safe = torch.where(obs_m, gradient, torch.zeros_like(gradient))
                        total = (coeff * g_safe).sum(dim=0)
                        grads[name] = grads[name] + total if name in grads else total

        return grads

    def log_pdf_grad(self, y):
        if not self.state_space.is_continuous():
            raise _discrete_grad_error()
        s, _, _, _, gamma, ok = self._forward_backward(y)
        y_orig = s["y_orig"]
        T, B, K, E = s["T"], s["B"], s["K"], s["E"]
        ev_shape = s["ev_shape"]
        dtype, device = s["dtype"], s["device"]

        if not s["any_observed"]:
            return torch.zeros(y_orig.shape, dtype=dtype, device=device)

        obs_time = s["obs_time"]  # (T, *B)
        gamma_obs = torch.where(obs_time.unsqueeze(-1), gamma, torch.zeros_like(gamma))  # (T, *B, K)
        y_eval = s["y_eval"]

        if self._vectorized_emissions:
            g_em = self.emissions.log_pdf_grad(y_eval).to(dtype=dtype, device=device)
            obs_g = obs_time.reshape(T, *B, 1, *([1] * E))
            g_safe = torch.where(obs_g, g_em, torch.zeros((), dtype=dtype, device=device))
            grad_time = (gamma_obs.reshape(T, *B, K, *([1] * E)) * g_safe).sum(dim=-(E + 1))
        else:
            obs_g = obs_time.reshape(T, *B, *([1] * E))
            grad_time = torch.zeros((T, *B, *ev_shape), dtype=dtype, device=device)
            for k, emission in enumerate(self.emissions):
                gk = emission.log_pdf_grad(y_eval).to(dtype=dtype, device=device)
                gk_safe = torch.where(obs_g, gk, torch.zeros((), dtype=dtype, device=device))
                grad_time = grad_time + gamma_obs[..., k].reshape(T, *B, *([1] * E)) * gk_safe

        grad = grad_time.movedim(0, -(E + 1))  # (*B, T, *ev_shape)
        return grad.sum_to_size(y_orig.shape) if grad.shape != y_orig.shape else grad

    # ------------------------------------------------------------ filtering, smoothing, decoding
    def filter(self, y):
        r"""Run the forward filter on ``y``.

        Parameters
        ----------
        y : torch.Tensor
            Observations of shape ``(..., T)`` or ``(..., T, *emission_event_shape)``
            (``nan`` for missing entries).

        Returns
        -------
        dict
            ``log_likelihood`` ``(...)``, ``filtered_probs``
            :math:`P(z_t = k \mid y_{0:t})` ``(..., T, K)``, and
            ``predicted_probs`` :math:`P(z_t = k \mid y_{0:t-1})` ``(..., T, K)``.
        """
        s = self._prepare(y)
        ll, log_alpha, ok, log_pred = self._forward(s, keep_predicted=True)
        ok_t = ok.unsqueeze(0).unsqueeze(-1)
        filtered = torch.where(ok_t, torch.exp(_log_normalize(log_alpha, dim=-1)), torch.zeros_like(log_alpha))
        predicted = torch.where(ok_t, torch.exp(_log_normalize(log_pred, dim=-1)), torch.zeros_like(log_pred))
        return {
            "log_likelihood": ll,
            "filtered_probs": filtered.movedim(0, -2),
            "predicted_probs": predicted.movedim(0, -2),
        }

    def smooth(self, y):
        r"""Run the forward-backward smoother on ``y``.

        Parameters
        ----------
        y : torch.Tensor
            Observations of shape ``(..., T)`` or ``(..., T, *emission_event_shape)``
            (``nan`` for missing entries).

        Returns
        -------
        dict
            ``log_likelihood`` ``(...)``, ``smoothed_probs``
            :math:`P(z_t = k \mid y_{0:T-1})` ``(..., T, K)``,
            ``filtered_probs`` ``(..., T, K)``, and ``pairwise_probs``
            :math:`P(z_t = i, z_{t+1} = j \mid y_{0:T-1})` ``(..., T - 1, K, K)``.
        """
        s, ll, log_alpha, log_beta, gamma, ok = self._forward_backward(y)
        T, B, K = s["T"], s["B"], s["K"]
        ok_t = ok.unsqueeze(0).unsqueeze(-1)
        filtered = torch.where(ok_t, torch.exp(_log_normalize(log_alpha, dim=-1)), torch.zeros_like(log_alpha))

        if T > 1:
            log_xi_unnorm = (
                log_alpha[:-1].unsqueeze(-1)
                + s["log_A"].unsqueeze(0)
                + (s["log_B"][1:] + log_beta[1:]).unsqueeze(-2)
            )  # (T - 1, *B, K, K)
            ll_safe = torch.where(ok, ll, torch.zeros_like(ll))
            log_xi = log_xi_unnorm - ll_safe.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            ok_xi = ok.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            xi = torch.where(ok_xi, torch.exp(log_xi), torch.zeros_like(log_xi))
            pairwise = xi.movedim(0, -3)
        else:
            pairwise = torch.empty((*B, 0, K, K), dtype=s["dtype"], device=s["device"])

        return {
            "log_likelihood": ll,
            "smoothed_probs": gamma.movedim(0, -2),
            "filtered_probs": filtered.movedim(0, -2),
            "pairwise_probs": pairwise,
        }

    def viterbi(self, y):
        r"""Compute the MAP state sequence via the Viterbi algorithm.

        Parameters
        ----------
        y : torch.Tensor
            Observations of shape ``(..., T)`` or ``(..., T, *emission_event_shape)``.

        Returns
        -------
        dict
            ``states`` (``torch.long``, shape ``(..., T)``) and ``log_prob``
            :math:`\max_{z_{0:T-1}} \log p(z_{0:T-1}, y_{0:T-1})` ``(...)``.
        """
        s = self._prepare(y)
        log_pi, log_A, log_B = s["log_pi"], s["log_A"], s["log_B"]
        if log_B.device.type == "cpu":
            states_np, lp_np = _viterbi_np(log_pi.detach().numpy(), log_A.detach().numpy(), log_B.detach().numpy())
            log_prob = torch.as_tensor(lp_np, dtype=s["dtype"], device=s["device"])
            ok = s["valid_params"] & torch.isfinite(log_prob)
            log_prob = torch.where(ok, log_prob, torch.full_like(log_prob, -math.inf))
            return {"states": torch.as_tensor(states_np, dtype=torch.long, device=s["device"]), "log_prob": log_prob}

        T = s["T"]
        delta = log_pi + log_B[0]  # (*B, K)
        backpointers = []
        for t in range(1, T):
            scores = delta.unsqueeze(-1) + log_A  # (*B, K_prev, K_next)
            max_scores, argmax = scores.max(dim=-2)  # (*B, K_next)
            delta = max_scores + log_B[t]
            backpointers.append(argmax)

        log_prob, best_last = delta.max(dim=-1)  # (*B,), (*B,)
        ok = s["valid_params"] & torch.isfinite(log_prob)
        log_prob = torch.where(ok, log_prob, torch.full_like(log_prob, -math.inf))

        states = [best_last]
        curr = best_last
        for t in range(T - 2, -1, -1):
            curr = backpointers[t].gather(dim=-1, index=curr.unsqueeze(-1)).squeeze(-1)
            states.append(curr)
        states.reverse()
        return {"states": torch.stack(states, dim=-1).long(), "log_prob": log_prob}

    # ------------------------------------------------------------ posterior & forward simulation
    def sample_states(self, y, n_samples=1):
        r"""Draw exact posterior state trajectories :math:`z_{0:T-1} \mid y_{0:T-1}` via FFBS.

        Parameters
        ----------
        y : torch.Tensor
            Observations of shape ``(..., T)`` or ``(..., T, *emission_event_shape)``.
        n_samples : int, default 1
            Number of state trajectories per batch element.

        Returns
        -------
        torch.Tensor
            State trajectories of shape ``(n_samples, *batch_shape, T)`` (``torch.long``).
        """
        n_samples = int(n_samples)
        if n_samples < 1:
            raise ValueError(f"n_samples must be at least 1; got {n_samples}.")
        s = self._prepare(y)
        _, log_alpha, ok, _ = self._forward(s, keep_predicted=False)
        if not bool(ok.all()):
            raise ValueError("Cannot sample states when the marginal likelihood of y is zero (-inf).")

        T, B, K = s["T"], s["B"], s["K"]
        log_A_T = s["log_A"].transpose(-2, -1).unsqueeze(0).expand(n_samples, *B, K, K)

        p_last = torch.exp(_log_normalize(log_alpha[-1], dim=-1))  # (*B, K)
        z = _sample_categorical_probs(p_last.unsqueeze(0).expand(n_samples, *B, K))  # (n_samples, *B)
        states = [z]

        for t in range(T - 2, -1, -1):
            idx = z.unsqueeze(-1).unsqueeze(-1).expand(n_samples, *B, 1, K)
            log_A_col = log_A_T.gather(dim=-2, index=idx).squeeze(-2)  # (n_samples, *B, K)
            log_w = log_alpha[t].unsqueeze(0) + log_A_col
            z = _sample_categorical_probs(torch.exp(_log_normalize(log_w, dim=-1)))
            states.append(z)

        states.reverse()
        return torch.stack(states, dim=-1).long()

    def _sample_emissions_for_states(self, states, B, dtype, device):
        """Sample observations ``(n_samples, *B, steps, *ev_shape)`` given ``states`` ``(n_samples, *B, steps)``."""
        n_samples = states.shape[0]
        steps = states.shape[-1]
        K = self.n_states
        ev_shape = self.emission_event_shape
        E = len(ev_shape)

        if steps == 0:
            return torch.empty((n_samples, *B, 0, *ev_shape), dtype=dtype, device=device)

        total_draws = n_samples * steps
        if self._vectorized_emissions:
            em_batch = tuple(self.emissions.batch_shape)
            raw = self.emissions.sample(total_draws)
            if len(em_batch) == 0:
                draws = raw.reshape(n_samples, steps, *ev_shape)
                draws = draws.reshape(n_samples, *([1] * len(B)), steps, 1, *ev_shape).expand(
                    n_samples, *B, steps, K, *ev_shape
                )
            else:
                em_b = em_batch[:-1]
                k_dim = em_batch[-1]
                draws = raw.reshape(n_samples, steps, *em_b, k_dim, *ev_shape)
                draws = draws.movedim(1, 1 + len(em_b))  # (n_samples, *em_b, steps, k_dim, *ev_shape)
                missing = len(B) - len(em_b)
                draws = draws.reshape(n_samples, *([1] * missing), *em_b, steps, k_dim, *ev_shape)
                draws = draws.expand(n_samples, *B, steps, K, *ev_shape)
        else:
            per_state = []
            for e in self.emissions:
                ek_b = tuple(e.batch_shape)
                raw = e.sample(total_draws).reshape(n_samples, steps, *ek_b, *ev_shape)
                raw = raw.movedim(1, 1 + len(ek_b))  # (n_samples, *ek_b, steps, *ev_shape)
                missing = len(B) - len(ek_b)
                raw = raw.reshape(n_samples, *([1] * missing), *ek_b, steps, *ev_shape)
                per_state.append(raw.expand(n_samples, *B, steps, *ev_shape))
            out_dtype = per_state[0].dtype
            for t in per_state[1:]:
                out_dtype = torch.promote_types(out_dtype, t.dtype)
            draws = torch.stack([t.to(dtype=out_dtype, device=device) for t in per_state], dim=-(E + 1))

        idx = states.reshape(n_samples, *B, steps, 1, *([1] * E)).expand(n_samples, *B, steps, 1, *ev_shape)
        return draws.gather(dim=-(E + 1), index=idx.to(device=draws.device)).squeeze(-(E + 1))

    def _simulate_markov_chain(self, init_probs, A, steps, n_samples):
        """Simulate ``steps`` discrete Markov states of shape ``(n_samples, *B, steps)``."""
        B = init_probs.shape[:-1]
        K = init_probs.shape[-1]
        if steps == 0:
            return torch.empty((n_samples, *B, 0), dtype=torch.long, device=init_probs.device)

        A_exp = A.unsqueeze(0).expand(n_samples, *B, K, K)
        z = _sample_categorical_probs(init_probs.unsqueeze(0).expand(n_samples, *B, K))
        states = [z]
        for _ in range(1, steps):
            idx = z.unsqueeze(-1).unsqueeze(-1).expand(n_samples, *B, 1, K)
            row = A_exp.gather(dim=-2, index=idx).squeeze(-2)
            z = _sample_categorical_probs(row)
            states.append(z)
        return torch.stack(states, dim=-1).long()

    def sample(self, n_samples=1, _reparametrization_trick_grad=False):
        r"""Simulate unconditional observation sequences of length ``n_steps``.

        Returns a tensor of shape ``(n_samples, *batch_shape, n_steps, *emission_event_shape)``.
        """
        if _reparametrization_trick_grad:
            raise self._no_reparam()
        n_samples = int(n_samples)
        if n_samples < 1:
            raise ValueError(f"n_samples must be at least 1; got {n_samples}.")
        steps = self._length()
        pi, A = _as_float(self.initial_probs, self.transition_matrix)
        K = pi.shape[-1]
        B = self.batch_shape
        pi = pi.expand(*B, K)
        A = A.expand(*B, K, K)
        states = self._simulate_markov_chain(pi, A, steps, n_samples)
        return self._sample_emissions_for_states(states, B, pi.dtype, pi.device)

    def forecast(self, y, steps, n_samples=1):
        r"""Simulate future hidden states and observations given ``y``.

        Parameters
        ----------
        y : torch.Tensor
            Observations of shape ``(..., T)`` or ``(..., T, *emission_event_shape)``.
        steps : int
            Forecast horizon (non-negative).
        n_samples : int, default 1
            Number of simulated futures per batch element.

        Returns
        -------
        dict
            ``states`` ``(n_samples, *batch_shape, steps)`` (``torch.long``) and
            ``observations`` ``(n_samples, *batch_shape, steps, *emission_event_shape)``.
        """
        steps = int(steps)
        n_samples = int(n_samples)
        if steps < 0:
            raise ValueError(f"steps must be non-negative; got {steps}.")
        if n_samples < 1:
            raise ValueError(f"n_samples must be at least 1; got {n_samples}.")

        s = self._prepare(y)
        _, log_alpha, ok, _ = self._forward(s, keep_predicted=False)
        if not bool(ok.all()):
            raise ValueError("Cannot forecast when the marginal likelihood of y is zero (-inf).")

        B, dtype, device = s["B"], s["dtype"], s["device"]
        p_last = torch.exp(_log_normalize(log_alpha[-1], dim=-1))  # (*B, K)
        A_norm = s["A"] / s["A"].sum(dim=-1, keepdim=True).clamp(min=torch.finfo(dtype).tiny)
        p_first_future = (p_last.unsqueeze(-2) @ A_norm).squeeze(-2)  # (*B, K)

        future_states = self._simulate_markov_chain(p_first_future, A_norm, steps, n_samples)
        future_obs = self._sample_emissions_for_states(future_states, B, dtype, device)
        return {"states": future_states, "observations": future_obs}
