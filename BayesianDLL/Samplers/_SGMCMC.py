"""Stochastic-gradient MCMC samplers: SGLD and SGHMC.

Both samplers target continuous unconstrained parameters using only the
(possibly minibatch-estimated) gradient of the log posterior, without a
Metropolis-Hastings accept/reject step:

* :class:`SGLD` (Welling & Teh, 2011) performs Langevin updates

  .. math::

      \\theta_{t+1} = \\theta_t + \\frac{\\epsilon_t}{2}\\,\\widehat{\\nabla}\\log p(\\theta_t)
      + \\sqrt{\\epsilon_t}\\,\\xi_t, \\qquad \\xi_t \\sim \\mathcal{N}(0, I).

* :class:`SGHMC` (Chen, Fox & Guestrin, 2014) adds momentum :math:`v` with
  friction :math:`\\alpha \\in (0, 1]` that dissipates minibatch gradient noise

  .. math::

      v_{k+1} = (1 - \\alpha)\\,v_k + \\epsilon_t^2\\,\\widehat{\\nabla}\\log p(\\theta_k)
      + \\sqrt{2\\alpha}\\,\\epsilon_t\\,\\xi_k, \\qquad
      \\theta_{k+1} = \\theta_k + v_{k+1}.

Both support optional polynomial step-size decay
:math:`\\epsilon_t = \\epsilon_0 (1 + t / \\text{decay\\_steps})^{-\\gamma}` and
L2 gradient clipping for stability on neural networks.
"""

import math
import operator

import torch


def _validate_positive(name, value):
    value = float(value)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
    return value


def _validate_non_negative(name, value):
    value = float(value)
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be a non-negative finite number, got {value!r}.")
    return value


def _validate_unit_interval(name, value):
    value = float(value)
    if not (math.isfinite(value) and 0.0 < value < 1.0):
        raise ValueError(f"{name} must be in (0, 1), got {value!r}.")
    return value


def _clip_grad(grad, clip_norm):
    if clip_norm is None:
        return grad
    norm = torch.linalg.norm(grad)
    if norm > clip_norm:
        return grad * (clip_norm / (norm + 1e-12))
    return grad


def _clip_grad_batched(grad, clip_norm):
    if clip_norm is None:
        return grad
    norms = torch.linalg.norm(grad, dim=-1, keepdim=True)
    scale = torch.clamp(clip_norm / (norms + 1e-12), max=1.0)
    return grad * scale


class SGLD:
    """Stochastic Gradient Langevin Dynamics sampler (Welling & Teh, 2011).

    Parameters
    ----------
    gradient : callable
        Maps a flat unconstrained state tensor ``theta`` to an unbiased
        (full-batch or minibatch-scaled) estimate of ``grad log p(theta)``.
    step_size : float, default 1e-3
        Initial Langevin step size :math:`\\epsilon_0 > 0`.
    decay_rate : float, default 0.0
        Polynomial decay exponent :math:`\\gamma \\ge 0` in
        :math:`\\epsilon_t = \\epsilon_0 (1 + t / \\text{decay\\_steps})^{-\\gamma}`.
        ``0.0`` keeps the step size constant; values in ``(0.5, 1]`` satisfy
        the Robbins-Monro conditions.
    decay_steps : float, default 1.0
        Step-count scale of the polynomial decay schedule.
    clip_norm : float, optional
        If given, clips the L2 norm of the stochastic gradient to ``clip_norm``
        before applying the update.
    precondition : bool, default False
        If ``True``, enables diagonal RMSprop preconditioning (pSGLD,
        Li et al., 2016). The diagonal preconditioner
        :math:`G = \\mathrm{diag}((\\sqrt{s} + \\delta)^{-1})` is adapted from
        squared stochastic gradients during warmup and frozen during sampling
        so the Markov chain remains time-homogeneous with zero drift bias.
    precondition_decay : float, default 0.99
        Exponential moving average decay :math:`\\beta \\in (0, 1)` used to
        track squared gradients when ``precondition=True``.
    precondition_eps : float, default 1e-2
        Stability floor :math:`\\delta > 0` added to :math:`\\sqrt{s}` when
        forming the diagonal preconditioner (bounds maximum noise amplification
        on near-zero-gradient coordinates to :math:`1 / \\delta`).
    """

    def __init__(
        self,
        gradient,
        step_size=1e-3,
        decay_rate=0.0,
        decay_steps=1.0,
        clip_norm=None,
        precondition=False,
        precondition_decay=0.99,
        precondition_eps=1e-2,
    ):
        self.gradient = gradient
        self.step_size = _validate_positive("step_size", step_size)
        self.decay_rate = _validate_non_negative("decay_rate", decay_rate)
        self.decay_steps = _validate_positive("decay_steps", decay_steps)
        self.clip_norm = None if clip_norm is None else _validate_positive("clip_norm", clip_norm)
        self.precondition = bool(precondition)
        self.precondition_decay = _validate_unit_interval("precondition_decay", precondition_decay)
        self.precondition_eps = _validate_positive("precondition_eps", precondition_eps)
        self._s = None
        self.m = 0
        self.last_stats = {}

    def init_sampler(self):
        self._s = None
        self.m = 0

    def _current_step_size(self):
        if self.decay_rate == 0.0:
            return self.step_size
        return self.step_size * (1.0 + self.m / self.decay_steps) ** (-self.decay_rate)

    def step(self, theta, warmup=False):
        eps = self._current_step_size()
        grad = self.gradient(theta)
        self.m += 1
        if not bool(torch.isfinite(grad).all()):
            self.last_stats = {"step_size": float(eps), "accept_stat": 0.0, "accepted": 0.0, "diverging": 1.0}
            return theta, eps, 0.0, True

        grad = _clip_grad(grad, self.clip_norm)
        if self.precondition:
            g_sq = grad * grad
            if not bool(torch.isfinite(g_sq).all()):
                self.last_stats = {"step_size": float(eps), "accept_stat": 0.0, "accepted": 0.0, "diverging": 1.0}
                return theta, eps, 0.0, True
            if self._s is None or self._s.shape != theta.shape or self._s.device != theta.device or self._s.dtype != theta.dtype:
                self._s = g_sq.clone()
            elif warmup:
                beta = self.precondition_decay
                self._s = beta * self._s + (1.0 - beta) * g_sq
            G = 1.0 / (self._s.sqrt() + self.precondition_eps)
            new_theta = theta + 0.5 * eps * G * grad + (eps * G).sqrt() * torch.randn_like(theta)
        else:
            new_theta = theta + 0.5 * eps * grad + math.sqrt(eps) * torch.randn_like(theta)

        if not bool(torch.isfinite(new_theta).all()):
            self.last_stats = {"step_size": float(eps), "accept_stat": 0.0, "accepted": 0.0, "diverging": 1.0}
            return theta, eps, 0.0, True

        self.last_stats = {"step_size": float(eps), "accept_stat": 1.0, "accepted": 1.0, "diverging": 0.0}
        return new_theta, eps, 1.0, False


class SGHMC:
    """Stochastic Gradient Hamiltonian Monte Carlo sampler (Chen, Fox & Guestrin, 2014).

    Uses the rescaled velocity formulation :math:`v = \\epsilon p` with
    friction :math:`\\alpha \\in (0, 1]`:

    .. math::

        v \\leftarrow (1 - \\alpha)\\,v + \\epsilon^2\\,\\widehat{\\nabla}\\log p(\\theta)
        + \\sqrt{2\\alpha}\\,\\epsilon\\,\\xi, \\qquad
        \\theta \\leftarrow \\theta + v,

    repeated ``num_leapfrog`` times per MCMC draw.

    Parameters
    ----------
    gradient : callable
        Maps a flat unconstrained state tensor ``theta`` to an unbiased
        (full-batch or minibatch-scaled) estimate of ``grad log p(theta)``.
    step_size : float, default 1e-2
        Initial Hamiltonian step size :math:`\\epsilon_0 > 0`.
    friction : float, default 0.05
        Friction / momentum decay parameter :math:`\\alpha \\in (0, 1]`.
        Smaller values give stronger momentum (faster mixing, higher risk of
        instability if ``step_size`` is too large); ``1.0`` reduces to
        overdamped Langevin dynamics.
    num_leapfrog : int, default 1
        Number of SGHMC integration sub-steps per recorded draw.
    decay_rate : float, default 0.0
        Polynomial decay exponent :math:`\\gamma \\ge 0` on ``step_size``.
    decay_steps : float, default 1.0
        Step-count scale of the polynomial decay schedule.
    clip_norm : float, optional
        If given, clips the L2 norm of the stochastic gradient to ``clip_norm``.
    precondition : bool, default False
        If ``True``, enables Scale-Adapted SGHMC (Springenberg et al., 2016):
        during warmup, estimates a diagonal inverse mass matrix
        :math:`M^{-1} = \\mathrm{diag}((\\sqrt{s} + \\delta)^{-1})` and empirical
        minibatch gradient variance :math:`\\hat{v} = \\max(s - m^2, 0)` using an
        adaptive exponential window, then freezes both after warmup. The
        empirical noise estimate cancels excess minibatch gradient variance and
        raises per-coordinate friction when needed to preserve the
        fluctuation-dissipation balance.
    precondition_eps : float, default 1e-2
        Stability floor :math:`\\delta > 0` added to :math:`\\sqrt{s}` when
        forming the diagonal mass matrix (bounds maximum amplification on
        near-zero-gradient coordinates to :math:`1 / \\delta`).
    """

    def __init__(
        self,
        gradient,
        step_size=1e-2,
        friction=0.05,
        num_leapfrog=1,
        decay_rate=0.0,
        decay_steps=1.0,
        clip_norm=None,
        precondition=False,
        precondition_eps=1e-2,
    ):
        self.gradient = gradient
        self.step_size = _validate_positive("step_size", step_size)
        friction = float(friction)
        if not (math.isfinite(friction) and 0.0 < friction <= 1.0):
            raise ValueError(f"friction must be in (0, 1], got {friction!r}.")
        self.friction = friction
        if isinstance(num_leapfrog, bool):
            raise ValueError(f"num_leapfrog must be a positive integer, got {num_leapfrog!r}.")
        try:
            n_steps = operator.index(num_leapfrog)
        except TypeError as err:
            raise ValueError(f"num_leapfrog must be a positive integer, got {num_leapfrog!r}.") from err
        if n_steps < 1:
            raise ValueError(f"num_leapfrog must be at least 1, got {num_leapfrog!r}.")
        self.num_leapfrog = n_steps
        self.decay_rate = _validate_non_negative("decay_rate", decay_rate)
        self.decay_steps = _validate_positive("decay_steps", decay_steps)
        self.clip_norm = None if clip_norm is None else _validate_positive("clip_norm", clip_norm)
        self.precondition = bool(precondition)
        self.precondition_eps = _validate_positive("precondition_eps", precondition_eps)
        self.v = None
        self._g_mean = None
        self._g_sq = None
        self._tau = None
        self.m = 0
        self.last_stats = {}

    def init_sampler(self):
        self.v = None
        self._g_mean = None
        self._g_sq = None
        self._tau = None
        self.m = 0

    def _current_step_size(self):
        if self.decay_rate == 0.0:
            return self.step_size
        return self.step_size * (1.0 + self.m / self.decay_steps) ** (-self.decay_rate)

    def step(self, theta, warmup=False):
        eps = self._current_step_size()
        if self.v is None or self.v.shape != theta.shape or self.v.device != theta.device or self.v.dtype != theta.dtype:
            self.v = torch.zeros_like(theta)

        cur_theta = theta
        cur_v = self.v
        noise_scale = math.sqrt(2.0 * self.friction) * eps
        eps_sq = eps * eps
        keep = 1.0 - self.friction
        diverging = False

        for _ in range(self.num_leapfrog):
            grad = self.gradient(cur_theta)
            if not bool(torch.isfinite(grad).all()):
                diverging = True
                break
            grad = _clip_grad(grad, self.clip_norm)
            if self.precondition:
                g_sq = grad * grad
                if not bool(torch.isfinite(g_sq).all()):
                    diverging = True
                    break
                if (
                    self._g_sq is None
                    or self._g_sq.shape != theta.shape
                    or self._g_sq.device != theta.device
                    or self._g_sq.dtype != theta.dtype
                ):
                    self._g_mean = grad.clone()
                    self._g_sq = g_sq.clone()
                    self._tau = torch.ones_like(theta)
                elif warmup:
                    inv_tau = 1.0 / self._tau
                    new_mean = (1.0 - inv_tau) * self._g_mean + inv_tau * grad
                    new_sq = (1.0 - inv_tau) * self._g_sq + inv_tau * g_sq
                    ratio = torch.clamp((new_mean * new_mean) / (new_sq + 1e-12), min=0.0, max=1.0)
                    new_tau = (1.0 - ratio) * self._tau + 1.0
                    if bool(torch.isfinite(new_mean).all() and torch.isfinite(new_sq).all() and torch.isfinite(new_tau).all()):
                        self._g_mean = new_mean
                        self._g_sq = new_sq
                        self._tau = new_tau
                v_hat = torch.clamp(self._g_sq - self._g_mean * self._g_mean, min=0.0)
                M_inv = 1.0 / (self._g_sq.sqrt() + self.precondition_eps)
                b_term = 0.5 * eps_sq * M_inv * v_hat
                alpha_eff = torch.clamp(b_term, min=self.friction, max=1.0)
                noise_var = torch.clamp(eps_sq * M_inv * (2.0 * alpha_eff - 2.0 * b_term), min=0.0)
                cur_v = (1.0 - alpha_eff) * cur_v + eps_sq * M_inv * grad + noise_var.sqrt() * torch.randn_like(cur_theta)
            else:
                cur_v = keep * cur_v + eps_sq * grad + noise_scale * torch.randn_like(cur_theta)
            cur_theta = cur_theta + cur_v
            if not bool(torch.isfinite(cur_theta).all()):
                diverging = True
                break

        self.m += 1
        if diverging:
            self.v = torch.zeros_like(theta)
            self.last_stats = {"step_size": float(eps), "accept_stat": 0.0, "accepted": 0.0, "diverging": 1.0}
            return theta, eps, 0.0, True

        self.v = cur_v
        self.last_stats = {"step_size": float(eps), "accept_stat": 1.0, "accepted": 1.0, "diverging": 0.0}
        return cur_theta, eps, 1.0, False


class VectorizedSGLD:
    """Vectorized :class:`SGLD` stepping ``n_chains`` chains simultaneously."""

    def __init__(
        self,
        gradient,
        n_chains,
        step_size=1e-3,
        decay_rate=0.0,
        decay_steps=1.0,
        clip_norm=None,
        precondition=False,
        precondition_decay=0.99,
        precondition_eps=1e-2,
    ):
        self.gradient = gradient
        self.n_chains = int(n_chains)
        self.step_size = _validate_positive("step_size", step_size)
        self.decay_rate = _validate_non_negative("decay_rate", decay_rate)
        self.decay_steps = _validate_positive("decay_steps", decay_steps)
        self.clip_norm = None if clip_norm is None else _validate_positive("clip_norm", clip_norm)
        self.precondition = bool(precondition)
        self.precondition_decay = _validate_unit_interval("precondition_decay", precondition_decay)
        self.precondition_eps = _validate_positive("precondition_eps", precondition_eps)
        self._s = None
        self.m = 0
        self.last_stats = {}

    def _current_step_size(self):
        if self.decay_rate == 0.0:
            return self.step_size
        return self.step_size * (1.0 + self.m / self.decay_steps) ** (-self.decay_rate)

    def step(self, theta, warmup=False):
        eps = self._current_step_size()
        grad = self.gradient(theta)
        self.m += 1
        finite_grad = torch.isfinite(grad).all(dim=-1)
        safe_grad = torch.where(finite_grad.unsqueeze(-1), grad, torch.zeros_like(grad))
        safe_grad = _clip_grad_batched(safe_grad, self.clip_norm)
        if self.precondition:
            g_sq = safe_grad * safe_grad
            finite_sq = finite_grad & torch.isfinite(g_sq).all(dim=-1)
            mask = finite_sq.unsqueeze(-1)
            safe_g_sq = torch.where(mask, g_sq, torch.ones_like(g_sq))
            if self._s is None or self._s.shape != theta.shape or self._s.device != theta.device or self._s.dtype != theta.dtype:
                self._s = safe_g_sq.clone()
            elif warmup:
                beta = self.precondition_decay
                updated = beta * self._s + (1.0 - beta) * safe_g_sq
                self._s = torch.where(mask & torch.isfinite(updated).all(dim=-1, keepdim=True), updated, self._s)
            G = 1.0 / (self._s.sqrt() + self.precondition_eps)
            proposal = theta + 0.5 * eps * G * safe_grad + (eps * G).sqrt() * torch.randn_like(theta)
            finite_grad = finite_sq
        else:
            proposal = theta + 0.5 * eps * safe_grad + math.sqrt(eps) * torch.randn_like(theta)
        ok = finite_grad & torch.isfinite(proposal).all(dim=-1)
        new_theta = torch.where(ok.unsqueeze(-1), proposal, theta)

        step_vec = torch.full((self.n_chains,), eps, dtype=theta.dtype, device=theta.device)
        acc_vec = ok.to(theta.dtype)
        div_vec = ~ok
        self.last_stats = {
            "step_size": step_vec,
            "accept_stat": acc_vec,
            "accepted": acc_vec,
            "diverging": div_vec.to(theta.dtype),
        }
        return new_theta, step_vec, acc_vec, div_vec


class VectorizedSGHMC:
    """Vectorized :class:`SGHMC` stepping ``n_chains`` chains simultaneously."""

    def __init__(
        self,
        gradient,
        n_chains,
        step_size=1e-2,
        friction=0.05,
        num_leapfrog=1,
        decay_rate=0.0,
        decay_steps=1.0,
        clip_norm=None,
        precondition=False,
        precondition_eps=1e-2,
    ):
        self.gradient = gradient
        self.n_chains = int(n_chains)
        self.step_size = _validate_positive("step_size", step_size)
        friction = float(friction)
        if not (math.isfinite(friction) and 0.0 < friction <= 1.0):
            raise ValueError(f"friction must be in (0, 1], got {friction!r}.")
        self.friction = friction
        if isinstance(num_leapfrog, bool):
            raise ValueError(f"num_leapfrog must be a positive integer, got {num_leapfrog!r}.")
        try:
            n_steps = operator.index(num_leapfrog)
        except TypeError as err:
            raise ValueError(f"num_leapfrog must be a positive integer, got {num_leapfrog!r}.") from err
        if n_steps < 1:
            raise ValueError(f"num_leapfrog must be at least 1, got {num_leapfrog!r}.")
        self.num_leapfrog = n_steps
        self.decay_rate = _validate_non_negative("decay_rate", decay_rate)
        self.decay_steps = _validate_positive("decay_steps", decay_steps)
        self.clip_norm = None if clip_norm is None else _validate_positive("clip_norm", clip_norm)
        self.precondition = bool(precondition)
        self.precondition_eps = _validate_positive("precondition_eps", precondition_eps)
        self.v = None
        self._g_mean = None
        self._g_sq = None
        self._tau = None
        self.m = 0
        self.last_stats = {}

    def _current_step_size(self):
        if self.decay_rate == 0.0:
            return self.step_size
        return self.step_size * (1.0 + self.m / self.decay_steps) ** (-self.decay_rate)

    def step(self, theta, warmup=False):
        eps = self._current_step_size()
        if self.v is None or self.v.shape != theta.shape or self.v.device != theta.device or self.v.dtype != theta.dtype:
            self.v = torch.zeros_like(theta)

        cur_theta = theta
        cur_v = self.v
        ok = torch.ones(self.n_chains, dtype=torch.bool, device=theta.device)
        noise_scale = math.sqrt(2.0 * self.friction) * eps
        eps_sq = eps * eps
        keep = 1.0 - self.friction

        for _ in range(self.num_leapfrog):
            grad = self.gradient(cur_theta)
            finite_grad = torch.isfinite(grad).all(dim=-1)
            ok = ok & finite_grad
            mask = ok.unsqueeze(-1)
            safe_grad = torch.where(mask, grad, torch.zeros_like(grad))
            safe_grad = _clip_grad_batched(safe_grad, self.clip_norm)
            if self.precondition:
                g_sq = safe_grad * safe_grad
                ok = ok & torch.isfinite(g_sq).all(dim=-1)
                mask = ok.unsqueeze(-1)
                safe_g_sq = torch.where(mask, g_sq, torch.ones_like(g_sq))
                safe_g_mean = torch.where(mask, safe_grad, torch.zeros_like(safe_grad))
                if (
                    self._g_sq is None
                    or self._g_sq.shape != theta.shape
                    or self._g_sq.device != theta.device
                    or self._g_sq.dtype != theta.dtype
                ):
                    self._g_mean = safe_g_mean.clone()
                    self._g_sq = safe_g_sq.clone()
                    self._tau = torch.ones_like(theta)
                elif warmup:
                    inv_tau = 1.0 / self._tau
                    new_mean = (1.0 - inv_tau) * self._g_mean + inv_tau * safe_g_mean
                    new_sq = (1.0 - inv_tau) * self._g_sq + inv_tau * safe_g_sq
                    ratio = torch.clamp((new_mean * new_mean) / (new_sq + 1e-12), min=0.0, max=1.0)
                    new_tau = (1.0 - ratio) * self._tau + 1.0
                    stat_ok = mask & torch.isfinite(new_mean).all(dim=-1, keepdim=True) & torch.isfinite(new_sq).all(dim=-1, keepdim=True) & torch.isfinite(new_tau).all(dim=-1, keepdim=True)
                    self._g_mean = torch.where(stat_ok, new_mean, self._g_mean)
                    self._g_sq = torch.where(stat_ok, new_sq, self._g_sq)
                    self._tau = torch.where(stat_ok, new_tau, self._tau)
                v_hat = torch.clamp(self._g_sq - self._g_mean * self._g_mean, min=0.0)
                M_inv = 1.0 / (self._g_sq.sqrt() + self.precondition_eps)
                b_term = 0.5 * eps_sq * M_inv * v_hat
                alpha_eff = torch.clamp(b_term, min=self.friction, max=1.0)
                noise_var = torch.clamp(eps_sq * M_inv * (2.0 * alpha_eff - 2.0 * b_term), min=0.0)
                next_v = (1.0 - alpha_eff) * cur_v + eps_sq * M_inv * safe_grad + noise_var.sqrt() * torch.randn_like(cur_theta)
            else:
                next_v = keep * cur_v + eps_sq * safe_grad + noise_scale * torch.randn_like(cur_theta)
            next_theta = cur_theta + next_v
            ok = ok & torch.isfinite(next_theta).all(dim=-1)
            cur_v = torch.where(ok.unsqueeze(-1), next_v, cur_v)
            cur_theta = torch.where(ok.unsqueeze(-1), next_theta, cur_theta)

        self.m += 1
        new_theta = torch.where(ok.unsqueeze(-1), cur_theta, theta)
        self.v = torch.where(ok.unsqueeze(-1), cur_v, torch.zeros_like(cur_v))

        step_vec = torch.full((self.n_chains,), eps, dtype=theta.dtype, device=theta.device)
        acc_vec = ok.to(theta.dtype)
        div_vec = ~ok
        self.last_stats = {
            "step_size": step_vec,
            "accept_stat": acc_vec,
            "accepted": acc_vec,
            "diverging": div_vec.to(theta.dtype),
        }
        return new_theta, step_vec, acc_vec, div_vec
