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
    """

    def __init__(self, gradient, step_size=1e-3, decay_rate=0.0, decay_steps=1.0, clip_norm=None):
        self.gradient = gradient
        self.step_size = _validate_positive("step_size", step_size)
        self.decay_rate = _validate_non_negative("decay_rate", decay_rate)
        self.decay_steps = _validate_positive("decay_steps", decay_steps)
        self.clip_norm = None if clip_norm is None else _validate_positive("clip_norm", clip_norm)
        self.m = 0
        self.last_stats = {}

    def init_sampler(self):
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
    """

    def __init__(self, gradient, step_size=1e-2, friction=0.05, num_leapfrog=1, decay_rate=0.0, decay_steps=1.0, clip_norm=None):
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
        self.v = None
        self.m = 0
        self.last_stats = {}

    def init_sampler(self):
        self.v = None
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

    def __init__(self, gradient, n_chains, step_size=1e-3, decay_rate=0.0, decay_steps=1.0, clip_norm=None):
        self.gradient = gradient
        self.n_chains = int(n_chains)
        self.step_size = _validate_positive("step_size", step_size)
        self.decay_rate = _validate_non_negative("decay_rate", decay_rate)
        self.decay_steps = _validate_positive("decay_steps", decay_steps)
        self.clip_norm = None if clip_norm is None else _validate_positive("clip_norm", clip_norm)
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

    def __init__(self, gradient, n_chains, step_size=1e-2, friction=0.05, num_leapfrog=1, decay_rate=0.0, decay_steps=1.0, clip_norm=None):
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
        self.v = None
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
            safe_grad = torch.where(ok.unsqueeze(-1), grad, torch.zeros_like(grad))
            safe_grad = _clip_grad_batched(safe_grad, self.clip_norm)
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
