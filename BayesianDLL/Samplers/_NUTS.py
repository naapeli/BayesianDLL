import torch
import math
from collections import namedtuple

from ._metrics import (cast_metric, check_metric, dense_inverse_metric, low_rank_inverse_metric, low_rank_momentum,
                       low_rank_valid, low_rank_velocity, metric_kind, needs_draws, resolve_metric, shrinkage_inverse_metric)


Tree = namedtuple("Tree", ["theta_minus", "r_minus", "grad_minus", "theta_plus", "r_plus", "grad_plus", "theta_prime", "grad_prime", "log_prob_prime", "n_prime", "s_prime", "alpha_prime", "n_prime_alpha", "diverging", "r_prime"])

def _dot(a, b):
    """Dot product that works for any-shape tensors (flattened)."""
    return (a * b).sum()

def _adaptation_windows(warmup_length, init_buffer=75, term_buffer=50, base_window=25):
    """Return the iterations that end a metric-adaptation window.

    Follows Stan's windowed adaptation: a fast initial buffer that only adapts
    the step size, a sequence of doubling slow windows in which the (diagonal
    or dense) metric is estimated, and a terminal buffer where only the step
    size is adapted to the final metric. The defaults are Stan's 75 / 25 / 50
    iterations; when they do not fit, the buffers become 15% and 10% of the
    warmup and the first window the remaining 75%. A window is stretched to
    the terminal buffer when the next, doubled, window would not fit.
    Returns ``(start, ends)``, where ``start`` is the first iteration of the
    first slow window and ``ends`` contains the last iteration of each slow
    window; ``(None, [])`` for fewer than 20 warmup iterations.
    """
    if warmup_length < 20:
        return None, []
    if init_buffer + base_window + term_buffer > warmup_length:
        init_buffer = int(0.15 * warmup_length)
        term_buffer = int(0.1 * warmup_length)
        base_window = warmup_length - init_buffer - term_buffer
    slow_end = warmup_length - term_buffer
    ends = []
    window = base_window
    start = init_buffer
    while start < slow_end:
        end = start + window
        # Stretch the last window to the terminal buffer instead of leaving a
        # window that is too short to give a useful variance estimate.
        if end + 2 * window > slow_end:
            end = slow_end
        ends.append(end - 1)
        start = end
        window *= 2
    return init_buffer, ends


class NUTS:
    """No-U-Turn sampler with dual-averaging step size and windowed metric adaptation.

    This is the slice-sampling NUTS of Hoffman and Gelman (2014, Algorithm 3
    with the adaptation of Algorithm 6), not the multinomial variant of
    current Stan: a slice level ``log u = H_0 + log U(0, 1)`` is drawn (with
    the log joint ``H = log p(theta) - r^T M^{-1} r / 2``), the trajectory is
    doubled forwards or backwards at random, a point is chosen uniformly
    among the slice-admissible leaves inside each subtree and, when a subtree
    is merged into the trajectory, accepted with probability
    ``min(1, n_subtree / n_trajectory)`` (biased progressive sampling).
    Doubling stops at a U-turn, ``(theta_+ - theta_-) . M^{-1} r_± < 0``, at a
    divergence, or after ``max_depth`` doublings, i.e. at most
    ``2**max_depth - 1`` leapfrog steps per iteration.

    Step size: dual averaging (Hoffman and Gelman, 2014, Section 3.2) of the
    acceptance statistic ``alpha``, the mean of ``min(1, exp(H' - H_0))`` over
    all leapfrog states of the trajectory (as in Stan), with
    ``mu = log(10 eps_0)`` and, at warmup iteration ``m``,
    ``H_bar <- (1 - 1/(m + t0)) H_bar + (delta - alpha)/(m + t0)``,
    ``log eps = mu - sqrt(m)/gamma * H_bar``,
    ``log eps_bar <- m^-kappa log eps + (1 - m^-kappa) log eps_bar``. Every
    iteration after warmup (from the first call with ``warmup=False`` on,
    including that one) uses the averaged step size ``eps_bar``; without any
    warmup the heuristic initial step size is kept. ``eps_0`` comes from
    the doubling/halving heuristic of Hoffman and Gelman (Algorithm 4).

    Metric: Stan's windowed adaptation (see :func:`_adaptation_windows`): the
    draws of each slow window (and, for ``"low_rank"``, their gradients)
    give a new inverse metric at the window's end and the step size
    adaptation restarts. Until the first window ends the identity is used.
    ``"diag"`` and ``"dense"`` use Welford's running mean and covariance
    ``M2 / (n - 1)`` (regularised as ``n/(n + 5) * Sigma + 1e-3 * 5/(n + 5) * I``);
    the estimators of the other options are in :mod:`BayesianDLL.Samplers._metrics`.
    Dense momenta are drawn as ``L^{-T} z`` with ``M^{-1} = L L^T``; if the
    Cholesky factorisation of a dense estimate fails, the previous metric is
    kept.

    Parameters
    ----------
    log_target : callable
        Maps the unconstrained position ``theta`` to a scalar log density tensor.
    gradient : callable
        Maps ``theta`` to the gradient of ``log_target``, a tensor of ``theta``'s shape.
    inverse_transformation : callable
        Map from the unconstrained to the constrained space. Stored for the
        caller; the sampler does not use it.
    delta : float, default 0.8
        Target mean acceptance statistic of the step-size adaptation (as in
        Stan, PyMC and NumPyro); raise it (e.g. to 0.9 or 0.95) for smaller
        steps when there are divergences.
    gamma, t0, kappa : float, default 0.05, 10, 0.75
        Dual-averaging constants (shrinkage, iteration offset, and the decay
        exponent of the averaging weights).
    step_size_bar, H_bar : float, default 1, 0
        Initial values of the averaged step size and of the running mean of
        ``delta - alpha``; restored at every restart of the adaptation.
    max_depth : int, default 10
        Maximal number of trajectory doublings.
    min_step_size, max_step_size : float, default 1e-4, 100
        Bounds on the step size.
    max_delta : float, default 1000.0
        Energy error ``H_0 - H'`` beyond which a leapfrog step counts as a
        divergence (non-finite values always do).
    adapt_mass_matrix : bool, default True
        Whether to adapt the metric during warmup; it is only adapted after
        :meth:`set_warmup_length` and for at least 20 warmup steps.
    metric : {"low_rank", "dense", "diag", "ledoit_wolf", "oas", "auto"}, default "low_rank"
        The adapted inverse metric (an estimate of the posterior covariance).

        * ``"diag"``: the marginal variances.
        * ``"dense"``: the full covariance; correlations are accounted for,
          but a window with fewer than ``4 d`` draws is shrunk towards the
          diagonal (weight ``n / (4 d)`` on the off-diagonals). Needs
          ``O(d^2)`` memory and ``O(d^2)`` work per leapfrog step.
        * ``"ledoit_wolf"``, ``"oas"``: dense, from the Ledoit-Wolf or the
          Oracle Approximating Shrinkage estimator of the window's
          correlation matrix (shrunk towards the identity), rescaled by the
          standard deviations.
        * ``"low_rank"``: diagonal scales from draws and gradients plus a
          low-rank correction along the directions in which the scaled
          posterior is much wider or narrower than a standard normal (nutpie,
          Seyboldt et al.); ``O(d k)`` work and memory per leapfrog step for
          ``k`` directions.
        * ``"auto"``: ``"dense"`` up to 50 dimensions, ``"low_rank"`` above.

    Notes
    -----
    After each call of :meth:`step`, ``last_stats`` holds the iteration's
    statistics: ``step_size`` (used for the trajectory), ``accept_stat``
    (``alpha``), ``tree_depth`` (number of doublings), ``n_leapfrog``,
    ``diverging``, ``energy`` (Hamiltonian ``-log p + kinetic energy`` at the
    selected point) and ``lp`` (log density at the selected point).
    """

    def __init__(self, log_target, gradient, inverse_transformation, delta=0.8, gamma=0.05, step_size_bar=1, max_depth=10, t0=10, kappa=0.75, H_bar=0, min_step_size=1e-4, max_step_size=100, max_delta=1000.0, adapt_mass_matrix=True, metric="low_rank", value_and_gradient=None):
        check_metric(metric)
        self.log_target = log_target
        self.gradient = gradient
        self.value_and_gradient = value_and_gradient
        self.inverse_transformation = inverse_transformation
        self.gamma = gamma
        self.t0 = t0
        self.kappa = kappa
        self.step_size_bar = step_size_bar
        self.H_bar = H_bar
        self.delta = delta
        self.max_depth = max_depth
        self.min_step_size = min_step_size
        self.max_step_size = max_step_size
        self.max_delta = max_delta
        self.adapt_mass_matrix = adapt_mass_matrix
        self.metric = metric

        # Inverse metric (posterior variance / covariance estimate). ``None``
        # means the identity, which is used until the first adaptation window
        # ends. A diagonal metric is a vector, a dense one a matrix whose
        # Cholesky factor is kept in ``_inv_metric_chol``, and a low-rank one a
        # :class:`~BayesianDLL.Samplers._metrics.LowRankMetric`.
        self.inv_metric = None
        self._inv_metric_chol = None
        self.warmup_length = None
        self._warmup_iteration = 0
        self._window_start = None
        self._window_ends = []
        self._reset_welford()
        self._cached_theta = None
        self.last_stats = {}
        # Whether the step size has been adapted since the last non-warmup step.
        self._adapting = False

        # save in case of resetting
        self._H_bar = H_bar
        self._step_size_bar = step_size_bar

    def reset(self):
        if hasattr(self, "step_size"): del self.step_size  # force step to reset things
        self.H_bar = self._H_bar
        self.step_size_bar = self._step_size_bar
        self.inv_metric = None
        self._inv_metric_chol = None
        self._warmup_iteration = 0
        self._adapting = False
        self._reset_welford()
        self.invalidate_cache()

    def invalidate_cache(self):
        """Forget the cached log density and gradient (the target has changed)."""
        self._cached_theta = None

    def set_warmup_length(self, warmup_length):
        """Enable windowed mass-matrix adaptation for ``warmup_length`` warmup steps."""
        self.warmup_length = warmup_length
        self._warmup_iteration = 0
        if self.adapt_mass_matrix:
            self._window_start, self._window_ends = _adaptation_windows(warmup_length)
        else:
            self._window_start, self._window_ends = None, []

    def _reset_welford(self):
        self._welford_n = 0
        self._welford_mean = None
        self._welford_m2 = None
        self._window_draws = []
        self._window_gradients = []

    def _estimator(self, dim):
        """The estimator used for a state of ``dim`` dimensions (``"auto"`` resolved)."""
        return resolve_metric(self.metric, dim)

    def _welford_update(self, theta, grad=None):
        """Add a warmup draw (and its gradient) to the current window's statistics."""
        theta = theta.detach().reshape(-1)
        kind = self._estimator(theta.numel())
        if needs_draws(kind):
            if kind == "low_rank":
                grad = grad.detach().reshape(-1)
                if not bool(torch.isfinite(grad).all()):
                    return
                self._window_gradients.append(grad)
            self._window_draws.append(theta)
            self._welford_n += 1
            return
        if self._welford_mean is None:
            self._welford_mean = torch.zeros_like(theta)
            if kind == "dense":
                self._welford_m2 = torch.zeros(theta.numel(), theta.numel(), dtype=theta.dtype, device=theta.device)
            else:
                self._welford_m2 = torch.zeros_like(theta)
        self._welford_n += 1
        delta = theta - self._welford_mean
        self._welford_mean = self._welford_mean + delta / self._welford_n
        if kind == "dense":
            self._welford_m2 = self._welford_m2 + torch.outer(delta, theta - self._welford_mean)
        else:
            self._welford_m2 = self._welford_m2 + delta * (theta - self._welford_mean)

    def _kind(self):
        """Representation of the current inverse metric: ``None``, ``"diag"``, ``"dense"`` or ``"low_rank"``."""
        return metric_kind(self.inv_metric)

    def _metric_like(self, theta):
        """Diagonal inverse metric shaped like ``theta`` (diagonal metric only)."""
        if self.inv_metric is None:
            return torch.ones_like(theta)
        return self.inv_metric.reshape(theta.shape).to(dtype=theta.dtype, device=theta.device)

    def _dense_active(self):
        return self._kind() == "dense"

    def _velocity(self, r):
        """Return ``M^{-1} r``, the time derivative of the position."""
        kind = self._kind()
        if kind == "dense":
            inv_metric = self.inv_metric.to(dtype=r.dtype, device=r.device)
            return (inv_metric @ r.reshape(-1)).reshape(r.shape)
        if kind == "low_rank":
            return low_rank_velocity(r.reshape(-1), cast_metric(self.inv_metric, r)).reshape(r.shape)
        return self._metric_like(r) * r

    def _sample_momentum(self, theta):
        z = torch.randn_like(theta)
        kind = self._kind()
        if kind == "dense":
            # With M^{-1} = L L^T, r = L^{-T} z has covariance (L L^T)^{-1} = M.
            chol = self._inv_metric_chol.to(dtype=theta.dtype, device=theta.device)
            r = torch.linalg.solve_triangular(chol.T, z.reshape(-1, 1), upper=True)
            return r.reshape(theta.shape)
        if kind == "low_rank":
            return low_rank_momentum(z.reshape(-1), cast_metric(self.inv_metric, theta)).reshape(theta.shape)
        return z / torch.sqrt(self._metric_like(theta))

    def _kinetic(self, r):
        return 0.5 * _dot(r, self._velocity(r))

    def _end_adaptation_window(self, theta):
        n = self._welford_n
        if n >= 2:
            kind = self._estimator(theta.numel())
            if kind == "low_rank":
                draws = torch.stack(self._window_draws)
                gradients = torch.stack(self._window_gradients)
                try:
                    metric = low_rank_inverse_metric(draws, gradients)
                except RuntimeError:  # non-finite draws
                    metric = None
                if metric is not None and bool(low_rank_valid(metric)):
                    self.inv_metric = metric
            elif kind in ("ledoit_wolf", "oas"):
                self._set_dense(shrinkage_inverse_metric(torch.stack(self._window_draws), kind))
            elif kind == "dense":
                self._set_dense(dense_inverse_metric(self._welford_m2 / (n - 1), n))
            else:
                # Regularize towards a small multiple of the identity (as in Stan).
                self.inv_metric = (n / (n + 5.0)) * (self._welford_m2 / (n - 1)) + 1e-3 * (5.0 / (n + 5.0))
        self._reset_welford()
        # Restart dual averaging for the new metric.
        self.step_size = self.find_reasonable_step_size(theta, self.gradient_cache, self.log_prob_cache)
        self.mu = math.log(10 * self.step_size)
        self.H_bar = self._H_bar
        self.step_size_bar = self._step_size_bar
        self.m = 1

    def _set_dense(self, inv_metric):
        """Adopt a dense inverse metric if it is positive definite; otherwise keep the previous one."""
        chol, info = torch.linalg.cholesky_ex(inv_metric)
        if int(info) == 0:
            self.inv_metric = inv_metric
            self._inv_metric_chol = chol

    def _evaluate(self, theta):
        if self.value_and_gradient is not None:
            return self.value_and_gradient(theta)
        return self.log_target(theta), self.gradient(theta)

    def leapfrog(self, theta, r, grad, step_size):
        r_prime = r + 0.5 * step_size * grad
        theta_prime = theta + step_size * self._velocity(r_prime)
        log_prob_prime, grad_prime = self._evaluate(theta_prime)
        r_prime = r_prime + 0.5 * step_size * grad_prime
        return theta_prime, r_prime, grad_prime, log_prob_prime

    def find_reasonable_step_size(self, theta_init, grad_init, log_prob_init):
        step_size = 1.0
        r0 = self._sample_momentum(theta_init)
        _, r_prime, grad_prime, log_prob_prime = self.leapfrog(theta_init, r0, grad_init, step_size)
        while torch.isinf(log_prob_prime) or torch.isnan(log_prob_prime) or torch.isinf(grad_prime).any() or torch.isnan(grad_prime).any():
            step_size *= 0.5
            if step_size < self.min_step_size:
                return self.min_step_size
            _, r_prime, grad_prime, log_prob_prime = self.leapfrog(theta_init, r0, grad_init, step_size)
        log_accept_prob = log_prob_prime - log_prob_init - (self._kinetic(r_prime) - self._kinetic(r0))
        if torch.isnan(log_accept_prob) or torch.isinf(log_accept_prob):
            return self.min_step_size
        a = 1 if log_accept_prob > math.log(0.5) else -1
        count = 0
        while a * log_accept_prob > -a * math.log(2) and count < 100:
            step_size *= 2 ** a
            if step_size < self.min_step_size or step_size > self.max_step_size:
                break
            _, r_prime, grad_prime, log_prob_prime = self.leapfrog(theta_init, r0, grad_init, step_size)
            if torch.isnan(log_prob_prime) or torch.isinf(log_prob_prime) or torch.isnan(grad_prime).any() or torch.isinf(grad_prime).any():
                step_size *= 0.5
                break
            log_accept_prob = log_prob_prime - log_prob_init - (self._kinetic(r_prime) - self._kinetic(r0))
            count += 1
        
        step_size = min(max(step_size, self.min_step_size), self.max_step_size)
        return step_size

    def build_tree(self, theta, r, grad, log_u, v, j, step_size, joint0):
        if j == 0:
            theta_prime, r_prime, grad_prime, log_prob_prime = self.leapfrog(theta, r, grad, v * step_size)
            
            non_finite = (
                torch.isnan(log_prob_prime)
                or torch.isinf(log_prob_prime)
                or torch.isnan(grad_prime).any()
                or torch.isinf(grad_prime).any()
                or torch.isnan(r_prime).any()
                or torch.isinf(r_prime).any()
            )
            if non_finite:
                diverging = True
                return Tree(theta_prime, r_prime, grad_prime, theta_prime, r_prime, grad_prime, theta_prime, grad_prime, log_prob_prime, 0, 0, 0.0, 1.0, diverging, r_prime)

            log_joint_prime = log_prob_prime - self._kinetic(r_prime)
            energy_diff = joint0 - log_joint_prime
            diverging = bool(
                energy_diff > self.max_delta
                or torch.isnan(log_joint_prime)
                or torch.isinf(log_joint_prime)
            )

            if diverging:
                return Tree(theta_prime, r_prime, grad_prime, theta_prime, r_prime, grad_prime, theta_prime, grad_prime, log_prob_prime, 0, 0, 0.0, 1.0, diverging, r_prime)

            n_prime = 1 if log_u < log_joint_prime else 0
            s_prime = 1
            log_alpha = log_joint_prime - joint0
            alpha_prime = 1.0 if log_alpha >= 0 else float(torch.exp(log_alpha).clamp(max=1.0))
            return Tree(theta_prime, r_prime, grad_prime, theta_prime, r_prime, grad_prime, theta_prime, grad_prime, log_prob_prime, n_prime, s_prime, alpha_prime, 1.0, diverging, r_prime)
        else:
            tree = self.build_tree(theta, r, grad, log_u, v, j - 1, step_size, joint0)
            theta_minus, r_minus, grad_minus = tree.theta_minus, tree.r_minus, tree.grad_minus
            theta_plus, r_plus, grad_plus = tree.theta_plus, tree.r_plus, tree.grad_plus
            theta_prime, grad_prime, log_prob_prime, r_prime = tree.theta_prime, tree.grad_prime, tree.log_prob_prime, tree.r_prime
            n_prime, s_prime, alpha_prime, n_prime_alpha = tree.n_prime, tree.s_prime, tree.alpha_prime, tree.n_prime_alpha

            if tree.s_prime == 1:
                if v == -1:
                    tree_prime = self.build_tree(theta_minus, r_minus, grad_minus, log_u, v, j - 1, step_size, joint0)
                    theta_minus, r_minus, grad_minus = tree_prime.theta_minus, tree_prime.r_minus, tree_prime.grad_minus
                else:
                    tree_prime = self.build_tree(theta_plus, r_plus, grad_plus, log_u, v, j - 1, step_size, joint0)
                    theta_plus, r_plus, grad_plus = tree_prime.theta_plus, tree_prime.r_plus, tree_prime.grad_plus

                if tree_prime.s_prime == 1 and (tree.n_prime + tree_prime.n_prime) > 0:
                    if torch.rand(1) < tree_prime.n_prime / (tree.n_prime + tree_prime.n_prime):
                        theta_prime, grad_prime, log_prob_prime, r_prime = tree_prime.theta_prime, tree_prime.grad_prime, tree_prime.log_prob_prime, tree_prime.r_prime

                n_prime = tree.n_prime + tree_prime.n_prime
                s_prime = tree.s_prime * tree_prime.s_prime * self._uturn(theta_minus, theta_plus, r_minus, r_plus)
                alpha_prime = tree.alpha_prime + tree_prime.alpha_prime
                n_prime_alpha = tree.n_prime_alpha + tree_prime.n_prime_alpha
                diverging = tree.diverging or tree_prime.diverging
            else:
                diverging = tree.diverging
            return Tree(theta_minus, r_minus, grad_minus, theta_plus, r_plus, grad_plus, theta_prime, grad_prime, log_prob_prime, n_prime, s_prime, alpha_prime, n_prime_alpha, diverging, r_prime)


    def _uturn(self, theta_minus, theta_plus, r_minus, r_plus):
        delta_theta = theta_plus - theta_minus
        return _dot(delta_theta, self._velocity(r_minus)) >= 0 and _dot(delta_theta, self._velocity(r_plus)) >= 0

    def step(self, theta, warmup=False):
        """One NUTS iteration from ``theta``; adapts the step size and metric when ``warmup``.

        Returns ``(new_theta, step_size, accept_stat, diverging)``, where
        ``step_size`` is the step size for the *next* iteration (the one used
        here is in ``last_stats["step_size"]``). The first call with
        ``warmup=False`` after warmup calls switches to ``eps_bar`` before
        building its trajectory.
        """
        if not hasattr(self, "step_size"):
            log_prob, gradient = self._evaluate(theta)
            self.step_size = self.find_reasonable_step_size(theta, gradient, log_prob)
            self.mu = math.log(10 * self.step_size)
            self.gradient_cache = gradient
            self.log_prob_cache = log_prob
            self._cached_theta = theta
            self.m = 1
        elif theta is not self._cached_theta:
            # The caller moved the state (or another Gibbs block changed the
            # target), so the cached density and gradient are stale.
            self.log_prob_cache, self.gradient_cache = self._evaluate(theta)
            self._cached_theta = theta

        if not warmup and self._adapting:
            # First draw after warmup: switch to the averaged step size before
            # building the trajectory, so every post-warmup draw uses it.
            self.step_size = self.step_size_bar
            self._adapting = False
        step_size = self.step_size
        r0 = self._sample_momentum(theta)
        joint = self.log_prob_cache - self._kinetic(r0)
        log_u = joint + math.log(max(torch.rand(1).item(), 1e-300))

        theta_minus = theta
        theta_plus = theta
        r_minus = r0
        r_plus = r0
        grad_minus = self.gradient_cache
        grad_plus = self.gradient_cache
        j, n, s = 0, 1, 1

        new_theta = theta
        new_log_prob = self.log_prob_cache
        new_gradient = self.gradient_cache
        new_r = r0

        alpha_sum_total = 0.0
        n_alpha_sum_total = 0.0
        diverging = False

        while s == 1 and j < self.max_depth:
            v = 1 if torch.rand(1) < 0.5 else -1
            if v == -1:
                tree = self.build_tree(theta_minus, r_minus, grad_minus, log_u, v, j, step_size, joint)
                theta_minus, r_minus, grad_minus = tree.theta_minus, tree.r_minus, tree.grad_minus
            else:
                tree = self.build_tree(theta_plus, r_plus, grad_plus, log_u, v, j, step_size, joint)
                theta_plus, r_plus, grad_plus = tree.theta_plus, tree.r_plus, tree.grad_plus

            alpha_sum_total += float(tree.alpha_prime)
            n_alpha_sum_total += float(tree.n_prime_alpha)

            if tree.s_prime == 1 and n > 0:
                _tmp = min(1.0, tree.n_prime / n)
                if torch.rand(1) < _tmp:
                    new_theta = tree.theta_prime
                    new_log_prob = tree.log_prob_prime
                    new_gradient = tree.grad_prime
                    new_r = tree.r_prime
            n += tree.n_prime
            s = tree.s_prime * self._uturn(theta_minus, theta_plus, r_minus, r_plus)
            j += 1
            diverging = diverging or tree.diverging

        mean_alpha = (alpha_sum_total / n_alpha_sum_total) if n_alpha_sum_total > 0 else 0.0
        mean_alpha = min(max(mean_alpha, 0.0), 1.0)
        # Hamiltonian at the selected point, with the metric of this trajectory.
        energy = float(-new_log_prob + self._kinetic(new_r))

        if warmup:
            eta = 1 / (self.m + self.t0)
            self.H_bar = (1 - eta) * self.H_bar + eta * (self.delta - mean_alpha)
            self.step_size = math.exp(self.mu - math.sqrt(self.m) / self.gamma * self.H_bar)
            self.step_size = min(max(self.step_size, self.min_step_size), self.max_step_size)
            eta = self.m ** -self.kappa
            self.step_size_bar = math.exp((1 - eta) * math.log(self.step_size_bar) + eta * math.log(self.step_size))
            self._adapting = True

        # Only update cache if new state is finite and valid
        if not torch.isnan(new_log_prob) and not torch.isinf(new_log_prob) and not torch.isnan(new_gradient).any():
            self.gradient_cache = new_gradient
            self.log_prob_cache = new_log_prob
            self._cached_theta = new_theta
        else:
            self._cached_theta = None
        self.m += 1

        if warmup and self._window_start is not None:
            iteration = self._warmup_iteration
            self._warmup_iteration += 1
            if self._window_ends and self._window_start <= iteration <= self._window_ends[-1]:
                self._welford_update(new_theta, self.gradient_cache if self._cached_theta is new_theta else self.gradient(new_theta))
                if iteration in self._window_ends:
                    self._end_adaptation_window(new_theta)

        self.last_stats = {
            "step_size": float(step_size),
            "accept_stat": float(mean_alpha),
            "tree_depth": float(j),
            "n_leapfrog": float(n_alpha_sum_total),
            "diverging": float(diverging),
            "energy": energy,
            "lp": float(new_log_prob),
        }
        return new_theta, self.step_size, mean_alpha, diverging

    def init_sampler(self):
        pass
