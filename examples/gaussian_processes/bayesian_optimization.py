r"""
Bayesian Optimization with an Exact Gaussian Process
====================================================

**Bayesian Optimization** uses a probabilistic surrogate model—here an
:class:`~BayesianDLL.GP.ExactGP`—to find the global maximum of an expensive,
black-box objective :math:`f(x)` in as few evaluations as possible.

At each iteration:

1. Fit the GP surrogate hyperparameters to the observations collected so far
   via :meth:`~BayesianDLL.Model.find_map`.
2. Compute the exact GP posterior mean :math:`\mu(x)` and epistemic standard
   deviation :math:`\sigma(x)` across candidate inputs via
   :meth:`~BayesianDLL.GP.ExactGP.predictive` with ``return_moments=True``.
3. Evaluate the **Expected Improvement (EI)** acquisition function

   .. math::

       \mathrm{EI}(x) = (\mu(x) - f^*)\,\Phi(Z) + \sigma(x)\,\phi(Z),
       \qquad Z = \frac{\mu(x) - f^*}{\sigma(x)},

   which balances **exploitation** (high :math:`\mu(x)`) and **exploration**
   (high :math:`\sigma(x)`).
4. Query :math:`x_{\text{next}} = \arg\max_x \mathrm{EI}(x)` and repeat.

The figure tracks the GP surrogate, epistemic bands, and EI acquisition across
iterations, showing how Bayesian optimization escapes local peaks and finds the
global maximum far faster than random search.
"""

import math

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Exp
from BayesianDLL.Distributions import Normal
from BayesianDLL.GP import ConstantMean, ExactGP, Matern52


torch.manual_seed(0)
dtype = torch.float64


# %%
# Multimodal 1D black-box objective
# ---------------------------------
# Negated Forrester-style function on ``[0, 1]`` with a decoy local maximum
# near ``x = 0.14`` and a sharp global maximum near ``x = 0.757``.

def objective(x):
    return -((6.0 * x - 2.0) ** 2 * torch.sin(12.0 * x - 4.0))


grid = torch.linspace(0.0, 1.0, 200, dtype=dtype)
y_true = objective(grid)
true_max = float(y_true.max())
true_x = float(grid[y_true.argmax()])


def expected_improvement(mean, std, best_y, xi=0.15):
    """Exact Expected Improvement for maximization."""
    std_safe = std.clamp(min=1e-9)
    imp = mean - best_y - xi
    z = imp / std_safe
    normal = torch.distributions.Normal(0.0, 1.0)
    ei = imp * normal.cdf(z) + std_safe * torch.exp(normal.log_prob(z))
    return torch.where(std > 1e-9, ei, torch.zeros_like(ei))


def gp_posterior_moments(x_obs, y_obs, x_cand):
    """Fit an ExactGP (Matern 5/2) via MAP and return posterior (mean, std) on x_cand."""
    with Model() as gp_model:
        x_in = Data("x_in", x_obs)
        log_ls = RandomParameter("log_ls", Normal(math.log(0.18), 0.6), initial_value=torch.tensor([math.log(0.18)], dtype=dtype))
        log_var = RandomParameter("log_var", Normal(math.log(25.0), 1.2), initial_value=torch.tensor([math.log(25.0)], dtype=dtype))
        mean_c = RandomParameter("mean_c", Normal(0.0, 5.0), initial_value=torch.tensor([float(y_obs.mean())], dtype=dtype))

        kernel = Matern52(lengthscale=Exp("ls", log_ls), variance=Exp("var", log_var))
        gp = ExactGP("gp", x_in, kernel, noise_variance=1e-4, mean=ConstantMean(mean_c))
        ObservedParameter("y", gp, y_obs)

    gp_model.find_map(lr=0.08, epochs=100, verbose=False)

    # Exact analytical GP posterior mean & standard deviation via Cholesky solve
    means, covs = gp.predictive(None, y_obs, x_cand, return_moments=True)
    return means[0], covs[0].diagonal().clamp(min=0.0).sqrt()


# %%
# Running the Bayesian Optimization loop
# --------------------------------------
# Start with 4 poorly-placed initial points (all far from the global peak) and
# run 10 sequential BO steps.

x_obs = torch.tensor([0.06, 0.28, 0.52, 0.94], dtype=dtype)
y_obs = objective(x_obs)

n_iters = 10
snap_steps = (1, 5, 10)
snapshots = {}
best_history = [float(y_obs.max())]

for step in range(1, n_iters + 1):
    mean, std = gp_posterior_moments(x_obs, y_obs, grid)
    best_y = float(y_obs.max())
    ei = expected_improvement(mean, std, best_y)
    next_idx = int(ei.argmax())
    x_next = grid[next_idx : next_idx + 1]
    y_next = objective(x_next)

    if step in snap_steps:
        snapshots[step] = (
            x_obs.clone(), y_obs.clone(), mean.clone(), std.clone(),
            ei.clone(), float(x_next), float(y_next),
        )

    x_obs = torch.cat([x_obs, x_next])
    y_obs = torch.cat([y_obs, y_next])
    best_history.append(float(y_obs.max()))
    print(f"Iter {step:2d} | query x = {float(x_next):.3f}, f(x) = {float(y_next):7.3f} | best = {best_history[-1]:7.3f}")

# Compare against 50 trials of uniform random search with the same evaluation budget
gen = torch.Generator().manual_seed(42)
rand_bests = []
for _ in range(50):
    rx = torch.cat([x_obs[:4], torch.rand(n_iters, generator=gen, dtype=dtype)])
    ry = objective(rx)
    cum_best = [float(ry[: 4 + k].max()) for k in range(n_iters + 1)]
    rand_bests.append(cum_best)
rand_bests = torch.tensor(rand_bests, dtype=dtype)


# %%
# Visualising surrogate exploration, Expected Improvement, and convergence
# ------------------------------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), layout="constrained")
snap_axes = [axes[0, 0], axes[0, 1], axes[1, 0]]

for ax, step in zip(snap_axes, snap_steps):
    xo, yo, mu, sd, ei, xn, yn = snapshots[step]
    ax.fill_between(grid.numpy(), (mu - 2 * sd).numpy(), (mu + 2 * sd).numpy(), color="C0", alpha=0.22, label=r"GP $\pm 2\sigma$")
    ax.plot(grid.numpy(), mu.numpy(), color="C0", lw=2.0, label="GP mean")
    ax.plot(grid.numpy(), y_true.numpy(), "k--", lw=1.2, label="true $f(x)$")
    ax.scatter(xo.numpy(), yo.numpy(), s=32, color="black", zorder=4, label="observed")
    ax.axvline(xn, color="C3", ls=":", lw=1.5, label=f"next $x = {xn:.2f}$")

    # Rescale EI cleanly at the bottom of the panel
    ei_norm = ei / ei.max().clamp(min=1e-9)
    ei_base = -17.5
    ax.fill_between(grid.numpy(), ei_base, ei_base + 4.0 * ei_norm.numpy(), color="C1", alpha=0.35, label="Expected Improvement")
    ax.set_title(f"BO Iteration {step} (best = {float(yo.max()):.2f})")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$f(x)$")
    ax.set_ylim(-18.0, 10.0)

snap_axes[0].legend(fontsize=7.5, loc="upper left", ncol=2)

# Panel 4: Best objective value vs. evaluation count
ax = axes[1, 1]
iters = list(range(len(best_history)))
ax.axhline(true_max, color="black", ls="--", lw=1.3, label=f"global optimum ({true_max:.2f} at $x={true_x:.2f}$)")
ax.plot(iters, best_history, "o-", color="C0", lw=2.2, label="Bayesian Optimization (ExactGP + EI)")
ax.plot(iters, rand_bests.mean(0).numpy(), "s--", color="C1", lw=1.8, label="Random search (mean of 50 runs)")
ax.fill_between(
    iters,
    rand_bests.quantile(0.25, dim=0).numpy(),
    rand_bests.quantile(0.75, dim=0).numpy(),
    color="C1", alpha=0.2, label="Random search IQR",
)
ax.set_title("Optimization convergence")
ax.set_xlabel("BO iteration (after 4 initial points)")
ax.set_ylabel("Best observed $f(x)$")
ax.legend(fontsize=8, loc="lower right")

fig.suptitle("Bayesian Optimization with ExactGP & Expected Improvement", fontsize=12)
plt.show()
