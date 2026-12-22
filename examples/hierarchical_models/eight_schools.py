r"""
Eight Schools: Centered vs. Non-Centered
========================================

Eight schools ran the same coaching programme, each reporting an estimated
effect ``y_j`` with known standard error ``sigma_j`` (Rubin, 1981):

.. math::

    \mu \sim N(0, 5), \quad \tau \sim \text{HalfCauchy}(5), \quad
    \theta_j \sim N(\mu, \tau), \quad y_j \sim N(\theta_j, \sigma_j).

Because the standard errors are large relative to the spread of ``y_j``,
the posterior forms a funnel: small ``tau`` squeezes all ``theta_j`` close
to ``mu``, while large ``tau`` lets them spread out. NUTS on the centered
parameterisation cannot adapt a single step size to both regions, leading
to divergent transitions and biased estimates of ``tau``.

The non-centered parameterisation samples ``z_j ~ N(0, 1)`` and defines
``theta = mu + tau * z``. Both models define the same posterior over
``theta``, but ``z`` and ``tau`` are nearly independent, removing the funnel.
Both models are sampled with identical settings below.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Affine
from BayesianDLL.Distributions import HalfCauchy, Normal
from BayesianDLL.Evaluation import Graphics, check_diagnostics


schools = ["A", "B", "C", "D", "E", "F", "G", "H"]
y = torch.tensor([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0], dtype=torch.float64)
sigma = torch.tensor([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0], dtype=torch.float64)
n_schools = len(schools)


def centered_model():
    with Model(coords={"school": schools}) as model:
        mu = RandomParameter("mu", Normal(0.0, 5.0))
        tau = RandomParameter("tau", HalfCauchy(5.0))
        theta = RandomParameter("theta", Normal(mu, tau), dims="school")
        ObservedParameter("y", Normal(theta, sigma), y, dims="school")
    return model


def non_centered_model():
    with Model(coords={"school": schools}) as model:
        mu = RandomParameter("mu", Normal(0.0, 5.0))
        tau = RandomParameter("tau", HalfCauchy(5.0))
        z = RandomParameter("z", Normal(0.0, 1.0), dims="school")
        theta = Affine("theta", z, loc=mu, scale=tau, dims="school")
        ObservedParameter("y", Normal(theta, sigma), y, dims="school")
    return model


# %%
# Centered vs. non-centered model graphs
# --------------------------------------
# sphinx_gallery_thumbnail_number = 2
c_model = centered_model()
nc_model = non_centered_model()

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
Graphics.plot_model(c_model, ax=axes[0])
axes[0].set_title("Centered parameterization", fontfamily="serif")
Graphics.plot_model(nc_model, ax=axes[1])
axes[1].set_title("Non-centered parameterization", fontfamily="serif")
plt.show()

settings = dict(n_samples=150, warmup_length=150, n_chains=2, progress_bar=False, seed=2, delta=0.85, max_depth=5,
                chain_method="vectorized")
results = {
    "centered": c_model.sample(**settings),
    "non-centered": nc_model.sample(**settings),
}

n_draws = settings["n_samples"] * settings["n_chains"]
for name, result in results.items():
    summary = result.summary(include_deterministic=True)
    print(f"{name:>12}: {sum(result.divergences)} divergent transitions in {n_draws} draws, "
          f"largest R-hat {summary['r_hat'].max():.3f}, smallest bulk ESS {summary['ess_bulk'].min():.0f}, "
          f"smallest tau {result['tau'].min().item():.4f}")
    print(summary.loc[["mu[0]", "tau[0]", "theta[A]", "theta[B]"]])
    print(check_diagnostics(result))

# %%
# The funnel and the posterior of tau
# -----------------------------------
# The centered chains stop short of the funnel neck, with divergent
# transitions (red) clustered near the lower boundary, and therefore
# underrepresent small ``tau``. The non-centered chains explore the neck
# cleanly without divergences.

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
colors = {"centered": "C1", "non-centered": "C0"}
for ax, (name, result) in zip(axes[:2], results.items()):
    log_tau = torch.log(result["tau"]).flatten()
    theta_a = result.sel("theta", school="A").flatten()
    diverging = result.sample_stats["diverging"].flatten().bool()
    ax.scatter(theta_a[~diverging], log_tau[~diverging], s=4, alpha=0.3, color=colors[name], label="draws")
    ax.scatter(theta_a[diverging], log_tau[diverging], s=16, color="red", label=f"divergent ({int(diverging.sum())})")
    ax.set_title(f"{name} parameterisation")
    ax.set_xlabel(r"$\theta_A$")
    ax.set_ylabel(r"$\log \tau$")
    ax.set_ylim(-8, 4)
    ax.legend(fontsize="small", loc="lower right")

for name, result in results.items():
    axes[2].hist(torch.log(result["tau"]).flatten(), bins=60, range=(-8, 4), density=True, histtype="step", lw=2,
                 color=colors[name], label=name)
axes[2].set_xlabel(r"$\log \tau$")
axes[2].set_ylabel("density")
axes[2].set_title(r"Posterior of $\log \tau$")
axes[2].legend(fontsize="small", loc="upper left")
plt.show()

# %%
# School effects
# --------------
# Partial pooling shrinks each school's estimate ``y_j`` towards ``mu``,
# more strongly when ``sigma_j`` is large. Because the centered chains miss
# small ``tau``, their intervals differ slightly from the non-centered ones.

positions = torch.arange(n_schools, dtype=torch.float64)
fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
ax.errorbar(positions - 0.25, y, yerr=sigma, fmt="x", color="black", capsize=3, label=r"reported $y_j \pm \sigma_j$")
for offset, (name, result) in zip((0.0, 0.25), results.items()):
    theta = result["theta"].flatten(0, 1)
    mean = theta.mean(0)
    lower, upper = theta.quantile(torch.tensor([0.05, 0.95], dtype=torch.float64), dim=0)
    ax.errorbar(positions + offset, mean, yerr=torch.stack([mean - lower, upper - mean]), fmt="o", color=colors[name],
                capsize=3, label=f"{name}: mean and 90% interval")
ax.axhline(results["non-centered"]["mu"].mean(), color="grey", linestyle=":", label=r"posterior mean of $\mu$")
ax.set_xticks(positions, [f"School {s}" for s in schools])
ax.set_ylabel("effect")
ax.set_title("School effects: reported estimates and partially pooled posteriors")
ax.legend(fontsize="small", ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
plt.show()
