"""
Mean-Field vs. Full-Rank Automatic Guides
=========================================

A straight-line regression ``y ~ N(a + b x, sigma)`` is fitted with ``bbvi``
using two automatic guides over the unconstrained latents:

* ``Guide(model, default_family="mean_field")``: independent Normals;
* ``Guide(model, default_family="full_rank")``: a single multivariate Normal
  with a full covariance matrix.

Because ``x`` lies in ``[2, 4]`` rather than being centred around zero, the
intercept and slope are strongly negatively correlated in the posterior. A
dense-metric NUTS run serves as the reference posterior.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Variational import Guide
from BayesianDLL.Distributions import HalfNormal, Normal
from BayesianDLL.Evaluation import check_diagnostics
from BayesianDLL.Variational import bbvi


torch.manual_seed(1)

n_observations = 40
x = torch.linspace(2.0, 4.0, n_observations, dtype=torch.float64)
y = 1.0 + 0.8 * x + 0.4 * torch.randn(n_observations, dtype=torch.float64)

with Model() as model:
    intercept = RandomParameter("intercept", Normal(0.0, 5.0))
    slope = RandomParameter("slope", Normal(0.0, 5.0))
    sigma = RandomParameter("sigma", HalfNormal(1.0))
    x_data = Data("x", x)
    with plate("observations", x_data):
        line = intercept + slope * x_data
        ObservedParameter("y", Normal(line, sigma), y)

# %%
# Fitting both guides and the reference
# -------------------------------------
# Each guide is optimised with four Monte Carlo draws per ELBO step, and
# ``guide.sample`` draws independent samples mapped back to the constrained space.

guides = {"mean-field": Guide(model, default_family="mean_field"), "full-rank": Guide(model, default_family="full_rank")}
histories = {}
posteriors = {}
for label, guide in guides.items():
    histories[label] = bbvi(model, guide, n_samples=4, epochs=600, lr=0.05, lrd=0.997, verbose=False)
    posteriors[label] = guide.sample(1000)
    print(f"{label:>22}: final ELBO estimate {sum(histories[label][-50:]) / 50:.2f}")

reference = model.sample(n_samples=250, warmup_length=150, n_chains=2, progress_bar=False, seed=0, metric="dense", delta=0.85,
                         chain_method="vectorized")
summary = reference.summary()
print(summary)
print(f"NUTS reference: {sum(reference.divergences)} divergences, largest R-hat {summary['r_hat'].max():.3f}")
posteriors["NUTS"] = reference


def pair(trace):
    return torch.stack([trace["intercept"].flatten(), trace["slope"].flatten()], dim=-1)


for label, trace in posteriors.items():
    draws = pair(trace)
    print(f"{label:>22}: corr(intercept, slope) = {torch.corrcoef(draws.T)[0, 1].item():+.3f}, "
          f"sd(slope) = {draws[:, 1].std().item():.3f}")

# %%
# Comparing the approximations
# ----------------------------
# The full-rank ellipse follows the tilted NUTS cloud. The mean-field ellipse
# is axis-aligned, so to stay inside the ridge it shrinks both marginals and
# produces an overly narrow regression band.

colors = {"mean-field": "C1", "full-rank": "C2", "NUTS": "black"}
angles = torch.linspace(0, 2 * torch.pi, 200, dtype=torch.float64)
circle = torch.stack([angles.cos(), angles.sin()]) * 2.448  # radius of the 95% region in 2-D

fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
ax = axes[0, 0]
for label, history in histories.items():
    ax.plot(history, color=colors[label], label=label)
final = min(sum(h[-50:]) / 50 for h in histories.values())
ax.set_ylim(final - 40, max(max(h) for h in histories.values()) + 5)
ax.set_xlabel("epoch")
ax.set_ylabel("ELBO estimate")
ax.set_title("Optimisation")
ax.legend()

ax = axes[0, 1]
nuts_pair = pair(reference)
ax.scatter(nuts_pair[:, 0], nuts_pair[:, 1], s=3, alpha=0.2, color="black", label="NUTS draws")
for label in guides:
    draws = pair(posteriors[label])
    ellipse = draws.mean(0, keepdim=True).T + torch.linalg.cholesky(torch.cov(draws.T)) @ circle
    ax.plot(ellipse[0], ellipse[1], color=colors[label], lw=2, label=f"{label} (95%)")
ax.set_xlabel("intercept")
ax.set_ylabel("slope")
ax.set_title("Joint posterior of intercept and slope")
ax.legend(fontsize="small")

ax = axes[1, 0]
for label, trace in posteriors.items():
    ax.hist(trace["slope"].flatten(), bins=60, density=True, histtype="step", lw=1.8, color=colors[label], label=label)
ax.set_xlabel("slope")
ax.set_ylabel("density")
ax.set_title("Marginal posterior of the slope")
ax.legend()

ax = axes[1, 1]
grid = torch.linspace(1.8, 4.2, 100, dtype=torch.float64)
ax.scatter(x, y, s=12, color="grey", label="data")
for label, trace in posteriors.items():
    lines = trace["intercept"].reshape(-1, 1) + trace["slope"].reshape(-1, 1) * grid
    lower, upper = lines.quantile(torch.tensor([0.05, 0.95], dtype=torch.float64), dim=0)
    ax.plot(grid, lines.mean(0), color=colors[label], lw=1)
    ax.fill_between(grid, lower, upper, color=colors[label], alpha=0.2, label=f"{label}, 90% band")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title("Fitted regression line")
ax.legend(fontsize="small", ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
plt.show()

# %%
# PSIS-VI diagnostics
# -------------------
# :func:`~BayesianDLL.Evaluation.check_diagnostics` evaluates guide quality
# without MCMC using the Pareto shape :math:`\hat{k}` of the importance ratios
# :math:`p(z, y) / q(z)` (Yao et al., 2018). The mean-field guide receives a
# high :math:`\hat{k}`, whereas the full-rank guide achieves a low
# :math:`\hat{k}` and high ESS with PSIS moments close to NUTS.

print(f"\n{'Guide':<14} {'ELBO':>8} {'log Z (PSIS)':>14} {'k-hat':>8} {'ESS':>8} {'Status':>8}")
print("-" * 66)
for label, guide in guides.items():
    diag = check_diagnostics(guide, n_samples=1000, seed=0)
    print(f"{label:<14} {diag.elbo:8.2f} {diag.log_z_psis:14.2f} {diag.khat:8.3f} {diag.ess:8.1f} {diag.status:>8}")
    print(f"  slope: guide sd = {diag.draws['slope'].flatten().std().item():.3f}, "
          f"PSIS mean = {diag.psis_mean('slope').item():.3f}, "
          f"PSIS sd = {diag.psis_sd('slope').item():.3f}")
    for msg in diag.warnings:
        print(f"  warning: {msg}")
