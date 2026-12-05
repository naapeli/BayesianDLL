"""
Elliptical Slice Sampling and Result Serialization
==================================================

:class:`~BayesianDLL.Samplers.EllipticalSlice` (selected with
``sampler="elliptical_slice"``) samples posteriors whose prior is a correlated
multivariate Gaussian and whose likelihood is non-Gaussian. At every step it
draws an auxiliary sample from the Gaussian prior, constructs an ellipse through
the current state, and shrinks an angle bracket until the non-Gaussian
log-likelihood exceeds a slice threshold:

* **Zero tuning parameters**: no step size, no leapfrog trajectory length, and
  no gradients are needed.
* **Exact prior invariance**: strong correlations encoded by the prior
  covariance (such as a :class:`~BayesianDLL.TimeSeries.GaussianRandomWalk` or
  :class:`~BayesianDLL.GP.LatentGP`) are absorbed directly into the ellipse
  proposal.

Here we demonstrate:

1. A :class:`~BayesianDLL.TimeSeries.GaussianRandomWalk` log-rate model with
   non-Gaussian Poisson count observations sampled via a per-parameter
   ``sampler="elliptical_slice"``.
2. Saving and reloading a :class:`~BayesianDLL.Samplers.SamplingResult` with
   :meth:`~BayesianDLL.Samplers.SamplingResult.save` and
   :meth:`~BayesianDLL.Samplers.SamplingResult.load`, verifying that traces,
   summaries, and PSIS-LOO scores round-trip identically.
3. A :class:`~BayesianDLL.GP.LatentGP` binary classification model sampled via
   ``model.sample(..., sampler="elliptical_slice")``.
"""

from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Exp
from BayesianDLL.Distributions import Bernoulli, Poisson
from BayesianDLL.Evaluation import check_diagnostics, loo
from BayesianDLL.GP import LatentGP, RBF
from BayesianDLL.Samplers import SamplingResult
from BayesianDLL.TimeSeries import GaussianRandomWalk


torch.manual_seed(4)
dtype = torch.float64

# %%
# 1. Gaussian random walk with Poisson observations
# -------------------------------------------------
T = 20
t = torch.arange(T, dtype=dtype)
log_rate_true = 0.7 + 0.65 * torch.sin(t / 3.2) + 0.2 * torch.cos(t / 1.7)
counts = torch.poisson(torch.exp(log_rate_true))
sigma_rw = 0.32

with Model() as poisson_model:
    x = RandomParameter(
        "x",
        GaussianRandomWalk(sigma_rw, init_mu=0.7, init_sigma=0.6, n_steps=T),
        sampler="elliptical_slice",
    )
    rate = Exp("rate", x)
    ObservedParameter("counts", Poisson(rate), counts)

ess_result = poisson_model.sample(
    1000, 200, n_chains=2, seed=0, chain_method="parallel", progress_bar=False
)
print("Poisson GRW samplers:", ess_result.sample_stats.samplers)
n_evals = ess_result.sample_stats[0]["n_evals"].double()
print(f"Mean likelihood evaluations per step: {n_evals.mean():.2f}")
print("Poisson GRW diagnostics:", check_diagnostics(ess_result))

# %%
# 2. Save / load round-trip
# -------------------------
# ``SamplingResult.save`` writes a plain weights_only-safe dictionary of tensors
# and metadata, and ``SamplingResult.load`` reconstructs the full result.
with tempfile.TemporaryDirectory() as tmpdir:
    archive_path = Path(tmpdir) / "elliptical_slice_poisson_result.pt"
    ess_result.save(archive_path)
    loaded_result = SamplingResult.load(archive_path)

torch.testing.assert_close(loaded_result["x"], ess_result["x"])
torch.testing.assert_close(loaded_result["rate"], ess_result["rate"])
assert loaded_result.summary().equals(ess_result.summary())

loo_orig = loo(ess_result)
loo_loaded = loo(loaded_result)
print(f"Round-trip ELPD-LOO: original {loo_orig.elpd:.3f}, loaded {loo_loaded.elpd:.3f}")

# %%
# 3. Latent GP classification with ``sampler="elliptical_slice"``
# ---------------------------------------------------------------
n_pts = 24
n_trials = 3
x_gp = torch.linspace(-2.5, 2.5, n_pts, dtype=dtype)
true_logits = 2.0 * torch.sin(1.2 * x_gp)
true_probs = torch.sigmoid(true_logits)
y_bin = torch.bernoulli(true_probs.expand(n_trials, n_pts))

with Model() as gp_model:
    X_data = Data("X", x_gp)
    f = LatentGP("f", X_data, RBF(lengthscale=1.0, variance=1.8))
    ObservedParameter("y", Bernoulli(logits=f), y_bin)

gp_result = gp_model.sample(
    1200, 250, n_chains=2, sampler="elliptical_slice", seed=1, chain_method="parallel", progress_bar=False
)
print("LatentGP samplers:", gp_result.sample_stats.samplers)
print("LatentGP diagnostics:", check_diagnostics(gp_result))

# %%
# Figures
# -------
rate_draws = loaded_result["rate"].reshape(-1, T)
prob_draws = torch.sigmoid(gp_result["f"].reshape(-1, n_pts))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")

ax = axes[0]
ax.bar(t, counts, color="lightgray", label="observed counts")
ax.fill_between(
    t, rate_draws.quantile(0.05, 0), rate_draws.quantile(0.95, 0),
    color="C0", alpha=0.3, linewidth=0, label="90% posterior band",
)
ax.plot(t, rate_draws.mean(0), color="C0", label="posterior mean")
ax.plot(t, torch.exp(log_rate_true), "k--", label="true rate")
ax.set_xlabel("time step t")
ax.set_ylabel("count / rate")
ax.set_title("GaussianRandomWalk + Poisson (elliptical_slice)")
ax.legend(frameon=False, fontsize="small")

ax = axes[1]
evals_flat = n_evals.reshape(-1).numpy()
bins = torch.arange(1, int(evals_flat.max()) + 2) - 0.5
ax.hist(evals_flat, bins=bins.numpy(), density=True, color="C1", alpha=0.75, edgecolor="white")
ax.axvline(evals_flat.mean(), color="black", linestyle="--", label=f"mean = {evals_flat.mean():.2f}")
ax.set_xlabel("likelihood evaluations per step")
ax.set_ylabel("density")
ax.set_title("Elliptical slice bracket shrinkage")
ax.legend(frameon=False, fontsize="small")

ax = axes[2]
ax.scatter(x_gp, y_bin.mean(0), color="gray", s=28, label=f"empirical rate ({n_trials} trials)")
ax.fill_between(
    x_gp, prob_draws.quantile(0.05, 0), prob_draws.quantile(0.95, 0),
    color="C2", alpha=0.3, linewidth=0, label="90% posterior band",
)
ax.plot(x_gp, prob_draws.mean(0), color="C2", label="posterior mean P(y=1)")
ax.plot(x_gp, true_probs, "k--", label="true P(y=1)")
ax.set_xlabel("x")
ax.set_ylabel("P(y = 1)")
ax.set_title("LatentGP + Bernoulli (sampler='elliptical_slice')")
ax.legend(frameon=False, fontsize="small")

plt.show()
