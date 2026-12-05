"""
Sampler Diagnostics and Simulation-Based Calibration
====================================================

This example demonstrates BayesianDLL's posterior diagnostic and calibration workflow:

* **Convergence & geometry**: :func:`~BayesianDLL.Evaluation.check_diagnostics`,
  :func:`~BayesianDLL.Evaluation.Graphics.plot_pair`,
  :func:`~BayesianDLL.Evaluation.Graphics.plot_rank`, and
  :func:`~BayesianDLL.Evaluation.Graphics.plot_energy` detect funnel divergences,
  poor chain mixing, and energy-transition issues.
* **Method comparison & LOO**: :func:`~BayesianDLL.Evaluation.Graphics.plot_forest`
  compares NUTS, bbvi, and Laplace intervals, while
  :func:`~BayesianDLL.Evaluation.Graphics.plot_loo_diagnostics` checks PSIS-LOO
  Pareto :math:`\\hat{k}` and LOO-PIT calibration.
* **Simulation-Based Calibration (SBC)**: :func:`~BayesianDLL.Evaluation.sbc`
  and :func:`~BayesianDLL.Evaluation.Graphics.plot_sbc` check that prior draws
  rank uniformly within posterior draws across simulated datasets (flat ranks =
  calibrated; U-shaped = too narrow; hump-shaped = too wide; skewed = biased).
"""

import warnings

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Guide, Model, ObservedParameter, RandomParameter, laplace, plate
from BayesianDLL.Deterministic import Exp
from BayesianDLL.Distributions import HalfNormal, LogNormal, Normal
from BayesianDLL.Evaluation import Graphics, check_diagnostics, loo, sbc
from BayesianDLL.Variational import bbvi


torch.manual_seed(7)
dtype = torch.float64

# %%
# 1. Diagnosing funnel geometry and reparameterization
# ----------------------------------------------------
# A centred hierarchical funnel ``v ~ Normal(0, 1.5)``, ``z ~ Normal(0, exp(v))``
# has a narrow neck at negative ``v`` where curvature spikes and leapfrog
# integration diverges. Non-centring (``z = z_raw * exp(v)``) removes the
# funnel so NUTS explores cleanly with zero divergences.
with Model() as centred_funnel:
    v = RandomParameter("v", Normal(0.0, 1.5))
    RandomParameter("z", Normal(0.0, Exp("sigma", v)), shape=2)

with Model() as noncentred_funnel:
    v = RandomParameter("v", Normal(0.0, 1.5))
    z_raw = RandomParameter("z_raw", Normal(0.0, 1.0), shape=2)
    z = z_raw * Exp("sigma", v)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    centred_res = centred_funnel.sample(
        200, 150, n_chains=2, delta=0.65, max_depth=6, seed=0, chain_method="vectorized",
        check_convergence=False, progress_bar=False,
    )
    noncentred_res = noncentred_funnel.sample(
        200, 150, n_chains=2, delta=0.85, max_depth=6, seed=0, chain_method="vectorized",
        progress_bar=False,
    )

print("--- Centred funnel diagnostics ---")
print(check_diagnostics(centred_res))
print("\n--- Non-centred funnel diagnostics ---")
print(check_diagnostics(noncentred_res))

axes_pair = Graphics.plot_pair(centred_res, divergences=True, kind="scatter")
axes_pair[0, 0].figure.suptitle("Centred funnel: divergences in the narrow neck")

# %%
# 2. Rank, energy, forest, and LOO diagnostics on a regression fit
# ----------------------------------------------------------------
n_obs = 30
x_vals = torch.linspace(-1.5, 1.5, n_obs, dtype=dtype)
y_obs = 0.8 + 1.4 * x_vals + 0.6 * torch.randn(n_obs, dtype=dtype)

with Model() as reg_model:
    x_data = Data("x", x_vals)
    intercept = RandomParameter("intercept", Normal(0.0, 2.5))
    slope = RandomParameter("slope", Normal(0.0, 2.5))
    sigma = RandomParameter("sigma", HalfNormal(1.5))
    mu = intercept + slope * x_data
    with plate("observations", n_obs):
        ObservedParameter("y", Normal(mu, sigma), y_obs)

nuts_reg = reg_model.sample(250, 150, n_chains=2, seed=1, delta=0.85, max_depth=6, chain_method="vectorized", progress_bar=False)
print("\n--- Regression NUTS diagnostics ---")
print(check_diagnostics(nuts_reg))

guide = Guide(reg_model, default_family="mean_field")
bbvi(reg_model, guide, n_samples=4, epochs=300, lr=0.04, lrd=0.998, verbose=False)
bbvi_reg = guide.sample(500)

lap_reg = laplace(reg_model, epochs=150, lr=0.05)
lap_draws = lap_reg.sample(500)

loo_reg = loo(nuts_reg, pointwise=True)
pred_reg = reg_model.posterior_predicative(nuts_reg, n_samples=40, samples_per_step=5, progress_bar=False)

axes_rank = Graphics.plot_rank(nuts_reg, kind="hist", bins=16)
axes_rank[0].figure.suptitle("Rank histograms across chains")

fig_diag, axes_diag = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
Graphics.plot_energy(nuts_reg, ax=axes_diag[0])
Graphics.plot_forest(
    {"NUTS": nuts_reg, "BBVI": bbvi_reg, "Laplace": lap_draws},
    hdi_prob=0.94,
    ax=axes_diag[1],
)
axes_diag[1].set_title("NUTS vs. BBVI vs. Laplace (94% ETI)")

fig_loo, axes_loo = plt.subplots(1, 2, figsize=(11, 4.0), layout="constrained")
Graphics.plot_loo_diagnostics(loo_reg, loo_pit_data=(pred_reg, y_obs, nuts_reg), axes=axes_loo)
fig_loo.suptitle("PSIS-LOO Pareto k and LOO-PIT calibration")

# %%
# 3. Simulation-Based Calibration (SBC)
# -------------------------------------
# Generate 20 synthetic datasets from the prior predictive distribution, fit
# each one with NUTS, and tally the rank of each true prior draw within the
# thinned posterior draws. Flat histograms and ECDF differences inside the
# confidence bands confirm that the sampler and model are calibrated.
with Model() as sbc_model:
    mu = RandomParameter("mu", Normal(0.0, 2.0))
    sigma = RandomParameter("sigma", LogNormal(0.0, 0.35))
    with plate("data", 20):
        ObservedParameter("y", Normal(mu, sigma), torch.zeros(20, dtype=dtype))

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    sbc_res = sbc(
        sbc_model,
        n_simulations=20,
        n_samples=60,
        warmup=60,
        n_chains=2,
        thin=2,
        max_depth=6,
        seed=2,
        chain_method="vectorized",
        show_progress=False,
    )

print("\n--- Simulation-Based Calibration summary ---")
print(sbc_res)
print(sbc_res.summary().to_string())

axes_sbc_hist = Graphics.plot_sbc(sbc_res, kind="hist", bins=8)
axes_sbc_hist[0].figure.suptitle("SBC rank histograms (20 simulations)")

axes_sbc_ecdf = Graphics.plot_sbc(sbc_res, kind="ecdf_diff")
axes_sbc_ecdf[0].figure.suptitle("SBC rank ECDF differences")
plt.show()
