r"""
AR(p): Direct AR Likelihood vs. Kalman Filter
=============================================

An autoregressive process can be specified in two equivalent ways with
:class:`~BayesianDLL.TimeSeries.TimeSeries`:

* :class:`~BayesianDLL.TimeSeries.AR` with
  :class:`~BayesianDLL.TimeSeries.Constant` evaluates the exact AR(:math:`p`)
  joint density directly, using the stationary distribution for the first
  :math:`p` steps.
* :class:`~BayesianDLL.TimeSeries.ARMA` with
  :class:`~BayesianDLL.TimeSeries.Constant` evaluates the same likelihood via
  the general Kalman filter, which also supports moving-average terms, missing
  observations, observation noise, and additive structural components.

Both define the exact likelihood of the same model, so their posteriors agree
up to Monte Carlo error while :class:`~BayesianDLL.TimeSeries.AR` runs faster.
Here we fit an AR(2) series both ways with NUTS (using
:class:`~BayesianDLL.Deterministic.StationaryAR` to enforce stationarity) and
compare the posteriors and run times.
"""

import time

import matplotlib.pyplot as plt
import pandas as pd
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import StationaryAR
from BayesianDLL.Distributions import HalfNormal, Normal, Uniform
from BayesianDLL.Evaluation import summary
from BayesianDLL.TimeSeries import AR, ARMA, Constant, TimeSeries

torch.manual_seed(3)
dtype = torch.float64

# %%
# Simulated AR(2) series
# ----------------------
n_steps = 50
phi_true = torch.tensor([0.6, -0.3], dtype=dtype)
sigma_true, mu_true = 0.8, 1.5
y = TimeSeries(AR(phi_true, sigma_true) + Constant(mu_true), n_steps=n_steps).sample(1)[0]


# %%
# Fit the same model both ways
# ----------------------------
# ``AR`` evaluates the direct AR(2) likelihood; ``ARMA`` evaluates the same
# model through the Kalman filter.
def build(likelihood):
    with Model() as model:
        pacf = RandomParameter("pacf", Uniform(-1.0, 1.0), shape=2)
        phi = StationaryAR("phi", pacf)
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        mu = RandomParameter("mu", Normal(0.0, 5.0))
        ObservedParameter("y", likelihood(phi, sigma, mu), y)
    return model


likelihoods = {
    "AR (direct O(T) Markov)": lambda phi, sigma, mu: TimeSeries(AR(phi, sigma) + Constant(mu)),
    "ARMA (Kalman filter)": lambda phi, sigma, mu: TimeSeries(ARMA(ar=phi, scale=sigma) + Constant(mu)),
}
results, seconds = {}, {}
for name, likelihood in likelihoods.items():
    model = build(likelihood)
    start = time.perf_counter()
    results[name] = model.sample(80, 80, n_chains=2, max_depth=6, seed=1, chain_method="vectorized", progress_bar=False)
    seconds[name] = time.perf_counter() - start
    print(f"{name}: divergences = {sum(results[name].divergences)}, {seconds[name]:.1f} s")

# %%
# Compare posteriors and run times
# --------------------------------
names = list(likelihoods)
rows = []
for name in names:
    table = summary({"phi": results[name]["phi"], "sigma": results[name]["sigma"], "mu": results[name]["mu"]})
    table.insert(0, "model", name)
    rows.append(table)
print(pd.concat(rows).to_string())
print(f"run time of Kalman relative to direct Markov: {seconds[names[1]] / seconds[names[0]]:.1f}x")

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
truths = [phi_true[0], phi_true[1], mu_true]
labels = [r"$\phi_1$", r"$\phi_2$", r"$\mu$"]
for i, (ax, truth, label) in enumerate(zip(axes, truths, labels)):
    for name, color in zip(names, ("C0", "C1")):
        r = results[name]
        draws = (r["phi"][..., i] if i < 2 else r["mu"]).reshape(-1)
        ax.hist(draws, bins=40, density=True, alpha=0.5, color=color, label=name)
    ax.axvline(float(truth), color="black", linestyle="--", linewidth=1)
    ax.set_title(label)
axes[0].legend(frameon=False, fontsize="small")
plt.show()
