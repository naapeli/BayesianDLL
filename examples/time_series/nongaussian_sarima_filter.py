r"""
Non-Gaussian SARIMAX with SARIMA.latent
=======================================

:class:`~BayesianDLL.TimeSeries.SARIMA` marginalizes linear Gaussian state-space
dynamics analytically with the Kalman filter. When a time series has
**heavy-tailed innovations** (persistent jumps driven by Student-:math:`t`
shocks) or a **non-Gaussian observation likelihood** (such as Poisson counts),
:meth:`~BayesianDLL.TimeSeries.SARIMA.latent` applies the exact SARIMA
recursion deterministically to an arbitrary latent innovation sequence
:math:`\varepsilon_{1:T}` in a non-centered parameterization:

.. math::

    \varepsilon_t \stackrel{\text{i.i.d.}}{\sim} t_\nu(0, 1), \qquad
    u = \mathrm{SARIMA}(\phi, \theta, d, \sigma).\mathrm{latent}(\text{"u"}, \varepsilon), \qquad
    y_t \mid u_t \sim p(y_t \mid \mu_t + u_t).

Here we demonstrate two applications:

1. **Heavy-tailed Student-t AR(1) innovations** with a sudden persistent regime
   jump, comparing Gaussian :class:`~BayesianDLL.TimeSeries.SARIMA` against
   Student-:math:`t` :meth:`~BayesianDLL.TimeSeries.SARIMA.latent`.
2. **Poisson count time series** with an integrated latent ARIMA(1, 1, 0)
   log-rate built with :meth:`~BayesianDLL.TimeSeries.SARIMA.latent`.
"""

import warnings

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Exp, StationaryAR
from BayesianDLL.Distributions import HalfNormal, Normal, Poisson, StudentT, Uniform
from BayesianDLL.Evaluation import summary
from BayesianDLL.TimeSeries import SARIMA

torch.manual_seed(7)
dtype = torch.float64

# %%
# 1. Persistent jump under Student-t vs. Gaussian AR(1) innovations
# -----------------------------------------------------------------
# We simulate an AR(1) process (phi = 0.85, sigma = 0.35) with one large
# persistent innovation shock at t = 28, plus small Gaussian observation noise.
T1 = 60
phi_true, sigma_true, obs_true = 0.85, 0.35, 0.25
eps_true = 0.9 * torch.randn(T1, dtype=dtype)
eps_true[28] = 12.0  # sudden persistent innovational shock

u_true = torch.zeros(T1, dtype=dtype)
for t in range(T1):
    u_true[t] = (phi_true * u_true[t - 1] if t > 0 else 0.0) + sigma_true * eps_true[t]
y1 = u_true + obs_true * torch.randn(T1, dtype=dtype)

# Gaussian marginalized SARIMA (Kalman filter)
with Model() as gauss_model:
    phi_g = StationaryAR("phi", RandomParameter("r", Uniform(-1.0, 1.0), shape=1))
    sigma_g = RandomParameter("sigma", HalfNormal(2.0))
    obs_g = RandomParameter("obs_sd", HalfNormal(1.0))
    ObservedParameter("y", SARIMA(ar=phi_g, scale=sigma_g, obs_scale=obs_g), y1)

# Non-centered Student-t SARIMA.latent
with Model() as student_model:
    phi_t = StationaryAR("phi", RandomParameter("r", Uniform(-1.0, 1.0), shape=1))
    sigma_t = RandomParameter("sigma", HalfNormal(2.0))
    obs_t = RandomParameter("obs_sd", HalfNormal(1.0))
    eps_lat = RandomParameter("eps", StudentT(3.0, 0.0, 1.0), shape=T1)
    u_lat = SARIMA(ar=phi_t, scale=sigma_t).latent("u", eps_lat)
    ObservedParameter("y", Normal(u_lat, obs_t), y1)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    trace_g = gauss_model.sample(80, 80, n_chains=2, max_depth=6, seed=1, chain_method="vectorized", progress_bar=False)
    trace_t = student_model.sample(80, 80, n_chains=2, max_depth=6, seed=1, chain_method="vectorized", progress_bar=False)

print("=== Gaussian SARIMA (inflated scale due to jump) ===")
print(summary({"phi": trace_g["phi"], "sigma": trace_g["sigma"], "obs_sd": trace_g["obs_sd"]}).to_string())
print("\n=== Student-t SARIMA.latent (recovers scale & isolates shock) ===")
print(summary({"phi": trace_t["phi"], "sigma": trace_t["sigma"], "obs_sd": trace_t["obs_sd"]}).to_string())
print(f"true values: phi = {phi_true}, sigma = {sigma_true}, obs_sd = {obs_true}")

# %%
# 2. Poisson counts with an integrated ARIMA(1, 1, 0) log-rate
# ------------------------------------------------------------
T2 = 50
tt2 = torch.arange(T2, dtype=dtype)
x_reg = torch.sin(2.0 * torch.pi * tt2 / 12.0)
log_rate_true = 1.6 + 0.45 * x_reg + 0.025 * tt2 + 0.35 * torch.cos(tt2 / 8.0)
y_counts = torch.poisson(torch.exp(log_rate_true))

with Model() as poisson_model:
    phi_p = StationaryAR("phi", RandomParameter("r", Uniform(-0.9, 0.9), shape=1))
    sigma_p = RandomParameter("sigma", HalfNormal(0.5))
    z0_p = RandomParameter("z0", Normal(1.5, 1.5))
    beta_p = RandomParameter("beta", Normal(0.0, 2.0))
    eps_p = RandomParameter("eps", Normal(0.0, 1.0), shape=T2)
    u_p = SARIMA(ar=phi_p, d=1, scale=sigma_p).latent("u", eps_p, init=z0_p)
    X_node = Data("x", x_reg)
    rate_p = Exp("rate", u_p + beta_p * X_node)
    ObservedParameter("counts", Poisson(rate_p), y_counts)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    trace_p = poisson_model.sample(80, 80, n_chains=2, max_depth=6, seed=2, chain_method="vectorized", progress_bar=False)

print("\n=== Poisson counts with integrated SARIMA.latent log-rate ===")
print(summary({"phi": trace_p["phi"], "sigma": trace_p["sigma"], "beta": trace_p["beta"]}).to_string())

# %%
# Figures
# -------
u_draws = trace_t["u"].reshape(-1, T1)
eps_draws = trace_t["eps"].reshape(-1, T1)
rate_draws = trace_p["rate"].reshape(-1, T2)
q = torch.tensor([0.05, 0.5, 0.95], dtype=dtype)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout="constrained")

ax = axes[0]
lo, med, hi = u_draws.quantile(q, dim=0)
ax.scatter(range(T1), y1, s=12, color="0.4", label="observed y")
ax.fill_between(range(T1), lo, hi, color="C0", alpha=0.25, linewidth=0, label="Student-t 90% band")
ax.plot(med, color="C0", lw=1.6, label="Student-t median u_t")
ax.plot(u_true, "k--", lw=1.1, label="true latent u_t")
ax.set(xlabel="t", title="Student-t SARIMA.latent tracks jump")
ax.legend(frameon=False, fontsize="x-small")

ax = axes[1]
ax.bar(range(T1), eps_draws.mean(0), color="C1", alpha=0.8, label=r"posterior mean $\varepsilon_t$")
ax.axvline(28, color="black", linestyle="--", lw=1.0, label="true shock (t = 28)")
ax.set(xlabel="t", title=r"Recovered Student-$t$ innovations $\varepsilon_t$")
ax.legend(frameon=False, fontsize="x-small")

ax = axes[2]
lo_r, med_r, hi_r = rate_draws.quantile(q, dim=0)
ax.scatter(range(T2), y_counts, s=14, color="0.4", label="observed counts")
ax.fill_between(range(T2), lo_r, hi_r, color="C2", alpha=0.25, linewidth=0, label="90% rate band")
ax.plot(med_r, color="C2", lw=1.6, label="posterior median rate")
ax.plot(torch.exp(log_rate_true), "k--", lw=1.1, label="true rate")
ax.set(xlabel="t", title="Poisson ARIMA(1,1,0) + regressor")
ax.legend(frameon=False, fontsize="x-small")

plt.show()
