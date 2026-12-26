r"""
Structural Time Series Decomposition
====================================

:class:`~BayesianDLL.TimeSeries.TimeSeries` builds additive Gaussian state-space
models by combining stochastic components with ``+``—and directly accepts normal
``BayesianDLL`` parameters and deterministic expressions (such as ``X @ beta``)
via ``+``:

.. math::

    y_t = \mu_t + \gamma_t + X_t \beta + \varepsilon_t, \qquad
    \varepsilon_t \sim \mathcal{N}(0, \sigma_y^2),

where :math:`\mu_t` is a :class:`~BayesianDLL.TimeSeries.Trend`,
:math:`\gamma_t` is a :class:`~BayesianDLL.TimeSeries.Seasonal` component,
:math:`X_t \beta` is added directly via ``+``, and :math:`\varepsilon_t` is
:class:`~BayesianDLL.TimeSeries.WhiteNoise`.

The Kalman filter marginalizes out all latent states and missing (``nan``)
observations, so NUTS samples only the noise scales and regression
coefficients. Afterwards, :meth:`~BayesianDLL.TimeSeries.TimeSeries.decompose`
recovers each component's smoothed contribution and
:meth:`~BayesianDLL.TimeSeries.TimeSeries.forecast` predicts future values
given future regressor offsets.
"""

import math
import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Distributions import HalfNormal, Normal
from BayesianDLL.Evaluation import summary
from BayesianDLL.TimeSeries import Seasonal, TimeSeries, Trend, WhiteNoise


torch.manual_seed(11)
dtype = torch.float64

# %%
# Simulated series with a missing gap
# -----------------------------------
# Six years of monthly data (72 steps) plus a 12-step holdout, combining a
# smooth trend, an annual seasonal wave, and two exogenous regressors.
T_obs = 72
T_fut = 12
T_all = T_obs + T_fut
t_all = torch.arange(T_all, dtype=dtype)

# Evolving smooth trend
state = torch.tensor([10.0, 0.14], dtype=dtype)
trend_list = []
for _ in range(T_all):
    trend_list.append(state[0])
    state = torch.tensor([state[0] + state[1], state[1] + 0.015 * torch.randn((), dtype=dtype)], dtype=dtype)
trend_all = torch.stack(trend_list)

# Period-12 seasonal pattern (2 harmonics)
w = 2.0 * math.pi * t_all / 12.0
seasonal_all = 1.6 * torch.sin(w) + 0.7 * torch.cos(w) + 0.5 * torch.sin(2.0 * w)

# Two exogenous regressors
X_all = torch.stack([
    (torch.rand(T_all, dtype=dtype) < 0.2).to(dtype),        # binary promo indicator
    torch.randn(T_all, dtype=dtype),                         # standardized continuous covariate
], dim=-1)
beta_true = torch.tensor([1.8, -0.75], dtype=dtype)
exog_all = X_all @ beta_true

obs_sd_true = 0.45
y_all = trend_all + seasonal_all + exog_all + obs_sd_true * torch.randn(T_all, dtype=dtype)

# Observed training window with an 8-month missing gap and isolated missing points
y_obs = y_all[:T_obs].clone()
missing = torch.zeros(T_obs, dtype=torch.bool)
missing[32:40] = True
missing[[11, 55]] = True
y_obs[missing] = float("nan")
observed = ~missing

X_obs, X_fut = X_all[:T_obs], X_all[T_obs:]
y_fut_true = y_all[T_obs:]

# %%
# Structural model and NUTS sampling
# ----------------------------------
eye2 = torch.eye(2, dtype=dtype)
with Model() as model:
    slope_sd = RandomParameter("slope_sd", HalfNormal(0.2))
    seas_sd = RandomParameter("seas_sd", HalfNormal(0.2))
    beta = RandomParameter("beta", Normal(0.0, 3.0), shape=2)
    obs_sd = RandomParameter("obs_sd", HalfNormal(1.5))
    X_node = Data("X", X_obs)

    ts = TimeSeries(
        Trend(slope_scale=slope_sd, init_cov=100.0 * eye2, name="trend")
        + Seasonal(period=12, scale=seas_sd, method="trigonometric", harmonics=2, name="seasonal")
        + X_node @ beta
        + WhiteNoise(obs_sd)
    )
    ObservedParameter("y", ts, y_obs)

trace = model.sample(100, 120, n_chains=2, max_depth=6, seed=3, chain_method="vectorized", progress_bar=False)
print(summary({"slope_sd": trace["slope_sd"], "seas_sd": trace["seas_sd"], "beta": trace["beta"], "obs_sd": trace["obs_sd"]}).to_string())
print(f"true values: beta = {beta_true.tolist()}, obs_sd = {obs_sd_true}")

# %%
# Posterior decomposition and forecast
# ------------------------------------
slope_d = trace["slope_sd"].reshape(-1)
seas_d = trace["seas_sd"].reshape(-1)
beta_d = trace["beta"].flatten(0, 1)
obs_d = trace["obs_sd"].reshape(-1)
keep = torch.linspace(0, len(obs_d) - 1, 80).long()

exog_obs_d = beta_d[keep] @ X_obs.T
exog_fut_d = beta_d[keep] @ X_fut.T

posterior = TimeSeries(
    Trend(slope_scale=slope_d[keep], init_cov=100.0 * eye2, name="trend")
    + Seasonal(period=12, scale=seas_d[keep], method="trigonometric", harmonics=2, name="seasonal")
    + exog_obs_d
    + WhiteNoise(obs_d[keep])
)

dec = posterior.decompose(y_obs, method="smooth")


def _summarize_component(entry):
    mean = entry["mean"].mean(0)
    sd = (entry["variance"].mean(0) + entry["mean"].var(0)).sqrt()
    return mean, sd


trend_mean, trend_sd = _summarize_component(dec["trend"])
seas_mean, seas_sd = _summarize_component(dec["seasonal"])
exog_mean, exog_sd = _summarize_component(dec["offset"])
total_mean = trend_mean + seas_mean + exog_mean

fc = posterior.forecast(y_obs, steps=T_fut, n_samples=5, future_offset=exog_fut_d).reshape(-1, T_fut)
q05, q50, q95 = fc.quantile(torch.tensor([0.05, 0.5, 0.95], dtype=dtype), dim=0)

print(f"Trend RMSE:     {(trend_mean - trend_all[:T_obs]).pow(2).mean().sqrt():.3f}")
print(f"Seasonal RMSE:  {(seas_mean - seasonal_all[:T_obs]).pow(2).mean().sqrt():.3f}")
print(f"Exogenous RMSE: {(exog_mean - exog_all[:T_obs]).pow(2).mean().sqrt():.3f}")
print(f"Forecast RMSE:  {(q50 - y_fut_true).pow(2).mean().sqrt():.3f}")

# %%
# Figures
# -------
t_obs = t_all[:T_obs]
t_fut = t_all[T_obs:]
fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.2), layout="constrained")

ax = axes[0, 0]
ax.axvspan(32, 39, color="gray", alpha=0.15, linewidth=0, label="missing gap")
ax.scatter(t_obs[observed], y_obs[observed], s=10, color="0.4", label="observations")
ax.plot(t_obs, total_mean, color="C0", lw=1.6, label="smoothed signal")
ax.fill_between(t_fut, q05, q95, color="C1", alpha=0.25, linewidth=0, label="forecast 90% band")
ax.plot(t_fut, q50, color="C1", lw=1.6, label="forecast median")
ax.scatter(t_fut, y_fut_true, s=14, color="k", marker="x", label="held-out truth")
ax.set(xlabel="t", ylabel="y", title="Composite series & 12-step forecast")
ax.legend(frameon=False, fontsize="x-small", loc="upper left")

for ax, name, mean, sd, truth, color in [
    (axes[0, 1], "Trend component", trend_mean, trend_sd, trend_all[:T_obs], "C0"),
    (axes[1, 0], "Seasonal component (period 12)", seas_mean, seas_sd, seasonal_all[:T_obs], "C2"),
    (axes[1, 1], "Exogenous regression effect", exog_mean, exog_sd, exog_all[:T_obs], "C3"),
]:
    ax.axvspan(32, 39, color="gray", alpha=0.15, linewidth=0)
    ax.fill_between(t_obs, mean - 1.645 * sd, mean + 1.645 * sd, color=color, alpha=0.25, linewidth=0, label="90% band")
    ax.plot(t_obs, mean, color=color, lw=1.6, label="posterior mean")
    ax.plot(t_obs, truth, "k--", lw=1.1, label="true component")
    ax.set(xlabel="t", title=name)
    ax.legend(frameon=False, fontsize="x-small", loc="upper left")

plt.show()
