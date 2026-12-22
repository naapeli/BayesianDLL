r"""
Smooth Trend with Missing Observations
======================================

A smooth-trend model describes an observed series :math:`y_t` as a latent
level :math:`\mu_t` with a slowly evolving slope :math:`\beta_t` plus
observation noise:

.. math::

    y_t = \mu_t + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, \sigma_y^2),

.. math::

    \mu_{t+1} = \mu_t + \beta_t, \qquad
    \beta_{t+1} = \beta_t + \eta_t, \qquad \eta_t \sim \mathcal{N}(0, \sigma_\beta^2).

:class:`~BayesianDLL.TimeSeries.TimeSeries` with
:class:`~BayesianDLL.TimeSeries.Trend` and
:class:`~BayesianDLL.TimeSeries.WhiteNoise` marginalizes out the latent states
and any missing (``nan``) observations via the Kalman filter, so NUTS samples
only the noise scales :math:`\sigma_\beta` and :math:`\sigma_y`. After
sampling, :meth:`~BayesianDLL.TimeSeries.TimeSeries.filter` recovers the
filtered level and :meth:`~BayesianDLL.TimeSeries.TimeSeries.forecast`
simulates future observations.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Distributions import HalfNormal
from BayesianDLL.Evaluation import summary
from BayesianDLL.TimeSeries import TimeSeries, Trend, WhiteNoise

torch.manual_seed(3)
dtype = torch.float64

# %%
# Simulated series with a missing gap
# -----------------------------------
# Start at level 0 with slope 0.1, then mask out a 12-step block and five
# isolated observations.
T_obs = 60
sd_true = dict(slope=0.04, obs=0.6)
transition = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=dtype)
selection = torch.tensor([[0.0], [1.0]], dtype=dtype)

state = torch.tensor([0.0, 0.1], dtype=dtype)
levels, y = [], []
for _ in range(T_obs):
    levels.append(state[0])
    y.append(state[0] + sd_true["obs"] * torch.randn((), dtype=dtype))
    state = transition @ state + selection[:, 0] * sd_true["slope"] * torch.randn((), dtype=dtype)
level_true, y = torch.stack(levels), torch.stack(y)

missing = torch.zeros(T_obs, dtype=torch.bool)
missing[28:40] = True
missing[torch.randperm(T_obs)[:5]] = True
y_obs = torch.where(missing, torch.full_like(y, float("nan")), y)
observed = ~missing
print(f"{int(missing.sum())} of {T_obs} observations are missing")

# %%
# Model and posterior inference
# -----------------------------
# Use a wide initial covariance (``init_cov``) for the non-stationary state and
# leave ``level_scale=None`` so process noise enters only the slope.
eye = torch.eye(2, dtype=dtype)
with Model() as model:
    slope_sd = RandomParameter("slope_sd", HalfNormal(0.5))
    obs_sd = RandomParameter("obs_sd", HalfNormal(2.0))
    ObservedParameter(
        "y",
        TimeSeries(Trend(slope_scale=slope_sd, init_cov=25.0 * eye) + WhiteNoise(obs_sd)),
        y_obs,
    )

result = model.sample(80, 100, n_chains=2, max_depth=6, seed=1, chain_method="vectorized", progress_bar=False)
print(summary({"slope_sd": result["slope_sd"], "obs_sd": result["obs_sd"]}).to_string())
print(f"true values: slope sd {sd_true['slope']}, observation sd {sd_true['obs']}")

# %%
# Filtered level and forecast
# ---------------------------
# Passing 80 posterior draws runs the Kalman filter across all draws at once.
# Because filtering uses data only up to time ``t``, uncertainty widens across
# the missing gap and contracts when observations resume.
slope_sd = result["slope_sd"].reshape(-1)
obs_sd = result["obs_sd"].reshape(-1)
keep = torch.linspace(0, len(obs_sd) - 1, 80).long()
slope_sd, obs_sd = slope_sd[keep], obs_sd[keep]
posterior = TimeSeries(
    Trend(slope_scale=slope_sd, init_cov=25.0 * eye) + WhiteNoise(obs_sd)
)

out = posterior.filter(y_obs)
a, P = out["predicted_mean"][:, :-1], out["predicted_cov"][:, :-1]  # (draws, N, 2), (draws, N, 2, 2)
v, F = out["innovations"][..., 0], out["innovation_cov"][..., 0, 0]
gain = P[..., 0, 0] / F
filtered_level = a[..., 0] + torch.where(observed, gain * v, torch.zeros_like(v))
filtered_var = P[..., 0, 0] - torch.where(observed, P[..., 0, 0] ** 2 / F, torch.zeros_like(F))
mean_level = filtered_level.mean(0)
sd_level = (filtered_var.mean(0) + filtered_level.var(0)).sqrt()  # law of total variance
err = mean_level - level_true
inside = ((level_true - mean_level).abs() < 1.645 * sd_level).double().mean()
print(f"rmse of the filtered level at the observed times: {err[observed].pow(2).mean().sqrt():.3f} "
      f"(raw observations: {(y_obs - level_true)[observed].pow(2).mean().sqrt():.3f}); "
      f"inside the gap: {err[28:40].pow(2).mean().sqrt():.3f}")
print(f"filtered sd of the level: {sd_level[observed].mean():.2f} where observed, "
      f"{sd_level[28:40].max():.2f} at most inside the gap; true level inside the 90% band at {100 * inside:.0f}% of the times")

steps = 15
future = posterior.forecast(y_obs, steps, n_samples=1)[0]  # (draws, steps)
q05, q50, q95 = future.quantile(torch.tensor([0.05, 0.5, 0.95], dtype=dtype), dim=0)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained", gridspec_kw={"width_ratios": [2, 1]})
ax = axes[0]
t = torch.arange(T_obs)
ax.axvspan(28, 39, color="gray", alpha=0.15, linewidth=0, label="gap")
ax.scatter(t[observed], y_obs[observed], s=8, color="gray", label="observations")
ax.fill_between(t, mean_level - 1.645 * sd_level, mean_level + 1.645 * sd_level, color="C0", alpha=0.3, linewidth=0)
ax.plot(t, mean_level, color="C0", label="filtered level (90% band)")
ax.plot(t, level_true, "k--", label="true level")
ax.set_xlabel("t")
ax.set_title("Filtered level")
ax.legend(frameon=False, fontsize="small", loc="upper left")

ax = axes[1]
tf = torch.arange(T_obs, T_obs + steps)
ax.scatter(t[-30:], y_obs[-30:], s=8, color="gray", label="observations")
ax.fill_between(tf, q05, q95, color="C1", alpha=0.3, linewidth=0)
ax.plot(tf, q50, color="C1", label="forecast median (90% band)")
ax.set_xlabel("t")
ax.set_title("Forecast of the observations")
ax.legend(frameon=False, fontsize="small", loc="upper left")
plt.show()
