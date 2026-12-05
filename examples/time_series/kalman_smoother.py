r"""
Kalman Smoother and Posterior State Trajectories
================================================

In a linear-Gaussian state-space model,

.. math::

    y_t = Z \alpha_t + \varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0, H), \qquad
    \alpha_{t+1} = T \alpha_t + R \eta_t, \quad \eta_t \sim \mathcal{N}(0, Q),

there are two distinct ways to infer the latent state :math:`\alpha_t` after
fitting the noise parameters:

* :meth:`~BayesianDLL.TimeSeries.StateSpace.smooth` runs the
  **Rauch-Tung-Striebel (RTS) smoother**, returning both the forward-filtered
  moments :math:`p(\alpha_t \mid y_{1:t})` and the full-sample smoothed moments
  :math:`p(\alpha_t \mid y_{1:N})`. Filtering only uses past and current data,
  so uncertainty grows across missing observations and jumps when data resume;
  smoothing conditions on future observations too and bridges gaps cleanly.
* :meth:`~BayesianDLL.TimeSeries.StateSpace.sample_states` runs the
  **Durbin-Koopman simulation smoother**, drawing exact joint posterior state
  trajectories :math:`\alpha_{1:N} \mid y_{1:N}, \theta` across time (unlike
  marginal smoothed intervals, each trajectory preserves temporal smoothness
  and slope-level correlations).

Here we fit a smooth-trend model (local linear trend with noise on the slope)
to a series with a missing block of observations (``nan``), infer the scale
parameters via NUTS, and compare filtered intervals, smoothed intervals, and
joint state trajectory draws.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Distributions import HalfNormal
from BayesianDLL.Evaluation import summary
from BayesianDLL.TimeSeries import StateSpace


torch.manual_seed(5)
dtype = torch.float64

# %%
# Simulate a local linear trend with missing observations
# -------------------------------------------------------
T_obs = 60
sd_true = {"slope": 0.045, "obs": 0.55}
transition = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=dtype)
design = torch.tensor([[1.0, 0.0]], dtype=dtype)
selection = torch.tensor([[0.0], [1.0]], dtype=dtype)

state = torch.tensor([0.0, 0.12], dtype=dtype)
levels, slopes, y = [], [], []
for _ in range(T_obs):
    levels.append(state[0])
    slopes.append(state[1])
    y.append(state[0] + sd_true["obs"] * torch.randn((), dtype=dtype))
    state = transition @ state + selection[:, 0] * sd_true["slope"] * torch.randn((), dtype=dtype)
level_true, slope_true, y = torch.stack(levels), torch.stack(slopes), torch.stack(y)

missing = torch.zeros(T_obs, dtype=torch.bool)
missing[24:36] = True
missing[[8, 14, 46, 52]] = True
y_obs = torch.where(missing, torch.full_like(y, float("nan")), y)
observed = ~missing

# %%
# Infer system noise scales with NUTS
# -----------------------------------
eye = torch.eye(2, dtype=dtype)
with Model() as model:
    slope_sd = RandomParameter("slope_sd", HalfNormal(0.5), shape=(1, 1))
    obs_sd = RandomParameter("obs_sd", HalfNormal(2.0), shape=(1, 1))
    Q = slope_sd ** 2
    H = obs_sd ** 2
    ObservedParameter(
        "y",
        StateSpace(transition, design, Q, observation_cov=H, selection=selection, init_cov=25.0 * eye),
        y_obs.unsqueeze(-1),
    )

result = model.sample(100, 100, n_chains=2, max_depth=6, seed=1, chain_method="vectorized", progress_bar=False)
print(summary({"slope_sd": result["slope_sd"], "obs_sd": result["obs_sd"]}).to_string())
print(f"true values: slope_sd = {sd_true['slope']}, obs_sd = {sd_true['obs']}")

# %%
# RTS smoother and simulation smoother over posterior draws
# ---------------------------------------------------------
slope_draws = result["slope_sd"].reshape(-1)
obs_draws = result["obs_sd"].reshape(-1)
keep = torch.linspace(0, len(obs_draws) - 1, 80).long()
posterior = StateSpace(
    transition,
    design,
    (slope_draws[keep] ** 2).reshape(-1, 1, 1),
    observation_cov=(obs_draws[keep] ** 2).reshape(-1, 1, 1),
    selection=selection,
    init_cov=25.0 * eye,
)

sm = posterior.smooth(y_obs.unsqueeze(-1))
traj = posterior.sample_states(y_obs.unsqueeze(-1), n_samples=1)[0]  # (80, T_obs, 2)

# Combine within-draw state covariance and between-draw mean variance (law of total variance).
filt_mean = sm["filtered_mean"][..., 0].mean(0)
filt_sd = (sm["filtered_cov"][..., 0, 0].mean(0) + sm["filtered_mean"][..., 0].var(0)).sqrt()

sm_mean = sm["smoothed_mean"][..., 0].mean(0)
sm_sd = (sm["smoothed_cov"][..., 0, 0].mean(0) + sm["smoothed_mean"][..., 0].var(0)).sqrt()

gap_rmse_filt = (filt_mean[24:36] - level_true[24:36]).pow(2).mean().sqrt()
gap_rmse_sm = (sm_mean[24:36] - level_true[24:36]).pow(2).mean().sqrt()
print(f"Gap RMSE (t=24..35): filtered {gap_rmse_filt:.3f}, smoothed {gap_rmse_sm:.3f}")
print(f"Max gap SD (t=24..35): filtered {filt_sd[24:36].max():.3f}, smoothed {sm_sd[24:36].max():.3f}")

# %%
# Figures
# -------
t = torch.arange(T_obs)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), layout="constrained")

ax = axes[0]
ax.axvspan(24, 35, color="gray", alpha=0.15, linewidth=0, label="missing gap")
ax.scatter(t[observed], y_obs[observed], s=10, color="gray", label="observations")
ax.fill_between(
    t, filt_mean - 1.645 * filt_sd, filt_mean + 1.645 * filt_sd,
    color="C0", alpha=0.2, linewidth=0, label="filtered 90% band",
)
ax.plot(t, filt_mean, color="C0", linestyle=":", linewidth=1.4, label="filtered mean")
ax.fill_between(
    t, sm_mean - 1.645 * sm_sd, sm_mean + 1.645 * sm_sd,
    color="C1", alpha=0.3, linewidth=0, label="smoothed 90% band",
)
ax.plot(t, sm_mean, color="C1", linewidth=1.8, label="smoothed mean")
ax.plot(t, level_true, "k--", linewidth=1.2, label="true level")
ax.set_xlabel("t")
ax.set_ylabel("level")
ax.set_title("Filtered vs. RTS-smoothed level")
ax.legend(frameon=False, fontsize="x-small", loc="upper left")

ax = axes[1]
ax.axvspan(24, 35, color="gray", alpha=0.15, linewidth=0, label="missing gap")
for i in range(12):
    ax.plot(
        t, traj[i, :, 0], color="C2", alpha=0.35, linewidth=1.0,
        label="posterior state draws" if i == 0 else None,
    )
ax.plot(t, sm_mean, color="C1", linewidth=1.8, label="smoothed mean")
ax.plot(t, level_true, "k--", linewidth=1.2, label="true level")
ax.set_xlabel("t")
ax.set_ylabel("level")
ax.set_title("Durbin-Koopman simulation smoother trajectories")
ax.legend(frameon=False, fontsize="small", loc="upper left")

plt.show()
