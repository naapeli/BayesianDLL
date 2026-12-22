r"""
Regime-Switching Hidden Markov Model (HMM)
==========================================

In a discrete-state Hidden Markov Model, a latent regime
:math:`z_t \in \{0, \dots, K-1\}` evolves as a first-order Markov chain and
selects the observation distribution at each time step:

.. math::

    z_0 \sim \mathrm{Categorical}(\boldsymbol{\pi}), \qquad
    z_{t+1} \mid z_t = i \sim \mathrm{Categorical}(\mathbf{A}_{i, \cdot}), \qquad
    y_t \mid z_t = k \sim \mathcal{N}(\mu_k, \sigma_k^2).

:class:`~BayesianDLL.TimeSeries.HMM` marginalizes out the latent states
:math:`z_{0:T-1}` and any missing (``nan``) observations exactly, so NUTS
samples only the continuous parameters :math:`(\boldsymbol{\pi}, \mathbf{A},
\boldsymbol{\mu}, \boldsymbol{\sigma})`. An
:class:`~BayesianDLL.Distributions.Ordered` prior on the regime means
:math:`\mu_0 < \mu_1` prevents label switching across chains.

After sampling, :meth:`~BayesianDLL.TimeSeries.HMM.smooth`,
:meth:`~BayesianDLL.TimeSeries.HMM.viterbi`,
:meth:`~BayesianDLL.TimeSeries.HMM.sample_states`, and
:meth:`~BayesianDLL.TimeSeries.HMM.forecast` compute smoothed regime
probabilities, the MAP state path, posterior state trajectories, and
multi-step forecasts.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Distributions import Dirichlet, HalfNormal, Normal, Ordered
from BayesianDLL.Evaluation import summary
from BayesianDLL.TimeSeries import HMM


torch.manual_seed(11)
dtype = torch.float64

# %%
# Simulated two-regime series with a missing gap
# ----------------------------------------------
# Regime 0 is turbulent (negative mean, high volatility); regime 1 is calm
# (positive mean, low volatility).
T_obs = 100
K = 2
pi_true = torch.tensor([0.3, 0.7], dtype=dtype)
A_true = torch.tensor([[0.88, 0.12], [0.08, 0.92]], dtype=dtype)
mu_true = torch.tensor([-1.5, 1.2], dtype=dtype)
sigma_true = torch.tensor([1.15, 0.45], dtype=dtype)

z_true = torch.zeros(T_obs, dtype=torch.long)
z_true[0] = int(torch.rand(()) > pi_true[0])
for t in range(1, T_obs):
    z_true[t] = int(torch.rand(()) > A_true[z_true[t - 1], 0])
y_full = mu_true[z_true] + sigma_true[z_true] * torch.randn(T_obs, dtype=dtype)

gap_start, gap_end = 45, 53
missing = torch.zeros(T_obs, dtype=torch.bool)
missing[gap_start:gap_end] = True
y_obs = torch.where(missing, torch.full_like(y_full, float("nan")), y_full)
observed = ~missing
true_switches = int((z_true[1:] != z_true[:-1]).sum())
print(f"Simulated {T_obs} steps ({int(missing.sum())} missing), {true_switches} regime switches")

# %%
# Bayesian HMM model
# ------------------
# An ``Ordered`` prior on ``mu`` prevents label switching, paired with sticky
# ``Dirichlet`` priors on the rows of ``A``.
alpha_A = torch.tensor([[4.0, 1.0], [1.0, 4.0]], dtype=dtype)
with Model() as model:
    pi = RandomParameter("pi", Dirichlet(torch.ones(K, dtype=dtype)))
    A = RandomParameter("A", Dirichlet(alpha_A), shape=(K, K))
    mu = RandomParameter("mu", Ordered(Normal(0.0, 5.0), K))
    sigma = RandomParameter("sigma", HalfNormal(2.0), shape=(K,))
    ObservedParameter("y", HMM(pi, A, Normal(mu, sigma)), y_obs)

model.find_map(lr=0.05, epochs=100, verbose=False)
trace = model.sample(
    80, 80, n_chains=2, init_scale=0.1, max_depth=5, seed=3,
    chain_method="vectorized", progress_bar=False,
)
print(summary({"mu": trace["mu"], "sigma": trace["sigma"], "A": trace["A"]}).to_string())
print(f"true mu = {mu_true.tolist()}, true sigma = {sigma_true.tolist()}")

# %%
# Smoothing, decoding, state draws, and forecasting
# -------------------------------------------------
# Passing batched posterior draws evaluates smoothing, state sampling, and
# forecasting across all draws in one call.
pi_draws = trace["pi"].flatten(0, 1)
A_draws = trace["A"].flatten(0, 1)
mu_draws = trace["mu"].flatten(0, 1)
sigma_draws = trace["sigma"].flatten(0, 1)

keep = torch.linspace(0, len(pi_draws) - 1, 80).long()
posterior_hmm = HMM(
    pi_draws[keep],
    A_draws[keep],
    Normal(mu_draws[keep], sigma_draws[keep]),
)

sm = posterior_hmm.smooth(y_obs)
p_calm_draws = sm["smoothed_probs"][..., 1]  # (n_draws, T_obs)
p_calm_mean = p_calm_draws.mean(0)
p_calm_lo = p_calm_draws.quantile(0.05, dim=0)
p_calm_hi = p_calm_draws.quantile(0.95, dim=0)

# Viterbi MAP path at posterior-mean parameters
mean_hmm = HMM(
    pi_draws.mean(0),
    A_draws.mean(0),
    Normal(mu_draws.mean(0), sigma_draws.mean(0)),
)
vit = mean_hmm.viterbi(y_obs)
acc_obs = float((vit["states"][observed] == z_true[observed]).to(dtype).mean())
acc_all = float((vit["states"] == z_true).to(dtype).mean())
print(f"Viterbi accuracy: {acc_obs:.1%} on observed steps, {acc_all:.1%} overall")

# Joint posterior state trajectories (FFBS)
ffbs_states = posterior_hmm.sample_states(y_obs, n_samples=1)[0]  # (n_draws, T_obs)
ffbs_switches = (ffbs_states[:, 1:] != ffbs_states[:, :-1]).sum(dim=-1)
print(
    f"Posterior regime switches (FFBS): mean = {ffbs_switches.to(dtype).mean():.1f} "
    f"(true = {true_switches})"
)

# Multi-step posterior forecast
n_forecast = 20
fc = posterior_hmm.forecast(y_obs, steps=n_forecast, n_samples=2)
fc_obs = fc["observations"].flatten(0, 1)  # (2 * n_draws, n_forecast)
fc_states = fc["states"].flatten(0, 1)
q = torch.tensor([0.05, 0.50, 0.95], dtype=dtype)
fc_q = fc_obs.quantile(q, dim=0)
fc_p_calm = fc_states.to(dtype).mean(0)

# %%
# Figures
# -------
t_hist = torch.arange(T_obs)
t_fc = torch.arange(T_obs, T_obs + n_forecast)
fig, axes = plt.subplots(3, 1, figsize=(11.0, 8.4), layout="constrained")

# Panel 1: Observed series, inferred regime shading, missing gap, and forecast
ax = axes[0]
inferred_calm = p_calm_mean >= 0.5
ax.fill_between(
    t_hist, -5.5, 4.5, where=inferred_calm, color="C0", alpha=0.10,
    linewidth=0, label="inferred calm regime",
)
ax.fill_between(
    t_hist, -5.5, 4.5, where=~inferred_calm, color="C3", alpha=0.10,
    linewidth=0, label="inferred turbulent regime",
)
ax.axvspan(gap_start, gap_end - 1, color="gray", alpha=0.22, linewidth=0, label="missing gap")
ax.plot(t_hist[observed], y_obs[observed], color="black", lw=1.1, label="observed series")
ax.scatter(t_hist[missing], y_full[missing], color="gray", s=16, zorder=3, label="held-out gap values")
ax.axvline(T_obs - 0.5, color="0.45", linestyle="--", lw=1.0)
ax.fill_between(t_fc, fc_q[0], fc_q[2], color="C1", alpha=0.28, linewidth=0, label="90% forecast band")
ax.plot(t_fc, fc_q[1], color="C1", lw=1.8, label="forecast median")
ax.set_ylim(-5.2, 4.2)
ax.set_xlim(0, T_obs + n_forecast - 1)
ax.set_ylabel("y_t")
ax.set_title("Regime-switching observations, missing gap, and 20-step posterior forecast")
ax.legend(frameon=False, fontsize="x-small", ncol=4, loc="lower left")

# Panel 2: Smoothed posterior probability vs. true regime and Viterbi path
ax = axes[1]
ax.axvspan(gap_start, gap_end - 1, color="gray", alpha=0.20, linewidth=0)
ax.fill_between(t_hist, p_calm_lo, p_calm_hi, color="C0", alpha=0.25, linewidth=0, label="90% posterior band")
ax.plot(t_hist, p_calm_mean, color="C0", lw=1.8, label="smoothed P(calm | y)")
ax.step(t_hist, vit["states"], where="mid", color="C1", lw=1.2, linestyle="--", label="Viterbi MAP path")
ax.step(t_hist, z_true, where="mid", color="black", lw=1.1, alpha=0.75, label="true regime (1 = calm)")
ax.axvline(T_obs - 0.5, color="0.45", linestyle="--", lw=1.0)
ax.plot(t_fc, fc_p_calm, color="C2", lw=1.8, label="forecast P(calm)")
ax.set_ylim(-0.08, 1.12)
ax.set_xlim(0, T_obs + n_forecast - 1)
ax.set_ylabel("P(z_t = calm)")
ax.set_title("Posterior smoothed regime probabilities, Viterbi decoding, and forecast regime trajectory")
ax.legend(frameon=False, fontsize="x-small", ncol=3, loc="lower left")

# Panel 3: Posterior switch-count distribution from FFBS draws
ax = axes[2]
sw = ffbs_switches.numpy()
bins = range(int(sw.min()), int(sw.max()) + 2)
ax.hist(sw, bins=bins, align="left", rwidth=0.75, density=True, color="C0", alpha=0.75, label="FFBS posterior draws")
ax.axvline(true_switches, color="C3", linestyle="--", lw=2.0, label=f"true switches = {true_switches}")
ax.set_xlabel(f"number of regime switches across t = 0..{T_obs - 1}")
ax.set_ylabel("posterior probability")
ax.set_title("Posterior distribution of regime switches (FFBS joint state trajectories)")
ax.legend(frameon=False, fontsize="small")

plt.show()
