r"""
Bayesian Student-t GARCH(1, 1) Volatility
=========================================

Financial returns often exhibit volatility clustering and heavy tails. A
Student-:math:`t` GARCH(1, 1) model (:class:`~BayesianDLL.TimeSeries.GARCH`)
captures both through the conditional variance recursion:

.. math::

    \varepsilon_t = y_t - \mu, \qquad
    \sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2, \qquad
    y_t \mid \mathcal{F}_{t-1} \sim t_\nu\!\left(\mu,\; \sigma_t \sqrt{\frac{\nu - 2}{\nu}}\right),

where the Student-:math:`t` scale is variance-standardized so that
:math:`\mathrm{Var}(y_t \mid \mathcal{F}_{t-1}) = \sigma_t^2` for :math:`\nu > 2`.

We infer :math:`(\mu, \omega, \alpha, \beta, \nu)` with NUTS, enforcing
covariance stationarity (:math:`\alpha + \beta < 1`) by parameterizing total
persistence :math:`\alpha + \beta \in (0, 1)` and the ARCH share
:math:`\alpha / (\alpha + \beta) \in (0, 1)`. Afterwards,
:meth:`~BayesianDLL.TimeSeries.GARCH.volatility` recovers the historical
conditional volatility and :meth:`~BayesianDLL.TimeSeries.GARCH.forecast`
projects returns and volatility forward.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Distributions import Beta, Exponential, HalfNormal, Normal
from BayesianDLL.Evaluation import summary
from BayesianDLL.TimeSeries import GARCH


torch.manual_seed(14)
dtype = torch.float64

# %%
# Simulated heavy-tailed returns
# ------------------------------
T_obs = 240
T_fut = 25
truth_params = dict(omega=0.06, alpha=0.14, beta=0.80, mu=0.04, df=6.0)

truth = GARCH(
    omega=truth_params["omega"],
    alpha=truth_params["alpha"],
    beta=truth_params["beta"],
    mu=truth_params["mu"],
    dist="student_t",
    df=truth_params["df"],
    n_steps=T_obs,
)
returns = truth.sample(1)[0]
vol_true = truth.volatility(returns)["std"]

# %%
# Bayesian Student-t GARCH(1, 1) model
# ------------------------------------
# Parameterizing total persistence and ARCH share keeps alpha + beta < 1.
with Model() as model:
    mu = RandomParameter("mu", Normal(0.0, 0.5))
    omega = RandomParameter("omega", HalfNormal(0.3))
    persistence = RandomParameter("persistence", Beta(9.0, 1.5))
    arch_share = RandomParameter("arch_share", Beta(2.0, 8.0))
    df_excess = RandomParameter("df_excess", Exponential(0.15))

    alpha = persistence * arch_share
    beta = persistence * (1.0 - arch_share)
    df = 2.0 + df_excess

    ObservedParameter("returns", GARCH(omega, alpha, beta, mu=mu, dist="student_t", df=df), returns)

trace = model.sample(150, 150, n_chains=2, max_depth=6, seed=4, chain_method="vectorized", progress_bar=False)

omega_d = trace["omega"].reshape(-1)
mu_d = trace["mu"].reshape(-1)
pers_d = trace["persistence"].reshape(-1)
share_d = trace["arch_share"].reshape(-1)
alpha_d = pers_d * share_d
beta_d = pers_d * (1.0 - share_d)
df_d = 2.0 + trace["df_excess"].reshape(-1)

print(summary({
    "mu": trace["mu"],
    "omega": trace["omega"],
    "persistence": trace["persistence"],
    "arch_share": trace["arch_share"],
    "df_excess": trace["df_excess"],
}).to_string())
print(
    f"posterior means: omega={omega_d.mean():.3f} (true {truth_params['omega']}), "
    f"alpha={alpha_d.mean():.3f} (true {truth_params['alpha']}), "
    f"beta={beta_d.mean():.3f} (true {truth_params['beta']}), "
    f"df={df_d.mean():.2f} (true {truth_params['df']})"
)

# %%
# Volatility recovery and forecast
# --------------------------------
keep = torch.linspace(0, len(omega_d) - 1, 100).long()
posterior = GARCH(
    omega=omega_d[keep],
    alpha=alpha_d[keep].unsqueeze(-1),
    beta=beta_d[keep].unsqueeze(-1),
    mu=mu_d[keep],
    dist="student_t",
    df=df_d[keep],
)

vol_draws = posterior.volatility(returns)["std"]  # (100, T_obs)
q = torch.tensor([0.05, 0.5, 0.95], dtype=dtype)
vol_q = vol_draws.quantile(q, dim=0)

fc = posterior.forecast(returns, steps=T_fut, n_samples=10)
fc_vol = fc["std"].reshape(-1, T_fut)
fc_vol_q = fc_vol.quantile(q, dim=0)
fc_ret = fc["observations"].reshape(-1, T_fut)
fc_ret_q = fc_ret.quantile(q, dim=0)

corr = float(torch.corrcoef(torch.stack([vol_q[1], vol_true]))[0, 1])
uncond_sd = float((truth_params["omega"] / (1.0 - truth_params["alpha"] - truth_params["beta"])) ** 0.5)
print(f"Correlation between posterior median volatility and true volatility: {corr:.4f}")
print(f"Unconditional true volatility: {uncond_sd:.3f}; 25-step forecast median: {fc_vol_q[1, -1]:.3f}")

# %%
# Figures
# -------
t_obs = torch.arange(T_obs)
t_fut = torch.arange(T_obs, T_obs + T_fut)
fig, axes = plt.subplots(2, 1, figsize=(12, 6.2), sharex=True, layout="constrained")

ax = axes[0]
ax.plot(t_obs, returns, color="0.35", lw=0.9, label="simulated returns")
ax.fill_between(t_obs, -2.0 * vol_q[1], 2.0 * vol_q[1], color="C0", alpha=0.18, label="±2 posterior median vol")
ax.fill_between(t_fut, fc_ret_q[0], fc_ret_q[2], color="C1", alpha=0.25, label="90% return forecast band")
ax.axvline(T_obs - 0.5, color="0.5", linestyle=":", lw=1.0)
ax.set(ylabel="return", title="Simulated returns & GARCH(1, 1) predictive envelope")
ax.legend(frameon=False, fontsize="small", loc="upper right")

ax = axes[1]
ax.fill_between(t_obs, vol_q[0], vol_q[2], color="C0", alpha=0.25, label="90% posterior volatility band")
ax.plot(t_obs, vol_q[1], color="C0", lw=1.6, label="posterior median σ_t")
ax.plot(t_obs, vol_true, "k--", lw=1.2, label="true σ_t")
ax.fill_between(t_fut, fc_vol_q[0], fc_vol_q[2], color="C1", alpha=0.25, label="90% volatility forecast band")
ax.plot(t_fut, fc_vol_q[1], color="C1", lw=1.6, label="forecast median σ_t")
ax.axhline(uncond_sd, color="C3", linestyle=":", lw=1.1, label="unconditional σ")
ax.axvline(T_obs - 0.5, color="0.5", linestyle=":", lw=1.0)
ax.set(xlabel="t", ylabel="volatility (σ_t)", title="Recovered conditional volatility & 25-step forecast")
ax.legend(frameon=False, fontsize="x-small", loc="upper right", ncol=2)

plt.show()
