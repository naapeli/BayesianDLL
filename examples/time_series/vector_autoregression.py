r"""
Bayesian Vector Autoregression (VAR)
====================================

A bivariate vector autoregressive process of order 1,

.. math::

    y_t = c + A_1 y_{t-1} + \varepsilon_t, \qquad
    \varepsilon_t \sim \mathcal{N}(0, \Sigma),

couples two interacting series through the off-diagonal entries of :math:`A_1`
and the innovation covariance :math:`\Sigma`.

:class:`~BayesianDLL.TimeSeries.VAR` evaluates the exact VAR(:math:`p`)
likelihood with a hand-written adjoint (including the stationary Lyapunov
initial distribution or the conditional likelihood given the first :math:`p`
steps). Here we put an :class:`~BayesianDLL.Distributions.LKJCholesky` prior
on the innovation correlation, sample with NUTS, check diagnostics, and draw
out-of-sample forecasts with :meth:`~BayesianDLL.TimeSeries.VAR.forecast`.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Transpose
from BayesianDLL.Distributions import HalfNormal, LKJCholesky, Normal
from BayesianDLL.Evaluation import check_diagnostics, summary
from BayesianDLL.TimeSeries import VAR


torch.manual_seed(7)
dtype = torch.float64

# %%
# Simulated bivariate VAR(1) series
# ---------------------------------
n_steps = 80
k = 2
A_true = torch.tensor([[0.65, -0.35], [0.25, 0.55]], dtype=dtype)
c_true = torch.tensor([0.2, -0.1], dtype=dtype)
Sigma_true = torch.tensor([[0.36, 0.18], [0.18, 0.49]], dtype=dtype)

true_var = VAR(A_true, Sigma_true, intercept=c_true, n_steps=n_steps)
y = true_var.sample(1).squeeze(0)

# %%
# Bayesian VAR(1) model
# ---------------------
# The innovation covariance is built from marginal standard deviations ``tau``
# and an LKJ Cholesky correlation factor ``L_corr`` using parameter operators
# and ``Transpose``.
with Model() as model:
    A = RandomParameter("A", Normal(0.0, 0.5), shape=(1, k, k))
    c = RandomParameter("c", Normal(0.0, 1.0), shape=(k,))
    tau = RandomParameter("tau", HalfNormal(1.0), shape=(k, 1))
    L_corr = RandomParameter("L_corr", LKJCholesky(k, 2.0))
    L = tau * L_corr
    noise_cov = L @ Transpose("L_T", L)
    ObservedParameter("y", VAR(A, noise_cov, intercept=c, init_dist="stationary"), y)

model.find_map(lr=0.05, epochs=120, verbose=False)
trace = model.sample(150, 150, n_chains=2, init_scale=0.05, delta=0.85, max_depth=6, seed=2, chain_method="vectorized", progress_bar=False)
diag = check_diagnostics(trace)
print(diag)
print(summary({"A": trace["A"], "c": trace["c"], "tau": trace["tau"]}).to_string())

# %%
# Posterior forecasts
# -------------------
# Evaluating ``VAR.forecast`` with batched posterior draws propagates parameter
# uncertainty into the multi-step forecast trajectories.
n_forecast = 20
n_draws = 100
A_draws = trace["A"].flatten(0, 1)[:n_draws]
c_draws = trace["c"].flatten(0, 1)[:n_draws]
cov_draws = trace[noise_cov.name].flatten(0, 1)[:n_draws]

forecast_draws = VAR(A_draws, cov_draws, intercept=c_draws, init_dist="conditional").forecast(
    y, steps=n_forecast, n_samples=1
).squeeze(0)  # (n_draws, n_forecast, k)

q = torch.tensor([0.05, 0.5, 0.95], dtype=dtype)
fc_q = forecast_draws.quantile(q, dim=0)

fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), layout="constrained")
t_hist = torch.arange(n_steps)
t_fc = torch.arange(n_steps, n_steps + n_forecast)
for j, ax in enumerate(axes[:, 0]):
    ax.plot(t_hist, y[:, j], color="black", lw=1.2, label="observed")
    ax.plot([n_steps - 1, n_steps], [y[-1, j], fc_q[1, 0, j]], color="C0", lw=1.5)
    ax.plot(t_fc, fc_q[1, :, j], color="C0", lw=1.8, label="forecast median")
    ax.fill_between(t_fc, fc_q[0, :, j], fc_q[2, :, j], color="C0", alpha=0.25, label="90% forecast band")
    ax.axvline(n_steps - 0.5, color="0.5", linestyle="--", lw=1)
    ax.set(xlabel="time t", ylabel=f"y_{j + 1}", title=f"Series {j + 1} history & forecast")
    ax.legend(loc="upper left", fontsize="small")

labels = [f"A[{i},{j}]" for i in range(k) for j in range(k)]
A_flat = trace["A"].flatten(0, 1).reshape(-1, k * k)
truth_flat = A_true.reshape(-1)
pos = torch.arange(k * k)
axes[0, 1].violinplot([A_flat[:, idx].numpy() for idx in range(k * k)], positions=pos.numpy(), showmedians=True)
axes[0, 1].scatter(pos, truth_flat, color="C3", zorder=4, label="true A")
axes[0, 1].set_xticks(pos, labels)
axes[0, 1].set(ylabel="value", title="Posterior of transition matrix A_1")
axes[0, 1].legend(fontsize="small")

corr_draws = (trace["L_corr"].flatten(0, 1)[:, 1, 0]).numpy()
true_corr = (Sigma_true[0, 1] / torch.sqrt(Sigma_true[0, 0] * Sigma_true[1, 1])).item()
axes[1, 1].hist(corr_draws, bins=30, density=True, color="C2", alpha=0.7)
axes[1, 1].axvline(true_corr, color="C3", linestyle="--", lw=2, label=f"true corr = {true_corr:.2f}")
axes[1, 1].set(xlabel="innovation correlation", ylabel="density", title="Innovation correlation posterior")
axes[1, 1].legend(fontsize="small")
plt.show()
