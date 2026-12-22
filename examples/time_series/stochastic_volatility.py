r"""
Bayesian Stochastic Volatility
==============================

Financial returns often exhibit volatility clustering: calm periods alternate
with turbulent bursts. A stochastic volatility model places a latent
stationary AR(1) prior on the log-volatility :math:`h_t`:

.. math::

    h_t - \mu = \phi (h_{t-1} - \mu) + \sigma \eta_t, \qquad
    \eta_t \sim \mathcal{N}(0, 1),

and models the observed returns as conditionally Gaussian with time-varying
standard deviation :math:`\exp(h_t / 2)`:

.. math::

    y_t \mid h_t \sim \mathcal{N}(0, \exp(h_t / 2)).

Using :class:`~BayesianDLL.TimeSeries.TimeSeries` with
:class:`~BayesianDLL.TimeSeries.AR` and
:class:`~BayesianDLL.Deterministic.StationaryAR`, NUTS jointly samples the
latent log-volatility path :math:`h_{1:T}` and its dynamics
:math:`(\mu, \phi, \sigma)`.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Exp, StationaryAR
from BayesianDLL.Distributions import Beta, HalfNormal, Normal
from BayesianDLL.Evaluation import Graphics, check_diagnostics, summary
from BayesianDLL.TimeSeries import AR, Constant, TimeSeries


torch.manual_seed(2)
dtype = torch.float64

# %%
# Simulated log-returns with volatility clustering
# ------------------------------------------------
n_steps = 120
mu_true, phi_true, sigma_true = -0.5, 0.94, 0.45
h_true = TimeSeries(
    AR(torch.tensor([phi_true], dtype=dtype), sigma_true) + Constant(mu_true),
    n_steps=n_steps,
).sample(1).squeeze(0)
vol_true = torch.exp(0.5 * h_true)
returns = vol_true * torch.randn(n_steps, dtype=dtype)

# %%
# Hierarchical stochastic volatility model
# ----------------------------------------
with Model() as model:
    mu = RandomParameter("mu", Normal(-0.5, 1.5))
    phi_unit = RandomParameter("phi_unit", Beta(10.0, 2.0), shape=1)
    phi = StationaryAR("phi", 0.98 * phi_unit)
    sigma = RandomParameter("sigma", HalfNormal(0.7))

    h_unit = RandomParameter("h_unit", TimeSeries(AR(phi, 1.0), n_steps=n_steps))
    h = mu + sigma * h_unit
    volatility = Exp("volatility", 0.5 * h)
    ObservedParameter("returns", Normal(0.0, volatility), returns)

# sphinx_gallery_thumbnail_number = 2
Graphics.plot_model(model)
plt.show()

model.find_map(lr=0.05, epochs=100, verbose=False)
trace = model.sample(
    140, 145, n_chains=2, init_scale=0.05, delta=0.82, max_depth=5, seed=0,
    chain_method="vectorized", progress_bar=False,
)
diag = check_diagnostics(trace)
print(diag)
print(summary({"mu": trace["mu"], "phi": trace["phi"], "sigma": trace["sigma"]}).to_string())
print(f"true values: mu = {mu_true}, phi = {phi_true}, sigma = {sigma_true}")

# %%
# Posterior latent volatility vs. returns
# ---------------------------------------
vol_draws = trace["volatility"].flatten(0, 1)
q = torch.tensor([0.05, 0.5, 0.95], dtype=dtype)
vol_q = vol_draws.quantile(q, dim=0)

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
t = torch.arange(n_steps)
axes[0].plot(t, returns, color="0.3", lw=1.0, label="simulated returns y_t")
axes[0].fill_between(t, -2.0 * vol_q[1], 2.0 * vol_q[1], color="C0", alpha=0.2, label="±2 posterior median vol")
axes[0].set(ylabel="return", title="Observed returns and implied 95% envelope")
axes[0].legend(loc="upper right", fontsize="small")

axes[1].fill_between(t, vol_q[0], vol_q[2], color="C0", alpha=0.25, label="90% posterior band")
axes[1].plot(t, vol_q[1], color="C0", lw=1.8, label="posterior median exp(h_t / 2)")
axes[1].plot(t, vol_true, color="C3", linestyle="--", lw=1.5, label="true volatility")
axes[1].set(xlabel="time t", ylabel="volatility", title="Recovered latent volatility path")
axes[1].legend(loc="upper right", fontsize="small")
plt.show()
