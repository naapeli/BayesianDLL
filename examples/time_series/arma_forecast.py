r"""
ARMA(1, 1) Posterior Forecasts
==============================

This example simulates an ARMA(1, 1) series with
:class:`~BayesianDLL.TimeSeries.TimeSeries` and
:class:`~BayesianDLL.TimeSeries.ARMA`, infers the parameters with NUTS, and
forecasts future values with :meth:`~BayesianDLL.TimeSeries.TimeSeries.forecast`.

The AR and MA coefficients are parameterized through partial autocorrelations
in :math:`(-1, 1)` via :class:`~BayesianDLL.Deterministic.StationaryAR` and
:class:`~BayesianDLL.Deterministic.InvertibleMA`, keeping every draw
stationary and invertible.
"""

import warnings

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter, sample
from BayesianDLL.Deterministic import InvertibleMA, StationaryAR
from BayesianDLL.Distributions import HalfNormal, Uniform
from BayesianDLL.TimeSeries import ARMA, TimeSeries

torch.manual_seed(0)
truth = dict(ar=0.7, ma=0.4, sigma=1.0)
y = TimeSeries(ARMA(ar=torch.tensor([truth["ar"]]), ma=torch.tensor([truth["ma"]]), scale=truth["sigma"]), n_steps=40).sample(1)[0]

with Model() as model:
    r = RandomParameter("r", Uniform(-1, 1), shape=1)
    q = RandomParameter("q", Uniform(-1, 1), shape=1)
    sigma = RandomParameter("sigma", HalfNormal(2.0))
    phi = StationaryAR("phi", r)
    theta = InvertibleMA("theta", q)
    ObservedParameter("y", TimeSeries(ARMA(ar=phi, ma=theta, scale=sigma)), y)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    result = sample(60, 60, n_chains=2, max_depth=6, model=model, progress_bar=False, seed=1, chain_method="vectorized")

draws = {"phi": result["r"].reshape(-1, 1), "theta": -result["q"].reshape(-1, 1)}
posterior = TimeSeries(ARMA(ar=draws["phi"], ma=draws["theta"], scale=result["sigma"].reshape(-1)))
forecast = posterior.forecast(y, 10, n_samples=1)[0]  # (draws, 10)

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(range(40), y, color="black", label="series")
future = range(40, 50)
lo, med, hi = torch.quantile(forecast, torch.tensor([0.05, 0.5, 0.95], dtype=forecast.dtype), dim=0)
ax.plot(future, med, color="C0", label="forecast median")
ax.fill_between(future, lo, hi, color="C0", alpha=0.3, label="90% interval")
ax.legend()
ax.set_xlabel("t")
plt.tight_layout()
plt.show()
