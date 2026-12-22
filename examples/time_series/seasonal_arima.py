r"""
Seasonal ARIMA with a Regressor
===============================

:class:`~BayesianDLL.TimeSeries.TimeSeries` combines
:class:`~BayesianDLL.TimeSeries.ARMA`, :class:`~BayesianDLL.TimeSeries.Constant`,
:class:`~BayesianDLL.TimeSeries.Exogenous`, and
:class:`~BayesianDLL.TimeSeries.Integrated` to express MA, ARMA, ARIMA,
seasonal ARIMA, and regression-with-correlated-errors models:

.. math::

    w_t = \delta + x_t^\top \beta + u_t, \qquad
    \phi(L)\,\Phi(L^s)\, u_t = \theta(L)\,\Theta(L^s)\, \sigma \varepsilon_t,

where :math:`w_t = (1 - L)^d (1 - L^s)^D y_t` for an
:class:`~BayesianDLL.TimeSeries.Integrated` series and :math:`w_t = y_t`
otherwise.

We simulate a quarterly (:math:`s = 4`) regression series with seasonal AR(1)
errors, fit four candidate models by MAP estimation—MA(2), ARIMA(1, 1, 0),
SARIMA(1, 0, 0)(1, 0, 0)\ :sub:`4`, and SARIMA with the regressor—and sample
the full regression model with NUTS to compare 12-quarter holdout forecasts.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import InvertibleMA, StationaryAR
from BayesianDLL.Distributions import HalfNormal, Normal, Uniform
from BayesianDLL.Evaluation import summary
from BayesianDLL.TimeSeries import ARMA, Constant, Exogenous, Integrated, TimeSeries

torch.manual_seed(11)
dtype = torch.float64

# %%
# Simulated quarterly series
# --------------------------
n_train, horizon, period = 56, 12, 4
T = n_train + horizon
truth = dict(mu=2.0, beta=1.2, phi=0.4, Phi=0.6, sigma=0.5)
tt = torch.arange(T, dtype=dtype)
x = (1.5 * torch.sin(2 * torch.pi * tt / 40) + torch.randn(T, dtype=dtype)).unsqueeze(-1)
error = TimeSeries(
    ARMA(ar=torch.tensor([truth["phi"]], dtype=dtype), scale=truth["sigma"],
         seasonal_ar=torch.tensor([truth["Phi"]], dtype=dtype), period=period),
    n_steps=T,
).sample(1)[0]
y_all = truth["mu"] + truth["beta"] * x[:, 0] + error
y, x_train, x_future = y_all[:n_train], x[:n_train], x[n_train:]
y_future = y_all[n_train:]


# %%
# Fit four candidate models by MAP
# --------------------------------
# Each builder returns the model and a helper for forecasting. Only the last
# model includes the regressor.
def coefficient(name, block, size):
    return block(name, RandomParameter(name + "_pacf", Uniform(-1.0, 1.0), shape=size))


def ma2():
    with Model() as model:
        theta = coefficient("theta", InvertibleMA, 2)
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        mu = RandomParameter("mu", Normal(0.0, 5.0))
        ObservedParameter("y", TimeSeries(ARMA(ma=theta, scale=sigma) + Constant(mu)), y)
    return model, lambda d: TimeSeries(ARMA(ma=d["theta"], scale=d["sigma"]) + Constant(d["mu"]))


def arima110():
    with Model() as model:
        phi = coefficient("phi", StationaryAR, 1)
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        drift = RandomParameter("drift", Normal(0.0, 1.0))
        ObservedParameter("y", TimeSeries(Integrated(ARMA(ar=phi, scale=sigma), d=1, drift=drift)), y)
    return model, lambda d: TimeSeries(Integrated(ARMA(ar=d["phi"], scale=d["sigma"]), d=1, drift=d["drift"]))


def sarima():
    with Model() as model:
        phi = coefficient("phi", StationaryAR, 1)
        Phi = coefficient("Phi", StationaryAR, 1)
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        mu = RandomParameter("mu", Normal(0.0, 5.0))
        ObservedParameter(
            "y",
            TimeSeries(ARMA(ar=phi, scale=sigma, seasonal_ar=Phi, period=period) + Constant(mu)),
            y,
        )
    return model, lambda d: TimeSeries(
        ARMA(ar=d["phi"], scale=d["sigma"], seasonal_ar=d["Phi"], period=period) + Constant(d["mu"])
    )


def sarima_exog():
    with Model() as model:
        phi = coefficient("phi", StationaryAR, 1)
        Phi = coefficient("Phi", StationaryAR, 1)
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        mu = RandomParameter("mu", Normal(0.0, 5.0))
        beta = RandomParameter("beta", Normal(0.0, 3.0), shape=1)
        ObservedParameter(
            "y",
            TimeSeries(
                ARMA(ar=phi, scale=sigma, seasonal_ar=Phi, period=period)
                + Constant(mu)
                + Exogenous(x_train, beta)
            ),
            y,
        )
    return model, lambda d: TimeSeries(
        ARMA(ar=d["phi"], scale=d["sigma"], seasonal_ar=d["Phi"], period=period)
        + Constant(d["mu"])
        + Exogenous(x_train, d["beta"])
    )


builders = {"MA(2)": ma2, "ARIMA(1,1,0)": arima110, "SARIMA": sarima, "SARIMA+Exog": sarima_exog}
forecasts, models = {}, {}
for name, build in builders.items():
    model, forecaster = build()
    models[name] = (model, forecaster)
    mode = model.find_map(lr=0.15, epochs=120, verbose=False).mode()
    kwargs = {"future_features": x_future} if name == "SARIMA+Exog" else {}
    forecasts[name] = forecaster(mode).forecast(y, horizon, n_samples=250, **kwargs).reshape(-1, horizon)
    print(f"{name:<13} MAP: " + ", ".join(
        f"{key} = {[round(v, 2) for v in value.flatten().tolist()]}"
        for key, value in mode.items() if not key.endswith("pacf")
    ))

# %%
# Full posterior with NUTS
# ------------------------
model, forecaster = models["SARIMA+Exog"]
result = model.sample(60, 60, n_chains=2, init_scale=0.1, max_depth=6, seed=1, chain_method="vectorized", progress_bar=False)
print(summary({"phi": result["phi"], "Phi": result["Phi"], "sigma": result["sigma"], "mu": result["mu"], "beta": result["beta"]}).to_string())
print(f"true values: {truth}")
draws = {
    "phi": result["phi"].reshape(-1, 1),
    "Phi": result["Phi"].reshape(-1, 1),
    "sigma": result["sigma"].reshape(-1),
    "mu": result["mu"].reshape(-1),
    "beta": result["beta"].reshape(-1, 1),
}
forecasts["SARIMA+Exog (NUTS)"] = forecaster(draws).forecast(y, horizon, n_samples=1, future_features=x_future)[0]

# %%
# Forecast comparison
# -------------------
print(f"\n{'model':<20}{'RMSE':>8}{'90% coverage':>14}")
quantiles = torch.tensor([0.05, 0.5, 0.95], dtype=dtype)
for name, f in forecasts.items():
    lo, med, hi = f.quantile(quantiles, dim=0)
    rmse = ((med - y_future) ** 2).mean().sqrt()
    coverage = ((y_future > lo) & (y_future < hi)).double().mean()
    print(f"{name:<20}{rmse:>8.3f}{coverage:>14.2f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
future_t = torch.arange(n_train, T)
for ax, name, color in zip(axes, ("SARIMA", "SARIMA+Exog (NUTS)"), ("C1", "C0")):
    lo, med, hi = forecasts[name].quantile(quantiles, dim=0)
    ax.plot(range(n_train - 30, n_train), y[-30:], color="black")
    ax.plot(future_t, y_future, color="black", linestyle="--", label="held-out series")
    ax.fill_between(future_t, lo, hi, color=color, alpha=0.3, linewidth=0)
    ax.plot(future_t, med, color=color, label="forecast median (90% band)")
    ax.set_xlabel("quarter")
    ax.set_title(f"{name} forecast")
    ax.legend(frameon=False, fontsize="small", loc="upper left")
plt.show()
