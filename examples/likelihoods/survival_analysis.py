r"""
Bayesian Survival Analysis with Right-Censored Event Times
==========================================================

Time-to-event data are rarely observed completely: some patients leave the study
or are still event-free when follow-up ends. For such right-censored subjects we
only know that the true event time :math:`T_i` exceeds the censoring time
:math:`C_i`. Recording :math:`y_i = \min(T_i, C_i)` and wrapping a survival
distribution in ``Censored(..., high=C_i)`` gives the exact survival likelihood

.. math::

    p(y_i \mid C_i) = \begin{cases}
        f(y_i) & y_i < C_i \quad\text{(event observed)}, \\
        S(C_i) = 1 - F(C_i) & y_i \ge C_i \quad\text{(right-censored)}.
    \end{cases}

Two parametric accelerated failure time (AFT) models are fitted and compared:

* **Weibull AFT** (``Censored(Weibull(concentration, scale), high=censor_time)``),
  which enforces a monotonic hazard rate.
* **Log-Logistic AFT** (``Censored(LogLogistic(scale, shape), high=censor_time)``),
  whose hazard rate can rise to a peak and then decline.

Both models are sampled with ``log_likelihood=True``, evaluated with
``check_diagnostics``, and compared via PSIS-LOO (``loo``, ``compare``, and
``Graphics.plot_loo_diagnostics``).
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Deterministic import Exp
from BayesianDLL.Distributions import Censored, LogLogistic, Normal, Weibull
from BayesianDLL.Evaluation import Graphics, check_diagnostics, compare, loo


torch.manual_seed(9)

n_obs = 140
trt = torch.bernoulli(torch.full((n_obs,), 0.5, dtype=torch.float64))
age_z = torch.randn(n_obs, dtype=torch.float64)
X = torch.stack([trt, age_z], dim=1)

true_alpha = 1.1
true_beta = torch.tensor([0.75, -0.45], dtype=torch.float64)
true_shape = 2.8

true_scale = torch.exp(true_alpha + X @ true_beta)
event_time = LogLogistic(true_scale, true_shape).sample(1)[0]
censor_time = 2.0 + 5.5 * torch.rand(n_obs, dtype=torch.float64)
observed_time = torch.minimum(event_time, censor_time)
censored = observed_time >= censor_time
print(f"right-censored subjects: {int(censored.sum())} of {n_obs} ({censored.double().mean():.0%})")


# %%
# Fitting Weibull and Log-Logistic survival models
# ------------------------------------------------
def build_survival_model(family: str):
    with Model() as model:
        X_data = Data("X", X, event_ndim=1)
        alpha = RandomParameter("alpha", Normal(1.0, 1.5))
        beta = RandomParameter("beta", Normal(0.0, 1.5), shape=(2,))
        shape = Exp("shape", RandomParameter("log_shape", Normal(0.5, 0.8)))

        scale = Exp("scale", alpha + X_data @ beta)
        if family == "weibull":
            base = Weibull(concentration=shape, scale=scale)
        else:
            base = LogLogistic(scale=scale, shape=shape)

        with plate("subjects", X_data):
            ObservedParameter("time", Censored(base, high=censor_time), observed_time)
    return model


sample_opts = dict(n_samples=150, warmup_length=150, n_chains=2, delta=0.85,
                   chain_method="vectorized", log_likelihood=True, progress_bar=False)

fits = {
    "LogLogistic": build_survival_model("log_logistic").sample(seed=1, **sample_opts),
    "Weibull": build_survival_model("weibull").sample(seed=2, **sample_opts),
}

for name, res in fits.items():
    print(f"\n{name} AFT summary:")
    print(res.summary().to_string())
    print(check_diagnostics(res))


# %%
# Model comparison with PSIS-LOO
# ------------------------------
# ``loo`` estimates pointwise leave-one-out predictive log-density and Pareto
# :math:`\hat{k}` reliability diagnostics; ``compare`` ranks the two survival
# families and computes stacking weights.

loo_results = {name: loo(res, pointwise=True) for name, res in fits.items()}
comparison = compare(loo_results)
print("\nPSIS-LOO model comparison:")
print(comparison.to_string())


# %%
# Survival curves and LOO diagnostics
# -----------------------------------
# Top row: fitted survival probability :math:`S(t) = 1 - F(t)` at average age
# (``age_z = 0``) for treated vs control subjects under the Log-Logistic model,
# and Kaplan-Meier-style empirical comparison against censored times. Bottom
# row: Pareto :math:`\hat{k}` diagnostics from ``Graphics.plot_loo_diagnostics``.

t_grid = torch.linspace(0.05, 8.0, 150, dtype=torch.float64)
ll_res = fits["LogLogistic"]
alpha_d = ll_res["alpha"].reshape(-1, 1)
beta_d = ll_res["beta"].reshape(-1, 2)
shape_d = torch.exp(ll_res["log_shape"].reshape(-1, 1))

fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")

ax = axes[0, 0]
q = torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)
for trt_val, color, label in ((0.0, "C1", "control (trt = 0)"), (1.0, "C0", "treated (trt = 1)")):
    scale_d = torch.exp(alpha_d + beta_d[:, :1] * trt_val)
    sf_draws = LogLogistic(scale_d, shape_d).sf(t_grid.unsqueeze(0))
    lo, med, hi = sf_draws.quantile(q, dim=0)
    ax.fill_between(t_grid, lo, hi, color=color, alpha=0.25, linewidth=0)
    ax.plot(t_grid, med, color=color, lw=2, label=f"{label}: median & 90% band")
    true_sf = LogLogistic(torch.exp(torch.tensor(true_alpha + true_beta[0].item() * trt_val, dtype=torch.float64)),
                          true_shape).sf(t_grid)
    ax.plot(t_grid, true_sf, color=color, linestyle="--", lw=1.2)
ax.set(xlabel="time t", ylabel="survival probability S(t)",
       title="Log-Logistic survival curves (dashed: truth)")
ax.legend(frameon=False, fontsize="small")

ax = axes[0, 1]
for is_cens, color, marker, label in ((False, "C0", "o", "observed event"), (True, "C3", "^", "right-censored")):
    mask = censored == is_cens
    ax.scatter(age_z[mask] + 0.08 * trt[mask], observed_time[mask],
               color=color, marker=marker, alpha=0.7, s=24, label=label)
ax.set(xlabel="standardised age", ylabel="recorded time", title="Observed vs right-censored times")
ax.legend(frameon=False, fontsize="small")

for ax, name in zip(axes[1], ("LogLogistic", "Weibull")):
    Graphics.plot_loo_diagnostics(loo_results[name], axes=ax)
    ax.set_title(f"{name}: Pareto k-hat diagnostics")

plt.show()
