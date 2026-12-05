r"""
Sparse Linear Regression with Horseshoe Priors
==============================================

In a high-dimensional sparse regression where the number of candidate
predictors approaches the number of observations (:math:`P = 20`,
:math:`N = 22`) and only a few carry true signal (:math:`p_0 = 3`), an
isotropic Gaussian prior faces an unavoidable trade-off:

* a **wide** ``Normal(0, 2)`` prior leaves large estimates on the 17 irrelevant
  predictors and overfits out of sample;
* a **tight** ``Normal(0, 0.5)`` (ridge) prior damps the noise predictors but
  severely biases the 3 large signals toward zero.

The **Horseshoe** prior (Carvalho et al., 2010) and **Regularized (Finnish)
Horseshoe** prior (Piironen & Vehtari, 2017) adapt *locally* via a
global–local half-Cauchy scale mixture:

.. math::

    z_j \sim \mathcal{N}(0, 1), \quad
    \lambda_j \sim \mathrm{HalfCauchy}(1), \quad
    \tau \sim \mathrm{HalfCauchy}(\tau_0), \quad
    \beta_j = \tau \tilde{\lambda}_j z_j.

The spike at zero collapses irrelevant predictors cleanly to zero while the
heavy tails let large signals escape shrinkage. The regularized variant adds a
Student-t slab so large signals stay gently regularised with smoother sampling
geometry.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Distributions import HalfNormal, Horseshoe, Normal, RegularizedHorseshoe
from BayesianDLL.Evaluation import effective_sample_size, gelman_rubin


torch.manual_seed(7)
dtype = torch.float64

n_train, n_test, n_features = 22, 200, 20
true_alpha = 0.5
true_sigma = 0.8
active_idx = [2, 8, 15]
true_beta = torch.zeros(n_features, dtype=dtype)
true_beta[torch.tensor(active_idx)] = torch.tensor([3.5, -3.0, 2.5], dtype=dtype)

X_all = torch.randn(n_train + n_test, n_features, dtype=dtype)
y_all = true_alpha + X_all @ true_beta + true_sigma * torch.randn(n_train + n_test, dtype=dtype)
X_train, y_train = X_all[:n_train], y_all[:n_train]
X_test, y_test = X_all[n_train:], y_all[n_train:]

# Piironen & Vehtari heuristic: tau_0 ~ (p_0 / (P - p_0)) * (sigma / sqrt(N))
tau_0 = (len(active_idx) / (n_features - len(active_idx))) * (true_sigma / (n_train ** 0.5))


# %%
# Building and sampling the four models
# -------------------------------------
def build_model(prior_kind: str):
    with Model() as model:
        X = Data("X", X_train, event_ndim=1)
        alpha = RandomParameter("alpha", Normal(0.0, 3.0))
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        if prior_kind == "RegularizedHorseshoe":
            beta = RegularizedHorseshoe("beta", shape=n_features, scale_global=tau_0, slab_scale=3.0, slab_df=4.0)
        elif prior_kind == "Horseshoe":
            beta = Horseshoe("beta", shape=n_features, scale=tau_0)
        elif prior_kind == "Normal(0, 2)":
            beta = RandomParameter("beta", Normal(0.0, 2.0), shape=n_features)
        else:
            beta = RandomParameter("beta", Normal(0.0, 0.5), shape=n_features)

        mu = X @ beta + alpha
        with plate("observations", X):
            ObservedParameter("y", Normal(mu, sigma), y_train)
    return model


noise_mask = torch.ones(n_features, dtype=torch.bool)
noise_mask[active_idx] = False

fits = {}
for kind in ("RegularizedHorseshoe", "Horseshoe", "Normal(0, 2)", "Normal(0, 0.5)"):
    model = build_model(kind)
    res = model.sample(
        150, 200, n_chains=4, delta=0.96, max_depth=6, chain_method="vectorized",
        check_convergence=False, progress_bar=False, seed=3,
    )
    beta_draws = res["beta"].reshape(-1, n_features)
    alpha_draws = res["alpha"].reshape(-1, 1)
    beta_med = beta_draws.median(dim=0).values
    y_pred = (alpha_draws + beta_draws @ X_test.T).mean(dim=0)
    test_rmse = (y_pred - y_test).square().mean().sqrt().item()
    noise_mae = beta_med[noise_mask].abs().mean().item()
    signal_mae = (beta_med[active_idx] - true_beta[active_idx]).abs().mean().item()
    targets = {"beta": res["beta"], "alpha": res["alpha"], "sigma": res["sigma"]}
    max_rhat = max(v.max().item() for v in gelman_rubin(targets).values())
    min_ess = min(v.min().item() for v in effective_sample_size(targets).values())
    print(f"{kind:>20}: test RMSE = {test_rmse:.3f} (oracle {true_sigma:.3f}), "
          f"signal MAE = {signal_mae:.3f}, noise MAE = {noise_mae:.3f}, "
          f"divergences = {sum(res.divergences)}, max R-hat = {max_rhat:.3f}, min ESS = {min_ess:.0f}")
    fits[kind] = (res, beta_draws, test_rmse, noise_mae, signal_mae)


# %%
# Selective shrinkage vs. global Gaussian shrinkage
# -------------------------------------------------
# ``RegularizedHorseshoe`` and ``Horseshoe`` collapse the 17 irrelevant
# predictors to near zero while recovering all 3 true signals accurately,
# achieving less than half the out-of-sample RMSE of wide ``Normal(0, 2)`` and
# roughly a quarter the RMSE of tight ``Normal(0, 0.5)``.

fig, axes = plt.subplots(1, 2, figsize=(16, 5.2), layout="constrained",
                         gridspec_kw={"width_ratios": [1.9, 1.0]})
colors = {
    "RegularizedHorseshoe": "C0",
    "Horseshoe": "C2",
    "Normal(0, 2)": "C1",
    "Normal(0, 0.5)": "C3",
}
offsets = {
    "RegularizedHorseshoe": -0.27,
    "Horseshoe": -0.09,
    "Normal(0, 2)": 0.09,
    "Normal(0, 0.5)": 0.27,
}
idx = torch.arange(n_features, dtype=dtype)
q = torch.tensor([0.05, 0.5, 0.95], dtype=dtype)

ax = axes[0]
for kind, (_, beta_draws, _, _, _) in fits.items():
    lo, med, hi = beta_draws.quantile(q, dim=0)
    ax.errorbar(idx + offsets[kind], med, yerr=torch.stack([med - lo, hi - med]),
                fmt="o", markersize=3.5, color=colors[kind], capsize=2, alpha=0.9, label=kind)
ax.scatter(idx, true_beta, marker="x", s=60, color="black", zorder=5, label="true coefficient")
ax.axhline(0.0, color="grey", linestyle=":", lw=1)
ax.set_xticks(idx, [str(j) for j in range(n_features)])
ax.set(xlabel="predictor index (active: 2, 8, 15)", ylabel=r"coefficient $\beta_j$",
       title="Posterior medians and 90% credible intervals (N = 22, P = 20)")
ax.legend(frameon=False, fontsize="small", loc="upper right")

ax = axes[1]
kinds = list(fits.keys())
short_labels = ["Reg.\nHorseshoe", "Horseshoe", "Normal\n(0, 2)", "Normal\n(0, 0.5)"]
x_k = torch.arange(len(kinds), dtype=dtype)
width = 0.27
signal_maes = [fits[k][4] for k in kinds]
noise_maes = [fits[k][3] for k in kinds]
rmses = [fits[k][2] for k in kinds]
ax.bar(x_k - width, rmses, width=width, color="C4", alpha=0.85, label="test RMSE")
ax.bar(x_k, signal_maes, width=width, color="C0", alpha=0.85, label="signal MAE (3 active)")
ax.bar(x_k + width, noise_maes, width=width, color="C3", alpha=0.85, label="noise MAE (17 zero)")
ax.axhline(true_sigma, color="black", linestyle="--", lw=1.2, label=f"oracle noise ({true_sigma:.1f})")
ax.set_xticks(x_k, short_labels)
ax.set(ylabel="Error", title="Out-of-sample RMSE and coefficient error")
ax.legend(frameon=False, fontsize="small", loc="upper left")

plt.show()
