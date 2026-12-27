r"""
Robust Multivariate Regression with MultivariateStudentT
========================================================

Heavy-tailed outliers can severely pull both the regression slopes and the
estimated residual covariance under a Gaussian likelihood. Replacing
:class:`~BayesianDLL.Distributions.MultivariateNormal` with
:class:`~BayesianDLL.Distributions.MultivariateStudentT` (paired with an
:class:`~BayesianDLL.Distributions.LKJCholesky` correlation prior) lets the
model infer a low degrees-of-freedom parameter :math:`\nu` and automatically
down-weight outliers across all response dimensions jointly.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Distributions import (
    Gamma,
    HalfNormal,
    LKJCholesky,
    MultivariateNormal,
    MultivariateStudentT,
    Normal,
)
from BayesianDLL.Evaluation import check_diagnostics


torch.manual_seed(14)
dtype = torch.float64

# %%
# Bivariate linear trend corrupted by severe outliers
# ---------------------------------------------------

n_obs = 60
x = torch.linspace(-2.0, 2.0, n_obs, dtype=dtype)
a_true = torch.tensor([1.0, -0.5], dtype=dtype)
b_true = torch.tensor([[1.3, 0.8]], dtype=dtype)
true_cov = torch.tensor([[0.16, 0.12], [0.12, 0.25]], dtype=dtype)
y = a_true + x.unsqueeze(-1) @ b_true + torch.randn(n_obs, 2, dtype=dtype) @ torch.linalg.cholesky(true_cov).T

outlier_idx = torch.tensor([4, 15, 28, 41, 54])
y[outlier_idx] += torch.tensor(
    [[-4.5, 4.0], [3.5, -4.5], [-4.0, 3.5], [4.5, -3.5], [-3.5, 4.5]], dtype=dtype,
)


def build_mv_model(robust: bool):
    with Model() as model:
        X_d = Data("X", x.unsqueeze(-1), event_ndim=1)
        a = RandomParameter("a", Normal(0.0, 4.0), shape=(2,))
        B = RandomParameter("B", Normal(0.0, 3.0), shape=(1, 2))
        tau = RandomParameter("tau", HalfNormal(2.0), shape=(2, 1))
        L_corr = RandomParameter("L_corr", LKJCholesky(2, 2.0))
        L = tau * L_corr
        mu = X_d @ B + a
        if robust:
            df = RandomParameter("df", Gamma(2.0, 0.2))
            lik = MultivariateStudentT(df, mu, scale_tril=L)
        else:
            lik = MultivariateNormal(mu, scale_tril=L)
        with plate("obs", X_d):
            ObservedParameter("y", lik, y)
    return model


sample_opts = dict(
    n_samples=120, warmup_length=120, n_chains=2, delta=0.85, max_depth=5,
    chain_method="vectorized", progress_bar=False,
)
mst_res = build_mv_model(robust=True).sample(seed=4, **sample_opts)
mvn_res = build_mv_model(robust=False).sample(seed=5, **sample_opts)

print("MultivariateStudentT:", check_diagnostics(mst_res))
print(
    f"  inferred df = {mst_res['df'].mean():.2f}, "
    f"B = {mst_res['B'].flatten(0, 1).mean(0).squeeze().tolist()} (true {b_true.squeeze().tolist()})"
)
print("MultivariateNormal:", check_diagnostics(mvn_res))
print(f"  B = {mvn_res['B'].flatten(0, 1).mean(0).squeeze().tolist()} (distorted by outliers)")

# %%
# Comparing trend recovery across both response dimensions
# --------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), layout="constrained")
is_outlier = torch.zeros(n_obs, dtype=torch.bool)
is_outlier[outlier_idx] = True

for d in range(2):
    ax = axes[d]
    ax.scatter(x[~is_outlier], y[~is_outlier, d], s=18, color="black", alpha=0.7, label="inliers")
    ax.scatter(x[is_outlier], y[is_outlier, d], s=48, color="C3", marker="x", lw=1.8, label="outliers")
    for label, res, color in (("MultivariateStudentT", mst_res, "C0"), ("MultivariateNormal", mvn_res, "C1")):
        ad = res["a"].reshape(-1, 2)[:, d : d + 1]
        bd = res["B"].reshape(-1, 2)[:, d : d + 1]
        line = ad + bd * x.unsqueeze(0)
        ax.fill_between(x, line.quantile(0.05, 0), line.quantile(0.95, 0), color=color, alpha=0.22)
        ax.plot(x, line.mean(0), color=color, lw=2.2, label=label)
    ax.plot(x, a_true[d] + b_true[0, d] * x, "k--", lw=1.3, label="true trend")
    ax.set(xlabel="x", ylabel=rf"$y_{d}$", title=rf"Response dimension $y_{d}$")
axes[0].legend(frameon=False, fontsize="x-small", loc="upper left")

ax = axes[2]
ax.hist(mst_res["df"].reshape(-1).numpy(), bins=24, density=True, color="C0", alpha=0.75, edgecolor="white")
ax.set(xlabel=r"degrees of freedom $\nu$", ylabel="density", title=r"Inferred tail heaviness $\nu$")

plt.show()
