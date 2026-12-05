r"""
Circular, Ordinal Probit, Extreme-Value, and Robust Multivariate Models
=======================================================================

This gallery showcase demonstrates four specialised likelihoods in
:mod:`BayesianDLL.Distributions`, each built using parameter operator syntax:

1. **Circular regression** (``VonMises``): models angular outcomes
   :math:`y_i \in [-\pi, \pi]` with a linear predictor for the circular mean
   even when observations wrap across :math:`\pm\pi`.
2. **Ordinal probit regression** (``OrderedProbit``): models ordered discrete
   ratings via a standard normal latent variable and ``Ordered`` cutpoints.
3. **Extreme-value regression** (``Gumbel``): models asymmetric block-maxima
   outcomes with a linear predictor for the location (mode).
4. **Robust bivariate regression** (``MultivariateStudentT``): estimates a 2D
   linear trend and ``LKJCholesky`` scale matrix in the presence of severe
   outliers, compared directly against ``MultivariateNormal``.
"""

import math

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Distributions import (
    Gamma,
    Gumbel,
    HalfNormal,
    LKJCholesky,
    MultivariateNormal,
    MultivariateStudentT,
    Normal,
    Ordered,
    OrderedProbit,
    VonMises,
)
from BayesianDLL.Evaluation import check_diagnostics


torch.manual_seed(14)
sample_opts = dict(n_samples=350, warmup_length=300, n_chains=4, delta=0.9,
                   chain_method="vectorized", progress_bar=False)


# %%
# 1. Circular regression with VonMises
# ------------------------------------
n_vm = 120
x_vm = torch.linspace(-1.0, 1.0, n_vm, dtype=torch.float64)
vm_alpha_true, vm_beta_true, vm_kappa_true = 0.5, 1.1, 7.0
y_vm = VonMises(vm_alpha_true + vm_beta_true * x_vm, vm_kappa_true).sample(1)[0]

with Model() as vm_model:
    x_d = Data("x", x_vm)
    alpha = RandomParameter("alpha", Normal(0.0, 1.5))
    beta = RandomParameter("beta", Normal(0.0, 2.0))
    kappa = RandomParameter("kappa", Gamma(2.0, 0.2))
    mu = x_d * beta + alpha
    with plate("obs", x_d):
        ObservedParameter("y", VonMises(mu, kappa), y_vm)

vm_model.find_map(lr=0.05, epochs=250, verbose=False)
vm_res = vm_model.sample(seed=1, init_scale=0.1, **sample_opts)
print("VonMises:", check_diagnostics(vm_res))
print(f"  alpha={vm_res['alpha'].mean():.2f} (true {vm_alpha_true}), "
      f"beta={vm_res['beta'].mean():.2f} (true {vm_beta_true}), "
      f"kappa={vm_res['kappa'].mean():.2f} (true {vm_kappa_true})")


# %%
# 2. Ordinal probit regression with OrderedProbit
# -----------------------------------------------
n_op = 250
x1_op = torch.randn(n_op, dtype=torch.float64)
x2_op = torch.bernoulli(torch.full((n_op,), 0.5, dtype=torch.float64))
X_op = torch.stack([x1_op, x2_op], dim=1)
op_beta_true = torch.tensor([1.0, -0.7], dtype=torch.float64)
op_cuts_true = torch.tensor([-1.0, 0.3, 1.5], dtype=torch.float64)
y_op = OrderedProbit(X_op @ op_beta_true, op_cuts_true).sample(1)[0]

with Model() as op_model:
    X_d = Data("X", X_op, event_ndim=1)
    beta = RandomParameter("beta", Normal(0.0, 2.0), shape=(2,))
    cuts = RandomParameter("cuts", Ordered(Normal(0.0, 3.0), 3), shape=(3,))
    eta = X_d @ beta
    with plate("obs", X_d):
        ObservedParameter("y", OrderedProbit(eta, cuts), y_op)

op_res = op_model.sample(seed=2, **sample_opts)
print("OrderedProbit:", check_diagnostics(op_res))
print(f"  beta={op_res['beta'].flatten(0, 1).mean(0).tolist()} (true {op_beta_true.tolist()})")


# %%
# 3. Extreme-value regression with Gumbel
# ---------------------------------------
n_gb = 120
x_gb = torch.linspace(-1.5, 1.5, n_gb, dtype=torch.float64)
gb_a_true, gb_b_true, gb_scale_true = 3.0, 1.2, 0.8
y_gb = Gumbel(gb_a_true + gb_b_true * x_gb, gb_scale_true).sample(1)[0]

with Model() as gb_model:
    x_d = Data("x", x_gb)
    a = RandomParameter("a", Normal(0.0, 5.0))
    b = RandomParameter("b", Normal(0.0, 3.0))
    scale = RandomParameter("scale", HalfNormal(2.0))
    loc = x_d * b + a
    with plate("obs", x_d):
        ObservedParameter("y", Gumbel(loc, scale), y_gb)

gb_res = gb_model.sample(seed=3, **sample_opts)
print("Gumbel:", check_diagnostics(gb_res))
print(f"  a={gb_res['a'].mean():.2f} (true {gb_a_true}), "
      f"b={gb_res['b'].mean():.2f} (true {gb_b_true}), "
      f"scale={gb_res['scale'].mean():.2f} (true {gb_scale_true})")


# %%
# 4. Robust bivariate regression with MultivariateStudentT
# --------------------------------------------------------
n_mst = 90
x_mst = torch.linspace(-2.0, 2.0, n_mst, dtype=torch.float64)
mst_a_true = torch.tensor([1.0, -0.5], dtype=torch.float64)
mst_b_true = torch.tensor([[1.3, 0.8]], dtype=torch.float64)
true_cov = torch.tensor([[0.16, 0.12], [0.12, 0.25]], dtype=torch.float64)
y_mst = mst_a_true + x_mst.unsqueeze(-1) @ mst_b_true + torch.randn(n_mst, 2, dtype=torch.float64) @ torch.linalg.cholesky(true_cov).T
# Inject 7 severe bivariate outliers
outlier_idx = torch.tensor([5, 18, 31, 45, 58, 72, 84])
y_mst[outlier_idx] += torch.tensor([[-4.5, 4.0], [3.5, -4.5], [-4.0, 3.5], [4.5, -3.5],
                                    [-3.5, 4.5], [4.0, -4.0], [-4.5, 4.5]], dtype=torch.float64)


def build_mv_model(robust: bool):
    with Model() as model:
        X_d = Data("X", x_mst.unsqueeze(-1), event_ndim=1)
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
            ObservedParameter("y", lik, y_mst)
    return model


mst_res = build_mv_model(robust=True).sample(seed=4, **sample_opts)
mvn_res = build_mv_model(robust=False).sample(seed=5, **sample_opts)
print("MultivariateStudentT:", check_diagnostics(mst_res))
print(f"  inferred df = {mst_res['df'].mean():.2f}, "
      f"B = {mst_res['B'].flatten(0, 1).mean(0).squeeze().tolist()} (true {mst_b_true.squeeze().tolist()})")
print("MultivariateNormal:", check_diagnostics(mvn_res))
print(f"  B = {mvn_res['B'].flatten(0, 1).mean(0).squeeze().tolist()} (distorted by outliers)")


# %%
# Four-panel visual summary
# -------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
q = torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)

# Panel 1: VonMises circular regression
ax = axes[0, 0]
xg = torch.linspace(-1.0, 1.0, 200, dtype=torch.float64)
mu_draws = vm_res["alpha"].reshape(-1, 1) + vm_res["beta"].reshape(-1, 1) * xg
mu_mean = ((mu_draws.mean(0) + math.pi) % (2 * math.pi)) - math.pi
true_wrapped = ((vm_alpha_true + vm_beta_true * xg + math.pi) % (2 * math.pi)) - math.pi
# Break lines across the +/- pi wrap discontinuity for clean plotting
mu_plot = torch.where(torch.cat([torch.tensor([False]), (mu_mean[1:] - mu_mean[:-1]).abs() > math.pi]), math.nan, mu_mean)
true_plot = torch.where(torch.cat([torch.tensor([False]), (true_wrapped[1:] - true_wrapped[:-1]).abs() > math.pi]), math.nan, true_wrapped)
ax.scatter(x_vm, y_vm, s=16, alpha=0.7, color="C0", label="observed angles")
ax.plot(xg, mu_plot, color="C1", lw=2, label="posterior circular mean")
ax.plot(xg, true_plot, "k--", lw=1.2, label="true circular mean")
ax.set(xlabel="x", ylabel="angle (rad)", ylim=(-math.pi - 0.3, math.pi + 0.3),
       title="VonMises circular regression (wraps at +/- pi)")
ax.legend(frameon=False, fontsize="small", loc="lower left")

# Panel 2: OrderedProbit category probabilities (x2 = 0)
ax = axes[0, 1]
xg_op = torch.linspace(-2.5, 2.5, 100, dtype=torch.float64)
op_beta = op_res["beta"].reshape(-1, 2)
op_cuts = op_res["cuts"].reshape(-1, 3)
probs = OrderedProbit(op_beta[:, :1] * xg_op, op_cuts.unsqueeze(1)).probs()
for k in range(4):
    ax.fill_between(xg_op, probs[..., k].quantile(0.05, 0), probs[..., k].quantile(0.95, 0),
                    color=f"C{k}", alpha=0.2, linewidth=0)
    ax.plot(xg_op, probs[..., k].mean(0), color=f"C{k}", lw=1.8, label=f"P(y = {k})")
ax.set(xlabel=r"$x_1$ ($x_2 = 0$)", ylabel="category probability",
       title="OrderedProbit predicted probabilities")
ax.legend(frameon=False, fontsize="small")

# Panel 3: Gumbel extreme-value regression
ax = axes[1, 0]
xg_gb = torch.linspace(-1.5, 1.5, 120, dtype=torch.float64)
loc_draws = gb_res["a"].reshape(-1, 1) + gb_res["b"].reshape(-1, 1) * xg_gb
rep_gb = Gumbel(loc_draws, gb_res["scale"].reshape(-1, 1)).sample(1)[0]
ax.fill_between(xg_gb, rep_gb.quantile(0.05, 0), rep_gb.quantile(0.95, 0),
                color="C0", alpha=0.22, label="90% predictive band")
ax.plot(xg_gb, loc_draws.mean(0), color="C0", lw=2, label="posterior mode")
ax.plot(xg_gb, gb_a_true + gb_b_true * xg_gb, "k--", lw=1.2, label="true mode")
ax.scatter(x_gb, y_gb, s=15, color="black", alpha=0.65, label="observed maxima")
ax.set(xlabel="x", ylabel="y", title="Gumbel extreme-value regression (upward skew)")
ax.legend(frameon=False, fontsize="small")

# Panel 4: MultivariateStudentT vs MultivariateNormal (dimension 0 vs x)
ax = axes[1, 1]
is_outlier = torch.zeros(n_mst, dtype=torch.bool)
is_outlier[outlier_idx] = True
ax.scatter(x_mst[~is_outlier], y_mst[~is_outlier, 0], s=18, color="black", alpha=0.7, label="inliers (dim 0)")
ax.scatter(x_mst[is_outlier], y_mst[is_outlier, 0], s=42, color="C3", marker="x", label="outliers")
for label, res, color in (("MultivariateStudentT", mst_res, "C0"), ("MultivariateNormal", mvn_res, "C1")):
    a0 = res["a"].reshape(-1, 2)[:, :1]
    b0 = res["B"].reshape(-1, 2)[:, :1]
    line = a0 + b0 * x_mst.unsqueeze(0)
    ax.fill_between(x_mst, line.quantile(0.05, 0), line.quantile(0.95, 0), color=color, alpha=0.22)
    ax.plot(x_mst, line.mean(0), color=color, lw=2, label=label)
ax.plot(x_mst, mst_a_true[0] + mst_b_true[0, 0] * x_mst, "k--", lw=1.2, label="true trend")
ax.set(xlabel="x", ylabel=r"$y_0$", title="MultivariateStudentT vs MultivariateNormal with outliers")
ax.legend(frameon=False, fontsize="small")

plt.show()
