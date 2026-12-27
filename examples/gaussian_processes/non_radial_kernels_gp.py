r"""
Non-Radial GP Kernels: Polynomial, Cosine, and ArcCosine
========================================================

Radial kernels like ``RBF`` revert smoothly to the prior mean outside the
observed region. Non-radial kernels encode global structure that extrapolates
far beyond the training data:

* :class:`~BayesianDLL.GP.Polynomial` — finite-degree polynomial trends;
* :class:`~BayesianDLL.GP.Cosine` — pure harmonic oscillations that continue periodically;
* :class:`~BayesianDLL.GP.ArcCosine` — infinite-width neural-network kernels
  (step, ReLU, and squared-ReLU for orders 0, 1, and 2).
"""

# sphinx_gallery_thumbnail_number = 2

import time

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Exp
from BayesianDLL.Distributions import Normal
from BayesianDLL.GP import RBF, ArcCosine, Cosine, ExactGP, Polynomial, stable_cholesky


torch.manual_seed(0)
dtype = torch.float64
levels = torch.tensor([0.05, 0.5, 0.95], dtype=dtype)

# %%
# Prior function draws from Polynomial, Cosine, and ArcCosine
# -----------------------------------------------------------

grid_prior = torch.linspace(-2.0, 2.0, 160, dtype=dtype)
prior_kernels = [
    ("Polynomial (degree=3)", Polynomial(degree=3, variance=0.25, offset=1.0)),
    ("Cosine (l=0.45)", Cosine(lengthscale=0.45, variance=1.0)),
    ("ArcCosine (order=0, step)", ArcCosine(order=0, variance=1.0, weight_variance=2.0, bias_variance=0.4)),
    ("ArcCosine (order=1, ReLU)", ArcCosine(order=1, variance=1.0, weight_variance=1.0, bias_variance=0.4)),
    ("ArcCosine (order=2, sq-ReLU)", ArcCosine(order=2, variance=0.5, weight_variance=1.0, bias_variance=0.4)),
]

fig, axes = plt.subplots(1, len(prior_kernels), figsize=(16, 3.2), sharex=True, layout="constrained")
for ax, (title, kernel) in zip(axes, prior_kernels):
    cov = kernel(grid_prior, grid_prior)
    chol = stable_cholesky(cov, jitter=1e-6)
    samples = chol @ torch.randn(grid_prior.numel(), 4, dtype=dtype)
    ax.plot(grid_prior, samples, linewidth=1.4)
    ax.set(xlabel="x", title=title)
axes[0].set_ylabel("f(x)")
plt.show()

# %%
# Comparing posterior fits and extrapolation across kernels
# ---------------------------------------------------------
# 1. A quadratic trend plus a harmonic wave observed on ``[-2, 2]`` and
#    extrapolated to ``[2, 3.5]``: ``Polynomial + Cosine`` extrapolates both.
# 2. A piecewise-linear hinge function: ``RBF`` reverts to zero outside the
#    data, whereas ``ArcCosine(order=1)`` continues the linear ramp.

x_obs = torch.linspace(-2.0, 2.0, 32, dtype=dtype)
grid_ext = torch.linspace(-2.2, 3.5, 220, dtype=dtype)


def trend_osc_fn(x):
    return 0.35 * x.square() - 0.4 * x + 0.9 * torch.cos(2.4 * x)


def hinge_fn(x):
    return 1.3 * torch.clamp(x - 0.1, min=0.0) - 0.4


y_trend_osc = trend_osc_fn(x_obs) + 0.08 * torch.randn(x_obs.numel(), dtype=dtype)
y_hinge = hinge_fn(x_obs) + 0.06 * torch.randn(x_obs.numel(), dtype=dtype)


def fit_and_predict(kernel_builder, y_target):
    with Model() as model:
        x_node = Data("x", x_obs)
        noise = Exp("noise", RandomParameter("log_noise", Normal(-4.5, 1.0)))
        gp = ExactGP("f", x_node, kernel_builder(), noise_variance=noise)
        ObservedParameter("y", gp, y_target)
    res = model.find_map(lr=0.06, epochs=160, verbose=False)
    model.set_params(res)
    x_node.set_value(grid_ext)
    draws = model.predict(res.mode(), samples_per_step=120)["f"].reshape(-1, grid_ext.numel())
    return torch.quantile(draws, levels, dim=0)


def build_poly():
    var = Exp("poly_var", RandomParameter("log_poly_var", Normal(-1.0, 1.0)))
    off = Exp("poly_off", RandomParameter("log_poly_off", Normal(0.0, 1.0)))
    return Polynomial(degree=2, variance=var, offset=off)


def build_cos():
    ls = Exp("cos_ls", RandomParameter("log_cos_ls", Normal(-0.8, 0.5)))
    var = Exp("cos_var", RandomParameter("log_cos_var", Normal(0.0, 1.0)))
    return Cosine(lengthscale=ls, variance=var)


def build_poly_plus_cos():
    return build_poly() + build_cos()


def build_arccos1():
    var = Exp("arc_var", RandomParameter("log_arc_var", Normal(0.0, 1.0)))
    w_var = Exp("arc_w", RandomParameter("log_arc_w", Normal(0.0, 1.0)))
    b_var = Exp("arc_b", RandomParameter("log_arc_b", Normal(-0.5, 1.0)))
    return ArcCosine(order=1, variance=var, weight_variance=w_var, bias_variance=b_var)


def build_rbf():
    ls = Exp("rbf_ls", RandomParameter("log_rbf_ls", Normal(0.0, 1.0)))
    var = Exp("rbf_var", RandomParameter("log_rbf_var", Normal(0.0, 1.0)))
    return RBF(lengthscale=ls, variance=var)


start = time.perf_counter()
q_poly = fit_and_predict(build_poly, y_trend_osc)
q_cos = fit_and_predict(build_cos, y_trend_osc)
q_poly_cos = fit_and_predict(build_poly_plus_cos, y_trend_osc)
q_rbf = fit_and_predict(build_rbf, y_hinge)
q_arccos = fit_and_predict(build_arccos1, y_hinge)
print(f"Kernel comparison fits completed in {time.perf_counter() - start:.2f} s")

extrap = grid_ext > 2.0
truth_to = trend_osc_fn(grid_ext)
truth_h = hinge_fn(grid_ext)
for label, q, truth in [
    ("Polynomial(2) [trend+cos]", q_poly, truth_to),
    ("Cosine [trend+cos]", q_cos, truth_to),
    ("Polynomial(2) + Cosine [trend+cos]", q_poly_cos, truth_to),
    ("RBF [hinge]", q_rbf, truth_h),
    ("ArcCosine(1) [hinge]", q_arccos, truth_h),
]:
    rmse_ext = (q[1][extrap] - truth[extrap]).square().mean().sqrt().item()
    print(f"  {label:>34}: extrapolation RMSE = {rmse_ext:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), layout="constrained")

ax = axes[0]
ax.axvspan(2.0, 3.5, color="0.92", zorder=0, label="extrapolation")
ax.scatter(x_obs, y_trend_osc, color="black", s=14, zorder=3, label="observations")
ax.plot(grid_ext, truth_to, "k--", linewidth=1.2, label="truth")
for label, q, color in [
    ("Polynomial(2)", q_poly, "tab:orange"),
    ("Cosine", q_cos, "tab:green"),
    ("Polynomial(2) + Cosine", q_poly_cos, "tab:blue"),
]:
    ax.fill_between(grid_ext, q[0], q[2], color=color, alpha=0.14)
    ax.plot(grid_ext, q[1], color=color, linewidth=1.8, label=label)
ax.set(xlabel="x", ylabel="y", title="Quadratic trend + oscillation")
ax.legend(loc="upper left", fontsize="x-small")

ax = axes[1]
ax.axvspan(2.0, 3.5, color="0.92", zorder=0, label="extrapolation")
ax.scatter(x_obs, y_hinge, color="black", s=14, zorder=3, label="observations")
ax.plot(grid_ext, truth_h, "k--", linewidth=1.2, label="truth")
for label, q, color in [
    ("RBF", q_rbf, "tab:red"),
    ("ArcCosine(order=1, ReLU)", q_arccos, "tab:purple"),
]:
    ax.fill_between(grid_ext, q[0], q[2], color=color, alpha=0.18)
    ax.plot(grid_ext, q[1], color=color, linewidth=1.8, label=label)
ax.set(xlabel="x", ylabel="y", title="Piecewise-linear hinge extrapolation")
ax.legend(loc="upper left", fontsize="x-small")

plt.show()
