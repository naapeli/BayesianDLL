r"""
Warped GPs and Polynomial, Cosine, and ArcCosine Kernels
========================================================

Stationary kernels such as ``RBF`` assume that a function varies at the same
rate everywhere, because :math:`k(x, x')` depends only on :math:`|x - x'|`.
Passing a monotonic input warp via ``ExactGP(..., warp=...)`` wraps the kernel
in a :class:`~BayesianDLL.GP.WarpedKernel`, stretching rapidly varying regions
and compressing flat ones:

* :class:`~BayesianDLL.GP.KumaraswamyWarp` bends smoothly across a bounded interval;
* :class:`~BayesianDLL.GP.TanhWarp` adds :math:`\sum_k a_k \tanh(b_k (x - c_k))`
  to stretch multiple localized interior transitions on unbounded inputs;
* :class:`~BayesianDLL.GP.ChainWarp` composes warps in sequence.

The later sections showcase three non-radial kernels:

* ``Polynomial(degree, variance, offset)``: finite-degree polynomials;
* ``Cosine(lengthscale, variance)``: pure harmonic oscillations that extrapolate periodically;
* ``ArcCosine(order, variance, weight_variance, bias_variance)``: infinite-width
  neural-network kernels (step, ReLU, and squared-ReLU for orders 0, 1, and 2).
"""

import time

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Exp
from BayesianDLL.Distributions import Normal
from BayesianDLL.GP import (
    RBF,
    ArcCosine,
    ChainWarp,
    Cosine,
    ExactGP,
    KumaraswamyWarp,
    Polynomial,
    TanhWarp,
    stable_cholesky,
)


torch.manual_seed(0)
dtype = torch.float64

# %%
# Part 1: Non-stationary chirp with Kumaraswamy input warping
# -----------------------------------------------------------
# The chirp ``sin(3.5 pi (1 - (1 - x)^6))`` oscillates rapidly near ``x = 0``
# and slows to a gentle curve towards ``x = 1``. With 35 noisy observations, a
# stationary ``RBF`` kernel must compromise on a single length-scale (either
# blurring the rapid oscillations or overfitting noise in the slow tail),
# whereas ``ExactGP(..., warp=KumaraswamyWarp(a, b))`` learns a warp that
# stretches the fast region and compresses the slow tail.

def nonstationary_signal(x):
    return torch.sin(3.5 * torch.pi * (1.0 - (1.0 - x).pow(6.0)))


n_warp = 35
x_warp = torch.linspace(0.0, 1.0, n_warp, dtype=dtype)
y_warp = nonstationary_signal(x_warp) + 0.12 * torch.randn(n_warp, dtype=dtype)
grid_warp = torch.linspace(0.0, 1.0, 220, dtype=dtype)

with Model() as stationary_model:
    sx = Data("x", x_warp)
    s_ls = Exp("lengthscale", RandomParameter("log_ls", Normal(-1.5, 1.0)))
    s_var = Exp("variance", RandomParameter("log_var", Normal(0.0, 1.0)))
    s_noise = Exp("noise", RandomParameter("log_noise", Normal(-4.0, 1.0)))
    s_gp = ExactGP("f", sx, RBF(s_ls, s_var), noise_variance=s_noise)
    ObservedParameter("y", s_gp, y_warp)

with Model() as warped_model:
    wx = Data("x", x_warp)
    a = Exp("a", RandomParameter("log_a", Normal(0.0, 1.5)))
    b = Exp("b", RandomParameter("log_b", Normal(0.0, 1.5)))
    w_ls = Exp("lengthscale", RandomParameter("log_ls", Normal(-1.5, 1.0)))
    w_var = Exp("variance", RandomParameter("log_var", Normal(0.0, 1.0)))
    w_noise = Exp("noise", RandomParameter("log_noise", Normal(-4.0, 1.0)))
    warp = KumaraswamyWarp(a=a, b=b)
    w_gp = ExactGP("f", wx, RBF(w_ls, w_var), warp=warp, noise_variance=w_noise)
    ObservedParameter("y", w_gp, y_warp)

start = time.perf_counter()
stat_map = stationary_model.find_map(lr=0.06, epochs=150, verbose=False)
warp_map = warped_model.find_map(lr=0.06, epochs=180, verbose=False)
elapsed_warp = time.perf_counter() - start

stationary_model.set_params(stat_map)
warped_model.set_params(warp_map)
sx.set_value(grid_warp)
wx.set_value(grid_warp)

stat_draws = stationary_model.predict(stat_map.mode(), samples_per_step=120)["f"].reshape(-1, grid_warp.numel())
warp_draws = warped_model.predict(warp_map.mode(), samples_per_step=120)["f"].reshape(-1, grid_warp.numel())

levels = torch.tensor([0.05, 0.5, 0.95], dtype=dtype)
stat_q = torch.quantile(stat_draws, levels, dim=0)
warp_q = torch.quantile(warp_draws, levels, dim=0)
truth_warp = nonstationary_signal(grid_warp)

stat_rmse = (stat_q[1] - truth_warp).square().mean().sqrt().item()
warp_rmse = (warp_q[1] - truth_warp).square().mean().sqrt().item()
a_fit = warped_model.deterministic_params["a"].constrained_value.item()
b_fit = warped_model.deterministic_params["b"].constrained_value.item()
print(f"Non-stationary chirp fit ({elapsed_warp:.2f} s): Stationary RBF RMSE {stat_rmse:.3f}, "
      f"Warped ExactGP RMSE {warp_rmse:.3f} (learned Kumaraswamy a={a_fit:.2f}, b={b_fit:.2f})")

learned_warp = warp(grid_warp).reshape(-1)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
for ax, q, title, color in [
    (axes[0], stat_q, f"Stationary RBF (RMSE {stat_rmse:.3f})", "tab:red"),
    (axes[1], warp_q, f"Warped ExactGP (RMSE {warp_rmse:.3f})", "tab:blue"),
]:
    ax.fill_between(grid_warp, q[0], q[2], color=color, alpha=0.25, label="90% band of f")
    ax.plot(grid_warp, q[1], color=color, label="posterior median")
    ax.plot(grid_warp, truth_warp, "k--", linewidth=1, label="truth")
    ax.scatter(x_warp, y_warp, color="black", s=16, zorder=3, label="observations")
    ax.set(xlabel="x", ylabel="y", title=title)
axes[0].legend(loc="lower right", fontsize="x-small")

axes[2].plot(grid_warp, grid_warp, ":", color="0.5", label="identity w(x) = x")
axes[2].plot(grid_warp, learned_warp, color="tab:blue", linewidth=2, label=f"learned warp (a={a_fit:.2f}, b={b_fit:.2f})")
axes[2].set(xlabel="input x", ylabel="warped input w(x)", title="Learned Kumaraswamy input warp")
axes[2].legend(loc="lower right", fontsize="x-small")
plt.show()

# %%
# Part 2: Multiple interior transitions with TanhWarp and ChainWarp
# -----------------------------------------------------------------
# A single Kumaraswamy warp can only bend near the boundaries of ``[0, 1]``.
# When a signal has sharp transitions in the interior — here two steps at
# ``x = -1.2`` and ``x = 1.2`` — :class:`~BayesianDLL.GP.TanhWarp` stretches
# around each transition independently, and :class:`~BayesianDLL.GP.ChainWarp`
# composes warps in sequence (here a global Kumaraswamy warp followed by a
# two-term ``TanhWarp``).

def double_step(x):
    return torch.tanh(12.0 * (x + 1.2)) - torch.tanh(12.0 * (x - 1.2))


x_step = torch.linspace(-3.0, 3.0, 36, dtype=dtype)
y_step = double_step(x_step) + 0.08 * torch.randn(x_step.numel(), dtype=dtype)
grid_step = torch.linspace(-3.0, 3.0, 240, dtype=dtype)
truth_step = double_step(grid_step)

with Model() as step_rbf_model:
    rx = Data("x", x_step)
    r_ls = Exp("ls", RandomParameter("log_ls", Normal(-0.5, 1.0)))
    r_var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
    r_noise = Exp("noise", RandomParameter("log_noise", Normal(-4.5, 1.0)))
    ObservedParameter("y", ExactGP("f", rx, RBF(r_ls, r_var), noise_variance=r_noise), y_step)

with Model() as step_tanh_model:
    tx = Data("x", x_step)
    t_amp = Exp("amp", RandomParameter("log_amp", Normal(0.5, 1.0), shape=(2,)))
    t_slope = Exp("slope", RandomParameter("log_slope", Normal(1.2, 0.8), shape=(2,)))
    t_center = RandomParameter("center", Normal(0.0, 2.0), shape=(2,),
                               initial_value=torch.tensor([-1.2, 1.2], dtype=dtype))
    t_ls = Exp("ls", RandomParameter("log_ls", Normal(0.0, 1.0)))
    t_var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
    t_noise = Exp("noise", RandomParameter("log_noise", Normal(-4.5, 1.0)))
    tanh_warp = TanhWarp(amplitude=t_amp, slope=t_slope, center=t_center)
    ObservedParameter("y", ExactGP("f", tx, RBF(t_ls, t_var), warp=tanh_warp, noise_variance=t_noise), y_step)

with Model() as step_chain_model:
    cx = Data("x", x_step)
    c_a = Exp("a", RandomParameter("log_a", Normal(0.0, 0.8)))
    c_b = Exp("b", RandomParameter("log_b", Normal(0.0, 0.8)))
    c_amp = Exp("amp", RandomParameter("log_amp", Normal(0.0, 1.0), shape=(2,)))
    c_slope = Exp("slope", RandomParameter("log_slope", Normal(2.0, 0.8), shape=(2,)))
    c_center = RandomParameter("center", Normal(0.5, 0.5), shape=(2,),
                               initial_value=torch.tensor([0.3, 0.7], dtype=dtype))
    c_ls = Exp("ls", RandomParameter("log_ls", Normal(-1.0, 1.0)))
    c_var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
    c_noise = Exp("noise", RandomParameter("log_noise", Normal(-4.5, 1.0)))
    chain_warp = ChainWarp(KumaraswamyWarp(c_a, c_b), TanhWarp(c_amp, c_slope, c_center))
    ObservedParameter("y", ExactGP("f", cx, RBF(c_ls, c_var), warp=chain_warp, noise_variance=c_noise), y_step)

step_fits = []
for label, m_obj, x_node, w_obj, color in [
    ("Stationary RBF", step_rbf_model, rx, None, "tab:red"),
    ("TanhWarp", step_tanh_model, tx, tanh_warp, "tab:blue"),
    ("ChainWarp (Kumaraswamy + Tanh)", step_chain_model, cx, chain_warp, "tab:green"),
]:
    res_map = m_obj.find_map(lr=0.06, epochs=180, verbose=False)
    m_obj.set_params(res_map)
    x_node.set_value(grid_step)
    draws = m_obj.predict(res_map.mode(), samples_per_step=120)["f"].reshape(-1, grid_step.numel())
    q = torch.quantile(draws, levels, dim=0)
    rmse = (q[1] - truth_step).square().mean().sqrt().item()
    warped_curve = None if w_obj is None else w_obj(grid_step).reshape(-1)
    print(f"Double-step {label:>30}: RMSE {rmse:.3f}")
    step_fits.append((label, q, rmse, warped_curve, color))

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), layout="constrained")
for ax, (label, q, rmse, _, color) in zip(axes[:3], step_fits):
    ax.fill_between(grid_step, q[0], q[2], color=color, alpha=0.25, label="90% band")
    ax.plot(grid_step, q[1], color=color, label="median")
    ax.plot(grid_step, truth_step, "k--", linewidth=1, label="truth")
    ax.scatter(x_step, y_step, color="black", s=14, zorder=3, label="observations")
    ax.set(xlabel="x", ylabel="y", title=f"{label}\n(RMSE {rmse:.3f})")
axes[0].legend(loc="upper right", fontsize="x-small")

ax_w = axes[3]
for label, _, _, warped_curve, color in step_fits[1:]:
    w_norm = (warped_curve - warped_curve.min()) / (warped_curve.max() - warped_curve.min())
    ax_w.plot(grid_step, w_norm, color=color, linewidth=1.8, label=label)
ax_w.plot(grid_step, (grid_step - grid_step.min()) / (grid_step.max() - grid_step.min()), ":", color="0.5", label="identity")
ax_w.set(xlabel="input x", ylabel="normalised w(x)", title="Learned warps")
ax_w.legend(loc="lower right", fontsize="x-small")
plt.show()

# %%
# Part 3: 2-D non-stationary surface with ChainWarp and active_dims
# -----------------------------------------------------------------
# In higher dimensions, different input axes often exhibit completely different
# kinds of non-stationarity. Here the 2-D surface
# ``sin(2.5 pi (1 - (1 - x_1)^4.5)) * tanh(16 (x_2 - 0.5))`` combines a
# boundary-concentrated chirp along :math:`x_1` with a sharp interior cliff at
# :math:`x_2 = 0.5`. ``ChainWarp`` composes a ``KumaraswamyWarp`` on
# ``active_dims=[0]`` with a ``TanhWarp`` on ``active_dims=[1]`` so each axis
# gets the right warp while sharing one stationary ARD ``RBF`` kernel.

torch.manual_seed(1)


def surface_2d(X):
    x1, x2 = X[:, 0], X[:, 1]
    return torch.sin(2.5 * torch.pi * (1.0 - (1.0 - x1).pow(4.5))) * torch.tanh(16.0 * (x2 - 0.5))


n_2d = 100
X_2d = torch.rand(n_2d, 2, dtype=dtype)
y_2d = surface_2d(X_2d) + 0.08 * torch.randn(n_2d, dtype=dtype)

n_grid_2d = 30
t1 = torch.linspace(0.0, 1.0, n_grid_2d, dtype=dtype)
t2 = torch.linspace(0.0, 1.0, n_grid_2d, dtype=dtype)
T1, T2 = torch.meshgrid(t1, t2, indexing="ij")
X_grid_2d = torch.stack([T1.reshape(-1), T2.reshape(-1)], dim=1)
truth_2d = surface_2d(X_grid_2d).reshape(n_grid_2d, n_grid_2d)

with Model() as surf_rbf_model:
    sx2 = Data("x", X_2d)
    s2_ls = Exp("ls", RandomParameter("log_ls", Normal(-1.0, 1.0), shape=(2,)))
    s2_var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
    s2_noise = Exp("noise", RandomParameter("log_noise", Normal(-4.5, 1.0)))
    ObservedParameter("y", ExactGP("f", sx2, RBF(s2_ls, s2_var), noise_variance=s2_noise), y_2d)

with Model() as surf_chain_model:
    cx2 = Data("x", X_2d)
    k_a = Exp("a", RandomParameter("log_a", Normal(0.0, 1.2)))
    k_b = Exp("b", RandomParameter("log_b", Normal(0.0, 1.2)))
    t2_amp = Exp("amp", RandomParameter("log_amp", Normal(0.0, 1.0)))
    t2_slope = Exp("slope", RandomParameter("log_slope", Normal(2.0, 1.0)))
    t2_center = RandomParameter("center", Normal(0.5, 0.3), initial_value=torch.tensor([0.5], dtype=dtype))
    c2_ls = Exp("ls", RandomParameter("log_ls", Normal(-1.0, 1.0), shape=(2,)))
    c2_var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
    c2_noise = Exp("noise", RandomParameter("log_noise", Normal(-4.5, 1.0)))
    surf_warp = ChainWarp(
        KumaraswamyWarp(k_a, k_b, bounds=(0.0, 1.0), active_dims=[0]),
        TanhWarp(t2_amp, t2_slope, t2_center, active_dims=[1]),
    )
    ObservedParameter("y", ExactGP("f", cx2, RBF(c2_ls, c2_var), warp=surf_warp, noise_variance=c2_noise), y_2d)

surf_results = []
for label, m_obj, x_node in [
    ("Stationary ARD RBF", surf_rbf_model, sx2),
    ("ChainWarp (Kumaraswamy x1 + Tanh x2)", surf_chain_model, cx2),
]:
    res_map = m_obj.find_map(lr=0.06, epochs=160, verbose=False)
    m_obj.set_params(res_map)
    x_node.set_value(X_grid_2d)
    pred = m_obj.predict(res_map.mode(), samples_per_step=50)["f"].reshape(-1, X_grid_2d.shape[0]).mean(0)
    pred_2d = pred.reshape(n_grid_2d, n_grid_2d)
    rmse_2d = (pred_2d - truth_2d).square().mean().sqrt().item()
    print(f"2-D surface {label:>36}: RMSE {rmse_2d:.3f}")
    surf_results.append((label, pred_2d, rmse_2d))

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), layout="constrained")
vmin, vmax = -1.1, 1.1
im = axes[0].pcolormesh(T1, T2, truth_2d, shading="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax)
axes[0].scatter(X_2d[:, 0], X_2d[:, 1], s=8, color="black", alpha=0.55)
axes[0].set(xlabel=r"$x_1$", ylabel=r"$x_2$", title=f"Truth + {n_2d} observations")

for ax, (label, pred_2d, rmse_2d) in zip(axes[1:3], surf_results):
    ax.pcolormesh(T1, T2, pred_2d, shading="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax)
    ax.set(xlabel=r"$x_1$", ylabel=r"$x_2$", title=f"{label}\n(RMSE {rmse_2d:.3f})")
fig.colorbar(im, ax=axes[:3], shrink=0.85, pad=0.02)

# Visualise how ChainWarp deforms a uniform 11x11 coordinate grid
g_lines = torch.linspace(0.0, 1.0, 11, dtype=dtype)
g_fine = torch.linspace(0.0, 1.0, 80, dtype=dtype)
ax_g = axes[3]
for v in g_lines:
    pts_h = torch.stack([g_fine, torch.full_like(g_fine, v)], dim=1)
    pts_v = torch.stack([torch.full_like(g_fine, v), g_fine], dim=1)
    wh = surf_warp(pts_h)
    wv = surf_warp(pts_v)
    ax_g.plot(wh[:, 0], wh[:, 1], color="tab:blue", lw=0.9, alpha=0.8)
    ax_g.plot(wv[:, 0], wv[:, 1], color="tab:green", lw=0.9, alpha=0.8)
ax_g.set(xlabel=r"$w_1(x_1)$", ylabel=r"$w_2(x_2)$", title="Warped 2-D coordinate grid")
plt.show()

# %%
# Part 4: Prior function draws from Polynomial, Cosine, and ArcCosine
# -------------------------------------------------------------------
# Drawing functions directly from each kernel's prior covariance illustrates
# their structural assumptions before seeing any data.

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
# Part 5: Comparing posterior fits and extrapolation across kernels
# -----------------------------------------------------------------
# Two synthetic regression tasks highlight where each kernel excels:
#
# 1. A quadratic trend plus a harmonic wave observed on ``[-2, 2]`` and
#    extrapolated to ``[2, 3.5]``: ``Polynomial`` captures the trend, ``Cosine``
#    captures the oscillation, and ``Polynomial + Cosine`` extrapolates both.
# 2. A piecewise-linear hinge function observed on ``[-2, 2]`` and extrapolated
#    to ``[2, 3.5]``: ``RBF`` reverts to zero outside the observations, whereas
#    ``ArcCosine(order=1)`` (infinite-width ReLU network) continues the linear
#    ramp.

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

# Left: Polynomial, Cosine, Polynomial + Cosine on quadratic + cosine signal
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

# Right: ArcCosine(order=1) vs RBF on a ReLU hinge signal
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
