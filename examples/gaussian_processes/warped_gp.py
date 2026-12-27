r"""
Input-Warped Gaussian Processes for Non-Stationary Signals
==========================================================

Stationary kernels such as ``RBF`` assume that a function varies at the same
rate everywhere, because :math:`k(x, x')` depends only on :math:`|x - x'|`.
Passing a monotonic input warp via ``ExactGP(..., warp=...)`` wraps the kernel
in a :class:`~BayesianDLL.GP.WarpedKernel`, stretching rapidly varying regions
and compressing flat ones:

* :class:`~BayesianDLL.GP.KumaraswamyWarp` bends smoothly across a bounded interval;
* :class:`~BayesianDLL.GP.TanhWarp` adds :math:`\sum_k a_k \tanh(b_k (x - c_k))`
  to stretch multiple localized interior transitions on unbounded inputs;
* :class:`~BayesianDLL.GP.ChainWarp` composes warps in sequence (including per-axis
  warps via ``active_dims`` in higher dimensions).
"""

import time

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Exp
from BayesianDLL.Distributions import Normal
from BayesianDLL.GP import (
    RBF,
    ChainWarp,
    ExactGP,
    KumaraswamyWarp,
    TanhWarp,
)


torch.manual_seed(0)
dtype = torch.float64
levels = torch.tensor([0.05, 0.5, 0.95], dtype=dtype)

# %%
# Part 1: Non-stationary chirp with Kumaraswamy input warping
# -----------------------------------------------------------
# The chirp ``sin(3.5 pi (1 - (1 - x)^6))`` oscillates rapidly near ``x = 0``
# and slows to a gentle curve towards ``x = 1``. With 35 noisy observations, a
# stationary ``RBF`` kernel must compromise on a single length-scale, whereas
# ``ExactGP(..., warp=KumaraswamyWarp(a, b))`` stretches the fast region and
# compresses the slow tail.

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
