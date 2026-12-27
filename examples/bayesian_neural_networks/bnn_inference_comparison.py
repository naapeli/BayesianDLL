r"""
Scalable BNN Inference: NUTS, SGHMC, SGLD, BBVI, and Last-Layer Laplace
=======================================================================

Bayesian Neural Networks (BNNs) offer principled epistemic uncertainty for
nonlinear regression, especially inside **data gaps** and **out-of-distribution
tails**. However, exact full-batch MCMC scales poorly to large datasets and
wide networks, motivating faster approximate and minibatch inference methods.

Here we fit the **exact same** 1-hidden-layer BNN to a gapped 1D nonlinear
regression dataset and compare five inference methods available in
``BayesianDLL`` side-by-side:

1. **NUTS** — exact full-batch Hamiltonian Monte Carlo (gold-standard reference).
2. **Scale-Adapted SGHMC** — minibatch stochastic-gradient HMC with warmup
   diagonal preconditioning and empirical minibatch noise compensation
   (``precondition=True``, ``batch_size=32``).
3. **Preconditioned SGLD** — minibatch stochastic-gradient Langevin dynamics
   with RMSprop diagonal preconditioning (``precondition=True``, ``batch_size=32``).
4. **Low-Rank BBVI** — variational inference with ``default_family="low_rank"``
   capturing posterior weight correlations in :math:`O(D \cdot k)` cost.
5. **Last-Layer Laplace** — GGN Laplace approximation over only the output
   layer (``params=["w_out", "b_out"]``) with body weights fixed at MAP.

Predictions on the dense test grid use ``model.evaluate(f, trace, data={x_in: grid})``
directly, with zero manual PyTorch network re-implementation.
"""

import math
import time

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Deterministic import SiLU
from BayesianDLL.Distributions import Normal
from BayesianDLL.Samplers import sample
from BayesianDLL.Variational import Guide, bbvi, laplace


torch.manual_seed(0)
dtype = torch.float64


# %%
# Gapped nonlinear 1D regression dataset
# --------------------------------------
# Observations come from two separated intervals ``[-2.6, -0.7]`` and
# ``[0.7, 2.6]``, leaving an in-between gap ``(-0.7, 0.7)`` and outer tails
# where well-calibrated epistemic uncertainty should widen.

def true_fn(x):
    return torch.sin(1.7 * x) + 0.35 * torch.cos(3.2 * x)


gen = torch.Generator().manual_seed(0)
x_left = -2.6 + 1.9 * torch.rand(48, generator=gen, dtype=dtype)
x_right = 0.7 + 1.9 * torch.rand(48, generator=gen, dtype=dtype)
x_train = torch.sort(torch.cat([x_left, x_right])).values
obs_sd = 0.14
y_train = true_fn(x_train) + obs_sd * torch.randn(len(x_train), generator=gen, dtype=dtype)

grid = torch.linspace(-3.4, 3.4, 180, dtype=dtype)
grid_col = grid.unsqueeze(-1)
y_true_grid = true_fn(grid)
in_data_mask = ((grid >= -2.6) & (grid <= -0.7)) | ((grid >= 0.7) & (grid <= 2.6))

n_hidden = 10


def build_bnn(seed=0):
    torch.manual_seed(seed)
    with Model() as model:
        x_in = Data("x_in", x_train.unsqueeze(-1), event_ndim=1)
        y_in = Data("y_in", y_train)

        W_in = RandomParameter(
            "W_in", Normal(0.0, 2.0), shape=(1, n_hidden),
            initial_value=1.2 * torch.randn(1, n_hidden, dtype=dtype),
        )
        b_in = RandomParameter(
            "b_in", Normal(0.0, 2.0), shape=(n_hidden,),
            initial_value=torch.linspace(-2.5, 2.5, n_hidden, dtype=dtype),
        )
        w_out = RandomParameter(
            "w_out", Normal(0.0, 2.0 / math.sqrt(n_hidden)), shape=(n_hidden,),
            initial_value=0.3 * torch.randn(n_hidden, dtype=dtype),
        )
        b_out = RandomParameter("b_out", Normal(0.0, 1.5))

        h = SiLU("h", x_in @ W_in + b_in)
        f = h @ w_out + b_out

        with plate("obs", x_in):
            ObservedParameter("y", Normal(f, obs_sd), y_in)

    return model, x_in, f


# %%
# Fitting all five inference methods
# ----------------------------------
# Each method starts from the same MAP warm-start so differences reflect
# posterior exploration rather than optimization cold-start.

def warm_start(model):
    model.find_map(lr=0.05, epochs=400, verbose=False)
    model.find_map(lr=0.01, epochs=600, verbose=False)


results = {}

# 1. Exact full-batch NUTS (gold-standard reference)
t0 = time.perf_counter()
m_nuts, x_nuts, f_nuts = build_bnn(seed=1)
warm_start(m_nuts)
trace_nuts = sample(
    200, 150, n_chains=2, model=m_nuts, sampler="nuts", max_depth=5,
    init_scale=0.05, chain_method="vectorized", log_likelihood=False,
    progress_bar=False, check_convergence=False, seed=0,
)
dt = time.perf_counter() - t0
f_draws = m_nuts.evaluate(f_nuts, trace_nuts, data={x_nuts: grid_col}, n_samples=150)
results["NUTS (exact)"] = (f_draws, dt)

# 2. Scale-Adapted Minibatch SGHMC (precondition=True)
t0 = time.perf_counter()
m_sghmc, x_sghmc, f_sghmc = build_bnn(seed=1)
warm_start(m_sghmc)
trace_sghmc = sample(
    600, 300, n_chains=2, model=m_sghmc, sampler="sghmc",
    batch_size=32, step_size=3.5e-2, friction=0.1, num_leapfrog=2,
    precondition=True, init_scale=0.02, chain_method="vectorized",
    log_likelihood=False, progress_bar=False, check_convergence=False, seed=1,
)
dt = time.perf_counter() - t0
f_draws = m_sghmc.evaluate(f_sghmc, trace_sghmc, data={x_sghmc: grid_col}, n_samples=150)
results["SGHMC (precond, B=32)"] = (f_draws, dt)

# 3. Preconditioned Minibatch SGLD (precondition=True)
t0 = time.perf_counter()
m_sgld, x_sgld, f_sgld = build_bnn(seed=1)
warm_start(m_sgld)
trace_sgld = sample(
    800, 350, n_chains=2, model=m_sgld, sampler="sgld",
    batch_size=32, step_size=1.0e-2, precondition=True,
    init_scale=0.02, chain_method="vectorized",
    log_likelihood=False, progress_bar=False, check_convergence=False, seed=2,
)
dt = time.perf_counter() - t0
f_draws = m_sgld.evaluate(f_sgld, trace_sgld, data={x_sgld: grid_col}, n_samples=150)
results["SGLD (precond, B=32)"] = (f_draws, dt)

# 4. Low-Rank BBVI
t0 = time.perf_counter()
m_vi, x_vi, f_vi = build_bnn(seed=1)
warm_start(m_vi)
guide_lr = Guide(m_vi, default_family="low_rank", rank=8, init_scale=0.04)
bbvi(m_vi, guide_lr, n_samples=2, epochs=450, lr=0.012, lrd=0.998, batch_size=32, verbose=False)
dt = time.perf_counter() - t0
f_draws = m_vi.evaluate(f_vi, guide_lr.sample(150), data={x_vi: grid_col}).squeeze(0)
results["BBVI (low-rank, B=32)"] = (f_draws, dt)

# 5. Last-Layer GGN Laplace
t0 = time.perf_counter()
m_lap, x_lap, f_lap = build_bnn(seed=1)
warm_start(m_lap)
lap_ll = laplace(
    m_lap, epochs=100, lr=0.01, newton_steps=15,
    hessian="ggn", params=["w_out", "b_out"], verbose=False,
)
dt = time.perf_counter() - t0
f_draws = m_lap.evaluate(f_lap, lap_ll.sample(150), data={x_lap: grid_col}).squeeze(0)
results["Last-Layer Laplace"] = (f_draws, dt)

print(f"{'Method':<24} {'Time (s)':>9} {'In-data RMSE':>14} {'Gap mean SD':>13}")
print("-" * 64)
gap_mask = (grid > -0.6) & (grid < 0.6)
metrics = {}
for label, (draws, dt) in results.items():
    rmse = torch.sqrt(((draws.mean(0) - y_true_grid)[in_data_mask] ** 2).mean()).item()
    gap_sd = draws.std(0)[gap_mask].mean().item()
    metrics[label] = (dt, rmse, gap_sd)
    print(f"{label:<24} {dt:9.2f} {rmse:14.3f} {gap_sd:13.3f}")


# %%
# Comparing posterior predictive curves and epistemic uncertainty
# ---------------------------------------------------------------

fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.6), layout="constrained")
colors = ["C0", "C1", "C4", "C2", "C3"]
q = torch.tensor([0.05, 0.5, 0.95], dtype=dtype)
plot_axes = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]

for ax, (label, (draws, dt)), col in zip(plot_axes, results.items(), colors):
    lo, med, hi = draws.quantile(q, dim=0)
    ax.axvspan(-0.7, 0.7, color="gray", alpha=0.12, label="data gap")
    ax.fill_between(grid.numpy(), lo.numpy(), hi.numpy(), color=col, alpha=0.28, label="90% epistemic band")
    ax.plot(grid.numpy(), med.numpy(), color=col, lw=2.0, label="posterior median")
    ax.plot(grid.numpy(), y_true_grid.numpy(), "k--", lw=1.2, label="true $f(x)$")
    ax.scatter(x_train.numpy(), y_train.numpy(), s=12, color="black", zorder=4, label="data")
    ax.set_title(f"{label}\n({dt:.1f}s | RMSE={metrics[label][1]:.3f})")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$f(x)$")
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(-2.2, 2.2)

plot_axes[0].legend(fontsize=7.5, loc="lower left")

# Panel 6: Accuracy vs. runtime & gap epistemic uncertainty summary
ax_sum = axes[1, 2]
short_labels = ["NUTS", "SGHMC", "SGLD", "BBVI", "Laplace"]
for short, (label, (dt, rmse, gap_sd)), col in zip(short_labels, metrics.items(), colors):
    ax_sum.scatter(dt, rmse, s=90 + 1800 * gap_sd, color=col, alpha=0.75, edgecolors="black", lw=0.8)
    ax_sum.annotate(
        f"{short}\n(gap SD={gap_sd:.2f})",
        (dt, rmse),
        textcoords="offset points",
        xytext=(0, 12),
        ha="center",
        fontsize=8,
    )
ax_sum.set_xscale("log")
ax_sum.margins(x=0.28, y=0.28)
ax_sum.set_xlabel("Wall-clock time (s, log scale)")
ax_sum.set_ylabel("In-data RMSE (lower is better)")
ax_sum.set_title("Speed vs. accuracy (marker size = gap SD)")
ax_sum.grid(alpha=0.25)

fig.suptitle("BNN Inference Comparison on Gapped Nonlinear Regression", fontsize=13)
plt.show()
