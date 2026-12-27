r"""
Stochastic-Gradient MCMC: SGLD and SGHMC
========================================

Full-batch NUTS evaluates the log-posterior and its gradient over the entire
dataset at every leapfrog step. When datasets grow large, stochastic-gradient
MCMC replaces the exact likelihood gradient with an unbiased minibatch
estimate scaled by :math:`N / B` and omits the Metropolis-Hastings accept/reject
step:

* :class:`~BayesianDLL.Samplers.SGLD` (Welling & Teh, 2011) performs
  overdamped Langevin updates with calibrated Gaussian noise.
* :class:`~BayesianDLL.Samplers.SGHMC` (Chen, Fox & Guestrin, 2014) adds
  Hamiltonian momentum damped by a friction term :math:`\alpha \in (0, 1]` that
  absorbs minibatch gradient noise.

Here we fit a Bayesian logistic regression on 500 two-dimensional observations
and compare full-batch **NUTS** against minibatch **SGLD** and **SGHMC**
(``batch_size=64``).
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Samplers import sample
from BayesianDLL.Distributions import Bernoulli, Normal


torch.manual_seed(0)
dtype = torch.float64


# %%
# Synthetic binary classification dataset
# ---------------------------------------

N = 500
X = torch.randn(N, 2, dtype=dtype)
true_w = torch.tensor([1.8, -1.3], dtype=dtype)
true_b = -0.4
logits_true = X @ true_w + true_b
y = torch.bernoulli(torch.sigmoid(logits_true))


def build_logistic_model():
    with Model() as model:
        x_data = Data("x", X, event_ndim=1)
        y_data = Data("y_data", y)
        w = RandomParameter("w", Normal(0.0, 2.5), shape=(2,))
        b = RandomParameter("b", Normal(0.0, 2.5))
        with plate("data", x_data):
            ObservedParameter("y", Bernoulli(logits=x_data @ w + b), y_data)
    return model


# %%
# Sampling with NUTS (full batch), SGLD, and SGHMC (minibatch)
# ------------------------------------------------------------

model_nuts = build_logistic_model()
res_nuts = sample(
    n_samples=600,
    warmup_length=300,
    n_chains=2,
    model=model_nuts,
    sampler="nuts",
    chain_method="vectorized",
    progress_bar=False,
    check_convergence=False,
    seed=0,
)

model_sgld = build_logistic_model()
res_sgld = sample(
    n_samples=800,
    warmup_length=300,
    n_chains=2,
    model=model_sgld,
    sampler="sgld",
    batch_size=64,
    step_size=1.2e-3,
    chain_method="vectorized",
    log_likelihood=False,
    progress_bar=False,
    check_convergence=False,
    seed=1,
)

model_sghmc = build_logistic_model()
res_sghmc = sample(
    n_samples=800,
    warmup_length=300,
    n_chains=2,
    model=model_sghmc,
    sampler="sghmc",
    batch_size=64,
    step_size=1.2e-2,
    friction=0.1,
    num_leapfrog=2,
    chain_method="vectorized",
    log_likelihood=False,
    progress_bar=False,
    check_convergence=False,
    seed=2,
)

print(f"{'Sampler':<10} {'w1 mean (sd)':>18} {'w2 mean (sd)':>18} {'b mean (sd)':>18}")
print("-" * 68)
for label, res in [("NUTS", res_nuts), ("SGLD", res_sgld), ("SGHMC", res_sghmc)]:
    w_draws = res["w"].reshape(-1, 2)
    b_draws = res["b"].reshape(-1)
    print(
        f"{label:<10} "
        f"{w_draws[:, 0].mean():.3f} ({w_draws[:, 0].std():.3f})  "
        f"{w_draws[:, 1].mean():.3f} ({w_draws[:, 1].std():.3f})  "
        f"{b_draws.mean():.3f} ({b_draws.std():.3f})"
    )


# %%
# Comparing posterior distributions and decision boundaries
# ---------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
samplers = [("NUTS (exact)", res_nuts, "C0"), ("SGLD (batch=64)", res_sgld, "C1"), ("SGHMC (batch=64)", res_sghmc, "C2")]

# Panel 1: Joint posterior over (w1, w2)
ax = axes[0]
for label, res, color in samplers:
    w = res["w"].reshape(-1, 2).numpy()
    ax.scatter(w[::3, 0], w[::3, 1], s=10, alpha=0.35, color=color, label=label)
ax.scatter([true_w[0].item()], [true_w[1].item()], s=70, marker="*", color="black", zorder=5, label="true $(w_1, w_2)$")
ax.set_title("Joint posterior of weights $(w_1, w_2)$")
ax.set_xlabel("$w_1$")
ax.set_ylabel("$w_2$")
ax.legend(fontsize=8)

# Panel 2: Marginal histogram of intercept b
ax = axes[1]
for label, res, color in samplers:
    b = res["b"].reshape(-1).numpy()
    ax.hist(b, bins=28, density=True, histtype="step", lw=1.8, color=color, label=label)
ax.axvline(true_b, color="black", ls="--", lw=1.2, label="true $b$")
ax.set_title("Marginal posterior of intercept $b$")
ax.set_xlabel("$b$")
ax.set_ylabel("density")
ax.legend(fontsize=8)

# Panel 3: SGHMC posterior predictive probability contours
ax = axes[2]
gx = torch.linspace(-3.0, 3.0, 60, dtype=dtype)
gy = torch.linspace(-3.0, 3.0, 60, dtype=dtype)
GX, GY = torch.meshgrid(gx, gy, indexing="xy")
grid = torch.stack([GX.reshape(-1), GY.reshape(-1)], dim=-1)
w_sghmc = res_sghmc["w"].reshape(-1, 2)[::4]
b_sghmc = res_sghmc["b"].reshape(-1, 1)[::4]
probs = torch.sigmoid(grid @ w_sghmc.T + b_sghmc.T).mean(dim=-1).reshape(GX.shape)

cf = ax.contourf(GX.numpy(), GY.numpy(), probs.numpy(), levels=12, cmap="RdBu_r", alpha=0.65)
ax.contour(GX.numpy(), GY.numpy(), probs.numpy(), levels=[0.5], colors="black", linewidths=1.5)
ax.scatter(X[y == 0, 0], X[y == 0, 1], s=10, color="C0", alpha=0.5, label="$y = 0$")
ax.scatter(X[y == 1, 0], X[y == 1, 1], s=10, color="C3", alpha=0.5, label="$y = 1$")
fig.colorbar(cf, ax=ax, shrink=0.85, label="$P(y = 1 \\mid x)$")
ax.set_title("SGHMC posterior predictive probability")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.legend(fontsize=8, loc="upper left")

fig.suptitle("Stochastic-Gradient MCMC (SGLD & SGHMC) vs. Full-Batch NUTS", fontsize=12)
plt.show()
