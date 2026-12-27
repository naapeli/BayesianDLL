r"""
Circular Regression with the Von Mises Distribution
===================================================

Angular outcomes :math:`y_i \in [-\pi, \pi]` (such as wind directions, animal
headings, or phase angles) wrap smoothly around the circle so :math:`-\pi` and
:math:`+\pi` represent the same point. Standard Gaussian regression fails
whenever observations cross the :math:`\pm\pi` boundary.

The :class:`~BayesianDLL.Distributions.VonMises` likelihood models circular
outcomes with circular mean :math:`\mu_i = \alpha + \beta x_i` and
concentration :math:`\kappa > 0`, handling wrapping natively.
"""

import math

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Distributions import Gamma, Normal, VonMises
from BayesianDLL.Evaluation import check_diagnostics


torch.manual_seed(14)
dtype = torch.float64

# %%
# Synthetic angular data wrapping across +/- pi
# ---------------------------------------------

n_vm = 60
x_vm = torch.linspace(-1.0, 1.0, n_vm, dtype=dtype)
alpha_true, beta_true, kappa_true = 0.5, 1.1, 7.0
y_vm = VonMises(alpha_true + beta_true * x_vm, kappa_true).sample(1)[0]

with Model() as model:
    x_d = Data("x", x_vm)
    alpha = RandomParameter("alpha", Normal(0.0, 1.5))
    beta = RandomParameter("beta", Normal(0.0, 2.0))
    kappa = RandomParameter("kappa", Gamma(2.0, 0.2))
    mu = x_d * beta + alpha
    with plate("obs", x_d):
        ObservedParameter("y", VonMises(mu, kappa), y_vm)

model.find_map(lr=0.05, epochs=150, verbose=False)
res = model.sample(
    150, 120, n_chains=2, delta=0.85, max_depth=5, init_scale=0.1,
    chain_method="vectorized", seed=1, progress_bar=False,
)
print("VonMises:", check_diagnostics(res))
print(
    f"  alpha={res['alpha'].mean():.2f} (true {alpha_true}), "
    f"beta={res['beta'].mean():.2f} (true {beta_true}), "
    f"kappa={res['kappa'].mean():.2f} (true {kappa_true})"
)

# %%
# Circular regression fit and concentration posterior
# ---------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")

ax = axes[0]
xg = torch.linspace(-1.0, 1.0, 200, dtype=dtype)
mu_draws = res["alpha"].reshape(-1, 1) + res["beta"].reshape(-1, 1) * xg
mu_mean = ((mu_draws.mean(0) + math.pi) % (2 * math.pi)) - math.pi
true_wrapped = ((alpha_true + beta_true * xg + math.pi) % (2 * math.pi)) - math.pi
mu_plot = torch.where(
    torch.cat([torch.tensor([False]), (mu_mean[1:] - mu_mean[:-1]).abs() > math.pi]),
    math.nan, mu_mean,
)
true_plot = torch.where(
    torch.cat([torch.tensor([False]), (true_wrapped[1:] - true_wrapped[:-1]).abs() > math.pi]),
    math.nan, true_wrapped,
)
ax.scatter(x_vm, y_vm, s=20, alpha=0.75, color="C0", label="observed angles")
ax.plot(xg, mu_plot, color="C1", lw=2.2, label="posterior circular mean")
ax.plot(xg, true_plot, "k--", lw=1.3, label="true circular mean")
ax.set(
    xlabel="x", ylabel="angle (rad)", ylim=(-math.pi - 0.3, math.pi + 0.3),
    title=r"VonMises circular regression (wraps at $\pm\pi$)",
)
ax.legend(frameon=False, fontsize="small", loc="lower left")

ax = axes[1]
ax.hist(res["kappa"].reshape(-1).numpy(), bins=24, density=True, color="C2", alpha=0.7, edgecolor="white")
ax.axvline(kappa_true, color="black", ls="--", lw=1.5, label=rf"true $\kappa = {kappa_true}$")
ax.set(xlabel=r"concentration $\kappa$", ylabel="density", title=r"Posterior of concentration $\kappa$")
ax.legend(frameon=False, fontsize="small")

plt.show()
