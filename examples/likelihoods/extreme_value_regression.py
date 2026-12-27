r"""
Extreme-Value Regression with the Gumbel Distribution
=====================================================

Block maxima (such as annual peak river flows, extreme wind speeds, or worst-case
latency spikes) follow an asymmetric, right-skewed distribution rather than a
symmetric Gaussian. :class:`~BayesianDLL.Distributions.Gumbel` models these
extremes with a linear predictor for the location (mode) :math:`\mu_i = a + b x_i`
and a positive scale :math:`\beta > 0`.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Distributions import Gumbel, HalfNormal, Normal
from BayesianDLL.Evaluation import check_diagnostics


torch.manual_seed(14)
dtype = torch.float64

# %%
# Synthetic block-maxima dataset
# ------------------------------

n_obs = 70
x = torch.linspace(-1.5, 1.5, n_obs, dtype=dtype)
a_true, b_true, scale_true = 3.0, 1.2, 0.8
y = Gumbel(a_true + b_true * x, scale_true).sample(1)[0]

with Model() as model:
    x_d = Data("x", x)
    a = RandomParameter("a", Normal(0.0, 5.0))
    b = RandomParameter("b", Normal(0.0, 3.0))
    scale = RandomParameter("scale", HalfNormal(2.0))
    loc = x_d * b + a
    with plate("obs", x_d):
        ObservedParameter("y", Gumbel(loc, scale), y)

res = model.sample(
    150, 120, n_chains=2, delta=0.85, max_depth=5,
    chain_method="vectorized", seed=3, progress_bar=False,
)
print("Gumbel:", check_diagnostics(res))
print(
    f"  a={res['a'].mean():.2f} (true {a_true}), "
    f"b={res['b'].mean():.2f} (true {b_true}), "
    f"scale={res['scale'].mean():.2f} (true {scale_true})"
)

# %%
# Asymmetric predictive band and residual skew
# --------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3), layout="constrained")

ax = axes[0]
xg = torch.linspace(-1.5, 1.5, 120, dtype=dtype)
loc_draws = res["a"].reshape(-1, 1) + res["b"].reshape(-1, 1) * xg
rep = Gumbel(loc_draws, res["scale"].reshape(-1, 1)).sample(1)[0]
ax.fill_between(xg, rep.quantile(0.05, 0), rep.quantile(0.95, 0), color="C0", alpha=0.22, label="90% predictive band")
ax.plot(xg, loc_draws.mean(0), color="C0", lw=2.2, label="posterior mode")
ax.plot(xg, a_true + b_true * xg, "k--", lw=1.3, label="true mode")
ax.scatter(x, y, s=18, color="black", alpha=0.65, label="observed maxima")
ax.set(xlabel="x", ylabel="y", title="Gumbel extreme-value regression (upward skew)")
ax.legend(frameon=False, fontsize="small")

ax = axes[1]
resid = y - (res["a"].mean() + res["b"].mean() * x)
r_grid = torch.linspace(float(resid.min()) - 0.5, float(resid.max()) + 0.5, 200, dtype=dtype)
pdf_fit = torch.exp(Gumbel(0.0, res["scale"].mean()).log_pdf(r_grid))
pdf_true = torch.exp(Gumbel(0.0, scale_true).log_pdf(r_grid))
ax.hist(resid.numpy(), bins=16, density=True, color="C0", alpha=0.35, edgecolor="white", label="observed residuals")
ax.plot(r_grid, pdf_fit, color="C0", lw=2.2, label=f"fitted Gumbel (scale={res['scale'].mean():.2f})")
ax.plot(r_grid, pdf_true, "k--", lw=1.3, label=f"true Gumbel (scale={scale_true:.2f})")
ax.set(xlabel="residual $y - (\\hat{a} + \\hat{b}x)$", ylabel="density", title="Right-skewed extreme-value residual density")
ax.legend(frameon=False, fontsize="small")

plt.show()
