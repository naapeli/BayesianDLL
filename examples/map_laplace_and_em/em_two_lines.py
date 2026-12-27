r"""
Mixture of Two Lines: SAEM and Marginalised NUTS
================================================

Observations :math:`(x_i, y_i)` come from two intersecting straight lines with
unknown line assignments :math:`z_i \in \{0, 1\}`:

.. math::

    z_i \sim \mathrm{Bernoulli}(\pi), \qquad
    y_i \mid x_i, z_i \sim \mathcal{N}(a_{z_i} x_i + b_{z_i}, \sigma^2).

An :class:`~BayesianDLL.Distributions.Ordered` prior on the slopes
(:math:`a_0 < a_1`) breaks label-switching symmetry.

The same model is fitted in two ways:

* **SAEM** (:func:`~BayesianDLL.Variational.em`): keeps ``z`` explicit, samples
  :math:`z \mid x, y, \theta` in the E-step, and updates the continuous
  parameters in the M-step for a point estimate and assignment probabilities.
* **Marginalised NUTS** (:func:`~BayesianDLL.marginalize` and
  :meth:`~BayesianDLL.Model.sample`): sums out ``z`` analytically and runs NUTS
  on the continuous parameters for full posterior uncertainty.
"""

import time

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, marginalize, plate
from BayesianDLL.Variational import em
from BayesianDLL.Distributions import Bernoulli, Beta, HalfNormal, Normal, Ordered


# %%
# Synthetic data
# --------------

torch.manual_seed(42)

n_obs = 160
true_slopes = torch.tensor([-1.2, 1.8], dtype=torch.float64)
true_intercepts = torch.tensor([0.4, -0.3], dtype=torch.float64)
true_sigma = 0.35
true_pi = 0.40

x = torch.empty(n_obs, dtype=torch.float64).uniform_(-2.5, 2.5)
true_z = (torch.rand(n_obs, dtype=torch.float64) < true_pi).long()
y = true_slopes[true_z] * x + true_intercepts[true_z] + true_sigma * torch.randn(n_obs, dtype=torch.float64)


# %%
# Model
# -----
# ``z`` is a discrete ``RandomParameter``. ``em`` integrates over it in the
# E-step, and ``marginalize`` sums it out analytically for NUTS.

with Model() as model:
    slopes = RandomParameter("slopes", Ordered(Normal(0.0, 5.0), 2))
    intercepts = RandomParameter("intercepts", Normal(0.0, 5.0), shape=2)
    sigma = RandomParameter("sigma", HalfNormal(2.0))
    pi = RandomParameter("pi", Beta(2.0, 2.0))

    x_data = Data("x", x)
    with plate("observations", x_data):
        z = RandomParameter("z", Bernoulli(pi), shape=())
        mean = slopes[z] * x_data + intercepts[z]
        ObservedParameter("y", Normal(mean, sigma), y)


# %%
# Stochastic approximation EM
# ---------------------------

t0 = time.perf_counter()
em_result = em(
    model,
    latents=["z"],
    method="saem",
    n_iters=50,
    e_samples=25,
    m_steps=12,
    m_lr=0.06,
    saem_power=0.7,
    seed=0,
    verbose=False,
)
em_seconds = time.perf_counter() - t0


# %%
# Marginalised NUTS
# -----------------
# ``marginalize(model, ["z"])`` sums out ``z`` so NUTS samples only the
# continuous parameters ``(slopes, intercepts, sigma, pi)``.

marg_model = marginalize(model, ["z"])
t0 = time.perf_counter()
marg_model.find_map(lr=0.05, epochs=120, verbose=False)
nuts_trace = marg_model.sample(
    120,
    120,
    n_chains=2,
    init_scale=0.1,
    max_depth=6,
    seed=1,
    chain_method="vectorized",
    progress_bar=False,
)
nuts_seconds = time.perf_counter() - t0


# %%
# Comparison
# ----------

est_slopes = em_result["slopes"]
est_intercepts = em_result["intercepts"]
est_sigma = em_result["sigma"].item()
est_pi = em_result["pi"].item()
resp = em_result.latent_means["z"]
accuracy = ((resp > 0.5).long() == true_z).double().mean().item()

nuts_slopes = nuts_trace["slopes"].flatten(0, 1)
nuts_intercepts = nuts_trace["intercepts"].flatten(0, 1)
nuts_sigma = nuts_trace["sigma"].flatten()
nuts_pi = nuts_trace["pi"].flatten()

rows = [
    ("slope 0", est_slopes[0].item(), nuts_slopes[:, 0].mean().item(), nuts_slopes[:, 0].std().item(), true_slopes[0].item()),
    ("slope 1", est_slopes[1].item(), nuts_slopes[:, 1].mean().item(), nuts_slopes[:, 1].std().item(), true_slopes[1].item()),
    ("intercept 0", est_intercepts[0].item(), nuts_intercepts[:, 0].mean().item(), nuts_intercepts[:, 0].std().item(), true_intercepts[0].item()),
    ("intercept 1", est_intercepts[1].item(), nuts_intercepts[:, 1].mean().item(), nuts_intercepts[:, 1].std().item(), true_intercepts[1].item()),
    ("sigma", est_sigma, nuts_sigma.mean().item(), nuts_sigma.std().item(), true_sigma),
    ("pi", est_pi, nuts_pi.mean().item(), nuts_pi.std().item(), true_pi),
]

print(f"{'Parameter':>12} {'SAEM':>10} {'NUTS mean +- sd':>20} {'True':>10}")
print("-" * 56)
for name, em_val, nuts_m, nuts_s, true_val in rows:
    print(f"{name:>12} {em_val:10.3f} {nuts_m:10.3f} +- {nuts_s:<6.3f} {true_val:10.3f}")
print(f"\nRuntime: SAEM {em_seconds:.2f}s | Marginalised NUTS {nuts_seconds:.2f}s")
print(f"SAEM point assignment accuracy: {accuracy:.1%}")


# %%
# Fitted lines and SAEM convergence
# ---------------------------------
# Left: observations coloured by SAEM assignment probability
# :math:`P(z_i = 1 \mid x, y, \hat{\theta})`, with true lines (dashed),
# SAEM point estimates (solid), and NUTS 90% credible bands (shaded).
# Right: expected complete-data log joint over SAEM iterations.

grid = torch.linspace(-2.6, 2.6, 200, dtype=torch.float64)
q = torch.tensor([0.05, 0.95], dtype=torch.float64)

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), layout="constrained")

ax = axes[0]
sc = ax.scatter(
    x.numpy(),
    y.numpy(),
    c=resp.numpy(),
    cmap="coolwarm",
    vmin=0.0,
    vmax=1.0,
    s=26,
    edgecolor="0.25",
    linewidth=0.4,
    zorder=3,
)
fig.colorbar(sc, ax=ax, label=r"SAEM $P(z_i = 1 \mid x, y, \hat{\theta})$")

colors = ["tab:blue", "tab:red"]
for k in range(2):
    y_true_line = true_slopes[k] * grid + true_intercepts[k]
    y_em_line = est_slopes[k] * grid + est_intercepts[k]
    y_nuts_lines = nuts_slopes[:, k : k + 1] * grid.unsqueeze(0) + nuts_intercepts[:, k : k + 1]
    lo, hi = y_nuts_lines.quantile(q, dim=0)
    ax.fill_between(
        grid.numpy(), lo.numpy(), hi.numpy(), color=colors[k], alpha=0.22,
        label=f"NUTS 90% band (line {k})",
    )
    ax.plot(grid.numpy(), y_true_line.numpy(), color=colors[k], ls="--", lw=1.6, alpha=0.85, label=f"True line {k}")
    ax.plot(grid.numpy(), y_em_line.numpy(), color=colors[k], ls="-", lw=2.2, label=f"SAEM line {k}")

ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_title(f"Two-line mixture ({accuracy:.0%} accuracy)")
ax.legend(fontsize="x-small", ncol=2, loc="upper left")

ax = axes[1]
iters = range(1, len(em_result.history) + 1)
ax.plot(iters, em_result.history, color="C0", lw=1.8)
ax.set_xlabel("EM iteration")
ax.set_ylabel(r"Expected log joint $Q(\theta)$")
ax.set_title("SAEM objective history")
ax.grid(True, alpha=0.3)

plt.show()
