r"""
Autoregressive Normalizing Flow Guide
=====================================

A neural autoregressive normalizing flow can be defined inside
``with Guide(model)`` using a :class:`~BayesianDLL.Variational.Group`,
:class:`~BayesianDLL.VariationalParameter` tensors, and deterministic
transforms (:class:`~BayesianDLL.Deterministic.SiLU`,
:class:`~BayesianDLL.Deterministic.Exp`).

Standard normal noise :math:`(\varepsilon_1, \varepsilon_2) \sim \mathcal{N}(0, I_2)`
is mapped to the latent coordinates through a lower-triangular bijection:

.. math::

    x_1 = \mu_1 + \sigma_1 \varepsilon_1, \qquad
    x_2 = \mu_\phi(x_1) + \sigma_\phi(x_1) \varepsilon_2.

Because the transformation is triangular, its log-density
:math:`\log q(x_1, x_2) = \log q(x_1) + \log q(x_2 \mid x_1)` is evaluated
in closed form during ``bbvi``.

The target is a curved 2D banana-shaped posterior:

.. math::

    x_1 \sim \mathcal{N}(0, 2^2), \qquad
    x_2 \mid x_1 \sim \mathcal{N}\!\left(1.2\sqrt{0.5 + x_1^2} - 2,\; 0.35^2\right).

Three guides are compared with :func:`~BayesianDLL.Evaluation.check_diagnostics`:
mean-field Gaussian, full-rank Gaussian, and the autoregressive flow.
"""

import math

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Model, RandomParameter
from BayesianDLL.Variational import Group, Guide, VariationalParameter, bbvi
from BayesianDLL.Deterministic import Exp, SiLU
from BayesianDLL.Distributions import Normal
from BayesianDLL.Distributions.Transforms import LogTransform
from BayesianDLL.Evaluation import check_diagnostics


torch.manual_seed(0)
dtype = torch.float64


# %%
# Target distribution
# -------------------
# ``x2`` follows a U-shaped ridge in ``x1``. Because the joint density is
# normalised (:math:`\log Z = 0`), the ELBO equals :math:`-\mathrm{KL}(q \| p) \le 0`.

with Model() as model:
    x1 = RandomParameter("x1", Normal(0.0, 2.0))
    mu2 = 1.2 * ((0.5 + x1 * x1) ** 0.5) - 2.0
    x2 = RandomParameter("x2", Normal(mu2, 0.35))


# %%
# Autoregressive flow guide
# -------------------------
# Inside ``with Group(["x1", "x2"]):``, ``q_x1`` feeds a one-hidden-layer
# SiLU network that outputs the conditional mean and log-scale of ``x2``.
# Zero-initialising the output weights starts the flow as an axis-aligned
# Gaussian.

hidden_dim = 16
with Guide(model) as flow_guide:
    with Group(["x1", "x2"]):
        loc1 = VariationalParameter("loc1", torch.zeros(1, dtype=dtype))
        scale1 = VariationalParameter("scale1", torch.full((1,), 1.5, dtype=dtype), transform=LogTransform())
        q_x1 = RandomParameter("x1", Normal(loc1, scale1))

        W1 = VariationalParameter("W1", torch.randn(1, hidden_dim, dtype=dtype) * 0.5)
        b1 = VariationalParameter("b1", torch.linspace(-4.0, 4.0, hidden_dim, dtype=dtype))
        W_loc = VariationalParameter("W_loc", torch.zeros(hidden_dim, 1, dtype=dtype))
        b_loc = VariationalParameter("b_loc", torch.zeros(1, dtype=dtype))
        W_ls = VariationalParameter("W_ls", torch.zeros(hidden_dim, 1, dtype=dtype))
        b_ls = VariationalParameter("b_ls", torch.full((1,), math.log(0.4), dtype=dtype))

        h = SiLU("h", q_x1 @ W1 + b1)
        loc2 = h @ W_loc + b_loc
        scale2 = Exp("scale2", h @ W_ls + b_ls)
        RandomParameter("x2", Normal(loc2, scale2))


# %%
# Fitting and diagnostics
# -----------------------
# :func:`~BayesianDLL.Evaluation.check_diagnostics` computes PSIS-VI diagnostics
# for each guide. Both Gaussian guides miss the curved arms (high :math:`\hat{k}`),
# whereas the flow reaches an ELBO near 0 with low :math:`\hat{k}` and high ESS.

guides = {
    "Mean-Field": Guide(model, default_family="mean_field", init_scale=0.5),
    "Full-Rank": Guide(model, default_family="full_rank", init_scale=0.5),
    "Autoregressive Flow": flow_guide,
}

fit_configs = {
    "Mean-Field": dict(n_samples=4, epochs=250, lr=0.05, lrd=0.994),
    "Full-Rank": dict(n_samples=4, epochs=250, lr=0.05, lrd=0.994),
    "Autoregressive Flow": dict(n_samples=4, epochs=450, lr=0.04, lrd=0.995),
}

diagnostics = {}
print(f"{'Guide':<21} {'ELBO':>8} {'log Z (PSIS)':>14} {'k-hat':>8} {'ESS':>8} {'Status':>8}")
print("-" * 73)
for label, guide in guides.items():
    torch.manual_seed(1)
    bbvi(model, guide, verbose=False, **fit_configs[label])
    diag = check_diagnostics(guide, n_samples=1000, seed=0)
    diagnostics[label] = diag
    print(f"{label:<21} {diag.elbo:8.3f} {diag.log_z_psis:14.3f} {diag.khat:8.3f} {diag.ess:8.1f} {diag.status:>8}")


# %%
# Posterior contours and guide draws
# ----------------------------------
# Guide draws overlaid on the exact density contours of the banana posterior.

g1 = torch.linspace(-5.5, 5.5, 200, dtype=torch.float64)
g2 = torch.linspace(-2.5, 5.5, 200, dtype=torch.float64)
X1, X2 = torch.meshgrid(g1, g2, indexing="xy")
mean2 = 1.2 * torch.sqrt(0.5 + X1 ** 2) - 2.0
log_density = (
    -0.5 * (X1 / 2.0) ** 2 - math.log(2.0 * math.sqrt(2.0 * math.pi))
    -0.5 * ((X2 - mean2) / 0.35) ** 2 - math.log(0.35 * math.sqrt(2.0 * math.pi))
)
density = torch.exp(log_density)
levels = torch.tensor([0.05, 0.2, 0.5, 0.8], dtype=torch.float64) * density.max()

colors = {"Mean-Field": "C1", "Full-Rank": "C2", "Autoregressive Flow": "C0"}
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharex=True, sharey=True, layout="constrained")

for ax, (label, diag) in zip(axes, diagnostics.items()):
    s1 = diag.draws["x1"].flatten().numpy()
    s2 = diag.draws["x2"].flatten().numpy()
    ax.scatter(s1, s2, s=8, alpha=0.35, color=colors[label], edgecolors="none", label="guide draws")
    ax.contour(X1.numpy(), X2.numpy(), density.numpy(), levels=levels.numpy(), colors="black", linewidths=1.2)
    ax.set_title(f"{label}\nELBO = {diag.elbo:.2f}, $\\hat{{k}}$ = {diag.khat:.2f} ({diag.status}), ESS = {diag.ess:.0f}")
    ax.set_xlabel("$x_1$")
    ax.set_xlim(-5.5, 5.5)
    ax.set_ylim(-2.5, 5.5)

axes[0].set_ylabel("$x_2$")
fig.suptitle("2D banana posterior: Gaussian guides vs. autoregressive flow", fontsize=12)
plt.show()
