"""
Sum-to-Zero ANOVA with ZeroSumNormal
====================================

In a hierarchical group-effects (one-way ANOVA) model,

.. math::

    y_{ij} \\sim \\mathcal{N}(\\mu + \\alpha_j, \\sigma_y^2),

the likelihood depends only on the sum :math:`\\mu + \\alpha_j`. Shifting the
grand mean by any constant :math:`c` while subtracting :math:`c` from every
group effect leaves every cell mean unchanged:

.. math::

    (\\mu, \\alpha_j) \\mapsto (\\mu + c, \\alpha_j - c).

With unconstrained ``Normal(0, tau)`` priors on :math:`\\alpha_j` and a wide
prior on :math:`\\mu`, this additive non-identifiability creates a strong
posterior ridge between :math:`\\mu` and the average of :math:`\\alpha`: NUTS
takes correlated steps, effective sample sizes drop, and individual group
deviations inherit inflated marginal uncertainty.

``ZeroSumNormal`` constrains :math:`\\sum_{j=1}^K \\alpha_j = 0` exactly via the
isometric Helmert transform :class:`~BayesianDLL.Distributions.Transforms.SumToZeroTransform`.
This eliminates the redundant degree of freedom: :math:`\\mu` becomes the true
grand mean, the correlation between :math:`\\mu` and :math:`\\alpha` vanishes,
and the sampler mixes cleanly with much higher effective sample size.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Distributions import HalfNormal, Normal, ZeroSumNormal
from BayesianDLL.Distributions.Transforms import SumToZeroTransform
from BayesianDLL.Evaluation import check_diagnostics, effective_sample_size


torch.manual_seed(17)

n_groups, per_group = 6, 12
true_mu = 5.0
true_alpha = torch.tensor([-1.8, -0.9, -0.2, 0.4, 1.0, 1.5], dtype=torch.float64)
true_sigma_y = 0.6

group = torch.arange(n_groups).repeat_interleave(per_group)
y = true_mu + true_alpha[group] + true_sigma_y * torch.randn(len(group), dtype=torch.float64)


# %%
# Unconstrained vs ZeroSumNormal models
# -------------------------------------
# Both models share the same priors on ``mu``, ``tau``, and ``sigma_y`` and
# differ only in whether ``alpha`` is unconstrained ``Normal(0, tau)`` or
# constrained with ``ZeroSumNormal(tau)``.

def build_model(zero_sum: bool):
    with Model() as model:
        group_data = Data("group", group)
        mu = RandomParameter("mu", Normal(0.0, 10.0))
        tau = RandomParameter("tau", HalfNormal(2.0))
        prior = ZeroSumNormal(tau) if zero_sum else Normal(0.0, tau)
        alpha = RandomParameter("alpha", prior, shape=(n_groups,))
        sigma_y = RandomParameter("sigma_y", HalfNormal(1.5))

        with plate("observations", len(y)):
            mean = mu + alpha[group_data]
            ObservedParameter("y", Normal(mean, sigma_y), y)
    return model


sample_opts = dict(n_samples=200, warmup_length=150, n_chains=2, delta=0.85,
                   chain_method="vectorized", progress_bar=False, seed=4)
results = {
    "Unconstrained Normal": build_model(zero_sum=False).sample(**sample_opts),
    "ZeroSumNormal": build_model(zero_sum=True).sample(**sample_opts),
}


# %%
# Posterior geometry, ESS, and Helmert invariance
# -----------------------------------------------
# ``SumToZeroTransform`` maps between ``R^{K-1}`` and the zero-sum hyperplane
# in ``R^K``; every posterior draw of ``alpha`` sums to zero up to floating-point
# precision, breaking the ridge with ``mu``.

helmert = SumToZeroTransform()
ess_by_model = {}
for label, res in results.items():
    mu_flat = res["mu"].reshape(-1)
    alpha_flat = res["alpha"].reshape(-1, n_groups)
    corr = torch.corrcoef(torch.stack([mu_flat, alpha_flat[:, 0]]))[0, 1].item()
    ess = effective_sample_size(res.trace, method="bulk")
    ess_by_model[label] = ess
    diag = check_diagnostics(res)
    print(f"\n{label}: {diag}")
    print(f"  corr(mu, alpha_0) = {corr:+.3f}, max |sum alpha| = {alpha_flat.sum(-1).abs().max().item():.2e}")
    print(f"  bulk ESS(mu) = {ess['mu'].item():.0f}, min bulk ESS(alpha) = {ess['alpha'].min().item():.0f}")

zs_alpha = results["ZeroSumNormal"]["alpha"]
zs_helmert = helmert.forward(zs_alpha)
roundtrip_err = (helmert.inverse(zs_helmert) - zs_alpha).abs().max().item()
print(f"\nSumToZeroTransform round-trip error: {roundtrip_err:.2e}")


# %%
# Diagnostic comparison
# ---------------------
# Left: joint posterior of ``(mu, alpha_0)`` showing the ridge under the
# unconstrained prior and its removal under ``ZeroSumNormal``. Centre: bulk ESS
# per parameter. Right: recovered zero-sum group deviations.

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), layout="constrained")
colors = {"Unconstrained Normal": "C1", "ZeroSumNormal": "C0"}

ax = axes[0]
for label, res in results.items():
    ax.scatter(res["mu"].reshape(-1), res["alpha"][..., 0].reshape(-1),
               s=6, alpha=0.35, color=colors[label], label=label)
ax.axvline(true_mu, color="black", linestyle="--", lw=1, label="true value")
ax.axhline(true_alpha[0].item(), color="black", linestyle="--", lw=1)
ax.set(xlabel=r"grand mean $\mu$", ylabel=r"group 0 deviation $\alpha_0$",
       title="Eliminating additive non-identifiability")
ax.legend(fontsize="small", frameon=False)

ax = axes[1]
names = ["mu"] + [f"alpha[{j}]" for j in range(n_groups)]
x_pos = torch.arange(len(names), dtype=torch.float64)
width = 0.38
for offset, label in ((-width / 2, "Unconstrained Normal"), (width / 2, "ZeroSumNormal")):
    ess = ess_by_model[label]
    vals = [ess["mu"].item()] + ess["alpha"].tolist()
    ax.bar(x_pos + offset, vals, width=width, color=colors[label], alpha=0.85, label=label)
ax.set_xticks(x_pos, names, rotation=25)
ax.set(ylabel="Bulk ESS", title="Sampling efficiency (bulk ESS)")
ax.legend(fontsize="small", frameon=False)

ax = axes[2]
pos = torch.arange(n_groups, dtype=torch.float64)
q = torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)
for offset, label in ((-0.14, "Unconstrained Normal"), (0.14, "ZeroSumNormal")):
    draws = results[label]["alpha"].reshape(-1, n_groups)
    lo, med, hi = draws.quantile(q, dim=0)
    ax.errorbar(pos + offset, med, yerr=torch.stack([med - lo, hi - med]),
                fmt="o", color=colors[label], capsize=3, label=label)
ax.scatter(pos, true_alpha, marker="x", s=55, color="black", zorder=4, label="true deviation")
ax.axhline(0.0, color="grey", linestyle=":", lw=1)
ax.set_xticks(pos, [f"G{j}" for j in range(n_groups)])
ax.set(xlabel="group", ylabel=r"group effect $\alpha_j$", title="Group effects (90% intervals)")
ax.legend(fontsize="small", frameon=False)

plt.show()
