r"""
Comparing EM Variants, MAP, BBVI, and NUTS on a Hierarchical Model
==================================================================

:func:`~BayesianDLL.Variational.em` supports three Expectation-Maximisation
variants—**SAEM** (``method="saem"``), **Monte Carlo EM** (``method="mc"``),
and **Variational EM** (``method="variational"``)—and handles **continuous**
as well as discrete latent variables.

Here we fit a non-conjugate **Poisson–LogNormal hierarchical model** (overdispersed
count data across :math:`J = 50` groups),

.. math::

    \mu \sim \mathcal{N}(0, 2^2), \qquad
    \tau \sim \mathrm{HalfNormal}(1.5), \qquad
    \alpha_j \sim \mathcal{N}(\mu, \tau^2), \qquad
    y_j \sim \mathrm{Poisson}(\exp(\alpha_j)),

using six inference methods on the exact same model:

1. **Joint MAP** (:func:`~BayesianDLL.Variational.find_map`) — maximizes
   :math:`\log p(\mu, \tau, \alpha \mid y)` jointly. Because it ignores
   posterior uncertainty :math:`\mathrm{Var}(\alpha_j \mid y_j)`, it severely
   underestimates the group dispersion :math:`\tau` (Type-I MAP collapse).
2. **SAEM** (:func:`~BayesianDLL.Variational.em`, ``method="saem"``) —
   integrates out :math:`\alpha` in the E-step via MCMC and averages past draws
   with Robbins–Monro weights, recovering the Empirical Bayes (Type-II MAP)
   estimate of :math:`(\mu, \tau)` smoothly.
3. **MCEM** (:func:`~BayesianDLL.Variational.em`, ``method="mc"``) — targets
   the same marginal optimum as SAEM without stochastic-approximation averaging,
   producing visibly noisier M-step trajectories at finite ``e_samples``.
4. **Variational EM** (:func:`~BayesianDLL.Variational.em`,
   ``method="variational"``) — replaces the MCMC E-step with a Gaussian
   variational guide over :math:`\alpha`, trading a small E-step approximation
   bias on skewed small-count groups for smooth, fast ELBO ascent.
5. **Mean-Field BBVI** (:func:`~BayesianDLL.Variational.bbvi`) — fits a full
   joint posterior over :math:`(\mu, \tau, \alpha)` (giving uncertainty on
   :math:`\tau` too), though factorising :math:`q(\tau)\,q(\alpha)` typically
   underestimates the posterior width of :math:`\tau`.
6. **Full NUTS** (:func:`~BayesianDLL.Samplers.sample`) — exact MCMC posterior
   over :math:`(\mu, \tau, \alpha)` (gold-standard reference).
"""

import time

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Deterministic import Exp
from BayesianDLL.Distributions import HalfNormal, Normal, Poisson
from BayesianDLL.Samplers import sample
from BayesianDLL.Variational import Guide, bbvi, em, find_map


torch.manual_seed(7)
dtype = torch.float64


# %%
# Synthetic overdispersed count data
# ----------------------------------
# Low-count Poisson–LogNormal groups produce skewed per-group posteriors
# p(alpha_j | y_j, mu, tau) and substantial latent variance, making the
# contrast between Joint MAP, EM, BBVI, and NUTS stark.

n_groups = 50
true_mu = 0.25
true_tau = 0.85

true_alpha = true_mu + true_tau * torch.randn(n_groups, dtype=dtype)
y_obs = torch.poisson(torch.exp(true_alpha))
print(f"Observed counts: min={int(y_obs.min())}, median={float(y_obs.median()):.0f}, max={int(y_obs.max())}, zeros={int((y_obs == 0).sum())}/{n_groups}")


def build_model():
    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 2.0), initial_value=torch.tensor([0.0], dtype=dtype))
        tau = RandomParameter("tau", HalfNormal(1.5), initial_value=torch.tensor([0.7], dtype=dtype))
        with plate("groups", n_groups):
            alpha = RandomParameter("alpha", Normal(mu, tau), shape=(), initial_value=torch.zeros(n_groups, dtype=dtype))
            rate = Exp("rate", alpha)
            ObservedParameter("y", Poisson(rate), y_obs)
    return model


# %%
# Fitting all six methods
# -----------------------

timings = {}

# 1. Joint MAP over (mu, tau, alpha)
t0 = time.perf_counter()
m_map = build_model()
map_res = find_map(m_map, lr=0.04, epochs=500, verbose=False)
timings["Joint MAP"] = time.perf_counter() - t0

# 2. SAEM (Stochastic Approximation EM)
t0 = time.perf_counter()
m_saem = build_model()
saem_res = em(
    m_saem, latents=["alpha"], method="saem",
    n_iters=45, e_samples=16, e_warmup=40, m_steps=10, m_lr=0.06,
    saem_power=0.7, seed=0, verbose=False,
)
timings["SAEM"] = time.perf_counter() - t0

# 3. MCEM (Monte Carlo EM — same e_samples, no Robbins–Monro averaging)
t0 = time.perf_counter()
m_mcem = build_model()
mcem_res = em(
    m_mcem, latents=["alpha"], method="mc",
    n_iters=45, e_samples=16, e_warmup=40, m_steps=10, m_lr=0.06,
    seed=1, verbose=False,
)
timings["MCEM"] = time.perf_counter() - t0

# 4. Variational EM (Gaussian E-step guide + M-step over globals)
t0 = time.perf_counter()
m_vem = build_model()
vem_res = em(
    m_vem, latents=["alpha"], method="variational",
    n_iters=45, e_epochs=15, e_lr=0.06, e_samples=8, m_steps=10, m_lr=0.06,
    seed=2, verbose=False,
)
timings["Variational EM"] = time.perf_counter() - t0

# 5. Mean-Field BBVI over all parameters (mu, tau, alpha)
t0 = time.perf_counter()
m_vi = build_model()
guide_mf = Guide(m_vi, default_family="mean_field", init_scale=0.1)
bbvi(m_vi, guide_mf, n_samples=8, epochs=600, lr=0.03, lrd=0.997, verbose=False)
vi_trace = guide_mf.sample(600, n_chains=2)
timings["Mean-Field BBVI"] = time.perf_counter() - t0

# 6. Full NUTS (gold-standard exact posterior)
t0 = time.perf_counter()
m_nuts = build_model()
nuts_trace = sample(
    250, 200, n_chains=2, model=m_nuts, sampler="nuts",
    max_depth=6, init_scale=0.2, chain_method="vectorized",
    log_likelihood=False, progress_bar=False, check_convergence=False, seed=3,
)
timings["NUTS (exact)"] = time.perf_counter() - t0


# %%
# Quantitative summary
# --------------------

nuts_mu = nuts_trace["mu"].reshape(-1)
nuts_tau = nuts_trace["tau"].reshape(-1)
nuts_alpha = nuts_trace["alpha"].flatten(0, 1)

vi_mu = vi_trace["mu"].reshape(-1)
vi_tau = vi_trace["tau"].reshape(-1)
vi_alpha = vi_trace["alpha"].flatten(0, 1)

alpha_rmse = lambda est: torch.sqrt(((est - true_alpha) ** 2).mean()).item()

print(f"{'Method':<18} {'Time (s)':>8} {'mu est':>14} {'tau est':>16} {'alpha RMSE':>12}")
print("-" * 74)
print(f"{'Truth':<18} {'—':>8} {true_mu:14.3f} {true_tau:16.3f} {'0.000':>12}")
print(f"{'Joint MAP':<18} {timings['Joint MAP']:8.2f} {map_res['mu'].item():14.3f} {map_res['tau'].item():16.3f} {alpha_rmse(map_res['alpha']):12.3f}")
print(f"{'SAEM':<18} {timings['SAEM']:8.2f} {saem_res['mu'].item():14.3f} {saem_res['tau'].item():16.3f} {alpha_rmse(saem_res.latent_means['alpha']):12.3f}")
print(f"{'MCEM':<18} {timings['MCEM']:8.2f} {mcem_res['mu'].item():14.3f} {mcem_res['tau'].item():16.3f} {alpha_rmse(mcem_res.latent_means['alpha']):12.3f}")
print(f"{'Variational EM':<18} {timings['Variational EM']:8.2f} {vem_res['mu'].item():14.3f} {vem_res['tau'].item():16.3f} {alpha_rmse(vem_res.latent_means['alpha']):12.3f}")
print(f"{'Mean-Field BBVI':<18} {timings['Mean-Field BBVI']:8.2f} {vi_mu.mean().item():7.3f}±{vi_mu.std().item():.3f} {vi_tau.mean().item():9.3f}±{vi_tau.std().item():.3f} {alpha_rmse(vi_alpha.mean(0)):12.3f}")
print(f"{'NUTS (exact)':<18} {timings['NUTS (exact)']:8.2f} {nuts_mu.mean().item():7.3f}±{nuts_mu.std().item():.3f} {nuts_tau.mean().item():9.3f}±{nuts_tau.std().item():.3f} {alpha_rmse(nuts_alpha.mean(0)):12.3f}")


# %%
# Visualising the differences across all six methods
# --------------------------------------------------
# Panel 1: Posterior of group dispersion tau (NUTS vs. Mean-Field BBVI) with
#          point estimates from Joint MAP, SAEM, MCEM, and Variational EM.
# Panel 2: EM objective convergence — SAEM vs. MCEM vs. Variational EM.
# Panel 3: Group random-effect recovery alpha_j (Joint MAP over-shrinks vs.
#          SAEM and NUTS).

fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), layout="constrained")

# Panel 1: Hyperparameter tau posterior & point estimates
ax = axes[0]
ax.hist(nuts_tau.numpy(), bins=30, density=True, alpha=0.35, color="C0", label=f"NUTS (sd={nuts_tau.std().item():.2f})")
ax.hist(vi_tau.numpy(), bins=30, density=True, histtype="step", lw=2.2, color="C2", label=f"Mean-Field BBVI (sd={vi_tau.std().item():.2f})")
ax.axvline(true_tau, color="black", ls="--", lw=1.6, label=f"True $\\tau = {true_tau:.2f}$")
ax.axvline(map_res["tau"].item(), color="C3", ls="-", lw=2.2, label=f"Joint MAP ({map_res['tau'].item():.2f})")
ax.axvline(saem_res["tau"].item(), color="C1", ls="-", lw=2.2, label=f"SAEM ({saem_res['tau'].item():.2f})")
ax.axvline(mcem_res["tau"].item(), color="C4", ls=":", lw=2.2, label=f"MCEM ({mcem_res['tau'].item():.2f})")
ax.axvline(vem_res["tau"].item(), color="C5", ls="-.", lw=2.0, label=f"Var. EM ({vem_res['tau'].item():.2f})")
ax.set_title(r"Group dispersion $\tau$: MAP collapse vs. EM, VI & NUTS")
ax.set_xlabel(r"$\tau$")
ax.set_ylabel("Density")
ax.legend(fontsize=7.5, loc="upper left")

# Panel 2: EM convergence histories (SAEM/MCEM expected log joint vs. Variational EM ELBO)
ax = axes[1]
iters = range(1, len(saem_res.history) + 1)
l1, = ax.plot(iters, saem_res.history, color="C1", lw=2.2, label=f"SAEM ({timings['SAEM']:.1f}s)")
l2, = ax.plot(iters, mcem_res.history, color="C4", lw=1.4, alpha=0.85, label=f"MCEM ({timings['MCEM']:.1f}s)")
ax.set_title("EM convergence trajectories")
ax.set_xlabel("EM iteration")
ax.set_ylabel("Expected complete-data log joint (SAEM / MCEM)")
ax.grid(alpha=0.25)

ax_r = ax.twinx()
l3, = ax_r.plot(iters, vem_res.history, color="C5", lw=2.0, ls="-.", label=f"Variational EM ELBO ({timings['Variational EM']:.1f}s)")
ax_r.set_ylabel("ELBO (Variational EM, includes $H[q]$)", color="C5")
ax_r.tick_params(axis="y", labelcolor="C5")
ax.legend(handles=[l1, l2, l3], fontsize=8, loc="lower right")

# Panel 3: Group effects alpha_j sorted by true value (showing MAP over-shrinkage)
ax = axes[2]
order = torch.argsort(true_alpha)
idx = torch.arange(n_groups)
nuts_lo, nuts_med, nuts_hi = nuts_alpha[:, order].quantile(torch.tensor([0.05, 0.5, 0.95], dtype=dtype), dim=0)
ax.fill_between(idx.numpy(), nuts_lo.numpy(), nuts_hi.numpy(), color="C0", alpha=0.22, label="NUTS 90% CI")
ax.plot(idx.numpy(), nuts_med.numpy(), color="C0", lw=1.6, label="NUTS median")
ax.plot(idx.numpy(), saem_res.latent_means["alpha"][order].numpy(), "o", ms=3.5, color="C1", label="SAEM E-step mean")
ax.plot(idx.numpy(), map_res["alpha"][order].numpy(), "x", ms=4.5, color="C3", label="Joint MAP (over-shrunk)")
ax.plot(idx.numpy(), true_alpha[order].numpy(), "k--", lw=1.1, alpha=0.7, label=r"True $\alpha_j$")
ax.set_title(r"Group random effects $\alpha_j$ (sorted)")
ax.set_xlabel("Group index (sorted by true $\\alpha_j$)")
ax.set_ylabel(r"$\alpha_j$")
ax.legend(fontsize=7.5, loc="upper left")

fig.suptitle("Poisson–LogNormal Hierarchical Model: EM Variants vs. MAP, BBVI, and NUTS", fontsize=12.5)
plt.show()
