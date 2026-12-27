r"""
Bayesian Optimization: Analytic vs. Monte Carlo Acquisition Functions
=====================================================================

Bayesian Optimization relies on an **acquisition function** to convert a
probabilistic surrogate posterior into the next query point. When the surrogate
is an :class:`~BayesianDLL.GP.ExactGP` with Gaussian noise, classic
acquisitions have closed-form **analytic** formulas. With non-Gaussian
likelihoods (such as :class:`~BayesianDLL.Distributions.Poisson` counts or
:class:`~BayesianDLL.Distributions.Bernoulli` outcomes) or transformed
objectives, analytic formulas disappear—whereas **Monte Carlo (MC)**
acquisitions work identically on posterior function draws from *any* model.

This example has two parts:

1. **Gaussian ExactGP (Analytic vs. Monte Carlo):** Compares analytic and MC
   implementations of **Probability of Improvement (PI)**, **Expected
   Improvement (EI)**, **Upper Confidence Bound (UCB)**, **Knowledge Gradient
   (KG)** (one-step lookahead value of information), and **Thompson Sampling
   (TS)**—verifying their agreement on a fixed snapshot and benchmarking all of
   them in closed-loop optimization.
2. **Non-Gaussian Poisson BO with Hilbert-Space ``LatentGP``:** Uses
   ``LatentGP(..., n_basis=20)`` + ``Poisson(Exp(f))`` +
   :func:`~BayesianDLL.Variational.laplace` + :meth:`~BayesianDLL.Model.evaluate`
   to maximize an unknown event rate from noisy integer counts using MC-EI,
   MC-PI, and Thompson Sampling.
"""

# sphinx_gallery_thumbnail_number = 1

import math

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Exp
from BayesianDLL.Distributions import Normal, Poisson
from BayesianDLL.GP import ConstantMean, ExactGP, LatentGP, Matern52
from BayesianDLL.Variational import laplace


torch.manual_seed(0)
dtype = torch.float64


# %%
# Analytic and Monte Carlo acquisition functions
# ----------------------------------------------
# Every analytic formula uses the Gaussian posterior moments ``(mu, sigma)``
# (and posterior covariance ``cov`` for Knowledge Gradient). Every MC formula
# operates directly on joint posterior function draws ``draws`` of shape
# ``(S, M)``.

_std_normal = torch.distributions.Normal(0.0, 1.0)


def pi_analytic(mu, std, best_y, xi=0.15):
    z = (mu - best_y - xi) / std.clamp(min=1e-9)
    return torch.where(std > 1e-9, _std_normal.cdf(z), torch.zeros_like(mu))


def pi_mc(draws, best_y, xi=0.15):
    return (draws > (best_y + xi)).to(draws.dtype).mean(dim=0)


def ei_analytic(mu, std, best_y, xi=0.15):
    std_safe = std.clamp(min=1e-9)
    imp = mu - best_y - xi
    z = imp / std_safe
    ei = imp * _std_normal.cdf(z) + std_safe * torch.exp(_std_normal.log_prob(z))
    return torch.where(std > 1e-9, ei, torch.zeros_like(mu))


def ei_mc(draws, best_y, xi=0.15):
    return torch.clamp(draws - best_y - xi, min=0.0).mean(dim=0)


def ucb_analytic(mu, std, beta=2.0):
    return mu + beta * std


def ucb_mc(draws, beta=2.0):
    # Reparameterized MC-UCB: mu + beta * sqrt(pi / 2) * E[|f - mu|]
    mu = draws.mean(dim=0)
    return mu + beta * math.sqrt(math.pi / 2.0) * (draws - mu).abs().mean(dim=0)


def knowledge_gradient_exact_1d(mu, cov, obs_var=1e-4, n_quad=128):
    """One-step Knowledge Gradient via normal-quantile quadrature over fantasy Z."""
    # Stratified standard-normal quantiles give near-exact integration of E_Z[max(mu + sigma_tilde * Z)]
    u = (torch.arange(n_quad, dtype=mu.dtype) + 0.5) / n_quad
    z = _std_normal.icdf(u)  # (K,)
    denom = (cov.diagonal() + obs_var).clamp(min=1e-12).sqrt()  # (M,)
    sigma_tilde = cov / denom.unsqueeze(0)  # (M_prime, M_cand)
    # Fantasy posterior means: (M_cand, M_prime, K)
    fantasy_mu = mu.unsqueeze(0).unsqueeze(-1) + sigma_tilde.T.unsqueeze(-1) * z.view(1, 1, -1)
    best_after = fantasy_mu.max(dim=1).values.mean(dim=-1)  # (M_cand,)
    return torch.clamp(best_after - mu.max(), min=0.0)


def knowledge_gradient_mc(draws, obs_var=1e-4, n_fantasies=128, generator=None):
    """Monte Carlo Knowledge Gradient using posterior draws to estimate Cov(f)."""
    mu = draws.mean(dim=0)
    centered = draws - mu
    cov = (centered.T @ centered) / max(draws.shape[0] - 1, 1)
    half = n_fantasies // 2
    z_half = torch.randn(half, dtype=draws.dtype, generator=generator)
    z = torch.cat([z_half, -z_half])  # antithetic variates for low-variance MC-KG
    denom = (cov.diagonal() + obs_var).clamp(min=1e-12).sqrt()
    sigma_tilde = cov / denom.unsqueeze(0)
    fantasy_mu = mu.unsqueeze(0).unsqueeze(-1) + sigma_tilde.T.unsqueeze(-1) * z.view(1, 1, -1)
    best_after = fantasy_mu.max(dim=1).values.mean(dim=-1)
    return torch.clamp(best_after - mu.max(), min=0.0)


# %%
# Part 1: Gaussian ExactGP — Analytic vs. Monte Carlo Acquisitions
# ----------------------------------------------------------------
# Multimodal 1D objective on ``[0, 1]`` with two decoy local peaks near
# ``x = 0.18`` and ``x = 0.48`` and a higher global maximum near ``x = 0.78``.

def objective(x):
    return (
        1.1 * torch.exp(-((x - 0.18) / 0.10) ** 2)
        + 1.35 * torch.exp(-((x - 0.48) / 0.11) ** 2)
        + 2.4 * torch.exp(-((x - 0.78) / 0.10) ** 2)
        - 0.3 * x
    )


grid = torch.linspace(0.0, 1.0, 120, dtype=dtype)
y_true = objective(grid)
true_max = float(y_true.max())


def fit_exact_gp(x_obs, y_obs, x_cand, n_draws=600):
    with Model() as gp_model:
        x_in = Data("x_in", x_obs)
        log_ls = RandomParameter("log_ls", Normal(math.log(0.14), 0.45), initial_value=torch.tensor([math.log(0.14)], dtype=dtype))
        log_var = RandomParameter("log_var", Normal(math.log(1.0), 0.8), initial_value=torch.tensor([0.0], dtype=dtype))
        mean_c = RandomParameter("mean_c", Normal(0.5, 1.0), initial_value=torch.tensor([float(y_obs.mean())], dtype=dtype))
        kernel = Matern52(lengthscale=Exp("ls", log_ls), variance=Exp("var", log_var))
        gp = ExactGP("gp", x_in, kernel, noise_variance=1e-4, mean=ConstantMean(mean_c))
        ObservedParameter("y", gp, y_obs)

    gp_model.find_map(lr=0.08, epochs=90, verbose=False)
    # Exact analytical posterior moments via Cholesky solve
    means, covs = gp.predictive(None, y_obs, x_cand, return_moments=True)
    mu = means[0]
    cov = covs[0]
    std = cov.diagonal().clamp(min=0.0).sqrt()
    # Joint posterior draws for Monte Carlo acquisitions
    draws = gp.predictive(None, y_obs, x_cand, n_samples=n_draws)[0]
    return draws, mu, std, cov


# Snapshot comparison at 5 initial observations
x_init = torch.tensor([0.05, 0.22, 0.46, 0.62, 0.96], dtype=dtype)
y_init = objective(x_init)
draws_snap, mu_snap, std_snap, cov_snap = fit_exact_gp(x_init, y_init, grid, n_draws=1200)
best_snap = float(y_init.max())

acq_pi_a = pi_analytic(mu_snap, std_snap, best_snap, xi=0.05)
acq_pi_m = pi_mc(draws_snap, best_snap, xi=0.05)
acq_ei_a = ei_analytic(mu_snap, std_snap, best_snap, xi=0.05)
acq_ei_m = ei_mc(draws_snap, best_snap, xi=0.05)
acq_ucb_a = ucb_analytic(mu_snap, std_snap, beta=2.2)
acq_ucb_m = ucb_mc(draws_snap, beta=2.2)
acq_kg_a = knowledge_gradient_exact_1d(mu_snap, cov_snap, obs_var=1e-4)
acq_kg_m = knowledge_gradient_mc(draws_snap, obs_var=1e-4, n_fantasies=128, generator=torch.Generator().manual_seed(0))
ts_argmax = draws_snap.argmax(dim=1)
ts_prob = torch.bincount(ts_argmax, minlength=grid.numel()).to(dtype) / draws_snap.shape[0]

print("Snapshot max absolute difference (Analytic vs. MC):")
print(f"  PI  : {(acq_pi_a - acq_pi_m).abs().max().item():.4f}")
print(f"  EI  : {(acq_ei_a - acq_ei_m).abs().max().item():.4f}")
print(f"  UCB : {(acq_ucb_a - acq_ucb_m).abs().max().item():.4f}")
print(f"  KG  : {(acq_kg_a - acq_kg_m).abs().max().item():.4f}")


# %%
# Closed-loop benchmark across all acquisition strategies
# -------------------------------------------------------

def run_bo(strategy, n_iters=9, seed=0):
    x_obs = torch.tensor([0.05, 0.22, 0.46, 0.96], dtype=dtype)
    y_obs = objective(x_obs)
    gen = torch.Generator().manual_seed(seed)
    history = [float(y_obs.max())]

    for _ in range(n_iters):
        draws, mu, std, cov = fit_exact_gp(x_obs, y_obs, grid, n_draws=400)
        best_y = float(y_obs.max())
        if strategy == "EI (analytic)":
            score = ei_analytic(mu, std, best_y, xi=0.05)
        elif strategy == "EI (MC)":
            score = ei_mc(draws, best_y, xi=0.05)
        elif strategy == "PI (analytic)":
            score = pi_analytic(mu, std, best_y, xi=0.05)
        elif strategy == "UCB (beta=2.2)":
            score = ucb_analytic(mu, std, beta=2.2)
        elif strategy == "Knowledge Gradient (MC)":
            score = knowledge_gradient_mc(draws, obs_var=1e-4, n_fantasies=128, generator=gen)
        elif strategy == "Thompson Sampling (MC)":
            pick = int(torch.randint(0, draws.shape[0], (1,), generator=gen))
            score = draws[pick]
        else:
            raise ValueError(strategy)

        idx = int(score.argmax())
        x_next = grid[idx : idx + 1]
        y_next = objective(x_next)
        x_obs = torch.cat([x_obs, x_next])
        y_obs = torch.cat([y_obs, y_next])
        history.append(float(y_obs.max()))
    return history


strategies = [
    ("EI (analytic)", "C0", "-"),
    ("EI (MC)", "C0", "--"),
    ("PI (analytic)", "C3", "-."),
    ("UCB (beta=2.2)", "C2", "-"),
    ("Knowledge Gradient (MC)", "C4", "-"),
    ("Thompson Sampling (MC)", "C1", ":"),
]
bo_histories = {}
for name, _, _ in strategies:
    bo_histories[name] = run_bo(name, n_iters=9, seed=1)
    print(f"Gaussian BO | {name:<25}: best = {bo_histories[name][-1]:.3f} (true {true_max:.3f})")

fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), layout="constrained")

# Panel 1: GP surrogate + Thompson sampling argmax density
ax = axes[0, 0]
ax.fill_between(grid.numpy(), (mu_snap - 2 * std_snap).numpy(), (mu_snap + 2 * std_snap).numpy(), color="C0", alpha=0.22, label=r"GP $\pm 2\sigma$")
ax.plot(grid.numpy(), mu_snap.numpy(), color="C0", lw=2.0, label="GP mean")
ax.plot(grid.numpy(), y_true.numpy(), "k--", lw=1.2, label="true $f(x)$")
ax.scatter(x_init.numpy(), y_init.numpy(), s=36, color="black", zorder=4, label="observed")
ts_norm = ts_prob / ts_prob.max().clamp(min=1e-9)
ax.fill_between(grid.numpy(), -1.5, -1.5 + 0.85 * ts_norm.numpy(), color="C1", alpha=0.35, label="Thompson argmax density")
ax.set(title="ExactGP snapshot & Thompson Sampling density", xlabel="$x$", ylabel="$f(x)$", ylim=(-1.6, 3.0))
ax.legend(fontsize=7.5, loc="upper left", ncol=2)

# Panel 2: Analytic vs. MC overlay for PI and EI (normalized)
ax = axes[0, 1]
for label, ana, mc, col in [
    ("EI", acq_ei_a, acq_ei_m, "C0"),
    ("PI", acq_pi_a, acq_pi_m, "C3"),
]:
    scale = ana.max().clamp(min=1e-9)
    ax.plot(grid.numpy(), (ana / scale).numpy(), color=col, lw=2.2, label=f"{label} (analytic)")
    ax.plot(grid.numpy(), (mc / scale).numpy(), color=col, ls="--", lw=1.8, alpha=0.85, label=f"{label} (MC, 1200 draws)")
ax.set(title="Analytic vs. Monte Carlo: PI and EI", xlabel="$x$", ylabel="Normalized acquisition")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

# Panel 3: Knowledge Gradient (exact quadrature vs. MC) & UCB
ax = axes[1, 0]
kg_scale = acq_kg_a.max().clamp(min=1e-9)
ax.plot(grid.numpy(), (acq_kg_a / kg_scale).numpy(), color="C4", lw=2.2, label="Knowledge Gradient (quadrature)")
ax.plot(grid.numpy(), (acq_kg_m / kg_scale).numpy(), color="C4", ls="--", lw=1.6, alpha=0.85, label="Knowledge Gradient (MC, 128 antithetic)")
ucb_shift = acq_ucb_a - acq_ucb_a.min()
ucb_scale = ucb_shift.max().clamp(min=1e-9)
ax.plot(grid.numpy(), (ucb_shift / ucb_scale).numpy(), color="C2", lw=2.0, label=r"UCB ($\beta=2.2$, analytic)")
ax.plot(grid.numpy(), ((acq_ucb_m - acq_ucb_a.min()) / ucb_scale).numpy(), color="C2", ls="--", lw=1.5, alpha=0.85, label=r"UCB ($\beta=2.2$, MC)")
ax.set(title="Lookahead Knowledge Gradient & UCB", xlabel="$x$", ylabel="Normalized acquisition")
ax.legend(fontsize=7.5)
ax.grid(alpha=0.25)

# Panel 4: Closed-loop optimization convergence
ax = axes[1, 1]
steps = list(range(len(next(iter(bo_histories.values())))))
ax.axhline(true_max, color="black", ls="--", lw=1.2, label=f"global optimum ({true_max:.2f})")
for name, col, ls in strategies:
    ax.plot(steps, bo_histories[name], color=col, ls=ls, lw=2.0, marker="o", ms=4, label=name)
ax.set(title="Closed-loop BO convergence (4 initial + 9 queries)", xlabel="BO iteration", ylabel="Best observed $f(x)$")
ax.legend(fontsize=7.5, loc="lower right")
ax.grid(alpha=0.25)

fig.suptitle("Part 1: Analytic vs. Monte Carlo Acquisition Functions on ExactGP", fontsize=12.5)
plt.show()


# %%
# Part 2: Non-Gaussian Poisson BO with Hilbert-Space LatentGP
# -----------------------------------------------------------
# When observations are noisy counts ``y ~ Poisson(rate(x))`` with
# ``rate(x) = exp(f(x))``, the posterior of ``rate(x)`` is skewed and
# non-Gaussian, so analytic Gaussian EI/PI do not apply. Using a Hilbert-space
# ``LatentGP(..., n_basis=18)`` + ``laplace`` + ``model.evaluate`` produces
# posterior draws of ``rate(x)`` directly for MC-EI, MC-PI, and Thompson
# Sampling.

def true_log_rate(x):
    return 1.2 + 1.45 * torch.exp(-((x - 0.72) / 0.14) ** 2) + 0.85 * torch.exp(-((x - 0.24) / 0.13) ** 2)


true_rate_grid = torch.exp(true_log_rate(grid))
peak_x = float(grid[true_rate_grid.argmax()])
peak_rate = float(true_rate_grid.max())


def fit_poisson_hilbert_gp(x_obs, y_obs, x_cand, n_basis=18, n_draws=400):
    with Model() as gp_model:
        x_in = Data("x_in", x_obs)
        log_ls = RandomParameter("log_ls", Normal(math.log(0.18), 0.35), initial_value=torch.tensor([math.log(0.18)], dtype=dtype))
        log_var = RandomParameter("log_var", Normal(math.log(0.6), 0.45), initial_value=torch.tensor([math.log(0.6)], dtype=dtype))
        mean_c = RandomParameter("mean_c", Normal(1.5, 1.0), initial_value=torch.tensor([1.5], dtype=dtype))

        kernel = Matern52(lengthscale=Exp("ls", log_ls), variance=Exp("var", log_var))
        f = LatentGP("f", x_in, kernel, mean=ConstantMean(mean_c), n_basis=n_basis, boundary_factor=1.8)
        rate = Exp("rate", f)
        ObservedParameter("y", Poisson(rate), y_obs)

    # Laplace posterior over the basis weights (plus hyperparameters)
    post = laplace(gp_model, epochs=120, lr=0.05, newton_steps=8, hessian="ggn", verbose=False)
    draws = post.sample(n_draws)
    cand_rates = gp_model.evaluate(rate, draws, data={x_in: x_cand}).squeeze(0)
    obs_rates = gp_model.evaluate(rate, draws, data={x_in: x_obs}).squeeze(0)
    return cand_rates, obs_rates


gen_pois = torch.Generator().manual_seed(3)
x_p = torch.tensor([0.0, 0.25, 0.50, 1.0], dtype=dtype)
y_p = torch.poisson(torch.exp(true_log_rate(x_p)), generator=gen_pois)

n_pois_iters = 12
pois_best_true_rate = [float(torch.exp(true_log_rate(x_p)).max())]
for step in range(1, n_pois_iters + 1):
    cand_rates, obs_rates = fit_poisson_hilbert_gp(x_p, y_p, grid)
    # Compare against the best posterior-mean latent rate (robust to count noise)
    best_latent = float(obs_rates.mean(dim=0).max())
    score = ei_mc(cand_rates, best_latent, xi=0.15)
    idx = int(score.argmax())
    x_next = grid[idx : idx + 1]
    y_next = torch.poisson(torch.exp(true_log_rate(x_next)), generator=gen_pois)
    x_p = torch.cat([x_p, x_next])
    y_p = torch.cat([y_p, y_next])
    pois_best_true_rate.append(float(torch.exp(true_log_rate(x_p)).max()))

# Final posterior snapshot after 12 Poisson BO iterations
cand_rates, obs_rates = fit_poisson_hilbert_gp(x_p, y_p, grid, n_draws=600)
best_latent = float(obs_rates.mean(dim=0).max())
p_ei = ei_mc(cand_rates, best_latent, xi=0.15)
p_pi = pi_mc(cand_rates, best_latent, xi=0.15)
p_ts = torch.bincount(cand_rates.argmax(dim=1), minlength=grid.numel()).to(dtype) / cand_rates.shape[0]
print(f"\nPoisson Hilbert-GP BO: best queried true rate = {pois_best_true_rate[-1]:.2f} / {peak_rate:.2f} (peak at x={peak_x:.2f})")

fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4), layout="constrained")

ax = axes[0]
q = torch.tensor([0.05, 0.5, 0.95], dtype=dtype)
r_lo, r_med, r_hi = cand_rates.quantile(q, dim=0)
ax.fill_between(grid.numpy(), r_lo.numpy(), r_hi.numpy(), color="C0", alpha=0.25, label="90% CI of latent rate")
ax.plot(grid.numpy(), r_med.numpy(), color="C0", lw=2.2, label="posterior median rate")
ax.plot(grid.numpy(), true_rate_grid.numpy(), "k--", lw=1.3, label="true rate $\\lambda(x)$")
ax.scatter(x_p[:4].numpy(), y_p[:4].numpy(), s=38, color="gray", zorder=4, label="initial counts (4)")
ax.scatter(x_p[4:].numpy(), y_p[4:].numpy(), s=42, color="C3", zorder=5, label=f"BO queried counts ({n_pois_iters})")
ax.set(title="Poisson BO with Hilbert-Space LatentGP (n_basis=18) + Laplace", xlabel="$x$", ylabel="Count / rate $\\lambda(x)$")
ax.legend(fontsize=7.5, loc="upper left")

ax = axes[1]
for label, vals, col in [
    ("MC-EI on skewed rate", p_ei, "C0"),
    ("MC-PI on skewed rate", p_pi, "C3"),
    ("Thompson argmax density", p_ts, "C1"),
]:
    scale = vals.max().clamp(min=1e-9)
    ax.plot(grid.numpy(), (vals / scale).numpy(), color=col, lw=2.0, label=label)
ax.axvline(peak_x, color="black", ls="--", lw=1.2, label=f"true optimum $x = {peak_x:.2f}$")
ax.set(title=f"Non-Gaussian MC acquisition functions after {n_pois_iters} queries", xlabel="$x$", ylabel="Normalized acquisition")
ax.legend(fontsize=8)
ax.grid(alpha=0.25)

fig.suptitle("Part 2: Non-Gaussian Poisson Bayesian Optimization (Monte Carlo Only)", fontsize=12.5)
plt.show()
