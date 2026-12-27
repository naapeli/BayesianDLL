r"""
Denoising Diffusion Model (DDPM: MAP and Bayesian)
==================================================

Denoising Diffusion Probabilistic Models (Ho et al., 2020) corrupt data
:math:`x_0 \sim p_{\mathrm{data}}` through a fixed forward Gaussian noising
process

.. math::

    x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \varepsilon,
    \qquad \varepsilon \sim \mathcal{N}(0, I),

and learn a neural noise-prediction network :math:`\varepsilon_\theta(x_t, t)`
(proportional to the negative score :math:`-\sqrt{1 - \bar{\alpha}_t}\,\nabla_x \log p_t(x_t)`).
Sampling reverses the diffusion from pure noise :math:`x_T \sim \mathcal{N}(0, I)`
back to :math:`x_0`.

Using :math:`K` random :math:`(t, \varepsilon)` draws per datum, the DDPM
denoising objective becomes a standard Gaussian regression likelihood
``Normal(eps_pred, sigma * sqrt(K))`` inside a :class:`~BayesianDLL.Model`:

* ``Guide(model, default_family="delta")`` + :func:`~BayesianDLL.bbvi` trains
  a **classic (MAP) DDPM**.
* ``Guide(model, default_family="mean_field")`` + :func:`~BayesianDLL.bbvi`
  trains a **Bayesian DDPM**, quantifying epistemic uncertainty over the
  learned score field.

Compare with :doc:`flow_matching`, which learns straight deterministic ODE
trajectories instead of curved stochastic reverse-diffusion paths.
"""

import math

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Variational import Guide, bbvi
from BayesianDLL.Deterministic import Concat, SiLU
from BayesianDLL.Distributions import Normal


torch.manual_seed(0)
dtype = torch.float64


# %%
# Multimodal 8-Gaussian ring dataset and forward diffusion schedule
# -----------------------------------------------------------------

def make_ring(n_modes=8, n_per_mode=30, radius=1.8, noise=0.11, seed=0):
    gen = torch.Generator().manual_seed(seed)
    xs = []
    for k in range(n_modes):
        angle = 2.0 * math.pi * k / n_modes
        center = torch.tensor([radius * math.cos(angle), radius * math.sin(angle)], dtype=dtype)
        xs.append(center + noise * torch.randn(n_per_mode, 2, generator=gen, dtype=dtype))
    X = torch.cat(xs, dim=0)
    return X[torch.randperm(len(X), generator=gen)]


def time_features(t_norm):
    """Sinusoidal timestep embedding ``[t, sin(pi t), cos(pi t), sin(2 pi t), cos(2 pi t)]``."""
    return torch.cat(
        [
            t_norm,
            torch.sin(math.pi * t_norm),
            torch.cos(math.pi * t_norm),
            torch.sin(2 * math.pi * t_norm),
            torch.cos(2 * math.pi * t_norm),
        ],
        dim=-1,
    )


X_train = make_ring(n_modes=6, n_per_mode=40, radius=1.8, noise=0.11, seed=0)
N, D = X_train.shape
T = 60

# Linear variance schedule beta_t from 1e-4 to 0.08
betas = torch.linspace(1e-4, 0.08, T, dtype=dtype)
alphas = 1.0 - betas
alpha_bar = torch.cumprod(alphas, dim=0)

# Draw K noisy (x_t, t, eps) triplets per training point
K = 24
gen = torch.Generator().manual_seed(1)
x0_rep = X_train.repeat_interleave(K, dim=0)
t_idx = torch.randint(0, T, (N * K,), generator=gen)
eps_target = torch.randn(N * K, D, generator=gen, dtype=dtype)
ab = alpha_bar[t_idx].unsqueeze(-1)
xt_all = torch.sqrt(ab) * x0_rep + torch.sqrt(1.0 - ab) * eps_target
t_norm_all = (t_idx.to(dtype) + 0.5).unsqueeze(-1) / T
t_feat_all = time_features(t_norm_all)


# %%
# Noise-prediction model in BayesianDLL
# -------------------------------------

in_dim = D + t_feat_all.shape[-1]
hidden = 48
sigma = 0.16


def build_ddpm_model(seed=0):
    torch.manual_seed(seed)
    with Model() as model:
        xt_in = Data("xt_in", xt_all, event_ndim=1)
        t_in = Data("t_in", t_feat_all, event_ndim=1)
        eps_in = Data("eps_in", eps_target, event_ndim=1)

        W1 = RandomParameter("W1", Normal(0.0, 2.5), shape=(in_dim, hidden), initial_value=0.25 * torch.randn(in_dim, hidden, dtype=dtype))
        b1 = RandomParameter("b1", Normal(0.0, 2.5), shape=(hidden,), initial_value=torch.zeros(hidden, dtype=dtype))
        W2 = RandomParameter("W2", Normal(0.0, 2.5), shape=(hidden, hidden), initial_value=0.2 * torch.randn(hidden, hidden, dtype=dtype))
        b2 = RandomParameter("b2", Normal(0.0, 2.5), shape=(hidden,), initial_value=torch.zeros(hidden, dtype=dtype))
        W3 = RandomParameter("W3", Normal(0.0, 2.5), shape=(hidden, D), initial_value=0.1 * torch.randn(hidden, D, dtype=dtype))
        b3 = RandomParameter("b3", Normal(0.0, 2.5), shape=(D,), initial_value=torch.zeros(D, dtype=dtype))

        inp = Concat("inp", xt_in, t_in, dim=-1)
        h1 = SiLU("h1", inp @ W1 + b1)
        h2 = SiLU("h2", h1 @ W2 + b2)
        eps_pred = h2 @ W3 + b3

        with plate("pairs", xt_in):
            ObservedParameter("eps_obs", Normal(eps_pred, sigma * math.sqrt(K)), eps_in)

    return model


# %%
# 1. MAP DDPM (delta guide) and 2. Bayesian DDPM (mean-field BBVI)
# ----------------------------------------------------------------

ddpm_map = build_ddpm_model(seed=2)
guide_map = Guide(ddpm_map, default_family="delta")
map_hist = bbvi(
    ddpm_map,
    guide_map,
    n_samples=1,
    batch_size=256,
    epochs=1400,
    lr=1.5e-2,
    lrd=0.9988,
    verbose=False,
)
map_draws = guide_map.sample(1)
map_mode = {k: map_draws[k][0, 0] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}

ddpm_bayes = build_ddpm_model(seed=2)
for name, val in map_mode.items():
    ddpm_bayes.params[name].set_constrained_value(val.clone())
guide_bayes = Guide(ddpm_bayes, default_family="mean_field", init_scale=0.025)
elbo_hist = bbvi(
    ddpm_bayes,
    guide_bayes,
    n_samples=1,
    batch_size=256,
    epochs=600,
    lr=5e-3,
    lrd=0.9988,
    verbose=False,
)

print(f"MAP final minibatch log-joint : {sum(map_hist[-20:]) / 20:8.2f}")
print(f"BBVI final minibatch ELBO     : {sum(elbo_hist[-20:]) / 20:8.2f}")


# %%
# Reverse DDPM sampling and score uncertainty
# -------------------------------------------

def predict_eps(params, x, t_step):
    t_norm = torch.full((x.shape[0], 1), (t_step + 0.5) / T, dtype=x.dtype)
    inp = torch.cat([x, time_features(t_norm)], dim=-1)
    h1 = torch.nn.functional.silu(inp @ params["W1"] + params["b1"])
    h2 = torch.nn.functional.silu(h1 @ params["W2"] + params["b2"])
    return h2 @ params["W3"] + params["b3"]


def sample_ddpm(params, n_samples=400, seed=0, record_path=False):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n_samples, D, generator=gen, dtype=dtype)
    path = [x.clone()] if record_path else None
    for t in range(T - 1, -1, -1):
        eps_hat = predict_eps(params, x, t)
        a_t, ab_t, b_t = alphas[t], alpha_bar[t], betas[t]
        mean = (x - (b_t / torch.sqrt(1.0 - ab_t)) * eps_hat) / torch.sqrt(a_t)
        if t > 0:
            ab_prev = alpha_bar[t - 1]
            post_var = b_t * (1.0 - ab_prev) / (1.0 - ab_t)
            x = mean + torch.sqrt(post_var) * torch.randn(n_samples, D, generator=gen, dtype=dtype)
        else:
            x = mean
        if record_path:
            path.append(x.clone())
    return (x, torch.stack(path, dim=0)) if record_path else x


gen_map, traj = sample_ddpm(map_mode, n_samples=450, seed=10, record_path=True)

post_draws = guide_bayes.sample(60)
bayes_clouds = []
for s in range(5):
    p_s = {k: post_draws[k][0, s] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
    bayes_clouds.append(sample_ddpm(p_s, n_samples=100, seed=20 + s))
bayes_clouds = torch.cat(bayes_clouds, dim=0)

# Score field s(x, t) = -eps_theta(x, t) / sqrt(1 - alpha_bar_t) at low-mid noise
t_eval = 10
gx = torch.linspace(-2.8, 2.8, 36, dtype=dtype)
gy = torch.linspace(-2.8, 2.8, 36, dtype=dtype)
GX, GY = torch.meshgrid(gx, gy, indexing="xy")
grid_pts = torch.stack([GX.reshape(-1), GY.reshape(-1)], dim=-1)

denom = math.sqrt(float(1.0 - alpha_bar[t_eval]))
score_samples = []
for s in range(60):
    p_s = {k: post_draws[k][0, s] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
    score_samples.append(-predict_eps(p_s, grid_pts, t_eval) / denom)
score_samples = torch.stack(score_samples, dim=0)
score_mean = score_samples.mean(dim=0).reshape(GX.shape[0], GX.shape[1], 2)
score_std = score_samples.std(dim=0).norm(dim=-1).reshape(GX.shape)


# %%
# Visualising reverse trajectories, generated modes, and score uncertainty
# ------------------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), layout="constrained")

# Panel 1: Stochastic reverse-diffusion trajectories (t = T -> 0)
ax = axes[0]
for idx in range(20):
    ax.plot(traj[:, idx, 0], traj[:, idx, 1], color="C0", alpha=0.35, lw=0.9)
ax.scatter(traj[0, :20, 0], traj[0, :20, 1], s=18, color="gray", label=r"$x_T \sim \mathcal{N}(0, I)$")
ax.scatter(traj[-1, :20, 0], traj[-1, :20, 1], s=24, color="C3", zorder=3, label=r"$x_0$ (denoised)")
ax.scatter(X_train[:, 0], X_train[:, 1], s=8, color="black", alpha=0.18, label="data")
ax.set_title("Reverse DDPM trajectories ($t = T \\to 0$)")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-2.8, 2.8)
ax.set_ylim(-2.8, 2.8)
ax.set_aspect("equal")
ax.legend(fontsize=8, loc="upper right")

# Panel 2: MAP vs. Bayesian DDPM generated samples
ax = axes[1]
ax.scatter(X_train[:, 0], X_train[:, 1], s=18, color="lightgray", label="training data")
ax.scatter(gen_map[:, 0], gen_map[:, 1], s=9, alpha=0.65, color="C0", label="MAP DDPM")
ax.scatter(bayes_clouds[:, 0], bayes_clouds[:, 1], s=6, alpha=0.25, color="C1", label="Bayesian DDPM (5 draws)")
ax.set_title("Generated samples: MAP vs. Bayesian DDPM")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-2.8, 2.8)
ax.set_ylim(-2.8, 2.8)
ax.set_aspect("equal")
ax.legend(fontsize=8, loc="upper right")

# Panel 3: Epistemic score uncertainty & mean score streamlines
ax = axes[2]
cf = ax.contourf(GX.numpy(), GY.numpy(), score_std.numpy(), levels=14, cmap="magma", alpha=0.88)
ax.streamplot(
    gx.numpy(),
    gy.numpy(),
    score_mean[:, :, 0].numpy(),
    score_mean[:, :, 1].numpy(),
    color="white",
    density=1.05,
    linewidth=0.85,
    arrowsize=0.9,
)
ax.scatter(X_train[:, 0], X_train[:, 1], s=10, color="cyan", edgecolors="black", linewidths=0.3, alpha=0.85)
fig.colorbar(cf, ax=ax, shrink=0.85, label=r"$\mathrm{sd}_\theta\|\nabla_x \log p_t(x)\|$")
ax.set_title(f"Bayesian score field & uncertainty ($t = {t_eval}$)")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-2.8, 2.8)
ax.set_ylim(-2.8, 2.8)
ax.set_aspect("equal")

fig.suptitle("Denoising Diffusion Model (MAP & Bayesian) in BayesianDLL", fontsize=12)
plt.show()
