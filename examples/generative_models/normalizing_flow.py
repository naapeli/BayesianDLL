r"""
Generative Normalizing Flow (RealNVP Exact Density Estimation)
==============================================================

Unlike VAEs (which optimise an ELBO) and Flow Matching / Diffusion models
(which fit a velocity or score field), a **generative normalizing flow**
defines an explicit invertible bijection :math:`z = f_\theta(x)` to a base
Gaussian :math:`z \sim \mathcal{N}(0, I)` with an **exact change-of-variables
log-likelihood**:

.. math::

    \log p_\theta(x) = \log \mathcal{N}(z;\, 0, I)
    + \log\left|\det \frac{\partial f_\theta(x)}{\partial x}\right|.

Compare this with :doc:`../variational_inference/normalizing_flow_guide`, where
the flow lives inside the **Guide** to approximate a known posterior. Here the
flow lives inside the **Model** to learn an *unknown* data density from raw
samples.

We build a 2-layer **RealNVP** (Dinh et al., 2017) using standard
``BayesianDLL`` deterministic blocks. Each alternating affine coupling layer
leaves one coordinate unchanged and shifts/scales the other:

.. math::

    y_a = x_a, \qquad y_b = x_b \exp(s_\theta(x_a)) + t_\theta(x_a).

Because :math:`\log \mathcal{N}(0 \mid z_k e^{-s_k},\, e^{-s_k}) = -\frac{1}{2} z_k^2 + s_k - \frac{1}{2}\log(2\pi)`,
two ``Normal`` observations evaluated at zero yield the **exact**
change-of-variables log-density to machine precision—supporting both MAP
density estimation (``default_family="delta"``) and **Bayesian Normalizing
Flows** (``default_family="mean_field"``), which quantify epistemic uncertainty
on :math:`\log p_\theta(x)` itself.
"""

import math

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Variational import Guide, bbvi
from BayesianDLL.Deterministic import Exp, SiLU, Tanh
from BayesianDLL.Distributions import Normal


torch.manual_seed(0)
dtype = torch.float64


# %%
# Curved banana-shaped 2D dataset
# -------------------------------

def make_banana(n=260, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x1 = 1.3 * torch.randn(n, generator=gen, dtype=dtype)
    x2 = 0.65 * (x1 ** 2 - 1.5) + 0.28 * torch.randn(n, generator=gen, dtype=dtype)
    return torch.stack([x1, x2], dim=-1)


X_train = make_banana(n=260, seed=0)
N = len(X_train)
n_layers = 2
hidden = 16


# %%
# 2-layer RealNVP model in BayesianDLL
# ------------------------------------

def build_realnvp(seed=0):
    torch.manual_seed(seed)
    with Model() as model:
        x1_in = Data("x1_in", X_train[:, 0:1], event_ndim=1)
        x2_in = Data("x2_in", X_train[:, 1:2], event_ndim=1)
        zeros = Data("zeros", torch.zeros(N, 1, dtype=dtype), event_ndim=1)

        z1, z2 = x1_in, x2_in
        log_det_1 = None
        log_det_2 = None

        for layer in range(n_layers):
            W1 = RandomParameter(f"W1_{layer}", Normal(0.0, 1.5), shape=(1, hidden), initial_value=0.4 * torch.randn(1, hidden, dtype=dtype))
            b1 = RandomParameter(f"b1_{layer}", Normal(0.0, 1.5), shape=(hidden,), initial_value=torch.linspace(-2.0, 2.0, hidden, dtype=dtype))
            W_s = RandomParameter(f"Ws_{layer}", Normal(0.0, 1.0), shape=(hidden, 1), initial_value=torch.zeros(hidden, 1, dtype=dtype))
            b_s = RandomParameter(f"bs_{layer}", Normal(0.0, 1.0), shape=(1,), initial_value=torch.zeros(1, dtype=dtype))
            W_t = RandomParameter(f"Wt_{layer}", Normal(0.0, 1.5), shape=(hidden, 1), initial_value=torch.zeros(hidden, 1, dtype=dtype))
            b_t = RandomParameter(f"bt_{layer}", Normal(0.0, 1.5), shape=(1,), initial_value=torch.zeros(1, dtype=dtype))

            if layer % 2 == 0:
                h = SiLU(f"h_{layer}", z1 @ W1 + b1)
                s = 0.8 * Tanh(f"s_{layer}", h @ W_s + b_s)
                t = h @ W_t + b_t
                z2 = z2 * Exp(f"es_{layer}", s) + t
                log_det_2 = s if log_det_2 is None else log_det_2 + s
            else:
                h = SiLU(f"h_{layer}", z2 @ W1 + b1)
                s = 0.8 * Tanh(f"s_{layer}", h @ W_s + b_s)
                t = h @ W_t + b_t
                z1 = z1 * Exp(f"es_{layer}", s) + t
                log_det_1 = s if log_det_1 is None else log_det_1 + s

        inv_s1 = Exp("inv_s1", -log_det_1)
        inv_s2 = Exp("inv_s2", -log_det_2)

        # Exact change-of-variables log p(x1, x2) = log N(z1; 0, 1) + log N(z2; 0, 1) + s1 + s2
        with plate("data", x1_in):
            ObservedParameter("obs_z1", Normal(z1 * inv_s1, inv_s1), zeros)
            ObservedParameter("obs_z2", Normal(z2 * inv_s2, inv_s2), zeros)

    return model


# %%
# 1. MAP RealNVP and 2. Bayesian RealNVP (mean-field BBVI)
# --------------------------------------------------------

param_names = [f"{p}_{l}" for l in range(n_layers) for p in ("W1", "b1", "Ws", "bs", "Wt", "bt")]

nf_map = build_realnvp(seed=1)
guide_map = Guide(nf_map, default_family="delta")
map_hist = bbvi(
    nf_map,
    guide_map,
    n_samples=1,
    batch_size=64,
    epochs=750,
    lr=2e-2,
    lrd=0.998,
    verbose=False,
)
map_draws = guide_map.sample(1)
map_mode = {k: map_draws[k][0, 0] for k in param_names}

nf_bayes = build_realnvp(seed=1)
for name, val in map_mode.items():
    nf_bayes.params[name].set_constrained_value(val.clone())
guide_bayes = Guide(nf_bayes, default_family="mean_field", init_scale=0.04)
elbo_hist = bbvi(
    nf_bayes,
    guide_bayes,
    n_samples=2,
    batch_size=64,
    epochs=450,
    lr=6e-3,
    lrd=0.9985,
    verbose=False,
)


# %%
# Exact log-density evaluation and exact inverse-flow sampling
# ------------------------------------------------------------

def flow_log_prob(params, X):
    z1, z2 = X[:, 0:1], X[:, 1:2]
    log_det = torch.zeros_like(z1)
    for layer in range(n_layers):
        W1, b1 = params[f"W1_{layer}"], params[f"b1_{layer}"]
        Ws, bs = params[f"Ws_{layer}"], params[f"bs_{layer}"]
        Wt, bt = params[f"Wt_{layer}"], params[f"bt_{layer}"]
        if layer % 2 == 0:
            h = torch.nn.functional.silu(z1 @ W1 + b1)
            s = 0.8 * torch.tanh(h @ Ws + bs)
            t = h @ Wt + bt
            z2 = z2 * torch.exp(s) + t
        else:
            h = torch.nn.functional.silu(z2 @ W1 + b1)
            s = 0.8 * torch.tanh(h @ Ws + bs)
            t = h @ Wt + bt
            z1 = z1 * torch.exp(s) + t
        log_det = log_det + s
    return (-0.5 * (z1 ** 2 + z2 ** 2) - math.log(2 * math.pi) + log_det).squeeze(-1)


def flow_sample(params, n_samples=400, seed=0):
    gen = torch.Generator().manual_seed(seed)
    z1 = torch.randn(n_samples, 1, generator=gen, dtype=dtype)
    z2 = torch.randn(n_samples, 1, generator=gen, dtype=dtype)
    for layer in range(n_layers - 1, -1, -1):
        W1, b1 = params[f"W1_{layer}"], params[f"b1_{layer}"]
        Ws, bs = params[f"Ws_{layer}"], params[f"bs_{layer}"]
        Wt, bt = params[f"Wt_{layer}"], params[f"bt_{layer}"]
        if layer % 2 == 0:
            h = torch.nn.functional.silu(z1 @ W1 + b1)
            s = 0.8 * torch.tanh(h @ Ws + bs)
            t = h @ Wt + bt
            z2 = (z2 - t) * torch.exp(-s)
        else:
            h = torch.nn.functional.silu(z2 @ W1 + b1)
            s = 0.8 * torch.tanh(h @ Ws + bs)
            t = h @ Wt + bt
            z1 = (z1 - t) * torch.exp(-s)
    return torch.cat([z1, z2], dim=-1)


avg_ll = flow_log_prob(map_mode, X_train).mean().item()
print(f"MAP RealNVP mean exact log-likelihood: {avg_ll:.3f} nats/sample")
print(f"Bayesian RealNVP final ELBO          : {sum(elbo_hist[-20:]) / 20:.2f}")

# Exact density grid and Bayesian density uncertainty across 60 posterior draws
gx = torch.linspace(-3.8, 3.8, 90, dtype=dtype)
gy = torch.linspace(-2.5, 5.5, 90, dtype=dtype)
GX, GY = torch.meshgrid(gx, gy, indexing="xy")
grid_pts = torch.stack([GX.reshape(-1), GY.reshape(-1)], dim=-1)

density_map = torch.exp(flow_log_prob(map_mode, grid_pts)).reshape(GX.shape)
gen_map = flow_sample(map_mode, n_samples=400, seed=10)

post_draws = guide_bayes.sample(60)
lp_samples = []
for s in range(60):
    p_s = {k: post_draws[k][0, s] for k in param_names}
    lp_samples.append(flow_log_prob(p_s, grid_pts))
lp_samples = torch.stack(lp_samples, dim=0)
lp_std = lp_samples.std(dim=0).reshape(GX.shape).clamp(max=2.5)

bayes_gen = []
for s in range(5):
    p_s = {k: post_draws[k][0, s] for k in param_names}
    bayes_gen.append(flow_sample(p_s, n_samples=90, seed=20 + s))
bayes_gen = torch.cat(bayes_gen, dim=0)


# %%
# Visualising exact density, inverse samples, and Bayesian density uncertainty
# ----------------------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), layout="constrained")

# Panel 1: Exact learned density p_theta(x)
ax = axes[0]
cf1 = ax.contourf(GX.numpy(), GY.numpy(), density_map.numpy(), levels=14, cmap="Blues")
ax.scatter(X_train[:, 0], X_train[:, 1], s=10, color="C3", alpha=0.55, label="training data")
fig.colorbar(cf1, ax=ax, shrink=0.85, label=r"$p_\theta(x)$")
ax.set_title(f"Exact learned density ({avg_ll:.2f} nats)")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-3.8, 3.8)
ax.set_ylim(-2.5, 5.5)
ax.legend(fontsize=8, loc="upper center")

# Panel 2: Exact inverse-flow generated samples
ax = axes[1]
ax.scatter(X_train[:, 0], X_train[:, 1], s=18, color="lightgray", label="training data")
ax.scatter(gen_map[:, 0], gen_map[:, 1], s=10, alpha=0.6, color="C0", label="MAP RealNVP")
ax.scatter(bayes_gen[:, 0], bayes_gen[:, 1], s=7, alpha=0.3, color="C1", label="Bayesian RealNVP (5 draws)")
ax.set_title(r"Inverse-flow samples $x = f_\theta^{-1}(z)$")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-3.8, 3.8)
ax.set_ylim(-2.5, 5.5)
ax.legend(fontsize=8, loc="upper center")

# Panel 3: Epistemic uncertainty on log p_theta(x)
ax = axes[2]
cf3 = ax.contourf(GX.numpy(), GY.numpy(), lp_std.numpy(), levels=14, cmap="magma")
ax.scatter(X_train[:, 0], X_train[:, 1], s=10, color="cyan", edgecolors="black", linewidths=0.3, alpha=0.8)
fig.colorbar(cf3, ax=ax, shrink=0.85, label=r"$\mathrm{sd}_\theta[\log p_\theta(x)]$")
ax.set_title(r"Bayesian density uncertainty $\mathrm{sd}_\theta[\log p_\theta(x)]$")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-3.8, 3.8)
ax.set_ylim(-2.5, 5.5)

fig.suptitle("Generative Normalizing Flow (RealNVP) in BayesianDLL", fontsize=12)
plt.show()
