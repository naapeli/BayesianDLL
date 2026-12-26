r"""
Discrete-Latent Categorical VAE (Gumbel-Softmax)
================================================

Continuous VAEs map observations to Gaussian latents, whereas many datasets
have natural **discrete** structure (clusters, modes, or tokens). The
:class:`~BayesianDLL.Distributions.RelaxedOneHotCategorical` (Gumbel-Softmax /
Concrete) distribution replaces non-differentiable one-hot categorical draws
with smooth, reparameterisable draws on the probability simplex
:math:`\Delta^{K-1}` at temperature :math:`\tau > 0`:

.. math::

    z_i \sim \mathrm{RelaxedOneHotCategorical}\!\left(\tau,\, \text{logits} = g_\phi(x_i)\right).

Because ``RelaxedOneHotCategorical`` implements exact vector reparameterisation
(``rsample_vjp``), the amortized encoder and decoder train end-to-end with
low-variance pathwise gradients under minibatch :func:`~BayesianDLL.bbvi`—no
REINFORCE score-function estimator required.

Fitting the decoder weights with ``default_family="delta"`` gives a standard
Gumbel-Softmax VAE; switching to ``default_family="mean_field"`` adds Bayesian
posterior uncertainty over the learned cluster prototypes.
"""

import math

import matplotlib.pyplot as plt
import torch

from BayesianDLL import (
    Data,
    Guide,
    Model,
    ObservedParameter,
    RandomParameter,
    VariationalParameter,
    bbvi,
    plate,
)
from BayesianDLL.Deterministic import SiLU
from BayesianDLL.Distributions import Normal, RelaxedOneHotCategorical


torch.manual_seed(0)
dtype = torch.float64


# %%
# Unlabeled 4-cluster 2D dataset
# ------------------------------

def make_clusters(n_per=60, seed=0):
    gen = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[-1.8, -1.4], [1.8, -1.3], [1.6, 1.6], [-1.7, 1.5]], dtype=dtype)
    scales = torch.tensor([[0.32, 0.25], [0.28, 0.34], [0.30, 0.28], [0.34, 0.26]], dtype=dtype)
    xs = [c + s * torch.randn(n_per, 2, generator=gen, dtype=dtype) for c, s in zip(centers, scales)]
    X = torch.cat(xs, dim=0)
    return X[torch.randperm(len(X), generator=gen)], centers


X_train, true_centers = make_clusters(n_per=60, seed=0)
N, D = X_train.shape
K = 4
hidden = 16
tau = 0.5
obs_sd = 0.35


# %%
# Gumbel-Softmax VAE model and amortized categorical encoder
# ----------------------------------------------------------

def build_discrete_vae(default_family="delta", init_scale=0.05, seed=0):
    torch.manual_seed(seed)
    prior_probs = torch.full((K,), 1.0 / K, dtype=dtype)
    with Model() as model:
        x_data = Data("x", X_train, event_ndim=1)
        # Decoder maps K-way simplex code z to 2D cluster prototypes (K, D)
        W_dec = RandomParameter(
            "W_dec", Normal(0.0, 2.5), shape=(K, D),
            initial_value=0.8 * torch.randn(K, D, dtype=dtype),
        )
        with plate("data", x_data):
            z = RandomParameter("z", RelaxedOneHotCategorical(tau, probs=prior_probs))
            x_hat = z @ W_dec
            ObservedParameter("x_obs", Normal(x_hat, obs_sd), x_data)

    with Guide(model, default_family=default_family, init_scale=init_scale) as guide:
        W1 = VariationalParameter("W1", 0.35 * torch.randn(D, hidden, dtype=dtype))
        b1 = VariationalParameter("b1", torch.zeros(hidden, dtype=dtype))
        W2 = VariationalParameter("W2", 0.25 * torch.randn(hidden, K, dtype=dtype))
        b2 = VariationalParameter("b2", torch.zeros(K, dtype=dtype))
        with plate("data", x_data):
            h = SiLU("h_enc", x_data @ W1 + b1)
            enc_logits = h @ W2 + b2
            RandomParameter("z", RelaxedOneHotCategorical(tau, logits=enc_logits))

    return model, guide, x_data


# %%
# Training MAP and Bayesian Discrete VAEs with minibatch BBVI
# -----------------------------------------------------------

dvae_map, guide_map, x_map = build_discrete_vae(default_family="delta", seed=1)
elbo_map = bbvi(
    dvae_map,
    guide_map,
    n_samples=2,
    epochs=550,
    lr=0.03,
    lrd=0.997,
    batch_size=48,
    kl_annealing=100,
    verbose=False,
)

# Warm-start Bayesian-decoder Discrete VAE from the fitted MAP prototypes & encoder
dvae_bayes, guide_bayes, x_bayes = build_discrete_vae(default_family="mean_field", init_scale=0.05, seed=1)
map_vp = guide_map.variational_parameters()
bayes_vp = guide_bayes.variational_parameters()
for key, vp in map_vp.items():
    if key in bayes_vp:
        bayes_vp[key].set_new_value(vp.value.clone())

elbo_bayes = bbvi(
    dvae_bayes,
    guide_bayes,
    n_samples=2,
    epochs=300,
    lr=0.01,
    lrd=0.998,
    batch_size=48,
    verbose=False,
)

print(f"Final minibatch ELBO (MAP decoder)     : {sum(elbo_map[-20:]) / 20:8.2f}")
print(f"Final minibatch ELBO (Bayesian decoder): {sum(elbo_bayes[-20:]) / 20:8.2f}")


# %%
# Inferring discrete assignments, decision confidence, and prior samples
# ----------------------------------------------------------------------

def encoder_probs(guide, X):
    vps = {vp.name: vp.value for vp in guide.variational_parameters().values()}
    h = torch.nn.functional.silu(X @ vps["W1"] + vps["b1"])
    return torch.softmax(h @ vps["W2"] + vps["b2"], dim=-1)


probs_train = encoder_probs(guide_map, X_train)
assigned = probs_train.argmax(dim=-1)
protos_map = guide_map.sample(1)["W_dec"][0, 0]       # (K, 2)
protos_bayes = guide_bayes.sample(80)["W_dec"][0]     # (80, K, 2)

# Categorical assignment confidence max_k q(z_k | x) across 2D space
gx = torch.linspace(-3.2, 3.2, 80, dtype=dtype)
gy = torch.linspace(-3.0, 3.2, 80, dtype=dtype)
GX, GY = torch.meshgrid(gx, gy, indexing="xy")
grid_pts = torch.stack([GX.reshape(-1), GY.reshape(-1)], dim=-1)
grid_probs = encoder_probs(guide_map, grid_pts)
confidence = grid_probs.max(dim=-1).values.reshape(GX.shape)

# Generate brand-new samples from the discrete prior Categorical(1/K, ..., 1/K)
torch.manual_seed(10)
n_gen = 320
z_cat = torch.randint(0, K, (n_gen,))
gen_map = protos_map[z_cat] + obs_sd * torch.randn(n_gen, D, dtype=dtype)


# %%
# Visualising discovered clusters, assignment confidence, and prior generation
# ----------------------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), layout="constrained")
palette = ["C0", "C1", "C2", "C3"]

# Panel 1: Unsupervised discrete cluster discovery & Bayesian prototype uncertainty
ax = axes[0]
for k in range(K):
    mask = assigned == k
    ax.scatter(X_train[mask, 0], X_train[mask, 1], s=18, alpha=0.65, color=palette[k], label=f"code {k}")
    ax.scatter(protos_bayes[:, k, 0], protos_bayes[:, k, 1], s=14, alpha=0.25, color="black")
ax.scatter(protos_map[:, 0], protos_map[:, 1], s=110, marker="*", color="yellow", edgecolors="black", zorder=5, label="MAP prototype")
ax.set_title("Unsupervised discovery & prototype posterior")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-3.2, 3.2)
ax.set_ylim(-3.0, 3.2)
ax.set_aspect("equal")
ax.legend(fontsize=8, loc="upper center", ncol=2)

# Panel 2: Encoder assignment confidence max_k q_phi(z_k | x)
ax = axes[1]
cf = ax.contourf(GX.numpy(), GY.numpy(), confidence.numpy(), levels=14, cmap="viridis", vmin=0.25, vmax=1.0)
ax.scatter(X_train[:, 0], X_train[:, 1], s=10, color="white", edgecolors="black", linewidths=0.3, alpha=0.8)
fig.colorbar(cf, ax=ax, shrink=0.85, label=r"$\max_k\, q_\phi(z_k \mid x)$")
ax.set_title("Amortized assignment confidence")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-3.2, 3.2)
ax.set_ylim(-3.0, 3.2)
ax.set_aspect("equal")

# Panel 3: Samples generated from the discrete prior
ax = axes[2]
ax.scatter(X_train[:, 0], X_train[:, 1], s=18, color="lightgray", label="training data")
for k in range(K):
    mask = z_cat == k
    ax.scatter(gen_map[mask, 0], gen_map[mask, 1], s=12, alpha=0.65, color=palette[k], label=f"gen code {k}")
ax.set_title(r"Prior generation $z \sim \mathrm{Cat}(\frac{1}{4},\dots,\frac{1}{4})$")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-3.2, 3.2)
ax.set_ylim(-3.0, 3.2)
ax.set_aspect("equal")
ax.legend(fontsize=8, loc="upper center", ncol=2)

fig.suptitle("Discrete-Latent Gumbel-Softmax VAE in BayesianDLL", fontsize=12)
plt.show()
