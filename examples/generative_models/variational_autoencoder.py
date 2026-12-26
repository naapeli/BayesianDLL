r"""
Variational Autoencoder (Amortized VI & Bayesian Decoder)
=========================================================

A Variational Autoencoder (VAE) pairs a generative decoder
:math:`p_\theta(x_i \mid z_i)\,p(z_i)` with an amortized inference network
(encoder) :math:`q_\phi(z_i \mid x_i)` that maps each data point directly to
its local latent posterior parameters.

In ``BayesianDLL``, both the generative model and the amortized encoder are
expressed with the standard :class:`~BayesianDLL.Model`,
:class:`~BayesianDLL.plate`, and :class:`~BayesianDLL.Variational.Guide`
primitives:

* Local latents ``z`` live inside ``with plate("data", x_data):`` and are
  subsampled automatically by :func:`~BayesianDLL.bbvi` with ``batch_size``,
  scaling :math:`\log p(x_i \mid z_i)`, :math:`\log p(z_i)`, and
  :math:`-\log q_\phi(z_i \mid x_i)` together by :math:`N / B`.
* Inside ``with Guide(vae, default_family="delta")``, decoder weights get
  point-mass (MAP) variational parameters while an amortized two-layer MLP
  encoder built from :class:`~BayesianDLL.VariationalParameter` tensors and
  :class:`~BayesianDLL.Deterministic.SiLU` / :class:`~BayesianDLL.Deterministic.Exp`
  blocks outputs ``Normal(z_mu, z_sd)``.
* Switching to ``default_family="mean_field"`` turns the exact same model into
  a **Bayesian VAE** with posterior uncertainty over the decoder weights, so
  epistemic uncertainty widens naturally in the sparse tails of the manifold.

After training, calling ``x_data.set_value(X_test)`` lets ``guide.sample(...)``
encode unseen test points of any batch size without rebuilding the model.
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
from BayesianDLL.Deterministic import Exp, SiLU
from BayesianDLL.Distributions import Normal


torch.manual_seed(0)
dtype = torch.float64


# %%
# Nonlinear 1D manifold embedded in 2D
# ------------------------------------
# Data points lie near a symmetric S-shaped 1D curve in :math:`\mathbb{R}^2`.
# A 1D latent variable :math:`z \sim \mathcal{N}(0, 1)` performs genuine
# nonlinear dimensionality reduction and fills the Gaussian prior smoothly.

def make_manifold(n, noise=0.07, seed=0):
    gen = torch.Generator().manual_seed(seed)
    t = torch.randn(n, generator=gen, dtype=dtype).clamp(-2.3, 2.3)
    x1 = 1.15 * t
    x2 = 1.25 * torch.sin(1.35 * t)
    X = torch.stack([x1, x2], dim=-1) + noise * torch.randn(n, 2, generator=gen, dtype=dtype)
    return X, t


X_train, t_train = make_manifold(300, seed=0)
X_test, t_test = make_manifold(90, seed=1)
data_dim, latent_dim, hidden_dim = 2, 1, 16
obs_sd = 0.08


# %%
# Generative model and amortized guide
# ------------------------------------
# Both the decoder and encoder use two hidden SiLU layers so they can bend
# smoothly through both crests of the S-curve. Passing
# ``default_family="delta"`` yields a classic MAP-decoder VAE; passing
# ``default_family="mean_field"`` yields a Bayesian-decoder VAE.

def build_vae(default_family="delta", init_scale=0.05, seed=0):
    torch.manual_seed(seed)
    with Model() as vae:
        x_data = Data("x", X_train, event_ndim=1)

        W1_dec = RandomParameter(
            "W1_dec", Normal(0.0, 2.0), shape=(latent_dim, hidden_dim),
            initial_value=0.5 * torch.randn(latent_dim, hidden_dim, dtype=dtype),
        )
        b1_dec = RandomParameter(
            "b1_dec", Normal(0.0, 2.0), shape=(hidden_dim,),
            initial_value=torch.zeros(hidden_dim, dtype=dtype),
        )
        W2_dec = RandomParameter(
            "W2_dec", Normal(0.0, 2.0), shape=(hidden_dim, hidden_dim),
            initial_value=0.3 * torch.randn(hidden_dim, hidden_dim, dtype=dtype),
        )
        b2_dec = RandomParameter(
            "b2_dec", Normal(0.0, 2.0), shape=(hidden_dim,),
            initial_value=torch.zeros(hidden_dim, dtype=dtype),
        )
        W3_dec = RandomParameter(
            "W3_dec", Normal(0.0, 2.0), shape=(hidden_dim, data_dim),
            initial_value=0.25 * torch.randn(hidden_dim, data_dim, dtype=dtype),
        )
        b3_dec = RandomParameter(
            "b3_dec", Normal(0.0, 2.0), shape=(data_dim,),
            initial_value=torch.zeros(data_dim, dtype=dtype),
        )

        with plate("data", x_data):
            z = RandomParameter("z", Normal(0.0, 1.0), shape=(latent_dim,))
            dec_h1 = SiLU("dec_h1", z @ W1_dec + b1_dec)
            dec_h2 = SiLU("dec_h2", dec_h1 @ W2_dec + b2_dec)
            x_hat = dec_h2 @ W3_dec + b3_dec
            ObservedParameter("x_obs", Normal(x_hat, obs_sd), x_data)

    with Guide(vae, default_family=default_family, init_scale=init_scale) as guide:
        W1_enc = VariationalParameter("W1_enc", 0.35 * torch.randn(data_dim, hidden_dim, dtype=dtype))
        b1_enc = VariationalParameter("b1_enc", torch.zeros(hidden_dim, dtype=dtype))
        W2_enc = VariationalParameter("W2_enc", 0.25 * torch.randn(hidden_dim, hidden_dim, dtype=dtype))
        b2_enc = VariationalParameter("b2_enc", torch.zeros(hidden_dim, dtype=dtype))
        W_mu = VariationalParameter("W_mu", 0.2 * torch.randn(hidden_dim, latent_dim, dtype=dtype))
        b_mu = VariationalParameter("b_mu", torch.zeros(latent_dim, dtype=dtype))
        W_ls = VariationalParameter("W_ls", 0.05 * torch.randn(hidden_dim, latent_dim, dtype=dtype))
        b_ls = VariationalParameter("b_ls", torch.full((latent_dim,), -1.2, dtype=dtype))

        with plate("data", x_data):
            enc_h1 = SiLU("enc_h1", x_data @ W1_enc + b1_enc)
            enc_h2 = SiLU("enc_h2", enc_h1 @ W2_enc + b2_enc)
            z_mu = enc_h2 @ W_mu + b_mu
            z_sd = Exp("z_sd", enc_h2 @ W_ls + b_ls)
            RandomParameter("z", Normal(z_mu, z_sd))

    return vae, guide, x_data


# %%
# Training with minibatch BBVI and KL annealing
# ---------------------------------------------
# Linear KL warm-up lets the encoder-decoder pair learn accurate
# reconstructions before the full KL regulariser aligns the aggregate
# posterior with :math:`\mathcal{N}(0, 1)`. We warm-start the Bayesian
# decoder from the MAP solution so both models explore the same mode.

vae_map, guide_map, x_map = build_vae(default_family="delta", seed=0)
elbo_map = bbvi(
    vae_map,
    guide_map,
    n_samples=1,
    epochs=1100,
    lr=0.015,
    lrd=0.9988,
    batch_size=50,
    kl_annealing=180,
    verbose=False,
)

# Warm-start Bayesian-decoder VAE from the fitted MAP decoder & encoder
vae_bayes, guide_bayes, x_bayes = build_vae(default_family="mean_field", init_scale=0.04, seed=0)
map_vp = guide_map.variational_parameters()
bayes_vp = guide_bayes.variational_parameters()
for key, vp in map_vp.items():
    if key in bayes_vp:
        bayes_vp[key].set_new_value(vp.value.clone())

elbo_bayes = bbvi(
    vae_bayes,
    guide_bayes,
    n_samples=1,
    epochs=500,
    lr=0.006,
    lrd=0.9985,
    batch_size=50,
    verbose=False,
)

print(f"Final minibatch ELBO (MAP decoder)     : {sum(elbo_map[-20:]) / 20:8.2f}")
print(f"Final minibatch ELBO (Bayesian decoder): {sum(elbo_bayes[-20:]) / 20:8.2f}")


# %%
# Encoding unseen test data and generating from the prior
# -------------------------------------------------------
# Swapping ``x_data`` with ``X_test`` lets ``guide.sample(...)`` encode new
# data points without rebuilding the model. Sampling :math:`z \sim \mathcal{N}(0, 1)`
# generates brand-new observations along the learned manifold.

def decode_latents(guide, z_grid, n_weight_draws=1, seed=0):
    torch.manual_seed(seed)
    draws = guide.sample(n_weight_draws)
    W1, b1 = draws["W1_dec"][0], draws["b1_dec"][0]
    W2, b2 = draws["W2_dec"][0], draws["b2_dec"][0]
    W3, b3 = draws["W3_dec"][0], draws["b3_dec"][0]
    z_in = z_grid.unsqueeze(0).expand(n_weight_draws, -1, -1)
    h1 = torch.nn.functional.silu(z_in @ W1 + b1.unsqueeze(1))
    h2 = torch.nn.functional.silu(h1 @ W2 + b2.unsqueeze(1))
    return h2 @ W3 + b3.unsqueeze(1)  # (S, M, 2)


x_map.set_value(X_test)
test_trace = guide_map.sample(30)
z_test_draws = test_trace["z"][0]       # (30, N_test, 1)
z_test_mean = z_test_draws.mean(dim=0)  # (N_test, 1)

x_test_recon = decode_latents(guide_map, z_test_mean, n_weight_draws=1, seed=0)[0]
recon_rmse = torch.sqrt(((x_test_recon - X_test) ** 2).mean()).item()
print(f"Held-out test reconstruction RMSE: {recon_rmse:.3f}")

# Decode a grid across z in [-2.5, 2.5] and sample new points from z ~ N(0, 1)
z_grid = torch.linspace(-2.5, 2.5, 140, dtype=dtype).unsqueeze(-1)
curve_map = decode_latents(guide_map, z_grid, n_weight_draws=1, seed=10)[0]
curves_bayes = decode_latents(guide_bayes, z_grid, n_weight_draws=30, seed=10)

torch.manual_seed(11)
z_prior = torch.randn(300, 1, dtype=dtype)
gen_map = decode_latents(guide_map, z_prior, n_weight_draws=1, seed=12)[0] + obs_sd * torch.randn(300, 2, dtype=dtype)


# %%
# Visualising reconstructions, latent posterior, and Bayesian decoder draws
# -------------------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), layout="constrained")

# Panel 1: Held-out test points vs. VAE reconstructions
ax = axes[0]
ax.scatter(X_test[:, 0], X_test[:, 1], c=t_test, cmap="coolwarm", s=26, alpha=0.85, label="test data")
ax.scatter(x_test_recon[:, 0], x_test_recon[:, 1], s=18, color="black", marker="x", alpha=0.85, label="reconstruction")
ax.set_title(f"Held-out reconstructions (RMSE = {recon_rmse:.2f})")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.legend(fontsize=8, loc="upper left")

# Panel 2: Aggregate amortized posterior q_phi(z | x_test) vs. N(0, 1) prior
ax = axes[1]
z_flat = z_test_draws.reshape(-1).numpy()
ax.hist(z_flat, bins=26, density=True, alpha=0.6, color="C0", label=r"aggregate $q_\phi(z \mid x_{\mathrm{test}})$")
zg = torch.linspace(-3.2, 3.2, 200, dtype=dtype)
prior_pdf = torch.exp(-0.5 * zg ** 2) / math.sqrt(2 * math.pi)
ax.plot(zg.numpy(), prior_pdf.numpy(), "k--", lw=1.8, label=r"prior $\mathcal{N}(0, 1)$")
ax.set_title("Aggregate latent posterior vs. prior")
ax.set_xlabel("$z$")
ax.set_ylabel("density")
ax.legend(fontsize=8, loc="upper right")

# Panel 3: Prior generation & Bayesian decoder epistemic uncertainty
ax = axes[2]
ax.scatter(X_train[:, 0], X_train[:, 1], s=14, color="lightgray", label="training data")
ax.scatter(gen_map[:, 0], gen_map[:, 1], s=10, alpha=0.45, color="C0", label=r"generated $x \sim p_\theta(x \mid z)$")
for s in range(curves_bayes.shape[0]):
    ax.plot(
        curves_bayes[s, :, 0], curves_bayes[s, :, 1],
        color="C3", alpha=0.22, lw=1.1,
        label="Bayesian decoder draws" if s == 0 else None,
    )
ax.plot(curve_map[:, 0], curve_map[:, 1], color="black", lw=2.0, label="MAP decoder curve")
ax.set_title("Prior generation & decoder uncertainty")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-3.2, 3.2)
ax.set_ylim(-2.1, 2.1)
ax.legend(fontsize=8, loc="upper left")

fig.suptitle("Variational Autoencoder with Amortized VI in BayesianDLL", fontsize=12)
plt.show()
