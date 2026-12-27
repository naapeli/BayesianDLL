r"""
Probabilistic PCA and Factor Analysis
=====================================

**Probabilistic Principal Component Analysis** (Tipping & Bishop, 1999) is the
linear predecessor of the Variational Autoencoder (:doc:`variational_autoencoder`):
each high-dimensional observation :math:`x_i \in \mathbb{R}^D` is generated
from a low-dimensional latent vector :math:`z_i \in \mathbb{R}^K` via a linear
mapping plus noise:

.. math::

    z_i \sim \mathcal{N}(0, I_K), \qquad
    x_i \mid z_i, W, \mu, \sigma \sim \mathcal{N}(z_i W + \mu,\; \sigma_d).

With isotropic noise (:math:`\sigma_1 = \dots = \sigma_D = \sigma`), this is
**Probabilistic PCA**; allowing per-feature noise scales :math:`\sigma_d` gives
**Factor Analysis**.

In ``BayesianDLL``, putting Gaussian priors on the loading matrix :math:`W` and
fitting an **amortized linear encoder** :math:`q_\phi(z_i \mid x_i)` alongside
a ``mean_field`` posterior over :math:`(W, \mu, \sigma)` recovers:

* The exact principal subspace (matching SVD up to orthogonal rotation),
* Posterior epistemic uncertainty over the loadings :math:`W` and reconstructed
  subspace, and
* Clean ancestral generation :math:`z \sim \mathcal{N}(0, I_K) \to x \sim p(x \mid z)`
  using ``model.evaluate(...)``.
"""

import math

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Deterministic import Exp
from BayesianDLL.Distributions import HalfNormal, Normal
from BayesianDLL.Variational import Guide, VariationalParameter, bbvi


torch.manual_seed(0)
dtype = torch.float64


# %%
# Synthetic 6D dataset lying near a 2D linear subspace
# ----------------------------------------------------
# Three groups live in a 2D latent space embedded into 6D with feature-specific
# observation noise (group labels are used only to colour the latent plot).

def make_subspace_data(n_per=70, seed=0):
    gen = torch.Generator().manual_seed(seed)
    centers = torch.tensor([[-1.3, -0.7], [1.4, -0.5], [0.0, 1.4]], dtype=dtype)
    zs, cs = [], []
    for cid, c in enumerate(centers):
        zs.append(c + 0.45 * torch.randn(n_per, 2, generator=gen, dtype=dtype))
        cs.append(torch.full((n_per,), cid, dtype=torch.long))
    Z = torch.cat(zs, dim=0)
    Z = (Z - Z.mean(0)) / Z.std(0)
    c = torch.cat(cs, dim=0)

    # Orthonormal 2x6 true loading matrix + heterogeneous feature noise
    Q, _ = torch.linalg.qr(torch.randn(6, 2, generator=gen, dtype=dtype))
    W_true = Q.T * torch.tensor([[1.8], [1.2]], dtype=dtype)  # (2, 6)
    mu_true = torch.tensor([0.5, -0.4, 0.2, -0.6, 0.3, 0.1], dtype=dtype)
    noise_true = torch.tensor([0.15, 0.20, 0.35, 0.15, 0.30, 0.25], dtype=dtype)
    X = Z @ W_true + mu_true + noise_true * torch.randn(len(Z), 6, generator=gen, dtype=dtype)

    perm = torch.randperm(len(X), generator=gen)
    return X[perm], Z[perm], c[perm], W_true, noise_true


X_train, Z_train, c_train, W_true, noise_true = make_subspace_data(n_per=70, seed=0)
X_test, Z_test, c_test, _, _ = make_subspace_data(n_per=30, seed=1)
N, D, K = X_train.shape[0], X_train.shape[1], 2


# %%
# Bayesian Factor Analysis / PPCA model and amortized linear guide
# ----------------------------------------------------------------

torch.manual_seed(2)
with Model() as fa_model:
    x_data = Data("x", X_train, event_ndim=1)
    W = RandomParameter("W", Normal(0.0, 2.0), shape=(K, D), initial_value=0.4 * torch.randn(K, D, dtype=dtype))
    mu = RandomParameter("mu", Normal(0.0, 2.0), shape=(D,), initial_value=X_train.mean(0))
    sigma = RandomParameter("sigma", HalfNormal(1.0), shape=(D,), initial_value=torch.full((D,), 0.4, dtype=dtype))

    with plate("data", x_data):
        z = RandomParameter("z", Normal(0.0, 1.0), shape=(K,))
        x_hat = z @ W + mu
        ObservedParameter("x_obs", Normal(x_hat, sigma), x_data)

with Guide(fa_model, default_family="mean_field", init_scale=0.05) as guide:
    W_enc = VariationalParameter("W_enc", 0.2 * torch.randn(D, K, dtype=dtype))
    b_enc = VariationalParameter("b_enc", torch.zeros(K, dtype=dtype))
    log_sd_enc = VariationalParameter("log_sd_enc", torch.full((K,), -1.2, dtype=dtype))

    with plate("data", x_data):
        z_mu = x_data @ W_enc + b_enc
        z_sd = Exp("z_sd", log_sd_enc)
        RandomParameter("z", Normal(z_mu, z_sd))


# %%
# Fitting with minibatch BBVI and comparing to exact SVD
# ------------------------------------------------------

elbo_hist = bbvi(
    fa_model,
    guide,
    n_samples=2,
    epochs=600,
    lr=0.025,
    lrd=0.997,
    batch_size=42,
    kl_annealing=80,
    verbose=False,
)

# Encode unseen test data using the amortized guide
x_data.set_value(X_test)
test_trace = guide.sample(80)
z_test_mean = test_trace["z"][0].mean(dim=0)  # (N_test, 2)

# Reconstruct unseen test points using model.evaluate (zero manual PyTorch!)
W_post = test_trace["W"]
mu_post = test_trace["mu"]
sigma_post = test_trace["sigma"]
x_test_recon_draws = fa_model.evaluate(
    x_hat, {"W": W_post, "mu": mu_post, "z": z_test_mean},
)[0]  # (80, N_test, 6)
x_test_recon = x_test_recon_draws.mean(dim=0)
fa_rmse = torch.sqrt(((x_test_recon - X_test) ** 2).mean()).item()

# Classical rank-2 SVD baseline fit on X_train
X_centered = X_train - X_train.mean(0)
_, _, Vh = torch.linalg.svd(X_centered, full_matrices=False)
V2 = Vh[:K]  # (2, 6)
X_test_svd = (X_test - X_train.mean(0)) @ V2.T @ V2 + X_train.mean(0)
svd_rmse = torch.sqrt(((X_test_svd - X_test) ** 2).mean()).item()

# Generate synthetic 6D samples from prior z ~ N(0, I_2)
torch.manual_seed(10)
z_prior = torch.randn(250, K, dtype=dtype)
gen_means = fa_model.evaluate(x_hat, {"W": W_post[:, :1], "mu": mu_post[:, :1], "z": z_prior})[0, 0]
gen_samples = gen_means + sigma_post[0, 0] * torch.randn_like(gen_means)

print(f"Final minibatch ELBO         : {sum(elbo_hist[-20:]) / 20:.2f}")
print(f"Held-out RMSE — Bayesian FA  : {fa_rmse:.3f} (SVD rank-2 baseline: {svd_rmse:.3f})")
print(f"True noise scales            : {[round(v, 2) for v in noise_true.tolist()]}")
print(f"Posterior mean noise scales  : {[round(v, 2) for v in sigma_post.mean((0, 1)).tolist()]}")


# %%
# Visualising the latent subspace, generative samples, and recovered noise scales
# -------------------------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), layout="constrained")
palette = ["C0", "C1", "C2"]

# Panel 1: Learned 2D latent space q_phi(z | x_test)
ax = axes[0]
for cid in range(3):
    mask = c_test == cid
    ax.scatter(z_test_mean[mask, 0], z_test_mean[mask, 1], s=26, alpha=0.8, color=palette[cid], label=f"group {cid}")
theta_c = torch.linspace(0, 2 * math.pi, 100)
for r in (1.0, 2.0):
    ax.plot(r * torch.cos(theta_c), r * torch.sin(theta_c), "--", color="gray", lw=0.8, alpha=0.6)
ax.set_title(r"Amortized 2D latent space $q_\phi(z \mid x_{\mathrm{test}})$")
ax.set_xlabel("$z_1$")
ax.set_ylabel("$z_2$")
ax.set_aspect("equal")
ax.legend(fontsize=8, loc="upper right")

# Panel 2: First two observed coordinates — training data vs. prior-generated samples
ax = axes[1]
ax.scatter(X_train[:, 0], X_train[:, 1], s=18, color="lightgray", label="training data")
ax.scatter(gen_samples[:, 0], gen_samples[:, 1], s=11, alpha=0.6, color="C0", label=r"generated $x \sim p_\theta(x \mid z)$")
ax.scatter(x_test_recon[:, 0], x_test_recon[:, 1], s=16, marker="x", color="C3", alpha=0.75, label=f"test recon (RMSE={fa_rmse:.2f})")
ax.set_title("Observed space $(x_1, x_2)$: data vs. generation")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.legend(fontsize=8, loc="upper left")

# Panel 3: Posterior uncertainty over per-feature noise scales sigma_d
ax = axes[2]
dims = torch.arange(D).numpy()
sig_draws = sigma_post[0]  # (80, 6)
sig_mean = sig_draws.mean(0).numpy()
sig_lo = sig_draws.quantile(0.05, dim=0).numpy()
sig_hi = sig_draws.quantile(0.95, dim=0).numpy()
ax.errorbar(dims, sig_mean, yerr=[sig_mean - sig_lo, sig_hi - sig_mean], fmt="o", color="C0", capsize=4, lw=1.8, label="posterior mean (90% CI)")
ax.scatter(dims, noise_true.numpy(), s=65, marker="*", color="C3", zorder=5, label=r"true $\sigma_d$")
ax.set_xticks(dims)
ax.set_xticklabels([f"$d={d+1}$" for d in dims])
ax.set_title(r"Recovered per-feature noise scales $\sigma_d$")
ax.set_ylabel(r"$\sigma_d$")
ax.legend(fontsize=8, loc="upper left")

fig.suptitle("Bayesian Factor Analysis / Probabilistic PCA in BayesianDLL", fontsize=12)
plt.show()
