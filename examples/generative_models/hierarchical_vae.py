r"""
Hierarchical VAE with Structured Amortized Guide
================================================

A **Hierarchical Variational Autoencoder** stacks multiple layers of latent
variables :math:`z_2 \to z_1 \to x`, allowing the top-level latent :math:`z_2`
to capture coarse global position along a manifold while the lower-level latent
:math:`z_1 \mid z_2` captures fine local variation around it.

In ``BayesianDLL``, a structured amortized posterior
:math:`q_\phi(z_2 \mid x)\, q_\phi(z_1 \mid z_2, x)` is written directly using
a structured :class:`~BayesianDLL.Variational.Group` inside
``with Guide(model, default_family="delta")``:

.. code-block:: python

    with Group(["z2", "z1"]):
        with plate("data", x_data):
            q_z2 = RandomParameter("z2", Normal(z2_mu, z2_sd))
            RandomParameter("z1", Normal(z1_mu(q_z2, x_data), z1_sd))

Both local latents :math:`(z_2, z_1)` are subsampled jointly by
:func:`~BayesianDLL.bbvi` with ``batch_size``, propagating pathwise gradients
through the entire conditional encoder chain :math:`x \to z_2 \to z_1`.
"""

import math

import matplotlib.pyplot as plt
import torch

from BayesianDLL import (
    Data,
    Group,
    Guide,
    Model,
    ObservedParameter,
    RandomParameter,
    VariationalParameter,
    bbvi,
    plate,
)
from BayesianDLL.Deterministic import Concat, Exp, SiLU
from BayesianDLL.Distributions import Normal
from BayesianDLL.Distributions.Transforms import LogTransform


torch.manual_seed(0)
dtype = torch.float64


# %%
# Multi-scale curved 2D ribbon dataset
# ------------------------------------
# A 1D global coordinate ``t ~ N(0, 1)`` traces an S-shaped spine, while
# local 2D variation thickens the spine into a curved ribbon.

def make_ribbon(n=280, seed=0):
    gen = torch.Generator().manual_seed(seed)
    t = torch.randn(n, generator=gen, dtype=dtype).clamp(-2.2, 2.2)
    spine_x = 1.2 * t
    spine_y = 1.25 * torch.sin(1.3 * t)
    # Local orthogonal thickening (wider near the centre, tighter at the ends)
    local_noise = 0.22 * torch.randn(n, 2, generator=gen, dtype=dtype)
    X = torch.stack([spine_x, spine_y], dim=-1) + local_noise
    return X, t


X_train, t_train = make_ribbon(n=280, seed=0)
X_test, t_test = make_ribbon(n=90, seed=1)
data_dim, d_z2, d_z1, hidden = 2, 1, 2, 16
obs_sd = 0.08


# %%
# Two-level generative model and structured amortized encoder
# -----------------------------------------------------------

torch.manual_seed(2)
with Model() as hvae:
    x_data = Data("x", X_train, event_ndim=1)

    # Prior p(z1 | z2) MLP
    Wp1 = RandomParameter("Wp1", Normal(0.0, 2.0), shape=(d_z2, hidden), initial_value=0.4 * torch.randn(d_z2, hidden, dtype=dtype))
    bp1 = RandomParameter("bp1", Normal(0.0, 2.0), shape=(hidden,), initial_value=torch.zeros(hidden, dtype=dtype))
    Wp2 = RandomParameter("Wp2", Normal(0.0, 2.0), shape=(hidden, d_z1), initial_value=0.3 * torch.randn(hidden, d_z1, dtype=dtype))
    bp2 = RandomParameter("bp2", Normal(0.0, 2.0), shape=(d_z1,), initial_value=torch.zeros(d_z1, dtype=dtype))
    prior_z1_log_sd = RandomParameter("prior_z1_log_sd", Normal(-0.8, 0.6), shape=(d_z1,), initial_value=torch.full((d_z1,), -1.0, dtype=dtype))

    # Decoder p(x | z1) MLP
    Wd1 = RandomParameter("Wd1", Normal(0.0, 2.0), shape=(d_z1, hidden), initial_value=0.35 * torch.randn(d_z1, hidden, dtype=dtype))
    bd1 = RandomParameter("bd1", Normal(0.0, 2.0), shape=(hidden,), initial_value=torch.zeros(hidden, dtype=dtype))
    Wd2 = RandomParameter("Wd2", Normal(0.0, 2.0), shape=(hidden, data_dim), initial_value=0.3 * torch.randn(hidden, data_dim, dtype=dtype))
    bd2 = RandomParameter("bd2", Normal(0.0, 2.0), shape=(data_dim,), initial_value=torch.zeros(data_dim, dtype=dtype))

    z1_prior_scale = Exp("z1_prior_scale", prior_z1_log_sd)
    with plate("data", x_data):
        z2 = RandomParameter("z2", Normal(0.0, 1.0), shape=(d_z2,))
        hp = SiLU("hp", z2 @ Wp1 + bp1)
        z1_prior_mu = hp @ Wp2 + bp2
        z1 = RandomParameter("z1", Normal(z1_prior_mu, z1_prior_scale), shape=(d_z1,))
        hd = SiLU("hd", z1 @ Wd1 + bd1)
        x_hat = hd @ Wd2 + bd2
        ObservedParameter("x_obs", Normal(x_hat, obs_sd), x_data)

with Guide(hvae, default_family="delta") as guide:
    # Shared encoder trunk h(x) + top-level q(z2 | x) + conditional q(z1 | z2, x)
    We1 = VariationalParameter("We1", 0.35 * torch.randn(data_dim, hidden, dtype=dtype))
    be1 = VariationalParameter("be1", torch.zeros(hidden, dtype=dtype))
    Wz2_mu = VariationalParameter("Wz2_mu", 0.25 * torch.randn(hidden, d_z2, dtype=dtype))
    bz2_mu = VariationalParameter("bz2_mu", torch.zeros(d_z2, dtype=dtype))
    z2_sd = VariationalParameter("z2_sd", torch.full((d_z2,), 0.3, dtype=dtype), transform=LogTransform())

    Wz1_h = VariationalParameter("Wz1_h", 0.25 * torch.randn(hidden + d_z2, hidden, dtype=dtype))
    bz1_h = VariationalParameter("bz1_h", torch.zeros(hidden, dtype=dtype))
    Wz1_mu = VariationalParameter("Wz1_mu", 0.25 * torch.randn(hidden, d_z1, dtype=dtype))
    bz1_mu = VariationalParameter("bz1_mu", torch.zeros(d_z1, dtype=dtype))
    z1_sd = VariationalParameter("z1_sd", torch.full((d_z1,), 0.2, dtype=dtype), transform=LogTransform())

    with Group(["z2", "z1"]):
        with plate("data", x_data):
            h_enc = SiLU("h_enc", x_data @ We1 + be1)
            q_z2 = RandomParameter("z2", Normal(h_enc @ Wz2_mu + bz2_mu, z2_sd))
            z2_and_h = Concat("z2_and_h", h_enc, q_z2, dim=-1)
            h_z1 = SiLU("h_z1", z2_and_h @ Wz1_h + bz1_h)
            RandomParameter("z1", Normal(h_z1 @ Wz1_mu + bz1_mu, z1_sd))


# %%
# Training with minibatch BBVI and KL annealing
# ---------------------------------------------

elbo_hist = bbvi(
    hvae,
    guide,
    n_samples=1,
    epochs=750,
    lr=0.02,
    lrd=0.9985,
    batch_size=48,
    kl_annealing=140,
    verbose=False,
)
print(f"Final minibatch ELBO: {sum(elbo_hist[-20:]) / 20:.2f}")


# %%
# Inspecting the two latent levels and ancestral generation
# ---------------------------------------------------------

x_data.set_value(X_test)
test_draws = guide.sample(30)
z2_test_draws = test_draws["z2"][0]  # (30, N_test, 1)
params = {k: test_draws[k][0, 0] for k in ("Wp1", "bp1", "Wp2", "bp2", "Wd1", "bd1", "Wd2", "bd2")}
scale_z1 = torch.exp(test_draws["prior_z1_log_sd"][0, 0])


def sample_z1_given_z2(z2_pts, seed=0):
    gen = torch.Generator().manual_seed(seed)
    hp_v = torch.nn.functional.silu(z2_pts @ params["Wp1"] + params["bp1"])
    mu_z1 = hp_v @ params["Wp2"] + params["bp2"]
    return mu_z1 + scale_z1 * torch.randn(z2_pts.shape[0], d_z1, generator=gen, dtype=dtype)


def decode_z1(z1_pts):
    hd_v = torch.nn.functional.silu(z1_pts @ params["Wd1"] + params["bd1"])
    return hd_v @ params["Wd2"] + params["bd2"]


# Conditional generation: hold top-level z2 fixed at 3 anchors and sample z1 ~ p(z1 | z2)
anchors = [-1.3, 0.0, 1.3]
cond_gens = []
for idx, z2_val in enumerate(anchors):
    z2_anchor = torch.full((120, 1), z2_val, dtype=dtype)
    z1_cond = sample_z1_given_z2(z2_anchor, seed=10 + idx)
    cond_gens.append(decode_z1(z1_cond) + obs_sd * torch.randn(120, data_dim, dtype=dtype))

# Unconditional ancestral generation: z2 ~ N(0, 1) -> z1 ~ p(z1 | z2) -> x ~ p(x | z1)
torch.manual_seed(42)
z2_prior = torch.randn(360, d_z2, dtype=dtype)
z1_prior = sample_z1_given_z2(z2_prior, seed=43)
x_gen = decode_z1(z1_prior) + obs_sd * torch.randn(360, data_dim, dtype=dtype)


# %%
# Visualising the latent hierarchy and conditional vs. unconditional sampling
# ---------------------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), layout="constrained")
palette = ["C0", "C1", "C2"]

# Panel 1: Top-level aggregate posterior q_phi(z2 | x_test) vs. N(0, 1) prior
ax = axes[0]
ax.hist(z2_test_draws.reshape(-1).numpy(), bins=26, density=True, alpha=0.6, color="C0", label=r"aggregate $q_\phi(z_2 \mid x_{\mathrm{test}})$")
zg = torch.linspace(-3.2, 3.2, 200, dtype=dtype)
prior_pdf = torch.exp(-0.5 * zg ** 2) / math.sqrt(2 * math.pi)
ax.plot(zg.numpy(), prior_pdf.numpy(), "k--", lw=1.8, label=r"prior $\mathcal{N}(0, 1)$")
ax.set_title(r"Top-level latent $q_\phi(z_2 \mid x_{\mathrm{test}})$")
ax.set_xlabel("$z_2$")
ax.set_ylabel("density")
ax.legend(fontsize=8, loc="upper right")

# Panel 2: Fixing top-level z2 at 3 anchors and varying lower-level z1 ~ p(z1 | z2)
ax = axes[1]
ax.scatter(X_train[:, 0], X_train[:, 1], s=14, color="lightgray", label="training data")
for idx, (z2_val, pts) in enumerate(zip(anchors, cond_gens)):
    ax.scatter(pts[:, 0], pts[:, 1], s=12, alpha=0.65, color=palette[idx], label=f"$z_2 = {z2_val:+.1f}$")
ax.set_title(r"Local variation: fixed $z_2$, sample $z_1 \sim p(z_1 \mid z_2)$")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.legend(fontsize=8, loc="upper left")

# Panel 3: Full ancestral prior generation z2 -> z1 -> x
ax = axes[2]
ax.scatter(X_train[:, 0], X_train[:, 1], s=18, color="lightgray", label="training data")
ax.scatter(x_gen[:, 0], x_gen[:, 1], s=11, alpha=0.6, color="C0", label=r"generated $z_2 \to z_1 \to x$")
ax.set_title(r"Ancestral generation $z_2 \to z_1 \to x$")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-3.2, 3.2)
ax.set_ylim(-2.2, 2.2)
ax.legend(fontsize=8, loc="upper left")

fig.suptitle("Hierarchical VAE with Structured Amortized Guide in BayesianDLL", fontsize=12)
plt.show()
