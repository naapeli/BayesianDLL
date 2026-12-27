r"""
Continuous-Time Flow Matching (MAP and Bayesian)
================================================

Flow Matching (Lipman et al., 2023) learns a continuous-time generative model
by fitting a neural velocity field :math:`v_\theta(x_t, t)` that transports
base Gaussian noise :math:`x_0 \sim \mathcal{N}(0, I)` to the data
distribution :math:`x_1 \sim p_{\mathrm{data}}` along the ODE

.. math::

    \frac{dx}{dt} = v_\theta(x, t), \qquad t \in [0, 1].

Unlike a normalizing flow guide, :math:`v_\theta` needs **no invertibility or
Jacobian-determinant constraint**—any smooth neural network works. Pairing
each noise batch :math:`x_0` with the data :math:`x_1` via Optimal Transport
(OT-CFM; Tong et al., 2023) eliminates crossing trajectories so the learned
velocity field is smooth and accurate. Along linear conditional paths
:math:`x_t = (1 - t) x_0 + t x_1` with target velocity :math:`u = x_1 - x_0`,
the Conditional Flow Matching objective per datum is

.. math::

    \mathcal{L}_i(\theta) = \mathbb{E}_{t, x_0}\!\left[\frac{1}{2\sigma^2}
    \|v_\theta(x_t, t) - (x_i - x_0)\|^2\right].

Approximating the inner expectation with :math:`K` independent :math:`(x_0, t)`
draws per datum turns this directly into a Gaussian regression likelihood
``Normal(v_pred, sigma * sqrt(K))`` inside a standard
:class:`~BayesianDLL.Model` (the :math:`\sqrt{K}` scaling preserves the exact
effective sample size :math:`N` of the data):

* ``Guide(model, default_family="delta")`` + :func:`~BayesianDLL.bbvi` gives
  minibatch **classic (MAP) Flow Matching**.
* ``Guide(model, default_family="mean_field")`` + :func:`~BayesianDLL.bbvi`
  gives **Bayesian Flow Matching**, capturing epistemic posterior uncertainty
  over the velocity field itself.
"""

import math

import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Variational import Guide, bbvi
from BayesianDLL.Deterministic import Concat, SiLU
from BayesianDLL.Distributions import Normal


torch.manual_seed(0)
dtype = torch.float64


# %%
# Two-moons dataset and Conditional Flow Matching pairs
# -----------------------------------------------------

def make_two_moons(n_samples=240, noise=0.045, seed=0):
    gen = torch.Generator().manual_seed(seed)
    n_top = n_samples // 2
    n_bot = n_samples - n_top
    t_top = torch.linspace(0, math.pi, n_top, dtype=dtype)
    t_bot = torch.linspace(0, math.pi, n_bot, dtype=dtype)
    top = torch.stack([torch.cos(t_top), torch.sin(t_top)], dim=-1)
    bot = torch.stack([1.0 - torch.cos(t_bot), 0.5 - torch.sin(t_bot)], dim=-1)
    X = torch.cat([top, bot], dim=0)
    X = X + noise * torch.randn(X.shape, generator=gen, dtype=dtype)
    X = (X - X.mean(dim=0)) / X.std(dim=0)
    return X


def time_features(t):
    """Smooth sinusoidal time embedding ``[t, sin(pi t), cos(pi t), sin(2 pi t), cos(2 pi t)]``."""
    return torch.cat(
        [t, torch.sin(math.pi * t), torch.cos(math.pi * t), torch.sin(2 * math.pi * t), torch.cos(2 * math.pi * t)],
        dim=-1,
    )


X_train = make_two_moons(n_samples=240, noise=0.045, seed=0)
K = 24  # Monte Carlo OT-coupled (x_0, t) draws per datum
N, D = X_train.shape

gen = torch.Generator().manual_seed(1)
x0_list, x1_list, t_list = [], [], []
for _ in range(K):
    x0_k = torch.randn(N, D, generator=gen, dtype=dtype)
    cost = torch.cdist(x0_k, X_train).pow(2).numpy()
    _, col_ind = linear_sum_assignment(cost)
    x0_list.append(x0_k)
    x1_list.append(X_train[col_ind])
    t_list.append(torch.rand(N, 1, generator=gen, dtype=dtype))
x0_rep = torch.cat(x0_list, dim=0)
x1_rep = torch.cat(x1_list, dim=0)
t_rep = torch.cat(t_list, dim=0)
xt_all = (1.0 - t_rep) * x0_rep + t_rep * x1_rep
t_feat_all = time_features(t_rep)
u_target = x1_rep - x0_rep


# %%
# Velocity-field model in BayesianDLL
# -----------------------------------
# A two-hidden-layer SiLU MLP maps ``[x_t, time_features(t)]`` to predicted
# velocity ``v_theta(x_t, t)``. Because the likelihood standard deviation is
# scaled by ``sigma * sqrt(K)``, posterior uncertainty reflects the true
# dataset size ``N`` rather than the Monte Carlo replication count ``N * K``.

in_dim = D + t_feat_all.shape[-1]
hidden = 48
sigma = 0.14


def build_flow_model(seed=0):
    torch.manual_seed(seed)
    with Model() as model:
        xt_in = Data("xt_in", xt_all, event_ndim=1)
        t_in = Data("t_in", t_feat_all, event_ndim=1)
        u_in = Data("u_in", u_target, event_ndim=1)

        W1 = RandomParameter("W1", Normal(0.0, 2.5), shape=(in_dim, hidden), initial_value=0.25 * torch.randn(in_dim, hidden, dtype=dtype))
        b1 = RandomParameter("b1", Normal(0.0, 2.5), shape=(hidden,), initial_value=torch.zeros(hidden, dtype=dtype))
        W2 = RandomParameter("W2", Normal(0.0, 2.5), shape=(hidden, hidden), initial_value=0.2 * torch.randn(hidden, hidden, dtype=dtype))
        b2 = RandomParameter("b2", Normal(0.0, 2.5), shape=(hidden,), initial_value=torch.zeros(hidden, dtype=dtype))
        W3 = RandomParameter("W3", Normal(0.0, 2.5), shape=(hidden, D), initial_value=0.1 * torch.randn(hidden, D, dtype=dtype))
        b3 = RandomParameter("b3", Normal(0.0, 2.5), shape=(D,), initial_value=torch.zeros(D, dtype=dtype))

        inp = Concat("inp", xt_in, t_in, dim=-1)
        h1 = SiLU("h1", inp @ W1 + b1)
        h2 = SiLU("h2", h1 @ W2 + b2)
        v_pred = h2 @ W3 + b3

        with plate("pairs", xt_in):
            ObservedParameter("u_obs", Normal(v_pred, sigma * math.sqrt(K)), u_in)

    return model


# %%
# 1. Classic Flow Matching (MAP via delta guide) and 2. Bayesian Flow Matching
# ----------------------------------------------------------------------------

fm_map = build_flow_model(seed=2)
guide_map = Guide(fm_map, default_family="delta")
map_hist = bbvi(
    fm_map,
    guide_map,
    n_samples=1,
    batch_size=256,
    epochs=1400,
    lr=1.5e-2,
    lrd=0.9988,
    verbose=False,
)
map_draws = guide_map.sample(1)
map_mode = {name: map_draws[name][0, 0] for name in ("W1", "b1", "W2", "b2", "W3", "b3")}

fm_bayes = build_flow_model(seed=2)
# Warm-start the mean-field guide from the MAP velocity field, then fit posterior uncertainty
for name, val in map_mode.items():
    fm_bayes.params[name].set_constrained_value(val.clone())
guide_fm = Guide(fm_bayes, default_family="mean_field", init_scale=0.025)
elbo_hist = bbvi(
    fm_bayes,
    guide_fm,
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
# ODE generation (midpoint integrator)
# ------------------------------------

def velocity(params, x, t_scalar):
    t_col = torch.full((x.shape[0], 1), float(t_scalar), dtype=x.dtype)
    inp = torch.cat([x, time_features(t_col)], dim=-1)
    h1 = torch.nn.functional.silu(inp @ params["W1"] + params["b1"])
    h2 = torch.nn.functional.silu(h1 @ params["W2"] + params["b2"])
    return h2 @ params["W3"] + params["b3"]


def integrate_flow(params, x0, steps=50, record_path=False):
    x = x0.clone()
    dt = 1.0 / steps
    path = [x.clone()] if record_path else None
    for s in range(steps):
        t = s * dt
        v1 = velocity(params, x, t)
        x_mid = x + 0.5 * dt * v1
        v2 = velocity(params, x_mid, t + 0.5 * dt)
        x = x + dt * v2
        if record_path:
            path.append(x.clone())
    return (x, torch.stack(path, dim=0)) if record_path else x


torch.manual_seed(42)
x0_gen = torch.randn(500, D, dtype=dtype)
gen_map, traj = integrate_flow(map_mode, x0_gen, steps=50, record_path=True)

# Evaluate velocity-field epistemic uncertainty at t = 0.80, where the flow
# bifurcates cleanly onto the upper and lower moons.
t_eval = 0.80
post_draws = guide_fm.sample(60)
gx = torch.linspace(-2.4, 2.4, 36, dtype=dtype)
gy = torch.linspace(-2.4, 2.4, 36, dtype=dtype)
GX, GY = torch.meshgrid(gx, gy, indexing="xy")
grid_pts = torch.stack([GX.reshape(-1), GY.reshape(-1)], dim=-1)

v_samples = []
for s in range(60):
    p_s = {k: post_draws[k][0, s] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
    v_samples.append(velocity(p_s, grid_pts, t_eval))
v_samples = torch.stack(v_samples, dim=0)  # (60, G, 2)
v_mean = v_samples.mean(dim=0).reshape(GX.shape[0], GX.shape[1], 2)
v_std = v_samples.std(dim=0).norm(dim=-1).reshape(GX.shape)

# Draw generated clouds from 5 distinct posterior velocity fields
bayes_clouds = []
for s in range(5):
    p_s = {k: post_draws[k][0, s] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
    bayes_clouds.append(integrate_flow(p_s, x0_gen[:120], steps=50))
bayes_clouds = torch.cat(bayes_clouds, dim=0)


# %%
# Visualising ODE transport, generated samples, and velocity uncertainty
# ----------------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), layout="constrained")

# Panel 1: ODE trajectories from N(0, I) to two-moons
ax = axes[0]
for idx in range(30):
    ax.plot(traj[:, idx, 0], traj[:, idx, 1], color="C0", alpha=0.35, lw=1.0)
ax.scatter(traj[0, :30, 0], traj[0, :30, 1], s=18, color="gray", label=r"$x_0 \sim \mathcal{N}(0, I)$")
ax.scatter(traj[-1, :30, 0], traj[-1, :30, 1], s=22, color="C3", zorder=3, label=r"$x_1$ (generated)")
ax.scatter(X_train[:, 0], X_train[:, 1], s=9, color="black", alpha=0.2, label="data")
ax.set_title("ODE transport trajectories ($t = 0 \\to 1$)")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-2.4, 2.4)
ax.set_ylim(-2.4, 2.4)
ax.set_aspect("equal")
ax.legend(fontsize=8, loc="upper right")

# Panel 2: MAP vs. Bayesian Flow Matching generated samples
ax = axes[1]
ax.scatter(X_train[:, 0], X_train[:, 1], s=18, color="lightgray", label="training data")
ax.scatter(gen_map[:, 0], gen_map[:, 1], s=9, alpha=0.65, color="C0", label="MAP Flow Matching")
ax.scatter(bayes_clouds[:, 0], bayes_clouds[:, 1], s=6, alpha=0.25, color="C1", label="Bayesian FM (5 posterior draws)")
ax.set_title("Generated samples: MAP vs. Bayesian FM")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-2.4, 2.4)
ax.set_ylim(-2.4, 2.4)
ax.set_aspect("equal")
ax.legend(fontsize=8, loc="upper right")

# Panel 3: Epistemic uncertainty & mean flow streamlines at t = 0.80
ax = axes[2]
cf = ax.contourf(GX.numpy(), GY.numpy(), v_std.numpy(), levels=14, cmap="magma", alpha=0.88)
ax.streamplot(
    gx.numpy(),
    gy.numpy(),
    v_mean[:, :, 0].numpy(),
    v_mean[:, :, 1].numpy(),
    color="white",
    density=1.05,
    linewidth=0.85,
    arrowsize=0.9,
)
ax.scatter(X_train[:, 0], X_train[:, 1], s=10, color="cyan", edgecolors="black", linewidths=0.3, alpha=0.85)
fig.colorbar(cf, ax=ax, shrink=0.85, label=r"$\mathrm{sd}_\theta\|v_\theta(x, 0.8)\|$")
ax.set_title(r"Bayesian velocity field & uncertainty ($t = 0.8$)")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-2.4, 2.4)
ax.set_ylim(-2.4, 2.4)
ax.set_aspect("equal")

fig.suptitle("Continuous-Time Flow Matching (MAP & Bayesian) in BayesianDLL", fontsize=12)
plt.show()
