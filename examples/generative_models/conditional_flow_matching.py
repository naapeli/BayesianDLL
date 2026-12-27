r"""
Conditional Flow Matching and Classifier-Free Guidance
======================================================

Conditional generative models sample from :math:`p(x \mid c)` given a class
label or covariate :math:`c`. In **Conditional Flow Matching** with
**Classifier-Free Guidance (CFG)** (Ho & Salimans, 2022), a single velocity
network :math:`v_\theta(x_t, t, c)` is trained both conditionally (given
one-hot :math:`c`) and unconditionally (randomly dropping :math:`c` to a null
zero vector :math:`\varnothing` during training).

At generation time, the guided velocity interpolates or extrapolates between
the unconditional and conditional fields with guidance scale :math:`w`:

.. math::

    v_{\mathrm{CFG}}(x, t, c) = (1 - w)\, v_\theta(x, t, \varnothing)
    + w\, v_\theta(x, t, c).

* :math:`w = 0` generates unconditionally across all classes;
* :math:`w = 1` samples from the conditional distribution :math:`p(x \mid c)`;
* :math:`w > 1` sharpens samples toward the high-density core of class :math:`c`.

As in :doc:`flow_matching`, fitting with ``default_family="delta"`` gives MAP
conditional flow matching while ``default_family="mean_field"`` adds Bayesian
uncertainty over the class-conditional velocity field.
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
# Three-petal labeled 2D dataset and OT-CFM pairs with label dropout
# ------------------------------------------------------------------

def make_three_petals(n_per_class=90, noise=0.07, seed=0):
    gen = torch.Generator().manual_seed(seed)
    xs, cs = [], []
    base_angles = [math.pi / 2, math.pi / 2 + 2 * math.pi / 3, math.pi / 2 + 4 * math.pi / 3]
    for cid, base in enumerate(base_angles):
        theta = base + 1.05 * (torch.rand(n_per_class, generator=gen, dtype=dtype) - 0.5)
        r = 1.65 + 0.2 * torch.cos(3 * (theta - base))
        x = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=-1)
        x = x + noise * torch.randn(n_per_class, 2, generator=gen, dtype=dtype)
        xs.append(x)
        cs.append(torch.full((n_per_class,), cid, dtype=torch.long))
    X = torch.cat(xs, dim=0)
    c = torch.cat(cs, dim=0)
    return X, c


def time_features(t):
    return torch.cat(
        [t, torch.sin(math.pi * t), torch.cos(math.pi * t), torch.sin(2 * math.pi * t), torch.cos(2 * math.pi * t)],
        dim=-1,
    )


X_train, c_train = make_three_petals(n_per_class=90, noise=0.07, seed=0)
n_classes = 3
N, D = X_train.shape
K = 20
p_uncond = 0.20  # probability of dropping the class label for CFG

gen = torch.Generator().manual_seed(1)
x0_list, x1_list, t_list, c_list = [], [], [], []
for k in range(K):
    if k < int(K * p_uncond):
        # Unconditional OT pairs with null condition c = [0, 0, 0]
        x0_k = torch.randn(N, D, generator=gen, dtype=dtype)
        _, col_ind = linear_sum_assignment(torch.cdist(x0_k, X_train).pow(2).numpy())
        x0_list.append(x0_k)
        x1_list.append(X_train[col_ind])
        t_list.append(torch.rand(N, 1, generator=gen, dtype=dtype))
        c_list.append(torch.zeros(N, n_classes, dtype=dtype))
    else:
        # Class-conditional OT pairs matched within each class
        for cid in range(n_classes):
            Xc = X_train[c_train == cid]
            nc = len(Xc)
            x0_k = torch.randn(nc, D, generator=gen, dtype=dtype)
            _, col_ind = linear_sum_assignment(torch.cdist(x0_k, Xc).pow(2).numpy())
            onehot = torch.zeros(nc, n_classes, dtype=dtype)
            onehot[:, cid] = 1.0
            x0_list.append(x0_k)
            x1_list.append(Xc[col_ind])
            t_list.append(torch.rand(nc, 1, generator=gen, dtype=dtype))
            c_list.append(onehot)

x0_rep = torch.cat(x0_list, dim=0)
x1_rep = torch.cat(x1_list, dim=0)
t_rep = torch.cat(t_list, dim=0)
c_rep = torch.cat(c_list, dim=0)
xt_all = (1.0 - t_rep) * x0_rep + t_rep * x1_rep
t_feat_all = time_features(t_rep)
u_target = x1_rep - x0_rep


# %%
# Conditional velocity-field model in BayesianDLL
# -----------------------------------------------

in_dim = D + t_feat_all.shape[-1] + n_classes
hidden = 48
sigma = 0.14


def build_cfm_model(seed=0):
    torch.manual_seed(seed)
    with Model() as model:
        xt_in = Data("xt_in", xt_all, event_ndim=1)
        t_in = Data("t_in", t_feat_all, event_ndim=1)
        c_in = Data("c_in", c_rep, event_ndim=1)
        u_in = Data("u_in", u_target, event_ndim=1)

        W1 = RandomParameter("W1", Normal(0.0, 2.5), shape=(in_dim, hidden), initial_value=0.25 * torch.randn(in_dim, hidden, dtype=dtype))
        b1 = RandomParameter("b1", Normal(0.0, 2.5), shape=(hidden,), initial_value=torch.zeros(hidden, dtype=dtype))
        W2 = RandomParameter("W2", Normal(0.0, 2.5), shape=(hidden, hidden), initial_value=0.2 * torch.randn(hidden, hidden, dtype=dtype))
        b2 = RandomParameter("b2", Normal(0.0, 2.5), shape=(hidden,), initial_value=torch.zeros(hidden, dtype=dtype))
        W3 = RandomParameter("W3", Normal(0.0, 2.5), shape=(hidden, D), initial_value=0.1 * torch.randn(hidden, D, dtype=dtype))
        b3 = RandomParameter("b3", Normal(0.0, 2.5), shape=(D,), initial_value=torch.zeros(D, dtype=dtype))

        inp = Concat("inp", xt_in, t_in, c_in, dim=-1)
        h1 = SiLU("h1", inp @ W1 + b1)
        h2 = SiLU("h2", h1 @ W2 + b2)
        v_pred = h2 @ W3 + b3

        with plate("pairs", xt_in):
            ObservedParameter("u_obs", Normal(v_pred, sigma * math.sqrt(K)), u_in)

    return model


# %%
# Training MAP and Bayesian Conditional Flow Matching
# ---------------------------------------------------

cfm_map = build_cfm_model(seed=2)
guide_map = Guide(cfm_map, default_family="delta")
map_hist = bbvi(
    cfm_map,
    guide_map,
    n_samples=1,
    batch_size=256,
    epochs=1300,
    lr=1.5e-2,
    lrd=0.9988,
    verbose=False,
)
map_draws = guide_map.sample(1)
map_mode = {k: map_draws[k][0, 0] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}

cfm_bayes = build_cfm_model(seed=2)
for name, val in map_mode.items():
    cfm_bayes.params[name].set_constrained_value(val.clone())
guide_bayes = Guide(cfm_bayes, default_family="mean_field", init_scale=0.025)
elbo_hist = bbvi(
    cfm_bayes,
    guide_bayes,
    n_samples=1,
    batch_size=256,
    epochs=550,
    lr=5e-3,
    lrd=0.9988,
    verbose=False,
)

print(f"MAP final minibatch log-joint : {sum(map_hist[-20:]) / 20:8.2f}")
print(f"BBVI final minibatch ELBO     : {sum(elbo_hist[-20:]) / 20:8.2f}")


# %%
# Sampling with Classifier-Free Guidance (CFG)
# --------------------------------------------

def velocity(params, x, t_scalar, c_vec):
    t_col = torch.full((x.shape[0], 1), float(t_scalar), dtype=x.dtype)
    c_mat = c_vec.unsqueeze(0).expand(x.shape[0], -1)
    inp = torch.cat([x, time_features(t_col), c_mat], dim=-1)
    h1 = torch.nn.functional.silu(inp @ params["W1"] + params["b1"])
    h2 = torch.nn.functional.silu(h1 @ params["W2"] + params["b2"])
    return h2 @ params["W3"] + params["b3"]


def sample_cfg(params, class_id, guidance=1.0, n_samples=160, steps=45, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n_samples, D, generator=gen, dtype=dtype)
    c_null = torch.zeros(n_classes, dtype=dtype)
    c_cond = torch.zeros(n_classes, dtype=dtype)
    if class_id is not None:
        c_cond[class_id] = 1.0
    dt = 1.0 / steps

    def guided_v(x_cur, t_cur):
        if guidance == 0.0 or class_id is None:
            return velocity(params, x_cur, t_cur, c_null)
        if guidance == 1.0:
            return velocity(params, x_cur, t_cur, c_cond)
        v_u = velocity(params, x_cur, t_cur, c_null)
        v_c = velocity(params, x_cur, t_cur, c_cond)
        return (1.0 - guidance) * v_u + guidance * v_c

    for s in range(steps):
        t = s * dt
        v1 = guided_v(x, t)
        v2 = guided_v(x + 0.5 * dt * v1, t + 0.5 * dt)
        x = x + dt * v2
    return x


gen_by_class = [sample_cfg(map_mode, cid, guidance=1.5, n_samples=160, seed=10 + cid) for cid in range(n_classes)]
gen_cfg = {w: sample_cfg(map_mode, class_id=0, guidance=w, n_samples=220, seed=42) for w in (0.0, 1.0, 2.5)}

# Bayesian epistemic uncertainty of class-0 velocity field at t = 0.75
post_draws = guide_bayes.sample(60)
gx = torch.linspace(-2.6, 2.6, 36, dtype=dtype)
gy = torch.linspace(-2.6, 2.6, 36, dtype=dtype)
GX, GY = torch.meshgrid(gx, gy, indexing="xy")
grid_pts = torch.stack([GX.reshape(-1), GY.reshape(-1)], dim=-1)
c0_vec = torch.tensor([1.0, 0.0, 0.0], dtype=dtype)

v_samples = []
for s in range(60):
    p_s = {k: post_draws[k][0, s] for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
    v_samples.append(velocity(p_s, grid_pts, 0.75, c0_vec))
v_samples = torch.stack(v_samples, dim=0)
v_mean = v_samples.mean(dim=0).reshape(GX.shape[0], GX.shape[1], 2)
v_std = v_samples.std(dim=0).norm(dim=-1).reshape(GX.shape)


# %%
# Visualising conditional samples, CFG guidance scales, and velocity uncertainty
# ------------------------------------------------------------------------------

fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), layout="constrained")
palette = ["C0", "C1", "C2"]

# Panel 1: Class-conditional samples (w = 1.5)
ax = axes[0]
ax.scatter(X_train[:, 0], X_train[:, 1], s=14, color="lightgray", label="training data")
for cid in range(n_classes):
    pts = gen_by_class[cid]
    ax.scatter(pts[:, 0], pts[:, 1], s=11, alpha=0.65, color=palette[cid], label=f"class {cid}")
ax.set_title("Class-conditional generation ($w = 1.5$)")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-2.6, 2.6)
ax.set_ylim(-2.6, 2.6)
ax.set_aspect("equal")
ax.legend(fontsize=8, loc="lower right")

# Panel 2: Effect of Classifier-Free Guidance scale w on class 0
ax = axes[1]
ax.scatter(X_train[:, 0], X_train[:, 1], s=14, color="lightgray", label="all data")
cfg_styles = [(0.0, "C4", "w = 0.0 (uncond.)"), (1.0, "C0", "w = 1.0 (cond.)"), (2.5, "C3", "w = 2.5 (guided)")]
for w, col, lbl in cfg_styles:
    pts = gen_cfg[w]
    ax.scatter(pts[:, 0], pts[:, 1], s=10, alpha=0.5, color=col, label=lbl)
ax.set_title("Classifier-Free Guidance for class 0")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-2.6, 2.6)
ax.set_ylim(-2.6, 2.6)
ax.set_aspect("equal")
ax.legend(fontsize=8, loc="lower right")

# Panel 3: Bayesian class-0 velocity field & epistemic uncertainty at t = 0.75
ax = axes[2]
cf = ax.contourf(GX.numpy(), GY.numpy(), v_std.numpy(), levels=14, cmap="magma", alpha=0.88)
ax.streamplot(
    gx.numpy(),
    gy.numpy(),
    v_mean[:, :, 0].numpy(),
    v_mean[:, :, 1].numpy(),
    color="white",
    density=1.0,
    linewidth=0.85,
    arrowsize=0.9,
)
X_c0 = X_train[c_train == 0]
ax.scatter(X_c0[:, 0], X_c0[:, 1], s=12, color="cyan", edgecolors="black", linewidths=0.3, alpha=0.9)
fig.colorbar(cf, ax=ax, shrink=0.85, label=r"$\mathrm{sd}_\theta\|v_\theta(x, 0.75, c{=}0)\|$")
ax.set_title(r"Bayesian velocity uncertainty ($c = 0, t = 0.75$)")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.set_xlim(-2.6, 2.6)
ax.set_ylim(-2.6, 2.6)
ax.set_aspect("equal")

fig.suptitle("Conditional Flow Matching & Classifier-Free Guidance in BayesianDLL", fontsize=12)
plt.show()
