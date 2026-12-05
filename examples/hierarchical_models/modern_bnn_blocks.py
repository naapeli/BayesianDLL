"""
Modern Bayesian Neural Network Blocks with BBVI
===============================================

Modern neural architectures combine smooth activations (``GELU``, ``SiLU``) or
rectified linear units (``ReLU``) with ``LayerNorm`` and structured tensor
manipulations (``Reshape``, ``Transpose``). All of these blocks are implemented
with hand-written VJPs in :mod:`BayesianDLL.Deterministic` and compose directly
with operator syntax (``@``, ``+``, ``*``).

Here we build a compact structured residual network for 1D regression on
``y = sin(1.8 x) + 0.35 * max(0, x) + noise``:

1. An input projection ``x @ W_in + b_in`` maps ``(N, 1)`` to ``(N, H)`` with
   ``H = 8`` hidden features, followed by an activation (``ReLU``, ``GELU``,
   or ``SiLU``) and ``LayerNorm`` with learnable scale and shift.
2. A grouped channel-mixing layer reshapes ``(N, H)`` into ``(N, 2, H // 2)``
   via ``Reshape``, swaps the group and channel axes with ``Transpose``, mixes
   across the two feature groups via ``@ W_mix``, and reshapes back to ``(N, H)``.
3. A residual connection ``h + 0.5 * mixed`` feeds the output head ``@ w_out + b_out``.

Each variant is fitted with black-box variational inference (``bbvi``) using a
mean-field ``Guide``. The figures compare the ELBO curves and the posterior
predictive curves with 90% credible bands across ``ReLU``, ``GELU``, and ``SiLU``.
"""

import math

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Guide, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Deterministic import Exp, GELU, LayerNorm, ReLU, Reshape, SiLU, Transpose
from BayesianDLL.Distributions import Normal
from BayesianDLL.Variational import bbvi


torch.manual_seed(12)

n_obs = 48
n_hidden = 8
x_raw = torch.cat([
    torch.linspace(-2.6, -0.4, n_obs // 2, dtype=torch.float64),
    torch.linspace(0.4, 2.6, n_obs - n_obs // 2, dtype=torch.float64),
])


def target_fn(t):
    return torch.sin(1.8 * t) + 0.35 * torch.relu(t)


y_raw = target_fn(x_raw) + 0.14 * torch.randn(n_obs, dtype=torch.float64)
x_mean, x_std = x_raw.mean(), x_raw.std()
y_mean, y_std = y_raw.mean(), y_raw.std()
x = (x_raw - x_mean) / x_std
y = (y_raw - y_mean) / y_std

ACTIVATIONS = {"ReLU": ReLU, "GELU": GELU, "SiLU": SiLU}


def build_model(act_name):
    act_cls = ACTIVATIONS[act_name]
    with Model() as model:
        x_in = Data("x_in", x.unsqueeze(-1), event_ndim=1)
        W_in = RandomParameter("W_in", Normal(0.0, 1.5), shape=(1, n_hidden),
                               initial_value=1.2 * torch.randn(1, n_hidden, dtype=torch.float64))
        b_in = RandomParameter("b_in", Normal(0.0, 1.0), shape=(n_hidden,),
                               initial_value=0.1 * torch.randn(n_hidden, dtype=torch.float64))
        gamma = RandomParameter("gamma", Normal(1.0, 0.3), shape=(n_hidden,),
                                initial_value=torch.ones(n_hidden, dtype=torch.float64))
        beta = RandomParameter("beta", Normal(0.0, 0.3), shape=(n_hidden,),
                               initial_value=torch.zeros(n_hidden, dtype=torch.float64))
        W_mix = RandomParameter("W_mix", Normal(0.0, 1.0 / math.sqrt(2)), shape=(2, 2),
                                initial_value=0.5 * torch.eye(2, dtype=torch.float64) + 0.1 * torch.randn(2, 2, dtype=torch.float64))
        w_out = RandomParameter("w_out", Normal(0.0, 1.5 / math.sqrt(n_hidden)), shape=(n_hidden,),
                                initial_value=torch.randn(n_hidden, dtype=torch.float64) / math.sqrt(n_hidden))
        b_out = RandomParameter("b_out", Normal(0.0, 1.0))
        sigma = Exp("sigma", RandomParameter("log_sigma", Normal(math.log(0.2), 0.3),
                                             initial_value=torch.tensor([math.log(0.2)], dtype=torch.float64)))

        h = act_cls("h_act", x_in @ W_in + b_in)
        h_norm = LayerNorm("h_norm", h, weight=gamma, bias=beta)
        grouped = Reshape("grouped", h_norm, (-1, 2, n_hidden // 2))
        transposed = Transpose("transposed", grouped, dim0=-2, dim1=-1)
        mixed = Reshape("mixed", transposed @ W_mix, (-1, n_hidden))
        residual = h_norm + 0.5 * act_cls("mix_act", mixed)
        f = residual @ w_out + b_out

        with plate("observations", x_in):
            ObservedParameter("y", Normal(f, sigma), y)
    return model, x_in, f


# %%
# Fitting ReLU, GELU, and SiLU variants with BBVI
# -----------------------------------------------
grid_raw = torch.linspace(-3.2, 3.2, 160, dtype=torch.float64)
grid = ((grid_raw - x_mean) / x_std).unsqueeze(-1)


def eval_network(act_name, trace, grid_tensor):
    act_fn = {"ReLU": torch.relu, "GELU": torch.nn.functional.gelu, "SiLU": torch.nn.functional.silu}[act_name]
    W_in = trace["W_in"].squeeze(0)
    b_in = trace["b_in"].squeeze(0)
    gamma = trace["gamma"].squeeze(0)
    beta = trace["beta"].squeeze(0)
    W_mix = trace["W_mix"].squeeze(0)
    w_out = trace["w_out"].squeeze(0)
    b_out = trace["b_out"].squeeze(0)

    h = act_fn(grid_tensor.unsqueeze(0) @ W_in + b_in.unsqueeze(1))
    mean = h.mean(dim=-1, keepdim=True)
    var = ((h - mean) ** 2).mean(dim=-1, keepdim=True)
    h_norm = (h - mean) * torch.rsqrt(var + 1e-5) * gamma.unsqueeze(1) + beta.unsqueeze(1)
    grouped = h_norm.reshape(h_norm.shape[0], -1, 2, n_hidden // 2)
    transposed = grouped.transpose(-2, -1)
    mixed = (transposed @ W_mix.unsqueeze(1)).reshape(h_norm.shape[0], -1, n_hidden)
    residual = h_norm + 0.5 * act_fn(mixed)
    f_std = (residual @ w_out.unsqueeze(-1)).squeeze(-1) + b_out
    return y_mean + y_std * f_std


fits = {}
for seed_idx, act_name in enumerate(ACTIVATIONS):
    torch.manual_seed(10 + seed_idx)
    model, x_in, _ = build_model(act_name)
    guide = Guide(model, default_family="mean_field", init_scale=0.05)
    history = bbvi(model, guide, n_samples=2, epochs=450, lr=0.035, lrd=0.997,
                   callback_frequency=10, verbose=False)
    trace = guide.sample(200)
    f_draws = eval_network(act_name, trace, grid)
    rms = (f_draws.mean(0) - target_fn(grid_raw))[grid_raw.abs() <= 2.6].square().mean().sqrt().item()
    print(f"{act_name:>4}: final ELBO {sum(history[-15:]) / 15:7.2f}, "
          f"in-range RMS {rms:.3f}, mean sigma {trace['sigma'].mean().item() * y_std.item():.3f}")
    fits[act_name] = (history, f_draws)


# %%
# Comparing ELBO convergence and predictive smoothness
# ----------------------------------------------------
# Smooth activations (``GELU`` and ``SiLU``) yield smoother predictive mean
# curves and bands than the piecewise-linear ``ReLU`` network, while all three
# capture both the oscillation and the positive slope change.

fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), layout="constrained",
                         gridspec_kw={"width_ratios": [0.9, 1, 1, 1]})
colors = {"ReLU": "C1", "GELU": "C0", "SiLU": "C2"}
steps = range(10, 10 * len(fits["ReLU"][0]) + 1, 10)

for act_name, (history, _) in fits.items():
    axes[0].plot(steps, history, color=colors[act_name], label=act_name, alpha=0.85)
axes[0].set_ylim(max(h[-1] for h, _ in fits.values()) - 80, max(max(h) for h, _ in fits.values()) + 5)
axes[0].set(xlabel="epoch", ylabel="ELBO estimate", title="BBVI convergence")
axes[0].legend(frameon=False, fontsize="small")

q = torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)
for ax, (act_name, (_, f_draws)) in zip(axes[1:], fits.items()):
    lo, med, hi = f_draws.quantile(q, dim=0)
    ax.fill_between(grid_raw, lo, hi, color=colors[act_name], alpha=0.25, label="90% band")
    ax.plot(grid_raw, med, color=colors[act_name], lw=2, label="posterior median")
    ax.plot(grid_raw, target_fn(grid_raw), "k--", lw=1.2, label="true function")
    ax.scatter(x_raw, y_raw, color="black", s=12, zorder=3, label="data")
    ax.set(xlabel="x", title=f"{act_name} + LayerNorm + Reshape/Transpose", ylim=(-2.0, 2.5))
axes[1].set_ylabel("f(x)")
axes[3].legend(frameon=False, fontsize="small", loc="upper left")
plt.show()
