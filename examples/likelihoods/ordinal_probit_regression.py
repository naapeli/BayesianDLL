r"""
Ordinal Probit Regression
=========================

:class:`~BayesianDLL.Distributions.OrderedProbit` models ordered discrete
outcomes :math:`y_i \in \{0, 1, \dots, K-1\}` (such as Likert survey ratings or
disease severity grades) by thresholding a latent standard normal variable
:math:`z_i \sim \mathcal{N}(X_i \beta, 1)` at strictly increasing
:class:`~BayesianDLL.Distributions.Ordered` cutpoints
:math:`c_0 < c_1 < \dots < c_{K-2}`.
"""

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Distributions import Normal, Ordered, OrderedProbit
from BayesianDLL.Evaluation import check_diagnostics


torch.manual_seed(14)
dtype = torch.float64

# %%
# Synthetic ordered ratings
# -------------------------

n_obs = 100
x1 = torch.randn(n_obs, dtype=dtype)
x2 = torch.bernoulli(torch.full((n_obs,), 0.5, dtype=dtype))
X = torch.stack([x1, x2], dim=1)
beta_true = torch.tensor([1.0, -0.7], dtype=dtype)
cuts_true = torch.tensor([-1.0, 0.3, 1.5], dtype=dtype)
y = OrderedProbit(X @ beta_true, cuts_true).sample(1)[0]

with Model() as model:
    X_d = Data("X", X, event_ndim=1)
    beta = RandomParameter("beta", Normal(0.0, 2.0), shape=(2,))
    cuts = RandomParameter("cuts", Ordered(Normal(0.0, 3.0), 3), shape=(3,))
    eta = X_d @ beta
    with plate("obs", X_d):
        ObservedParameter("y", OrderedProbit(eta, cuts), y)

res = model.sample(
    150, 120, n_chains=2, delta=0.85, max_depth=5,
    chain_method="vectorized", seed=2, progress_bar=False,
)
print("OrderedProbit:", check_diagnostics(res))
print(f"  beta={res['beta'].flatten(0, 1).mean(0).tolist()} (true {beta_true.tolist()})")
print(f"  cuts={res['cuts'].flatten(0, 1).mean(0).tolist()} (true {cuts_true.tolist()})")

# %%
# Predicted category probabilities and recovered cutpoints
# --------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.3), layout="constrained")

ax = axes[0]
xg = torch.linspace(-2.5, 2.5, 100, dtype=dtype)
op_beta = res["beta"].reshape(-1, 2)
op_cuts = res["cuts"].reshape(-1, 3)
probs = OrderedProbit(op_beta[:, :1] * xg, op_cuts.unsqueeze(1)).probs()
for k in range(4):
    ax.fill_between(
        xg, probs[..., k].quantile(0.05, 0), probs[..., k].quantile(0.95, 0),
        color=f"C{k}", alpha=0.2, linewidth=0,
    )
    ax.plot(xg, probs[..., k].mean(0), color=f"C{k}", lw=2.0, label=f"P(y = {k})")
ax.set(
    xlabel=r"$x_1$ ($x_2 = 0$)", ylabel="category probability",
    title="OrderedProbit predicted category probabilities (90% CI)",
)
ax.legend(frameon=False, fontsize="small")

ax = axes[1]
names = [r"$\beta_1$", r"$\beta_2$", r"$c_0$", r"$c_1$", r"$c_2$"]
samples = torch.cat([op_beta, op_cuts], dim=1)
truth = torch.cat([beta_true, cuts_true])
means = samples.mean(0)
lo = samples.quantile(0.05, 0)
hi = samples.quantile(0.95, 0)
pos = torch.arange(len(names))
ax.errorbar(means, pos, xerr=[means - lo, hi - means], fmt="o", capsize=4, color="C0", label="posterior mean (90% CI)")
ax.plot(truth, pos, "k*", ms=9, label="true value")
ax.set_yticks(pos, names)
ax.invert_yaxis()
ax.set(xlabel="value", title="Recovered slopes and ordered cutpoints")
ax.legend(frameon=False, fontsize="small")

plt.show()
