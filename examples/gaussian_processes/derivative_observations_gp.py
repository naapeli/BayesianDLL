r"""
Conditioning on Function Values and Derivatives with ExactGP
============================================================

Because differentiation is linear, a GP prior on :math:`f` induces a joint GP
over :math:`[f(x),\, \nabla f(x)]`. Passing ``observe_derivatives=True`` (or
``grad_noise_variance``) to ``ExactGP`` builds this exact joint likelihood.

With only **five** noisy observations on ``[0, 2.2]``, conditioning on both
values :math:`f(x)` and slopes :math:`f'(x)` pins down local tangents and
sharply reduces prediction error and uncertainty compared to values alone.
"""

import time

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Exp
from BayesianDLL.Distributions import Normal
from BayesianDLL.GP import RBF, ExactGP


torch.manual_seed(4)
dtype = torch.float64

# %%
# Sparse data with observed slopes
# --------------------------------
# Five scattered points in ``[0.1, 2.1]`` observe
# ``f(x) = sin(3.2 x) + 0.35 cos(6.0 x)`` together with its analytical slope
# ``f'(x) = 3.2 cos(3.2 x) - 2.1 sin(6.0 x)``, corrupted by small Gaussian
# noise on both values and derivatives.


def true_function(x):
    return torch.sin(3.2 * x) + 0.35 * torch.cos(6.0 * x)


def true_derivative(x):
    return 3.2 * torch.cos(3.2 * x) - 2.1 * torch.sin(6.0 * x)


x_train = torch.tensor([0.12, 0.58, 1.05, 1.55, 2.08], dtype=dtype)
y_values = true_function(x_train) + 0.03 * torch.randn_like(x_train)
y_slopes = true_derivative(x_train) + 0.08 * torch.randn_like(x_train)
y_joint = torch.stack([y_values, y_slopes], dim=-1)  # shape (n, 2): [f(x), f'(x)]

grid = torch.linspace(0.0, 2.2, 160, dtype=dtype)
levels = torch.tensor([0.05, 0.5, 0.95], dtype=dtype)

# %%
# Models and type-II MAP inference
# --------------------------------
# Both models use an ``RBF`` kernel with identical priors on the
# log-lengthscale and log-variance. The first observes ``y_values`` alone, while
# the second sets ``observe_derivatives=True`` to observe ``y_joint`` with
# separate noise variances for values and slopes.

with Model() as exact_model:
    ex_x = Data("x", x_train)
    ex_ls = Exp("lengthscale", RandomParameter("log_lengthscale", Normal(-0.8, 0.7)))
    ex_var = Exp("variance", RandomParameter("log_variance", Normal(0.0, 0.7)))
    ex_noise = Exp("noise", RandomParameter("log_noise", Normal(-6.0, 1.0)))
    ex_gp = ExactGP("f", ex_x, RBF(ex_ls, ex_var), noise_variance=ex_noise)
    ObservedParameter("y", ex_gp, y_values)

with Model() as deriv_model:
    dx_x = Data("x", x_train)
    dx_ls = Exp("lengthscale", RandomParameter("log_lengthscale", Normal(-0.8, 0.7)))
    dx_var = Exp("variance", RandomParameter("log_variance", Normal(0.0, 0.7)))
    dx_noise = Exp("noise", RandomParameter("log_noise", Normal(-6.0, 1.0)))
    dx_gnoise = Exp("grad_noise", RandomParameter("log_grad_noise", Normal(-4.5, 1.0)))
    dx_gp = ExactGP(
        "f",
        dx_x,
        RBF(dx_ls, dx_var),
        noise_variance=dx_noise,
        grad_noise_variance=dx_gnoise,
        observe_derivatives=True,
    )
    ObservedParameter("y", dx_gp, y_joint)

start = time.perf_counter()
exact_map = exact_model.find_map(lr=0.05, epochs=250, verbose=False)
deriv_map = deriv_model.find_map(lr=0.05, epochs=250, verbose=False)
exact_model.set_params(exact_map)
deriv_model.set_params(deriv_map)
elapsed = time.perf_counter() - start

for label, model, gp_obj, obs in (
    ("ExactGP (values only)", exact_model, ex_gp, y_values),
    ("ExactGP (values + slopes)", deriv_model, dx_gp, y_joint),
):
    ls_val = model.deterministic_params["lengthscale"].constrained_value.item()
    var_val = model.deterministic_params["variance"].constrained_value.item()
    print(f"{label}: log p(y) = {gp_obj.log_pdf(obs).item():.2f}, lengthscale = {ls_val:.3f}, variance = {var_val:.3f}")
print(f"MAP inference time for both models: {elapsed:.2f} s")

# %%
# Posterior predictive values and slopes
# --------------------------------------
# The values-only model predicts ``f(x)`` via ``model.predict``, while
# ``dx_gp.predictive(..., include_derivatives=True)`` jointly draws both
# ``f(x)`` and ``f'(x)`` at the MAP hyperparameters.

ex_x.set_value(grid)
ex_draws = exact_model.predict(exact_map.mode(), samples_per_step=300)["f"].reshape(-1, grid.numel())
ex_q = torch.quantile(ex_draws, levels, dim=0)

dx_draws = dx_gp.predictive(deriv_map, y_joint, grid, n_samples=300, include_derivatives=True).reshape(-1, grid.numel(), 2)
dx_f_q = torch.quantile(dx_draws[..., 0], levels, dim=0)
dx_df_q = torch.quantile(dx_draws[..., 1], levels, dim=0)

f_truth = true_function(grid)
df_truth = true_derivative(grid)
ex_rmse = (ex_q[1] - f_truth).square().mean().sqrt().item()
dx_rmse = (dx_f_q[1] - f_truth).square().mean().sqrt().item()
df_rmse = (dx_df_q[1] - df_truth).square().mean().sqrt().item()
print(f"ExactGP (values only) f(x) RMSE: {ex_rmse:.3f} (mean 90% band width {(ex_q[2] - ex_q[0]).mean():.3f})")
print(f"ExactGP (values + slopes) f(x) RMSE: {dx_rmse:.3f} (mean 90% band width {(dx_f_q[2] - dx_f_q[0]).mean():.3f})")
print(f"ExactGP (values + slopes) f'(x) RMSE: {df_rmse:.3f}")

# %%
# Comparison plot
# ---------------
# Short tangent segments at the five observation points visualise the observed
# slopes ``f'(x_i)`` supplied to ``ExactGP(..., observe_derivatives=True)``.

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")

# Panel 1: values-only ExactGP
ax = axes[0]
ax.fill_between(grid, ex_q[0], ex_q[2], color="tab:red", alpha=0.25, label="90% band")
ax.plot(grid, ex_q[1], color="tab:red", label="posterior median")
ax.plot(grid, f_truth, "k--", linewidth=1.1, label="true f(x)")
ax.scatter(x_train, y_values, color="black", s=28, zorder=4, label="observed f(x)")
ax.set(xlabel="x", ylabel="f(x)", title=f"Values only (RMSE {ex_rmse:.3f})")
ax.legend(loc="lower left", fontsize="x-small")

# Panel 2: ExactGP with derivatives (function values + tangent segments)
ax = axes[1]
ax.fill_between(grid, dx_f_q[0], dx_f_q[2], color="tab:blue", alpha=0.25, label="90% band")
ax.plot(grid, dx_f_q[1], color="tab:blue", label="posterior median")
ax.plot(grid, f_truth, "k--", linewidth=1.1, label="true f(x)")
ax.scatter(x_train, y_values, color="black", s=28, zorder=4, label="observed f(x)")
half_len = 0.08
for xi, yi, si in zip(x_train.tolist(), y_values.tolist(), y_slopes.tolist()):
    ax.plot([xi - half_len, xi + half_len], [yi - half_len * si, yi + half_len * si],
            color="tab:orange", linewidth=2.2, zorder=5,
            label="observed slope f'(x)" if xi == x_train[0].item() else None)
ax.set(xlabel="x", ylabel="f(x)", title=f"Values + slopes (RMSE {dx_rmse:.3f})")
ax.legend(loc="lower left", fontsize="x-small")

# Panel 3: predicted derivative f'(x)
ax = axes[2]
ax.fill_between(grid, dx_df_q[0], dx_df_q[2], color="tab:green", alpha=0.25, label="90% band")
ax.plot(grid, dx_df_q[1], color="tab:green", label="posterior median")
ax.plot(grid, df_truth, "k--", linewidth=1.1, label="true f'(x)")
ax.scatter(x_train, y_slopes, color="tab:orange", s=28, zorder=4, label="observed slope f'(x)")
ax.set(xlabel="x", ylabel="f'(x)", title=f"Predicted derivative f'(x) (RMSE {df_rmse:.3f})")
ax.legend(loc="upper right", fontsize="x-small")

plt.show()
