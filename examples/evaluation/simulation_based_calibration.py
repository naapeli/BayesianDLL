r"""
Simulation-Based Calibration (SBC)
==================================

**Simulation-Based Calibration** (:func:`~BayesianDLL.Evaluation.sbc` and
:func:`~BayesianDLL.Evaluation.Graphics.plot_sbc`) validates both a model and
its inference algorithm by checking self-consistency of Bayes' rule:

1. Draw prior parameters :math:`\tilde{\theta} \sim p(\theta)` and simulate a
   synthetic dataset :math:`\tilde{y} \sim p(y \mid \tilde{\theta})`.
2. Fit the model to :math:`\tilde{y}` and compute the rank of
   :math:`\tilde{\theta}` among :math:`L` thinned posterior draws.
3. Repeat across :math:`M` simulations. If inference is calibrated, the ranks
   are **uniform** on :math:`\{0, \dots, L\}`:

   * **Flat histogram / ECDF inside bands** — calibrated;
   * **U-shaped** — posterior is too narrow (overconfident);
   * **Hump-shaped** — posterior is too wide (underconfident);
   * **Skewed** — systematic directional bias.
"""

# sphinx_gallery_thumbnail_number = 2

import warnings

import matplotlib.pyplot as plt
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Distributions import LogNormal, Normal
from BayesianDLL.Evaluation import Graphics, sbc


torch.manual_seed(7)
dtype = torch.float64

# %%
# Running SBC on a Normal location–scale model
# --------------------------------------------

with Model() as sbc_model:
    mu = RandomParameter("mu", Normal(0.0, 2.0))
    sigma = RandomParameter("sigma", LogNormal(0.0, 0.35))
    with plate("data", 20):
        ObservedParameter("y", Normal(mu, sigma), torch.zeros(20, dtype=dtype))

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    sbc_res = sbc(
        sbc_model,
        n_simulations=30,
        n_samples=60,
        warmup=60,
        n_chains=2,
        thin=2,
        max_depth=6,
        seed=2,
        chain_method="vectorized",
        show_progress=False,
    )

print("--- Simulation-Based Calibration summary ---")
print(sbc_res)
print(sbc_res.summary().to_string())

# %%
# Rank histograms and ECDF difference envelopes
# ---------------------------------------------

axes_sbc_hist = Graphics.plot_sbc(sbc_res, kind="hist", bins=8)
axes_sbc_hist[0].figure.suptitle("SBC rank histograms (30 simulations)")

axes_sbc_ecdf = Graphics.plot_sbc(sbc_res, kind="ecdf_diff")
axes_sbc_ecdf[0].figure.suptitle("SBC rank ECDF differences")
plt.show()
