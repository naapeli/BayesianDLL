Bayesian Deep Learning Library
==============================

BayesianDLL is an educational PyTorch library for Bayesian probabilistic
programming. Define models inside a ``with Model():`` block and fit them with
MCMC, Sequential Monte Carlo, MAP, Laplace approximation, variational
inference, or EM.

Packages
--------

Top-level building blocks (``Model``, ``RandomParameter``, ``ObservedParameter``,
``DeterministicParameter``, ``Data``, ``plate``) are imported directly from
``BayesianDLL``. Subpackages:

- **Distributions:** Continuous, discrete, multivariate, and compound
  distributions, state spaces, and bijective transforms (in
  ``BayesianDLL.Distributions.Transforms``).
- **Deterministic:** Differentiable deterministic nodes and parameter operator
  overloads for building model graphs.
- **Samplers:** MCMC samplers (NUTS, Metropolis, slice, elliptical slice,
  SGLD, SGHMC, finite Gibbs), Sequential Monte Carlo, and predictive sampling.
- **Variational:** MAP estimation, Laplace approximation, black-box
  variational inference, and Expectation-Maximisation (EM).
- **GP:** Exact, latent, sparse, warped, derivative, and structured Gaussian
  processes, kernels, and mean functions.
- **TimeSeries:** Composable Gaussian structural time series (``TimeSeries``),
  ``SARIMA``, ``StateSpace``, ``VAR``, ``HMM``, and ``GARCH`` models.
- **Evaluation:** Convergence and VI diagnostics, posterior summaries, SBC,
  model comparison (PSIS-LOO, WAIC), posterior predictive checks, and plotting.

Installation
------------

Requires Python >= 3.10 and `uv <https://docs.astral.sh/uv/>`_. From the project
root:

.. code-block:: sh

   uv sync --dev

Minimal Example
---------------

.. code-block:: python

   import torch
   from BayesianDLL import Model, RandomParameter, ObservedParameter, plate
   from BayesianDLL.Distributions import Normal, HalfNormal
   from BayesianDLL.Samplers import sample
   from BayesianDLL.Evaluation import summary

   data = torch.normal(5.0, 3.0 ** 0.5, size=(100,), dtype=torch.float64)

   with Model() as model:
       mean = RandomParameter("mean", Normal(0, 3))
       sigma = RandomParameter("sigma", HalfNormal(3))
       with plate("data", len(data)):
           ObservedParameter("likelihood", Normal(mean, sigma), data)
       samples = sample(1000, 500, n_chains=2)

   print(summary(samples))

Documentation
-------------

.. toctree::
   :maxdepth: 2

   api/BayesianDLL

Examples
--------

.. toctree::
   :maxdepth: 2

   auto_examples/index
