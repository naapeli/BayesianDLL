BayesianDLL
===========

Core model, parameter, and inference utilities imported directly from ``BayesianDLL``.

Model and Context
-----------------

.. currentmodule:: BayesianDLL

.. autoclass:: Model
   :members:
   :show-inheritance:

.. autoclass:: plate
   :show-inheritance:

.. autoclass:: Data
   :members:
   :show-inheritance:

Parameter Nodes
---------------

.. currentmodule:: BayesianDLL

.. autoclass:: RandomParameter
   :members:
   :show-inheritance:

.. autoclass:: ObservedParameter
   :members:
   :show-inheritance:

.. autoclass:: DeterministicParameter
   :members:
   :show-inheritance:

.. autoclass:: VariationalParameter
   :members:
   :show-inheritance:

Inference and Model Operations
------------------------------

.. currentmodule:: BayesianDLL

.. autofunction:: condition

.. autofunction:: marginalize

.. autofunction:: predict

.. autofunction:: point_trace

.. autofunction:: prior_predictive
   :no-index:

.. autofunction:: posterior_predictive
   :no-index:

.. autofunction:: sample
   :no-index:

.. autofunction:: sample_smc
   :no-index:

.. autofunction:: find_map
   :no-index:

.. autoclass:: MAPResult
   :members:
   :show-inheritance:
   :no-index:

.. autofunction:: laplace
   :no-index:

.. autofunction:: bbvi
   :no-index:

.. autofunction:: elbo
   :no-index:

.. autofunction:: em
   :no-index:

.. autoclass:: EMResult
   :members:
   :show-inheritance:
   :no-index:

Packages
--------

.. toctree::
   :maxdepth: 2

   BayesianDLL.Distributions
   BayesianDLL.Deterministic
   BayesianDLL.Samplers
   BayesianDLL.Variational
   BayesianDLL.GP
   BayesianDLL.Evaluation
