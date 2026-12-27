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

Model Operations
----------------

.. currentmodule:: BayesianDLL

.. autofunction:: condition

.. autofunction:: marginalize

.. autofunction:: predict

.. autofunction:: point_trace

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
