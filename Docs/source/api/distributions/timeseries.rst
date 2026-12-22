Time Series
===========

Composable Gaussian time series (:class:`TimeSeries` and its additive
components), linear Gaussian :class:`StateSpace` models, :class:`VAR`,
:class:`HMM`, and :class:`GARCH` volatility models. See
:doc:`Deterministic </api/BayesianDLL.Deterministic>` for
:class:`~BayesianDLL.Deterministic.StationaryAR` and
:class:`~BayesianDLL.Deterministic.InvertibleMA`.

.. currentmodule:: BayesianDLL.TimeSeries

Composable Time Series
----------------------

Combine components with ``+`` (and optionally wrap them in :class:`Integrated`)
inside :class:`TimeSeries`.

.. autoclass:: TimeSeries
   :members:
   :show-inheritance:

.. autoclass:: Component
   :members:
   :show-inheritance:

.. autoclass:: SumComponent
   :members:
   :show-inheritance:

.. autoclass:: Level
   :members:
   :show-inheritance:

.. autoclass:: Trend
   :members:
   :show-inheritance:

.. autoclass:: Seasonal
   :members:
   :show-inheritance:

.. autoclass:: Cycle
   :members:
   :show-inheritance:

.. autoclass:: AR
   :members:
   :show-inheritance:

.. autoclass:: ARMA
   :members:
   :show-inheritance:

.. autoclass:: Exogenous
   :members:
   :show-inheritance:

.. autoclass:: Constant
   :members:
   :show-inheritance:

.. autoclass:: WhiteNoise
   :members:
   :show-inheritance:

.. autoclass:: Integrated
   :members:
   :show-inheritance:

State Space, VAR, HMM, and GARCH
--------------------------------

.. autoclass:: StateSpace
   :members:
   :show-inheritance:

.. autoclass:: VAR
   :members:
   :show-inheritance:

.. autoclass:: HMM
   :members:
   :show-inheritance:

.. autoclass:: GARCH
   :members:
   :show-inheritance:
