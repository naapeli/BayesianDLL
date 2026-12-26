Time Series
===========

Composable Gaussian structural time series (:class:`TimeSeries` and its additive
components), standalone :class:`SARIMA` / SARIMAX models, linear Gaussian
:class:`StateSpace` models, :class:`VAR`, :class:`HMM`, and :class:`GARCH`
volatility models. See :doc:`Deterministic </api/BayesianDLL.Deterministic>` for
:class:`~BayesianDLL.Deterministic.StationaryAR` and
:class:`~BayesianDLL.Deterministic.InvertibleMA`.

.. currentmodule:: BayesianDLL.TimeSeries

SARIMA / SARIMAX
----------------

Standalone Gaussian :math:`\mathrm{SARIMA}(p, d, q)(P, D, Q)_s` distribution
with state-space integration, optional deterministic mean
(``mean = alpha + X @ beta``), and optional observation noise.

.. autoclass:: SARIMA
   :members:
   :show-inheritance:

Composable Structural Time Series
---------------------------------

Combine stochastic components with ``+`` (and add normal ``BayesianDLL``
parameters or deterministic expressions directly via ``+``) inside
:class:`TimeSeries`.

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

.. autoclass:: WhiteNoise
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
