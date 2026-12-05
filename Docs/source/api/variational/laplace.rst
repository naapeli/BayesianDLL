Laplace Approximation
=====================

Gaussian approximation of the posterior in unconstrained space centered at the
MAP mode. The returned :class:`LaplaceApproximation` inherits from
:class:`BaseGuide`, so it supports :meth:`~LaplaceApproximation.sample`,
:meth:`~LaplaceApproximation.moments`, :func:`elbo`, and further refinement
with :func:`bbvi`.

.. currentmodule:: BayesianDLL.Variational

.. autofunction:: laplace

.. autoclass:: LaplaceApproximation
   :members:
   :show-inheritance:

Covariance Family
-----------------

``family="full_rank"`` (default) inverts the full negative Hessian
:math:`(-H)^{-1}`. ``family="mean_field"`` uses only its diagonal
:math:`\mathrm{diag}(-H)^{-1}`, matching a mean-field Gaussian guide.

Curvature
---------

``hessian="fd"`` computes the exact Hessian by central differences of the
analytical gradient, but can be indefinite away from a proper mode (for example
in neural networks). ``hessian="ggn"`` uses the positive semi-definite
generalised Gauss-Newton matrix :math:`J^\top F J` instead and refines the mode
with Levenberg-Marquardt steps.

Subset Laplace
--------------

Pass ``params=[...]`` to approximate only a subset of latents (such as the last
layer of a neural network) while keeping the remaining latents fixed at the MAP
estimate.

Linearised Predictive
---------------------

:meth:`LaplaceApproximation.predictive` propagates the Gaussian through a
first-order linearisation of the model outputs around the mode instead of
sampling nonlinear forward passes. It evaluates Jacobians at the current
``Data`` values and returns a :class:`~BayesianDLL.Samplers.PredicativeResult`.
