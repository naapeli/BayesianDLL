"""Composable covariance kernels with explicit analytic derivatives.

Batched form
------------
Every built-in kernel is implemented once, in a *batched form* that the GP
nodes use for vectorized MCMC chains (see :mod:`BayesianDLL._batching`):

* inputs have shape ``(B, N, D)`` (a 2-D ``(N, D)`` or 1-D ``(N,)`` input is
  shared by the whole batch and treated as ``B = 1``);
* ``parameter_values`` maps the name of every named kernel parameter to a
  tensor with a leading batch dimension, ``(B, *parameter_shape)``; unnamed
  constants are shared;
* leading dimensions of size ``1`` broadcast against ``B``.

The batched methods are :meth:`Kernel.batch_evaluate` (``(B, N, M)``),
:meth:`Kernel.batch_derivatives` (``(B, *parameter_shape, N, M)``),
:meth:`Kernel.batch_diag` (``(B, N)``), :meth:`Kernel.batch_diag_derivatives`
(``(B, *parameter_shape, N)``), :meth:`Kernel.batch_input_vjp`
(``(B, N, D)``) and :meth:`Kernel.batch_diag_input_vjp` (``(B, N, D)``, the
input gradient of ``g · diag K(X, X)``). The ordinary methods
(``kernel(x1, x2)``, ``derivatives``, ``diag``, ``diag_derivatives``,
``input_vjp``, ``diag_input_vjp``) are the ``B = 1`` case and keep their
unbatched shapes.

A user kernel that only overrides the unbatched ``evaluate`` (and
``derivatives`` / ``input_vjp``) still works in batched form: the default
batched methods loop over the batch.
"""

from __future__ import annotations

import math
from abc import ABC

import torch

from ..Distributions._resolve import resolve


def _is_named(value):
    """Whether ``value`` is a named model node (``torch.Tensor.name`` is ``None``)."""
    return isinstance(getattr(value, "name", None), str)


def _parameter_value(parameter, parameter_values=None):
    if parameter_values is not None and _is_named(parameter) and parameter.name in parameter_values:
        return parameter_values[parameter.name]
    return resolve(parameter)


def _feature_matrix(x):
    x = torch.as_tensor(x)
    if x.ndim == 0:
        return x.reshape(1, 1)
    if x.ndim == 1:
        return x.reshape(-1, 1)
    return x


def _batch_inputs(x):
    """``(B, N, D)`` from a batched 3-D input or a shared ``(N, D)`` / ``(N,)`` input."""
    x = torch.as_tensor(x)
    if x.ndim == 3:
        return x
    return _feature_matrix(x).unsqueeze(0)


def _unique_named(values):
    result = []
    seen = set()
    for value in values:
        if not _is_named(value) or value.name in seen:
            continue
        seen.add(value.name)
        result.append(value)
    return tuple(result)


def _bparam(parameter, parameter_values, reference):
    """Batched value ``(B, *shape)`` of a kernel parameter (``B = 1`` for constants)."""
    if _is_named(parameter):
        value = parameter_values[parameter.name]
    else:
        value = torch.as_tensor(resolve(parameter)).unsqueeze(0)
    value = torch.as_tensor(value).to(dtype=reference.dtype, device=reference.device)
    if value.ndim == 1:
        value = value.unsqueeze(-1)
    return value


def _bscalar(parameter, parameter_values, reference, name, kernel_name):
    """Batched scalar parameter as shape ``(B,)``."""
    value = _bparam(parameter, parameter_values, reference)
    flat = value.reshape(value.shape[0], -1)
    if flat.shape[1] != 1:
        raise ValueError(f"{kernel_name} {name} must be a scalar.")
    return flat[:, 0]


def _blengthscale(parameter, parameter_values, x, kernel_name):
    """Batched length-scale: the parameter value ``(B, *shape)`` and ``(B, 1 or D)``."""
    value = _bparam(parameter, parameter_values, x)
    flat = value.reshape(value.shape[0], -1)
    if flat.shape[1] not in (1, x.shape[-1]):
        raise ValueError(
            f"{kernel_name} lengthscale must be scalar or have one value per feature; "
            f"got {flat.shape[1]} values for {x.shape[-1]} features."
        )
    return value, flat


def _scalar_derivative(matrix):
    """``(B, N, M)`` -> ``(B, 1, N, M)``: the derivative w.r.t. a scalar parameter."""
    return matrix.unsqueeze(1)


def _spectral_frequencies(frequencies):
    """Angular frequencies as a shared batch ``(1, M, D)``."""
    return _feature_matrix(frequencies).unsqueeze(0)


def _spectral_lengthscale_derivative(value, per_feature):
    """Shape a spectral-density derivative ``(B, M, D)`` like the length-scale (``(B, 1, M)`` or ``(B, *shape, M)``)."""
    if value[0].numel() == 1:
        return per_feature.sum(dim=-1).unsqueeze(1)
    per_feature = per_feature.movedim(-1, 1)
    return per_feature.reshape(per_feature.shape[0], *value.shape[1:], per_feature.shape[-1])


def _log_lengthscale_volume(lengthscale, features):
    """``Σ_d log l_d`` ``(B,)`` for a length-scale ``(B, 1 or D)`` (a scalar one counts ``D`` times)."""
    total = torch.log(lengthscale).sum(dim=-1)
    return total * features if lengthscale.shape[-1] == 1 else total


def _lengthscale_derivative(value, per_feature):
    """Shape a per-feature derivative ``(B, N, M, D)`` like the parameter.

    A scalar length-scale shared by all features gets the sum over the
    features, ``(B, 1, N, M)``; an ARD length-scale gets
    ``(B, *parameter_shape, N, M)``, e.g. ``(B, D, N, M)``.
    """
    if value[0].numel() == 1:
        return per_feature.sum(dim=-1).unsqueeze(1)
    per_feature = per_feature.movedim(-1, 1)
    return per_feature.reshape(per_feature.shape[0], *value.shape[1:], *per_feature.shape[-2:])


def _view(value, ndim):
    """Reshape a ``(B,)`` or ``(B, F)`` batched value to broadcast against ``ndim``-D tensors."""
    if value.ndim == 1:
        return value.reshape(value.shape[0], *([1] * (ndim - 1)))
    return value.reshape(value.shape[0], *([1] * (ndim - 2)), value.shape[-1])


def _radial_input_vjp(weights, x1, x2, scale=None):
    r"""``Σ_j W_ij (x1_i - x2_j)`` for batched ``W`` ``(B, N, M)`` without an ``N x M x D`` tensor.

    Returns ``(rowsum(W) x1 - W x2) * scale`` with an optional per-feature
    ``scale`` of shape ``(B, 1 or D)``.
    """
    result = weights.sum(dim=-1, keepdim=True) * x1 - weights @ x2
    if scale is not None:
        result = result * scale.unsqueeze(-2)
    return result


def _differences(x1, x2):
    """``(B, N, M, D)`` pairwise differences of batched inputs."""
    return x1.unsqueeze(-2) - x2.unsqueeze(-3)


def _times_matrix(derivative, matrix):
    """Multiply a derivative ``(B, *P, N, M)`` by a matrix ``(B, N, M)`` (broadcasting ``B``)."""
    return derivative * matrix.reshape(matrix.shape[0], *([1] * (derivative.ndim - 3)), *matrix.shape[-2:])


def _zero_input_vjp(x, cotangent):
    """Zero input gradient ``(B, N, D)`` (for kernels whose value does not depend on the inputs)."""
    return torch.zeros((_batch_size(x, cotangent), *x.shape[1:]), dtype=x.dtype, device=x.device)


def _slice_batch(value, index):
    return value[index] if value.shape[0] > 1 else value[0]


def _batch_size(*tensors):
    size = 1
    for tensor in tensors:
        if tensor.shape[0] != 1:
            size = tensor.shape[0]
    return size


_QUADRATURE_NODES = 96
_QUADRATURE_TAIL = 40.0


def _log_cosh(x):
    x = x.abs()
    return x + torch.log1p(torch.exp(-2.0 * x)) - math.log(2.0)


def _power_bessel_k(power, order, argument, nodes=_QUADRATURE_NODES):
    r"""Evaluate ``a^power * K_order(a)`` for ``a > 0`` in pure torch.

    Uses ``K_ν(a) = ∫_0^∞ exp(-a cosh t) cosh(ν t) dt`` (with
    ``K_{-ν} = K_ν``) and the trapezoidal rule, which converges exponentially
    for this analytic, rapidly decaying integrand. The upper limit ``T``
    adapts to ``a`` so that ``a (cosh T - 1) - ν T >= 40``, i.e. the
    truncated tail is below ``exp(-40)`` relative to the integral. The
    integrand is evaluated in log space as
    ``power log a - a - a (cosh t - 1) + log cosh(ν t)``, so neither tiny nor
    large arguments overflow. Entries with ``a <= 0`` return an arbitrary
    finite value; callers handle the limit ``a -> 0`` themselves.

    Measured accuracy in float64 against ``scipy.special.kv`` (with the
    default 96 nodes, orders ``ν`` and ``ν - 1`` for ``ν`` in 0.3–3.7): the
    largest relative error is ``6e-14`` for ``a`` in ``[1e-6, 50]`` and
    ``1.2e-13`` for ``a`` in ``[1e-8, 630]``.
    """
    order = abs(float(order))
    a = torch.where(argument > 0, argument, torch.ones_like(argument))
    # Fixed-point iterations for T = arccosh(1 + (40 + ν T) / a).
    upper = torch.acosh(1.0 + _QUADRATURE_TAIL / a)
    for _ in range(4):
        upper = torch.acosh(1.0 + (_QUADRATURE_TAIL + order * upper) / a)
    fractions = torch.linspace(0.0, 1.0, nodes, dtype=a.dtype, device=a.device)
    t = upper.unsqueeze(-1) * fractions  # (..., nodes)
    step = upper / (nodes - 1)
    a_column = a.unsqueeze(-1)
    log_integrand = (
        power * torch.log(a_column)
        - a_column
        - a_column * (torch.cosh(t) - 1.0)
        + _log_cosh(order * t)
    )
    weights = torch.ones(nodes, dtype=a.dtype, device=a.device)
    weights[0] = 0.5
    weights[-1] = 0.5
    return step * (torch.exp(log_integrand) * weights).sum(dim=-1)


def _half_integer_order(nu):
    """Return ``p`` when ``nu = p + 1/2`` for an integer ``p >= 0``, else ``None``."""
    p = nu - 0.5
    if p >= 0 and abs(p - round(p)) < 1e-12:
        return int(round(p))
    return None


def _half_integer_matern(p, u):
    r"""Return ``f(u)`` and ``f'(u)`` for the half-integer Matérn correlation.

    ``f(u) = exp(-u) p!/(2p)! Σ_{i=0}^{p} (p+i)!/(i!(p-i)!) (2u)^{p-i}`` with
    ``u = sqrt(2ν) r / l`` and ``ν = p + 1/2``; ``f'(u) = exp(-u)(P'(u) - P(u))``
    for the polynomial ``P`` in front of the exponential.
    """
    leading = math.factorial(p) / math.factorial(2 * p)
    # coefficients[d] multiplies (2u)^d; P and P' are evaluated with Horner's rule.
    coefficients = [0.0] * (p + 1)
    for i in range(p + 1):
        coefficients[p - i] = leading * math.factorial(p + i) / (math.factorial(i) * math.factorial(p - i))
    exponential = torch.exp(-u)
    if p == 0:
        return exponential, -exponential
    two_u = 2.0 * u
    polynomial = torch.full_like(u, coefficients[p])
    for degree in range(p - 1, -1, -1):
        polynomial.mul_(two_u).add_(coefficients[degree])
    # P'(u) = Σ_d 2 d c_d (2u)^(d-1).
    derivative = torch.full_like(u, 2.0 * p * coefficients[p])
    for degree in range(p - 1, 0, -1):
        derivative.mul_(two_u).add_(2.0 * degree * coefficients[degree])
    value = polynomial.mul_(exponential)
    slope = derivative.mul_(exponential).sub_(value)
    return value, slope


class Kernel(ABC):
    r"""Base class for covariance kernels :math:`k(\mathbf{x}_1, \mathbf{x}_2)`.
    """

    def __init__(self, *parameters):
        self._parameters = _unique_named(parameters)

    @property
    def parameters(self):
        """The named model nodes among the kernel's hyperparameters (each once)."""
        return self._parameters

    # ------------------------------------------------------------------
    # Unbatched API (the B = 1 case of the batched form)
    # ------------------------------------------------------------------
    def _single_values(self, parameter_values):
        """Every named parameter's value with a leading batch dimension of one."""
        values = {}
        for parameter in self.parameters:
            value = _parameter_value(parameter, parameter_values)
            values[parameter.name] = torch.as_tensor(value).unsqueeze(0)
        return values

    def evaluate(self, x1, x2, parameter_values=None):
        """Covariance matrix ``(N, M)`` of inputs ``x1`` ``(N, D)`` / ``(N,)`` and ``x2`` ``(M, D)`` / ``(M,)``.

        ``parameter_values`` optionally maps parameter names to values that
        replace the nodes' current values (e.g. a posterior draw).
        """
        if type(self).batch_evaluate is Kernel.batch_evaluate:
            raise NotImplementedError(f"{type(self).__name__} must implement evaluate or batch_evaluate.")
        return self.batch_evaluate(_batch_inputs(x1), _batch_inputs(x2), self._single_values(parameter_values))[0]

    def derivatives(self, x1, x2, parameter_values=None):
        """Return derivatives keyed by model-parameter name.

        Each value has parameter axes first and covariance axes last. Thus a
        scalar parameter has derivative shape ``(1, N, M)``.
        """
        if type(self).batch_derivatives is Kernel.batch_derivatives:
            return {}
        derivatives = self.batch_derivatives(_batch_inputs(x1), _batch_inputs(x2), self._single_values(parameter_values))
        return {name: value[0] for name, value in derivatives.items()}

    def diag(self, x, parameter_values=None, chunk_size=256):
        """Return ``diag(k(x, x))`` without forming the full ``N x N`` matrix."""
        return self.batch_diag(_batch_inputs(x), self._single_values(parameter_values), chunk_size=chunk_size)[0]

    def diag_derivatives(self, x, parameter_values=None, chunk_size=256):
        """Derivatives of :meth:`diag`; each value has shape ``parameter_shape + (N,)``."""
        derivatives = self.batch_diag_derivatives(_batch_inputs(x), self._single_values(parameter_values), chunk_size=chunk_size)
        return {name: value[0] for name, value in derivatives.items()}

    def input_vjp(self, x1, x2, cotangent, parameter_values=None):
        r"""Vector-Jacobian product w.r.t. the first input locations.

        Returns ``∂⟨G, K(x1, x2)⟩ / ∂x1`` with shape ``(N, D)`` for the
        cotangent ``G`` of shape ``(N, M)``, i.e.
        ``out[i, d] = Σ_j G_ij ∂k(x1_i, x2_j)/∂x1_id``. Each row of ``x1``
        only affects one row of ``K``, so no ``N x M x N x D`` Jacobian is
        formed. The gradient of ``⟨G, K(Z, Z)⟩`` w.r.t. ``Z`` (both
        arguments) is ``input_vjp(Z, Z, G + Gᵀ)`` because kernels are
        symmetric, ``k(a, b) = k(b, a)``.
        """
        if type(self).batch_input_vjp is Kernel.batch_input_vjp:
            raise NotImplementedError(f"{type(self).__name__} does not implement input_vjp.")
        return self.batch_input_vjp(
            _batch_inputs(x1), _batch_inputs(x2), torch.as_tensor(cotangent).unsqueeze(0), self._single_values(parameter_values)
        )[0]

    def input_vjp_symmetric(self, x, cotangent, parameter_values=None):
        """``∂⟨G, K(x, x)⟩ / ∂x`` with both arguments moving (shape ``(N, D)``)."""
        return self.input_vjp(x, x, cotangent + cotangent.transpose(-2, -1), parameter_values=parameter_values)

    def diag_input_vjp(self, x, cotangent, parameter_values=None):
        r"""``∂(g · diag K(x, x)) / ∂x``: ``out[i] = g_i d k(x_i, x_i) / d x_i`` (shape ``(N, D)``).

        ``cotangent`` ``g`` has shape ``(N,)``. Stationary kernels have a
        constant diagonal and give zero; see :meth:`batch_diag_input_vjp`.
        """
        return self.batch_diag_input_vjp(
            _batch_inputs(x), torch.as_tensor(cotangent).unsqueeze(0), self._single_values(parameter_values)
        )[0]

    def __call__(self, x1, x2=None, parameter_values=None):
        """``kernel(x1, x2)`` is :meth:`evaluate`; ``x2`` defaults to ``x1``."""
        if x2 is None:
            x2 = x1
        return self.evaluate(x1, x2, parameter_values=parameter_values)

    # ------------------------------------------------------------------
    # Batched API; the defaults loop over the batch (for user kernels)
    # ------------------------------------------------------------------
    def _loop(self, function, x1, x2, parameter_values, *extra):
        size = _batch_size(x1, x2, *extra, *(v for v in parameter_values.values()))
        results = []
        for index in range(size):
            values = {name: _slice_batch(v, index) for name, v in parameter_values.items()}
            results.append(function(_slice_batch(x1, index), _slice_batch(x2, index), values, *(_slice_batch(e, index) for e in extra)))
        return results

    def batch_evaluate(self, x1, x2, parameter_values):
        """``(B, N, M)`` covariance of batched inputs ``(B, N, D)``, ``(B, M, D)``."""
        if type(self).evaluate is Kernel.evaluate:
            raise NotImplementedError(f"{type(self).__name__} must implement evaluate or batch_evaluate.")
        return torch.stack(self._loop(lambda a, b, v: self.evaluate(a, b, parameter_values=v), x1, x2, parameter_values))

    def batch_derivatives(self, x1, x2, parameter_values):
        """``{name: (B, *parameter_shape, N, M)}``."""
        if type(self).derivatives is Kernel.derivatives:
            return {}
        results = self._loop(lambda a, b, v: self.derivatives(a, b, parameter_values=v), x1, x2, parameter_values)
        return {name: torch.stack([r[name] for r in results]) for name in results[0]}

    def batch_evaluate_and_derivatives(self, x1, x2, parameter_values):
        """Return ``(batch_evaluate(...), batch_derivatives(...))`` in a single pass."""
        return self.batch_evaluate(x1, x2, parameter_values), self.batch_derivatives(x1, x2, parameter_values)

    def batch_spectral_density_and_derivatives(self, frequencies, parameter_values):
        """Return ``(batch_spectral_density(...), batch_spectral_density_derivatives(...))`` in one pass."""
        return (
            self.batch_spectral_density(frequencies, parameter_values),
            self.batch_spectral_density_derivatives(frequencies, parameter_values),
        )

    def batch_diag(self, x, parameter_values, chunk_size=256):
        """``(B, N)`` diagonal from square blocks of at most ``chunk_size`` points."""
        if type(self).diag is not Kernel.diag:
            return torch.stack(self._loop(lambda a, b, v: self.diag(a, parameter_values=v), x, x, parameter_values))
        blocks = []
        for start in range(0, x.shape[1], chunk_size):
            block = x[:, start:start + chunk_size]
            blocks.append(torch.diagonal(self.batch_evaluate(block, block, parameter_values), dim1=-2, dim2=-1))
        return torch.cat(blocks, dim=-1)

    def batch_diag_derivatives(self, x, parameter_values, chunk_size=256):
        """``{name: (B, *parameter_shape, N)}``."""
        if type(self).diag_derivatives is not Kernel.diag_derivatives:
            results = self._loop(lambda a, b, v: self.diag_derivatives(a, parameter_values=v), x, x, parameter_values)
            return {name: torch.stack([r[name] for r in results]) for name in results[0]}
        pieces = {}
        for start in range(0, x.shape[1], chunk_size):
            block = x[:, start:start + chunk_size]
            for name, derivative in self.batch_derivatives(block, block, parameter_values).items():
                pieces.setdefault(name, []).append(torch.diagonal(derivative, dim1=-2, dim2=-1))
        return {name: torch.cat(values, dim=-1) for name, values in pieces.items()}

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        """``(B, N, D)``: ``∂⟨G_b, K_b(x1_b, x2_b)⟩ / ∂x1_b`` for every batch element."""
        if type(self).input_vjp is Kernel.input_vjp:
            raise NotImplementedError(f"{type(self).__name__} does not implement input_vjp.")
        return torch.stack(self._loop(
            lambda a, b, v, g: self.input_vjp(a, b, g, parameter_values=v), x1, x2, parameter_values, cotangent
        ))

    def batch_input_vjp_symmetric(self, x, cotangent, parameter_values):
        return self.batch_input_vjp(x, x, cotangent + cotangent.transpose(-2, -1), parameter_values)

    def batch_diag_input_vjp(self, x, cotangent, parameter_values, chunk_size=256):
        r"""``(B, N, D)``: ``∂(g_b · diag K_b(x_b, x_b)) / ∂x_b`` for a cotangent ``g`` ``(B, N)``.

        Generic fallback: by symmetry, ``d k(x_i, x_i) / d x_i = 2 ∂_1 k(x_i, x_i)``,
        so the result is :meth:`batch_input_vjp` of square blocks of at most
        ``chunk_size`` points with the diagonal cotangent ``2 diag(g)`` (no
        ``N x N`` matrix). The built-in kernels override it with closed forms.
        """
        blocks = []
        for start in range(0, x.shape[1], chunk_size):
            block = x[:, start:start + chunk_size]
            weights = 2.0 * torch.diag_embed(cotangent[:, start:start + chunk_size])
            blocks.append(self.batch_input_vjp(block, block, weights, parameter_values))
        return torch.cat(blocks, dim=1)

    # ------------------------------------------------------------------
    # Spectral density (stationary kernels; Hilbert-space latent GPs)
    # ------------------------------------------------------------------
    def spectral_density(self, frequencies, parameter_values=None):
        r"""Spectral density :math:`S(\boldsymbol{\omega})` ``(M,)`` at angular frequencies ``(M, D)`` or ``(M,)``.

        For a stationary kernel :math:`k(\boldsymbol{\tau}) = (2\pi)^{-D} \int
        S(\boldsymbol{\omega}) e^{i \boldsymbol{\omega}^\top \boldsymbol{\tau}} d\boldsymbol{\omega}`.
        Raises ``NotImplementedError`` for kernels without a closed-form spectral density.
        """
        return self.batch_spectral_density(_feature_matrix(frequencies), self._single_values(parameter_values))[0]

    def batch_spectral_density(self, frequencies, parameter_values):
        """``(B, M)`` spectral density at shared angular frequencies ``(M, D)``."""
        raise NotImplementedError(f"{type(self).__name__} has no closed-form spectral density.")

    def batch_spectral_density_derivatives(self, frequencies, parameter_values):
        """``{name: (B, *parameter_shape, M)}``: derivatives of :meth:`batch_spectral_density`."""
        raise NotImplementedError(f"{type(self).__name__} has no closed-form spectral density.")

    def __add__(self, other):
        return SumKernel(self, other)

    def __radd__(self, other):
        return SumKernel(other, self)

    def __mul__(self, other):
        return ProductKernel(self, other)

    def __rmul__(self, other):
        return ProductKernel(other, self)


class Constant(Kernel):
    r"""Constant covariance kernel.

    .. math::

        k(\mathbf{x}_1, \mathbf{x}_2) = v

    Parameters
    ----------
    variance : float or torch.Tensor or Parameter, default 1.0
        Constant variance parameter :math:`v > 0`.
    """

    def __init__(self, variance=1.0):
        super().__init__(variance)
        self.variance = variance

    def batch_evaluate(self, x1, x2, parameter_values):
        variance = _bscalar(self.variance, parameter_values, x1, "variance", "Constant")
        ones = torch.ones((1, x1.shape[1], x2.shape[1]), dtype=x1.dtype, device=x1.device)
        return variance.reshape(-1, 1, 1) * ones

    def batch_derivatives(self, x1, x2, parameter_values):
        if not _is_named(self.variance):
            return {}
        ones = torch.ones((1, 1, x1.shape[1], x2.shape[1]), dtype=x1.dtype, device=x1.device)
        return {self.variance.name: ones}

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        """Zero: the kernel does not depend on the input locations."""
        return _zero_input_vjp(x1, cotangent)

    def batch_diag_input_vjp(self, x, cotangent, parameter_values, chunk_size=256):
        """Zero: ``k(x, x) = v``."""
        return _zero_input_vjp(x, cotangent)


class WhiteNoise(Kernel):
    r"""Independent white noise covariance kernel: :math:`\mathbf{K}(X_1, X_2) = v \mathbf{I}` if :math:`X_1` and :math:`X_2` are the same inputs, else :math:`\mathbf{0}`.

    "The same inputs" means equal tensors (same shape and values): the kernel adds
    :math:`v` to the diagonal of :math:`\mathbf{K}(X, X)` and nothing to
    cross-covariances, even at coincident points.

    Parameters
    ----------
    variance : float or torch.Tensor or Parameter, default 1e-6
        Scalar noise variance :math:`v > 0`.
    """

    def __init__(self, variance=1e-6):
        super().__init__(variance)
        self.variance = variance

    @staticmethod
    def _pattern(x1, x2):
        if x1.shape[1] == x2.shape[1] and x1.shape == x2.shape and torch.equal(x1, x2):
            return torch.eye(x1.shape[1], dtype=x1.dtype, device=x1.device).unsqueeze(0)
        return torch.zeros((1, x1.shape[1], x2.shape[1]), dtype=x1.dtype, device=x1.device)

    def batch_evaluate(self, x1, x2, parameter_values):
        variance = _bscalar(self.variance, parameter_values, x1, "variance", "WhiteNoise")
        return variance.reshape(-1, 1, 1) * self._pattern(x1, x2)

    def batch_derivatives(self, x1, x2, parameter_values):
        if not _is_named(self.variance):
            return {}
        return {self.variance.name: self._pattern(x1, x2).unsqueeze(1)}

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        """Zero: the identity pattern is piecewise constant in the inputs."""
        return _zero_input_vjp(x1, cotangent)

    def batch_diag_input_vjp(self, x, cotangent, parameter_values, chunk_size=256):
        """Zero: ``k(x, x) = v``."""
        return _zero_input_vjp(x, cotangent)


class _StationaryDiagonal:
    """``k(x, x) = variance`` for stationary kernels: an ``O(N)`` diagonal.

    Only the variance changes the diagonal; length-scales and periods have
    zero diagonal derivatives.
    """

    def batch_diag(self, x, parameter_values, chunk_size=256):
        variance = _bscalar(self.variance, parameter_values, x, "variance", type(self).__name__)
        return variance.reshape(-1, 1).expand(variance.shape[0], x.shape[1])

    def batch_diag_derivatives(self, x, parameter_values, chunk_size=256):
        derivatives = {}
        for parameter in self.parameters:
            value = _bparam(parameter, parameter_values, x)
            derivatives[parameter.name] = torch.zeros((1, *value.shape[1:], x.shape[1]), dtype=x.dtype, device=x.device)
        if _is_named(self.variance):
            derivatives[self.variance.name] = torch.ones((1, 1, x.shape[1]), dtype=x.dtype, device=x.device)
        return derivatives

    def batch_diag_input_vjp(self, x, cotangent, parameter_values, chunk_size=256):
        """Zero: the diagonal ``k(x, x) = v`` does not depend on ``x``."""
        return _zero_input_vjp(x, cotangent)


class RBF(_StationaryDiagonal, Kernel):
    r"""Squared exponential (Radial Basis Function / Gaussian) covariance kernel.

    .. math::

        k(\mathbf{x}_1, \mathbf{x}_2) = v \exp\left( -\frac{1}{2} \sum_{d=1}^D \frac{(x_{1d} - x_{2d})^2}{l_d^2} \right)

    Parameters
    ----------
    lengthscale : float or torch.Tensor or Parameter, default 1.0
        Characteristic lengthscale :math:`l`. Scalar or shape ``(D,)`` for automatic relevance determination (ARD).
    variance : float or torch.Tensor or Parameter, default 1.0
        Output variance :math:`v > 0`.
    """

    def __init__(self, lengthscale=1.0, variance=1.0):
        super().__init__(lengthscale, variance)
        self.lengthscale = lengthscale
        self.variance = variance

    def _geometry(self, x1, x2, parameter_values):
        value, lengthscale = _blengthscale(self.lengthscale, parameter_values, x1, "RBF")
        variance = _bscalar(self.variance, parameter_values, x1, "variance", "RBF")
        scaled_square = (_differences(x1, x2) / _view(lengthscale, 4)).square()  # (B, N, M, D)
        covariance = variance.reshape(-1, 1, 1) * torch.exp(-0.5 * scaled_square.sum(dim=-1))
        return value, lengthscale, variance, scaled_square, covariance

    def batch_evaluate(self, x1, x2, parameter_values):
        return self._geometry(x1, x2, parameter_values)[-1]

    def batch_derivatives(self, x1, x2, parameter_values):
        return self.batch_evaluate_and_derivatives(x1, x2, parameter_values)[1]

    def batch_evaluate_and_derivatives(self, x1, x2, parameter_values):
        value, lengthscale, variance, scaled_square, covariance = self._geometry(x1, x2, parameter_values)
        derivatives = {}
        if _is_named(self.lengthscale):
            per_feature = covariance.unsqueeze(-1) * scaled_square / _view(lengthscale, 4)
            derivatives[self.lengthscale.name] = _lengthscale_derivative(value, per_feature)
        if _is_named(self.variance):
            derivatives[self.variance.name] = _scalar_derivative(covariance / variance.reshape(-1, 1, 1))
        return covariance, derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        _, lengthscale, _, _, covariance = self._geometry(x1, x2, parameter_values)
        return -_radial_input_vjp(cotangent * covariance, x1, x2, 1.0 / lengthscale.square())

    def _spectral(self, frequencies, parameter_values):
        omega = _spectral_frequencies(frequencies)
        value, lengthscale = _blengthscale(self.lengthscale, parameter_values, omega, "RBF")
        variance = _bscalar(self.variance, parameter_values, omega, "variance", "RBF")
        features = omega.shape[-1]
        # S(ω) = v (2π)^{D/2} Π_d l_d exp(-½ Σ_d l_d² ω_d²)
        log_scale = torch.log(variance) + 0.5 * features * math.log(2.0 * math.pi) + _log_lengthscale_volume(lengthscale, features)
        density = torch.exp(log_scale.unsqueeze(-1) - 0.5 * (omega * lengthscale.unsqueeze(-2)).square().sum(dim=-1))
        return density, value, lengthscale, variance, omega

    def batch_spectral_density(self, frequencies, parameter_values):
        return self._spectral(frequencies, parameter_values)[0]

    def batch_spectral_density_derivatives(self, frequencies, parameter_values):
        return self.batch_spectral_density_and_derivatives(frequencies, parameter_values)[1]

    def batch_spectral_density_and_derivatives(self, frequencies, parameter_values):
        density, value, lengthscale, variance, omega = self._spectral(frequencies, parameter_values)
        derivatives = {}
        if _is_named(self.lengthscale):
            scale = lengthscale.unsqueeze(-2)
            per_feature = density.unsqueeze(-1) * (1.0 / scale - scale * omega.square())
            derivatives[self.lengthscale.name] = _spectral_lengthscale_derivative(value, per_feature)
        if _is_named(self.variance):
            _accumulate_derivative(derivatives, self.variance.name, (density / variance.unsqueeze(-1)).unsqueeze(1))
        return density, derivatives


class Periodic(_StationaryDiagonal, Kernel):
    r"""Periodic (exponentiated sine squared) covariance kernel.

    For scalar lengthscale :math:`l` and period :math:`p`:

    .. math::

        k(\mathbf{x}_1, \mathbf{x}_2) = v \exp\left( -\frac{2\sin^2\left(\frac{\pi \|\mathbf{x}_1 - \mathbf{x}_2\|}{p}\right)}{l^2} \right)

    With an ARD lengthscale the sine is applied per feature,
    :math:`v \exp\left(-2 \sum_d \sin^2(\pi (x_{1d} - x_{2d}) / p) / l_d^2\right)`.

    Parameters
    ----------
    lengthscale : float or torch.Tensor or Parameter, default 1.0
        Lengthscale :math:`l > 0`, scalar or ARD vector of shape ``(D,)``.
    variance : float or torch.Tensor or Parameter, default 1.0
        Scalar output variance :math:`v > 0`.
    period : float or torch.Tensor or Parameter, default 1.0
        Scalar period of the repetition :math:`p > 0`.
    """

    def __init__(self, lengthscale=1.0, variance=1.0, period=1.0):
        super().__init__(lengthscale, variance, period)
        self.lengthscale = lengthscale
        self.variance = variance
        self.period = period

    def _geometry(self, x1, x2, parameter_values):
        value, lengthscale = _blengthscale(self.lengthscale, parameter_values, x1, "Periodic")
        period = _bscalar(self.period, parameter_values, x1, "period", "Periodic")
        variance = _bscalar(self.variance, parameter_values, x1, "variance", "Periodic")
        difference = _differences(x1, x2)
        if lengthscale.shape[-1] == 1:
            # (B, N, M, 1): the Euclidean distance between the inputs.
            distance = difference.square().sum(dim=-1, keepdim=True).sqrt()
        else:
            # (B, N, M, D): per-feature distances for ARD length-scales.
            distance = difference.abs()
        sine = torch.sin(torch.pi * distance / _view(period, 4))
        exponent = (sine.square() / _view(lengthscale, 4).square()).sum(dim=-1)
        covariance = variance.reshape(-1, 1, 1) * torch.exp(-2.0 * exponent)
        return value, lengthscale, period, variance, difference, distance, sine, covariance

    def batch_evaluate(self, x1, x2, parameter_values):
        return self._geometry(x1, x2, parameter_values)[-1]

    def batch_derivatives(self, x1, x2, parameter_values):
        return self.batch_evaluate_and_derivatives(x1, x2, parameter_values)[1]

    def batch_evaluate_and_derivatives(self, x1, x2, parameter_values):
        value, lengthscale, period, variance, _, distance, sine, covariance = self._geometry(x1, x2, parameter_values)
        lengthscale_view = _view(lengthscale, 4)
        derivatives = {}
        if _is_named(self.lengthscale):
            per_feature = covariance.unsqueeze(-1) * (4.0 * sine.square() / lengthscale_view.pow(3))
            derivatives[self.lengthscale.name] = _lengthscale_derivative(value, per_feature)
        if _is_named(self.variance):
            derivatives[self.variance.name] = _scalar_derivative(covariance / variance.reshape(-1, 1, 1))
        if _is_named(self.period):
            period_view = _view(period, 4)
            phase = torch.pi * distance / period_view
            period_derivative = covariance * (
                4.0 * sine * torch.cos(phase) * (torch.pi * distance / period_view.square()) / lengthscale_view.square()
            ).sum(dim=-1)
            derivatives[self.period.name] = _scalar_derivative(period_derivative)
        return covariance, derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        r"""Input gradient of the periodic kernel.

        With ``φ = π δ / p`` and ``d sin²φ / dδ = (π/p) sin 2φ``:
        scalar length-scale (``δ = ‖x1-x2‖``):
        ``∂k/∂x1 = -k (2π / (p l²)) sin(2φ) (x1 - x2) / δ``;
        ARD (``δ_d = x1_d - x2_d``):
        ``∂k/∂x1_d = -k (2π / (p l_d²)) sin(2π δ_d / p)``.
        """
        _, lengthscale, period, _, difference, distance, _, covariance = self._geometry(x1, x2, parameter_values)
        weighted = cotangent * covariance
        factor = -2.0 * torch.pi / (period.reshape(-1, 1) * lengthscale.square())  # (B, 1 or D)
        if lengthscale.shape[-1] == 1:
            distance = distance[..., 0]
            double_sine = torch.sin(2.0 * torch.pi * distance / period.reshape(-1, 1, 1))
            safe = torch.where(distance > 0, distance, torch.ones_like(distance))
            radial = torch.where(distance > 0, double_sine / safe, torch.zeros_like(distance))
            return _radial_input_vjp(weighted * radial, x1, x2, factor)
        double_sine = torch.sin(2.0 * torch.pi * difference / _view(period, 4))
        per_feature = (weighted.unsqueeze(-1) * double_sine).sum(dim=-2)  # (B, N, D)
        return factor.unsqueeze(-2) * per_feature


class Matern(_StationaryDiagonal, Kernel):
    r"""Matérn covariance kernel for arbitrary smoothness :math:`\nu > 0`.

    The covariance between two points at distance :math:`r = \sqrt{\sum_{d=1}^D (x_{1d} - x_{2d})^2 / l_d^2}` is:

    .. math::

        k(\mathbf{x}_1, \mathbf{x}_2) = v \frac{2^{1-\nu}}{\Gamma(\nu)} \left(\sqrt{2\nu} r\right)^\nu K_\nu\left(\sqrt{2\nu} r\right)

    where :math:`K_\nu` is the modified Bessel function of the second kind.

    Parameters
    ----------
    lengthscale : float or torch.Tensor or Parameter, default 1.0
        Lengthscale parameter :math:`l`, scalar or ARD vector of shape ``(D,)``.
    variance : float or torch.Tensor or Parameter, default 1.0
        Output variance :math:`v > 0`.
    nu : float, default 1.5
        Smoothness parameter :math:`\nu > 0`.
    """

    def __init__(self, lengthscale=1.0, variance=1.0, nu=1.5):
        if not isinstance(nu, (int, float)) or nu <= 0 or not math.isfinite(float(nu)):
            raise ValueError("Matern nu must be a positive finite number.")
        super().__init__(lengthscale, variance)
        self.lengthscale = lengthscale
        self.variance = variance
        self.nu = float(nu)
        self._half_integer = _half_integer_order(self.nu)

    def _geometry(self, x1, x2, parameter_values):
        value, lengthscale = _blengthscale(self.lengthscale, parameter_values, x1, "Matern")
        variance = _bscalar(self.variance, parameter_values, x1, "variance", "Matern")
        difference = _differences(x1, x2)
        scaled_distance = (difference / _view(lengthscale, 4)).square().sum(-1).sqrt()
        argument = math.sqrt(2.0 * self.nu) * scaled_distance
        return value, lengthscale, variance, difference, scaled_distance, argument

    def _log_coefficient(self, reference):
        nu = torch.as_tensor(self.nu, dtype=reference.dtype, device=reference.device)
        return (1.0 - nu) * math.log(2.0) - torch.lgamma(nu)

    def _correlation(self, argument, derivative=False):
        """Return ``f(a)`` (and ``f'(a)`` when ``derivative``) with ``f(0) = 1``."""
        if self._half_integer is not None:
            value, slope = _half_integer_matern(self._half_integer, argument)
            return (value, slope) if derivative else value
        coefficient = torch.exp(self._log_coefficient(argument))
        positive = argument > 0
        value = coefficient * _power_bessel_k(self.nu, self.nu, argument)
        value = torch.where(positive, value, torch.ones_like(value))
        if not derivative:
            return value
        slope = -coefficient * _power_bessel_k(self.nu, self.nu - 1.0, argument)
        # The slope only enters multiplied by (x_d - x'_d)^2 / s, which
        # vanishes at s = 0.
        slope = torch.where(positive, slope, torch.zeros_like(slope))
        return value, slope

    @staticmethod
    def _radial(scaled_distance, slope):
        """``f'(a) / s``, set to zero at ``s = 0`` (where it multiplies a zero difference)."""
        positive = scaled_distance > 0
        safe = torch.where(positive, scaled_distance, torch.ones_like(scaled_distance))
        return torch.where(positive, slope / safe, torch.zeros_like(slope))

    def batch_evaluate(self, x1, x2, parameter_values):
        _, _, variance, _, _, argument = self._geometry(x1, x2, parameter_values)
        return variance.reshape(-1, 1, 1) * self._correlation(argument)

    def batch_derivatives(self, x1, x2, parameter_values):
        return self.batch_evaluate_and_derivatives(x1, x2, parameter_values)[1]

    def batch_evaluate_and_derivatives(self, x1, x2, parameter_values):
        value, lengthscale, variance, difference, scaled_distance, argument = self._geometry(x1, x2, parameter_values)
        correlation, slope = self._correlation(argument, derivative=True)
        covariance = variance.reshape(-1, 1, 1) * correlation
        derivatives = {}
        if _is_named(self.lengthscale):
            radial = -self._radial(scaled_distance, slope)
            per_feature = (
                variance.reshape(-1, 1, 1, 1)
                * radial.unsqueeze(-1)
                * math.sqrt(2.0 * self.nu)
                * difference.square()
                / _view(lengthscale, 4).pow(3)
            )
            derivatives[self.lengthscale.name] = _lengthscale_derivative(value, per_feature)
        if _is_named(self.variance):
            derivatives[self.variance.name] = _scalar_derivative(correlation)
        return covariance, derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        """Coincident points contribute zero (for ``ν = 1/2`` the derivative at zero distance is not defined)."""
        _, lengthscale, variance, _, scaled_distance, argument = self._geometry(x1, x2, parameter_values)
        _, slope = self._correlation(argument, derivative=True)
        weights = cotangent * variance.reshape(-1, 1, 1) * math.sqrt(2.0 * self.nu) * self._radial(scaled_distance, slope)
        return _radial_input_vjp(weights, x1, x2, 1.0 / lengthscale.square())

    def _spectral(self, frequencies, parameter_values):
        omega = _spectral_frequencies(frequencies)
        value, lengthscale = _blengthscale(self.lengthscale, parameter_values, omega, "Matern")
        variance = _bscalar(self.variance, parameter_values, omega, "variance", "Matern")
        features, nu = omega.shape[-1], self.nu
        power = nu + 0.5 * features
        # S(ω) = v 2^D π^{D/2} Γ(ν + D/2) (2ν)^ν / Γ(ν) Π_d l_d (2ν + Σ_d l_d² ω_d²)^{-(ν + D/2)}
        constant = (
            features * math.log(2.0) + 0.5 * features * math.log(math.pi) + math.lgamma(power)
            - math.lgamma(nu) + nu * math.log(2.0 * nu)
        )
        base = 2.0 * nu + (omega * lengthscale.unsqueeze(-2)).square().sum(dim=-1)  # (B, M)
        log_scale = torch.log(variance) + constant + _log_lengthscale_volume(lengthscale, features)
        density = torch.exp(log_scale.unsqueeze(-1) - power * torch.log(base))
        return density, value, lengthscale, variance, omega, base

    def batch_spectral_density(self, frequencies, parameter_values):
        return self._spectral(frequencies, parameter_values)[0]

    def batch_spectral_density_derivatives(self, frequencies, parameter_values):
        return self.batch_spectral_density_and_derivatives(frequencies, parameter_values)[1]

    def batch_spectral_density_and_derivatives(self, frequencies, parameter_values):
        density, value, lengthscale, variance, omega, base = self._spectral(frequencies, parameter_values)
        derivatives = {}
        if _is_named(self.lengthscale):
            scale = lengthscale.unsqueeze(-2)
            power = 2.0 * self.nu + omega.shape[-1]
            per_feature = density.unsqueeze(-1) * (1.0 / scale - power * scale * omega.square() / base.unsqueeze(-1))
            derivatives[self.lengthscale.name] = _spectral_lengthscale_derivative(value, per_feature)
        if _is_named(self.variance):
            _accumulate_derivative(derivatives, self.variance.name, (density / variance.unsqueeze(-1)).unsqueeze(1))
        return density, derivatives


class Matern32(Matern):
    r"""Matérn 3/2 covariance kernel (:math:`\nu = 1.5`).

    .. math::

        k(\mathbf{x}_1, \mathbf{x}_2) = v (1 + \sqrt{3}r) \exp(-\sqrt{3}r)

    where :math:`r = \sqrt{\sum_{d=1}^D (x_{1d} - x_{2d})^2 / l_d^2}`.

    Parameters
    ----------
    lengthscale : float or torch.Tensor or Parameter, default 1.0
        Lengthscale parameter :math:`l`, scalar or ARD vector of shape ``(D,)``.
    variance : float or torch.Tensor or Parameter, default 1.0
        Output variance :math:`v > 0`.
    """

    def __init__(self, lengthscale=1.0, variance=1.0):
        super().__init__(lengthscale=lengthscale, variance=variance, nu=1.5)


class Matern52(Matern):
    r"""Matérn 5/2 covariance kernel (:math:`\nu = 2.5`).

    .. math::

        k(\mathbf{x}_1, \mathbf{x}_2) = v \left(1 + \sqrt{5}r + \frac{5}{3}r^2\right) \exp(-\sqrt{5}r)

    where :math:`r = \sqrt{\sum_{d=1}^D (x_{1d} - x_{2d})^2 / l_d^2}`.

    Parameters
    ----------
    lengthscale : float or torch.Tensor or Parameter, default 1.0
        Lengthscale parameter :math:`l`, scalar or ARD vector of shape ``(D,)``.
    variance : float or torch.Tensor or Parameter, default 1.0
        Output variance :math:`v > 0`.
    """

    def __init__(self, lengthscale=1.0, variance=1.0):
        super().__init__(lengthscale=lengthscale, variance=variance, nu=2.5)


class RationalQuadratic(_StationaryDiagonal, Kernel):
    r"""Rational quadratic covariance kernel.

    Equivalent to a continuous scale mixture of RBF kernels with Gamma-distributed inverse squared lengthscales:

    .. math::

        k(\mathbf{x}_1, \mathbf{x}_2) = v \left( 1 + \frac{r^2}{2\alpha} \right)^{-\alpha}, \quad r^2 = \sum_{d=1}^D \frac{(x_{1d} - x_{2d})^2}{l_d^2}

    Parameters
    ----------
    lengthscale : float or torch.Tensor or Parameter, default 1.0
        Lengthscale parameter :math:`l`, scalar or ARD vector of shape ``(D,)``.
    variance : float or torch.Tensor or Parameter, default 1.0
        Output variance :math:`v > 0`.
    alpha : float or torch.Tensor or Parameter, default 1.0
        Scale mixture shape parameter :math:`\alpha > 0`.
    """

    def __init__(self, lengthscale=1.0, variance=1.0, alpha=1.0):
        super().__init__(lengthscale, variance, alpha)
        self.lengthscale = lengthscale
        self.variance = variance
        self.alpha = alpha

    def _geometry(self, x1, x2, parameter_values):
        value, lengthscale = _blengthscale(self.lengthscale, parameter_values, x1, "RationalQuadratic")
        variance = _bscalar(self.variance, parameter_values, x1, "variance", "RationalQuadratic")
        alpha = _bscalar(self.alpha, parameter_values, x1, "alpha", "RationalQuadratic").reshape(-1, 1, 1)
        scaled_square = (_differences(x1, x2) / _view(lengthscale, 4)).square()
        squared_distance = scaled_square.sum(dim=-1)
        base = 1.0 + squared_distance / (2.0 * alpha)
        covariance = variance.reshape(-1, 1, 1) * base.pow(-alpha)
        return value, lengthscale, variance, alpha, scaled_square, squared_distance, base, covariance

    def batch_evaluate(self, x1, x2, parameter_values):
        return self._geometry(x1, x2, parameter_values)[-1]

    def batch_derivatives(self, x1, x2, parameter_values):
        return self.batch_evaluate_and_derivatives(x1, x2, parameter_values)[1]

    def batch_evaluate_and_derivatives(self, x1, x2, parameter_values):
        value, lengthscale, variance, alpha, scaled_square, squared_distance, base, covariance = self._geometry(
            x1, x2, parameter_values
        )
        derivatives = {}
        if _is_named(self.lengthscale):
            per_feature = (covariance / base).unsqueeze(-1) * scaled_square / _view(lengthscale, 4)
            derivatives[self.lengthscale.name] = _lengthscale_derivative(value, per_feature)
        if _is_named(self.variance):
            derivatives[self.variance.name] = _scalar_derivative(covariance / variance.reshape(-1, 1, 1))
        if _is_named(self.alpha):
            alpha_derivative = covariance * (squared_distance / (2.0 * alpha * base) - torch.log(base))
            derivatives[self.alpha.name] = _scalar_derivative(alpha_derivative)
        return covariance, derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        _, lengthscale, _, _, _, _, base, covariance = self._geometry(x1, x2, parameter_values)
        return -_radial_input_vjp(cotangent * covariance / base, x1, x2, 1.0 / lengthscale.square())


def _prod_except(values):
    """``out[..., d] = Π_{d' ≠ d} values[..., d']`` along the last axis (no division)."""
    ones = torch.ones_like(values[..., :1])
    prefix = torch.cumprod(torch.cat([ones, values[..., :-1]], dim=-1), dim=-1)
    suffix = torch.cumprod(torch.cat([values[..., 1:], ones], dim=-1).flip(-1), dim=-1).flip(-1)
    return prefix * suffix


def _per_feature_derivative(value, per_feature):
    """Shape a derivative ``(B, Q, N, M, D)`` of a ``(Q,)`` or ``(Q, D)`` parameter like the parameter.

    A value shared by the features (``(Q,)`` or ``(Q, 1)``) gets the sum over the
    features; the result is ``(B, *parameter_shape, N, M)``.
    """
    if value[0].numel() == per_feature.shape[1]:
        per_feature = per_feature.sum(dim=-1)
    else:
        per_feature = per_feature.movedim(-1, 2)
    return per_feature.reshape(per_feature.shape[0], *value.shape[1:], *per_feature.shape[-2:])


class SpectralMixture(Kernel):
    r"""Spectral mixture covariance kernel (Wilson & Adams, 2013).

    A mixture of :math:`Q` Gaussians in the spectral domain gives, with
    :math:`\boldsymbol{\tau} = \mathbf{x}_1 - \mathbf{x}_2`,

    .. math::

        k(\mathbf{x}_1, \mathbf{x}_2) = \sum_{q=1}^Q w_q \prod_{d=1}^D
        \exp\left(-\frac{\tau_d^2}{2 l_{qd}^2}\right) \cos\left(2 \pi \mu_{qd} \tau_d\right)

    Component :math:`q` is quasi-periodic with frequency :math:`\mu_{qd}` (period
    :math:`1 / \mu_{qd}`) and its correlations decay with lengthscale :math:`l_{qd}`;
    its spectral density is a Gaussian with mean :math:`\pm 2 \pi \mu_{qd}` and standard
    deviation :math:`1 / l_{qd}` in angular frequency. The kernel is stationary
    (usable with :class:`~BayesianDLL.GP.ToeplitzGP` and Hilbert-space latent GPs).

    Parameters
    ----------
    weights : float or torch.Tensor or Parameter
        Mixture weights :math:`w_q > 0`, shape ``(Q,)``; ``k(x, x) = Σ_q w_q``.
    frequencies : float or torch.Tensor or Parameter
        Frequencies :math:`\mu_{qd} \geq 0`, shape ``(Q,)`` (shared by the features) or ``(Q, D)``.
    lengthscales : float or torch.Tensor or Parameter
        Lengthscales :math:`l_{qd} > 0`, shape ``(Q,)`` (shared by the features) or ``(Q, D)``.
    """

    def __init__(self, weights, frequencies, lengthscales):
        super().__init__(weights, frequencies, lengthscales)
        self.weights = weights
        self.frequencies = frequencies
        self.lengthscales = lengthscales

    def _mixture(self, reference, parameter_values):
        """``(w_value, w (B, Q), μ_value, μ (B, Q, 1 or D), l_value, l (B, Q, 1 or D))``."""
        weights_value = _bparam(self.weights, parameter_values, reference)
        weights = weights_value.reshape(weights_value.shape[0], -1)
        count, features = weights.shape[1], reference.shape[-1]
        result = [weights_value, weights]
        for parameter, label in ((self.frequencies, "frequencies"), (self.lengthscales, "lengthscales")):
            value = _bparam(parameter, parameter_values, reference)
            per_component = value[0].numel() // count if value[0].numel() % count == 0 else 0
            if per_component not in (1, features):
                raise ValueError(
                    f"SpectralMixture {label} must have shape ({count},) or ({count}, {features}) for {count} "
                    f"components and {features} features; got {tuple(value.shape[1:])}."
                )
            result += [value, value.reshape(value.shape[0], count, per_component)]
        return result

    def _geometry(self, x1, x2, parameter_values):
        weights_value, weights, frequency_value, frequencies, lengthscale_value, lengthscales = self._mixture(x1, parameter_values)
        tau = _differences(x1, x2).unsqueeze(1)  # (B, 1, N, M, D)
        frequency = frequencies[:, :, None, None, :]
        lengthscale = lengthscales[:, :, None, None, :]
        scaled = tau / lengthscale  # (B, Q, N, M, D)
        envelope = torch.exp(-0.5 * scaled.square().sum(dim=-1))  # (B, Q, N, M)
        phase = 2.0 * torch.pi * frequency * tau
        cosines = torch.cos(phase)
        components = envelope * cosines.prod(dim=-1)
        covariance = (weights[:, :, None, None] * components).sum(dim=1)
        return {
            "weights_value": weights_value, "weights": weights, "frequency_value": frequency_value,
            "frequency": frequency, "lengthscale_value": lengthscale_value, "lengthscale": lengthscale,
            "tau": tau, "scaled": scaled, "envelope": envelope, "phase": phase, "cosines": cosines,
            "components": components, "covariance": covariance,
        }

    def batch_evaluate(self, x1, x2, parameter_values):
        return self._geometry(x1, x2, parameter_values)["covariance"]

    def batch_derivatives(self, x1, x2, parameter_values):
        parts = self._geometry(x1, x2, parameter_values)
        weighted = parts["weights"][:, :, None, None, None]
        derivatives = {}
        if _is_named(self.weights):
            components = parts["components"]
            _accumulate_derivative(derivatives, self.weights.name,
                                   components.reshape(components.shape[0], *parts["weights_value"].shape[1:], *components.shape[-2:]))
        if _is_named(self.lengthscales):
            # ∂/∂l_qd = w_q k_q τ_d² / l_qd³
            per_feature = weighted * parts["components"].unsqueeze(-1) * parts["scaled"].square() / parts["lengthscale"]
            _accumulate_derivative(derivatives, self.lengthscales.name, _per_feature_derivative(parts["lengthscale_value"], per_feature))
        if _is_named(self.frequencies):
            # ∂/∂μ_qd = -w_q e_q Π_{d'≠d} cos_qd' sin(2π μ_qd τ_d) 2π τ_d
            others = _prod_except(parts["cosines"])
            per_feature = -weighted * parts["envelope"].unsqueeze(-1) * others * torch.sin(parts["phase"]) * (2.0 * torch.pi * parts["tau"])
            _accumulate_derivative(derivatives, self.frequencies.name, _per_feature_derivative(parts["frequency_value"], per_feature))
        return derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        r"""``∂k/∂x1_d = -Σ_q w_q e_q [k̃_q τ_d / l_qd² + Π_{d'≠d} cos_qd' sin(2π μ_qd τ_d) 2π μ_qd]`` with ``k̃_q = Π_d cos_qd``."""
        parts = self._geometry(x1, x2, parameter_values)
        weighted = parts["weights"][:, :, None, None, None]
        envelope = parts["envelope"].unsqueeze(-1)
        decay = parts["components"].unsqueeze(-1) * parts["tau"] / parts["lengthscale"].square()
        oscillation = envelope * _prod_except(parts["cosines"]) * torch.sin(parts["phase"]) * (2.0 * torch.pi * parts["frequency"])
        per_feature = -(weighted * (decay + oscillation)).sum(dim=1)  # (B, N, M, D)
        return (cotangent.unsqueeze(-1) * per_feature).sum(dim=-2)

    def batch_diag(self, x, parameter_values, chunk_size=256):
        weights = self._mixture(x, parameter_values)[1]
        return weights.sum(dim=-1, keepdim=True).expand(weights.shape[0], x.shape[1])

    def batch_diag_derivatives(self, x, parameter_values, chunk_size=256):
        """``k(x, x) = Σ_q w_q``: only the weights change the diagonal."""
        derivatives = {}
        for parameter in self.parameters:
            value = _bparam(parameter, parameter_values, x)
            derivatives[parameter.name] = torch.zeros((1, *value.shape[1:], x.shape[1]), dtype=x.dtype, device=x.device)
        if _is_named(self.weights):
            derivatives[self.weights.name] = derivatives[self.weights.name] + 1.0
        return derivatives

    def batch_diag_input_vjp(self, x, cotangent, parameter_values, chunk_size=256):
        """Zero: the diagonal ``Σ_q w_q`` does not depend on ``x``."""
        return _zero_input_vjp(x, cotangent)

    def _spectral(self, frequencies, parameter_values):
        r"""``S(ω) = Σ_q w_q Π_d g_qd(ω_d)``, ``g = √(2π) l ½ [e⁻ + e⁺]``, ``e^∓ = exp(-½ l² (ω ∓ 2πμ)²)``."""
        omega = _spectral_frequencies(frequencies)
        weights_value, weights, frequency_value, frequencies, lengthscale_value, lengthscales = self._mixture(omega, parameter_values)
        omega = omega.unsqueeze(1)  # (1, 1, M, D)
        centre = 2.0 * torch.pi * frequencies.unsqueeze(-2)  # (B, Q, 1, 1 or D)
        lengthscale = lengthscales.unsqueeze(-2)
        below, above = omega - centre, omega + centre
        minus = torch.exp(-0.5 * (lengthscale * below).square())
        plus = torch.exp(-0.5 * (lengthscale * above).square())
        factors = math.sqrt(2.0 * math.pi) * lengthscale * 0.5 * (minus + plus)  # (B, Q, M, D)
        products = factors.prod(dim=-1)  # (B, Q, M)
        density = (weights.unsqueeze(-1) * products).sum(dim=1)
        return {
            "density": density, "weights_value": weights_value, "weights": weights, "frequency_value": frequency_value,
            "lengthscale_value": lengthscale_value, "lengthscale": lengthscale, "below": below, "above": above,
            "minus": minus, "plus": plus, "factors": factors, "products": products,
        }

    def batch_spectral_density(self, frequencies, parameter_values):
        return self._spectral(frequencies, parameter_values)["density"]

    def batch_spectral_density_derivatives(self, frequencies, parameter_values):
        parts = self._spectral(frequencies, parameter_values)
        weighted = parts["weights"][:, :, None, None] * _prod_except(parts["factors"])  # w_q Π_{d'≠d} g_qd'
        lengthscale, minus, plus = parts["lengthscale"], parts["minus"], parts["plus"]
        amplitude = math.sqrt(2.0 * math.pi) * lengthscale * 0.5
        derivatives = {}
        if _is_named(self.weights):
            products = parts["products"]
            _accumulate_derivative(derivatives, self.weights.name,
                                   products.reshape(products.shape[0], *parts["weights_value"].shape[1:], products.shape[-1]))
        if _is_named(self.lengthscales):
            slope = parts["factors"] / lengthscale - amplitude * lengthscale * (minus * parts["below"].square() + plus * parts["above"].square())
            per_feature = (weighted * slope).unsqueeze(2)  # (B, Q, 1, M, D)
            _accumulate_derivative(derivatives, self.lengthscales.name,
                                   _per_feature_derivative(parts["lengthscale_value"], per_feature).squeeze(-2))
        if _is_named(self.frequencies):
            slope = amplitude * lengthscale.square() * 2.0 * torch.pi * (minus * parts["below"] - plus * parts["above"])
            per_feature = (weighted * slope).unsqueeze(2)
            _accumulate_derivative(derivatives, self.frequencies.name,
                                   _per_feature_derivative(parts["frequency_value"], per_feature).squeeze(-2))
        return derivatives


def _accumulate_derivative(derivatives, name, derivative):
    derivatives[name] = derivatives[name] + derivative if name in derivatives else derivative


class Linear(Kernel):
    r"""Linear covariance kernel with offset.

    .. math::

        k(\mathbf{x}_1, \mathbf{x}_2) = v (\mathbf{x}_1 - \mathbf{c})^\top (\mathbf{x}_2 - \mathbf{c})

    Parameters
    ----------
    variance : float or torch.Tensor or Parameter, default 1.0
        Variance scaling factor :math:`v > 0`.
    offset : float or torch.Tensor or Parameter, default 0.0
        Offset vector :math:`\mathbf{c}`, scalar or shape ``(D,)``.
    """

    def __init__(self, variance=1.0, offset=0.0):
        super().__init__(variance, offset)
        self.variance = variance
        self.offset = offset

    def _centred(self, x1, x2, parameter_values):
        variance = _bscalar(self.variance, parameter_values, x1, "variance", "Linear")
        offset_value = _bparam(self.offset, parameter_values, x1)
        offset = offset_value.reshape(offset_value.shape[0], 1, -1)
        return variance, offset_value, offset, x1 - offset, x2 - offset

    def batch_evaluate(self, x1, x2, parameter_values):
        variance, _, _, left, right = self._centred(x1, x2, parameter_values)
        return variance.reshape(-1, 1, 1) * (left @ right.transpose(-2, -1))

    def batch_derivatives(self, x1, x2, parameter_values):
        variance, offset_value, offset, left, right = self._centred(x1, x2, parameter_values)
        derivatives = {}
        if _is_named(self.variance):
            derivatives[self.variance.name] = _scalar_derivative(left @ right.transpose(-2, -1))
        if _is_named(self.offset):
            per_feature = variance.reshape(-1, 1, 1, 1) * (2 * offset.unsqueeze(1) - x1.unsqueeze(-2) - x2.unsqueeze(-3))
            if offset_value[0].numel() == 1:
                derivatives[self.offset.name] = per_feature.sum(dim=-1).unsqueeze(1)
            else:
                derivatives[self.offset.name] = per_feature.movedim(-1, 1)
        return derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        """``∂k/∂x1 = v (x2 - c)``, so the VJP is ``v G (x2 - c)``."""
        variance, _, _, _, right = self._centred(x1, x2, parameter_values)
        return variance.reshape(-1, 1, 1) * (cotangent @ right)

    def batch_diag_input_vjp(self, x, cotangent, parameter_values, chunk_size=256):
        """``k(x, x) = v ‖x - c‖²``, so the VJP is ``2 v (x - c) g``."""
        variance, _, _, left, _ = self._centred(x, x, parameter_values)
        return 2.0 * variance.reshape(-1, 1, 1) * left * cotangent.unsqueeze(-1)


class SumKernel(Kernel):
    r"""Sum of covariance kernels :math:`k = k_1 + k_2 + \dots` (also built with ``k1 + k2``).

    Parameters
    ----------
    *kernels : Kernel or float or callable
        Kernels to sum. A number is a constant kernel without gradient, a plain
        callable ``k(x1, x2)`` gets no gradients (unbatched inputs only).
    """

    def __init__(self, *kernels):
        self.kernels = tuple(kernels)
        super().__init__(*(parameter for kernel in self.kernels for parameter in _kernel_parameters(kernel)))

    def batch_evaluate(self, x1, x2, parameter_values):
        return sum(_batch_evaluate_kernel(kernel, x1, x2, parameter_values) for kernel in self.kernels)

    def batch_derivatives(self, x1, x2, parameter_values):
        derivatives = {}
        for kernel in self.kernels:
            for name, derivative in _batch_kernel_derivatives(kernel, x1, x2, parameter_values).items():
                derivatives[name] = derivatives[name] + derivative if name in derivatives else derivative
        return derivatives

    def batch_evaluate_and_derivatives(self, x1, x2, parameter_values):
        total = None
        derivatives = {}
        for kernel in self.kernels:
            val, k_derivs = _batch_evaluate_and_derivatives_kernel(kernel, x1, x2, parameter_values)
            total = val if total is None else total + val
            for name, derivative in k_derivs.items():
                derivatives[name] = derivatives[name] + derivative if name in derivatives else derivative
        return total, derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        return sum(_batch_kernel_input_vjp(kernel, x1, x2, cotangent, parameter_values) for kernel in self.kernels)

    def batch_diag_input_vjp(self, x, cotangent, parameter_values, chunk_size=256):
        """Sum rule: the parts' diagonal input VJPs added up."""
        return sum(_batch_kernel_diag_input_vjp(kernel, x, cotangent, parameter_values, chunk_size) for kernel in self.kernels)

    def _spectral_parts(self):
        if not all(isinstance(kernel, Kernel) for kernel in self.kernels):
            raise NotImplementedError("A sum with a constant or a plain callable has no closed-form spectral density.")
        return self.kernels

    def batch_spectral_density(self, frequencies, parameter_values):
        """The sum of the parts' spectral densities."""
        return sum(kernel.batch_spectral_density(frequencies, parameter_values) for kernel in self._spectral_parts())

    def batch_spectral_density_derivatives(self, frequencies, parameter_values):
        derivatives = {}
        for kernel in self._spectral_parts():
            for name, derivative in kernel.batch_spectral_density_derivatives(frequencies, parameter_values).items():
                _accumulate_derivative(derivatives, name, derivative)
        return derivatives

    def batch_spectral_density_and_derivatives(self, frequencies, parameter_values):
        total = None
        derivatives = {}
        for kernel in self._spectral_parts():
            val, k_derivs = kernel.batch_spectral_density_and_derivatives(frequencies, parameter_values)
            total = val if total is None else total + val
            for name, derivative in k_derivs.items():
                _accumulate_derivative(derivatives, name, derivative)
        return total, derivatives


class ProductKernel(Kernel):
    r"""Elementwise product of covariance kernels :math:`k = k_1 \cdot k_2 \cdot \dots` (also built with ``k1 * k2``).

    Parameters
    ----------
    *kernels : Kernel or float or callable
        Kernels to multiply, as for :class:`SumKernel`.
    """

    def __init__(self, *kernels):
        self.kernels = tuple(kernels)
        super().__init__(*(parameter for kernel in self.kernels for parameter in _kernel_parameters(kernel)))

    def batch_evaluate(self, x1, x2, parameter_values):
        result = None
        for kernel in self.kernels:
            value = _batch_evaluate_kernel(kernel, x1, x2, parameter_values)
            result = value if result is None else result * value
        return result

    def _others(self, x1, x2, parameter_values):
        values = [_batch_evaluate_kernel(kernel, x1, x2, parameter_values) for kernel in self.kernels]
        others = []
        for index in range(len(values)):
            other = None
            for other_index, value in enumerate(values):
                if other_index != index:
                    other = value if other is None else other * value
            others.append(other)
        return others

    def batch_derivatives(self, x1, x2, parameter_values):
        return self.batch_evaluate_and_derivatives(x1, x2, parameter_values)[1]

    def batch_evaluate_and_derivatives(self, x1, x2, parameter_values):
        pairs = [_batch_evaluate_and_derivatives_kernel(kernel, x1, x2, parameter_values) for kernel in self.kernels]
        values = [p[0] for p in pairs]
        total = None
        for val in values:
            total = val if total is None else total * val
        derivatives = {}
        for index, (_, k_derivs) in enumerate(pairs):
            if not k_derivs:
                continue
            other = None
            for other_index, val in enumerate(values):
                if other_index != index:
                    other = val if other is None else other * val
            for name, derivative in k_derivs.items():
                contribution = derivative if other is None else _times_matrix(derivative, other)
                derivatives[name] = derivatives[name] + contribution if name in derivatives else contribution
        return total, derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        """Product rule: kernel ``k`` receives the cotangent ``G ⊙ Π_{j≠k} K_j``."""
        result = 0
        for kernel, other in zip(self.kernels, self._others(x1, x2, parameter_values)):
            weighted = cotangent if other is None else cotangent * other
            result = result + _batch_kernel_input_vjp(kernel, x1, x2, weighted, parameter_values)
        return result

    def batch_diag_input_vjp(self, x, cotangent, parameter_values, chunk_size=256):
        """Product rule on the diagonal: part ``k`` receives the cotangent ``g ⊙ Π_{j≠k} diag K_j``."""
        diagonals = [_batch_kernel_diag(kernel, x, parameter_values, chunk_size) for kernel in self.kernels]
        result = 0
        for index, kernel in enumerate(self.kernels):
            weighted = cotangent
            for other_index, diagonal in enumerate(diagonals):
                if other_index != index:
                    weighted = weighted * diagonal
            result = result + _batch_kernel_diag_input_vjp(kernel, x, weighted, parameter_values, chunk_size)
        return result

    def _spectral_parts(self, reference, parameter_values):
        """``(kernel, scale, constants)``: the one stationary part and the product ``(B,)`` of the constant parts."""
        stationary = [kernel for kernel in self.kernels if isinstance(kernel, Kernel) and not isinstance(kernel, Constant)]
        others = [kernel for kernel in self.kernels if not (isinstance(kernel, Kernel) and not isinstance(kernel, Constant))]
        if len(stationary) != 1 or any(callable(kernel) and not isinstance(kernel, Kernel) for kernel in others):
            raise NotImplementedError(
                "Only a product of one stationary kernel and constants has a closed-form spectral density."
            )
        values = [
            _bscalar(kernel.variance, parameter_values, reference, "variance", "Constant") if isinstance(kernel, Constant)
            else torch.as_tensor(kernel, dtype=reference.dtype, device=reference.device).reshape(1)
            for kernel in others
        ]
        return stationary[0], others, values

    def batch_spectral_density(self, frequencies, parameter_values):
        """``c S(ω)`` for a product of a stationary kernel with spectral density ``S`` and constants ``c``."""
        reference = _spectral_frequencies(frequencies)
        kernel, _, values = self._spectral_parts(reference, parameter_values)
        density = kernel.batch_spectral_density(frequencies, parameter_values)
        for value in values:
            density = value.unsqueeze(-1) * density
        return density

    def batch_spectral_density_derivatives(self, frequencies, parameter_values):
        reference = _spectral_frequencies(frequencies)
        kernel, others, values = self._spectral_parts(reference, parameter_values)
        density = kernel.batch_spectral_density(frequencies, parameter_values)
        scale = math.prod(values) if values else torch.ones(1, dtype=reference.dtype, device=reference.device)
        derivatives = {}
        for name, derivative in kernel.batch_spectral_density_derivatives(frequencies, parameter_values).items():
            _accumulate_derivative(derivatives, name, scale.reshape(-1, *([1] * (derivative.ndim - 1))) * derivative)
        for index, other in enumerate(others):
            if isinstance(other, Constant) and _is_named(other.variance):
                rest = density
                for other_index, value in enumerate(values):
                    if other_index != index:
                        rest = value.unsqueeze(-1) * rest
                _accumulate_derivative(derivatives, other.variance.name, rest.unsqueeze(1))
        return derivatives


def _times_diagonal(derivative, weights):
    """Multiply a diagonal derivative ``(B, *P, N)`` by weights ``(B, N)`` (broadcasting ``B``)."""
    return derivative * weights.reshape(weights.shape[0], *([1] * (derivative.ndim - 2)), weights.shape[-1])


class ChangePoint(Kernel):
    r"""Change-point kernel: a smooth switch between two kernels along one input feature.

    .. math::

        k(\mathbf{x}_1, \mathbf{x}_2) = \bar{s}(\mathbf{x}_1) \bar{s}(\mathbf{x}_2) k_1(\mathbf{x}_1, \mathbf{x}_2)
        + s(\mathbf{x}_1) s(\mathbf{x}_2) k_2(\mathbf{x}_1, \mathbf{x}_2),
        \quad s(\mathbf{x}) = \sigma\big(a (x_d - c)\big), \quad \bar{s} = 1 - s

    with the logistic sigmoid :math:`\sigma`: :math:`k_1` describes the function
    before the change point :math:`c` and :math:`k_2` after it, and the steepness
    :math:`a` sets how abrupt the change is. The functions on the two sides are
    independent (each kernel is weighted by an outer product of sigmoids).

    Parameters
    ----------
    kernel_before : Kernel
        Kernel :math:`k_1` for :math:`x_d < c`.
    kernel_after : Kernel
        Kernel :math:`k_2` for :math:`x_d > c`.
    location : float or torch.Tensor or Parameter
        Scalar change-point location :math:`c`.
    steepness : float or torch.Tensor or Parameter, default 1.0
        Scalar steepness :math:`a > 0` of the switch (in units of one over the input).
    dimension : int, default 0
        The input feature :math:`d` along which the change happens.
    """

    def __init__(self, kernel_before, kernel_after, location, steepness=1.0, dimension=0):
        for kernel in (kernel_before, kernel_after):
            if not isinstance(kernel, Kernel):
                raise TypeError("ChangePoint kernels must be instances of BayesianDLL.GP.Kernel.")
        if isinstance(dimension, bool) or not isinstance(dimension, int):
            raise TypeError("ChangePoint dimension must be an integer.")
        self.kernels = (kernel_before, kernel_after)
        self.location = location
        self.steepness = steepness
        self.dimension = dimension
        super().__init__(*kernel_before.parameters, *kernel_after.parameters, location, steepness)

    def _switch(self, x, parameter_values):
        """``(a, offset, s̄, s)``: steepness ``(B,)``, ``x_d - c``, ``1 - s(x)`` and ``s(x)`` ``(B, N)``."""
        if not -x.shape[-1] <= self.dimension < x.shape[-1]:
            raise ValueError(f"ChangePoint dimension {self.dimension} is out of range for {x.shape[-1]} input features.")
        location = _bscalar(self.location, parameter_values, x, "location", "ChangePoint")
        steepness = _bscalar(self.steepness, parameter_values, x, "steepness", "ChangePoint")
        offset = x[..., self.dimension] - location[:, None]
        scaled = steepness[:, None] * offset
        return steepness, offset, torch.sigmoid(-scaled), torch.sigmoid(scaled)

    def _parts(self, x1, x2, parameter_values):
        steepness, offset1, before1, after1 = self._switch(x1, parameter_values)
        _, offset2, before2, after2 = self._switch(x2, parameter_values)
        first = self.kernels[0].batch_evaluate(x1, x2, parameter_values)
        second = self.kernels[1].batch_evaluate(x1, x2, parameter_values)
        return steepness, (offset1, before1, after1), (offset2, before2, after2), first, second

    def batch_evaluate(self, x1, x2, parameter_values):
        _, (_, before1, after1), (_, before2, after2), first, second = self._parts(x1, x2, parameter_values)
        return _outer(before1, before2) * first + _outer(after1, after2) * second

    def batch_derivatives(self, x1, x2, parameter_values):
        r"""Sub-kernel parameters get ``s̄ s̄ᵀ ⊙ ∂K_1`` and ``s sᵀ ⊙ ∂K_2``.

        With ``t = a s s̄`` and ``r = s s̄ (x_d - c)``: ``∂s/∂c = -t``,
        ``∂s/∂a = r`` (and ``∂s̄ = -∂s``).
        """
        steepness, (offset1, before1, after1), (offset2, before2, after2), first, second = self._parts(x1, x2, parameter_values)
        derivatives = {}
        for kernel, weights in zip(self.kernels, (_outer(before1, before2), _outer(after1, after2))):
            for name, derivative in kernel.batch_derivatives(x1, x2, parameter_values).items():
                _accumulate_derivative(derivatives, name, _times_matrix(derivative, weights))
        # d k = (dŝ1 ŝ2ᵀ + ŝ1 dŝ2ᵀ) ⊙ K_1 + (ds1 s2ᵀ + s1 ds2ᵀ) ⊙ K_2 with dŝ = -ds.
        for parameter, slope1, slope2 in (
            (self.location, -steepness[:, None] * after1 * before1, -steepness[:, None] * after2 * before2),
            (self.steepness, after1 * before1 * offset1, after2 * before2 * offset2),
        ):
            if _is_named(parameter):
                derivative = (
                    -(_outer(slope1, before2) + _outer(before1, slope2)) * first
                    + (_outer(slope1, after2) + _outer(after1, slope2)) * second
                )
                _accumulate_derivative(derivatives, parameter.name, _scalar_derivative(derivative))
        return derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        """The sub-kernels' VJPs with the cotangents ``G ⊙ s̄ s̄ᵀ`` and ``G ⊙ s sᵀ``, plus the switch term on feature ``d``."""
        steepness, (_, before1, after1), (_, before2, after2), first, second = self._parts(x1, x2, parameter_values)
        result = self.kernels[0].batch_input_vjp(x1, x2, cotangent * _outer(before1, before2), parameter_values)
        result = result + self.kernels[1].batch_input_vjp(x1, x2, cotangent * _outer(after1, after2), parameter_values)
        # ∂s(x1_i)/∂x1_id = a s s̄, so row i gets a s_i s̄_i Σ_j G_ij (s_j K2_ij - s̄_j K1_ij).
        slope = steepness[:, None] * after1 * before1
        switch = slope * (cotangent * (after2.unsqueeze(-2) * second - before2.unsqueeze(-2) * first)).sum(dim=-1)
        return result + switch.unsqueeze(-1) * _unit(x1, self.dimension)

    def batch_diag(self, x, parameter_values, chunk_size=256):
        _, _, before, after = self._switch(x, parameter_values)
        first = self.kernels[0].batch_diag(x, parameter_values, chunk_size=chunk_size)
        second = self.kernels[1].batch_diag(x, parameter_values, chunk_size=chunk_size)
        return before.square() * first + after.square() * second

    def batch_diag_derivatives(self, x, parameter_values, chunk_size=256):
        steepness, offset, before, after = self._switch(x, parameter_values)
        derivatives = {}
        for kernel, weights in zip(self.kernels, (before.square(), after.square())):
            for name, derivative in kernel.batch_diag_derivatives(x, parameter_values, chunk_size=chunk_size).items():
                _accumulate_derivative(derivatives, name, _times_diagonal(derivative, weights))
        first = self.kernels[0].batch_diag(x, parameter_values, chunk_size=chunk_size)
        second = self.kernels[1].batch_diag(x, parameter_values, chunk_size=chunk_size)
        # d diag = 2 ds (s k2 - s̄ k1).
        for parameter, slope in (
            (self.location, -steepness[:, None] * after * before),
            (self.steepness, after * before * offset),
        ):
            if _is_named(parameter):
                _accumulate_derivative(derivatives, parameter.name, (2.0 * slope * (after * second - before * first)).unsqueeze(1))
        return derivatives

    def batch_diag_input_vjp(self, x, cotangent, parameter_values, chunk_size=256):
        steepness, _, before, after = self._switch(x, parameter_values)
        result = self.kernels[0].batch_diag_input_vjp(x, cotangent * before.square(), parameter_values, chunk_size=chunk_size)
        result = result + self.kernels[1].batch_diag_input_vjp(x, cotangent * after.square(), parameter_values, chunk_size=chunk_size)
        first = self.kernels[0].batch_diag(x, parameter_values, chunk_size=chunk_size)
        second = self.kernels[1].batch_diag(x, parameter_values, chunk_size=chunk_size)
        switch = 2.0 * cotangent * steepness[:, None] * after * before * (after * second - before * first)
        return result + switch.unsqueeze(-1) * _unit(x, self.dimension)


def _outer(a, b):
    """``(B, N)``, ``(B, M)`` -> ``(B, N, M)``."""
    return a.unsqueeze(-1) * b.unsqueeze(-2)


def _unit(x, dimension):
    """One-hot row ``(D,)`` selecting input feature ``dimension``."""
    unit = torch.zeros(x.shape[-1], dtype=x.dtype, device=x.device)
    unit[dimension] = 1.0
    return unit


def _kernel_parameters(kernel):
    if isinstance(kernel, Kernel):
        return kernel.parameters
    return tuple(getattr(kernel, "parameters", ())) if callable(kernel) else ()


def _shared_inputs(x1, x2, what):
    if x1.shape[0] != 1 or x2.shape[0] != 1:
        raise NotImplementedError(f"A plain callable inside a composite kernel cannot {what} batched inputs.")
    return x1[0], x2[0]


def _batch_evaluate_kernel(kernel, x1, x2, parameter_values):
    if isinstance(kernel, Kernel):
        return kernel.batch_evaluate(x1, x2, parameter_values)
    if callable(kernel):
        a, b = _shared_inputs(x1, x2, "evaluate")
        return torch.as_tensor(kernel(a, b)).unsqueeze(0)
    return torch.as_tensor(kernel, dtype=x1.dtype, device=x1.device).reshape(1, 1, 1)


def _batch_kernel_derivatives(kernel, x1, x2, parameter_values):
    if isinstance(kernel, Kernel):
        return kernel.batch_derivatives(x1, x2, parameter_values)
    return {}


def _batch_evaluate_and_derivatives_kernel(kernel, x1, x2, parameter_values):
    if isinstance(kernel, Kernel):
        return kernel.batch_evaluate_and_derivatives(x1, x2, parameter_values)
    return _batch_evaluate_kernel(kernel, x1, x2, parameter_values), {}


def _batch_kernel_diag(kernel, x, parameter_values, chunk_size=256):
    """``(B, N)`` diagonal of a part of a composite kernel (a kernel, a plain callable or a number)."""
    if isinstance(kernel, Kernel):
        return kernel.batch_diag(x, parameter_values, chunk_size=chunk_size)
    if callable(kernel):
        a, _ = _shared_inputs(x, x, "evaluate")
        return torch.diagonal(torch.as_tensor(kernel(a, a))).unsqueeze(0)
    return torch.as_tensor(kernel, dtype=x.dtype, device=x.device).reshape(1, 1)


def _batch_kernel_diag_input_vjp(kernel, x, cotangent, parameter_values, chunk_size=256):
    if isinstance(kernel, Kernel):
        return kernel.batch_diag_input_vjp(x, cotangent, parameter_values, chunk_size=chunk_size)
    if callable(kernel):
        raise NotImplementedError("Input gradients are not available for plain callables inside a composite kernel.")
    return _zero_input_vjp(x, cotangent)


def _batch_kernel_input_vjp(kernel, x1, x2, cotangent, parameter_values):
    if isinstance(kernel, Kernel):
        return kernel.batch_input_vjp(x1, x2, cotangent, parameter_values)
    if callable(kernel):
        raise NotImplementedError("Input gradients are not available for plain callables inside a composite kernel.")
    return torch.zeros((_batch_size(x1, cotangent), *x1.shape[1:]), dtype=x1.dtype, device=x1.device)


def _normalize_active_dims(active_dims):
    """Validate and normalize ``active_dims`` (``None``, ``int``, ``slice``, or sequence of ints)."""
    if active_dims is None:
        return None
    if isinstance(active_dims, slice):
        return active_dims
    if isinstance(active_dims, bool):
        raise TypeError("active_dims cannot be a bool.")
    if isinstance(active_dims, int):
        return (active_dims,)
    if isinstance(active_dims, torch.Tensor):
        if active_dims.ndim != 1 or active_dims.is_floating_point() or active_dims.dtype == torch.bool:
            raise TypeError("Tensor active_dims must be a 1-D integer tensor.")
        dims = tuple(int(d) for d in active_dims.tolist())
    else:
        try:
            dims = tuple(active_dims)
        except TypeError:
            raise TypeError(
                f"active_dims must be None, an int, a slice, or a sequence of ints; got {type(active_dims).__name__}."
            ) from None
        for d in dims:
            if isinstance(d, bool) or not isinstance(d, int):
                raise TypeError("active_dims entries must be integers.")
    if len(dims) == 0:
        raise ValueError("active_dims must contain at least one dimension.")
    return dims


def _select_active_dims(x, active_dims):
    """Select active feature columns from ``x`` ``(B, N, D)``."""
    if active_dims is None:
        return x
    n_features = x.shape[-1]
    if isinstance(active_dims, slice):
        selected = x[..., active_dims]
        if selected.shape[-1] == 0:
            raise ValueError(f"active_dims slice {active_dims} selects no features for {n_features} input features.")
        return selected
    for d in active_dims:
        if not -n_features <= d < n_features:
            raise ValueError(f"active_dims index {d} is out of range for {n_features} input features.")
    return x[..., list(active_dims)]


def _scatter_active_dims(vjp_sub, x, active_dims):
    """Embed a sub-space VJP ``(B, N, D_sub)`` back into ``(B, N, D)`` when ``active_dims`` is set."""
    if active_dims is None:
        return vjp_sub
    out = torch.zeros((*vjp_sub.shape[:-1], x.shape[-1]), dtype=vjp_sub.dtype, device=vjp_sub.device)
    if isinstance(active_dims, slice):
        out[..., active_dims] = vjp_sub
    else:
        n_features = x.shape[-1]
        index = torch.tensor([d % n_features for d in active_dims], dtype=torch.long, device=vjp_sub.device)
        out.index_add_(-1, index, vjp_sub)
    return out


class Polynomial(Kernel):
    r"""Polynomial covariance kernel.

    .. math::

        k(\mathbf{x}_1, \mathbf{x}_2) = v \left(\mathbf{x}_1^\top \mathbf{x}_2 + c\right)^d

    Parameters
    ----------
    degree : int, default 2
        Polynomial degree :math:`d \ge 1`.
    variance : float or torch.Tensor or Parameter, default 1.0
        Output variance scaling factor :math:`v > 0`.
    offset : float or torch.Tensor or Parameter, default 1.0
        Scalar bias/offset :math:`c \ge 0`.
    active_dims : int, slice, or sequence of int, optional
        Subset of input feature indices to operate on. If ``None``, uses all features.
    """

    def __init__(self, degree=2, variance=1.0, offset=1.0, active_dims=None):
        if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
            raise ValueError(f"Polynomial degree must be an integer >= 1; got {degree!r}.")
        super().__init__(variance, offset)
        self.degree = degree
        self.variance = variance
        self.offset = offset
        self.active_dims = _normalize_active_dims(active_dims)

    def _geometry(self, x1, x2, parameter_values):
        x1_sub = _select_active_dims(x1, self.active_dims)
        x2_sub = _select_active_dims(x2, self.active_dims)
        variance = _bscalar(self.variance, parameter_values, x1_sub, "variance", "Polynomial")
        offset = _bscalar(self.offset, parameter_values, x1_sub, "offset", "Polynomial")
        inner = x1_sub @ x2_sub.transpose(-2, -1) + offset.reshape(-1, 1, 1)
        return variance, offset, x1_sub, x2_sub, inner

    def _power_minus_one(self, value):
        return torch.ones_like(value) if self.degree == 1 else value.pow(self.degree - 1)

    def batch_evaluate(self, x1, x2, parameter_values):
        variance, _, _, _, inner = self._geometry(x1, x2, parameter_values)
        return variance.reshape(-1, 1, 1) * inner.pow(self.degree)

    def batch_derivatives(self, x1, x2, parameter_values):
        variance, _, _, _, inner = self._geometry(x1, x2, parameter_values)
        derivatives = {}
        if _is_named(self.variance):
            _accumulate_derivative(derivatives, self.variance.name, _scalar_derivative(inner.pow(self.degree)))
        if _is_named(self.offset):
            offset_deriv = variance.reshape(-1, 1, 1) * self.degree * self._power_minus_one(inner)
            _accumulate_derivative(derivatives, self.offset.name, _scalar_derivative(offset_deriv))
        return derivatives

    def batch_diag(self, x, parameter_values, chunk_size=256):
        x_sub = _select_active_dims(x, self.active_dims)
        variance = _bscalar(self.variance, parameter_values, x_sub, "variance", "Polynomial")
        offset = _bscalar(self.offset, parameter_values, x_sub, "offset", "Polynomial")
        diag_inner = x_sub.square().sum(dim=-1) + offset.reshape(-1, 1)
        return variance.reshape(-1, 1) * diag_inner.pow(self.degree)

    def batch_diag_derivatives(self, x, parameter_values, chunk_size=256):
        x_sub = _select_active_dims(x, self.active_dims)
        variance = _bscalar(self.variance, parameter_values, x_sub, "variance", "Polynomial")
        offset = _bscalar(self.offset, parameter_values, x_sub, "offset", "Polynomial")
        diag_inner = x_sub.square().sum(dim=-1) + offset.reshape(-1, 1)
        derivatives = {}
        if _is_named(self.variance):
            _accumulate_derivative(derivatives, self.variance.name, diag_inner.pow(self.degree).unsqueeze(1))
        if _is_named(self.offset):
            offset_deriv = variance.reshape(-1, 1) * self.degree * self._power_minus_one(diag_inner)
            _accumulate_derivative(derivatives, self.offset.name, offset_deriv.unsqueeze(1))
        return derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        variance, _, _, x2_sub, inner = self._geometry(x1, x2, parameter_values)
        weights = variance.reshape(-1, 1, 1) * self.degree * cotangent * self._power_minus_one(inner)
        return _scatter_active_dims(weights @ x2_sub, x1, self.active_dims)

    def batch_diag_input_vjp(self, x, cotangent, parameter_values, chunk_size=256):
        x_sub = _select_active_dims(x, self.active_dims)
        variance = _bscalar(self.variance, parameter_values, x_sub, "variance", "Polynomial")
        offset = _bscalar(self.offset, parameter_values, x_sub, "offset", "Polynomial")
        diag_inner = x_sub.square().sum(dim=-1) + offset.reshape(-1, 1)
        scale = 2.0 * variance.reshape(-1, 1) * self.degree * cotangent * self._power_minus_one(diag_inner)
        return _scatter_active_dims(scale.unsqueeze(-1) * x_sub, x, self.active_dims)


class Cosine(_StationaryDiagonal, Kernel):
    r"""Cosine stationary covariance kernel.

    .. math::

        k(\mathbf{x}_1, \mathbf{x}_2) = v \prod_{d} \cos\left(\frac{x_{1d} - x_{2d}}{l_d}\right)

    In 1-D this equals :math:`v \cos(|x_1 - x_2| / l)`; taking the product over
    active features preserves positive semidefiniteness in all dimensions
    :math:`D \ge 1` while supporting scalar and ARD lengthscales.

    Parameters
    ----------
    lengthscale : float or torch.Tensor or Parameter, default 1.0
        Lengthscale parameter :math:`l > 0`, scalar or ARD vector of shape ``(D_active,)``.
    variance : float or torch.Tensor or Parameter, default 1.0
        Output variance :math:`v > 0`.
    active_dims : int, slice, or sequence of int, optional
        Subset of input feature indices to operate on. If ``None``, uses all features.
    """

    def __init__(self, lengthscale=1.0, variance=1.0, active_dims=None):
        super().__init__(lengthscale, variance)
        self.lengthscale = lengthscale
        self.variance = variance
        self.active_dims = _normalize_active_dims(active_dims)

    def _geometry(self, x1, x2, parameter_values):
        x1_sub = _select_active_dims(x1, self.active_dims)
        x2_sub = _select_active_dims(x2, self.active_dims)
        value, lengthscale = _blengthscale(self.lengthscale, parameter_values, x1_sub, "Cosine")
        variance = _bscalar(self.variance, parameter_values, x1_sub, "variance", "Cosine")
        tau = _differences(x1_sub, x2_sub)
        l_view = _view(lengthscale, 4)
        phase = tau / l_view
        cosines = torch.cos(phase)
        product = cosines.prod(dim=-1)
        covariance = variance.reshape(-1, 1, 1) * product
        return value, lengthscale, l_view, variance, phase, cosines, product, covariance

    def batch_evaluate(self, x1, x2, parameter_values):
        return self._geometry(x1, x2, parameter_values)[-1]

    def batch_derivatives(self, x1, x2, parameter_values):
        value, _, l_view, variance, phase, cosines, product, _ = self._geometry(x1, x2, parameter_values)
        derivatives = {}
        if _is_named(self.lengthscale):
            per_feature = variance.reshape(-1, 1, 1, 1) * _prod_except(cosines) * torch.sin(phase) * (phase / l_view)
            _accumulate_derivative(derivatives, self.lengthscale.name, _lengthscale_derivative(value, per_feature))
        if _is_named(self.variance):
            _accumulate_derivative(derivatives, self.variance.name, _scalar_derivative(product))
        return derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        _, _, l_view, variance, phase, cosines, _, _ = self._geometry(x1, x2, parameter_values)
        per_feature = -variance.reshape(-1, 1, 1, 1) * _prod_except(cosines) * torch.sin(phase) / l_view
        vjp_sub = (cotangent.unsqueeze(-1) * per_feature).sum(dim=-2)
        return _scatter_active_dims(vjp_sub, x1, self.active_dims)


class ArcCosine(Kernel):
    r"""Arc-cosine neural network covariance kernel (Cho & Saul, 2009).

    With augmented weighted inner products
    :math:`u(\mathbf{x}_1, \mathbf{x}_2) = \sum_d w_d x_{1d} x_{2d} + \sigma_b^2`
    and angle
    :math:`\theta = \arccos\!\left(\frac{u(\mathbf{x}_1, \mathbf{x}_2)}{\sqrt{u(\mathbf{x}_1, \mathbf{x}_1) u(\mathbf{x}_2, \mathbf{x}_2)}}\right) \in [0, \pi]`:

    .. math::

        k_n(\mathbf{x}_1, \mathbf{x}_2) = \frac{v}{\pi} \left(u(\mathbf{x}_1, \mathbf{x}_1)\, u(\mathbf{x}_2, \mathbf{x}_2)\right)^{n/2} J_n(\theta)

    for order :math:`n \in \{0, 1, 2\}`:

    * :math:`J_0(\theta) = \pi - \theta` (step activation),
    * :math:`J_1(\theta) = \sin\theta + (\pi - \theta)\cos\theta` (ReLU activation),
    * :math:`J_2(\theta) = 3\sin\theta\cos\theta + (\pi - \theta)(1 + 2\cos^2\theta)` (squared-ReLU activation).

    Parameters
    ----------
    order : {0, 1, 2}, default 0
        Order :math:`n` of the arc-cosine kernel.
    variance : float or torch.Tensor or Parameter, default 1.0
        Output variance :math:`v > 0`.
    weight_variance : float or torch.Tensor or Parameter, default 1.0
        Input weight variance :math:`w > 0`, scalar or ARD vector of shape ``(D_active,)``.
    bias_variance : float or torch.Tensor or Parameter, default 1.0
        Scalar bias variance :math:`\sigma_b^2 \ge 0`.
    active_dims : int, slice, or sequence of int, optional
        Subset of input feature indices to operate on. If ``None``, uses all features.
    """

    def __init__(self, order=0, variance=1.0, weight_variance=1.0, bias_variance=1.0, active_dims=None):
        if isinstance(order, bool) or not isinstance(order, int) or order not in (0, 1, 2):
            raise ValueError(f"ArcCosine order must be 0, 1, or 2; got {order!r}.")
        super().__init__(variance, weight_variance, bias_variance)
        self.order = order
        self.variance = variance
        self.weight_variance = weight_variance
        self.bias_variance = bias_variance
        self.active_dims = _normalize_active_dims(active_dims)

    def _weight_variance(self, parameter_values, x_sub):
        value = _bparam(self.weight_variance, parameter_values, x_sub)
        flat = value.reshape(value.shape[0], -1)
        if flat.shape[1] not in (1, x_sub.shape[-1]):
            raise ValueError(
                f"ArcCosine weight_variance must be scalar or have one value per feature; "
                f"got {flat.shape[1]} values for {x_sub.shape[-1]} features."
            )
        return value, flat

    def _geometry(self, x1, x2, parameter_values):
        x1_sub = _select_active_dims(x1, self.active_dims)
        x2_sub = _select_active_dims(x2, self.active_dims)
        variance = _bscalar(self.variance, parameter_values, x1_sub, "variance", "ArcCosine")
        w_value, w_flat = self._weight_variance(parameter_values, x1_sub)
        bias_var = _bscalar(self.bias_variance, parameter_values, x1_sub, "bias_variance", "ArcCosine")
        w_view = w_flat.unsqueeze(-2)
        b_view = bias_var.reshape(-1, 1, 1)
        u11 = (x1_sub.square() * w_view).sum(dim=-1, keepdim=True) + b_view  # (B, N, 1)
        u22 = (x2_sub.square() * w_view).sum(dim=-1).unsqueeze(-2) + b_view  # (B, 1, M)
        u12 = (x1_sub * w_view) @ x2_sub.transpose(-2, -1) + b_view  # (B, N, M)
        prod = u11 * u22
        norm_prod = torch.sqrt(prod.clamp_min(0.0))
        positive_norm = norm_prod > 0
        safe_norm = torch.where(positive_norm, norm_prod, torch.ones_like(norm_prod))
        cos_theta = torch.where(positive_norm, u12 / safe_norm, torch.ones_like(u12)).clamp(-1.0, 1.0)
        theta = torch.acos(cos_theta)
        sin_theta = torch.sin(theta)
        pi_minus_theta = math.pi - theta
        if self.order == 0:
            j = pi_minus_theta
            both_zero = (u11 <= 0) & (u22 <= 0)
            unit_cov = torch.where(
                positive_norm,
                j / math.pi,
                torch.where(both_zero, torch.ones_like(j), torch.zeros_like(j)),
            )
        elif self.order == 1:
            j = sin_theta + pi_minus_theta * cos_theta
            unit_cov = norm_prod * (j / math.pi)
        else:
            j = 3.0 * sin_theta * cos_theta + pi_minus_theta * (1.0 + 2.0 * cos_theta.square())
            unit_cov = prod * (j / math.pi)
        return {
            "x1_sub": x1_sub, "x2_sub": x2_sub, "variance": variance, "w_value": w_value, "w_flat": w_flat,
            "bias_var": bias_var, "u11": u11, "u22": u22, "norm_prod": norm_prod, "safe_norm": safe_norm,
            "positive_norm": positive_norm, "cos_theta": cos_theta, "sin_theta": sin_theta,
            "theta": theta, "pi_minus_theta": pi_minus_theta, "unit_cov": unit_cov,
        }

    def _partials(self, parts):
        """Return ``(∂k/∂u11, ∂k/∂u22, ∂k/∂u12)`` stably without ``0/0`` at ``θ = 0`` or ``π``."""
        v_pi = parts["variance"].reshape(-1, 1, 1) / math.pi
        u11, u22 = parts["u11"], parts["u22"]
        cos_theta, sin_theta, pi_minus_theta = parts["cos_theta"], parts["sin_theta"], parts["pi_minus_theta"]
        if self.order == 0:
            positive_sin = sin_theta > 0
            safe_sin = torch.where(positive_sin, sin_theta, torch.ones_like(sin_theta))
            inv_sin = torch.where(positive_sin, 1.0 / safe_sin, torch.zeros_like(sin_theta))
            safe_u11 = torch.where(u11 > 0, u11, torch.ones_like(u11))
            safe_u22 = torch.where(u22 > 0, u22, torch.ones_like(u22))
            a11 = torch.where((u11 > 0) & positive_sin, -0.5 * v_pi * cos_theta * inv_sin / safe_u11, torch.zeros_like(cos_theta))
            a22 = torch.where((u22 > 0) & positive_sin, -0.5 * v_pi * cos_theta * inv_sin / safe_u22, torch.zeros_like(cos_theta))
            a12 = torch.where(parts["positive_norm"] & positive_sin, v_pi * inv_sin / parts["safe_norm"], torch.zeros_like(cos_theta))
            return a11, a22, a12
        if self.order == 1:
            safe_u11 = torch.where(u11 > 0, u11, torch.ones_like(u11))
            safe_u22 = torch.where(u22 > 0, u22, torch.ones_like(u22))
            a11 = torch.where(u11 > 0, 0.5 * v_pi * torch.sqrt((u22 / safe_u11).clamp_min(0.0)) * sin_theta, torch.zeros_like(cos_theta))
            a22 = torch.where(u22 > 0, 0.5 * v_pi * torch.sqrt((u11 / safe_u22).clamp_min(0.0)) * sin_theta, torch.zeros_like(cos_theta))
            a12 = v_pi * pi_minus_theta
            return a11, a22, a12
        a11 = v_pi * u22 * (sin_theta * cos_theta + pi_minus_theta)
        a22 = v_pi * u11 * (sin_theta * cos_theta + pi_minus_theta)
        a12 = 4.0 * v_pi * parts["norm_prod"] * (sin_theta + pi_minus_theta * cos_theta)
        return a11, a22, a12

    def batch_evaluate(self, x1, x2, parameter_values):
        parts = self._geometry(x1, x2, parameter_values)
        return parts["variance"].reshape(-1, 1, 1) * parts["unit_cov"]

    def batch_derivatives(self, x1, x2, parameter_values):
        parts = self._geometry(x1, x2, parameter_values)
        derivatives = {}
        if _is_named(self.variance):
            _accumulate_derivative(derivatives, self.variance.name, _scalar_derivative(parts["unit_cov"]))
        if _is_named(self.weight_variance) or _is_named(self.bias_variance):
            a11, a22, a12 = self._partials(parts)
            if _is_named(self.bias_variance):
                _accumulate_derivative(derivatives, self.bias_variance.name, _scalar_derivative(a11 + a22 + a12))
            if _is_named(self.weight_variance):
                x1_sub = parts["x1_sub"].unsqueeze(-2)  # (B, N, 1, D)
                x2_sub = parts["x2_sub"].unsqueeze(-3)  # (B, 1, M, D)
                per_feature = a11.unsqueeze(-1) * x1_sub.square() + a22.unsqueeze(-1) * x2_sub.square() + a12.unsqueeze(-1) * (x1_sub * x2_sub)
                _accumulate_derivative(derivatives, self.weight_variance.name, _lengthscale_derivative(parts["w_value"], per_feature))
        return derivatives

    def _diag_geometry(self, x, parameter_values):
        x_sub = _select_active_dims(x, self.active_dims)
        variance = _bscalar(self.variance, parameter_values, x_sub, "variance", "ArcCosine")
        w_value, w_flat = self._weight_variance(parameter_values, x_sub)
        bias_var = _bscalar(self.bias_variance, parameter_values, x_sub, "bias_variance", "ArcCosine")
        u = (x_sub.square() * w_flat.unsqueeze(-2)).sum(dim=-1) + bias_var.reshape(-1, 1)
        return x_sub, variance, w_value, w_flat, u

    def batch_diag(self, x, parameter_values, chunk_size=256):
        _, variance, _, _, u = self._diag_geometry(x, parameter_values)
        v = variance.reshape(-1, 1)
        if self.order == 0:
            return v.expand(max(v.shape[0], u.shape[0]), x.shape[1])
        if self.order == 1:
            return v * u
        return 3.0 * v * u.square()

    def batch_diag_derivatives(self, x, parameter_values, chunk_size=256):
        x_sub, variance, w_value, _, u = self._diag_geometry(x, parameter_values)
        v = variance.reshape(-1, 1)
        derivatives = {}
        if _is_named(self.variance):
            if self.order == 0:
                unit = torch.ones((1, x.shape[1]), dtype=x.dtype, device=x.device)
            elif self.order == 1:
                unit = u
            else:
                unit = 3.0 * u.square()
            _accumulate_derivative(derivatives, self.variance.name, unit.unsqueeze(1))
        if _is_named(self.bias_variance):
            if self.order == 0:
                du = torch.zeros((1, x.shape[1]), dtype=x.dtype, device=x.device)
            elif self.order == 1:
                du = v.expand(v.shape[0], x.shape[1])
            else:
                du = 6.0 * v * u
            _accumulate_derivative(derivatives, self.bias_variance.name, du.unsqueeze(1))
        if _is_named(self.weight_variance):
            if self.order == 0:
                scale = torch.zeros_like(u)
            elif self.order == 1:
                scale = v
            else:
                scale = 6.0 * v * u
            per_feature = scale.unsqueeze(-1) * x_sub.square()  # (B, N, D_sub)
            if w_value[0].numel() == 1:
                deriv = per_feature.sum(dim=-1).unsqueeze(1)
            else:
                deriv = per_feature.movedim(-1, 1).reshape(per_feature.shape[0], *w_value.shape[1:], per_feature.shape[1])
            _accumulate_derivative(derivatives, self.weight_variance.name, deriv)
        return derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        parts = self._geometry(x1, x2, parameter_values)
        a11, _, a12 = self._partials(parts)
        x1_sub, x2_sub, w_flat = parts["x1_sub"], parts["x2_sub"], parts["w_flat"]
        term1 = 2.0 * (cotangent * a11).sum(dim=-1, keepdim=True) * x1_sub
        term2 = (cotangent * a12) @ x2_sub
        vjp_sub = w_flat.unsqueeze(-2) * (term1 + term2)
        return _scatter_active_dims(vjp_sub, x1, self.active_dims)

    def batch_diag_input_vjp(self, x, cotangent, parameter_values, chunk_size=256):
        if self.order == 0:
            return _zero_input_vjp(x, cotangent)
        x_sub, variance, _, w_flat, u = self._diag_geometry(x, parameter_values)
        v = variance.reshape(-1, 1)
        factor = 2.0 * v if self.order == 1 else 12.0 * v * u
        vjp_sub = (cotangent * factor).unsqueeze(-1) * w_flat.unsqueeze(-2) * x_sub
        return _scatter_active_dims(vjp_sub, x, self.active_dims)


