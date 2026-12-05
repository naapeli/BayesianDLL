"""Input-warping transforms and warped covariance kernels."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from .._data import Data
from ._kernels import (
    Kernel,
    _accumulate_derivative,
    _batch_size,
    _bparam,
    _is_named,
    _lengthscale_derivative,
    _normalize_active_dims,
    _scatter_active_dims,
    _select_active_dims,
    _unique_named,
)


class InputWarp(ABC):
    r"""Base class for learnable monotonic input-warping transformations :math:`\mathbf{w}(\mathbf{x})`.

    Subclasses transform inputs ``x`` of shape ``(B, N, D)`` to warped inputs of
    shape ``(B', N, D)`` and expose hand-derived derivatives with respect to
    their parameters and inputs.
    """

    def __init__(self, *parameters):
        self._parameters = _unique_named(parameters)

    @property
    def parameters(self):
        """The named model nodes among the warp's parameters (each once)."""
        return self._parameters

    def _single_values(self, parameter_values):
        from ._kernels import _parameter_value

        values = {}
        for parameter in self.parameters:
            values[parameter.name] = torch.as_tensor(_parameter_value(parameter, parameter_values)).unsqueeze(0)
        return values

    def transform(self, x, parameter_values=None):
        """Transform unbatched inputs ``(N, D)`` or ``(N,)``."""
        from ._kernels import _batch_inputs

        return self.batch_transform(_batch_inputs(x), self._single_values(parameter_values))[0]

    def __call__(self, x, parameter_values=None):
        return self.transform(x, parameter_values=parameter_values)

    def _bind_inputs(self, inputs):
        """Optional hook called by ``ExactGP(..., warp=...)`` to infer input-dependent defaults."""

    @abstractmethod
    def batch_transform(self, x, parameter_values):
        """Return warped inputs ``(B, N, D)`` for batched inputs ``(B, N, D)``."""

    @abstractmethod
    def batch_transform_input_vjp(self, x, cotangent, parameter_values):
        """Return ``∂⟨G, w(x)⟩ / ∂x`` of shape ``(B, N, D)`` for cotangent ``G`` ``(B, N, D)``."""

    @abstractmethod
    def batch_transform_param_vjp(self, x, cotangent, parameter_values):
        """Return ``{name: (B, *P)}`` for ``∂⟨G, w(x)⟩ / ∂θ`` with cotangent ``G`` ``(B, N, D)``."""

    @abstractmethod
    def batch_transform_matrix_param_derivatives(self, jac_w, x, parameter_values):
        """Contract a matrix-valued Jacobian ``jac_w`` ``(B, N, M, D)`` with ``∂w/∂θ`` -> ``{name: (B, *P, N, M)}``."""


class KumaraswamyWarp(InputWarp):
    r"""Kumaraswamy CDF monotonic input warping (Snoek et al., 2014).

    Inputs are linearly normalized from ``[low, high]`` into ``[eps, 1 - eps]``
    and warped feature-wise via the Kumaraswamy cumulative distribution function:

    .. math::

        u_d = \mathrm{clip}\!\left(\frac{x_d - \mathrm{low}_d}{\mathrm{high}_d - \mathrm{low}_d},\, \varepsilon,\, 1 - \varepsilon\right), \qquad
        w_d(x_d) = 1 - \left(1 - u_d^{a_d}\right)^{b_d}

    with positive concentration parameters :math:`a_d > 0` and :math:`b_d > 0`.
    When :math:`a_d = b_d = 1`, :math:`w_d(x_d) = u_d` is linear.

    Parameters
    ----------
    a : float or torch.Tensor or Parameter, default 1.0
        First concentration parameter :math:`a > 0`, scalar or shape ``(D_active,)``.
    b : float or torch.Tensor or Parameter, default 1.0
        Second concentration parameter :math:`b > 0`, scalar or shape ``(D_active,)``.
    bounds : tuple of (low, high), optional
        Normalization bounds ``(low, high)`` mapping ``[low, high] -> [0, 1]``.
        Each bound may be a scalar or shape ``(D_active,)``. When ``None``,
        defaults to ``(0.0, 1.0)`` standalone or is inferred from ``inputs`` when
        passed as ``ExactGP(..., warp=...)``.
    active_dims : int, slice, or sequence of int, optional
        Subset of input features to warp. Non-active features pass through unchanged.
    eps : float, default 1e-6
        Boundary clipping margin inside ``(0, 0.5)`` preventing singularities at 0 and 1.
    """

    def __init__(self, a=1.0, b=1.0, bounds=None, active_dims=None, eps=1e-6):
        if not 0.0 < float(eps) < 0.5:
            raise ValueError(f"KumaraswamyWarp eps must be in (0, 0.5); got {eps!r}.")
        if bounds is not None and (not isinstance(bounds, (tuple, list)) or len(bounds) != 2):
            raise ValueError("KumaraswamyWarp bounds must be a (low, high) pair.")
        super().__init__(a, b)
        self.a = a
        self.b = b
        self.bounds = bounds
        self.active_dims = _normalize_active_dims(active_dims)
        self.eps = float(eps)

    def _bind_inputs(self, inputs):
        if self.bounds is None:
            self.bounds = _infer_bounds(inputs, active_dims=self.active_dims)

    def _concentration(self, parameter, parameter_values, x_sub, label):
        value = _bparam(parameter, parameter_values, x_sub)
        flat = value.reshape(value.shape[0], -1)
        if flat.shape[1] not in (1, x_sub.shape[-1]):
            raise ValueError(
                f"KumaraswamyWarp {label} must be scalar or have one value per active feature; "
                f"got {flat.shape[1]} values for {x_sub.shape[-1]} features."
            )
        return value, flat

    def _bounds_for(self, x_sub):
        low_raw, high_raw = (0.0, 1.0) if self.bounds is None else self.bounds
        low = torch.as_tensor(low_raw, dtype=x_sub.dtype, device=x_sub.device).reshape(1, 1, -1)
        high = torch.as_tensor(high_raw, dtype=x_sub.dtype, device=x_sub.device).reshape(1, 1, -1)
        d_sub = x_sub.shape[-1]
        if low.shape[-1] not in (1, d_sub) or high.shape[-1] not in (1, d_sub):
            raise ValueError(
                f"KumaraswamyWarp bounds must be scalar or have {d_sub} feature values; "
                f"got {low.shape[-1]} and {high.shape[-1]}."
            )
        span = high - low
        if not bool((span > 0).all()):
            raise ValueError("KumaraswamyWarp bounds must satisfy high > low for every feature.")
        return low, span

    def _state(self, x, parameter_values):
        x_sub = _select_active_dims(x, self.active_dims)
        a_val, a_flat = self._concentration(self.a, parameter_values, x_sub, "a")
        b_val, b_flat = self._concentration(self.b, parameter_values, x_sub, "b")
        low, span = self._bounds_for(x_sub)
        u_raw = (x_sub - low) / span
        in_bounds = (u_raw >= self.eps) & (u_raw <= 1.0 - self.eps)
        u = u_raw.clamp(self.eps, 1.0 - self.eps)
        a_view = a_flat.unsqueeze(-2)
        b_view = b_flat.unsqueeze(-2)
        log_u = torch.log(u)
        u_pow_a = torch.exp(a_view * log_u)
        q = (1.0 - u_pow_a).clamp_min(self.eps)
        log_q = torch.log(q)
        q_pow_b = torch.exp(b_view * log_q)
        w_sub = 1.0 - q_pow_b
        return {
            "x_sub": x_sub, "a_val": a_val, "a_view": a_view, "b_val": b_val, "b_view": b_view,
            "span": span, "in_bounds": in_bounds, "u": u, "log_u": log_u,
            "u_pow_a": u_pow_a, "q": q, "log_q": log_q, "q_pow_b": q_pow_b, "w_sub": w_sub,
        }

    def _embed_warped(self, x, w_sub):
        if self.active_dims is None:
            return w_sub
        size = _batch_size(x, w_sub)
        out = x.expand(size, *x.shape[1:]).clone()
        out[..., self._slice_or_list(x.shape[-1])] = w_sub.expand(size, *w_sub.shape[1:])
        return out

    def _slice_or_list(self, n_features):
        if isinstance(self.active_dims, slice):
            return self.active_dims
        return [d % n_features for d in self.active_dims]

    def _active_sub(self, tensor):
        if self.active_dims is None:
            return tensor
        if isinstance(self.active_dims, slice):
            return tensor[..., self.active_dims]
        return tensor[..., self._slice_or_list(tensor.shape[-1])]

    def batch_transform(self, x, parameter_values):
        state = self._state(x, parameter_values)
        return self._embed_warped(x, state["w_sub"])

    def batch_transform_input_vjp(self, x, cotangent, parameter_values):
        state = self._state(x, parameter_values)
        cot_sub = self._active_sub(cotangent)
        # dw/du = a * b * u^(a - 1) * q^(b - 1)
        u_pow_am1 = torch.exp((state["a_view"] - 1.0) * state["log_u"])
        q_pow_bm1 = torch.exp((state["b_view"] - 1.0) * state["log_q"])
        dw_dx = torch.where(
            state["in_bounds"],
            state["a_view"] * state["b_view"] * u_pow_am1 * q_pow_bm1 / state["span"],
            torch.zeros_like(state["u"]),
        )
        vjp_sub = cot_sub * dw_dx
        if self.active_dims is None:
            return vjp_sub
        size = _batch_size(x, cotangent, vjp_sub)
        out = cotangent.expand(size, *cotangent.shape[1:]).clone()
        out[..., self._slice_or_list(x.shape[-1])] = vjp_sub.expand(size, *vjp_sub.shape[1:])
        return out

    def _param_derivs_sub(self, state):
        result = []
        if _is_named(self.a):
            q_pow_bm1 = torch.exp((state["b_view"] - 1.0) * state["log_q"])
            dw_da = state["b_view"] * q_pow_bm1 * state["u_pow_a"] * state["log_u"]
            result.append((self.a, state["a_val"], dw_da))
        if _is_named(self.b):
            dw_db = -state["q_pow_b"] * state["log_q"]
            result.append((self.b, state["b_val"], dw_db))
        return result

    def batch_transform_param_vjp(self, x, cotangent, parameter_values):
        state = self._state(x, parameter_values)
        cot_sub = self._active_sub(cotangent)
        grads = {}
        for param, val, dw_dp in self._param_derivs_sub(state):
            per_feature = (cot_sub * dw_dp).sum(dim=-2)  # (B, D_active)
            if val[0].numel() == 1:
                grad = per_feature.sum(dim=-1, keepdim=True)
            else:
                grad = per_feature.reshape(per_feature.shape[0], *val.shape[1:])
            _accumulate_derivative(grads, param.name, grad)
        return grads

    def batch_transform_matrix_param_derivatives(self, jac_w, x, parameter_values):
        """Contract ``jac_w`` ``(B, N, M, D)`` (or ``(B, N, D)`` when ``is_diag``) with ``dw/dtheta``."""
        state = self._state(x, parameter_values)
        jac_sub = self._active_sub(jac_w)
        derivatives = {}
        for param, val, dw_dp in self._param_derivs_sub(state):
            if jac_sub.ndim == 4:
                # jac_sub: (B, N, M, D_active), dw_dp: (B, N, D_active) -> broadcast over M
                per_feature = jac_sub * dw_dp.unsqueeze(-2)
                deriv = _lengthscale_derivative(val, per_feature)
            else:
                # Diagonal: jac_sub (B, N, D_active), dw_dp (B, N, D_active)
                per_feature = jac_sub * dw_dp
                if val[0].numel() == 1:
                    deriv = per_feature.sum(dim=-1).unsqueeze(1)
                else:
                    deriv = per_feature.movedim(-1, 1).reshape(per_feature.shape[0], *val.shape[1:], per_feature.shape[1])
            _accumulate_derivative(derivatives, param.name, deriv)
        return derivatives


def _tanh_reduce(raw, val):
    """Reduce ``raw`` of shape ``(B, M, D, *trailing)`` onto parameter shape ``(B, *P, *trailing)``."""
    trailing = raw.shape[3:]
    p_shape = val.shape[1:]
    if len(p_shape) == 1 and p_shape[0] == 1:
        reduced = raw.sum(dim=(1, 2))
        return reduced.reshape(raw.shape[0], 1, *trailing)
    if len(p_shape) == 1:
        reduced = raw.sum(dim=2)
        return reduced.reshape(raw.shape[0], *p_shape, *trailing)
    reduced = raw
    if p_shape[0] == 1 and reduced.shape[1] != 1:
        reduced = reduced.sum(dim=1, keepdim=True)
    if p_shape[1] == 1 and reduced.shape[2] != 1:
        reduced = reduced.sum(dim=2, keepdim=True)
    return reduced.reshape(raw.shape[0], *p_shape, *trailing)


class TanhWarp(InputWarp):
    r"""Monotonic sum-of-tanh input warp (Snelson et al., 2004).

    Applies a smooth, unbounded, strictly increasing warp feature-wise:

    .. math::

        w_d(x_d) = x_d + \sum_{k=1}^{M} a_{k,d} \tanh\!\bigl(b_{k,d}(x_d - c_{k,d})\bigr),
        \qquad a_{k,d} \ge 0,\; b_{k,d} > 0.

    Each term stretches the input space around its center :math:`c_{k,d}` with
    width :math:`1 / b_{k,d}` and strength :math:`a_{k,d}`. Unlike
    :class:`KumaraswamyWarp`, inputs need not lie in a fixed interval and
    multiple interior transitions can be warped simultaneously.

    Parameters
    ----------
    amplitude : float or torch.Tensor or Parameter, default 1.0
        Non-negative term amplitudes :math:`a`, of shape ``()``, ``(M,)``
        (shared across active features), or ``(M, D_active)``.
    slope : float or torch.Tensor or Parameter, default 1.0
        Positive term slopes :math:`b`, broadcastable with ``amplitude``.
    center : float or torch.Tensor or Parameter, default 0.0
        Term centers :math:`c`, broadcastable with ``amplitude``.
    active_dims : int, slice, or sequence of int, optional
        Subset of input features to warp. Non-active features pass through unchanged.
    """

    def __init__(self, amplitude=1.0, slope=1.0, center=0.0, active_dims=None):
        super().__init__(amplitude, slope, center)
        self.amplitude = amplitude
        self.slope = slope
        self.center = center
        self.active_dims = _normalize_active_dims(active_dims)

    def _slice_or_list(self, n_features):
        if isinstance(self.active_dims, slice):
            return self.active_dims
        return [d % n_features for d in self.active_dims]

    def _active_sub(self, tensor):
        if self.active_dims is None:
            return tensor
        if isinstance(self.active_dims, slice):
            return tensor[..., self.active_dims]
        return tensor[..., self._slice_or_list(tensor.shape[-1])]

    def _embed_warped(self, x, w_sub):
        if self.active_dims is None:
            return w_sub
        size = _batch_size(x, w_sub)
        out = x.expand(size, *x.shape[1:]).clone()
        out[..., self._slice_or_list(x.shape[-1])] = w_sub.expand(size, *w_sub.shape[1:])
        return out

    @staticmethod
    def _component_param(parameter, parameter_values, x_sub, label):
        val = _bparam(parameter, parameter_values, x_sub)
        d_sub = x_sub.shape[-1]
        p_shape = val.shape[1:]
        if len(p_shape) == 1:
            # Scalar (1,) or shared (M,) -> (B, 1, M, 1)
            view = val.unsqueeze(1).unsqueeze(-1)
        elif len(p_shape) == 2:
            if p_shape[1] not in (1, d_sub):
                raise ValueError(
                    f"TanhWarp {label} last dimension must be 1 or {d_sub}; got shape {tuple(p_shape)}."
                )
            # (B, M, D_or_1) -> (B, 1, M, D_or_1)
            view = val.unsqueeze(1)
        else:
            raise ValueError(
                f"TanhWarp {label} must be scalar, (M,), or (M, D_active); got shape {tuple(p_shape)}."
            )
        return val, view

    def _state(self, x, parameter_values):
        x_sub = _select_active_dims(x, self.active_dims)
        a_val, a_view = self._component_param(self.amplitude, parameter_values, x_sub, "amplitude")
        b_val, b_view = self._component_param(self.slope, parameter_values, x_sub, "slope")
        c_val, c_view = self._component_param(self.center, parameter_values, x_sub, "center")
        a_view, b_view, c_view = torch.broadcast_tensors(a_view, b_view, c_view)
        # Broadcast views across (B, N, M, D_active)
        x_exp = x_sub.unsqueeze(-2)  # (B, N, 1, D_active)
        dx = x_exp - c_view  # (B, N, M, D_active)
        z = b_view * dx
        t = torch.tanh(z)
        sech2 = 1.0 - t * t
        w_sub = x_sub + (a_view * t).sum(dim=-2)  # (B, N, D_active)
        return {
            "x_sub": x_sub,
            "a_val": a_val, "a_view": a_view,
            "b_val": b_val, "b_view": b_view,
            "c_val": c_val, "c_view": c_view,
            "dx": dx, "t": t, "sech2": sech2, "w_sub": w_sub,
        }

    def batch_transform(self, x, parameter_values):
        state = self._state(x, parameter_values)
        return self._embed_warped(x, state["w_sub"])

    def batch_transform_input_vjp(self, x, cotangent, parameter_values):
        state = self._state(x, parameter_values)
        cot_sub = self._active_sub(cotangent)
        dw_dx = 1.0 + (state["a_view"] * state["b_view"] * state["sech2"]).sum(dim=-2)
        vjp_sub = cot_sub * dw_dx
        if self.active_dims is None:
            return vjp_sub
        size = _batch_size(x, cotangent, vjp_sub)
        out = cotangent.expand(size, *cotangent.shape[1:]).clone()
        out[..., self._slice_or_list(x.shape[-1])] = vjp_sub.expand(size, *vjp_sub.shape[1:])
        return out

    def _param_derivs_sub(self, state):
        # Each dw_dp has shape (B, N, M, D_active)
        result = []
        if _is_named(self.amplitude):
            result.append((self.amplitude, state["a_val"], state["t"]))
        if _is_named(self.slope):
            dw_db = state["a_view"] * state["sech2"] * state["dx"]
            result.append((self.slope, state["b_val"], dw_db))
        if _is_named(self.center):
            dw_dc = -state["a_view"] * state["b_view"] * state["sech2"]
            result.append((self.center, state["c_val"], dw_dc))
        return result

    def batch_transform_param_vjp(self, x, cotangent, parameter_values):
        state = self._state(x, parameter_values)
        cot_sub = self._active_sub(cotangent).unsqueeze(-2)  # (B, N, 1, D_active)
        grads = {}
        for param, val, dw_dp in self._param_derivs_sub(state):
            # Sum over N -> (B, M, D_active)
            raw = (cot_sub * dw_dp).sum(dim=1)
            grad = _tanh_reduce(raw, val)
            _accumulate_derivative(grads, param.name, grad)
        return grads

    def batch_transform_matrix_param_derivatives(self, jac_w, x, parameter_values):
        state = self._state(x, parameter_values)
        jac_sub = self._active_sub(jac_w)
        derivatives = {}
        for param, val, dw_dp in self._param_derivs_sub(state):
            if jac_sub.ndim == 4:
                # jac_sub: (B, N, M_pts, D_active), dw_dp: (B, N, K, D_active)
                # product -> (B, K, D_active, N, M_pts)
                raw = (jac_sub.unsqueeze(-2) * dw_dp.unsqueeze(2)).permute(0, 3, 4, 1, 2)
            else:
                # Diagonal: jac_sub (B, N, D_active), dw_dp (B, N, K, D_active)
                # product -> (B, K, D_active, N)
                raw = (jac_sub.unsqueeze(-2) * dw_dp).permute(0, 2, 3, 1)
            deriv = _tanh_reduce(raw, val)
            _accumulate_derivative(derivatives, param.name, deriv)
        return derivatives


class ChainWarp(InputWarp):
    r"""Composition of input warps applied in sequence.

    Given warps :math:`w_1, \dots, w_L`, evaluates

    .. math::

        \mathbf{w}(\mathbf{x}) = w_L\bigl(\cdots w_2(w_1(\mathbf{x})) \cdots\bigr)

    with hand-derived reverse-mode chain rules for inputs and parameters.

    Parameters
    ----------
    *warps : InputWarp or sequence of InputWarp
        Two or more warps (or a single sequence of warps) applied left to right.
    """

    def __init__(self, *warps):
        if len(warps) == 1 and isinstance(warps[0], (list, tuple)):
            warps = tuple(warps[0])
        if not warps:
            raise ValueError("ChainWarp requires at least one InputWarp.")
        flat = []
        for warp in warps:
            if isinstance(warp, ChainWarp):
                flat.extend(warp.warps)
            elif isinstance(warp, InputWarp):
                flat.append(warp)
            else:
                raise TypeError(f"ChainWarp elements must be InputWarp instances; got {type(warp).__name__}.")
        self.warps = tuple(flat)
        params = [p for warp in self.warps for p in warp.parameters]
        super().__init__(*params)

    def _bind_inputs(self, inputs):
        self.warps[0]._bind_inputs(inputs)

    @staticmethod
    def _sub_values(warp, parameter_values):
        return {p.name: parameter_values[p.name] for p in warp.parameters if p.name in parameter_values}

    def _forward_intermediates(self, x, parameter_values):
        inputs = []
        current = x
        for warp in self.warps:
            inputs.append(current)
            current = warp.batch_transform(current, self._sub_values(warp, parameter_values))
        return inputs, current

    def batch_transform(self, x, parameter_values):
        _, out = self._forward_intermediates(x, parameter_values)
        return out

    def batch_transform_input_vjp(self, x, cotangent, parameter_values):
        intermediates, _ = self._forward_intermediates(x, parameter_values)
        grad = cotangent
        for warp, h in zip(reversed(self.warps), reversed(intermediates)):
            grad = warp.batch_transform_input_vjp(h, grad, self._sub_values(warp, parameter_values))
        return grad

    def batch_transform_param_vjp(self, x, cotangent, parameter_values):
        intermediates, _ = self._forward_intermediates(x, parameter_values)
        grad = cotangent
        grads = {}
        for idx in range(len(self.warps) - 1, -1, -1):
            warp = self.warps[idx]
            h = intermediates[idx]
            sub = self._sub_values(warp, parameter_values)
            for name, g in warp.batch_transform_param_vjp(h, grad, sub).items():
                _accumulate_derivative(grads, name, g)
            if idx > 0:
                grad = warp.batch_transform_input_vjp(h, grad, sub)
        return grads

    @staticmethod
    def _propagate_matrix_jac(warp, h, jac, sub_params, chunk_size=64):
        """Backpropagate matrix Jacobian ``jac`` ``(B, N, M, D)`` through ``warp`` at ``h`` ``(B, N, D)``."""
        if jac.ndim == 3:
            return warp.batch_transform_input_vjp(h, jac, sub_params)
        size = _batch_size(h, jac, *sub_params.values())
        n, m, d = jac.shape[1], jac.shape[2], jac.shape[3]
        if n == 0 or m == 0:
            return torch.zeros((size, n, m, d), dtype=jac.dtype, device=jac.device)
        h_b = _expand_batch_dim(h, size)
        jac_b = _expand_batch_dim(jac, size)
        params_b = {name: _expand_batch_dim(val, size) for name, val in sub_params.items()}
        chunks = []
        for start in range(0, m, chunk_size):
            stop = min(start + chunk_size, m)
            c_chunk = stop - start
            h_exp = h_b.unsqueeze(1).expand(size, c_chunk, n, d).reshape(size * c_chunk, n, d)
            cot_exp = jac_b[:, :, start:stop, :].transpose(1, 2).reshape(size * c_chunk, n, d)
            p_exp = {
                name: val.unsqueeze(1).expand(size, c_chunk, *val.shape[1:]).reshape(size * c_chunk, *val.shape[1:])
                for name, val in params_b.items()
            }
            vjp = warp.batch_transform_input_vjp(h_exp, cot_exp, p_exp)  # (size * c_chunk, n, d)
            chunks.append(vjp.reshape(size, c_chunk, n, d).transpose(1, 2))
        return torch.cat(chunks, dim=2)

    def batch_transform_matrix_param_derivatives(self, jac_w, x, parameter_values):
        intermediates, _ = self._forward_intermediates(x, parameter_values)
        jac = jac_w
        derivatives = {}
        for idx in range(len(self.warps) - 1, -1, -1):
            warp = self.warps[idx]
            h = intermediates[idx]
            sub = self._sub_values(warp, parameter_values)
            for name, deriv in warp.batch_transform_matrix_param_derivatives(jac, h, sub).items():
                _accumulate_derivative(derivatives, name, deriv)
            if idx > 0:
                jac = self._propagate_matrix_jac(warp, h, jac, sub)
        return derivatives


def _expand_batch_dim(tensor, batch_size):
    return tensor.expand(batch_size, *tensor.shape[1:]) if tensor.shape[0] != batch_size else tensor


def _first_input_jacobian(kernel, w1, w2, parameter_values, chunk_size=64):
    """Compute ``∂k(w1_i, w2_j) / ∂w1_{i,d}`` with shape ``(B, N, M, D)`` using ``kernel.batch_input_vjp``."""
    size = _batch_size(w1, w2, *parameter_values.values())
    n, m, d = w1.shape[1], w2.shape[1], w1.shape[2]
    if n == 0 or m == 0:
        return torch.zeros((size, n, m, d), dtype=w1.dtype, device=w1.device)
    w1_b = _expand_batch_dim(w1, size)
    w2_b = _expand_batch_dim(w2, size)
    params_b = {name: _expand_batch_dim(val, size) for name, val in parameter_values.items()}
    chunks = []
    for start in range(0, m, chunk_size):
        stop = min(start + chunk_size, m)
        c_chunk = stop - start
        w1_exp = w1_b.unsqueeze(1).expand(size, c_chunk, n, d).reshape(size * c_chunk, n, d)
        w2_exp = w2_b[:, start:stop, :].reshape(size * c_chunk, 1, d)
        ones = torch.ones((size * c_chunk, n, 1), dtype=w1.dtype, device=w1.device)
        p_exp = {
            name: val.unsqueeze(1).expand(size, c_chunk, *val.shape[1:]).reshape(size * c_chunk, *val.shape[1:])
            for name, val in params_b.items()
        }
        vjp = kernel.batch_input_vjp(w1_exp, w2_exp, ones, p_exp)  # (size * c_chunk, n, d)
        chunks.append(vjp.reshape(size, c_chunk, n, d).transpose(1, 2))
    return torch.cat(chunks, dim=2)


class WarpedKernel(Kernel):
    r"""Covariance kernel composed with a learnable monotonic input warp.

    .. math::

        k_{\text{warped}}(\mathbf{x}_1, \mathbf{x}_2) = k_{\text{base}}\big(\mathbf{w}(\mathbf{x}_1),\, \mathbf{w}(\mathbf{x}_2)\big)

    Implements the full :class:`~BayesianDLL.GP.Kernel` interface (values,
    parameter derivatives, diagonals, and input VJPs) with hand-derived chain
    rules so it composes seamlessly with :class:`~BayesianDLL.GP.ExactGP`,
    :class:`~BayesianDLL.GP.LatentGP`, :class:`~BayesianDLL.GP.SumKernel`,
    :class:`~BayesianDLL.GP.ProductKernel`, NUTS, VI, and ``predict()``.

    Parameters
    ----------
    base_kernel : Kernel
        Base covariance kernel operating in the warped input space.
    warp : InputWarp
        Learnable input-warping transformation (e.g. :class:`KumaraswamyWarp`).
    """

    def __init__(self, base_kernel: Kernel, warp: InputWarp):
        if not isinstance(base_kernel, Kernel):
            raise TypeError("WarpedKernel base_kernel must be an instance of BayesianDLL.GP.Kernel.")
        if not isinstance(warp, InputWarp):
            raise TypeError("WarpedKernel warp must be an instance of BayesianDLL.GP.InputWarp.")
        self.base_kernel = base_kernel
        self.warp = warp
        super().__init__(*base_kernel.parameters, *warp.parameters)

    def _base_values(self, parameter_values):
        return {p.name: parameter_values[p.name] for p in self.base_kernel.parameters if p.name in parameter_values}

    def _warp_values(self, parameter_values):
        return {p.name: parameter_values[p.name] for p in self.warp.parameters if p.name in parameter_values}

    def batch_evaluate(self, x1, x2, parameter_values):
        w_params = self._warp_values(parameter_values)
        b_params = self._base_values(parameter_values)
        w1 = self.warp.batch_transform(x1, w_params)
        w2 = self.warp.batch_transform(x2, w_params)
        return self.base_kernel.batch_evaluate(w1, w2, b_params)

    def batch_derivatives(self, x1, x2, parameter_values):
        w_params = self._warp_values(parameter_values)
        b_params = self._base_values(parameter_values)
        w1 = self.warp.batch_transform(x1, w_params)
        w2 = self.warp.batch_transform(x2, w_params)
        derivatives = {}
        for name, deriv in self.base_kernel.batch_derivatives(w1, w2, b_params).items():
            _accumulate_derivative(derivatives, name, deriv)
        if self.warp.parameters:
            jac1 = _first_input_jacobian(self.base_kernel, w1, w2, b_params)  # (B, N, M, D)
            jac2_t = _first_input_jacobian(self.base_kernel, w2, w1, b_params)  # (B, M, N, D)
            for name, deriv in self.warp.batch_transform_matrix_param_derivatives(jac1, x1, w_params).items():
                _accumulate_derivative(derivatives, name, deriv)
            for name, deriv in self.warp.batch_transform_matrix_param_derivatives(jac2_t, x2, w_params).items():
                _accumulate_derivative(derivatives, name, deriv.transpose(-2, -1))
        return derivatives

    def batch_diag(self, x, parameter_values, chunk_size=256):
        w = self.warp.batch_transform(x, self._warp_values(parameter_values))
        return self.base_kernel.batch_diag(w, self._base_values(parameter_values), chunk_size=chunk_size)

    def batch_diag_derivatives(self, x, parameter_values, chunk_size=256):
        w_params = self._warp_values(parameter_values)
        b_params = self._base_values(parameter_values)
        w = self.warp.batch_transform(x, w_params)
        derivatives = {}
        for name, deriv in self.base_kernel.batch_diag_derivatives(w, b_params, chunk_size=chunk_size).items():
            _accumulate_derivative(derivatives, name, deriv)
        if self.warp.parameters:
            ones = torch.ones((w.shape[0], w.shape[1]), dtype=w.dtype, device=w.device)
            jac_diag = self.base_kernel.batch_diag_input_vjp(w, ones, b_params, chunk_size=chunk_size)  # (B, N, D)
            for name, deriv in self.warp.batch_transform_matrix_param_derivatives(jac_diag, x, w_params).items():
                _accumulate_derivative(derivatives, name, deriv)
        return derivatives

    def batch_input_vjp(self, x1, x2, cotangent, parameter_values):
        w_params = self._warp_values(parameter_values)
        b_params = self._base_values(parameter_values)
        w1 = self.warp.batch_transform(x1, w_params)
        w2 = self.warp.batch_transform(x2, w_params)
        dw1 = self.base_kernel.batch_input_vjp(w1, w2, cotangent, b_params)
        return self.warp.batch_transform_input_vjp(x1, dw1, w_params)

    def batch_diag_input_vjp(self, x, cotangent, parameter_values, chunk_size=256):
        w_params = self._warp_values(parameter_values)
        b_params = self._base_values(parameter_values)
        w = self.warp.batch_transform(x, w_params)
        dw = self.base_kernel.batch_diag_input_vjp(w, cotangent, b_params, chunk_size=chunk_size)
        return self.warp.batch_transform_input_vjp(x, dw, w_params)


def _infer_bounds(inputs, active_dims=None):
    """Infer feature-wise ``(low, high)`` normalization bounds from ``inputs``."""
    if isinstance(inputs, Data):
        raw = inputs.value
    elif hasattr(inputs, "constrained_value"):
        raw = inputs.constrained_value
    else:
        raw = inputs
    x = torch.as_tensor(raw)
    if not x.is_floating_point():
        x = x.to(torch.get_default_dtype())
    if x.ndim <= 1:
        x = x.reshape(-1, 1)
    if active_dims is not None:
        x = _select_active_dims(x.unsqueeze(0), active_dims)[0]
    low = x.min(dim=0).values.detach().clone()
    high = x.max(dim=0).values.detach().clone()
    high = torch.where(high > low, high, low + 1.0)
    return (low, high)
