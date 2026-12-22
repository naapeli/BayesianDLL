from numbers import Number

import torch

from ._active_model._active_model import get_active_model


def _next_auto_name(prefix):
    """Generate a unique internal node name in the active model or guide."""
    model = get_active_model()
    if model is None:
        raise RuntimeError("One should select an active model before using operators on model nodes.")
    counter = getattr(model, "_auto_op_counter", 0)
    while True:
        name = f"_{prefix}_{counter}"
        counter += 1
        if name not in model.graph:
            model._auto_op_counter = counter
            return name


def _is_operand(other):
    if isinstance(other, torch.Tensor):
        return True
    if isinstance(other, Number) and not isinstance(other, bool):
        return True
    return isinstance(other, _OperatorMixin)


def _mark_auto(node, *, negated=False):
    node._auto_named = True
    if negated:
        node._is_negation = True
    return node


class _OperatorMixin:
    """Operator overloading creating differentiable deterministic nodes in the active model."""

    @staticmethod
    def _blocks():
        from .Deterministic import _blocks
        return _blocks

    def __add__(self, other):
        if not _is_operand(other):
            return NotImplemented
        return _mark_auto(self._blocks().Add(_next_auto_name("add"), self, other))

    def __radd__(self, other):
        if not _is_operand(other):
            return NotImplemented
        return _mark_auto(self._blocks().Add(_next_auto_name("add"), other, self))

    def __sub__(self, other):
        if not _is_operand(other):
            return NotImplemented
        return _mark_auto(self._blocks().Subtract(_next_auto_name("sub"), self, other))

    def __rsub__(self, other):
        if not _is_operand(other):
            return NotImplemented
        return _mark_auto(self._blocks().Subtract(_next_auto_name("sub"), other, self))

    def __neg__(self):
        return _mark_auto(self._blocks().Multiply(_next_auto_name("neg"), -1, self), negated=True)

    def __pos__(self):
        return self

    def __mul__(self, other):
        if not _is_operand(other):
            return NotImplemented
        return _mark_auto(self._blocks().Multiply(_next_auto_name("mul"), self, other))

    def __rmul__(self, other):
        if not _is_operand(other):
            return NotImplemented
        return _mark_auto(self._blocks().Multiply(_next_auto_name("mul"), other, self))

    def __truediv__(self, other):
        if not _is_operand(other):
            return NotImplemented
        return _mark_auto(self._blocks().Divide(_next_auto_name("div"), self, other))

    def __rtruediv__(self, other):
        if not _is_operand(other):
            return NotImplemented
        return _mark_auto(self._blocks().Divide(_next_auto_name("div"), other, self))

    def __matmul__(self, other):
        if not _is_operand(other):
            return NotImplemented
        return _mark_auto(self._blocks().MatMul(_next_auto_name("matmul"), self, other))

    def __rmatmul__(self, other):
        if not _is_operand(other):
            return NotImplemented
        return _mark_auto(self._blocks().MatMul(_next_auto_name("matmul"), other, self))

    def __pow__(self, other):
        if not _is_operand(other):
            return NotImplemented
        return _mark_auto(self._blocks().Power(_next_auto_name("pow"), self, other))

    def __rpow__(self, other):
        if not _is_operand(other):
            return NotImplemented
        return _mark_auto(self._blocks().Power(_next_auto_name("pow"), other, self))

    def __getitem__(self, key):
        use_subscript = (
            isinstance(key, (tuple, slice))
            or key is Ellipsis
            or key is None
            or (isinstance(key, torch.Tensor) and key.dtype == torch.bool)
        )
        return _mark_auto(self._blocks().Index(_next_auto_name("index"), self, key, _subscript=use_subscript))


class Data(_OperatorMixin):
    """Named, mutable model input that is held fixed during inference.

    Create inside a ``Model`` context and pass it directly to a distribution,
    an ``ObservedParameter``, or a deterministic parameter's ``inputs``.
    Call ``set_value(values)`` before inference to replace the data without
    rebuilding the model. ``event_ndim`` specifies how many trailing dimensions
    form one event; their sizes must be preserved when replacing values. Leading
    batch dimensions may change in number and size. The default, zero, treats
    each element as a scalar event. Dtype and device are preserved by converting
    the new values to match the original tensor.

    Parameters
    ----------
    name : str
        Unique, non-empty node name in the model.
    value : array-like
        The data (copied into a tensor).
    event_ndim : int, default 0
        Number of trailing event dimensions, between 0 and the rank of ``value``.
    dims : str or sequence of str, optional
        Named dimensions referencing entries in the active model's ``coords``.

    Notes
    -----
    ``value`` (and ``constrained_value``) return the current tensor,
    ``event_shape`` its trailing ``event_ndim`` dimensions and ``batch_shape``
    the leading ones.
    """

    def __init__(self, name, value, event_ndim=0, dims=None):
        model = get_active_model()
        if model is None:
            raise RuntimeError("One should select an active model before creating data.")
        if not isinstance(name, str) or not name:
            raise ValueError("Data name must be a non-empty string.")
        if name in model.graph:
            raise ValueError(f"A model node named '{name}' already exists.")
        dims = model._validate_dims(name, dims)
        tensor_value = torch.as_tensor(value).detach().clone()
        if isinstance(event_ndim, bool) or not isinstance(event_ndim, int):
            raise TypeError("event_ndim must be an integer.")
        if not 0 <= event_ndim <= tensor_value.ndim:
            raise ValueError("event_ndim must be between zero and the data tensor rank.")
        if dims:
            model._validate_dims_shape(name, dims, tensor_value.shape, allow_trailing=True)
        self.name = name
        self._value = tensor_value
        self.dims = dims
        self._event_shape = self._value.shape[-event_ndim:] if event_ndim else torch.Size()
        model.data[name] = self
        model._register_dims(name, dims)
        model.graph.add_node(name, type="data")
        model._compiled = False

    @property
    def value(self):
        return self._value

    @property
    def constrained_value(self):
        return self._value

    @property
    def event_shape(self):
        return self._event_shape

    @property
    def batch_shape(self):
        event_ndim = len(self.event_shape)
        return self._value.shape[:-event_ndim] if event_ndim else self._value.shape

    def set_value(self, value):
        """Replace values, preserving event shape, dtype, and device."""
        value = torch.as_tensor(value, dtype=self._value.dtype, device=self._value.device)
        event_ndim = len(self.event_shape)
        event_shape = value.shape[-event_ndim:] if event_ndim else torch.Size()
        if value.ndim < event_ndim or event_shape != self.event_shape:
            raise ValueError(
                f"Data '{self.name}' requires event shape {tuple(self.event_shape)}, "
                f"got tensor shape {tuple(value.shape)}. "
                "Rebuild the model to change the event shape."
            )
        self._value = value.detach().clone()
