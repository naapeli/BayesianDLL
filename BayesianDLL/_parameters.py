import torch
import copy

from ._active_model._active_model import get_active_model
from ._plate import get_active_plates
from ._data import Data, _OperatorMixin


class RandomParameter(_OperatorMixin):
    """A latent random variable of the active model.

    With ``marginalize=True`` the parameter is not sampled but summed out of the
    joint density exactly. This requires a finite discrete support (a
    ``DiscreteRange``, e.g. ``Bernoulli`` or ``DiscreteUniform``). The other
    parameters are then sampled from the marginal posterior and posterior
    draws of the marginalized parameter are added to the sampling result
    afterwards (see :func:`BayesianDLL.marginalize`).

    Parameters
    ----------
    name : str
        Unique node name in the model.
    distribution : Distribution
        The prior; its parameters may be other model nodes (referenced by name).
    initial_value : Tensor, optional
        Starting value (constrained), reshaped or broadcast to the value shape.
        By default a continuous parameter starts at the image of zero under
        the inverse transform (e.g. 1 for a positive parameter) and a
        discrete one at the first value of its state space.
    shape : int or tuple of int, optional
        Event shape of the value; by default the distribution's event shape,
        and ``(1,)`` for a scalar distribution (values are at least 1-d).
        The value shape is ``(*plate_sizes, *shape)`` with the sizes of the
        enclosing plates.
    sampler : {"auto", "nuts", "metropolis", "slice", "gibbs"}, default "auto"
        The sampler requested for this parameter's block in
        :func:`~BayesianDLL.sample`.
    marginalize : bool, default False
        Sum (marginalize) the parameter out instead of sampling it.
    dims : str or sequence of str, optional
        Named dimensions referencing entries in the active model's ``coords``.
        When ``shape`` is omitted and the distribution's natural shape does not
        already cover ``dims``, the shape is inferred from ``model.coords``.
    **sampler_params
        Settings for the sampler of this parameter's block (e.g. ``delta=0.9``).

    Raises
    ------
    RuntimeError
        Outside an active model, or if the distribution refers to a node not
        in the model.
    ValueError
        With ``marginalize=True`` for a distribution without finite support,
        or if ``dims`` names an unknown dimension or mismatches the shape.
    """

    def __init__(self, name, distribution, initial_value=None, shape=None, sampler="auto", marginalize=False, dims=None, **sampler_params):
        if marginalize:
            _check_enumerable(name, distribution)
        model = get_active_model()
        if model is None:
            raise RuntimeError("One should select an active model before creating random variables.")

        dims = model._validate_dims(name, dims)

        # Capture active plates at creation time
        self.plates = get_active_plates()
        plate_shape = tuple(p.size for p in self.plates)
        dist_event_shape = tuple(distribution.event_shape)

        # Determine the event shape from distribution, explicit shape, or dims
        if shape is not None:
            event_shape = (shape,) if isinstance(shape, int) else tuple(shape)
            full_shape = plate_shape + event_shape
            if dims:
                model._validate_dims_shape(name, dims, full_shape, allow_trailing=True)
        elif dims:
            coord_shape = tuple(len(model.coords[d]) for d in dims)
            if dist_event_shape == ():
                if not plate_shape:
                    event_shape = coord_shape
                    full_shape = coord_shape
                elif len(coord_shape) <= len(plate_shape):
                    model._validate_dims_shape(name, dims, plate_shape, allow_trailing=True)
                    event_shape = (1,)
                    full_shape = plate_shape + event_shape
                else:
                    if coord_shape[:len(plate_shape)] != plate_shape:
                        raise ValueError(
                            f"Shape mismatch for '{name}' with dims={dims}: leading plate shape "
                            f"{plate_shape} does not match coordinate sizes {coord_shape}."
                        )
                    event_shape = coord_shape[len(plate_shape):]
                    full_shape = coord_shape
            else:
                natural_shape = plate_shape + dist_event_shape
                if len(coord_shape) <= len(natural_shape):
                    model._validate_dims_shape(name, dims, natural_shape, allow_trailing=True)
                    event_shape = dist_event_shape
                    full_shape = natural_shape
                else:
                    if (
                        coord_shape[:len(plate_shape)] != plate_shape
                        or coord_shape[-len(dist_event_shape):] != dist_event_shape
                    ):
                        raise ValueError(
                            f"Shape mismatch for '{name}' with dims={dims}: coordinate sizes "
                            f"{coord_shape} are incompatible with plate shape {plate_shape} and "
                            f"distribution event shape {dist_event_shape}."
                        )
                    event_shape = coord_shape[len(plate_shape):]
                    full_shape = coord_shape
        else:
            if getattr(model, "_is_guide", False) and name in model.model.params:
                model_latent = model.model.params[name]
                event_shape = tuple(model_latent.event_shape)
                if not plate_shape and model_latent.plates:
                    plate_shape = tuple(p.size for p in model_latent.plates)
            else:
                event_shape = dist_event_shape
                if event_shape == ():
                    event_shape = (1,)  # minimum 1D for scalar distributions
            full_shape = plate_shape + event_shape

        if initial_value is None:
            dtype, device = _initial_dtype_and_device(distribution)
            if distribution.state_space.is_continuous():
                unconstrained = torch.zeros(distribution.transform.unconstrained_shape(full_shape), dtype=dtype, device=device)
                initial_value = distribution.transform.inverse(unconstrained)
            elif distribution.state_space.is_discrete():
                first_value = next(iter(distribution.state_space))
                initial_value = first_value * torch.ones(full_shape, dtype=dtype, device=device)
        else:
            # Ensure initial_value has the right shape
            if initial_value.shape != full_shape:
                try:
                    initial_value = initial_value.reshape(full_shape)
                except RuntimeError:
                    initial_value = initial_value.expand(full_shape).clone()

        self.name = name
        self.distribution = distribution
        self.event_shape = event_shape
        self.dims = dims
        self._owner_model = model
        self.constrained_value = initial_value
        self.unconstrained_value = self.distribution.transform.forward(self.constrained_value)
        self.sampler = sampler
        self.sampler_params = sampler_params
        self.state_space = self.distribution.state_space
        self.transformed_state_space = self.distribution.transformed_state_space

        self.marginalized = bool(marginalize)
        self.enumerated = self.marginalized

        if self.enumerated:
            model.enumerated_params[name] = self
        else:
            model.params[name] = self  # TODO: remove this once nodes of the graph are objects and not strings
        model._register_dims(name, dims)
        model._compiled = False
        graph = model.graph
        graph.add_node(self.name, type="random", enumerated=self.enumerated)
        for parameter in self.distribution.parameters:
            if parameter in graph:
                model.graph.add_edge(parameter, self.name)
            else:
                raise RuntimeError(f"{self.name} depends on {parameter}, which is not in the computation graph of the model.")

    def set_unconstrained_value(self, unconstrained_value):
        """Set the value from the unconstrained space (the constrained value follows via the inverse transform)."""
        if not isinstance(unconstrained_value, torch.Tensor):
            raise TypeError("unconstrained_value should be a torch.Tensor.")
        self.unconstrained_value = unconstrained_value
        self.constrained_value = self.distribution.transform.inverse(unconstrained_value)
        cache = getattr(getattr(self, "_owner_model", None), "_forward_cache", None)
        if cache is not None:
            cache.clear()

    def set_constrained_value(self, constrained_value):
        """Set the constrained value (the unconstrained value follows via the forward transform)."""
        if not isinstance(constrained_value, torch.Tensor):
            raise TypeError("constrained_value should be a torch.Tensor.")
        self.constrained_value = constrained_value
        self.unconstrained_value = self.distribution.transform.forward(constrained_value)
        cache = getattr(getattr(self, "_owner_model", None), "_forward_cache", None)
        if cache is not None:
            cache.clear()


def _initial_dtype_and_device(distribution):
    """Dtype and device of the floating tensors a distribution reads.

    Parameters start in float64 on the default device when the distribution
    has no floating tensor arguments (e.g. ``Normal(0.0, 1.0)``).
    """
    from ._model import _distribution_arguments
    try:
        for argument, _ in _distribution_arguments(distribution):
            value = argument if isinstance(argument, torch.Tensor) else getattr(argument, "constrained_value", None)
            if isinstance(argument, VariationalParameter):
                value = argument.value
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                return value.dtype, value.device
    except Exception:  # noqa: BLE001 - the defaults are always valid
        pass
    return torch.float64, torch.get_default_device()


def _check_enumerable(name, distribution):
    from .Distributions._state_space import DiscreteRange
    if not isinstance(distribution.state_space, DiscreteRange):
        raise ValueError(
            f"Only parameters with a finite discrete support (DiscreteRange) can be enumerated; "
            f"'{name}' has the state space {type(distribution.state_space).__name__}."
        )


class ObservedParameter(_OperatorMixin):
    """An observed node of the active model: a likelihood term ``log p(observed_values | parents)``.

    Parameters
    ----------
    name : str
        Unique node name in the model.
    distribution : Distribution
        The likelihood; its parameters may be other model nodes.
    observed_values : Tensor or Data
        The observations. With a :class:`~BayesianDLL.Data` node the current
        value of the node is used, so the data can be replaced later.
    sampler : str, default "auto"
        Sampler of the MCMC fallback used by the predictive functions when
        the distribution cannot be sampled directly.
    dims : str or sequence of str, optional
        Named dimensions referencing entries in the active model's ``coords``.
    **sampler_params
        Settings for that sampler.

    ``predictive_shape`` is the shape of a generated data set: the shape of
    the observations with the plate sizes resolved at call time.
    """

    def __init__(self, name, distribution, observed_values, sampler="auto", dims=None, **sampler_params):
        model = get_active_model()
        if model is None:
            raise RuntimeError("One should select an active model before creating random variables.")

        dims = model._validate_dims(name, dims)

        self.name = name
        self.distribution = distribution
        self.observed_values = observed_values
        self.sampler = sampler  # for predictive sampling
        self.sampler_params = sampler_params
        self.plates = get_active_plates()
        self.dims = dims

        if dims:
            obs_shape = torch.as_tensor(self.observed_values).shape
            model._validate_dims_shape(name, dims, obs_shape, allow_trailing=True)

        if hasattr(distribution, "_bind_observed"):
            distribution._bind_observed(self, self.observed_values)

        model.observed_params[name] = self  # TODO: remove this once nodes of the graph are objects and not strings
        model._register_dims(name, dims)
        model._compiled = False
        graph = model.graph
        graph.add_node(self.name, type="observed")
        if isinstance(self._observed_values, Data):
            if model.data.get(self._observed_values.name) is not self._observed_values:
                raise RuntimeError("Observed data must belong to the active model.")
            graph.add_edge(self._observed_values.name, self.name)
        for parameter in self.distribution.parameters:
            if parameter in graph:
                model.graph.add_edge(parameter, self.name)
            else:
                raise RuntimeError(f"{self.name} depends on {parameter}, which is not in the computation graph of the model.")

    @classmethod
    def _from_parts(cls, name, distribution, observed_values, plates=(), sampler="auto", sampler_params=None, dims=None, instance=None):
        """Build an ObservedParameter without an active model.

        Nothing is registered and no graph edges are added; the caller is
        responsible for placing the parameter into a model. ``instance`` lets
        the caller fill in an object allocated beforehand with ``__new__``.
        """
        self = cls.__new__(cls) if instance is None else instance
        self.name = name
        self.distribution = distribution
        self.observed_values = observed_values
        self.sampler = sampler
        self.sampler_params = {} if sampler_params is None else dict(sampler_params)
        self.plates = list(plates)
        self.dims = dims
        return self

    @classmethod
    def _from_random_parameter(cls, parameter, observed_values, memo=None, instance=None):
        """Turn a copy of the RandomParameter ``parameter`` into an observation.

        The distribution, plates and sampler settings are deep-copied with
        ``memo`` so they share objects with a model copied using the same memo.
        """
        memo = {} if memo is None else memo
        return cls._from_parts(
            parameter.name,
            copy.deepcopy(parameter.distribution, memo),
            observed_values,
            plates=copy.deepcopy(parameter.plates, memo),
            sampler=parameter.sampler,
            sampler_params=copy.deepcopy(parameter.sampler_params, memo),
            dims=getattr(parameter, "dims", None),
            instance=instance,
        )

    @property
    def observed_values(self):
        if isinstance(self._observed_values, Data):
            return self._observed_values.value
        return self._observed_values

    @observed_values.setter
    def observed_values(self, values):
        self._observed_values = values

    @property
    def predictive_shape(self):
        """Shape of a generated value, with plate sizes resolved at runtime.

        Without plates it is the shape of the observations, unless the
        likelihood no longer broadcasts to them (its parameters now follow
        new inputs, e.g. a GP after ``Data.set_value``): then it is the
        likelihood's own batch and event shape. A GP likelihood always gives
        its own shape.
        """
        if not self.plates:
            distribution = self.distribution
            try:
                own_shape = torch.Size(tuple(distribution.batch_shape) + tuple(distribution.event_shape))
            except (RuntimeError, ValueError, TypeError, AttributeError, NotImplementedError):
                own_shape = None  # the shape cannot be derived from the parameters: use the observations
            if own_shape is not None and getattr(distribution, "_shape_follows_inputs", False):
                return own_shape
            if own_shape is not None:
                observed_shape = torch.Size(self.observed_values.shape)
                try:
                    broadcasts = torch.broadcast_shapes(own_shape, observed_shape) == observed_shape
                except RuntimeError:
                    broadcasts = False
                if not broadcasts:
                    return own_shape
        shape = list(self.observed_values.shape)
        for index, plate_info in enumerate(self.plates):
            if index < len(shape):
                shape[index] = plate_info.size
            else:
                shape.append(plate_info.size)
        return torch.Size(shape)

    @property
    def constrained_value(self):
        return self.observed_values


class DeterministicParameter(_OperatorMixin):
    """A node whose value is a deterministic function of other model nodes.

    ``forward_func(*input_values)`` computes the value from the constrained
    values of ``inputs`` (named model nodes). The reverse pass of the model
    needs the derivatives of the output w.r.t. the inputs, given in one of two
    ways:

    * ``derivative_func(*input_values) -> {input_name: local_derivative}``,
      where a local derivative is either elementwise (broadcastable to the
      output) or a dense Jacobian of shape ``(output.numel(), input.numel())``.
    * ``vjp_func(cotangent, *input_values) -> {input_name: grad}``, a
      vector-Jacobian product: given the gradient ``cotangent`` w.r.t. the
      output (shape of the output), return the gradient w.r.t. each input.
      Gradients are summed onto the input shape when they broadcast. This
      avoids materialising Jacobians and is used by the reverse pass whenever
      it is given. Inputs missing from the returned dict get no gradient.

    When only ``vjp_func`` is given, :meth:`derivatives` builds dense
    Jacobians from it (one VJP per output element). At least one of the two
    is required (``TypeError`` otherwise).

    In a batched model (vectorized chains) inputs that depend on a latent
    parameter carry a leading chain dimension and are padded with singleton
    dimensions after it, so functions built from broadcasting operations
    work unchanged; others must override :meth:`batched_forward` and
    :meth:`batched_vjp`, or the model is evaluated chain by chain.

    Parameters
    ----------
    name : str
        Unique node name in the model.
    forward_func : callable
        ``forward_func(*input_values) -> Tensor``.
    derivative_func : callable, optional
        Local derivatives, see above.
    inputs : sequence
        Model nodes (parameters, deterministic nodes, ``Data``) or constant
        tensors, passed to the functions in order.
    vjp_func : callable, optional
        Vector-Jacobian product, see above.
    dims : str or sequence of str, optional
        Named dimensions referencing entries in the active model's ``coords``.
    """

    def __init__(self, name, forward_func, derivative_func=None, inputs=(), vjp_func=None, dims=None):
        if derivative_func is None and vjp_func is None:
            raise TypeError("A DeterministicParameter needs derivative_func or vjp_func.")
        model = get_active_model()
        if model is None:
            raise RuntimeError("One should select an active model before creating random variables.")

        dims = model._validate_dims(name, dims)

        self.name = name
        self.forward_func = forward_func
        self.derivative_func = derivative_func
        self.vjp_func = vjp_func
        self.inputs = list(inputs)
        self.owner_model = model
        self.plates = get_active_plates()
        self.dims = dims

        graph = model.graph
        for parameter in self.inputs:
            if parameter.name not in graph:
                raise RuntimeError(f"{self.name} depends on {parameter.name}, which is not in the computation graph of the model.")

        if dims:
            val_shape = torch.as_tensor(self.constrained_value).shape
            model._validate_dims_shape(name, dims, val_shape, allow_trailing=True)

        model.deterministic_params[name] = self  # TODO: remove this once nodes of the graph are objects and not strings
        model._register_dims(name, dims)
        model._compiled = False
        graph.add_node(self.name, type="deterministic")
        for parameter in self.inputs:
            model.graph.add_edge(parameter.name, self.name)

    #: A tensor that replaces the computed value while set (used by linearised Laplace predictions).
    _value_override = None

    @property
    def constrained_value(self):
        if self._value_override is not None:
            return self._value_override
        model = self.owner_model
        if model is not None and model.n_chains is not None and self.name in model._batched_nodes:
            if model._batch_mode == "loop":
                return model._loop_over_chains(lambda: self.constrained_value)
            fcache = getattr(model, "_forward_cache", None)
            if fcache is not None and self.name in fcache:
                return fcache[self.name]
            # The batched value is read many times per evaluation (by every
            # child and the reverse pass); cache it for the current input
            # tensors. Values are never modified in place, so the identity
            # of the input tensors identifies the inputs.
            values = self.input_values()
            key = tuple(id(v) for v in values)
            cache = getattr(self, "_batched_cache", None)
            if cache is not None and cache[0] == key:
                out = cache[2]
            else:
                out = self.batched_forward(values)
                self._batched_cache = (key, values, out)
            if fcache is not None:
                fcache[self.name] = out
            return out
        cache = getattr(model, "_forward_cache", None) if model is not None else None
        if cache is not None and self.name in cache:
            return cache[self.name]
        inputs = [self._get_constrained_value(input) for input in self.inputs]
        out = self.forward_func(*inputs)
        if cache is not None:
            cache[self.name] = out
        return out

    # ------------------------------------------------------------ batching
    # In a batched model (see BayesianDLL._batching) the inputs that depend on
    # a latent parameter have a leading chain dimension. The default batched
    # evaluation treats every input dimension as a batch dimension: batched
    # inputs are padded with singleton dimensions after the chain dimension to
    # a common rank, so that functions built from broadcasting operations
    # (``a + b * x``) work unchanged. The output is reshaped to
    # ``(n_chains, *value_shape)``. Subclasses with other semantics (matrix
    # products, reductions, indexing) override ``batched_forward`` and
    # ``batched_vjp``.
    def _batched_flags(self):
        model = self.owner_model
        return [(not isinstance(inp, torch.Tensor)) and model._is_batched_object(inp) for inp in self.inputs]

    @staticmethod
    def _align_batched(values, flags, event_ndims=None):
        from ._batching import pad_to
        event_ndims = [0] * len(values) if event_ndims is None else list(event_ndims)
        batch_rank = 0
        for value, flag, event_ndim in zip(values, flags, event_ndims):
            if isinstance(value, torch.Tensor):
                batch_rank = max(batch_rank, value.ndim - int(flag) - event_ndim)
        aligned = [
            pad_to(value, 1 + batch_rank + event_ndim) if flag else value
            for value, flag, event_ndim in zip(values, flags, event_ndims)
        ]
        return aligned, batch_rank

    def _to_batched_output(self, out):
        """Reshape a raw batched output to ``(n_chains, *value_shape)``."""
        n_chains = self.owner_model.n_chains
        out = torch.as_tensor(out)
        expected = getattr(self, "_ub_ndim", None)
        if expected is None:
            return out
        if out.ndim <= expected:
            # The output does not depend on the batched inputs.
            out = out.reshape(*([1] * (expected - out.ndim)), *out.shape)
            return out.unsqueeze(0).expand(n_chains, *out.shape)
        while out.ndim > expected + 1 and out.shape[1] == 1:
            out = out.squeeze(1)
        return out

    def batched_forward(self, input_values):
        """Value ``(n_chains, *value_shape)`` from batched/unbatched input values."""
        aligned, _ = self._align_batched(input_values, self._batched_flags())
        return self._to_batched_output(self.forward_func(*aligned))

    def batched_vjp(self, cotangent, input_values):
        """Batched counterpart of :meth:`vjp`: gradients with a leading chain dimension."""
        from ._batching import pad_to
        aligned, batch_rank = self._align_batched(input_values, self._batched_flags())
        expected = getattr(self, "_ub_ndim", None) or 0
        cotangent = pad_to(cotangent, 1 + max(batch_rank, expected))
        if self.vjp_func is not None:
            return self.vjp_func(cotangent, *aligned)
        locals_ = self.derivative_func(*aligned)
        grads = {}
        for inp in self.inputs:
            name = getattr(inp, "name", None)
            if name is None or name not in locals_ or name in grads:
                continue
            local = torch.as_tensor(locals_[name], dtype=cotangent.dtype, device=cotangent.device)
            grads[name] = cotangent * local
        return grads

    def derivative(self, name):
        return self.derivatives()[name]

    def derivatives(self):
        inputs = [self._get_constrained_value(input) for input in self.inputs]
        if self.derivative_func is not None:
            return self.derivative_func(*inputs)
        return self._dense_jacobians(inputs)

    def input_values(self):
        """Constrained values of ``inputs``, in order."""
        return [self._get_constrained_value(input) for input in self.inputs]

    def vjp(self, cotangent, input_values=None):
        """Gradients ``{input_name: cotangent^T J_input}`` (requires ``vjp_func``)."""
        if self.vjp_func is None:
            raise NotImplementedError(f"'{self.name}' has no vjp_func.")
        if input_values is None:
            input_values = self.input_values()
        return self.vjp_func(cotangent, *input_values)

    def _dense_jacobians(self, inputs):
        """Jacobians ``(output.numel(), input.numel())`` built row by row from ``vjp_func``."""
        output = self.forward_func(*inputs)
        flat = torch.zeros(output.numel(), dtype=output.dtype, device=output.device)
        names = [getattr(input, "name", None) for input in self.inputs]
        shapes = {name: torch.as_tensor(value).shape for name, value in zip(names, inputs) if name is not None}
        rows = {name: [] for name in shapes}
        for i in range(output.numel()):
            flat.zero_()
            flat[i] = 1
            grads = self.vjp_func(flat.reshape(output.shape), *inputs)
            for name, shape in shapes.items():
                grad = grads.get(name)
                if grad is None:
                    grad = torch.zeros(shape, dtype=output.dtype, device=output.device)
                else:
                    from ._model import _sum_to_shape
                    grad = _sum_to_shape(grad, shape)
                rows[name].append(grad.reshape(-1))
        result = {}
        for name, shape in shapes.items():
            if rows[name]:
                result[name] = torch.stack(rows[name], dim=0)
            else:
                result[name] = torch.zeros((0, shape.numel()), dtype=output.dtype, device=output.device)
        return result

    def _get_constrained_value(self, input):
        if isinstance(input, torch.Tensor):
            return input
        if hasattr(input, "name"):
            if input.name in self.owner_model.params:
                return self.owner_model.params[input.name].constrained_value
            elif input.name in getattr(self.owner_model, "enumerated_params", {}):
                return self.owner_model.enumerated_params[input.name].constrained_value
            elif input.name in self.owner_model.observed_params:
                return self.owner_model.observed_params[input.name].constrained_value
            elif input.name in self.owner_model.deterministic_params:
                return self.owner_model.deterministic_params[input.name].constrained_value
            elif input.name in self.owner_model.data:
                return self.owner_model.data[input.name].value
            raise KeyError(f"Parameter '{input.name}' not found in the active model.")
        raise TypeError(f"Parameter {input} has an unkown type.")


class VariationalParameter(_OperatorMixin):
    """A parameter of a variational distribution that is optimized by :func:`~BayesianDLL.Variational.bbvi`.

    Parameters
    ----------
    name : str
        Unique parameter name.
    value : float or Tensor
        Initial value of the parameter.
    min : float, default -inf
        Lower clamp bound for updates in constrained space.
    max : float, default inf
        Upper clamp bound for updates in constrained space.
    transform : Transform, optional
        Bijection whose ``forward`` maps the value to the unconstrained coordinate
        in which the optimizer takes its steps; ``IdentityTransform()`` by default.
        For a constrained value, choose a transform onto its support (e.g.
        :class:`~BayesianDLL.Distributions.LogTransform` for a scale).

    Notes
    -----
    ``value`` is converted to a tensor (float32 unless it already is a tensor)
    of at least one dimension.
    """

    def __init__(self, name, value, min=-float("inf"), max=float("inf"), transform=None):
        self.name = name
        self.min = min
        self.max = max
        value = torch.as_tensor(value, dtype=value.dtype if torch.is_tensor(value) else torch.float32)
        if value.ndim == 0:
            value = value.unsqueeze(0)

        if transform is None:
            from .Distributions._transforms import IdentityTransform
            self.transform = IdentityTransform()
        else:
            self.transform = transform

        self.value = value

    @property
    def unconstrained_value(self):
        """The coordinate in which the optimizer takes its steps."""
        return self.transform.forward(self.value)

    def unconstrained_grad(self, grad):
        """Convert a gradient w.r.t. ``value`` into one w.r.t. ``unconstrained_value``."""
        return grad * self.transform.derivative(self.unconstrained_value)

    def set_unconstrained_value(self, unconstrained_value):
        value = self.transform.inverse(unconstrained_value)
        self.set_new_value(value)

    def __repr__(self):
        return f"VariationalParameter {self.name}, value: {self.value}, limits: {(self.min, self.max)}"

    def set_new_value(self, value):
        # The parameter keeps its own dtype and device: gradient steps may be
        # computed in the model's precision (e.g. float64 for a float32 guide).
        value = torch.as_tensor(value).to(dtype=self.value.dtype, device=self.value.device).reshape(self.value.shape)
        self.value = torch.clamp(value, self.min, self.max)
