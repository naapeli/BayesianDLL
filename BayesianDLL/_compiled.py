"""Flat TorchScript-compiled evaluator for pure-PyTorch log density and gradients.

Compiles the existing hand-written VJP engine (``Model._value_and_grad_of_terms``
or ``scaled_log_joint`` / ``scaled_log_joint_grad``) into a flat C++ TorchScript
graph via ``torch.jit.trace``. There is no second implementation of any
distribution, transform, or deterministic block: every model that executes
branch-free PyTorch tensor operations automatically gets a compiled evaluator,
and any model with dynamic/data-dependent control flow (e.g. Kalman filters with
missingness, enumerated discrete latents, custom Python branches) transparently
falls back to the eager Tier 1 path.

Safety invariants
-----------------
1. **Dynamic inputs are never frozen**: external parameters (other blocks in
   multi-block Gibbs), ``Data`` tensors, and ``ObservedParameter`` tensors are
   passed as explicit traced inputs, so minibatching, ``Data.set_value``, and
   multi-block updates work without stale constants.
2. **Model state is never polluted**: all parameter values, data values, and
   deterministic caches are saved before tracing and restored in a ``finally``
   block so no dead tracer tensors leak into the model.
3. **Ironclad multi-point parity check**: right after tracing, the compiled
   graph is verified against the eager evaluator at three distinct random probe
   points (including sign-flipped and scaled perturbations) using an isolated
   ``torch.Generator`` (global RNG is untouched). Any mismatch disables
   compilation cleanly for that signature.
4. **Runtime numerical fallback**: any runtime numerical error or non-finite
   output returns ``None`` so the caller runs the exact eager guarded path
   (handling e.g. GP Cholesky jitter escalation or per-chain failure isolation).
"""

from __future__ import annotations

import warnings
import torch


_NUMERICAL_ERRORS = (ValueError, RuntimeError, OverflowError, ZeroDivisionError)

# Distribution classes with iterative / data-dependent Python control flow that
# should skip tracing upfront instead of spending time tracing and failing parity.
_UNTRACEABLE_TYPE_NAMES = frozenset({
    "SARIMA",
    "TimeSeries",
    "StateSpace",
    "HMM",
    "GARCH",
    "VAR",
})

_MAX_COMPILED_SHAPES = 4


def _clear_det_caches(model):
    for det in model.deterministic_params.values():
        if hasattr(det, "_batched_cache"):
            det._batched_cache = None
        if hasattr(det, "_batched_raw_cache"):
            det._batched_raw_cache = None
        if hasattr(det, "_unbatched_cache"):
            det._unbatched_cache = None
        det.__dict__.pop("_last_batched_pieces", None)
        det.__dict__.pop("_basis_cache", None)


def _is_traceable_model(model, param_names, random_terms, observed_terms):
    if getattr(model, "_enumeration_groups", None):
        return False
    if model.n_chains is not None and model._batch_mode == "loop":
        return False
    for name in param_names:
        param = model.params.get(name)
        if param is None or not param.distribution.state_space.is_continuous():
            return False
    for term in list(random_terms) + list(observed_terms):
        dist = term.distribution
        if getattr(dist, "_no_jit", False):
            return False
        if getattr(dist, "variational_parameters", None):
            return False
        for cls in type(dist).__mro__:
            if cls.__name__ in _UNTRACEABLE_TYPE_NAMES:
                return False
    return True


def _probe_matches(lp_tr, g_tr, lp_ref, g_ref):
    lp_fin_tr = torch.isfinite(lp_tr)
    lp_fin_ref = torch.isfinite(lp_ref)
    if not torch.equal(lp_fin_tr, lp_fin_ref):
        return False, False
    if isinstance(g_tr, tuple):
        for a, b in zip(g_tr, g_ref):
            fa, fb = torch.isfinite(a), torch.isfinite(b)
            if not torch.equal(fa, fb):
                return False, False
            if bool(fa.any()) and not torch.allclose(a[fa], b[fb], rtol=1e-4, atol=1e-5):
                return False, False
        all_finite = bool(lp_fin_ref.all()) and all(bool(torch.isfinite(b).all()) for b in g_ref)
    else:
        fa, fb = torch.isfinite(g_tr), torch.isfinite(g_ref)
        if not torch.equal(fa, fb):
            return False, False
        if bool(fa.any()) and not torch.allclose(g_tr[fa], g_ref[fb], rtol=1e-4, atol=1e-5):
            return False, False
        all_finite = bool(lp_fin_ref.all()) and bool(fb.all())
    if bool(lp_fin_ref.any()) and not torch.allclose(lp_tr[lp_fin_ref], lp_ref[lp_fin_ref], rtol=1e-4, atol=1e-5):
        return False, False
    return True, all_finite


class CompiledEvaluator:
    """Lazily compiles and caches a TorchScript evaluator for a model block or VI step.

    Parameters
    ----------
    model : Model
        Compiled model instance.
    param_names : sequence of str
        Ordered names of the unconstrained parameters differentiated w.r.t.
    random_terms, observed_terms : sequence
        Log-density terms included in the evaluation.
    nodes : set of str, optional
        Optional active-node filter for gradients (``Model.block_terms``).
    scales : dict[str, float], optional
        Optional minibatch term scales (for ``bbvi`` / ``SGMCMC``).
    packed : bool, default True
        When ``True``, primary input is a flat vector ``theta`` of shape
        ``(C, D)`` (batched) or ``(D,)`` (unbatched) and output is ``(lp, grad)``.
        When ``False``, primary inputs are individual unconstrained parameter
        tensors and output is ``(lp, *grad_tensors)``.
    slices : dict, optional
        Required when ``packed=True``: ``{name: (start, end, unbatched_shape)}``.
    batched : bool, default False
        Whether the evaluator operates on batched ``(C, ...)`` chain tensors.
    """

    def __init__(
        self,
        model,
        param_names,
        random_terms,
        observed_terms,
        *,
        nodes=None,
        scales=None,
        packed=True,
        slices=None,
        batched=False,
    ):
        self.model = model
        self.param_names = tuple(param_names)
        self.random_terms = tuple(random_terms)
        self.observed_terms = tuple(observed_terms)
        self.nodes = nodes
        self.scales = dict(scales) if scales else None
        self.packed = packed
        self.slices = slices
        self.batched = batched

        param_set = set(self.param_names)
        self._ext_params = tuple(p for n, p in model.params.items() if n not in param_set)
        self._data_nodes = tuple(model.data.values())
        # Only track ObservedParameters that hold a raw tensor directly; those
        # backed by a Data node already flow through _data_nodes without
        # overwriting the Data link.
        self._obs_nodes = tuple(
            o for o in self.observed_terms if isinstance(o._observed_values, torch.Tensor)
        )

        self._disabled = (
            not self.param_names
            or not _is_traceable_model(model, self.param_names, self.random_terms, self.observed_terms)
        )
        # Map signature -> compiled ScriptFunction (or None if that signature failed parity)
        self._cache: dict = {}

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_cache"] = {}
        return state

    def _collect_extras(self):
        ext_vals = [p.unconstrained_value for p in self._ext_params]
        data_vals = [d._value for d in self._data_nodes]
        obs_vals = [o._observed_values for o in self._obs_nodes]
        return ext_vals, data_vals, obs_vals

    def _signature(self, primary_tensors, ext_vals, data_vals, obs_vals):
        ref = primary_tensors[0]
        return (
            tuple(t.shape for t in primary_tensors),
            tuple(t.shape for t in ext_vals),
            tuple(t.shape for t in data_vals),
            tuple(t.shape for t in obs_vals),
            ref.dtype,
            ref.device,
        )

    def _compile(self, sig, primary_tensors, ext_vals, data_vals, obs_vals):
        model = self.model
        if self.batched and model.n_chains is None:
            # Enter a temporary batched context for tracing (e.g. batched BBVI MC draws).
            n_batch = primary_tensors[0].shape[0]
            if not self.packed:
                init_vals = {n: t.detach().clone() for n, t in zip(self.param_names, primary_tensors)}
                for p, v in zip(self._ext_params, ext_vals):
                    init_vals[p.name] = v.detach().clone()
            else:
                init_vals = None
            try:
                with model.batched(n_batch, values=init_vals):
                    if model._batch_mode == "loop":
                        self._cache[sig] = None
                        return None
                    ext_b = [p.unconstrained_value for p in self._ext_params]
                    return self._compile(sig, primary_tensors, ext_b, data_vals, obs_vals)
            except Exception:
                self._cache[sig] = None
                return None

        n_prim = len(primary_tensors)
        n_ext = len(ext_vals)
        n_data = len(data_vals)
        n_obs = len(obs_vals)
        n_chains = model.n_chains if self.batched else None
        ref_dtype = primary_tensors[0].dtype
        ref_device = primary_tensors[0].device

        # Verify all extras are tensors (otherwise skip compilation safely)
        all_extras = ext_vals + data_vals + obs_vals
        if not all(isinstance(t, torch.Tensor) for t in all_extras):
            self._cache[sig] = None
            return None

        def bind_inputs(args):
            prim = args[:n_prim]
            idx = n_prim
            if n_ext:
                for p, v in zip(self._ext_params, args[idx:idx + n_ext]):
                    p.set_unconstrained_value(v)
                idx += n_ext
            if n_data:
                for d, v in zip(self._data_nodes, args[idx:idx + n_data]):
                    d._value = v
                idx += n_data
            if n_obs:
                for o, v in zip(self._obs_nodes, args[idx:idx + n_obs]):
                    o._observed_values = v
            if self.packed:
                theta = prim[0]
                if self.batched:
                    for name, (start, end, shape) in self.slices.items():
                        model.params[name].set_unconstrained_value(theta[:, start:end].reshape(n_chains, *shape))
                else:
                    for name, (start, end, shape) in self.slices.items():
                        model.params[name].set_unconstrained_value(theta[start:end].reshape(shape))
            else:
                for name, v in zip(self.param_names, prim):
                    model.params[name].set_unconstrained_value(v)

        def eval_core(*args):
            bind_inputs(args)
            if self.scales:
                from .Variational._ELBO import scaled_log_joint, scaled_log_joint_grad
                with model._cached_forward():
                    lp = scaled_log_joint(model, self.scales)
                    grads = scaled_log_joint_grad(model, self.param_names, self.scales)
            else:
                lp, grads = model._value_and_grad_of_terms(
                    self.param_names,
                    self.random_terms,
                    self.observed_terms,
                    nodes=self.nodes,
                )
            if self.packed:
                if self.batched:
                    flat = torch.cat([grads[n].reshape(n_chains, -1) for n in self.param_names], dim=1)
                    lp_out = torch.as_tensor(lp, dtype=ref_dtype, device=ref_device).expand(n_chains)
                else:
                    flat = torch.cat([grads[n].reshape(-1) for n in self.param_names], dim=0)
                    lp_out = torch.as_tensor(lp, dtype=ref_dtype, device=ref_device)
                return lp_out, flat
            lp_out = torch.as_tensor(lp, dtype=ref_dtype, device=ref_device)
            if self.batched:
                lp_out = lp_out.expand(n_chains)
            return (lp_out, *(grads[n] for n in self.param_names))

        # Save complete model state before tracing and probing
        saved_params = {
            n: (p.unconstrained_value, p.constrained_value) for n, p in model.params.items()
        }
        saved_data = [d._value for d in self._data_nodes]
        saved_obs = [o._observed_values for o in self._obs_nodes]
        saved_fcache = getattr(model, "_forward_cache", None)

        def restore_state():
            for n, (u, c) in saved_params.items():
                p = model.params[n]
                p.unconstrained_value = u
                p.constrained_value = c
            for d, v in zip(self._data_nodes, saved_data):
                d._value = v
            for o, v in zip(self._obs_nodes, saved_obs):
                o._observed_values = v
            model._forward_cache = saved_fcache
            _clear_det_caches(model)

        gen = torch.Generator(device=ref_device)
        gen.manual_seed(123456789)

        # Build well-conditioned interior example inputs for tracing so an
        # extreme trial proposal (e.g. during NUTS step-size search) never
        # poisons tracing or parity probes with overflow / NaN.
        def _safe_base(t):
            if not t.is_floating_point():
                return t.detach()
            t_d = t.detach()
            if not bool(torch.isfinite(t_d).all()):
                return 0.1 * torch.randn(t_d.shape, dtype=t_d.dtype, device=t_d.device, generator=gen)
            return t_d.clamp(-2.0, 2.0)

        trace_prim = tuple(_safe_base(t) for t in primary_tensors)
        example_inputs = trace_prim + tuple(t.detach() for t in all_extras)
        traced = None
        try:
            model._forward_cache = None
            _clear_det_caches(model)
            with torch.no_grad(), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                traced = torch.jit.trace(eval_core, example_inputs, check_trace=False)
        except Exception:
            restore_state()
            self._cache[sig] = None
            return None
        finally:
            restore_state()

        # Verify parity on 3 distinct randomized probes using an isolated RNG
        try:
            probe_specs = (
                (1.0, 0.29),
                (-0.71, 0.43),
                (1.15, 0.61),
            )
            finite_probes = 0
            with torch.no_grad():
                for mult, noise in probe_specs:
                    for scale_factor in (1.0, 0.2):
                        prim_p = tuple(
                            mult * t + (noise * scale_factor) * torch.randn(t.shape, dtype=t.dtype, device=t.device, generator=gen)
                            for t in trace_prim
                        )
                        probe = prim_p + example_inputs[n_prim:]
                        try:
                            model._forward_cache = None
                            _clear_det_caches(model)
                            ref_out = eval_core(*probe)
                            tr_out = traced(*probe)
                        except _NUMERICAL_ERRORS:
                            if scale_factor > 0.2:
                                continue
                            # Both should fail or non-finite; if eager threw and traced didn't, reject
                            self._cache[sig] = None
                            return None
                        finally:
                            restore_state()

                        lp_ref, g_ref = (ref_out[0], ref_out[1]) if self.packed else (ref_out[0], ref_out[1:])
                        lp_tr, g_tr = (tr_out[0], tr_out[1]) if self.packed else (tr_out[0], tr_out[1:])
                        ok, all_fin = _probe_matches(lp_tr, g_tr, lp_ref, g_ref)
                        if not ok:
                            self._cache[sig] = None
                            return None
                        if all_fin:
                            finite_probes += 1
                            break
                        if scale_factor > 0.2:
                            continue
            if finite_probes < 2:
                self._cache[sig] = None
                return None
        except Exception:
            restore_state()
            self._cache[sig] = None
            return None

        self._cache[sig] = traced
        return traced

    def __call__(self, *primary_tensors):
        """Evaluate the compiled graph, or return ``None`` to fall back to eager."""
        if self._disabled or (self.batched and self.model._batch_mode == "loop"):
            return None
        ext_vals, data_vals, obs_vals = self._collect_extras()
        sig = self._signature(primary_tensors, ext_vals, data_vals, obs_vals)
        traced = self._cache.get(sig, False)
        if traced is False:
            if len(self._cache) >= _MAX_COMPILED_SHAPES:
                return None
            traced = self._compile(sig, primary_tensors, ext_vals, data_vals, obs_vals)
        if traced is None:
            return None

        try:
            with torch.no_grad():
                out = traced(*primary_tensors, *ext_vals, *data_vals, *obs_vals)
        except _NUMERICAL_ERRORS:
            return None

        if self.packed:
            lp, grad = out
            if not (bool(torch.isfinite(lp).all()) and bool(torch.isfinite(grad).all())):
                return None
            return lp, grad

        lp = out[0]
        grads = out[1:]
        if not bool(torch.isfinite(lp).all()):
            return None
        for g in grads:
            if not bool(torch.isfinite(g).all()):
                return None
        return lp, {name: g for name, g in zip(self.param_names, grads)}
