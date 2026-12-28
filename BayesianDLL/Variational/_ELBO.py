"""Monte Carlo estimates of the evidence lower bound and its gradient.

Guide semantics
---------------
A :class:`Guide` is a product of independent pieces: Gaussian
:class:`Group` objects over unconstrained coordinates, and hand-written
entries. A hand-written entry is a ``RandomParameter`` with the name of a
model latent whose distribution has :class:`VariationalParameter`
arguments. What an entry's value means depends on the support of its
distribution:

* A guide distribution on the whole real line (``Normal``, ``Cauchy``,
  ``Laplace``, ``StudentT``, ...) describes the latent's **unconstrained**
  value, i.e. the value the samplers work with (``log sigma`` for a positive
  ``sigma``). This is the common case.
* A guide distribution with a restricted support (``LogNormal``, ``Gamma``,
  ``Exponential``, ``Beta``, ...) describes the latent's **constrained**
  value. Its support must match the support of the model latent (e.g. a
  ``LogNormal`` guide for a ``HalfCauchy`` latent).
* A guide latent that is not a model latent is auxiliary. A guide
  ``DeterministicParameter`` named like a model latent gives that latent's
  constrained value as an elementwise function of one auxiliary latent,
  e.g. ``Exp("sigma", log_sigma)``.

In every case the ELBO is ``E_q[log p(theta, y) - log q(theta)]`` with both
densities taken with respect to the same variables: the guide variables
``u``. The model density is evaluated in the unconstrained space and
transformed with the Jacobian ``log|d eta / d u|`` of the map from ``u`` to
the unconstrained model value ``eta``, so ``log p`` and ``log q`` always
match.

Gradients
---------
:func:`estimate_elbo` evaluates the model's ``log p`` and its hand-written
gradient once per joint draw and sums the ``log q`` and log-Jacobians of all
pieces. Groups always use the reparameterisation trick. Hand-written guide
distributions with ``has_rsample`` use the reparameterisation trick;
the model gradient comes from the hand-written ``model.joint_grad_log_prob``
and is converted from the unconstrained to the guide variables with the
transform derivatives. Other guide distributions use the score-function
(REINFORCE) estimator with a baseline control variate (leave-one-out mean of
the other draws, or a running mean of earlier calls for ``n_samples=1``).
"""

import torch

from .._model import Model, _sum_to_shape
from ..Samplers._ancestral import draw_shaped


_BASELINE_DECAY = 0.9


def scaled_log_joint(model, scales=None):
    """``log p`` in the unconstrained space with observed or local-latent terms ``name`` scaled by ``scales[name]``."""
    log_p = model.model_log_prob()
    if not scales:
        return log_p
    for name, scale in scales.items():
        if name in model.observed_params:
            if model.n_chains is not None:
                val = model._elementwise_term(name)
                term = model._chain_total(val, model._term_is_batched(name))
            else:
                observed = model.observed_params[name]
                term = observed.distribution.log_pdf(observed.observed_values).sum()
            log_p = log_p + (scale - 1) * term
        elif name in model.params:
            parameter = model.params[name]
            if model.n_chains is not None:
                term = model._prior_term(parameter)
            else:
                term = parameter.distribution._log_prob_unconstrained(parameter.unconstrained_value)
            log_p = log_p + (scale - 1) * term
    return log_p


def scaled_log_joint_grad(model, names, scales=None, constrained_names=None):
    """Hand-written gradient of :func:`scaled_log_joint` w.r.t. the unconstrained (or ``constrained_names``) ``names``."""
    from .. import _batching

    names = list(names)
    constrained_set = set(constrained_names) if constrained_names else None
    if model.n_chains is not None and model._batch_mode == "loop":
        return model._loop_over_chains(lambda: scaled_log_joint_grad(model, names, scales, constrained_names=constrained_set))

    def _compute():
        if constrained_set and not model._enumeration_groups:
            grads = model._reverse_pass(names, constrained_names=constrained_set)
        else:
            grads = model.joint_grad_log_prob(names)
        if scales:
            by_scale = {}
            for name, scale in scales.items():
                by_scale.setdefault(scale, set()).add(name)
            for scale, terms in by_scale.items():
                extra = model._reverse_pass(names, active_terms=terms, constrained_names=constrained_set)
                for name in names:
                    grads[name] = grads[name] + (scale - 1) * extra[name]
        return grads

    if model.n_chains is not None:
        with _batching.batched_evaluation(model.n_chains):
            return _compute()
    return _compute()


def _set_guide_values(guide, values):
    saved = {name: guide.params[name].unconstrained_value for name in values}
    for name, value in values.items():
        guide.params[name].constrained_value = value
        guide.params[name].unconstrained_value = guide.params[name].distribution.transform.forward(value)
    return saved


def _restore_guide_values(guide, saved):
    for name, value in saved.items():
        guide.params[name].set_unconstrained_value(value)


def _derivative_of_source(deterministic, source, like):
    derivative = deterministic.derivative(source)
    derivative = torch.as_tensor(derivative, dtype=like.dtype, device=like.device)
    if derivative.shape != like.shape:
        if derivative.numel() == like.numel() and derivative.ndim <= like.ndim:
            return derivative.reshape(like.shape)
        raise NotImplementedError(f"The guide deterministic '{deterministic.name}' must be an elementwise function of its latent.")
    return derivative


def _draw_entry(name, distribution, n, shape):
    """Exact draws of the hand-written entry ``name``; a clear error when it has no sampler."""
    try:
        return draw_shaped(distribution, n, shape)
    except NotImplementedError:
        raise NotImplementedError(
            f"The guide entry '{name}' ({type(distribution).__name__}) has no exact sampler: its sample() is not "
            "implemented. A guide is only ever sampled exactly (never with MCMC), so without a sampler it cannot "
            "be fitted with score-function gradients, sampled, or summarised by Monte Carlo. Give the entry a "
            "distribution with a working sample()."
        ) from None


def _add_dict(table, key, value):
    table[key] = table[key] + value if key in table else value


class HandWrittenEntries:
    """The hand-written ``RandomParameter`` entries of a :class:`Guide`, as one piece of the ELBO estimator.

    ``plan`` (a validated ``_Plan``) says how each entry maps onto the model:
    a real-line entry gives the latent's unconstrained value, a
    support-matched entry its constrained value, and a guide deterministic
    named like a model latent its constrained value as a function of one
    auxiliary entry. Entries may also depend on deterministic encoder graphs
    built from ``Data`` and ``VariationalParameter`` objects (amortized VI).
    Entries with ``has_rsample`` use the reparameterisation trick; the others
    use the score function with the full ELBO sample as their learning signal
    (see :func:`estimate_elbo`). The entries are mutually independent and
    independent of the groups.
    """

    def __init__(self, guide, plan, model):
        self.guide = guide
        self.plan = plan
        self.model = model
        self._saved = {}
        self._vp_table = None
        self._vp_keys = {}
        self._build_vp_table()

    _supports_local_scales = True

    def _build_vp_table(self):
        table = {}
        by_id = {}
        keys = {}

        def register(owner_name, vp_name, vp):
            vp_id = id(vp)
            if vp_id in by_id:
                keys[(owner_name, vp_name)] = by_id[vp_id]
                return
            key = f"{owner_name}_{vp_name}"
            table[key] = vp
            by_id[vp_id] = key
            keys[(owner_name, vp_name)] = key

        for name in self.plan.active:
            for vp_name, vp in self.guide.params[name].distribution.variational_parameters.items():
                register(name, vp_name, vp)
        for det_name in self.plan.encoder_nodes:
            det = self.guide.deterministic_params[det_name]
            for vp_name, vp in getattr(det, "variational_parameters", {}).items():
                register(det_name, vp_name, vp)

        self._vp_table = table
        self._vp_keys = keys

    def variational_parameters(self):
        return dict(self._vp_table)

    def _scale_of(self, name, scales):
        if not scales:
            return 1.0
        target = self.plan.sources[name] if self.plan.modes[name] == "auxiliary" else name
        return float(scales.get(target, 1.0))

    def gradient_names(self):
        plan = self.plan
        return [
            plan.sources[name] if plan.modes[name] == "auxiliary" else name
            for name in plan.active if plan.reparametrized[name]
        ]

    def constrained_gradient_names(self):
        """Constrained-mode reparameterised latents whose transform is non-elementwise (e.g. simplex)."""
        plan = self.plan
        names = []
        for name in plan.active:
            if not plan.reparametrized[name] or plan.modes[name] != "constrained":
                continue
            param = self.model.params[name]
            if param.unconstrained_value.shape != param.constrained_value.shape:
                names.append(name)
        return names

    def draw(self, n, reparametrized=True):
        """Draw ``n`` values of every entry (with the sample derivatives when ``reparametrized``)."""
        from ._guide import _live_guide_shape

        plan, guide = self.plan, self.guide
        self._draws, self._dz, self._scores = {}, {}, []
        for name in plan.active:
            parameter = guide.params[name]
            shape = _live_guide_shape(parameter, self.model, plan.modes[name])
            if reparametrized and plan.reparametrized[name]:
                if hasattr(parameter.distribution, "rsample_vjp"):
                    self._draws[name] = _draw_entry(name, parameter.distribution, n, shape)
                    self._dz[name] = None
                    continue
                try:
                    self._draws[name], self._dz[name] = draw_shaped(parameter.distribution, n, shape, reparametrized=True)
                    continue
                except NotImplementedError:
                    plan.reparametrized[name] = False
            self._draws[name] = _draw_entry(name, parameter.distribution, n, shape)

    def to_model(self, i, jacobian=True, scales=None):
        """Unconstrained model values of draw ``i`` and ``log|d eta / d u|``.

        The guide values stay set (for the guide deterministics) until :meth:`release`.
        """
        plan, guide, model = self.plan, self.guide, self.model
        u = {name: self._draws[name][i] for name in plan.active}
        self._u = u
        self._saved = _set_guide_values(guide, u) if plan.targets else {}
        eta = {}
        log_jacobian = 0.0
        self._chain = {}  # d/du log|f'(u)| of the deterministic targets
        for name in plan.active:
            mode = plan.modes[name]
            scale = self._scale_of(name, scales)
            if mode == "unconstrained":
                eta[name] = u[name]
            elif mode == "constrained":
                transform = model.params[name].distribution.transform
                eta[name] = transform.forward(u[name])
                if jacobian:
                    log_jacobian = log_jacobian - scale * transform.log_abs_det_jacobian(eta[name])
        for target, (deterministic, source) in plan.targets.items():
            scale = self._scale_of(source, scales)
            transform = model.params[target].distribution.transform
            eta[target] = transform.forward(deterministic.constrained_value)
            if not jacobian:
                continue
            derivative = _derivative_of_source(deterministic, source, u[source])
            log_jacobian = log_jacobian + scale * (torch.log(derivative.abs()).sum() - transform.log_abs_det_jacobian(eta[target]))
            if plan.reparametrized[source]:
                # d/du log|f'(u)| by central differences of the hand-written
                # elementwise derivative f'.
                x = u[source]
                step = torch.finfo(x.dtype).eps ** (1 / 3) * (1 + x.abs())
                logs = []
                for sign in (1, -1):
                    _set_guide_values(guide, {source: x + sign * step})
                    logs.append(torch.log(_derivative_of_source(deterministic, source, x).abs()))
                _set_guide_values(guide, {source: x})
                self._chain[source] = (logs[0] - logs[1]) / (2 * step)
        return eta, log_jacobian

    def in_model(self, i, model_grads, scales=None):
        """Transform derivatives that need the model set to draw ``i`` (called inside the model context)."""
        plan, model = self.plan, self.model
        self._eta_derivatives = {}
        direct_constrained = set(self.constrained_gradient_names())
        for name in plan.active:
            if not plan.reparametrized[name] or plan.modes[name] == "unconstrained":
                continue
            target = name if plan.modes[name] == "constrained" else plan.sources[name]
            if target in direct_constrained:
                self._eta_derivatives[name] = (model_grads[target], None)
                continue
            scale = self._scale_of(name, scales)
            transform = model.params[target].distribution.transform
            eta_value = model.params[target].unconstrained_value
            jacobian = transform.derivative(eta_value)
            if jacobian.shape != eta_value.shape:
                raise NotImplementedError(
                    f"Reparameterised gradients of a constrained-space guide for '{target}' need an elementwise transform."
                )
            self._eta_derivatives[name] = (model_grads[target] - scale * transform.grad_log_abs_det_jacobian(eta_value), jacobian)
        self._derivatives = {
            source: _derivative_of_source(deterministic, source, self._u[source])
            for deterministic, source in plan.targets.values()
        }

    def release(self, i):
        """Restore the guide values set by :meth:`to_model`."""
        if self._saved:
            _restore_guide_values(self.guide, self._saved)
        self._saved = {}

    def log_q(self, i, scales=None):
        log_q = 0.0
        for name in self.plan.active:
            scale = self._scale_of(name, scales)
            log_q = log_q + scale * self.guide.params[name].distribution.log_pdf(self._u[name]).sum()
        return log_q

    def _backprop_encoder(self, cotangents):
        """Reverse VJP pass through amortized deterministic encoder nodes into their VariationalParameters."""
        encoder_set = set(self.plan.encoder_nodes)
        vp_grads = {}
        for det_name in reversed(self.plan.encoder_nodes):
            if det_name not in cotangents:
                continue
            deterministic = self.guide.deterministic_params[det_name]
            bar = cotangents[det_name]
            if getattr(deterministic, "vjp_func", None) is not None:
                input_values = deterministic.input_values()
                input_grads = deterministic.vjp(bar, input_values)
                for inp, value in zip(deterministic.inputs, input_values):
                    inp_name = getattr(inp, "name", None)
                    if inp_name in encoder_set and inp_name in input_grads:
                        _add_dict(cotangents, inp_name, _sum_to_shape(input_grads[inp_name], value.shape))
                        input_grads.pop(inp_name)
            else:
                local = deterministic.derivatives()
                for inp in deterministic.inputs:
                    inp_name = getattr(inp, "name", None)
                    if inp_name in encoder_set and inp_name in local:
                        derivative = torch.as_tensor(local[inp_name], dtype=bar.dtype, device=bar.device)
                        target_shape = self.guide.deterministic_params[inp_name].constrained_value.shape
                        if derivative.ndim == 2 and derivative.shape != bar.shape and derivative.shape[0] == bar.numel():
                            _add_dict(cotangents, inp_name, (bar.reshape(-1) @ derivative).reshape(target_shape))
                        else:
                            _add_dict(cotangents, inp_name, _sum_to_shape(bar * derivative, target_shape))
            variational_vjp = getattr(deterministic, "variational_vjp", None)
            if variational_vjp is not None:
                for vp_name, grad in variational_vjp(bar).items():
                    key = self._vp_keys[(det_name, vp_name)]
                    _add_dict(vp_grads, key, grad)
        return vp_grads

    def accumulate(self, i, model_grads, grads, scales=None):
        """Add the pathwise gradients of draw ``i`` to ``grads``; record the score terms."""
        plan, u = self.plan, self._u
        encoder_set = set(plan.encoder_nodes)
        encoder_cotangents = {}
        for name in plan.active:
            distribution = self.guide.params[name].distribution
            scale = self._scale_of(name, scales)
            param_grads = distribution.log_pdf_param_grads(u[name])
            if not plan.reparametrized[name]:
                score_entry = {}
                for vp_name, vp in distribution.variational_parameters.items():
                    key = self._vp_keys[(name, vp_name)]
                    _add_dict(score_entry, key, scale * _sum_to_shape(param_grads[vp.name], vp.value.shape))
                if encoder_set:
                    score_cotangents = {}
                    for parent in distribution.parameters:
                        if parent in encoder_set and parent in param_grads:
                            p_shape = self.guide.deterministic_params[parent].constrained_value.shape
                            _add_dict(score_cotangents, parent, _sum_to_shape(scale * param_grads[parent], p_shape))
                    if score_cotangents:
                        for key, grad in self._backprop_encoder(score_cotangents).items():
                            _add_dict(score_entry, key, grad)
                self._scores.append((i, score_entry))
                continue
            mode = plan.modes[name]
            if mode == "unconstrained":
                grad_u = model_grads[name]
            elif mode == "constrained":
                outer, jacobian = self._eta_derivatives[name]
                grad_u = outer if jacobian is None else outer / jacobian
            else:
                outer, jacobian = self._eta_derivatives[name]
                grad_u = outer * self._derivatives[name] / jacobian + scale * self._chain[name]
            grad_u = grad_u.reshape(u[name].shape) - scale * distribution.log_pdf_grad(u[name])
            vjp_grads = distribution.rsample_vjp(grad_u, u[name]) if hasattr(distribution, "rsample_vjp") else None
            for vp_name, vp in distribution.variational_parameters.items():
                key = self._vp_keys[(name, vp_name)]
                grad = -scale * _sum_to_shape(param_grads[vp.name], vp.value.shape)
                if vjp_grads is not None:
                    if vp.name in vjp_grads:
                        grad = grad + _sum_to_shape(vjp_grads[vp.name], vp.value.shape)
                elif vp.name in self._dz[name]:
                    grad = grad + _sum_to_shape(grad_u * self._dz[name][vp.name][i], vp.value.shape)
                grads[key] = grads[key] + grad
            if encoder_set:
                for parent in distribution.parameters:
                    if parent not in encoder_set:
                        continue
                    p_shape = self.guide.deterministic_params[parent].constrained_value.shape
                    grad = -scale * param_grads[parent] if parent in param_grads else torch.zeros_like(u[name])
                    if vjp_grads is not None:
                        if parent in vjp_grads:
                            grad = grad + vjp_grads[parent]
                    elif parent in self._dz[name]:
                        grad = grad + grad_u * self._dz[name][parent][i]
                    _add_dict(encoder_cotangents, parent, _sum_to_shape(grad, p_shape))
        if encoder_cotangents:
            for key, grad in self._backprop_encoder(encoder_cotangents).items():
                grads[key] = grads[key] + grad

    def score_terms(self):
        """``[(i, {key: d log q / d parameter})]`` of the score-function entries."""
        return self._scores


def _prior_terms(model):
    """The latents whose prior terms form ``log p(theta)`` (latents inside an enumeration group excluded)."""
    grouped = model._enumeration_group_of
    return [parameter for name, parameter in model.params.items() if name not in grouped]


def estimate_elbo(model, pieces, n_samples, scales=None, baseline_owner=None, kl_weight=1.0):
    """Monte Carlo ELBO and its gradient for a guide made of independent ``pieces``.

    Every piece (a :class:`Group` or the :class:`HandWrittenEntries`)
    implements ``draw(n)``, ``to_model(i)`` (its unconstrained model values
    and log-Jacobian), ``log_q(i)`` and ``accumulate(i, model_grads, grads)``
    (its gradient step). For each joint draw the model's ``log p`` and its
    hand-written gradient are evaluated **once**, and the ``log q`` and
    log-Jacobians of all pieces are summed. Reparameterised pieces add their
    pathwise gradients; score-function entries use the full ELBO sample
    minus a baseline (leave-one-out mean of the other draws, or a running
    mean of earlier calls stored on ``baseline_owner`` when
    ``n_samples=1``) as their learning signal.

    **KL annealing.** With ``0 < kl_weight = w < 1`` the gradient is that of
    the annealed objective

    ``E_q[log p(y | theta) + w (log p(theta) + log|d eta / d u| - log q(u))]``,

    where ``log p(theta)`` is the sum of the latents' prior terms in the
    unconstrained space (an enumeration group's log marginal counts as
    likelihood) and ``log p(y | theta)`` everything else, including the
    minibatch scaling. It equals ``w`` times the ELBO of the model whose
    likelihood is raised to the power ``1 / w``, which is how it is computed:
    the pieces receive the tempered ``log p`` and its gradient
    ``grad log p(theta) + grad log p(y | theta) / w``, and their pathwise
    gradients are multiplied by ``w``; the score-function signal is the
    annealed sample. The prior gradient takes one extra reverse pass over the
    prior terms. The returned value is always the ELBO estimate
    (``kl_weight = 1``) of the same draws.
    """
    annealed = kl_weight != 1
    if annealed:
        if not 0 < kl_weight <= 1:
            raise ValueError(f"kl_weight must be in (0, 1], got {kl_weight}.")
        prior_parameters = _prior_terms(model)
        prior_names = {parameter.name for parameter in prior_parameters}
    grads = {}
    for piece in pieces:
        for key, parameter in piece.variational_parameters().items():
            if key in grads:
                raise ValueError(f"Two parts of the guide use the variational parameter name '{key}'.")
            grads[key] = torch.zeros_like(parameter.value)
    for piece in pieces:
        piece.draw(n_samples)
    names = []
    constrained_names = set()
    for piece in pieces:
        names += [name for name in piece.gradient_names() if name not in names]
        if hasattr(piece, "constrained_gradient_names"):
            constrained_names.update(piece.constrained_gradient_names())

    can_compile = bool(names) and not constrained_names and not annealed and not model._enumeration_groups
    all_group_pieces = all(type(p).__name__ == "Group" for p in pieces)

    # Fast path for multi-sample BBVI with Gaussian/delta Group pieces:
    # evaluate all n_samples draws in a single batched compiled pass.
    if can_compile and all_group_pieces and n_samples > 1:
        if not model._compiled:
            model.compile()
        scales_key = tuple(sorted((k, float(v)) for k, v in (scales or {}).items()))
        b_key = ("elbo_batched", tuple(names), scales_key, n_samples)
        b_entry = model._compiled_evaluators.get(b_key)
        b_eval = None
        if b_entry is None:
            model._compiled_evaluators[b_key] = "seen"
        elif b_entry == "seen":
            from .._compiled import CompiledEvaluator
            b_eval = CompiledEvaluator(
                model,
                names,
                list(model.params.values()) + list(model.enumerated_params.values()),
                list(model.observed_params.values()),
                scales=scales,
                packed=False,
                batched=True,
            )
            model._compiled_evaluators[b_key] = b_eval
        else:
            b_eval = b_entry

        if b_eval is not None and not b_eval._ext_params:
            etas = []
            for i in range(n_samples):
                eta_i = {}
                for piece in pieces:
                    values_i, _ = piece.to_model(i)
                    eta_i.update(values_i)
                etas.append(eta_i)
            if all(len(e) == len(names) for e in etas):
                stacked = tuple(torch.stack([e[n] for e in etas], dim=0) for n in names)
                b_res = b_eval(*stacked)
                if b_res is not None:
                    lp_vec, b_grads = b_res
                    values_b = []
                    for i in range(n_samples):
                        log_q_i = 0.0
                        for piece in pieces:
                            log_q_i = log_q_i + piece.log_q(i)
                        values_b.append(lp_vec[i] - log_q_i)
                        sample_grads = {n: b_grads[n][i] for n in names}
                        for piece in pieces:
                            piece.accumulate(i, sample_grads, grads)
                    for key in grads:
                        grads[key] = grads[key] / n_samples
                    return sum(values_b) / n_samples, grads

    compiled_eval = None
    if can_compile:
        if not model._compiled:
            model.compile()
        scales_key = tuple(sorted((k, float(v)) for k, v in (scales or {}).items()))
        comp_key = ("elbo", tuple(names), scales_key)
        entry = model._compiled_evaluators.get(comp_key)
        if entry is None:
            # Wait one call before compiling so one-shot estimate_elbo calls don't pay trace overhead.
            model._compiled_evaluators[comp_key] = "seen"
        elif entry == "seen":
            from .._compiled import CompiledEvaluator
            compiled_eval = CompiledEvaluator(
                model,
                names,
                list(model.params.values()) + list(model.enumerated_params.values()),
                list(model.observed_params.values()),
                scales=scales,
                packed=False,
                batched=False,
            )
            model._compiled_evaluators[comp_key] = compiled_eval
        else:
            compiled_eval = entry

    values, signals = [], []
    for i in range(n_samples):
        eta, log_jacobian = {}, 0.0
        try:
            for piece in pieces:
                if getattr(piece, "_supports_local_scales", False):
                    values_i, jacobian_i = piece.to_model(i, scales=scales)
                else:
                    values_i, jacobian_i = piece.to_model(i)
                eta.update(values_i)
                log_jacobian = log_jacobian + jacobian_i

            compiled_res = None
            if (
                all_group_pieces
                and compiled_eval is not None
                and not compiled_eval._ext_params
                and len(eta) == len(names)
            ):
                compiled_res = compiled_eval(*(eta[n] for n in names))
            if compiled_res is not None:
                log_p, model_grads = compiled_res
                tempered = log_p
            else:
                with model.temporarily_set_many(eta), model._cached_forward():
                    if (
                        compiled_eval is not None
                        and not compiled_eval._ext_params
                        and len(eta) == len(names)
                    ):
                        compiled_res = compiled_eval(*(eta[n] for n in names))
                    if compiled_res is not None:
                        log_p, model_grads = compiled_res
                    elif names and not scales and not constrained_names:
                        log_p, model_grads = model.log_prob_and_grad(names)
                    else:
                        log_p = scaled_log_joint(model, scales)
                        model_grads = scaled_log_joint_grad(model, names, scales, constrained_names=constrained_names) if names else {}
                    tempered = log_p
                    if annealed:
                        # log p(theta) + log p(y | theta) / w and its gradient,
                        # scaling local latent prior terms consistently with scales.
                        log_prior = model._log_prob_of_terms(prior_parameters, [])
                        for name, scale in (scales or {}).items():
                            if name in prior_names:
                                param = model.params[name]
                                log_prior = log_prior + (scale - 1) * param.distribution._log_prob_unconstrained(param.unconstrained_value)
                        tempered = log_prior + (log_p - log_prior) / kl_weight
                        if names:
                            prior_grads = model._reverse_pass(names, active_terms=prior_names, constrained_names=constrained_names)
                            if scales:
                                by_scale = {}
                                for name, scale in scales.items():
                                    if name in prior_names:
                                        by_scale.setdefault(scale, set()).add(name)
                                for scale, terms in by_scale.items():
                                    extra = model._reverse_pass(names, active_terms=terms, constrained_names=constrained_names)
                                    for name in names:
                                        prior_grads[name] = prior_grads[name] + (scale - 1) * extra[name]
                            model_grads = {
                                name: prior_grads[name] + (model_grads[name] - prior_grads[name]) / kl_weight
                                for name in names
                            }
                    for piece in pieces:
                        if getattr(piece, "_supports_local_scales", False):
                            piece.in_model(i, model_grads, scales=scales)
                        else:
                            piece.in_model(i, model_grads)
        finally:
            for piece in pieces:
                piece.release(i)
        log_q = 0.0
        for piece in pieces:
            if getattr(piece, "_supports_local_scales", False):
                log_q = log_q + piece.log_q(i, scales=scales)
            else:
                log_q = log_q + piece.log_q(i)
        values.append(log_p + log_jacobian - log_q)
        signals.append(kl_weight * (tempered + log_jacobian - log_q) if annealed else values[-1])
        for piece in pieces:
            if getattr(piece, "_supports_local_scales", False):
                piece.accumulate(i, model_grads, grads, scales=scales)
            else:
                piece.accumulate(i, model_grads, grads)

    total = sum(values) / n_samples
    if annealed:
        for key in grads:
            grads[key] = kl_weight * grads[key]

    scores = [term for piece in pieces for term in piece.score_terms()]
    if scores:
        detached = torch.stack([torch.as_tensor(v).detach().reshape(()) for v in signals])
        if n_samples > 1:
            baselines = (detached.sum() - detached) / (n_samples - 1)
        else:
            previous = getattr(baseline_owner, "_reinforce_baseline", None)
            baselines = torch.full_like(detached, 0.0 if previous is None else previous)
            if baseline_owner is not None:
                baseline_owner._reinforce_baseline = detached.mean().item() if previous is None else (
                    _BASELINE_DECAY * previous + (1 - _BASELINE_DECAY) * detached.mean().item()
                )
        for i, score in scores:
            advantage = detached[i] - baselines[i]
            for key, grad in score.items():
                grads[key] = grads[key] + advantage * grad

    for key in grads:
        grads[key] = grads[key] / n_samples
    return total, grads


def elbo(model: Model, guide, n_samples=1):
    """Monte Carlo ELBO and its gradient w.r.t. the guide's variational parameters.

    Returns ``(elbo, grads)`` with ``grads[key]`` the gradient of the ELBO (to
    be *maximised*) w.r.t. the VariationalParameter ``key`` of
    ``guide.variational_parameters()``. See the module docstring for how
    guide values map onto the model latents.
    """
    return guide._elbo(model, n_samples)
