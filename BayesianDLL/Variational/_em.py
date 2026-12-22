"""Expectation-Maximisation (EM) for latent-variable models.

Supports Stochastic Approximation EM (``"saem"``), Monte Carlo EM (``"mc"``),
and Variational EM (``"variational"``).
"""

from collections.abc import Iterable, Mapping
import math
import warnings

import networkx as nx
import torch

from .._model import Model, _sum_to_shape
from .._parameters import RandomParameter, VariationalParameter
from ..Distributions._distributions import Bernoulli, Categorical
from ..Distributions._resolve import resolve
from ..Distributions._state_space import DiscreteRange
from ..Samplers._Metropolis import FiniteGibbs, has_finite_support
from ..Samplers._NUTS import NUTS
from ..Samplers._sample import (
    SamplingBlock,
    _VALID_SAMPLERS,
    _filter_sampler_params,
    _gaussian_prior_error,
    _normalize_sampler_name,
    _partition_ess_blocks,
)
from ._guide import BaseGuide, Guide, _bounds_are_constant
from ._Variational import bbvi


_VALID_EM_METHODS = frozenset({"saem", "mc", "variational"})
_NUMERICAL_ERRORS = (ValueError, RuntimeError, OverflowError, ZeroDivisionError)
_FACTORISATION_PROBE_SEED = 20261116
_FACTORISATION_N_PROBES = 2


class EMResult(Mapping):
    """The result of :func:`em`: a read-only mapping from global parameter names to their estimates.

    ``result["slope"]``, ``result.keys()``, ``result.items()``, ``len(result)``
    and iteration all refer to the estimated global parameters (and global
    deterministic nodes).

    Attributes
    ----------
    params : dict[str, torch.Tensor]
        Constrained estimates of the global parameters (and global deterministic nodes).
    latents : dict[str, torch.Tensor]
        Final E-step posterior draws for each latent variable, of shape
        ``(n_draws, *shape)`` in constrained space.
    latent_means : dict[str, torch.Tensor]
        Posterior mean of the final E-step draws for each latent variable.
    history : list[float]
        Objective recorded every ``callback_frequency`` iterations (expected
        complete-data log joint for ``"saem"``/``"mc"``; ELBO for ``"variational"``).
    log_prob : float
        Final objective value at the returned global parameter estimates.
    method : str
        EM variant used (``"saem"``, ``"mc"``, or ``"variational"``).
    guide : BaseGuide or None
        Fitted E-step guide when ``method="variational"``, otherwise ``None``.
    """

    def __init__(
        self,
        mode: dict[str, torch.Tensor],
        latents: dict[str, torch.Tensor],
        latent_means: dict[str, torch.Tensor],
        history: list[float],
        log_prob: float,
        method: str,
        guide: BaseGuide | None = None,
    ):
        self._mode = dict(mode)
        self.latents = dict(latents)
        self.latent_means = dict(latent_means)
        self.history = list(history)
        self.log_prob = float(log_prob)
        self.method = str(method)
        self.guide = guide

    def mode(self) -> dict[str, torch.Tensor]:
        """Return a copy of the estimated global parameter values."""
        return {name: value.clone() for name, value in self._mode.items()}

    @property
    def params(self) -> dict[str, torch.Tensor]:
        return dict(self._mode)

    def __getitem__(self, name):
        if name not in self._mode:
            raise KeyError(f"Parameter '{name}' not found in the EM result.")
        return self._mode[name]

    def __iter__(self):
        return iter(self._mode)

    def __len__(self):
        return len(self._mode)

    def __repr__(self):
        params_str = ", ".join(f"{k}: {tuple(v.shape)}" for k, v in self._mode.items())
        latents_str = ", ".join(f"{k}: {tuple(v.shape)}" for k, v in self.latents.items())
        return (
            f"EMResult(method={self.method!r}, log_prob={self.log_prob:.3f}, "
            f"params={{{params_str}}}, latents={{{latents_str}}})"
        )


def _resolve_latent_names(model: Model, latents) -> list[str]:
    """Validate and resolve ``latents`` to a list of parameter names in ``model.params``."""
    if isinstance(latents, (str, RandomParameter)):
        raw = [latents]
    elif isinstance(latents, Iterable):
        raw = list(latents)
    else:
        raise TypeError(
            f"latents must be a parameter name, RandomParameter, or sequence of them, got {type(latents).__name__}."
        )

    if not raw:
        raise ValueError("latents must contain at least one latent parameter name.")

    names = []
    seen = set()
    for item in raw:
        if isinstance(item, RandomParameter):
            name = item.name
        elif isinstance(item, str):
            name = item
        else:
            raise TypeError(f"Each latent must be a str or RandomParameter, got {type(item).__name__}.")
        if name in seen:
            raise ValueError(f"Latent parameter '{name}' was specified more than once.")
        if name in model.enumerated_params:
            raise ValueError(
                f"Parameter '{name}' is already enumerated (marginalized) in the model and cannot be an EM latent."
            )
        if name not in model.params:
            raise ValueError(
                f"Latent parameter '{name}' not found in model.params (available: {list(model.params)})."
            )
        seen.add(name)
        names.append(name)
    return names


def _build_factorised_gibbs_block(model: Model, name: str, sampler_params: dict):
    """Build a :class:`SamplingBlock` with vectorised exact Gibbs updates if ``name`` factorises.

    Checks numerically (matching :mod:`BayesianDLL._enumeration`) whether every
    log-density term in ``name``'s Markov blanket factorises across the
    coordinates of ``name``. When it does, ``FiniteGibbs`` receives an
    ``elementwise_log_target`` so each exact Gibbs draw costs ``K`` evaluations
    instead of ``N * (K - 1)``. Returns ``(block, is_factorised)``.
    """
    block = SamplingBlock(model, [name], sampler_type="gibbs", sampler_params=sampler_params)
    param = model.params[name]
    space = param.distribution.transformed_state_space
    if not isinstance(space, DiscreteRange):
        return block, False

    low = resolve(space.low).reshape(-1)
    high = resolve(space.high).reshape(-1)
    if low.numel() != 1 or high.numel() != 1:
        return block, False

    # Enumerated groups are non-separable; keep coordinate-wise sweep if any overlap.
    group_of = getattr(model, "_enumeration_group_of", {})
    random_terms = block._random_terms
    observed_terms = block._observed_terms
    if any(t.name in group_of for t in random_terms) or any(o.name in group_of for o in observed_terms):
        return block, False

    # A continuous child whose transform bounds depend on this discrete latent
    # would contribute a z-dependent Jacobian term; fall back to sweep.
    for p in random_terms:
        if p.name != name and not _bounds_are_constant(p.distribution.transform):
            return block, False

    saved = param.constrained_value.clone()
    shape = saved.shape
    support = space.values.to(dtype=saved.dtype, device=saved.device)

    def _term_values():
        vals = []
        for p in random_terms:
            vals.append((p.name, p.distribution.log_pdf(p.constrained_value)))
        for o in observed_terms:
            vals.append((o.name, o.distribution.log_pdf(o.observed_values)))
        return vals

    factorised = True
    try:
        if saved.numel() > 1:
            stacks = None
            for k in support:
                param.set_constrained_value(torch.full_like(saved, k))
                values = _term_values()
                if stacks is None:
                    stacks = [[v] for _, v in values]
                else:
                    for stack, (_, v) in zip(stacks, values):
                        stack.append(v)

            for (_, _), stack in zip(_term_values(), stacks):
                term_shape = stack[0].shape
                try:
                    broadcast = torch.broadcast_shapes(shape, term_shape)
                except RuntimeError:
                    broadcast = None
                if broadcast != term_shape:
                    factorised = False
                    break

            if factorised:
                stacks = [torch.stack(stack, dim=0) for stack in stacks]
                generator = torch.Generator().manual_seed(_FACTORISATION_PROBE_SEED)
                for _ in range(_FACTORISATION_N_PROBES):
                    index = torch.randint(0, len(support), tuple(shape), generator=generator).to(device=support.device)
                    param.set_constrained_value(support[index].to(dtype=saved.dtype))
                    for (_, value), stack in zip(_term_values(), stacks):
                        gather_index = torch.broadcast_to(index, value.shape).unsqueeze(0)
                        expected = torch.gather(stack, 0, gather_index).squeeze(0)
                        if not bool(torch.isclose(value, expected, rtol=1e-5, atol=1e-8, equal_nan=True).all()):
                            factorised = False
                            break
                    if not factorised:
                        break
        else:
            # Scalar latent: elementwise update is trivially exact if shapes broadcast.
            for _, value in _term_values():
                try:
                    broadcast = torch.broadcast_shapes(shape, value.shape)
                except RuntimeError:
                    broadcast = None
                if broadcast != value.shape:
                    factorised = False
                    break
    except _NUMERICAL_ERRORS:
        factorised = False
    finally:
        param.set_constrained_value(saved)

    if not factorised:
        return block, False

    log_target = block.sampler.log_target
    float_dtype = model.dtype

    def elementwise_log_target(theta_flat: torch.Tensor) -> torch.Tensor:
        block.unpack_and_set(theta_flat)
        try:
            total = torch.zeros(shape, dtype=float_dtype, device=theta_flat.device)
            for p in random_terms:
                total = total + _sum_to_shape(p.distribution.log_pdf(p.constrained_value), shape)
            for o in observed_terms:
                total = total + _sum_to_shape(o.distribution.log_pdf(o.observed_values), shape)
            return total.reshape(theta_flat.shape)
        except _NUMERICAL_ERRORS:
            return torch.full(theta_flat.shape, -float("inf"), dtype=float_dtype, device=theta_flat.device)

    merged_params = dict(param.sampler_params)
    merged_params.update(sampler_params)
    block.sampler = FiniteGibbs(
        log_target=log_target,
        state_space=space,
        elementwise_log_target=elementwise_log_target,
        **_filter_sampler_params(FiniteGibbs, merged_params),
    )
    block.sampler.init_sampler()
    return block, True


def _build_latent_blocks(model: Model, latent_names: list[str], sampler: str, sampler_params: dict):
    """Build sampling blocks covering only ``latent_names``.

    Returns ``(blocks, is_exact_independent)`` where ``is_exact_independent``
    is ``True`` when the E-step consists of a single exact factorised
    :class:`FiniteGibbs` block (so every draw is already i.i.d. from
    ``p(z | y, theta)`` and requires no burn-in).
    """
    sampler = _normalize_sampler_name(sampler)
    if sampler not in _VALID_SAMPLERS:
        raise ValueError(f"Unknown E-step sampler '{sampler}'. Expected one of {sorted(_VALID_SAMPLERS)}.")

    blocks = []
    factorised_flags = []

    if sampler == "auto":
        nuts_names = []
        slice_names = []
        ess_names = []
        cont_metro_names = []
        gibbs_names = []
        disc_metro_names = []

        for name in latent_names:
            p = model.params[name]
            space = p.distribution.transformed_state_space
            requested = _normalize_sampler_name(p.sampler)
            if requested not in _VALID_SAMPLERS:
                raise ValueError(
                    f"Unknown sampler '{requested}' for parameter '{name}'. Expected one of {sorted(_VALID_SAMPLERS)}."
                )
            if space.is_continuous():
                if requested in ("auto", "nuts"):
                    nuts_names.append(name)
                elif requested == "slice":
                    slice_names.append(name)
                elif requested == "elliptical_slice":
                    ess_names.append(name)
                elif requested == "metropolis":
                    cont_metro_names.append(name)
                else:
                    raise ValueError(f"The '{requested}' sampler cannot be used with continuous parameter '{name}'.")
            elif requested in ("nuts", "slice", "elliptical_slice"):
                raise ValueError(f"The '{requested}' sampler cannot be used with discrete parameter '{name}'.")
            elif requested in ("auto", "gibbs") and has_finite_support(space):
                gibbs_names.append(name)
            elif requested == "gibbs":
                raise ValueError(f"The finite Gibbs sampler requires finite support, but '{name}' does not have it.")
            else:
                disc_metro_names.append(name)

        if nuts_names:
            blocks.append(SamplingBlock(model, nuts_names, sampler_type="nuts", sampler_params=sampler_params))
            factorised_flags.append(False)
        if slice_names:
            blocks.append(SamplingBlock(model, slice_names, sampler_type="slice", sampler_params=sampler_params))
            factorised_flags.append(False)
        for group in _partition_ess_blocks(model, ess_names):
            blocks.append(SamplingBlock(model, group, sampler_type="elliptical_slice", sampler_params=sampler_params))
            factorised_flags.append(False)
        if cont_metro_names:
            blocks.append(SamplingBlock(model, cont_metro_names, sampler_type="metropolis", sampler_params=sampler_params))
            factorised_flags.append(False)
        for name in gibbs_names:
            block, is_fact = _build_factorised_gibbs_block(model, name, sampler_params)
            blocks.append(block)
            factorised_flags.append(is_fact)
        if disc_metro_names:
            blocks.append(SamplingBlock(model, disc_metro_names, sampler_type="metropolis", sampler_params=sampler_params))
            factorised_flags.append(False)
    elif sampler == "gibbs":
        for name in latent_names:
            block, is_fact = _build_factorised_gibbs_block(model, name, sampler_params)
            blocks.append(block)
            factorised_flags.append(is_fact)
    elif sampler == "elliptical_slice":
        for name in latent_names:
            err = _gaussian_prior_error(model, name)
            if err is not None:
                raise ValueError(err)
        for group in _partition_ess_blocks(model, latent_names):
            blocks.append(SamplingBlock(model, group, sampler_type="elliptical_slice", sampler_params=sampler_params))
            factorised_flags.append(False)
    else:
        cont = [n for n in latent_names if model.params[n].distribution.transformed_state_space.is_continuous()]
        disc = [n for n in latent_names if not model.params[n].distribution.transformed_state_space.is_continuous()]
        if cont and disc:
            blocks.append(SamplingBlock(model, cont, sampler_type=sampler, sampler_params=sampler_params))
            blocks.append(SamplingBlock(model, disc, sampler_type=sampler, sampler_params=sampler_params))
            factorised_flags.extend([False, False])
        else:
            blocks.append(SamplingBlock(model, latent_names, sampler_type=sampler, sampler_params=sampler_params))
            factorised_flags.append(False)

    is_exact_independent = len(blocks) == 1 and factorised_flags[0]
    return blocks, is_exact_independent


def _invalidate_blocks(model: Model, blocks: list[SamplingBlock]):
    """Notify all E-step sampling blocks that global parameters ``theta`` changed."""
    model._sampling_version = getattr(model, "_sampling_version", 0) + 1
    for block in blocks:
        block._last_theta = None
        block._last_version = None
        if hasattr(block.sampler, "invalidate_cache"):
            block.sampler.invalidate_cache()


def _reset_nuts_step_size(sampler: NUTS):
    """Restart NUTS dual-averaging step-size adaptation while keeping its learned metric."""
    if hasattr(sampler, "step_size"):
        del sampler.step_size
    sampler.H_bar = sampler._H_bar
    sampler.step_size_bar = sampler._step_size_bar
    sampler._adapting = False
    sampler.invalidate_cache()


def _draw_exact_independent_estep(
    model: Model,
    block: SamplingBlock,
    e_samples: int,
):
    """Draw ``e_samples`` exact i.i.d. samples from a single factorised :class:`FiniteGibbs` block.

    Evaluates the per-coordinate conditional log-probabilities once per support
    value (``K`` evaluations total) while ``theta`` is fixed, then draws all
    ``e_samples`` replicates in one vectorised ``torch.multinomial`` call.
    """
    name = block.param_names[0]
    param = model.params[name]
    shape = param.unconstrained_value.shape
    theta = block.pack()
    space = param.distribution.transformed_state_space
    support = space.values.to(dtype=theta.dtype, device=theta.device)
    elem_fn = block.sampler.elementwise_log_target

    values = [elem_fn(torch.full_like(theta, float(v))) for v in support]
    if any(v.shape != theta.shape for v in values):
        return _run_mcmc_estep(model, [block], [name], e_samples, burnin=0, adapt_blocks=[False])

    log_probs = torch.stack(values, dim=-1)  # (numel, K)
    log_probs = torch.nan_to_num(log_probs, nan=-math.inf)
    maximum = torch.amax(log_probs, dim=-1, keepdim=True)
    valid = torch.isfinite(maximum).squeeze(-1)
    weights = torch.exp(log_probs - torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum)))
    weights = torch.where(valid.unsqueeze(-1), weights, torch.ones_like(weights))

    choices = torch.multinomial(weights, e_samples, replacement=True).T  # (e_samples, numel)
    draws_flat = torch.where(valid.unsqueeze(0), support[choices], theta.unsqueeze(0))

    transform = param.distribution.transform
    unconstrained_draws = []
    constrained_draws = {name: []}
    for s in range(e_samples):
        u_s = draws_flat[s].reshape(shape).detach().clone()
        unconstrained_draws.append({name: u_s})
        constrained_draws[name].append(transform.inverse(u_s).detach().clone())

    param.set_unconstrained_value(unconstrained_draws[-1][name])
    return unconstrained_draws, constrained_draws, [False]


def _run_mcmc_estep(
    model: Model,
    blocks: list[SamplingBlock],
    latent_names: list[str],
    e_samples: int,
    burnin: int,
    adapt_blocks: list[bool],
):
    """Run one MCMC E-step over ``blocks`` and return ``(unconstrained_draws, constrained_draws, needs_readapt)``."""
    for step_idx in range(burnin):
        for block, adapt in zip(blocks, adapt_blocks):
            block.step(warmup=adapt)

    unconstrained_draws = []
    constrained_draws = {name: [] for name in latent_names}
    block_diverged = [False] * len(blocks)
    block_accept_sum = [0.0] * len(blocks)

    for _ in range(e_samples):
        for idx, block in enumerate(blocks):
            _, acc_prob, diverging = block.step(warmup=False)
            if diverging:
                block_diverged[idx] = True
            accept_stat = block.last_stats.get("accept_stat", acc_prob)
            if math.isfinite(float(accept_stat)):
                block_accept_sum[idx] += float(accept_stat)
        unconstrained_draws.append(
            {name: model.params[name].unconstrained_value.detach().clone() for name in latent_names}
        )
        for name in latent_names:
            constrained_draws[name].append(model.params[name].constrained_value.detach().clone())

    needs_readapt = []
    for idx, block in enumerate(blocks):
        if isinstance(block.sampler, NUTS):
            mean_acc = block_accept_sum[idx] / max(e_samples, 1)
            needs_readapt.append(block_diverged[idx] or mean_acc < 0.4 or mean_acc > 0.98)
        else:
            needs_readapt.append(False)

    return unconstrained_draws, constrained_draws, needs_readapt


def _systematic_resample(weights: list[float], n_draws: int) -> list[tuple[int, float]]:
    """Low-variance systematic resampling returning ``[(pool_index, weight), ...]``."""
    total = sum(weights)
    if total <= 0.0:
        idx = len(weights) - 1
        return [(idx, 1.0)]
    probs = [w / total for w in weights]
    u0 = float(torch.rand(())) / n_draws
    counts: dict[int, int] = {}
    cdf = probs[0]
    j = 0
    last = len(probs) - 1
    for i in range(n_draws):
        u = u0 + i / n_draws
        while u > cdf and j < last:
            j += 1
            cdf += probs[j]
        counts[j] = counts.get(j, 0) + 1
    inv_n = 1.0 / n_draws
    return [(idx, count * inv_n) for idx, count in counts.items()]


def _auto_build_guide(e_model: Model) -> Guide:
    """Build a default variational :class:`Guide` for the conditioned E-step model."""
    continuous = []
    discrete = []
    for name, param in e_model.params.items():
        if param.distribution.transformed_state_space.is_continuous():
            continuous.append(name)
        else:
            discrete.append(name)

    default_family = "mean_field" if continuous else None
    with Guide(e_model, default_family=default_family) as guide:
        for name in discrete:
            param = e_model.params[name]
            dist = param.distribution
            space = dist.state_space
            shape = tuple(param.constrained_value.shape)
            dtype = e_model.dtype
            device = param.constrained_value.device

            if isinstance(dist, Bernoulli):
                logits = VariationalParameter(f"{name}_logits", torch.zeros(shape, dtype=dtype, device=device))
                RandomParameter(name, Bernoulli(logits=logits), shape=shape)
            elif isinstance(dist, Categorical):
                k = dist.n_categories
                logits = VariationalParameter(f"{name}_logits", torch.zeros(*shape, k, dtype=dtype, device=device))
                RandomParameter(name, Categorical(logits=logits), shape=shape)
            elif isinstance(space, DiscreteRange):
                low = resolve(space.low).reshape(-1)
                high = resolve(space.high).reshape(-1)
                if low.numel() == 1 and high.numel() == 1 and int(low.item()) == 0:
                    k = int(high.item()) - int(low.item()) + 1
                    if k == 2:
                        logits = VariationalParameter(f"{name}_logits", torch.zeros(shape, dtype=dtype, device=device))
                        RandomParameter(name, Bernoulli(logits=logits), shape=shape)
                        continue
                    if k > 2:
                        logits = VariationalParameter(
                            f"{name}_logits", torch.zeros(*shape, k, dtype=dtype, device=device)
                        )
                        RandomParameter(name, Categorical(logits=logits), shape=shape)
                        continue
                raise ValueError(
                    f"Cannot auto-build a variational guide for discrete latent '{name}' "
                    f"({type(dist).__name__} with support {type(space).__name__}). "
                    "Pass a custom guide or use method='saem' or method='mc'."
                )
            else:
                raise ValueError(
                    f"Cannot auto-build a variational guide for discrete latent '{name}' "
                    f"({type(dist).__name__} with support {type(space).__name__}). "
                    "Pass a custom guide or use method='saem' or method='mc'."
                )

    guide.validate(e_model)
    return guide


def _update_conditioned_theta(model: Model, e_model: Model, theta_names: list[str]):
    """Sync the fixed global parameter values on ``e_model`` from ``model``."""
    for name in theta_names:
        e_model.observed_params[name].observed_values = model.params[name].constrained_value.detach().clone()


def _sample_guide_latents(model: Model, guide: BaseGuide, latent_names: list[str], e_samples: int):
    """Draw ``e_samples`` from ``guide`` and convert to unconstrained/constrained dicts for ``model``."""
    trace = guide.sample(n_samples=e_samples, n_chains=1)
    constrained_draws = {}
    for name in latent_names:
        param = model.params[name]
        draws = trace[name][0].detach().to(device=param.constrained_value.device, dtype=param.constrained_value.dtype)
        constrained_draws[name] = [draws[i].clone() for i in range(e_samples)]

    unconstrained_draws = []
    for i in range(e_samples):
        u_dict = {}
        for name in latent_names:
            transform = model.params[name].distribution.transform
            u_dict[name] = transform.forward(constrained_draws[name][i])
        unconstrained_draws.append(u_dict)
    return unconstrained_draws, constrained_draws


def _can_batch_model(model: Model) -> bool:
    """Return whether ``model`` supports fast vectorised batched evaluation across E-step draws."""
    if model.n_chains is not None:
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with model.batched(2, mode="auto", check=True):
                return model._batch_mode == "tensor"
    except Exception:  # noqa: BLE001 - any failure means fall back to sequential loop
        return False


def _expected_log_joint_batched(
    model: Model,
    draws: list[dict[str, torch.Tensor]],
    weights: list[float],
) -> float:
    """Evaluate weighted expected log joint density across ``draws`` in one batched call."""
    batch_size = len(draws)
    latent_names = list(draws[0].keys())
    stacked = {name: torch.stack([d[name] for d in draws], dim=0) for name in latent_names}
    with model.batched(batch_size, values=stacked, mode="tensor", check=False):
        try:
            lps = model.model_log_prob()
        except _NUMERICAL_ERRORS:
            return float("nan")
        w_t = torch.tensor(weights, dtype=lps.dtype, device=lps.device)
        finite = torch.isfinite(lps)
        w_valid = torch.where(finite, w_t, torch.zeros_like(w_t))
        w_sum = float(w_valid.sum())
        if w_sum <= 0.0:
            return float("nan")
        safe_lps = torch.where(finite, lps, torch.zeros_like(lps))
        return float((safe_lps * (w_valid / w_sum)).sum())


def _expected_log_joint(
    model: Model,
    weighted_draws: list[tuple[dict[str, torch.Tensor], float]],
    can_batch: bool = False,
) -> float:
    """Evaluate weighted expected complete-data log joint density at the current ``theta``."""
    if can_batch and len(weighted_draws) > 1:
        draws = [z for z, _ in weighted_draws]
        weights = [w for _, w in weighted_draws]
        return _expected_log_joint_batched(model, draws, weights)

    saved = {name: model.params[name].unconstrained_value for name in weighted_draws[0][0]}
    total = 0.0
    valid_weight = 0.0
    try:
        for z_dict, weight in weighted_draws:
            for name, val in z_dict.items():
                model.params[name].set_unconstrained_value(val)
            try:
                lp = float(model.model_log_prob())
            except _NUMERICAL_ERRORS:
                continue
            if math.isfinite(lp):
                total += weight * lp
                valid_weight += weight
    finally:
        for name, val in saved.items():
            model.params[name].set_unconstrained_value(val)
    if valid_weight <= 0.0:
        return float("nan")
    return total / valid_weight


def _global_deterministic_names(model: Model, latent_set: set[str]) -> list[str]:
    """User-named deterministic nodes that do not depend on any EM latent."""
    names = []
    for name, param in model.deterministic_params.items():
        if getattr(param, "_auto_named", False):
            continue
        ancestors = nx.ancestors(model.graph, name)
        if not (ancestors & latent_set):
            names.append(name)
    return names


def em(
    model: Model,
    latents,
    method: str = "saem",
    n_iters: int = 50,
    e_samples: int = 10,
    e_warmup: int = 20,
    m_steps: int = 20,
    m_lr: float = 1e-2,
    m_betas: tuple[float, float] = (0.9, 0.999),
    saem_power: float = 0.7,
    guide: BaseGuide | None = None,
    e_epochs: int = 30,
    e_lr: float = 1e-2,
    seed: int | None = None,
    verbose: bool = True,
    callback_frequency: int = 1,
    **e_kwargs,
) -> EMResult:
    r"""Fit global parameters by Expectation-Maximisation, integrating out ``latents``.

    Partitions ``model.params`` into latent variables ``latents`` (handled in
    the E-step) and global parameters :math:`\theta` (maximised in the M-step
    with Adam in unconstrained space). Supports continuous, discrete, and mixed
    latent variables:

    * ``"saem"`` (Stochastic Approximation EM): draws latent samples with MCMC,
      smooths them with Robbins-Monro weights :math:`\gamma_k = k^{-\alpha}`,
      and updates :math:`\theta` on the smoothed expected log joint.
    * ``"mc"`` (Monte Carlo EM): draws latent samples with MCMC and maximises
      the Monte Carlo expected log joint of the current E-step draws.
    * ``"variational"`` (Variational EM): fits a variational
      :class:`~BayesianDLL.Variational.Guide` over ``latents`` with
      :func:`~BayesianDLL.Variational.bbvi` and maximises the expected log
      joint under draws from the guide.

    The model's global parameters are left at the estimated values and its
    latent parameters at the final E-step draw.

    Parameters
    ----------
    model : Model
        Probabilistic model to fit.
    latents : str, RandomParameter, or sequence of str/RandomParameter
        Latent parameter(s) integrated out in the E-step; all other parameters
        in ``model.params`` are optimised in the M-step.
    method : {"saem", "mc", "variational"}, default "saem"
        EM algorithm variant.
    n_iters : int, default 50
        Number of EM iterations.
    e_samples : int, default 10
        Number of latent draws per E-step.
    e_warmup : int, default 20
        Warm-up steps per MCMC E-step (``"saem"`` / ``"mc"``).
    m_steps : int, default 20
        Adam ascent steps on global parameters per M-step.
    m_lr : float, default 1e-2
        M-step Adam learning rate.
    m_betas : tuple[float, float], default (0.9, 0.999)
        M-step Adam decay rates ``(beta1, beta2)``.
    saem_power : float, default 0.7
        Step-size exponent :math:`\alpha \in (0, 1]` in
        :math:`\gamma_k = k^{-\alpha}` for ``method="saem"``.
    guide : BaseGuide or callable, optional
        Guide for ``method="variational"``, or a callable ``e_model -> BaseGuide``.
        Built automatically when ``None``.
    e_epochs : int, default 30
        BBVI epochs per E-step for ``method="variational"``.
    e_lr : float, default 1e-2
        BBVI learning rate for ``method="variational"``.
    seed : int, optional
        Random seed for reproducible runs.
    verbose : bool, default True
        Whether to print progress every ``callback_frequency`` iterations.
    callback_frequency : int, default 1
        Interval (in EM iterations) at which the objective is recorded.
    **e_kwargs
        Extra keyword arguments for the E-step (sampler options for
        ``"saem"``/``"mc"``, or :func:`bbvi` options for ``"variational"``).

    Returns
    -------
    EMResult
        Estimated global parameters, final latent draws and means, objective
        history, and (for ``"variational"``) the fitted E-step guide.
    """
    if not isinstance(model, Model) or getattr(model, "_is_guide", False):
        raise TypeError(f"model must be a Model instance, got {type(model).__name__}.")
    if method not in _VALID_EM_METHODS:
        raise ValueError(f"method must be one of {sorted(_VALID_EM_METHODS)}, got {method!r}.")
    if not model._compiled:
        model.compile()
    model._capture_training_data()

    latent_names = _resolve_latent_names(model, latents)
    latent_set = set(latent_names)
    theta_names = [name for name in model.params if name not in latent_set]
    if not theta_names:
        raise ValueError(
            "All model parameters were passed in 'latents'; at least one global parameter must remain for the M-step."
        )
    for name in theta_names:
        if not model.params[name].distribution.transformed_state_space.is_continuous():
            raise ValueError(
                f"Global parameter '{name}' is discrete. The M-step optimises global parameters with gradients in "
                "unconstrained space and therefore requires continuous global parameters."
            )

    n_iters = int(n_iters)
    e_samples = int(e_samples)
    e_warmup = int(e_warmup)
    m_steps = int(m_steps)
    e_epochs = int(e_epochs)
    callback_frequency = int(callback_frequency)
    m_lr = float(m_lr)
    e_lr = float(e_lr)
    saem_power = float(saem_power)

    if n_iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters}.")
    if e_samples < 1:
        raise ValueError(f"e_samples must be >= 1, got {e_samples}.")
    if e_warmup < 0:
        raise ValueError(f"e_warmup must be >= 0, got {e_warmup}.")
    if m_steps < 1:
        raise ValueError(f"m_steps must be >= 1, got {m_steps}.")
    if m_lr <= 0.0:
        raise ValueError(f"m_lr must be positive, got {m_lr}.")
    if len(m_betas) != 2 or not (0.0 < m_betas[0] < 1.0 and 0.0 < m_betas[1] < 1.0):
        raise ValueError(f"m_betas must be a pair of floats in (0, 1), got {m_betas!r}.")
    if not (0.0 < saem_power <= 1.0):
        raise ValueError(f"saem_power must be in (0, 1], got {saem_power}.")
    if callback_frequency < 1:
        raise ValueError(f"callback_frequency must be >= 1, got {callback_frequency}.")
    if method == "variational":
        if e_epochs < 1:
            raise ValueError(f"e_epochs must be >= 1, got {e_epochs}.")
        if e_lr <= 0.0:
            raise ValueError(f"e_lr must be positive, got {e_lr}.")
    elif guide is not None:
        raise ValueError("guide is only supported when method='variational'.")

    def _run() -> EMResult:
        _, _, theta_grad_nodes = model.block_terms(theta_names)
        can_batch = _can_batch_model(model)
        beta1, beta2 = float(m_betas[0]), float(m_betas[1])
        clip_norm = 10.0

        adam_m = {name: torch.zeros_like(model.params[name].unconstrained_value) for name in theta_names}
        adam_v = {name: torch.zeros_like(model.params[name].unconstrained_value) for name in theta_names}
        adam_t = 0

        # Method-specific E-step setup.
        blocks = None
        is_exact_independent = False
        e_model = None
        fitted_guide = None
        bbvi_kwargs = dict(e_kwargs)
        bbvi_n_samples = 4

        if method in ("saem", "mc"):
            e_sampler = bbvi_kwargs.pop("sampler", "auto")
            blocks, is_exact_independent = _build_latent_blocks(model, latent_names, e_sampler, bbvi_kwargs)
        else:
            theta_init = {name: model.params[name].constrained_value.detach().clone() for name in theta_names}
            e_model = model.condition(theta_init)
            if guide is None:
                fitted_guide = _auto_build_guide(e_model)
            elif callable(guide) and not isinstance(guide, BaseGuide):
                fitted_guide = guide(e_model)
                if not isinstance(fitted_guide, BaseGuide):
                    raise TypeError(f"guide callable must return a BaseGuide, got {type(fitted_guide).__name__}.")
                fitted_guide.validate(e_model)
            elif isinstance(guide, BaseGuide):
                fitted_guide = guide
                fitted_guide.validate(e_model)
            else:
                raise TypeError(f"guide must be None, a BaseGuide, or a callable, got {type(guide).__name__}.")

            has_discrete_latent = any(
                not e_model.params[name].distribution.transformed_state_space.is_continuous()
                for name in latent_names
            )
            default_bbvi_samples = max(4, min(e_samples, 8)) if has_discrete_latent else min(e_samples, 4)
            bbvi_n_samples = int(bbvi_kwargs.pop("n_samples", default_bbvi_samples))
            bbvi_kwargs.pop("verbose", None)

        # SAEM weighted archive of past E-step draws.
        saem_pool_draws: list[dict[str, torch.Tensor]] = []
        saem_pool_weights: list[float] = []
        max_pool = max(256, 16 * e_samples)
        saem_m_batch = max(e_samples, 24) if can_batch else max(e_samples, 8)

        history: list[float] = []
        needs_readapt = [False] * (len(blocks) if blocks is not None else 0)

        def _adam_step(expected_grads: dict[str, torch.Tensor], theta_u: dict[str, torch.Tensor]):
            nonlocal adam_t
            adam_t += 1
            bc1 = 1.0 - beta1 ** adam_t
            bc2 = 1.0 - beta2 ** adam_t
            for n in theta_names:
                grad = expected_grads[n]
                grad_norm = torch.linalg.norm(grad.reshape(-1))
                clipped = grad * torch.clamp(clip_norm / (grad_norm + 1e-8), max=1.0)
                adam_m[n] = beta1 * adam_m[n] + (1.0 - beta1) * clipped
                adam_v[n] = beta2 * adam_v[n] + (1.0 - beta2) * clipped.pow(2)
                m_hat = adam_m[n] / bc1
                v_hat = adam_v[n] / bc2
                new_u = theta_u[n] + m_lr * m_hat / (torch.sqrt(v_hat) + 1e-8)
                if torch.isfinite(new_u).all():
                    theta_u[n] = new_u

        for iteration in range(n_iters):
            k = iteration + 1

            # --- E-step -------------------------------------------------------
            if method in ("saem", "mc"):
                _invalidate_blocks(model, blocks)
                if is_exact_independent:
                    unconstrained_draws, _, needs_readapt = _draw_exact_independent_estep(
                        model, blocks[0], e_samples
                    )
                else:
                    if e_warmup == 0:
                        burnin = 0
                        adapt_blocks = [False] * len(blocks)
                    elif iteration == 0:
                        burnin = e_warmup
                        adapt_blocks = [True] * len(blocks)
                        for block in blocks:
                            if isinstance(block.sampler, NUTS):
                                block.sampler.set_warmup_length(e_warmup)
                    else:
                        if method == "saem":
                            burnin = min(e_warmup, max(2, e_warmup // 4))
                        else:
                            burnin = min(e_warmup, max(5, e_warmup // 2))
                        adapt_blocks = []
                        for block, bad in zip(blocks, needs_readapt):
                            if bad and isinstance(block.sampler, NUTS):
                                _reset_nuts_step_size(block.sampler)
                                adapt_blocks.append(True)
                            else:
                                adapt_blocks.append(False)

                    unconstrained_draws, _, needs_readapt = _run_mcmc_estep(
                        model, blocks, latent_names, e_samples, burnin, adapt_blocks
                    )
            else:
                _update_conditioned_theta(model, e_model, theta_names)
                bbvi(
                    e_model,
                    fitted_guide,
                    n_samples=bbvi_n_samples,
                    epochs=e_epochs,
                    lr=e_lr,
                    verbose=False,
                    **bbvi_kwargs,
                )
                unconstrained_draws, _ = _sample_guide_latents(model, fitted_guide, latent_names, e_samples)

            # Update SAEM pool if needed.
            if method == "saem":
                gamma_k = float(k) ** (-saem_power)
                if saem_pool_weights:
                    scale = 1.0 - gamma_k
                    saem_pool_weights = [w * scale for w in saem_pool_weights]
                new_w = gamma_k / e_samples
                saem_pool_draws.extend(unconstrained_draws)
                saem_pool_weights.extend([new_w] * e_samples)

                # Prune oldest draws if over capacity or negligible weight.
                if len(saem_pool_draws) > max_pool:
                    saem_pool_draws = saem_pool_draws[-max_pool:]
                    saem_pool_weights = saem_pool_weights[-max_pool:]
                min_w = 1e-6 / max(len(saem_pool_weights), 1)
                first_keep = 0
                while first_keep < len(saem_pool_weights) - e_samples and saem_pool_weights[first_keep] < min_w:
                    first_keep += 1
                if first_keep > 0:
                    saem_pool_draws = saem_pool_draws[first_keep:]
                    saem_pool_weights = saem_pool_weights[first_keep:]
                w_sum = sum(saem_pool_weights)
                saem_pool_weights = [w / w_sum for w in saem_pool_weights]

            # Build the weighted draw batch for this iteration's M-step.
            if method == "saem":
                if len(saem_pool_draws) <= saem_m_batch:
                    weighted_batch = list(zip(saem_pool_draws, saem_pool_weights))
                else:
                    selected = _systematic_resample(saem_pool_weights, saem_m_batch)
                    weighted_batch = [(saem_pool_draws[idx], w) for idx, w in selected]
            else:
                inv_s = 1.0 / len(unconstrained_draws)
                weighted_batch = [(z, inv_s) for z in unconstrained_draws]

            record_obj = (iteration % callback_frequency == 0)
            obj: float | None = None

            # --- M-step (generalised EM: clipped Adam on expected log joint) --
            theta_u = {n: model.params[n].unconstrained_value.detach().clone() for n in theta_names}
            batch_size = len(weighted_batch)

            if can_batch and batch_size > 1:
                draws_list = [z for z, _ in weighted_batch]
                weights_list = [w for _, w in weighted_batch]
                z_stacked = {
                    z_name: torch.stack([d[z_name] for d in draws_list], dim=0) for z_name in latent_names
                }
                float_dtype = model.dtype
                w_tensor = torch.tensor(weights_list, dtype=float_dtype, device=model.device)

                with model.batched(batch_size, values=z_stacked, mode="tensor", check=False):
                    for _ in range(m_steps):
                        try:
                            grads = model.joint_grad_log_prob(theta_names, nodes=theta_grad_nodes)
                        except _NUMERICAL_ERRORS:
                            break
                        finite = torch.ones(batch_size, dtype=torch.bool, device=model.device)
                        for n in theta_names:
                            finite = finite & torch.isfinite(grads[n]).reshape(batch_size, -1).all(dim=1)
                        w_valid = torch.where(finite, w_tensor, torch.zeros_like(w_tensor))
                        w_sum_val = float(w_valid.sum())
                        if w_sum_val <= 0.0:
                            continue
                        w_norm = w_valid / w_sum_val
                        expected_grads = {}
                        for n in theta_names:
                            g_n = grads[n]
                            mask_shape = (batch_size,) + (1,) * (g_n.ndim - 1)
                            safe_g = torch.where(finite.reshape(mask_shape), g_n, torch.zeros_like(g_n))
                            expected_grads[n] = (safe_g * w_norm.reshape(mask_shape)).sum(dim=0)

                        _adam_step(expected_grads, theta_u)
                        for n in theta_names:
                            u_n = theta_u[n]
                            model.params[n].set_unconstrained_value(
                                u_n.unsqueeze(0).expand(batch_size, *u_n.shape).clone()
                            )

                    if record_obj and method != "variational":
                        try:
                            lps = model.model_log_prob()
                            finite_lp = torch.isfinite(lps)
                            w_valid = torch.where(finite_lp, w_tensor, torch.zeros_like(w_tensor))
                            w_sum_val = float(w_valid.sum())
                            if w_sum_val > 0.0:
                                safe_lps = torch.where(finite_lp, lps, torch.zeros_like(lps))
                                obj = float((safe_lps * (w_valid / w_sum_val)).sum())
                            else:
                                obj = float("nan")
                        except _NUMERICAL_ERRORS:
                            obj = float("nan")

                for n in theta_names:
                    model.params[n].set_unconstrained_value(theta_u[n])
            else:
                for _ in range(m_steps):
                    expected_grads = {
                        name: torch.zeros_like(theta_u[name]) for name in theta_names
                    }
                    valid_weight = 0.0
                    for z_dict, w in weighted_batch:
                        for z_name, z_val in z_dict.items():
                            model.params[z_name].set_unconstrained_value(z_val)
                        try:
                            grads = model.joint_grad_log_prob(theta_names, nodes=theta_grad_nodes)
                        except _NUMERICAL_ERRORS:
                            continue
                        if not all(torch.isfinite(grads[n]).all() for n in theta_names):
                            continue
                        for n in theta_names:
                            expected_grads[n] = expected_grads[n] + w * grads[n]
                        valid_weight += w

                    if valid_weight <= 0.0:
                        continue
                    if abs(valid_weight - 1.0) > 1e-12:
                        inv_valid = 1.0 / valid_weight
                        for n in theta_names:
                            expected_grads[n] = expected_grads[n] * inv_valid

                    _adam_step(expected_grads, theta_u)
                    for n in theta_names:
                        model.params[n].set_unconstrained_value(theta_u[n])

            # Leave latents at the last E-step draw for warm-starting.
            for z_name, z_val in unconstrained_draws[-1].items():
                model.params[z_name].set_unconstrained_value(z_val)

            # --- Objective logging --------------------------------------------
            if record_obj:
                if method == "variational":
                    _update_conditioned_theta(model, e_model, theta_names)
                    obj = float(fitted_guide._elbo(e_model, max(bbvi_n_samples, 4))[0])
                elif obj is None:
                    obj = _expected_log_joint(model, weighted_batch, can_batch=can_batch)

                history.append(obj)
                if verbose:
                    label = "ELBO" if method == "variational" else "Q"
                    print(f"Iter {k}/{n_iters} | {label}: {obj:.4f}")

        # --- Final E-step at the converged global parameters ------------------
        if method in ("saem", "mc"):
            _invalidate_blocks(model, blocks)
            if is_exact_independent:
                final_unconstrained, final_constrained, _ = _draw_exact_independent_estep(
                    model, blocks[0], e_samples
                )
            else:
                final_burnin = 0 if e_warmup == 0 else min(e_warmup, max(2, e_warmup // 4))
                final_unconstrained, final_constrained, _ = _run_mcmc_estep(
                    model, blocks, latent_names, e_samples, final_burnin, [False] * len(blocks)
                )
            inv_s = 1.0 / len(final_unconstrained)
            final_logp = _expected_log_joint(
                model, [(z, inv_s) for z in final_unconstrained], can_batch=can_batch
            )
            for z_name, z_val in final_unconstrained[-1].items():
                model.params[z_name].set_unconstrained_value(z_val)
        else:
            _update_conditioned_theta(model, e_model, theta_names)
            bbvi(
                e_model,
                fitted_guide,
                n_samples=bbvi_n_samples,
                epochs=e_epochs,
                lr=e_lr,
                verbose=False,
                **bbvi_kwargs,
            )
            final_unconstrained, final_constrained = _sample_guide_latents(model, fitted_guide, latent_names, e_samples)
            final_logp = float(fitted_guide._elbo(e_model, max(bbvi_n_samples, 4))[0])
            for z_name, z_val in final_unconstrained[-1].items():
                model.params[z_name].set_unconstrained_value(z_val)

        # --- Assemble EMResult ------------------------------------------------
        mode = {
            name: model.params[name].constrained_value.detach().clone()
            for name in theta_names
        }
        for name in _global_deterministic_names(model, latent_set):
            param = model.deterministic_params[name]
            val = getattr(param, "constrained_value", getattr(param, "value", None))
            if val is not None:
                mode[name] = torch.as_tensor(val).detach().clone()

        float_dtype = model.dtype
        latent_draws = {
            name: torch.stack(final_constrained[name], dim=0)
            for name in latent_names
        }
        latent_means = {
            name: draws.to(dtype=float_dtype).mean(dim=0)
            for name, draws in latent_draws.items()
        }

        return EMResult(
            mode=mode,
            latents=latent_draws,
            latent_means=latent_means,
            history=history,
            log_prob=final_logp,
            method=method,
            guide=fitted_guide if method == "variational" else None,
        )

    if seed is not None:
        devices = [model.device] if model.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            return _run()
    return _run()
