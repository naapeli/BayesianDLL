r"""PSIS-based variational inference diagnostics and importance-weighted correction.

Implements the Pareto-smoothed importance sampling (PSIS) diagnostic of
Yao et al. (2018) on log importance ratios
:math:`\log r_s = \log p(z_s, y) - \log q(z_s)` for independent draws
:math:`z_s \sim q`. The fitted Pareto tail shape :math:`\hat{k}` summarizes
approximation quality:

* :math:`\hat{k} < 0.5` (``"good"``): close to the posterior; PSIS reweighting
  converges with finite variance.
* :math:`0.5 \le \hat{k} < 0.7` (``"ok"``): usable; PSIS reweighting can reduce
  bias with slower convergence.
* :math:`\hat{k} \ge 0.7` (``"bad"``): poor approximation; PSIS reweighting is
  unreliable.

References
----------
Yao, Y., Vehtari, A., Simpson, D. and Gelman, A. (2018). Yes, but Did It
Work?: Evaluating Variational Inference. ICML 2018, PMLR 80:5581-5590.

Vehtari, A., Simpson, D., Gelman, A., Yao, Y. and Gabry, J. (2024). Pareto
smoothed importance sampling. Journal of Machine Learning Research.
"""

from dataclasses import dataclass
import math
import operator

import numpy as np
import torch

from ..Samplers._result import SamplingResult
from ._information_criteria import psis, psis_tail_length


_HIGH_DIM_THRESHOLD = 20


def _as_floating(values: torch.Tensor) -> torch.Tensor:
    return values if values.is_floating_point() else values.to(torch.float64)


@dataclass
class VIDiagnosticsResult:
    r"""PSIS-VI diagnostic summary and importance-weighted posterior correction.

    Returned by :func:`check_diagnostics` when given a variational guide.

    Attributes
    ----------
    khat : float
        Estimated Pareto tail shape :math:`\hat{k}` of :math:`p(z, y) / q(z)`.
        Values below 0.5 are ``"good"``, 0.5 to 0.7 are ``"ok"``, and >= 0.7
        (or non-finite) are ``"bad"``.
    elbo : float
        Monte Carlo ELBO estimate, ``mean(log p(z, y) - log q(z))``.
    log_z : float
        Raw importance-sampling estimate of the log marginal likelihood.
    log_z_psis : float
        PSIS-smoothed estimate of the log marginal likelihood.
    ess : float
        Importance-sampling effective sample size, ``1 / sum(weights**2)``.
    weights : torch.Tensor
        Normalized PSIS importance weights of shape ``(n_samples,)``.
    log_ratios : torch.Tensor
        Raw log importance ratios ``log p(z, y) - log q(z)`` of shape
        ``(n_samples,)``.
    draws : SamplingResult
        Guide draws in constrained space, of shape ``(1, n_samples, *event_shape)``.
    ok : bool
        ``True`` if :math:`\hat{k}` is finite and strictly less than 0.7.
    status : {"good", "ok", "bad"}
        Qualitative status derived from :attr:`khat`.
    warnings : list of str
        Diagnostic warnings and recommendations.
    issues : list of str
        Threshold violations that caused ``ok`` to be ``False``.
    """

    khat: float
    elbo: float
    log_z: float
    log_z_psis: float
    ess: float
    weights: torch.Tensor
    log_ratios: torch.Tensor
    draws: SamplingResult
    ok: bool
    status: str
    warnings: list[str]
    issues: list[str]

    def _weighted_mean_for(self, name: str) -> torch.Tensor:
        samples = _as_floating(self.draws[name][0])
        w = self.weights.to(dtype=samples.dtype, device=samples.device)
        w = w.reshape(-1, *([1] * (samples.ndim - 1)))
        return (w * samples).sum(dim=0)

    def _weighted_sd_for(self, name: str) -> torch.Tensor:
        samples = _as_floating(self.draws[name][0])
        w = self.weights.to(dtype=samples.dtype, device=samples.device)
        w = w.reshape(-1, *([1] * (samples.ndim - 1)))
        mean = (w * samples).sum(dim=0)
        var = (w * (samples - mean.unsqueeze(0)) ** 2).sum(dim=0).clamp(min=0.0)
        return torch.sqrt(var)

    def psis_mean(
        self, name: str | None = None, include_deterministic: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """PSIS-reweighted posterior mean in constrained space.

        Parameters
        ----------
        name : str, optional
            Parameter name; if omitted, returns a dict over all random parameters.
        include_deterministic : bool, default False
            Include deterministic nodes when ``name`` is ``None``.
        """
        if name is not None:
            return self._weighted_mean_for(name)
        names = list(self.draws.trace)
        if include_deterministic:
            names.extend(self.draws.deterministic_trace)
        return {k: self._weighted_mean_for(k) for k in names}

    def psis_sd(
        self, name: str | None = None, include_deterministic: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """PSIS-reweighted posterior standard deviation in constrained space.

        Parameters
        ----------
        name : str, optional
            Parameter name; if omitted, returns a dict over all random parameters.
        include_deterministic : bool, default False
            Include deterministic nodes when ``name`` is ``None``.
        """
        if name is not None:
            return self._weighted_sd_for(name)
        names = list(self.draws.trace)
        if include_deterministic:
            names.extend(self.draws.deterministic_trace)
        return {k: self._weighted_sd_for(k) for k in names}

    def resample(self, n_samples: int | None = None, seed: int | None = None) -> SamplingResult:
        """Draw a PSIS-corrected :class:`~BayesianDLL.Samplers.SamplingResult` via systematic resampling.

        Parameters
        ----------
        n_samples : int, optional
            Number of resampled draws (defaults to ``len(self.weights)``).
        seed : int, optional
            Random seed for systematic resampling.

        Returns
        -------
        SamplingResult
            Equally weighted draws of shape ``(1, n_samples, *event_shape)``.
        """
        total = int(self.weights.numel())
        if n_samples is None:
            n_out = total
        else:
            if isinstance(n_samples, bool):
                raise ValueError("n_samples must be a positive integer, got bool.")
            n_out = operator.index(n_samples)
            if n_out < 1:
                raise ValueError(f"n_samples must be >= 1, got {n_out}.")

        w = self.weights.detach().to(dtype=torch.float64, device="cpu")
        if not bool(torch.isfinite(w).all()) or float(w.sum().item()) <= 0.0:
            raise ValueError("Cannot resample: PSIS weights are non-finite or do not sum to a positive value.")
        w = w / w.sum()
        cdf = torch.cumsum(w, dim=0)
        cdf[-1] = 1.0

        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            u0 = torch.rand((), generator=gen, dtype=torch.float64)
        else:
            u0 = torch.rand((), dtype=torch.float64)
        positions = (u0 + torch.arange(n_out, dtype=torch.float64)) / n_out
        indices = torch.searchsorted(cdf, positions).clamp(max=total - 1)

        trace = {
            name: val[:, indices.to(val.device)].clone()
            for name, val in self.draws.trace.items()
        }
        det_trace = {
            name: val[:, indices.to(val.device)].clone()
            for name, val in self.draws.deterministic_trace.items()
        }
        return SamplingResult(
            trace,
            [0],
            [[]],
            [[]],
            deterministic_trace=det_trace,
        )

    def __repr__(self) -> str:
        n = int(self.weights.numel())
        khat_str = f"{self.khat:.3f}" if math.isfinite(self.khat) else str(self.khat)
        ess_str = f"{self.ess:.1f}" if math.isfinite(self.ess) else str(self.ess)
        return (
            f"VIDiagnosticsResult(status={self.status!r}, khat={khat_str}, "
            f"elbo={self.elbo:.3f}, log_z_psis={self.log_z_psis:.3f}, "
            f"ess={ess_str}/{n})"
        )


def _normalize_sample_and_log_prob(model, raw_draws, log_q, n_samples: int):
    """Normalize ``guide.sample_and_log_prob(n_samples)`` output into ``(eta_list, log_q_1d)``."""
    log_q_t = torch.as_tensor(log_q, dtype=torch.float64).reshape(-1)
    if log_q_t.numel() != n_samples:
        raise ValueError(
            f"sample_and_log_prob({n_samples}) returned log_q with {log_q_t.numel()} elements; expected {n_samples}."
        )

    if isinstance(raw_draws, torch.Tensor):
        from ..Variational._groups import LatentLayout

        layout = LatentLayout(model, purpose="vi_diagnostics")
        flat = raw_draws
        if flat.ndim == 1 and layout.dim == 1:
            flat = flat.unsqueeze(-1)
        if flat.ndim != 2 or flat.shape != (n_samples, layout.dim):
            raise ValueError(
                f"Expected flat unconstrained draws of shape ({n_samples}, {layout.dim}), got {tuple(raw_draws.shape)}."
            )
        eta_list = [layout.unpack(flat[i]) for i in range(n_samples)]
    elif isinstance(raw_draws, dict):
        for name, val in raw_draws.items():
            t = torch.as_tensor(val)
            if t.ndim < 1 or t.shape[0] != n_samples:
                raise ValueError(
                    f"Expected draw tensor for '{name}' with leading dimension {n_samples}, got shape {tuple(t.shape)}."
                )
        eta_list = [
            {name: torch.as_tensor(val)[i] for name, val in raw_draws.items()}
            for i in range(n_samples)
        ]
    else:
        eta_list = list(raw_draws)
        if len(eta_list) != n_samples or not all(isinstance(d, dict) for d in eta_list):
            raise ValueError(
                f"sample_and_log_prob({n_samples}) must return a flat Tensor, a dict of batched Tensors, "
                f"or a sequence of {n_samples} dicts."
            )
    return eta_list, log_q_t


def _is_piece_list(pieces) -> bool:
    required = ("draw", "to_model", "log_q", "release")
    return (
        isinstance(pieces, (list, tuple))
        and len(pieces) > 0
        and all(all(callable(getattr(p, attr, None)) for attr in required) for p in pieces)
    )


def _draw_and_evaluate(model, guide, n_samples: int):
    """Draw ``n_samples`` from ``guide``, evaluate ``log p - log q``, and record constrained traces."""
    trace = {name: [] for name in model.params}
    det_trace = {name: [] for name in model.deterministic_params}
    log_ratios = np.empty(n_samples, dtype=np.float64)

    sample_and_lp = getattr(guide, "sample_and_log_prob", None)
    if callable(sample_and_lp):
        guide.validate(model)
        raw_draws, log_q = sample_and_lp(n_samples)
        eta_list, log_q_t = _normalize_sample_and_log_prob(model, raw_draws, log_q, n_samples)
        for i in range(n_samples):
            with model.temporarily_set_many(eta_list[i]):
                log_p_i = float(torch.as_tensor(model.model_log_prob()).reshape(()).item())
                for name, parameter in model.params.items():
                    trace[name].append(parameter.constrained_value.clone())
                for name, parameter in model.deterministic_params.items():
                    det_trace[name].append(torch.as_tensor(parameter.constrained_value).clone())
            log_ratios[i] = log_p_i - float(log_q_t[i].item())
    else:
        pieces = guide.validate(model)
        if not _is_piece_list(pieces):
            raise TypeError(
                f"{type(guide).__name__} does not expose piece-wise log densities or a "
                "sample_and_log_prob(n_samples) method. Implement sample_and_log_prob(n_samples) "
                "returning (unconstrained_draws, log_q) on custom BaseGuide subclasses."
            )
        for piece in pieces:
            piece.draw(n_samples, reparametrized=False)
        for i in range(n_samples):
            eta, log_jacobian = {}, 0.0
            try:
                for piece in pieces:
                    values_i, jacobian_i = piece.to_model(i, jacobian=True)
                    eta.update(values_i)
                    log_jacobian = log_jacobian + jacobian_i
                with model.temporarily_set_many(eta):
                    log_p_i = model.model_log_prob()
                    for name, parameter in model.params.items():
                        trace[name].append(parameter.constrained_value.clone())
                    for name, parameter in model.deterministic_params.items():
                        det_trace[name].append(torch.as_tensor(parameter.constrained_value).clone())
            finally:
                for piece in pieces:
                    piece.release(i)
            log_q_i = 0.0
            for piece in pieces:
                log_q_i = log_q_i + piece.log_q(i)
            log_ratios[i] = float(torch.as_tensor(log_p_i + log_jacobian - log_q_i).reshape(()).item())

    def stack(draws_list):
        stacked = torch.stack(draws_list, dim=0)
        return stacked.reshape(1, n_samples, *stacked.shape[1:])

    sampling_result = SamplingResult(
        {name: stack(draws_list) for name, draws_list in trace.items() if draws_list},
        [0],
        [[]],
        [[]],
        deterministic_trace={name: stack(draws_list) for name, draws_list in det_trace.items() if draws_list},
    )
    return log_ratios, sampling_result


def _compute_log_z_psis(log_ratios: np.ndarray, lw: np.ndarray, log_z_raw: float) -> float:
    """Recover the PSIS-smoothed log marginal likelihood from raw ratios and normalized PSIS log weights.

    Any finite element outside the PSIS tail that was not clipped by weight
    truncation satisfies ``lw[j] = log_ratios[j] - logsumexp(smoothed_raw)``,
    giving ``log_z_psis = log_ratios[j] - lw[j] - log(S)``.
    """
    n_samples = log_ratios.size
    if np.any(np.isnan(log_ratios)) or np.any(np.isnan(lw)):
        return math.nan
    finite_mask = np.isfinite(log_ratios)
    if not np.any(finite_mask):
        return -math.inf

    tail_length = psis_tail_length(n_samples, 1.0)
    order = np.argsort(log_ratios, kind="stable")
    body_ids = order[: n_samples - tail_length] if 5 <= tail_length < n_samples else order
    body_finite = body_ids[np.isfinite(log_ratios[body_ids])]
    if body_finite.size == 0:
        return log_z_raw

    lw_max = float(np.max(lw))
    unclipped = body_finite[lw[body_finite] < lw_max - 1e-12]
    if unclipped.size > 0:
        anchor = int(unclipped[-1])
        return float(log_ratios[anchor] - lw[anchor] - math.log(n_samples))
    if bool(np.all(finite_mask)):
        anchor = int(body_finite[0])
        return float(log_ratios[anchor] - lw[anchor] - math.log(n_samples))
    return log_z_raw


def vi_diagnostics(model, guide, n_samples: int = 1000, seed: int | None = None, warn_on_issues: bool = False) -> VIDiagnosticsResult:
    r"""Compute PSIS-VI diagnostics for a fitted guide (called by :func:`check_diagnostics`).

    Draws ``n_samples`` independent samples from ``guide``, evaluates log
    importance ratios :math:`\log p(z, y) - \log q(z)`, and applies Pareto
    smoothed importance sampling (:func:`psis`).

    Parameters
    ----------
    model : Model or None
        Probabilistic model; defaults to ``guide.model`` when ``None``.
    guide : BaseGuide
        Fitted variational guide or Laplace approximation.
    n_samples : int, default 1000
        Number of independent draws from ``guide``.
    seed : int, optional
        Random seed for reproducible draws.
    warn_on_issues : bool, default False
        If ``True``, emit a :class:`UserWarning` when ``warnings`` is non-empty.

    Returns
    -------
    VIDiagnosticsResult
        PSIS diagnostic metrics, normalized weights, draws, and reweighting helpers.
    """
    if model is None:
        model = getattr(guide, "model", None)
        if model is None:
            raise ValueError("Pass `model` when the guide is not bound to a model.")
    if not model._compiled:
        model.compile()
    if not model.params:
        raise ValueError("The model has no latent (random) parameters.")
    from ..Variational._guide import BaseGuide

    if not isinstance(guide, BaseGuide):
        raise TypeError(f"guide must be a BaseGuide, got {type(guide).__name__}.")
    if isinstance(n_samples, bool):
        raise ValueError("n_samples must be a positive integer, got bool.")
    n_samples = operator.index(n_samples)
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}.")

    first_val = next(iter(model.params.values())).unconstrained_value
    device = first_val.device
    model_dtype = first_val.dtype if first_val.is_floating_point() else torch.float64

    if seed is not None:
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(seed))
            log_ratios_np, draws = _draw_and_evaluate(model, guide, n_samples)
    else:
        log_ratios_np, draws = _draw_and_evaluate(model, guide, n_samples)

    log_ratios_tensor = torch.as_tensor(log_ratios_np, dtype=torch.float64, device=device)
    elbo_val = float(np.mean(log_ratios_np))

    if np.any(np.isnan(log_ratios_np)):
        log_z_val = math.nan
    elif not np.any(np.isfinite(log_ratios_np)):
        log_z_val = float(np.max(log_ratios_np))
    else:
        log_z_val = float(torch.logsumexp(log_ratios_tensor, dim=0).item() - math.log(n_samples))

    all_finite = bool(np.all(np.isfinite(log_ratios_np)))
    const_tol = 1e-5 if model_dtype == torch.float32 else 1e-10
    if all_finite and float(np.max(log_ratios_np) - np.min(log_ratios_np)) <= const_tol * max(
        1.0, abs(float(np.max(log_ratios_np)))
    ):
        # Exact posterior match: all importance ratios are identical up to numerical precision.
        lw = np.full(n_samples, -math.log(n_samples), dtype=np.float64)
        khat = 0.0
        log_z_psis_val = log_z_val
    else:
        lw, khat = psis(log_ratios_np, r_eff=1.0, truncate=True)
        khat = float(khat)
        log_z_psis_val = _compute_log_z_psis(log_ratios_np, lw, log_z_val)

    weights_np = np.exp(lw)
    w_sum = float(np.sum(weights_np))
    if math.isfinite(w_sum) and w_sum > 0.0:
        weights_np = weights_np / w_sum
        ess_val = float(1.0 / np.sum(weights_np ** 2))
    else:
        ess_val = math.nan
    weights_tensor = torch.as_tensor(weights_np, dtype=torch.float64, device=device)

    if math.isfinite(khat) and khat < 0.5:
        status = "good"
        ok = True
    elif math.isfinite(khat) and khat < 0.7:
        status = "ok"
        ok = True
    else:
        status = "bad"
        ok = False

    dim = sum(parameter.unconstrained_value.numel() for parameter in model.params.values())
    warnings_list: list[str] = []
    issues_list: list[str] = []
    if not math.isfinite(khat):
        msg = (
            "Estimated Pareto shape k-hat is not finite (too few samples or degenerate importance weights). "
            "Increase n_samples or inspect the variational guide."
        )
        warnings_list.append(msg)
        issues_list.append(msg)
    elif khat >= 0.7:
        msg = (
            f"High Pareto shape k-hat = {khat:.3f} (>= 0.7): the variational approximation differs "
            "substantially from the posterior and PSIS reweighting is unreliable. Consider upgrading the "
            "guide family (e.g. full_rank, low_rank, or a structured Group) or running MCMC."
        )
        warnings_list.append(msg)
        issues_list.append(msg)
    elif khat >= 0.5:
        warnings_list.append(
            f"Moderate Pareto shape k-hat = {khat:.3f} (0.5 <= k-hat < 0.7): the variational approximation "
            "is somewhat mismatched from the posterior. PSIS reweighting (.psis_mean(), .psis_sd(), "
            ".resample()) can reduce bias, or consider a more flexible guide."
        )
    if dim >= _HIGH_DIM_THRESHOLD:
        warnings_list.append(
            f"High-dimensional latent space (dim={dim}): global PSIS k-hat can be conservative in high "
            "dimensions because importance weights degenerate even under modest per-coordinate errors."
        )

    if warn_on_issues and warnings_list:
        from warnings import warn

        warn("\n".join(warnings_list), stacklevel=3)

    return VIDiagnosticsResult(
        khat=khat,
        elbo=elbo_val,
        log_z=log_z_val,
        log_z_psis=log_z_psis_val,
        ess=ess_val,
        weights=weights_tensor,
        log_ratios=log_ratios_tensor,
        draws=draws,
        ok=ok,
        status=status,
        warnings=warnings_list,
        issues=issues_list,
    )
