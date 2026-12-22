"""Consolidated MCMC diagnostic checks."""

from dataclasses import dataclass
import math
from warnings import warn

import torch

from ._bfmi import bfmi
from ._effective_sample_size import effective_sample_size
from ._gelman_rubin import gelman_rubin


@dataclass
class DiagnosticsResult:
    """Summary of MCMC convergence and sampler health diagnostics.

    Returned by :func:`check_diagnostics`.

    Attributes
    ----------
    ok : bool
        ``True`` if no diagnostic thresholds were violated.
    warnings : list of str
        Human-readable diagnostic warnings and recommendations.
    issues : list of str
        Threshold violations that caused ``ok`` to be ``False``.
    r_hat_max : float or None
        Maximum rank-normalized split R-hat across all parameter components.
    ess_bulk_min : float or None
        Minimum bulk effective sample size across all parameter components.
    ess_tail_min : float or None
        Minimum tail effective sample size across all parameter components.
    bfmi_min : float or None
        Minimum per-chain E-BFMI across Hamiltonian sampling blocks, or ``None``
        when no energy statistics were recorded.
    divergences : int
        Total number of post-warmup divergent transitions.
    max_treedepth_hits : int or None
        Total number of post-warmup transitions reaching ``max_treedepth``, or
        ``None`` when no tree-depth statistics were recorded.
    """

    ok: bool
    warnings: list[str]
    issues: list[str]
    r_hat_max: float | None
    ess_bulk_min: float | None
    ess_tail_min: float | None
    bfmi_min: float | None
    divergences: int
    max_treedepth_hits: int | None

    def __repr__(self):
        status = "OK" if self.ok else f"ISSUES ({len(self.issues)})"
        rhat = f"{self.r_hat_max:.4f}" if self.r_hat_max is not None else "None"
        ess_b = f"{self.ess_bulk_min:.1f}" if self.ess_bulk_min is not None else "None"
        ess_t = f"{self.ess_tail_min:.1f}" if self.ess_tail_min is not None else "None"
        bfmi_str = f"{self.bfmi_min:.3f}" if self.bfmi_min is not None else "None"
        return (
            f"DiagnosticsResult(status={status}, r_hat_max={rhat}, "
            f"ess_bulk_min={ess_b}, ess_tail_min={ess_t}, "
            f"bfmi_min={bfmi_str}, divergences={self.divergences}, "
            f"max_treedepth_hits={self.max_treedepth_hits})"
        )


def _extract_traces(result, include_deterministic: bool) -> dict[str, torch.Tensor]:
    traces = {}
    if hasattr(result, "trace"):
        traces.update(result.trace)
        if include_deterministic and hasattr(result, "deterministic_trace"):
            traces.update(result.deterministic_trace)
    elif isinstance(result, dict):
        traces = dict(result)
    else:
        raise TypeError("result must be a SamplingResult instance or a dictionary of tensors.")

    valid = {}
    for name, value in traces.items():
        tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
        if tensor.ndim >= 2:
            valid[name] = tensor
    return valid


def _count_divergences(result) -> int:
    if hasattr(result, "divergences") and result.divergences:
        return int(sum(result.divergences))
    sample_stats = getattr(result, "sample_stats", None)
    blocks = getattr(sample_stats, "blocks", []) if sample_stats is not None else []
    diverging_tensors = [
        torch.as_tensor(block["stats"]["diverging"]).bool()
        for block in blocks
        if "diverging" in block.get("stats", {})
    ]
    if not diverging_tensors:
        return 0
    if len(diverging_tensors) == 1:
        return int(diverging_tensors[0].sum().item())
    shapes = {t.shape for t in diverging_tensors}
    if len(shapes) == 1:
        return int(torch.stack(diverging_tensors, dim=0).any(dim=0).sum().item())
    return int(sum(int(t.sum().item()) for t in diverging_tensors))


def _flat_floats(metric_dict: dict[str, torch.Tensor]) -> list[float]:
    values = []
    for tensor in metric_dict.values():
        values.extend(float(v) for v in tensor.reshape(-1).tolist())
    return values


def check_diagnostics(
    result,
    r_hat_max: float = 1.01,
    ess_min: float | None = 100.0,
    ess_per_chain_min: float | None = None,
    bfmi_min: float = 0.3,
    max_treedepth: int | None = 10,
    treedepth_fraction_max: float = 0.05,
    include_deterministic: bool = False,
    warn_on_issues: bool = False,
    *,
    model=None,
    n_samples: int = 1000,
    seed: int | None = None,
) -> DiagnosticsResult:
    r"""Run convergence and posterior quality checks on MCMC results or variational guides.

    * For a :class:`~BayesianDLL.Samplers.SamplingResult` (or trace dict), checks
      rank-normalized split R-hat (:func:`gelman_rubin`), bulk and tail ESS
      (:func:`effective_sample_size`), divergences, E-BFMI (:func:`bfmi`), and
      max tree-depth saturation, returning a :class:`DiagnosticsResult`.
    * For a fitted :class:`~BayesianDLL.Variational.BaseGuide` (e.g.
      :class:`~BayesianDLL.Variational.Guide` or
      :class:`~BayesianDLL.Variational.LaplaceApproximation`), runs PSIS-VI
      diagnostics (Yao et al., 2018) on :math:`\log p(z, y) - \log q(z)`,
      returning a :class:`VIDiagnosticsResult`.

    Parameters
    ----------
    result : SamplingResult, dict[str, Tensor], or BaseGuide
        MCMC sampling output, trace dictionary, or fitted variational guide.
    r_hat_max : float, default 1.01
        (MCMC) Maximum acceptable rank-normalized split R-hat.
    ess_min : float or None, default 100.0
        (MCMC) Minimum acceptable total bulk and tail ESS (ignored if ``None``).
    ess_per_chain_min : float or None, optional
        (MCMC) Minimum acceptable bulk and tail ESS per chain. When set, the
        threshold is ``max(ess_min or 0, ess_per_chain_min * n_chains)``.
    bfmi_min : float, default 0.3
        (MCMC) Minimum acceptable E-BFMI per chain for Hamiltonian blocks.
    max_treedepth : int or None, default 10
        (MCMC) NUTS tree depth checked for saturation (ignored if ``None``).
    treedepth_fraction_max : float, default 0.05
        (MCMC) Maximum acceptable fraction of transitions hitting ``max_treedepth``.
    include_deterministic : bool, default False
        (MCMC) Whether to include ``result.deterministic_trace`` in R-hat and ESS.
    warn_on_issues : bool, default False
        If ``True``, emit a :class:`UserWarning` when ``warnings`` is non-empty.
    model : Model, optional
        (VI) Model to evaluate the guide against; defaults to ``result.model``.
    n_samples : int, default 1000
        (VI) Number of independent draws from the guide.
    seed : int, optional
        (VI) Random seed for reproducible draws.

    Returns
    -------
    DiagnosticsResult or VIDiagnosticsResult
        Diagnostic summary with ``ok``, ``warnings``, and ``issues``.
    """
    from ..Variational._guide import BaseGuide

    if isinstance(result, BaseGuide):
        from ._vi_diagnostics import vi_diagnostics as _check_vi

        return _check_vi(
            model,
            result,
            n_samples=n_samples,
            seed=seed,
            warn_on_issues=warn_on_issues,
        )

    traces = _extract_traces(result, include_deterministic=include_deterministic)
    issues: list[str] = []
    warnings_list: list[str] = []

    rhat_val: float | None = None
    ess_bulk_val: float | None = None
    ess_tail_val: float | None = None

    if traces:
        first = next(iter(traces.values()))
        n_chains, n_draws = int(first.shape[0]), int(first.shape[1])

        if n_chains == 1:
            warnings_list.append(
                "Only 1 chain was sampled; between-chain convergence cannot be verified."
            )

        if n_draws >= 4:
            rhat_dict = gelman_rubin(traces, method="rank")
            rhat_values = _flat_floats(rhat_dict)
            if rhat_values:
                if any(math.isinf(v) for v in rhat_values):
                    rhat_val = math.inf
                elif all(math.isnan(v) for v in rhat_values):
                    rhat_val = math.nan
                else:
                    finite_rhat = [v for v in rhat_values if math.isfinite(v)]
                    rhat_val = max(finite_rhat)
                if math.isinf(rhat_val) or math.isnan(rhat_val) or rhat_val > r_hat_max:
                    msg = (
                        f"High or non-finite R-hat: max R-hat is {rhat_val:.4f} "
                        f"(threshold {r_hat_max}). Chains have not mixed well."
                    )
                    issues.append(msg)
                    warnings_list.append(msg)

            ess_bulk_values = _flat_floats(effective_sample_size(traces, method="bulk"))
            ess_tail_values = _flat_floats(effective_sample_size(traces, method="tail"))
            if ess_bulk_values:
                ess_bulk_val = (
                    math.nan
                    if any(math.isnan(v) for v in ess_bulk_values)
                    else min(ess_bulk_values)
                )
            if ess_tail_values:
                ess_tail_val = (
                    math.nan
                    if any(math.isnan(v) for v in ess_tail_values)
                    else min(ess_tail_values)
                )

            ess_threshold: float | None = None
            if ess_min is not None and ess_per_chain_min is not None:
                ess_threshold = max(float(ess_min), float(ess_per_chain_min) * n_chains)
            elif ess_per_chain_min is not None:
                ess_threshold = float(ess_per_chain_min) * n_chains
            elif ess_min is not None:
                ess_threshold = float(ess_min)

            if ess_threshold is not None:
                if ess_bulk_val is not None and (not math.isfinite(ess_bulk_val) or ess_bulk_val < ess_threshold):
                    msg = (
                        f"Low bulk ESS: min bulk ESS is {ess_bulk_val:.1f} "
                        f"(threshold {ess_threshold:.1f}). Consider drawing more samples."
                    )
                    issues.append(msg)
                    warnings_list.append(msg)
                if ess_tail_val is not None and (not math.isfinite(ess_tail_val) or ess_tail_val < ess_threshold):
                    msg = (
                        f"Low tail ESS: min tail ESS is {ess_tail_val:.1f} "
                        f"(threshold {ess_threshold:.1f}). Tail quantiles may be unreliable."
                    )
                    issues.append(msg)
                    warnings_list.append(msg)
        else:
            msg = (
                f"Too few draws per chain ({n_draws} < 4) to compute split-chain R-hat and ESS."
            )
            issues.append(msg)
            warnings_list.append(msg)

    divergences = _count_divergences(result)
    if divergences > 0:
        msg = (
            f"Divergences detected: {divergences} divergent transition(s) after warmup. "
            "Increase target acceptance probability (delta) or reparameterize the model."
        )
        issues.append(msg)
        warnings_list.append(msg)

    sample_stats = getattr(result, "sample_stats", None)
    blocks = getattr(sample_stats, "blocks", []) if sample_stats is not None else []

    bfmi_values: list[float] = []
    for block in blocks:
        stats = block.get("stats", {})
        if "energy" in stats:
            energy = torch.as_tensor(stats["energy"])
            if (energy.ndim == 1 and energy.shape[0] >= 2) or (energy.ndim == 2 and energy.shape[1] >= 2):
                bfmi_values.extend(float(v) for v in bfmi(energy).reshape(-1).tolist())

    bfmi_min_val: float | None = None
    if bfmi_values:
        bfmi_min_val = math.nan if any(math.isnan(v) for v in bfmi_values) else min(bfmi_values)
        if not math.isfinite(bfmi_min_val) or bfmi_min_val < bfmi_min:
            msg = (
                f"Low E-BFMI: min E-BFMI is {bfmi_min_val:.3f} (threshold {bfmi_min}). "
                "The sampler may explore heavy tails poorly; consider reparameterizing."
            )
            issues.append(msg)
            warnings_list.append(msg)

    max_treedepth_hits: int | None = None
    if max_treedepth is not None:
        total_hits = 0
        total_transitions = 0
        saw_tree_depth = False
        for block in blocks:
            stats = block.get("stats", {})
            if "tree_depth" in stats:
                saw_tree_depth = True
                td = torch.as_tensor(stats["tree_depth"])
                total_hits += int((td >= max_treedepth).sum().item())
                total_transitions += int(td.numel())
        if saw_tree_depth:
            max_treedepth_hits = total_hits
            if total_hits > 0:
                frac = total_hits / max(1, total_transitions)
                msg = (
                    f"Max tree depth reached: {total_hits} of {total_transitions} transitions "
                    f"({100 * frac:.1f}%) reached tree depth >= {max_treedepth}. "
                    "Consider increasing max_depth or reparameterizing."
                )
                warnings_list.append(msg)
                if frac > treedepth_fraction_max:
                    issues.append(msg)

    ok = len(issues) == 0
    if warn_on_issues and warnings_list:
        warn("\n".join(warnings_list), stacklevel=2)

    return DiagnosticsResult(
        ok=ok,
        warnings=warnings_list,
        issues=issues,
        r_hat_max=rhat_val,
        ess_bulk_min=ess_bulk_val,
        ess_tail_min=ess_tail_val,
        bfmi_min=bfmi_min_val,
        divergences=divergences,
        max_treedepth_hits=max_treedepth_hits,
    )
