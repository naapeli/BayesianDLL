"""Simulation-Based Calibration (SBC) for Bayesian inference validation.

References
----------
Talts, Betancourt, Simpson, Vehtari and Gelman (2018). Validating Bayesian
Inference Algorithms with Simulation-Based Calibration. arXiv:1804.06788.
"""

from dataclasses import dataclass
from itertools import product

import torch
from tqdm import tqdm


@dataclass
class SBCResult:
    """Result of Simulation-Based Calibration (:func:`sbc`).

    Attributes
    ----------
    ranks : dict[str, Tensor]
        Integer rank statistics of shape ``(n_simulations, *param_shape)`` in
        ``{0, ..., max_rank}``, counting posterior draws strictly less than the
        true prior draw (with uniform random tie-breaking).
    max_rank : int
        Total number of (thinned, pooled) posterior draws per simulation.
    prior_draws : dict[str, Tensor]
        True prior draws of shape ``(n_simulations, *param_shape)``.
    p_values : dict[str, Tensor]
        Chi-squared uniformity test p-values per scalar parameter component,
        of shape ``param_shape``. Small p-values (e.g. < 0.01) indicate
        miscalibration.
    n_simulations : int
        Number of prior predictive simulations evaluated.
    parameters : list of str
        Parameter names included in the calibration check.
    """

    ranks: dict[str, torch.Tensor]
    max_rank: int
    prior_draws: dict[str, torch.Tensor]
    p_values: dict[str, torch.Tensor]
    n_simulations: int
    parameters: list[str]

    @property
    def normalized_ranks(self) -> dict[str, torch.Tensor]:
        """Ranks normalized to ``[0, 1]`` (``ranks / max_rank``)."""
        if self.max_rank <= 0:
            return {name: r.to(torch.float64) for name, r in self.ranks.items()}
        return {name: r.to(torch.float64) / float(self.max_rank) for name, r in self.ranks.items()}

    def summary(self):
        """Return a :class:`pandas.DataFrame` summarizing SBC calibration per component."""
        import pandas as pd

        rows = []
        index = []
        norm = self.normalized_ranks
        for name in self.parameters:
            r = self.ranks[name].cpu()
            nr = norm[name].cpu()
            pv = self.p_values[name].cpu()
            extra_shape = r.shape[1:]
            indices = [()] if len(extra_shape) == 0 else list(product(*(range(d) for d in extra_shape)))
            for idx in indices:
                label = name if len(idx) == 0 else f"{name}[{','.join(str(i) for i in idx)}]"
                sl = (slice(None),) + idx
                r_c = r[sl].to(torch.float64)
                nr_c = nr[sl]
                p_val = float(pv[idx].item()) if len(idx) > 0 else float(pv.item())
                rows.append({
                    "mean_norm_rank": float(nr_c.mean().item()),
                    "std_norm_rank": float(nr_c.std(unbiased=True).item()) if nr_c.numel() > 1 else 0.0,
                    "min_rank": int(r_c.min().item()),
                    "max_rank": int(r_c.max().item()),
                    "p_value": p_val,
                })
                index.append(label)
        return pd.DataFrame(rows, index=index)

    def __repr__(self):
        all_p = [float(v.item()) for pv in self.p_values.values() for v in pv.reshape(-1)]
        min_p = min(all_p) if all_p else float("nan")
        return (
            f"SBCResult(n_simulations={self.n_simulations}, max_rank={self.max_rank}, "
            f"parameters={self.parameters}, min_p_value={min_p:.4f})"
        )


def _uniformity_pvalue(ranks_1d: torch.Tensor, max_rank: int) -> float:
    """Pearson chi-squared uniformity test p-value on discrete ranks ``0..max_rank``."""
    n_sim = int(ranks_1d.numel())
    if max_rank < 1 or n_sim < 2:
        return 1.0
    n_bins = min(max_rank + 1, max(2, n_sim // 5) if n_sim >= 10 else max(2, n_sim), 20)
    if n_bins < 2:
        return 1.0

    bins = (ranks_1d.to(torch.int64) * n_bins) // (max_rank + 1)
    bins = bins.clamp(0, n_bins - 1)
    observed = torch.bincount(bins, minlength=n_bins).to(torch.float64)

    all_ranks = torch.arange(max_rank + 1, dtype=torch.int64)
    all_bins = (all_ranks * n_bins) // (max_rank + 1)
    theory_counts = torch.bincount(all_bins, minlength=n_bins).to(torch.float64)
    expected = float(n_sim) * (theory_counts / float(max_rank + 1))

    nonzero = expected > 0
    if int(nonzero.sum().item()) < 2:
        return 1.0
    chi2 = ((observed[nonzero] - expected[nonzero]) ** 2 / expected[nonzero]).sum()
    df = int(nonzero.sum().item()) - 1
    return float(torch.special.gammaincc(torch.tensor(df / 2.0, dtype=torch.float64), chi2 / 2.0).item())


def _extract_param_trace(res, name: str) -> torch.Tensor:
    if hasattr(res, "trace"):
        if name in res.trace:
            return torch.as_tensor(res.trace[name])
        if hasattr(res, "deterministic_trace") and name in res.deterministic_trace:
            return torch.as_tensor(res.deterministic_trace[name])
        raise KeyError(f"Parameter '{name}' not found in fit result.")
    if isinstance(res, dict):
        if name not in res:
            raise KeyError(f"Parameter '{name}' not found in fit result.")
        return torch.as_tensor(res[name])
    raise TypeError(f"fit callable must return a SamplingResult or dict of tensors, got {type(res).__name__}.")


def sbc(
    model,
    n_simulations: int = 50,
    fit=None,
    n_samples: int = 200,
    warmup: int = 200,
    n_chains: int = 2,
    thin: int = 1,
    parameters: list[str] | None = None,
    show_progress: bool = True,
    **fit_kwargs,
) -> SBCResult:
    """Run Simulation-Based Calibration (SBC) on a probabilistic model.

    Generates ``n_simulations`` prior parameter draws and corresponding synthetic
    datasets from ``model`` via :meth:`~BayesianDLL.Model.prior_predicative`.
    For each synthetic dataset, conditions a copy of ``model`` (without mutating
    the original model), runs posterior inference via ``fit`` (defaulting to
    ``conditioned.sample(n_samples, warmup, n_chains=n_chains, ...)``), and
    computes the rank statistic of each true prior draw within the thinned,
    pooled posterior draws. If inference is well-calibrated, ranks are uniformly
    distributed on ``{0, ..., max_rank}``.

    Parameters
    ----------
    model : Model
        A compiled :class:`~BayesianDLL.Model` with at least one random
        parameter and at least one :class:`~BayesianDLL.ObservedParameter`.
    n_simulations : int, default 50
        Number of prior predictive datasets and posterior fits to run.
    fit : callable, optional
        Custom inference callable ``fit(conditioned_model)`` (or
        ``fit(conditioned_model, **fit_kwargs)``) returning a
        :class:`~BayesianDLL.Samplers.SamplingResult` or a ``dict`` of traces
        of shape ``(n_chains, n_samples, *param_shape)``. Useful for calibrating
        alternative inference algorithms such as BBVI or Laplace approximation.
        When ``None``, uses ``conditioned_model.sample(...)``.
    n_samples : int, default 200
        Number of post-warmup draws per chain for the default MCMC sampler.
    warmup : int, default 200
        Number of warmup steps per chain for the default MCMC sampler.
    n_chains : int, default 2
        Number of chains for the default MCMC sampler.
    thin : int, default 1
        Thinning step along the draw axis before pooling chains to reduce
        autocorrelation in rank statistics.
    parameters : list of str, optional
        Parameter names to track. Defaults to all random (and enumerated)
        parameters in ``model``.
    show_progress : bool, default True
        Whether to display a ``tqdm`` progress bar over simulations.
    **fit_kwargs
        Additional keyword arguments forwarded to ``conditioned_model.sample``
        (or to ``fit`` if provided).

    Returns
    -------
    SBCResult
        Calibration results containing ``ranks``, ``max_rank``, ``prior_draws``,
        ``p_values``, ``n_simulations``, and ``parameters``.
    """
    if n_simulations < 1:
        raise ValueError(f"n_simulations must be >= 1, got {n_simulations}.")
    if thin < 1:
        raise ValueError(f"thin must be >= 1, got {thin}.")
    if fit is not None and not callable(fit):
        raise TypeError("fit must be callable or None.")
    if not getattr(model, "observed_params", None):
        raise ValueError("SBC requires a model with at least one ObservedParameter.")
    if not getattr(model, "params", None) and not getattr(model, "enumerated_params", None):
        raise ValueError("SBC requires a model with at least one random parameter.")

    prior_pred = model.prior_predicative(
        n_samples=n_simulations, samples_per_step=1, progress_bar=False
    )
    prior_result = prior_pred.prior

    if parameters is None:
        selected = list(prior_result.trace.keys())
    else:
        selected = list(parameters)
        for name in selected:
            if name not in prior_result:
                raise KeyError(f"Parameter '{name}' not found in model parameters.")
    if not selected:
        raise ValueError("No parameters selected for SBC.")

    prior_draws = {
        name: prior_result[name][0].detach().cpu().clone()
        for name in selected
    }
    rank_accum: dict[str, list[torch.Tensor]] = {name: [] for name in selected}
    max_rank: int | None = None

    iterator = tqdm(
        range(n_simulations),
        desc="SBC simulations",
        disable=not show_progress,
    )
    for sim_idx in iterator:
        synthetic_obs = {
            obs_name: obs_samples[sim_idx, 0].detach().cpu()
            for obs_name, obs_samples in prior_pred.samples.items()
        }
        conditioned = model.condition(synthetic_obs)

        if fit is None:
            sim_kwargs = {"progress_bar": False, **fit_kwargs}
            if "seed" in sim_kwargs and sim_kwargs["seed"] is not None:
                sim_kwargs["seed"] = int(sim_kwargs["seed"]) + sim_idx
            res = conditioned.sample(n_samples, warmup, n_chains=n_chains, **sim_kwargs)
        else:
            res = fit(conditioned, **fit_kwargs) if fit_kwargs else fit(conditioned)

        for name in selected:
            post = _extract_param_trace(res, name).detach().cpu()
            if post.ndim < 2:
                raise ValueError(
                    f"Posterior trace for '{name}' must have shape (n_chains, n_samples, ...), got {tuple(post.shape)}."
                )
            thinned = post[:, ::thin]
            param_shape = prior_draws[name].shape[1:]
            pooled = thinned.reshape(-1, *param_shape)
            n_post = int(pooled.shape[0])
            if max_rank is None:
                max_rank = n_post
            elif n_post != max_rank:
                raise ValueError(
                    f"Inconsistent number of posterior draws across simulations/parameters: expected {max_rank}, got {n_post}."
                )

            true_val = prior_draws[name][sim_idx].reshape(-1).to(dtype=pooled.dtype)
            flat_post = pooled.reshape(n_post, -1)
            less = (flat_post < true_val.unsqueeze(0)).sum(dim=0).to(torch.int64)
            equal = (flat_post == true_val.unsqueeze(0)).sum(dim=0).to(torch.int64)
            if bool((equal > 0).any()):
                for j in range(equal.numel()):
                    eq_count = int(equal[j].item())
                    if eq_count > 0:
                        less[j] = less[j] + int(torch.randint(0, eq_count + 1, ()).item())
            rank_accum[name].append(less.reshape(param_shape))

    assert max_rank is not None
    ranks = {name: torch.stack(rank_accum[name], dim=0) for name in selected}

    p_values: dict[str, torch.Tensor] = {}
    for name in selected:
        r = ranks[name]
        param_shape = r.shape[1:]
        flat_r = r.reshape(n_simulations, -1)
        p_flat = torch.tensor(
            [_uniformity_pvalue(flat_r[:, j], max_rank) for j in range(flat_r.shape[1])],
            dtype=torch.float64,
        )
        p_values[name] = p_flat.reshape(param_shape)

    return SBCResult(
        ranks=ranks,
        max_rank=max_rank,
        prior_draws=prior_draws,
        p_values=p_values,
        n_simulations=n_simulations,
        parameters=selected,
    )
