"""Diagnostic, calibration, and model-evaluation plots."""

from __future__ import annotations

from itertools import product
import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from .._bfmi import _energy_from, bfmi
from .._information_criteria import ELPDResult, _log_likelihood_arrays, psis
from .._numerics import _betainc, gaussian_kde, rankdata
from .._ppc import _replicated_datasets
from .._sbc import SBCResult
from .._summary import _hdi


def _select_trace_components(
    result,
    parameters: list[str] | None = None,
    vars: str = "random",
) -> list[tuple[str, np.ndarray]]:
    """Return ``[(label, array_of_shape_(n_chains, n_samples))]`` from a SamplingResult or dict."""
    if vars not in ("random", "deterministic", "all"):
        raise ValueError('vars should be in ["random", "deterministic", "all"].')

    traces = {}
    if hasattr(result, "trace"):
        if vars in ("random", "all"):
            traces.update(result.trace)
        if vars in ("deterministic", "all"):
            traces.update(getattr(result, "deterministic_trace", {}))
    elif isinstance(result, dict):
        traces = dict(result)
    else:
        raise TypeError("result must be a SamplingResult instance or a dictionary of tensors.")

    selected = [
        (name, values)
        for name, values in traces.items()
        if parameters is None or name in parameters
    ]

    components: list[tuple[str, np.ndarray]] = []
    for name, raw in selected:
        tensor = torch.as_tensor(raw).detach().cpu()
        if tensor.ndim < 2:
            continue
        arr = tensor.to(torch.float64).numpy()
        extra_shape = arr.shape[2:]
        has_dims = hasattr(result, "format_index") and name in getattr(result, "dims", {})
        if len(extra_shape) == 0:
            components.append((name, arr))
        elif extra_shape == (1,) and not has_dims:
            components.append((name, arr[:, :, 0]))
        else:
            for idx in product(*(range(d) for d in extra_shape)):
                if has_dims:
                    label = result.format_index(name, idx)
                else:
                    label = f"{name}[{','.join(str(i) for i in idx)}]"
                components.append((label, arr[(slice(None), slice(None)) + idx]))

    if not components:
        raise ValueError("No posterior parameter components were selected for plotting.")
    return components


def _make_grid_axes(
    n_panels: int,
    axes=None,
    panel_size: tuple[float, float] = (4.5, 3.2),
    max_cols: int = 3,
) -> np.ndarray:
    """Create or validate a flat numpy array of ``n_panels`` matplotlib Axes."""
    if axes is None:
        ncols = min(max_cols, n_panels)
        nrows = math.ceil(n_panels / ncols)
        fig, grid = plt.subplots(
            nrows,
            ncols,
            squeeze=False,
            figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
            layout="constrained",
        )
        flat = list(grid.ravel())
        for extra_ax in flat[n_panels:]:
            fig.delaxes(extra_ax)
        return np.asarray(flat[:n_panels], dtype=object)

    axes_arr = np.asarray(axes, dtype=object).ravel()
    if axes_arr.size != n_panels:
        raise ValueError(f"axes must contain exactly {n_panels} axes; got {axes_arr.size}.")
    return axes_arr


def _ks_band(n: int, alpha: float = 0.05) -> float:
    """Simultaneous Kolmogorov-Smirnov confidence band half-width with finite-sample correction."""
    if n <= 0:
        return 1.0
    c = math.sqrt(-0.5 * math.log(alpha / 2.0))
    return min(1.0, c / (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)))


def _binomial_cdf(k: int, n: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    return 1.0 - _betainc(k + 1.0, float(n - k), p)


def _binomial_ci(n: int, p: float, level: float = 0.95) -> tuple[int, int]:
    """Exact two-sided ``level`` quantile interval ``(low, high)`` for ``Binomial(n, p)``."""
    if n <= 0 or p <= 0.0:
        return 0, 0
    if p >= 1.0:
        return n, n
    alpha_low = (1.0 - level) / 2.0
    alpha_high = 1.0 - alpha_low

    def first_at_least(target: float) -> int:
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if _binomial_cdf(mid, n, p) >= target:
                hi = mid
            else:
                lo = mid + 1
        return lo

    return first_at_least(alpha_low), first_at_least(alpha_high)


def _plot_ecdf_panel(
    ax,
    u_series: list[np.ndarray],
    kind: str,
    title: str,
    xlabel: str,
    labels: list[str] | None = None,
    colors: list | None = None,
    show_99: bool = False,
    show_legend: bool = True,
):
    """Draw ECDF or ECDF-difference curves for values in ``[0, 1]`` with uniform bands."""
    t = np.linspace(0.0, 1.0, 250)
    n_ref = min(len(u) for u in u_series)
    eps95 = _ks_band(n_ref, 0.05)

    if kind == "ecdf":
        lo95 = np.maximum(0.0, t - eps95)
        hi95 = np.minimum(1.0, t + eps95)
        ax.fill_between(t, lo95, hi95, color="lightgray", alpha=0.55, label="95% uniform band")
        ax.plot(t, t, color="black", linestyle="--", linewidth=1.1)
        ax.set_ylabel("ECDF")
    else:
        if show_99:
            eps99 = _ks_band(n_ref, 0.01)
            lo99 = np.maximum(-t, -eps99)
            hi99 = np.minimum(1.0 - t, eps99)
            ax.fill_between(t, lo99, hi99, color="gainsboro", alpha=0.5, label="99% uniform band")
        lo95 = np.maximum(-t, -eps95)
        hi95 = np.minimum(1.0 - t, eps95)
        ax.fill_between(t, lo95, hi95, color="silver", alpha=0.6, label="95% uniform band")
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.1)
        ax.set_ylabel("ECDF difference")

    for idx, u in enumerate(u_series):
        sorted_u = np.sort(np.asarray(u, dtype=np.float64))
        ecdf_vals = np.searchsorted(sorted_u, t, side="right") / float(sorted_u.size)
        y = ecdf_vals if kind == "ecdf" else ecdf_vals - t
        kwargs = {"where": "post", "linewidth": 1.6, "alpha": 0.9}
        if labels is not None:
            kwargs["label"] = labels[idx]
        if colors is not None:
            kwargs["color"] = colors[idx]
        ax.step(t, y, **kwargs)

    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    if show_legend and (labels is not None or len(u_series) == 1):
        legend_loc = "upper left" if kind == "ecdf" else "upper right"
        ax.legend(loc=legend_loc, fontsize="small", framealpha=0.85)


def _diverging_mask(result, total_draws: int) -> np.ndarray | None:
    sample_stats = getattr(result, "sample_stats", None)
    blocks = getattr(sample_stats, "blocks", []) if sample_stats is not None else []
    masks = []
    for block in blocks:
        stats = block.get("stats", {})
        if "diverging" in stats:
            div = torch.as_tensor(stats["diverging"]).detach().cpu().bool().reshape(-1)
            if div.numel() == total_draws:
                masks.append(div.numpy())
    if not masks:
        return None
    combined = masks[0].copy()
    for m in masks[1:]:
        combined |= m
    return combined


def _kde_2d(x: np.ndarray, y: np.ndarray, grid_size: int = 50):
    """2D Gaussian product-kernel density estimate using Scott's rule."""
    if x.size > 2000:
        idx = np.linspace(0, x.size - 1, 2000, dtype=int)
        x_sub, y_sub = x[idx], y[idx]
    else:
        x_sub, y_sub = x, y

    sx = float(np.std(x_sub, ddof=1)) if x_sub.size > 1 else 0.0
    sy = float(np.std(y_sub, ddof=1)) if y_sub.size > 1 else 0.0
    if sx <= 0.0 or sy <= 0.0 or not (math.isfinite(sx) and math.isfinite(sy)):
        return None

    factor = x_sub.size ** (-1.0 / 6.0)
    hx = sx * factor
    hy = sy * factor

    gx = np.linspace(float(x.min()), float(x.max()), grid_size)
    gy = np.linspace(float(y.min()), float(y.max()), grid_size)
    dx = (gx[:, None] - x_sub[None, :]) / hx
    dy = (gy[:, None] - y_sub[None, :]) / hy
    kx = np.exp(-0.5 * dx * dx)
    ky = np.exp(-0.5 * dy * dy)
    density = (ky @ kx.T) / (x_sub.size * 2.0 * math.pi * hx * hy)
    return gx, gy, density


def plot_rank(
    result,
    parameters: list[str] | None = None,
    bins: int = 20,
    kind: str = "hist",
    axes=None,
    vars: str = "random",
) -> np.ndarray:
    """Plot posterior rank diagnostics across chains (Vehtari et al. 2021).

    For well-mixing chains, normalized ranks pooled across chains are uniformly
    distributed within each chain. Deviations from uniformity reveal poor mixing
    or between-chain bias even when trace plots look stationary.

    Parameters
    ----------
    result : SamplingResult or dict[str, Tensor]
        Sampling draws of shape ``(n_chains, n_samples, *event_shape)``.
    parameters : list of str, optional
        Names of parameters to plot; all selected by ``vars`` by default.
    bins : int, default 20
        Number of bins for ``kind="hist"``.
    kind : {"hist", "ecdf", "ecdf_diff"}, default "hist"
        - ``"hist"``: stepped rank histograms per chain with a 95% uniform
          binomial confidence band.
        - ``"ecdf"``: per-chain rank ECDF with a 95% uniform confidence band.
        - ``"ecdf_diff"``: per-chain ECDF difference ``ECDF(u) - u`` with a
          95% uniform confidence band.
    axes : array-like of matplotlib.axes.Axes, optional
        Axes to draw into (one per scalar parameter component).
    vars : {"random", "deterministic", "all"}, default "random"
        Which traces of a ``SamplingResult`` to include.

    Returns
    -------
    numpy.ndarray
        1D array of the populated :class:`matplotlib.axes.Axes`.
    """
    if kind not in ("hist", "ecdf", "ecdf_diff"):
        raise ValueError("kind should be in ['hist', 'ecdf', 'ecdf_diff'].")
    if bins < 1:
        raise ValueError(f"bins must be >= 1, got {bins}.")

    created_fig = axes is None
    components = _select_trace_components(result, parameters=parameters, vars=vars)
    axes_arr = _make_grid_axes(len(components), axes=axes)

    cmap = plt.get_cmap("tab10")
    for ax, (label, chains) in zip(axes_arr, components):
        n_chains, n_samples = chains.shape
        total = n_chains * n_samples
        ranks = rankdata(torch.from_numpy(chains.reshape(-1))).numpy().reshape(n_chains, n_samples)
        u_chains = (ranks - 0.5) / float(total)
        colors = [cmap(i % 10) for i in range(n_chains)]
        chain_labels = [f"Chain {i + 1}" for i in range(n_chains)]

        if kind == "hist":
            edges = np.linspace(0.0, 1.0, bins + 1)
            expected = n_samples / float(bins)
            ci_lo, ci_hi = _binomial_ci(n_samples, 1.0 / float(bins), level=0.95)
            ax.axhspan(ci_lo, ci_hi, color="lightgray", alpha=0.55, label="95% uniform band")
            ax.axhline(expected, color="black", linestyle="--", linewidth=1.1)
            for i in range(n_chains):
                ax.hist(
                    u_chains[i],
                    bins=edges,
                    histtype="step",
                    linewidth=1.5,
                    color=colors[i],
                    label=chain_labels[i],
                )
            ax.set_xlim(0.0, 1.0)
            ax.set_xlabel("Normalized rank")
            ax.set_ylabel("Count")
            ax.set_title(label)
        else:
            _plot_ecdf_panel(
                ax,
                [u_chains[i] for i in range(n_chains)],
                kind=kind,
                title=label,
                xlabel="Normalized rank",
                labels=chain_labels,
                colors=colors,
                show_legend=False,
            )

    handles, leg_labels = axes_arr[0].get_legend_handles_labels()
    if handles:
        if created_fig:
            ncol = min(len(leg_labels), 5 if len(axes_arr) > 1 else 3)
            axes_arr[0].figure.legend(
                handles,
                leg_labels,
                loc="outside lower center",
                ncol=ncol,
                fontsize="small",
                frameon=True,
            )
        else:
            legend_loc = "upper left" if kind == "ecdf" else ("upper right" if kind == "ecdf_diff" else "best")
            axes_arr[0].legend(handles, leg_labels, loc=legend_loc, fontsize="small", framealpha=0.85)

    return axes_arr


def plot_pair(
    result,
    parameters: list[str] | None = None,
    divergences: bool = True,
    kind: str = "scatter",
    axes=None,
    vars: str = "random",
) -> np.ndarray:
    """Corner / pair plot of 1D marginals and pairwise 2D joint posterior draws.

    Parameters
    ----------
    result : SamplingResult or dict[str, Tensor]
        Sampling draws of shape ``(n_chains, n_samples, *event_shape)``.
    parameters : list of str, optional
        Names of parameters to include; all selected by ``vars`` by default.
    divergences : bool, default True
        Highlight divergent transitions (from ``sample_stats["diverging"]``)
        when available.
    kind : {"scatter", "kde"}, default "scatter"
        Off-diagonal representation: pairwise scatter points or 2D KDE contours.
    axes : array-like of matplotlib.axes.Axes, optional
        ``d x d`` array of axes where ``d`` is the number of scalar components.
    vars : {"random", "deterministic", "all"}, default "random"
        Which traces of a ``SamplingResult`` to include.

    Returns
    -------
    numpy.ndarray
        2D array of axes of shape ``(d, d)``.
    """
    if kind not in ("scatter", "kde"):
        raise ValueError("kind should be in ['scatter', 'kde'].")

    components = _select_trace_components(result, parameters=parameters, vars=vars)
    d = len(components)
    if d < 2:
        raise ValueError(f"plot_pair requires at least 2 parameter components; got {d}.")

    if axes is None:
        _, axes_arr = plt.subplots(
            d,
            d,
            squeeze=False,
            figsize=(2.7 * d, 2.7 * d),
            layout="constrained",
        )
    else:
        axes_arr = np.asarray(axes, dtype=object)
        if axes_arr.size != d * d:
            raise ValueError(f"axes must contain exactly {d * d} axes ({d} x {d}); got {axes_arr.size}.")
        axes_arr = axes_arr.reshape(d, d)

    flat_draws = [arr.reshape(-1) for _, arr in components]
    labels = [label for label, _ in components]
    n_total = flat_draws[0].size
    div_mask = _diverging_mask(result, n_total) if divergences else None
    has_div = div_mask is not None and bool(np.any(div_mask))

    for i in range(d):
        for j in range(d):
            ax = axes_arr[i, j]
            if i < j:
                ax.set_visible(False)
                continue

            if i == j:
                vals = flat_draws[i]
                vmin, vmax = float(vals.min()), float(vals.max())
                if vmax > vmin and vals.size >= 2:
                    grid = np.linspace(vmin, vmax, 200)
                    try:
                        pdf = gaussian_kde(torch.from_numpy(vals), torch.from_numpy(grid)).numpy()
                        ax.plot(grid, pdf, color="steelblue", linewidth=1.6)
                        ax.fill_between(grid, 0.0, pdf, color="steelblue", alpha=0.25)
                    except ValueError:
                        ax.hist(vals, bins=20, density=True, color="steelblue", alpha=0.45)
                else:
                    ax.axvline(vmin, color="steelblue", linewidth=2.0)
                if has_div:
                    ax.plot(
                        vals[div_mask],
                        np.zeros(int(div_mask.sum())),
                        "|",
                        color="red",
                        markersize=8,
                        zorder=5,
                    )
                ax.set_yticks([])
                ax.set_title(labels[i], fontsize="medium")
            else:
                x_vals = flat_draws[j]
                y_vals = flat_draws[i]
                if kind == "scatter":
                    if has_div:
                        ax.scatter(
                            x_vals[~div_mask],
                            y_vals[~div_mask],
                            s=10,
                            alpha=0.35,
                            color="steelblue",
                            edgecolors="none",
                        )
                    else:
                        ax.scatter(
                            x_vals,
                            y_vals,
                            s=10,
                            alpha=0.35,
                            color="steelblue",
                            edgecolors="none",
                        )
                else:
                    kde_res = _kde_2d(x_vals, y_vals)
                    if kde_res is not None:
                        gx, gy, density = kde_res
                        ax.contourf(gx, gy, density, levels=6, cmap="Blues")
                        ax.contour(gx, gy, density, levels=6, colors="steelblue", linewidths=0.7)
                    else:
                        ax.scatter(x_vals, y_vals, s=10, alpha=0.35, color="steelblue")

                if has_div:
                    ax.scatter(
                        x_vals[div_mask],
                        y_vals[div_mask],
                        s=32,
                        color="red",
                        marker="x",
                        linewidths=1.2,
                        zorder=5,
                        label="Divergent" if (i == 1 and j == 0) else "_nolegend_",
                    )
                    if i == 1 and j == 0:
                        ax.legend(loc="best", fontsize="x-small")

            if i == d - 1:
                ax.set_xlabel(labels[j])
            else:
                ax.tick_params(labelbottom=False)

            if j == 0 and i > 0:
                ax.set_ylabel(labels[i])
            elif i != j:
                ax.tick_params(labelleft=False)

    return axes_arr


def plot_energy(result, block: int | None = None, ax=None):
    """Plot marginal energy vs. energy transition distributions and per-chain E-BFMI.

    Compares the centred marginal Hamiltonian energy :math:`E - \\bar E` against
    the energy transition distribution :math:`E_n - E_{n-1}` (Betancourt 2016).
    Strong mismatch (a much narrower transition distribution) indicates poor
    exploration of the energy level sets.

    Parameters
    ----------
    result : SamplingResult or Tensor
        A :class:`SamplingResult` (or its ``sample_stats``) with NUTS energy
        statistics, or an energy tensor of shape ``(n_chains, n_draws)``.
    block : int, optional
        Sampling block index when several blocks record energies.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
    """
    energy = torch.as_tensor(_energy_from(result, block), dtype=torch.float64).detach().cpu()
    if energy.ndim == 1:
        energy = energy.unsqueeze(0)
    if energy.ndim != 2 or energy.shape[1] < 2:
        raise ValueError(f"energy must have shape (n_chains, n_draws) with n_draws >= 2, got {tuple(energy.shape)}.")

    bfmi_vals = bfmi(energy).detach().cpu().numpy()
    e_marg = (energy.reshape(-1) - energy.mean()).numpy()
    e_trans_t = torch.diff(energy, dim=1).reshape(-1)
    e_trans = (e_trans_t - e_trans_t.mean()).numpy()

    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.0), layout="constrained")

    lo = float(min(e_marg.min(), e_trans.min()))
    hi = float(max(e_marg.max(), e_trans.max()))
    if hi > lo:
        grid = np.linspace(lo, hi, 300)
        grid_t = torch.from_numpy(grid)
        for vals, label, color in (
            (e_marg, "Marginal energy", "steelblue"),
            (e_trans, "Energy transition", "darkorange"),
        ):
            try:
                pdf = gaussian_kde(torch.from_numpy(vals), grid_t).numpy()
                ax.plot(grid, pdf, color=color, linewidth=1.8, label=label)
                ax.fill_between(grid, 0.0, pdf, color=color, alpha=0.25)
            except ValueError:
                ax.hist(vals, bins=20, density=True, color=color, alpha=0.35, label=label)
    else:
        ax.axvline(lo, color="steelblue", linewidth=2.0, label="Energy (constant)")

    if bfmi_vals.size <= 6:
        bfmi_str = ", ".join(f"{v:.2f}" for v in bfmi_vals)
        subtitle = f"E-BFMI: [{bfmi_str}]"
    else:
        subtitle = f"E-BFMI: min={bfmi_vals.min():.2f}, mean={bfmi_vals.mean():.2f}"

    ax.set_xlabel("Centred energy")
    ax.set_ylabel("Density")
    ax.set_title(f"Energy Diagnostic ({subtitle})")
    ax.legend(loc="best")
    return ax


def _normalize_forest_inputs(results, labels) -> list[tuple[str, object]]:
    if isinstance(results, dict):
        if results and all(isinstance(v, (torch.Tensor, np.ndarray)) for v in results.values()):
            items = [("Model", results)]
        else:
            items = list(results.items())
    elif isinstance(results, (list, tuple)):
        items = [(f"Model {i + 1}", r) for i, r in enumerate(results)]
    else:
        items = [("Model", results)]

    if not items:
        raise ValueError("results must not be empty.")
    if labels is not None:
        if len(labels) != len(items):
            raise ValueError(f"Expected {len(items)} labels, got {len(labels)}.")
        items = [(str(lbl), r) for lbl, (_, r) in zip(labels, items)]
    return items


def plot_forest(
    results,
    parameters: list[str] | None = None,
    hdi_prob: float = 0.94,
    ci_kind: str = "eti",
    labels: list[str] | None = None,
    ax=None,
    vars: str = "random",
):
    """Forest plot of posterior medians and credible intervals for one or more results.

    Parameters
    ----------
    results : SamplingResult, dict, or sequence of SamplingResult
        A single sampling result/trace dict, a sequence of results, or a dict
        mapping model/method labels to results (e.g. ``{"NUTS": r1, "BBVI": r2}``).
    parameters : list of str, optional
        Names of parameters to include; all selected by ``vars`` by default.
    hdi_prob : float, default 0.94
        Probability mass of the outer credible interval (in ``(0, 1)``).
    ci_kind : {"eti", "hdi"}, default "eti"
        Equal-tailed interval (``"eti"``) or highest density interval (``"hdi"``).
    labels : list of str, optional
        Legend labels when plotting multiple results.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is created when omitted.
    vars : {"random", "deterministic", "all"}, default "random"
        Which traces of a ``SamplingResult`` to include.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if ci_kind not in ("eti", "hdi"):
        raise ValueError("ci_kind should be in ['eti', 'hdi'].")
    if not (0.0 < hdi_prob < 1.0):
        raise ValueError(f"hdi_prob must be strictly between 0 and 1, got {hdi_prob}.")

    named_results = _normalize_forest_inputs(results, labels)
    extracted = []
    ordered_params: list[str] = []
    seen = set()
    for name, res in named_results:
        comps = dict(_select_trace_components(res, parameters=parameters, vars=vars))
        extracted.append((name, comps))
        for param_label in comps:
            if param_label not in seen:
                seen.add(param_label)
                ordered_params.append(param_label)

    n_params = len(ordered_params)
    n_models = len(extracted)

    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, max(3.0, 0.55 * n_params + 1.4)), layout="constrained")

    cmap = plt.get_cmap("tab10")
    offsets = np.linspace(-0.22, 0.22, n_models) if n_models > 1 else np.array([0.0])
    p_low = (1.0 - hdi_prob) / 2.0
    p_high = 1.0 - p_low

    for m_idx, (model_label, comps) in enumerate(extracted):
        color = cmap(m_idx % 10)
        labeled = False
        for p_idx, param_label in enumerate(ordered_params):
            if param_label not in comps:
                continue
            y_pos = (n_params - 1 - p_idx) + offsets[m_idx]
            draws = comps[param_label].reshape(-1)
            med = float(np.median(draws))
            q25, q75 = float(np.quantile(draws, 0.25)), float(np.quantile(draws, 0.75))
            if ci_kind == "hdi":
                ci_lo, ci_hi = _hdi(draws, hdi_prob=hdi_prob)
            else:
                ci_lo = float(np.quantile(draws, p_low))
                ci_hi = float(np.quantile(draws, p_high))

            ax.plot([ci_lo, ci_hi], [y_pos, y_pos], color=color, linewidth=1.4, alpha=0.85)
            ax.plot([q25, q75], [y_pos, y_pos], color=color, linewidth=3.4, alpha=0.9)
            ax.plot(
                [med],
                [y_pos],
                marker="o",
                markersize=5.5,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.6,
                label=model_label if (n_models > 1 and not labeled) else "_nolegend_",
                zorder=4,
            )
            labeled = True

    y_ticks = list(range(n_params - 1, -1, -1))
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(ordered_params)
    ax.set_ylim(-0.6, n_params - 0.4)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.set_xlabel("Parameter value")
    ax.set_title(f"Forest Plot ({int(round(100 * hdi_prob))}% {ci_kind.upper()})")
    if n_models > 1:
        ax.legend(loc="best")
    return ax


def plot_khat(elpd_result: ELPDResult, ax=None):
    """Scatter plot of PSIS-LOO Pareto :math:`\\hat{k}` diagnostics per observation.

    Parameters
    ----------
    elpd_result : ELPDResult
        Result returned by :func:`~BayesianDLL.Evaluation.loo`.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if not isinstance(elpd_result, ELPDResult) or elpd_result.kind != "loo" or elpd_result.pareto_k is None:
        raise ValueError("plot_khat requires an ELPDResult from loo() containing pareto_k values.")

    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.0), layout="constrained")

    k = elpd_result.pareto_k.reshape(-1).detach().cpu().numpy()
    obs_idx = np.arange(k.size)
    good_k = float(elpd_result.good_k) if elpd_result.good_k is not None else 0.7

    finite = np.isfinite(k)
    good_mask = finite & (k <= good_k)
    bad_mask = finite & (k > good_k)

    ax.scatter(obs_idx[good_mask], k[good_mask], s=22, color="steelblue", alpha=0.8, label=rf"$\hat{{k}} \leq {good_k:.2f}$")
    if np.any(bad_mask):
        ax.scatter(obs_idx[bad_mask], k[bad_mask], s=32, color="crimson", marker="^", zorder=5, label=rf"$\hat{{k}} > {good_k:.2f}$")

    if abs(good_k - 0.7) > 0.005:
        ax.axhline(good_k, color="darkorange", linestyle=":", linewidth=1.3, label=rf"$k_{{\mathrm{{good}}}} = {good_k:.2f}$")
    ax.axhline(0.7, color="orange", linestyle="--", linewidth=1.3, label="0.7 threshold")
    ax.axhline(1.0, color="crimson", linestyle="--", linewidth=1.3, label="1.0 threshold")

    ax.set_xlabel("Observation index")
    ax.set_ylabel(r"Pareto shape $\hat{k}$")
    ax.set_title(r"PSIS-LOO Pareto $\hat{k}$ Diagnostics")
    ax.legend(loc="best", fontsize="small")
    return ax


def _compute_loo_pit(predictive, observed, log_likelihood=None, var_name: str | None = None) -> np.ndarray:
    name, rep_flat, obs = _replicated_datasets(predictive, observed, var_name)
    samples_dict = predictive.samples if hasattr(predictive, "samples") else predictive
    if isinstance(samples_dict, torch.Tensor):
        raw = samples_dict
    else:
        raw = samples_dict[name]

    obs_flat = obs.reshape(-1).to(torch.float64)
    n_obs = int(obs_flat.numel())

    # If log_likelihood is given and aligns with the parameter-draw dimension of
    # predictive (n_draws, samples_per_step, *obs_shape), weight draws with PSIS.
    if log_likelihood is not None and raw.ndim == obs.ndim + 2:
        _, ll_arr, _, _, _ = _log_likelihood_arrays(log_likelihood, var_name=var_name)
        s_ll = ll_arr.shape[0] * ll_arr.shape[1]
        if raw.shape[0] == s_ll and ll_arr.shape[2] == n_obs:
            ll_flat = ll_arr.reshape(s_ll, n_obs)
            rep_3d = raw.reshape(s_ll, raw.shape[1], n_obs).detach().cpu().to(torch.float64)
            obs_3d = obs_flat.cpu().reshape(1, 1, n_obs)
            less = (rep_3d < obs_3d).to(torch.float64).mean(dim=1).numpy()
            equal = (rep_3d == obs_3d).to(torch.float64).mean(dim=1).numpy()
            rng = np.random.default_rng(0)
            u = rng.uniform(0.0, 1.0, size=(1, n_obs))
            ind = less + u * equal
            pit = np.empty(n_obs, dtype=np.float64)
            for i in range(n_obs):
                log_w, _ = psis(-ll_flat[:, i])
                w = np.exp(log_w)
                pit[i] = float(np.sum(w * ind[:, i]))
            return np.clip(pit, 0.0, 1.0)

    rep_2d = rep_flat.reshape(rep_flat.shape[0], n_obs).detach().cpu().to(torch.float64)
    obs_2d = obs_flat.cpu().reshape(1, n_obs)
    less = (rep_2d < obs_2d).to(torch.float64).mean(dim=0).numpy()
    equal = (rep_2d == obs_2d).to(torch.float64).mean(dim=0).numpy()
    rng = np.random.default_rng(0)
    u = rng.uniform(0.0, 1.0, size=n_obs)
    return np.clip(less + u * equal, 0.0, 1.0)


def _plot_pit_panel(ax, pit: np.ndarray, bins: int, kind: str, title: str):
    if kind not in ("hist", "ecdf", "ecdf_diff"):
        raise ValueError("kind should be in ['hist', 'ecdf', 'ecdf_diff'].")
    if kind == "hist":
        edges = np.linspace(0.0, 1.0, bins + 1)
        ax.hist(pit, bins=edges, density=True, color="steelblue", alpha=0.65, edgecolor="white", label="LOO-PIT")
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.1, label="Uniform(0, 1)")
        ax.set_xlim(0.0, 1.0)
        ax.set_xlabel("LOO-PIT")
        ax.set_ylabel("Density")
        ax.set_title(title)
        ax.legend(loc="best", fontsize="small")
    else:
        _plot_ecdf_panel(
            ax,
            [pit],
            kind=kind,
            title=title,
            xlabel="LOO-PIT",
            labels=["LOO-PIT"],
            colors=["steelblue"],
        )


def plot_loo_pit(
    predictive,
    observed,
    elpd_result: ELPDResult | None = None,
    log_likelihood=None,
    var_name: str | None = None,
    bins: int = 20,
    kind: str = "ecdf_diff",
    ax=None,
):
    """Plot LOO Probability Integral Transform (PIT) calibration check.

    Well-calibrated predictive distributions yield LOO-PIT values that are
    approximately Uniform(0, 1).

    Parameters
    ----------
    predictive : PredictiveResult, dict, or Tensor
        Posterior predictive draws of shape ``(n_samples, samples_per_step, *obs_shape)``.
    observed : Tensor or dict
        Observed data tensor(s).
    elpd_result : ELPDResult or SamplingResult, optional
        Optional LOO result (or ``SamplingResult`` providing ``log_likelihood``).
    log_likelihood : SamplingResult, dict, or Tensor, optional
        Pointwise log-likelihoods used for PSIS-LOO importance weighting.
    var_name : str, optional
        Observed node name when several exist.
    bins : int, default 20
        Number of bins when ``kind="hist"``.
    kind : {"ecdf_diff", "ecdf", "hist"}, default "ecdf_diff"
        Display style for the LOO-PIT values.
    ax : matplotlib.axes.Axes, optional
        Axes to draw into; a new figure is created when omitted.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if log_likelihood is None and elpd_result is not None and not isinstance(elpd_result, ELPDResult):
        log_likelihood = elpd_result
    pit = _compute_loo_pit(predictive, observed, log_likelihood=log_likelihood, var_name=var_name)
    if ax is None:
        _, ax = plt.subplots(figsize=(6.0, 4.0), layout="constrained")
    _plot_pit_panel(ax, pit, bins=bins, kind=kind, title="LOO-PIT Calibration")
    return ax


def plot_loo_diagnostics(
    elpd_result: ELPDResult,
    loo_pit_data=None,
    var_name: str | None = None,
    bins: int = 20,
    axes=None,
):
    """Plot PSIS-LOO Pareto :math:`\\hat{k}` diagnostics and optional LOO-PIT check.

    Parameters
    ----------
    elpd_result : ELPDResult
        Result returned by :func:`~BayesianDLL.Evaluation.loo`.
    loo_pit_data : tuple, dict, or array-like, optional
        Optional LOO-PIT input: either ``(predictive, observed)``,
        ``(predictive, observed, log_likelihood)``, a dict
        ``{"predictive": ..., "observed": ..., ...}``, or precomputed PIT values
        in ``[0, 1]``.
    var_name : str, optional
        Observed node name forwarded to :func:`plot_loo_pit`.
    bins : int, default 20
        Number of bins for histogram LOO-PIT plots.
    axes : matplotlib.axes.Axes or array-like of Axes, optional
        One axis when ``loo_pit_data is None``, or two axes when provided.

    Returns
    -------
    matplotlib.axes.Axes or numpy.ndarray
        Single :class:`~matplotlib.axes.Axes` when ``loo_pit_data is None``, or
        a 1D array of two axes ``[khat_ax, pit_ax]`` otherwise.
    """
    if not isinstance(elpd_result, ELPDResult) or elpd_result.kind != "loo" or elpd_result.pareto_k is None:
        raise ValueError("plot_loo_diagnostics requires an ELPDResult from loo().")

    if loo_pit_data is None:
        if axes is None:
            ax = plot_khat(elpd_result)
            return ax
        axes_arr = np.asarray(axes, dtype=object).ravel()
        if axes_arr.size != 1:
            raise ValueError(f"axes must contain 1 axis when loo_pit_data is None; got {axes_arr.size}.")
        return plot_khat(elpd_result, ax=axes_arr[0])

    axes_arr = _make_grid_axes(2, axes=axes, panel_size=(5.5, 4.0), max_cols=2)
    plot_khat(elpd_result, ax=axes_arr[0])

    if isinstance(loo_pit_data, dict) and "predictive" in loo_pit_data:
        plot_loo_pit(
            loo_pit_data["predictive"],
            loo_pit_data["observed"],
            elpd_result=elpd_result,
            log_likelihood=loo_pit_data.get("log_likelihood"),
            var_name=var_name,
            bins=bins,
            ax=axes_arr[1],
        )
    elif isinstance(loo_pit_data, (tuple, list)) and len(loo_pit_data) == 2:
        plot_loo_pit(
            loo_pit_data[0],
            loo_pit_data[1],
            elpd_result=elpd_result,
            var_name=var_name,
            bins=bins,
            ax=axes_arr[1],
        )
    elif isinstance(loo_pit_data, (tuple, list)) and len(loo_pit_data) == 3:
        plot_loo_pit(
            loo_pit_data[0],
            loo_pit_data[1],
            elpd_result=elpd_result,
            log_likelihood=loo_pit_data[2],
            var_name=var_name,
            bins=bins,
            ax=axes_arr[1],
        )
    else:
        pit_vals = np.asarray(torch.as_tensor(loo_pit_data).detach().cpu().numpy(), dtype=np.float64).reshape(-1)
        _plot_pit_panel(axes_arr[1], pit_vals, bins=bins, kind="ecdf_diff", title="LOO-PIT Calibration")

    return axes_arr


def plot_sbc(
    sbc_result: SBCResult,
    parameters: list[str] | None = None,
    bins: int | None = None,
    kind: str = "hist",
    axes=None,
) -> np.ndarray:
    """Plot Simulation-Based Calibration (SBC) rank histograms or ECDF differences.

    Parameters
    ----------
    sbc_result : SBCResult
        Output returned by :func:`~BayesianDLL.Evaluation.sbc`.
    parameters : list of str, optional
        Subset of parameters from ``sbc_result.parameters`` to plot.
    bins : int, optional
        Number of histogram bins for ``kind="hist"``. Defaults to
        ``min(max_rank + 1, max(5, n_simulations // 5), 20)``.
    kind : {"hist", "ecdf", "ecdf_diff"}, default "hist"
        Plot type: rank histogram with 95%/99% binomial confidence bands, rank
        ECDF, or ECDF difference with 95%/99% Kolmogorov-Smirnov confidence bands.
    axes : array-like of matplotlib.axes.Axes, optional
        Axes to draw into (one per scalar parameter component).

    Returns
    -------
    numpy.ndarray
        1D array of the populated :class:`matplotlib.axes.Axes`.
    """
    if not isinstance(sbc_result, SBCResult):
        raise TypeError(f"sbc_result must be an SBCResult, got {type(sbc_result).__name__}.")
    if kind not in ("hist", "ecdf", "ecdf_diff"):
        raise ValueError("kind should be in ['hist', 'ecdf', 'ecdf_diff'].")

    selected = sbc_result.parameters if parameters is None else list(parameters)
    components: list[tuple[str, np.ndarray, float]] = []
    for name in selected:
        if name not in sbc_result.ranks:
            raise KeyError(f"Parameter '{name}' not found in SBCResult.")
        r = sbc_result.ranks[name].detach().cpu().numpy()
        p = sbc_result.p_values[name].detach().cpu().numpy()
        extra_shape = r.shape[1:]
        if len(extra_shape) == 0:
            components.append((name, r, float(np.asarray(p).item())))
        elif extra_shape == (1,):
            components.append((name, r[:, 0], float(np.asarray(p).reshape(-1)[0])))
        else:
            for idx in product(*(range(d) for d in extra_shape)):
                label = f"{name}[{','.join(str(i) for i in idx)}]"
                components.append((label, r[(slice(None),) + idx], float(p[idx])))

    if not components:
        raise ValueError("No parameter components were selected for SBC plotting.")

    created_fig = axes is None
    axes_arr = _make_grid_axes(len(components), axes=axes)
    n_sim = sbc_result.n_simulations
    max_rank = sbc_result.max_rank
    n_bins = bins if bins is not None else min(max_rank + 1, max(5, n_sim // 5), 20)
    n_bins = max(2, int(n_bins))

    for ax, (label, ranks_1d, p_val) in zip(axes_arr, components):
        title = f"{label} (p = {p_val:.3f})"
        if kind == "hist":
            edges = np.linspace(-0.5, max_rank + 0.5, n_bins + 1)
            expected = n_sim / float(n_bins)
            p_bin = 1.0 / float(n_bins)
            lo99, hi99 = _binomial_ci(n_sim, p_bin, level=0.99)
            lo95, hi95 = _binomial_ci(n_sim, p_bin, level=0.95)
            ax.axhspan(lo99, hi99, color="gainsboro", alpha=0.55, label="99% uniform band")
            ax.axhspan(lo95, hi95, color="silver", alpha=0.6, label="95% uniform band")
            ax.axhline(expected, color="black", linestyle="--", linewidth=1.1)
            ax.hist(ranks_1d, bins=edges, color="steelblue", alpha=0.8, edgecolor="white", label="SBC ranks")
            ax.set_xlabel("Rank")
            ax.set_ylabel("Count")
            ax.set_title(title)
        else:
            u = (ranks_1d.astype(np.float64) + 0.5) / float(max_rank + 1)
            _plot_ecdf_panel(
                ax,
                [u],
                kind=kind,
                title=title,
                xlabel="Normalized rank",
                labels=["SBC ranks"],
                colors=["steelblue"],
                show_99=True,
                show_legend=False,
            )

    handles, leg_labels = axes_arr[0].get_legend_handles_labels()
    if handles:
        if created_fig:
            axes_arr[0].figure.legend(
                handles,
                leg_labels,
                loc="outside lower center",
                ncol=min(len(leg_labels), 3),
                fontsize="small",
                frameon=True,
            )
        else:
            legend_loc = "upper left" if kind == "ecdf" else ("upper right" if kind == "ecdf_diff" else "best")
            axes_arr[0].legend(handles, leg_labels, loc=legend_loc, fontsize="small", framealpha=0.85)

    return axes_arr
