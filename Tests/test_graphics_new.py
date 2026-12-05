"""Tests for new diagnostic, calibration, and LOO graphics functions."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from BayesianDLL.Evaluation import SBCResult, loo, waic
from BayesianDLL.Evaluation.Graphics import (
    plot_energy,
    plot_forest,
    plot_khat,
    plot_loo_diagnostics,
    plot_loo_pit,
    plot_pair,
    plot_rank,
    plot_sbc,
)
from BayesianDLL.Samplers import PredicativeResult, SampleStats, SamplingResult


def _sample_result_with_stats(n_chains=3, n_draws=120, n_divergent=4, seed=0):
    rng = torch.Generator().manual_seed(seed)
    a = torch.randn(n_chains, n_draws, 1, generator=rng, dtype=torch.float64)
    b = 0.5 * a + 0.5 * torch.randn(n_chains, n_draws, 1, generator=rng, dtype=torch.float64)
    c = torch.randn(n_chains, n_draws, 2, generator=rng, dtype=torch.float64)
    energy = torch.randn(n_chains, n_draws, generator=rng, dtype=torch.float64)
    div = torch.zeros(n_chains, n_draws, dtype=torch.float64)
    if n_divergent > 0:
        div[0, :n_divergent] = 1.0
    stats = SampleStats([
        {
            "params": ["a", "b", "c"],
            "sampler": "nuts",
            "stats": {
                "energy": energy,
                "diverging": div,
                "tree_depth": torch.full((n_chains, n_draws), 3.0, dtype=torch.float64),
            },
        }
    ])
    return SamplingResult(
        {"a": a, "b": b, "c": c},
        [n_divergent] + [0] * (n_chains - 1),
        [[0.8]] * n_chains,
        [[0.2]] * n_chains,
        deterministic_trace={"sum_ab": a + b},
        sample_stats=stats,
    )


# ------------------------------------------------------------------ plot_rank
@pytest.mark.parametrize("kind", ["hist", "ecdf", "ecdf_diff"])
def test_plot_rank_renders_all_kinds(kind):
    result = _sample_result_with_stats()
    axes = plot_rank(result, parameters=["a", "c"], kind=kind, bins=10)
    assert axes.shape == (3,)
    assert len(plt.gcf().axes) == 3
    assert [ax.get_title() for ax in axes] == ["a", "c[0]", "c[1]"]
    assert all(ax.get_legend() is None for ax in axes)
    assert len(axes[0].figure.legends) == 1
    plt.gcf().canvas.draw()


def test_plot_rank_uses_supplied_axes_and_validates():
    result = _sample_result_with_stats()
    _, supplied = plt.subplots(1, 2)
    returned = plot_rank(result, parameters=["a", "b"], kind="ecdf_diff", axes=supplied)
    assert list(returned) == list(supplied)

    with pytest.raises(ValueError, match="kind should be"):
        plot_rank(result, kind="invalid")
    with pytest.raises(ValueError, match="exactly 2 axes"):
        plot_rank(result, parameters=["a", "b"], axes=[supplied[0]])


# ------------------------------------------------------------------ plot_pair
@pytest.mark.parametrize("kind", ["scatter", "kde"])
def test_plot_pair_draws_corner_and_highlights_divergences(kind):
    result = _sample_result_with_stats(n_divergent=5)
    axes = plot_pair(result, parameters=["a", "b"], divergences=True, kind=kind)
    assert axes.shape == (2, 2)
    assert not axes[0, 1].get_visible()
    assert axes[0, 0].get_visible() and axes[1, 1].get_visible()
    # Divergent points should appear in off-diagonal scatter collections and legend
    legend = axes[1, 0].get_legend()
    assert legend is not None
    assert "Divergent" in [t.get_text() for t in legend.get_texts()]
    plt.gcf().canvas.draw()


def test_plot_pair_without_divergences_and_validation():
    result = _sample_result_with_stats(n_divergent=5)
    axes = plot_pair(result, parameters=["a", "b"], divergences=False, kind="scatter")
    assert axes[1, 0].get_legend() is None

    _, supplied = plt.subplots(2, 2)
    returned = plot_pair(result, parameters=["a", "b"], axes=supplied)
    assert returned.shape == (2, 2)

    with pytest.raises(ValueError, match="at least 2"):
        plot_pair(result, parameters=["a"])
    with pytest.raises(ValueError, match="kind should be"):
        plot_pair(result, parameters=["a", "b"], kind="hex")
    with pytest.raises(ValueError, match="exactly 4 axes"):
        plot_pair(result, parameters=["a", "b"], axes=[supplied[0, 0]])


# ---------------------------------------------------------------- plot_energy
def test_plot_energy_displays_bfmi_and_accepts_tensors():
    result = _sample_result_with_stats()
    ax = plot_energy(result)
    assert "E-BFMI" in ax.get_title()
    assert len(ax.lines) == 2
    plt.gcf().canvas.draw()

    _, supplied_ax = plt.subplots()
    returned = plot_energy(torch.randn(50), ax=supplied_ax)
    assert returned is supplied_ax
    assert "E-BFMI" in returned.get_title()


# ---------------------------------------------------------------- plot_forest
@pytest.mark.parametrize("ci_kind", ["eti", "hdi"])
def test_plot_forest_single_and_multiple_results(ci_kind):
    r1 = _sample_result_with_stats(seed=1)
    r2 = _sample_result_with_stats(seed=2)

    ax_single = plot_forest(r1, parameters=["a", "b"], ci_kind=ci_kind, hdi_prob=0.9)
    assert [t.get_text() for t in ax_single.get_yticklabels()] == ["a", "b"]
    assert "90%" in ax_single.get_title()
    plt.gcf().canvas.draw()

    _, supplied = plt.subplots()
    ax_multi = plot_forest(
        {"NUTS": r1, "BBVI": r2},
        parameters=["a", "b"],
        ci_kind=ci_kind,
        ax=supplied,
    )
    assert ax_multi is supplied
    legend_labels = [t.get_text() for t in ax_multi.get_legend().get_texts()]
    assert legend_labels == ["NUTS", "BBVI"]
    plt.gcf().canvas.draw()


def test_plot_forest_validation():
    r1 = _sample_result_with_stats()
    with pytest.raises(ValueError, match="ci_kind"):
        plot_forest(r1, ci_kind="bad")
    with pytest.raises(ValueError, match="hdi_prob"):
        plot_forest(r1, hdi_prob=1.2)
    with pytest.raises(ValueError, match="Expected 2 labels"):
        plot_forest([r1, r1], labels=["only_one"])


# ------------------------------------------------------- plot_khat / loo_pit
def _synthetic_loo_inputs(seed=0):
    rng = np.random.default_rng(seed)
    n_obs = 25
    y = rng.normal(size=n_obs)
    y[0] = 6.0  # mild outlier to test thresholds
    mu = rng.normal(y.mean(), 1.0 / np.sqrt(n_obs), size=(2, 150))
    log_lik = -0.5 * (y[None, None, :] - mu[..., None]) ** 2 - 0.5 * np.log(2.0 * np.pi)
    log_lik_t = torch.from_numpy(log_lik)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        elpd = loo(log_lik_t, pointwise=True, reff=1.0)
    pred = PredicativeResult(
        {"y": torch.from_numpy(mu.reshape(-1, 1, 1) + rng.normal(size=(300, 3, n_obs)))}
    )
    return elpd, pred, torch.from_numpy(y), log_lik_t


def test_plot_khat_and_plot_loo_diagnostics():
    elpd, pred, y, log_lik_t = _synthetic_loo_inputs()

    ax_k = plot_khat(elpd)
    assert len(ax_k.collections) >= 1
    assert any(line.get_ydata()[0] == pytest.approx(0.7) for line in ax_k.get_lines())
    assert any(line.get_ydata()[0] == pytest.approx(1.0) for line in ax_k.get_lines())
    plt.gcf().canvas.draw()

    ax_single = plot_loo_diagnostics(elpd)
    assert hasattr(ax_single, "scatter")

    axes_pair = plot_loo_diagnostics(elpd, loo_pit_data=(pred, y, log_lik_t))
    assert axes_pair.shape == (2,)
    plt.gcf().canvas.draw()

    axes_precomputed = plot_loo_diagnostics(elpd, loo_pit_data=torch.linspace(0.05, 0.95, 25))
    assert axes_precomputed.shape == (2,)
    plt.gcf().canvas.draw()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        waic_res = waic(log_lik_t)
    with pytest.raises(ValueError, match="loo"):
        plot_khat(waic_res)
    with pytest.raises(ValueError, match="loo"):
        plot_loo_diagnostics(waic_res)


@pytest.mark.parametrize("kind", ["ecdf_diff", "ecdf", "hist"])
def test_plot_loo_pit_kinds(kind):
    elpd, pred, y, log_lik_t = _synthetic_loo_inputs()
    ax = plot_loo_pit(pred, y, elpd_result=elpd, log_likelihood=log_lik_t, kind=kind, bins=10)
    assert "LOO-PIT" in ax.get_title()
    plt.gcf().canvas.draw()


# ------------------------------------------------------------------ plot_sbc
@pytest.mark.parametrize("kind", ["hist", "ecdf", "ecdf_diff"])
def test_plot_sbc_renders_all_kinds(kind):
    rng = torch.Generator().manual_seed(0)
    sbc_res = SBCResult(
        ranks={
            "mu": torch.randint(0, 101, (60, 1), generator=rng),
            "beta": torch.randint(0, 101, (60, 2), generator=rng),
        },
        max_rank=100,
        prior_draws={"mu": torch.randn(60, 1), "beta": torch.randn(60, 2)},
        p_values={"mu": torch.tensor([0.52]), "beta": torch.tensor([0.31, 0.84])},
        n_simulations=60,
        parameters=["mu", "beta"],
    )

    axes = plot_sbc(sbc_res, kind=kind, bins=10)
    assert axes.shape == (3,)
    assert axes[0].get_title() == "mu (p = 0.520)"
    assert axes[1].get_title() == "beta[0] (p = 0.310)"
    assert axes[2].get_title() == "beta[1] (p = 0.840)"
    assert all(ax.get_legend() is None for ax in axes)
    assert len(axes[0].figure.legends) == 1
    plt.gcf().canvas.draw()


def test_plot_sbc_validation():
    sbc_res = SBCResult(
        ranks={"mu": torch.randint(0, 21, (20,))},
        max_rank=20,
        prior_draws={"mu": torch.randn(20)},
        p_values={"mu": torch.tensor(0.5)},
        n_simulations=20,
        parameters=["mu"],
    )
    with pytest.raises(ValueError, match="kind should be"):
        plot_sbc(sbc_res, kind="bad")
    with pytest.raises(TypeError, match="SBCResult"):
        plot_sbc({"mu": torch.zeros(10)})


def test_scalar_labels_and_constrained_layout_with_suptitle():
    rng = torch.Generator().manual_seed(3)
    trace = {
        "s0": torch.randn(2, 60, generator=rng, dtype=torch.float64),
        "s1": torch.randn(2, 60, 1, generator=rng, dtype=torch.float64),
        "v": torch.randn(2, 60, 2, generator=rng, dtype=torch.float64),
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        axes_rank = plot_rank(trace, kind="ecdf_diff")
        assert [ax.get_title() for ax in axes_rank] == ["s0", "s1", "v[0]", "v[1]"]
        fig_rank = axes_rank[0].figure
        assert fig_rank.get_layout_engine().__class__.__name__ == "ConstrainedLayoutEngine"
        fig_rank.suptitle("Rank ECDF differences")
        fig_rank.canvas.draw()

        axes_pair = plot_pair(trace, parameters=["s0", "s1"])
        assert axes_pair[0, 0].get_title() == "s0"
        assert axes_pair[1, 1].get_title() == "s1"
        fig_pair = axes_pair[0, 0].figure
        assert fig_pair.get_layout_engine().__class__.__name__ == "ConstrainedLayoutEngine"
        fig_pair.suptitle("Pair plot")
        fig_pair.canvas.draw()

        sbc_res = SBCResult(
            ranks={
                "s0": torch.randint(0, 41, (30,), generator=rng),
                "s1": torch.randint(0, 41, (30, 1), generator=rng),
            },
            max_rank=40,
            prior_draws={"s0": torch.randn(30), "s1": torch.randn(30, 1)},
            p_values={"s0": torch.tensor(0.4), "s1": torch.tensor([0.6])},
            n_simulations=30,
            parameters=["s0", "s1"],
        )
        axes_sbc = plot_sbc(sbc_res, kind="ecdf_diff")
        assert [ax.get_title() for ax in axes_sbc] == ["s0 (p = 0.400)", "s1 (p = 0.600)"]
        fig_sbc = axes_sbc[0].figure
        assert fig_sbc.get_layout_engine().__class__.__name__ == "ConstrainedLayoutEngine"
        fig_sbc.suptitle("SBC ECDF differences")
        fig_sbc.canvas.draw()

        # Supplied axes should put a single legend on axes[0] and no figure legend
        fig_sup, sup_axes = plt.subplots(1, 2, layout="constrained")
        plot_sbc(sbc_res, kind="ecdf_diff", axes=sup_axes)
        assert sup_axes[0].get_legend() is not None
        assert sup_axes[1].get_legend() is None
        assert len(fig_sup.legends) == 0
        fig_sup.canvas.draw()

    assert caught == []
    plt.close("all")
