"""Tests for check_diagnostics and Simulation-Based Calibration (sbc)."""

import warnings

import numpy as np
import pytest
import torch
from scipy.stats import chisquare

from BayesianDLL import Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Variational import laplace
from BayesianDLL.Distributions import Bernoulli, Normal
from BayesianDLL.Evaluation import DiagnosticsResult, SBCResult, check_diagnostics, sbc
from BayesianDLL.Evaluation._sbc import _uniformity_pvalue
from BayesianDLL.Samplers import SampleStats, SamplingResult


def _make_healthy_result(n_chains=4, n_draws=300, seed=0):
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(n_chains, n_draws, 2, generator=rng, dtype=torch.float64)
    energy = torch.randn(n_chains, n_draws, generator=rng, dtype=torch.float64)
    tree_depth = torch.full((n_chains, n_draws), 3.0, dtype=torch.float64)
    diverging = torch.zeros(n_chains, n_draws, dtype=torch.float64)
    stats = SampleStats([
        {
            "params": ["x"],
            "sampler": "nuts",
            "stats": {
                "energy": energy,
                "tree_depth": tree_depth,
                "diverging": diverging,
            },
        }
    ])
    return SamplingResult({"x": x}, [0] * n_chains, [[0.8]] * n_chains, [[0.2]] * n_chains, sample_stats=stats)


def test_check_diagnostics_passes_for_healthy_chains():
    result = _make_healthy_result()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        diag = check_diagnostics(result, warn_on_issues=True)
    assert isinstance(diag, DiagnosticsResult)
    assert diag.ok is True
    assert diag.issues == []
    assert diag.warnings == []
    assert diag.r_hat_max < 1.01
    assert diag.ess_bulk_min > 100.0
    assert diag.ess_tail_min > 100.0
    assert diag.bfmi_min > 0.3
    assert diag.divergences == 0
    assert diag.max_treedepth_hits == 0
    assert "status=OK" in repr(diag)
    assert len(caught) == 0


def test_check_diagnostics_detects_non_mixing_chains():
    result = _make_healthy_result()
    result.trace["x"][0] += 5.0
    diag = check_diagnostics(result)
    assert diag.ok is False
    assert diag.r_hat_max > 1.1
    assert any("r-hat" in msg.lower() for msg in diag.issues)
    assert "ISSUES" in repr(diag)


def test_check_diagnostics_detects_low_ess():
    result = _make_healthy_result(n_chains=2, n_draws=60)
    # Build strongly autocorrelated AR(1) chains so ESS drops well below 100.
    x = result.trace["x"]
    for t in range(1, x.shape[1]):
        x[:, t] = 0.97 * x[:, t - 1] + 0.1 * x[:, t]
    diag = check_diagnostics(result, ess_min=100.0)
    assert diag.ok is False
    assert diag.ess_bulk_min < 100.0
    assert any("ess" in msg.lower() for msg in diag.issues)

    # Also test ess_per_chain_min scaling across chains
    healthy = _make_healthy_result(n_chains=4, n_draws=200)
    diag_strict = check_diagnostics(healthy, ess_per_chain_min=500.0)
    assert diag_strict.ok is False
    assert any("ess" in msg.lower() for msg in diag_strict.issues)


def test_check_diagnostics_detects_divergences_bfmi_and_treedepth():
    result = _make_healthy_result()
    result.divergences = [0, 2, 1, 0]
    # Random-walk energy gives very low E-BFMI
    result.sample_stats.blocks[0]["stats"]["energy"] = torch.cumsum(
        torch.randn(4, 300, dtype=torch.float64), dim=1
    )
    # Half of transitions saturate max_treedepth=10
    result.sample_stats.blocks[0]["stats"]["tree_depth"][:, :150] = 10.0

    with pytest.warns(UserWarning):
        diag = check_diagnostics(result, warn_on_issues=True)

    assert diag.ok is False
    assert diag.divergences == 3
    assert diag.bfmi_min < 0.3
    assert diag.max_treedepth_hits == 4 * 150
    joined = " ".join(diag.issues).lower()
    assert "diverg" in joined
    assert "e-bfmi" in joined
    assert "tree depth" in joined


def test_check_diagnostics_on_real_model_sampling(normal_model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = normal_model.sample(120, 80, n_chains=2, chain_method="vectorized", progress_bar=False, seed=7)
    diag = check_diagnostics(res)
    assert diag.ok is True
    assert diag.divergences == 0


def test_check_diagnostics_validates_input_type():
    with pytest.raises(TypeError, match="SamplingResult"):
        check_diagnostics([1, 2, 3])


def test_uniformity_pvalue_matches_scipy_chisquare():
    max_rank = 99  # 100 integer ranks 0..99, evenly divisible into 10 bins
    ranks = torch.arange(100, dtype=torch.int64)
    p_actual = _uniformity_pvalue(ranks, max_rank)
    obs = np.bincount((ranks.numpy() * 10) // 100, minlength=10)
    _, p_expected = chisquare(obs)
    assert p_actual == pytest.approx(float(p_expected), abs=1e-10)

    skewed = torch.zeros(100, dtype=torch.int64)
    p_skewed = _uniformity_pvalue(skewed, max_rank)
    assert p_skewed < 1e-10


def _conjugate_normal_model(n_obs=5):
    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 2.0))
        with plate("data", n_obs):
            ObservedParameter("y", Normal(mu, 1.0), torch.zeros(n_obs))
    return model


def test_sbc_conjugate_normal_passes_and_does_not_mutate_model():
    model = _conjugate_normal_model(n_obs=6)
    original_y = model.observed_params["y"].observed_values.clone()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sbc_res = sbc(
            model,
            n_simulations=12,
            n_samples=60,
            warmup=60,
            n_chains=2,
            thin=2,
            chain_method="vectorized",
            show_progress=False,
            seed=10,
        )

    torch.testing.assert_close(model.observed_params["y"].observed_values, original_y)
    assert isinstance(sbc_res, SBCResult)
    assert sbc_res.n_simulations == 12
    assert sbc_res.max_rank == 2 * (60 // 2)
    assert sbc_res.parameters == ["mu"]
    assert sbc_res.ranks["mu"].shape == (12, 1)
    assert sbc_res.prior_draws["mu"].shape == (12, 1)
    assert sbc_res.p_values["mu"].shape == (1,)
    norm = sbc_res.normalized_ranks["mu"]
    assert float(norm.min()) >= 0.0 and float(norm.max()) <= 1.0
    assert float(sbc_res.p_values["mu"].item()) > 0.01
    assert abs(float(norm.mean()) - 0.5) < 0.25
    df = sbc_res.summary()
    assert list(df.index) == ["mu[0]"]
    assert "p_value" in df.columns
    assert "n_simulations=12" in repr(sbc_res)


def test_sbc_custom_fit_callable_and_miscalibration_detection():
    model = _conjugate_normal_model(n_obs=5)

    def laplace_fit(conditioned):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            approx = laplace(conditioned, epochs=0, hessian="ggn")
        return approx.sample(80, n_chains=1)

    sbc_exact = sbc(model, n_simulations=20, fit=laplace_fit, show_progress=False)
    assert sbc_exact.max_rank == 80
    assert float(sbc_exact.p_values["mu"].item()) > 0.01

    def biased_fit(conditioned):
        return {"mu": torch.full((1, 50, 1), 10.0, dtype=torch.float64)}

    sbc_bad = sbc(model, n_simulations=20, fit=biased_fit, show_progress=False)
    assert float(sbc_bad.p_values["mu"].item()) < 1e-4


def test_sbc_discrete_tie_breaking_is_uniform():
    with Model() as discrete_model:
        z = RandomParameter("z", Bernoulli(0.5))
        ObservedParameter("y", Normal(z, 100.0), torch.tensor([0.0]))

    # Mock fit always returning 50% zeros and 50% ones (or constant matching discrete support)
    def constant_fit(conditioned):
        # Always returns all 0s or all 1s -> ties must break uniformly across [0, max_rank]
        return {"z": torch.zeros(1, 50, 1, dtype=torch.float64)}

    res = sbc(discrete_model, n_simulations=40, fit=constant_fit, show_progress=False)
    # When true z == 0 (approx half of sims), ties break uniformly in {0, ..., 50}
    zero_mask = res.prior_draws["z"].reshape(-1) == 0
    zero_ranks = res.ranks["z"].reshape(-1)[zero_mask]
    assert int(zero_ranks.max()) > 5
    assert int(zero_ranks.min()) < 45


def test_sbc_input_validation(normal_model):
    with pytest.raises(ValueError, match="n_simulations"):
        sbc(normal_model, n_simulations=0, show_progress=False)
    with pytest.raises(ValueError, match="thin"):
        sbc(normal_model, thin=0, show_progress=False)
    with pytest.raises(TypeError, match="callable"):
        sbc(normal_model, fit="not_callable", show_progress=False)
    with pytest.raises(KeyError, match="not found"):
        sbc(normal_model, n_simulations=2, parameters=["missing"], show_progress=False)

    with Model() as no_obs:
        RandomParameter("x", Normal(0.0, 1.0))
    with pytest.raises(ValueError, match="ObservedParameter"):
        sbc(no_obs, show_progress=False)
