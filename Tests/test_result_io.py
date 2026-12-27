import io
import math

import pytest
import torch

from BayesianDLL import DeterministicParameter, Model, ObservedParameter, RandomParameter
from BayesianDLL.Samplers import sample_smc
from BayesianDLL.Distributions import Bernoulli, Gamma, Normal
from BayesianDLL.Evaluation import loo
from BayesianDLL.Samplers import SamplingResult


def _assert_results_equal(loaded, original):
    assert set(loaded.trace) == set(original.trace)
    for k, v in original.trace.items():
        torch.testing.assert_close(loaded.trace[k], v)

    assert set(loaded.deterministic_trace) == set(original.deterministic_trace)
    for k, v in original.deterministic_trace.items():
        torch.testing.assert_close(loaded.deterministic_trace[k], v)

    assert loaded.divergences == original.divergences
    assert len(loaded.acceptance_probabilities) == len(original.acceptance_probabilities)
    for row_loaded, row_orig in zip(loaded.acceptance_probabilities, original.acceptance_probabilities):
        assert row_loaded == pytest.approx(row_orig)
    assert len(loaded.step_sizes) == len(original.step_sizes)
    for row_loaded, row_orig in zip(loaded.step_sizes, original.step_sizes):
        assert row_loaded == pytest.approx(row_orig)

    assert len(loaded.sample_stats) == len(original.sample_stats)
    assert loaded.sample_stats.params == original.sample_stats.params
    assert loaded.sample_stats.samplers == original.sample_stats.samplers
    for b_loaded, b_orig in zip(loaded.sample_stats.blocks, original.sample_stats.blocks):
        assert set(b_loaded["stats"]) == set(b_orig["stats"])
        for stat_name, stat_tensor in b_orig["stats"].items():
            torch.testing.assert_close(b_loaded["stats"][stat_name], stat_tensor)

    assert set(loaded.enumerated_probs) == set(original.enumerated_probs)
    for k, v in original.enumerated_probs.items():
        torch.testing.assert_close(loaded.enumerated_probs[k], v)

    assert set(loaded.log_likelihood) == set(original.log_likelihood)
    for k, v in original.log_likelihood.items():
        torch.testing.assert_close(loaded.log_likelihood[k], v)

    assert loaded.log_likelihood_unavailable == original.log_likelihood_unavailable
    assert loaded.log_marginal_likelihood == original.log_marginal_likelihood
    assert loaded.beta_schedule == original.beta_schedule
    assert loaded.stage_ess == original.stage_ess
    assert loaded.stage_acceptance == original.stage_acceptance
    assert loaded.kernel == original.kernel


@pytest.mark.integration
def test_save_load_mcmc_with_summary_and_loo(tmp_path):
    torch.manual_seed(0)
    y_obs = torch.tensor([1.1, 0.8, 1.5, 0.9, 1.3, 1.0])
    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 2.0))
        DeterministicParameter("double_mu", lambda mu: 2.0 * mu, lambda mu: {"mu": torch.full_like(mu, 2.0)}, [mu])
        ObservedParameter("y", Normal(mu, 1.0), y_obs)

    result = model.sample(40, 30, n_chains=2, progress_bar=False, check_convergence=False, seed=1, chain_method="vectorized")
    path = tmp_path / "mcmc_result.pt"
    result.save(path)

    loaded = SamplingResult.load(path)
    _assert_results_equal(loaded, result)

    # Check summary() and loo() match on the reloaded object
    assert loaded.summary().equals(result.summary())
    assert loaded.summary(include_deterministic=True).equals(result.summary(include_deterministic=True))

    loo_orig = loo(result)
    loo_loaded = loo(loaded)
    assert loo_loaded.elpd == pytest.approx(loo_orig.elpd)
    assert loo_loaded.se == pytest.approx(loo_orig.se)
    assert loo_loaded.p == pytest.approx(loo_orig.p)

    torch.testing.assert_close(loaded.mean()["mu"], result.mean()["mu"])
    torch.testing.assert_close(loaded.median()["mu"], result.median()["mu"])
    torch.testing.assert_close(loaded.mode()["mu"], result.mode()["mu"])
    torch.testing.assert_close(loaded.quantile(0.25)["mu"], result.quantile(0.25)["mu"])
    assert loaded.thin(2)["mu"].shape == (2, 20, 1)


@pytest.mark.integration
def test_save_load_multiblock_and_enumerated(tmp_path):
    torch.manual_seed(1)
    y_obs = torch.tensor([0.2, 0.4, 2.1, 2.3])
    with Model() as model:
        mu = RandomParameter("mu", Normal(1.0, 2.0))
        sigma = RandomParameter("sigma", Gamma(2.0, 2.0), sampler="slice")
        z = RandomParameter("z", Bernoulli(0.5), shape=4, marginalize=True)
        ObservedParameter("y", Normal(mu + z, sigma), y_obs)

    result = model.sample(30, 20, n_chains=2, progress_bar=False, check_convergence=False, seed=2, chain_method="vectorized")
    assert result.sample_stats.samplers == ["nuts", "slice"]
    assert "joint_lp" in result.sample_stats[-1]
    assert "z" in result.enumerated_probs

    path = str(tmp_path / "multiblock.pt")
    result.save(path)
    loaded = SamplingResult.load(path, map_location="cpu")

    _assert_results_equal(loaded, result)
    torch.testing.assert_close(loaded.lp, result.lp)
    torch.testing.assert_close(loaded.sample_stats[0]["step_size"], result.sample_stats[0]["step_size"])
    torch.testing.assert_close(loaded.sample_stats[1]["n_evals"], result.sample_stats[1]["n_evals"])
    assert loaded.summary().equals(result.summary())


@pytest.mark.integration
def test_save_load_smc_result(tmp_path):
    y_obs = torch.tensor([1.0, 1.5, 0.7, 1.2])
    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 2.0))
        ObservedParameter("y", Normal(mu, 1.0), y_obs)

    result = sample_smc(model, n_particles=40, kernel="metropolis", seed=0, progress_bar=False)
    assert result.log_marginal_likelihood is not None
    assert result.beta_schedule is not None
    assert result.kernel == "metropolis"

    buf = io.BytesIO()
    result.save(buf)
    buf.seek(0)
    loaded = SamplingResult.load(buf)

    _assert_results_equal(loaded, result)
    assert loaded.summary().equals(result.summary())


def test_save_load_errors_and_weights_only(tmp_path):
    bad_path = tmp_path / "bad_version.pt"
    torch.save({"format_version": 999, "trace": {}}, bad_path)
    with pytest.raises(ValueError, match="Unsupported SamplingResult format version"):
        SamplingResult.load(bad_path)

    not_dict_path = tmp_path / "not_dict.pt"
    torch.save([1, 2, 3], not_dict_path)
    with pytest.raises(ValueError, match="Invalid SamplingResult file"):
        SamplingResult.load(not_dict_path)
