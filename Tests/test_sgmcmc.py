"""Tests for SGLD and SGHMC stochastic-gradient MCMC samplers."""

import pytest
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate, sample
from BayesianDLL.Distributions import Bernoulli, Normal
from BayesianDLL.Samplers import SGHMC, SGLD


torch.set_default_dtype(torch.float64)


def _conjugate_normal_model(n=80, true_mu=2.5, obs_sd=1.0, prior_sd=3.0, seed=0):
    torch.manual_seed(seed)
    y = torch.randn(n) * obs_sd + true_mu
    with Model() as model:
        y_data = Data("y_data", y)
        mu = RandomParameter("mu", Normal(0.0, prior_sd))
        with plate("data", y_data):
            ObservedParameter("y", Normal(mu, obs_sd), y_data)
    post_prec = 1.0 / (prior_sd ** 2) + n / (obs_sd ** 2)
    post_var = 1.0 / post_prec
    post_mean = post_var * (y.sum().item() / (obs_sd ** 2))
    return model, post_mean, post_var ** 0.5


@pytest.mark.parametrize("sampler_name,kwargs", [
    ("sgld", dict(step_size=2e-3)),
    ("sghmc", dict(step_size=3e-2, friction=0.1, num_leapfrog=2)),
])
@pytest.mark.parametrize("chain_method", ["parallel", "vectorized"])
def test_sgmcmc_full_batch_recovers_conjugate_posterior(sampler_name, kwargs, chain_method):
    model, post_mean, post_sd = _conjugate_normal_model(n=60, seed=1)
    result = sample(
        n_samples=600,
        warmup_length=200,
        n_chains=2,
        model=model,
        sampler=sampler_name,
        chain_method=chain_method,
        progress_bar=False,
        check_convergence=False,
        seed=42,
        **kwargs,
    )
    draws = result["mu"].reshape(-1)
    assert draws.shape == (1200,)
    assert torch.isfinite(draws).all()
    assert abs(draws.mean().item() - post_mean) < 0.12
    assert abs(draws.std().item() - post_sd) < 0.08


@pytest.mark.parametrize("sampler_name,kwargs", [
    ("sgld", dict(step_size=1.5e-3, decay_rate=0.0)),
    ("sghmc", dict(step_size=2.5e-2, friction=0.1, num_leapfrog=2)),
])
@pytest.mark.parametrize("chain_method", ["parallel", "vectorized"])
def test_sgmcmc_minibatch_recovers_linear_regression_posterior(sampler_name, kwargs, chain_method):
    torch.manual_seed(0)
    n = 160
    x = torch.randn(n)
    y = 1.5 + 2.0 * x + 0.5 * torch.randn(n)

    with Model() as model:
        x_data = Data("x", x)
        y_data = Data("y_data", y)
        alpha = RandomParameter("alpha", Normal(0.0, 5.0))
        beta = RandomParameter("beta", Normal(0.0, 5.0))
        with plate("data", x_data):
            ObservedParameter("y", Normal(alpha + beta * x_data, 0.5), y_data)

    result = sample(
        n_samples=400,
        warmup_length=200,
        n_chains=2,
        model=model,
        sampler=sampler_name,
        batch_size=32,
        chain_method=chain_method,
        progress_bar=False,
        check_convergence=False,
        seed=123,
        **kwargs,
    )
    assert result["alpha"].shape == (2, 400, 1)
    assert result["beta"].shape == (2, 400, 1)
    assert abs(result["alpha"].mean().item() - 1.5) < 0.2
    assert abs(result["beta"].mean().item() - 2.0) < 0.2


def test_sgmcmc_decay_schedule_and_clipping():
    model, _, _ = _conjugate_normal_model(n=40, seed=0)
    res = sample(
        n_samples=30,
        warmup_length=10,
        n_chains=2,
        model=model,
        sampler="sgld",
        batch_size=10,
        step_size=5e-3,
        decay_rate=0.55,
        decay_steps=10.0,
        clip_norm=5.0,
        chain_method="vectorized",
        progress_bar=False,
        check_convergence=False,
        seed=7,
    )
    steps = res.sample_stats.blocks[0]["stats"]["step_size"][0]
    assert steps[0] > steps[-1]
    assert torch.isfinite(res["mu"]).all()


def test_sgmcmc_validation_errors():
    model, _, _ = _conjugate_normal_model(n=20, seed=0)

    with pytest.raises(ValueError, match="batch_size is only supported"):
        sample(10, 5, n_chains=1, model=model, sampler="nuts", batch_size=5, progress_bar=False, check_convergence=False)

    with pytest.raises(ValueError, match="batch_size is only supported"):
        sample(10, 5, n_chains=1, model=model, sampler="metropolis", batch_size=5, progress_bar=False, check_convergence=False)

    with Model() as discrete_model:
        RandomParameter("z", Bernoulli(0.5))

    with pytest.raises(RuntimeError, match="SGLD can only be used with continuous"):
        sample(5, 2, n_chains=1, model=discrete_model, sampler="sgld", progress_bar=False, check_convergence=False)

    with pytest.raises(RuntimeError, match="SGHMC can only be used with continuous"):
        sample(5, 2, n_chains=1, model=discrete_model, sampler="sghmc", progress_bar=False, check_convergence=False)

    with pytest.raises(ValueError, match="step_size"):
        SGLD(lambda x: x, step_size=0.0)
    with pytest.raises(ValueError, match="friction"):
        SGHMC(lambda x: x, friction=0.0)
    with pytest.raises(ValueError, match="friction"):
        SGHMC(lambda x: x, friction=1.5)
    with pytest.raises(ValueError, match="num_leapfrog"):
        SGHMC(lambda x: x, num_leapfrog=0)
