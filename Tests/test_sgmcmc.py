"""Tests for SGLD and SGHMC stochastic-gradient MCMC samplers."""

import pytest
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Samplers import sample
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
    with pytest.raises(ValueError, match="precondition_decay"):
        SGLD(lambda x: x, precondition=True, precondition_decay=1.0)
    with pytest.raises(ValueError, match="precondition_eps"):
        SGHMC(lambda x: x, precondition=True, precondition_eps=0.0)


@pytest.mark.parametrize("sampler_name,kwargs", [
    ("sgld", dict(step_size=3e-2, precondition=True)),
    ("sghmc", dict(step_size=4e-2, friction=0.1, num_leapfrog=2, precondition=True)),
])
@pytest.mark.parametrize("chain_method", ["parallel", "vectorized"])
def test_preconditioned_sgmcmc_ill_conditioned_minibatch(sampler_name, kwargs, chain_method):
    """Preconditioned SGLD and Scale-Adapted SGHMC recover an ill-conditioned 2D posterior (30x std ratio)."""
    torch.manual_seed(0)
    n = 160
    sig = torch.tensor([0.5, 15.0], dtype=torch.float64)
    true_mu = torch.tensor([1.0, -1.5], dtype=torch.float64)
    y = true_mu + sig * torch.randn(n, 2, dtype=torch.float64)
    prior_sd = 10.0
    post_var = 1.0 / (1.0 / prior_sd ** 2 + n / sig ** 2)
    post_mean = post_var * (y.sum(0) / sig ** 2)
    post_sd = post_var.sqrt()

    with Model() as model:
        y_data = Data("y_data", y, event_ndim=1)
        mu = RandomParameter("mu", Normal(0.0, prior_sd), shape=(2,))
        with plate("data", y_data):
            ObservedParameter("y", Normal(mu, sig), y_data)

    result = sample(
        n_samples=700,
        warmup_length=400,
        n_chains=4,
        model=model,
        sampler=sampler_name,
        batch_size=32,
        chain_method=chain_method,
        progress_bar=False,
        check_convergence=False,
        seed=42,
        **kwargs,
    )
    draws = result["mu"].reshape(-1, 2)
    assert torch.isfinite(draws).all()
    # Tight coordinate (post_sd ~ 0.04) and wide coordinate (post_sd ~ 1.18) both recovered accurately
    assert abs(draws[:, 0].mean().item() - post_mean[0].item()) < 0.06
    assert abs(draws[:, 0].std().item() - post_sd[0].item()) < 0.03
    assert abs(draws[:, 1].mean().item() - post_mean[1].item()) < 0.45
    assert abs(draws[:, 1].std().item() - post_sd[1].item()) < 0.35


def test_preconditioned_sgmcmc_freezes_statistics_after_warmup():
    """Preconditioner statistics adapt during warmup and stay frozen afterwards."""
    sgld = SGLD(lambda x: -2.0 * x, step_size=1e-2, precondition=True)
    theta = torch.tensor([2.0, -3.0], dtype=torch.float64)
    for _ in range(5):
        theta, *_ = sgld.step(theta, warmup=True)
    frozen_s = sgld._s.clone()
    for _ in range(5):
        theta, *_ = sgld.step(theta, warmup=False)
    torch.testing.assert_close(sgld._s, frozen_s)

    sghmc = SGHMC(lambda x: -2.0 * x, step_size=2e-2, friction=0.1, num_leapfrog=2, precondition=True)
    theta = torch.tensor([2.0, -3.0], dtype=torch.float64)
    for _ in range(5):
        theta, *_ = sghmc.step(theta, warmup=True)
    frozen_mean, frozen_sq, frozen_tau = sghmc._g_mean.clone(), sghmc._g_sq.clone(), sghmc._tau.clone()
    for _ in range(5):
        theta, *_ = sghmc.step(theta, warmup=False)
    torch.testing.assert_close(sghmc._g_mean, frozen_mean)
    torch.testing.assert_close(sghmc._g_sq, frozen_sq)
    torch.testing.assert_close(sghmc._tau, frozen_tau)
