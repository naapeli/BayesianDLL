import math

import pytest
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Samplers import sample
from BayesianDLL.Distributions import (
    Bernoulli,
    ContinuousReal,
    DiscreteRange,
    Gamma,
    HalfNormal,
    MultivariateNormal,
    Normal,
)
from BayesianDLL.GP import LatentGP, RBF
from BayesianDLL.Samplers import EllipticalSlice, SamplingBlock
from BayesianDLL.Samplers._sample import _build_blocks, _select_sampler
from BayesianDLL.TimeSeries import Level, SARIMA, Seasonal, TimeSeries, Trend


def _conjugate_mvn_posterior(mu0, cov0, obs_prec, obs_sum):
    """Exact posterior (mean, cov) for x ~ N(mu0, cov0) and sum of Gaussian likelihoods with precision obs_prec."""
    prec0 = torch.linalg.inv(cov0)
    post_prec = prec0 + obs_prec
    post_cov = torch.linalg.inv(post_prec)
    post_mean = post_cov @ (prec0 @ mu0 + obs_sum)
    return post_mean, post_cov


# ------------------------------------------------------------------ standalone
@pytest.mark.parametrize("mode", ["cov", "scale_tril", "precision", "sample_fn"])
def test_standalone_elliptical_slice_conjugate_mvn(mode):
    torch.manual_seed(0)
    mu0 = torch.tensor([1.0, -0.5], dtype=torch.float64)
    cov0 = torch.tensor([[1.2, 0.4], [0.4, 0.8]], dtype=torch.float64)
    chol0 = torch.linalg.cholesky(cov0)
    prec0 = torch.linalg.inv(cov0)

    y = torch.tensor([2.2, -1.1], dtype=torch.float64)
    like_cov = torch.tensor([[0.5, -0.15], [-0.15, 0.4]], dtype=torch.float64)
    like_prec = torch.linalg.inv(like_cov)

    def log_lik(theta):
        diff = y - theta
        return -0.5 * (diff @ like_prec @ diff)

    if mode == "cov":
        sampler = EllipticalSlice(log_lik, mu0, cov0)
    elif mode == "scale_tril":
        sampler = EllipticalSlice(log_lik, mu0, prior_scale_tril=chol0)
    elif mode == "precision":
        sampler = EllipticalSlice(log_lik, mu0, prior_precision=prec0)
    else:
        sampler = EllipticalSlice(log_lik, mu0, prior_sample_fn=lambda: chol0 @ torch.randn(2, dtype=torch.float64))

    theta = mu0.clone()
    draws = []
    for i in range(1000):
        theta, step_size, acc, div = sampler.step(theta, warmup=i < 200)
        assert step_size == 1.0 and acc == 1.0 and not div
        if i >= 200:
            draws.append(theta.clone())

    samples = torch.stack(draws)
    expected_mean, expected_cov = _conjugate_mvn_posterior(mu0, cov0, like_prec, like_prec @ y)
    torch.testing.assert_close(samples.mean(0), expected_mean, atol=0.12, rtol=0)
    centered = samples - samples.mean(0)
    empirical_cov = (centered.T @ centered) / (samples.shape[0] - 1)
    torch.testing.assert_close(empirical_cov, expected_cov, atol=0.14, rtol=0)

    assert set(sampler.last_stats) == {"n_evals", "accept_stat", "step_size", "lp"}
    assert sampler.last_stats["n_evals"] >= 1
    assert sampler.last_stats["accept_stat"] == 1.0
    if mode in ("cov", "scale_tril", "precision"):
        log_prior_expected = MultivariateNormal(mu0, covariance=cov0).log_pdf(theta).item()
        assert sampler.last_stats["lp"] == pytest.approx(log_lik(theta).item() + log_prior_expected)
    else:
        assert sampler.last_stats["lp"] == pytest.approx(log_lik(theta).item())

    sampler.reset()
    assert sampler.m == 0


def test_standalone_elliptical_slice_default_isotropic_and_errors():
    torch.manual_seed(1)
    y = torch.tensor([1.5, -2.0], dtype=torch.float64)
    sigma_obs = 0.5

    def log_lik(theta):
        return -0.5 * ((y - theta) ** 2).sum() / (sigma_obs ** 2)

    sampler = EllipticalSlice(log_lik)
    theta = torch.zeros(2, dtype=torch.float64)
    draws = []
    for i in range(800):
        theta, *_ = sampler.step(theta)
        if i >= 200:
            draws.append(theta.clone())
    samples = torch.stack(draws)
    post_var = 1.0 / (1.0 + 1.0 / sigma_obs ** 2)
    post_mean = post_var * (y / sigma_obs ** 2)
    torch.testing.assert_close(samples.mean(0), post_mean, atol=0.1, rtol=0)
    torch.testing.assert_close(samples.var(0), torch.full((2,), post_var, dtype=torch.float64), atol=0.1, rtol=0)

    # Positional callable shorthand works
    pos_sampler = EllipticalSlice(log_lik, torch.zeros(2, dtype=torch.float64), lambda: torch.randn(2, dtype=torch.float64))
    pos_theta, _, acc, div = pos_sampler.step(torch.zeros(2, dtype=torch.float64))
    assert acc == 1.0 and not div and torch.isfinite(pos_theta).all()

    with pytest.raises(RuntimeError, match="zero likelihood"):
        EllipticalSlice(lambda x: -math.inf).step(torch.zeros(2))
    with pytest.raises(ValueError, match="at most one"):
        EllipticalSlice(log_lik, 0.0, torch.eye(2), prior_precision=torch.eye(2))
    with pytest.raises(ValueError, match="max_shrinks"):
        EllipticalSlice(log_lik, max_shrinks=0)
    with pytest.raises(ValueError, match="positive"):
        EllipticalSlice(log_lik, 0.0, -1.0).step(torch.zeros(1))


# ----------------------------------------------------------- model integration
@pytest.mark.integration
def test_model_normal_normal_conjugate_multichain():
    torch.manual_seed(42)
    y = torch.tensor([1.2, 2.1, 0.4, 1.9, 1.5, 0.8, 2.6, 1.1], dtype=torch.float64)
    m0, s0, sigma = 0.5, 2.0, 1.0

    with Model() as model:
        mu = RandomParameter("mu", Normal(m0, s0), sampler="elliptical_slice")
        ObservedParameter("y", Normal(mu, sigma), y)

    result = model.sample(400, 100, n_chains=2, progress_bar=False, check_convergence=False, seed=7)
    post_var = 1.0 / (1.0 / s0 ** 2 + y.numel() / sigma ** 2)
    post_mean = post_var * (m0 / s0 ** 2 + y.sum().item() / sigma ** 2)

    assert result["mu"].shape == (2, 400, 1)
    assert result.sample_stats.samplers == ["elliptical_slice"]
    assert result["mu"].mean().item() == pytest.approx(post_mean, abs=0.08)
    assert result["mu"].var().item() == pytest.approx(post_var, rel=0.25)

    draw0 = {"mu": result["mu"][0, 0]}
    with model.temporarily_set_many(draw0):
        assert result.lp[0, 0].item() == pytest.approx(float(model.model_log_prob()), rel=1e-6)


@pytest.mark.integration
def test_model_sample_sampler_kwarg_multivariate_normal():
    mu0 = torch.tensor([0.5, -1.0], dtype=torch.float64)
    cov0 = torch.tensor([[1.5, 0.6], [0.6, 1.0]], dtype=torch.float64)
    y = torch.tensor([[1.8, -0.2], [2.2, 0.1], [1.4, -0.5]], dtype=torch.float64)
    like_cov = torch.tensor([[0.6, 0.1], [0.1, 0.5]], dtype=torch.float64)

    with Model() as model:
        x = RandomParameter("x", MultivariateNormal(mu0, covariance=cov0))
        ObservedParameter("y", MultivariateNormal(x, covariance=like_cov), y)

    result = sample(500, 100, n_chains=1, model=model, progress_bar=False, check_convergence=False, seed=11, sampler="elliptical_slice")
    like_prec = torch.linalg.inv(like_cov)
    expected_mean, expected_cov = _conjugate_mvn_posterior(mu0, cov0, y.shape[0] * like_prec, like_prec @ y.sum(0))

    samples = result["x"].reshape(-1, 2)
    assert result.sample_stats.samplers == ["elliptical_slice"]
    torch.testing.assert_close(samples.mean(0), expected_mean, atol=0.1, rtol=0)
    centered = samples - samples.mean(0)
    empirical_cov = (centered.T @ centered) / (samples.shape[0] - 1)
    torch.testing.assert_close(empirical_cov, expected_cov, atol=0.12, rtol=0)


@pytest.mark.integration
def test_latent_gp_posterior_with_elliptical_slice():
    torch.manual_seed(0)
    x_vals = torch.linspace(-2.0, 2.0, 12, dtype=torch.float64)
    true_f = torch.sin(x_vals)
    y_vals = true_f + 0.2 * torch.randn_like(x_vals)

    with Model() as model:
        X = Data("X", x_vals)
        z = RandomParameter("z", Normal(0.0, 1.0), shape=12, sampler="elliptical_slice")
        f = LatentGP("f", X, RBF(lengthscale=1.0, variance=1.0), latent=z)
        ObservedParameter("y", Normal(f, 0.2), y_vals)

    result = model.sample(400, 100, n_chains=1, progress_bar=False, check_convergence=False, seed=5)
    assert result["f"].shape == (1, 400, 12)
    assert result.sample_stats.samplers == ["elliptical_slice"]

    # Exact GP posterior mean: K (K + sigma^2 I)^{-1} y
    kernel_mat = RBF(lengthscale=1.0, variance=1.0)(x_vals[:, None], x_vals[:, None])
    K = kernel_mat + 1e-6 * torch.eye(12, dtype=torch.float64)
    exact_mean = K @ torch.linalg.solve(K + 0.04 * torch.eye(12, dtype=torch.float64), y_vals)
    torch.testing.assert_close(result["f"].mean((0, 1)), exact_mean, atol=0.12, rtol=0)


def test_latent_gp_name_resolves_in_sampling_block():
    x_vals = torch.linspace(0.0, 1.0, 5, dtype=torch.float64)
    with Model() as model:
        X = Data("X", x_vals)
        f = LatentGP("f", X, RBF(lengthscale=0.5, variance=1.0))
        ObservedParameter("y", Normal(f, 0.3), torch.zeros(5, dtype=torch.float64))

    block = SamplingBlock(model, ["f"], sampler_type="elliptical_slice")
    assert block.param_names == ["f_white"]
    assert block.sampler_type == "elliptical_slice"


@pytest.mark.integration
def test_gaussian_random_walk_posterior_with_elliptical_slice():
    torch.manual_seed(2)
    T = 8
    y_obs = torch.linspace(0.0, 2.0, T, dtype=torch.float64)
    sigma_rw = 0.5
    sigma_obs = 0.4

    with Model() as model:
        x = RandomParameter("x", TimeSeries(Level(sigma_rw, init_scale=sigma_rw), n_steps=T), sampler="elliptical_slice")
        ObservedParameter("y", Normal(x, sigma_obs), y_obs)

    result = model.sample(400, 100, n_chains=1, progress_bar=False, check_convergence=False, seed=13)
    assert result["x"].shape == (1, 400, T)
    assert result.sample_stats.samplers == ["elliptical_slice"]

    # Build exact GRW precision matrix (tridiagonal) for conjugate check.
    prec_prior = torch.zeros(T, T, dtype=torch.float64)
    inv_s2 = 1.0 / (sigma_rw ** 2)
    prec_prior[0, 0] = 2.0 * inv_s2
    for t in range(1, T - 1):
        prec_prior[t, t] = 2.0 * inv_s2
    prec_prior[T - 1, T - 1] = inv_s2
    for t in range(T - 1):
        prec_prior[t, t + 1] = -inv_s2
        prec_prior[t + 1, t] = -inv_s2
    prec_obs = (1.0 / sigma_obs ** 2) * torch.eye(T, dtype=torch.float64)
    exact_mean = torch.linalg.solve(prec_prior + prec_obs, (1.0 / sigma_obs ** 2) * y_obs)
    torch.testing.assert_close(result["x"].mean((0, 1)), exact_mean, atol=0.16, rtol=0)


@pytest.mark.integration
def test_ar1_posterior_and_hierarchical_blocks():
    torch.manual_seed(3)
    T = 6
    phi = torch.tensor([0.6], dtype=torch.float64)
    y_obs = torch.tensor([0.5, 0.8, 0.4, -0.2, -0.5, -0.3], dtype=torch.float64)

    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 2.0), sampler="elliptical_slice")
        x = RandomParameter("x", SARIMA(ar=phi, scale=0.5, mean=mu, n_steps=T), sampler="elliptical_slice")
        ObservedParameter("y", Normal(x, 0.4), y_obs)

    blocks = _build_blocks(model)
    assert [(b.param_names, b.sampler_type) for b in blocks] == [
        (["mu"], "elliptical_slice"),
        (["x"], "elliptical_slice"),
    ]
    result = model.sample(150, 50, n_chains=1, progress_bar=False, check_convergence=False, seed=19)
    assert result["x"].shape == (1, 150, T)
    assert result.sample_stats.samplers == ["elliptical_slice", "elliptical_slice"]
    assert torch.isfinite(result["x"]).all()
    assert torch.isfinite(result["mu"]).all()


def test_elliptical_slice_validation_and_errors():
    assert isinstance(_select_sampler(lambda x: -x.square().sum(), ContinuousReal(), sampler="elliptical_slice"), EllipticalSlice)

    with pytest.raises(RuntimeError, match="chosen sampler"):
        _select_sampler(lambda x: -x.square().sum(), ContinuousReal(), sampler="ess")

    with Model() as alias_param_model:
        RandomParameter("x", Normal(0.0, 1.0), sampler="ess")
    with pytest.raises(ValueError, match="Unknown sampler 'ess'"):
        _build_blocks(alias_param_model)
    with pytest.raises(ValueError, match="Unknown sampler 'ess'"):
        SamplingBlock(alias_param_model, ["x"])
    with pytest.raises(ValueError, match="Unknown sampler 'ess'"):
        alias_param_model.sample(10, 5, n_chains=1, progress_bar=False, check_convergence=False)

    with Model() as plain_model:
        RandomParameter("x", Normal(0.0, 1.0))
    with pytest.raises(RuntimeError, match="chosen sampler"):
        SamplingBlock(plain_model, ["x"], sampler_type="ess")
    with pytest.raises(ValueError, match="Unknown sampler 'ess'"):
        sample(10, 5, n_chains=1, model=plain_model, progress_bar=False, check_convergence=False, sampler="ess")

    with pytest.raises(RuntimeError, match="continuous"):
        _select_sampler(lambda x: x.sum(), DiscreteRange(0, 1), sampler="elliptical_slice")

    with Model() as non_gaussian:
        RandomParameter("rate", Gamma(2.0, 1.0), sampler="elliptical_slice")
    with pytest.raises(ValueError, match="Gaussian prior"):
        _build_blocks(non_gaussian)
    with pytest.raises(ValueError, match="Gaussian prior"):
        non_gaussian.sample(10, 5, n_chains=1, progress_bar=False, check_convergence=False)

    with Model() as half_normal:
        RandomParameter("s", HalfNormal(1.0))
    with pytest.raises(ValueError, match="Gaussian prior"):
        half_normal.sample(10, 5, n_chains=1, progress_bar=False, check_convergence=False, sampler="elliptical_slice")

    with Model() as discrete:
        RandomParameter("z", Bernoulli(0.5), sampler="elliptical_slice")
    with pytest.raises(ValueError, match="continuous Gaussian"):
        _build_blocks(discrete)

    # State-space integrated SARIMA works as an ESS prior
    with Model() as integrated_sarima:
        x = RandomParameter("x", SARIMA(ar=torch.tensor([0.5]), d=1, scale=0.5, init_var=4.0, n_steps=6), sampler="elliptical_slice")
        ObservedParameter("y", Normal(x, 0.5), torch.zeros(6, dtype=torch.float64))
    int_res = integrated_sarima.sample(40, 20, n_chains=1, progress_bar=False, check_convergence=False, seed=4)
    assert int_res["x"].shape == (1, 40, 6) and torch.isfinite(int_res["x"]).all()

    with Model() as nonstationary_ar:
        RandomParameter("x", SARIMA(ar=torch.tensor([1.2]), scale=1.0, n_steps=5), sampler="elliptical_slice")
    with pytest.raises(ValueError, match="stationary"):
        _build_blocks(nonstationary_ar)

    # Composite undifferenced TimeSeries works as an ESS prior
    with Model() as composite_ts:
        x = RandomParameter("x", TimeSeries(Trend(0.1, init_cov=1.0) + Seasonal(4, init_var=1.0), n_steps=8), sampler="elliptical_slice")
        ObservedParameter("y", Normal(x, 0.5), torch.zeros(8, dtype=torch.float64))
    comp_res = composite_ts.sample(40, 20, n_chains=1, progress_bar=False, check_convergence=False, seed=3)
    assert comp_res["x"].shape == (1, 40, 8) and torch.isfinite(comp_res["x"]).all()

    with Model() as dependent:
        a = RandomParameter("a", Normal(0.0, 1.0))
        RandomParameter("b", Normal(a, 1.0))
    with pytest.raises(ValueError, match="conditionally independent"):
        SamplingBlock(dependent, ["a", "b"], sampler_type="elliptical_slice")

    with Model() as valid:
        RandomParameter("x", Normal(0.0, 1.0), sampler="elliptical_slice")
    with pytest.raises(RuntimeError, match="vectorized"):
        valid.sample(10, 5, n_chains=2, progress_bar=False, check_convergence=False, chain_method="vectorized")
