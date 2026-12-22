"""Level (random walk) and AR(p) TimeSeries fast O(T) path, Kalman equivalence, gradients, and NUTS."""

import math
import warnings

import numpy as np
import pytest
import torch
from scipy.linalg import toeplitz
from scipy.signal import lfilter
from scipy.stats import multivariate_normal

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Distributions import HalfNormal, Normal, Uniform
from BayesianDLL.TimeSeries import AR, Constant, Level, TimeSeries
from BayesianDLL.TimeSeries._timeseries import _is_stationary as is_stationary
from test_vectorized import chain_by_chain, random_values

t = torch.tensor


def ar_autocovariance(phi, sigma, n):
    """Toeplitz covariance of a stationary AR process from its MA(infinity) weights."""
    psi = lfilter([1.0], np.r_[1.0, -np.asarray(phi)], np.r_[1.0, np.zeros(500)])
    gamma = np.array([sigma ** 2 * psi[: len(psi) - h] @ psi[h:] for h in range(n)])
    return toeplitz(gamma)


def grw_covariance(T, sigma, s0):
    idx = np.arange(T)
    return s0 ** 2 + sigma ** 2 * np.minimum.outer(idx, idx)


def _fd_check(make, params, x, rtol=1e-5, atol=1e-6, eps=1e-6):
    d = make(params)
    grads = d.log_pdf_param_grads(x)
    for k, base in params.items():
        base = base.clone()
        fd = torch.zeros_like(base)
        for i in range(base.numel()):
            for sign in (1.0, -1.0):
                p2 = dict(params)
                v = base.clone().reshape(-1)
                v[i] += sign * eps
                p2[k] = v.reshape(base.shape)
                fd.reshape(-1)[i] += sign * float(make(p2).log_pdf(x).sum()) / (2.0 * eps)
        g = grads[k]
        if base.ndim == 0:
            g = g.sum()
        else:
            while g.ndim > base.ndim:
                g = g.sum(0)
        torch.testing.assert_close(g, fd, rtol=rtol, atol=atol)

    gx = d.log_pdf_grad(x)
    fd_x = torch.zeros_like(x)
    for i in range(x.numel()):
        if math.isnan(float(x.reshape(-1)[i])):
            continue
        for sign in (1.0, -1.0):
            v = x.clone().reshape(-1)
            v[i] += sign * eps
            fd_x.reshape(-1)[i] += sign * float(d.log_pdf(v.reshape(x.shape)).sum()) / (2.0 * eps)
    torch.testing.assert_close(gx, fd_x, rtol=rtol, atol=atol)


# ============================================================ Level (random walk)
@pytest.mark.parametrize("use_scale", [True, False])
def test_level_matches_dense_normal_and_kalman(use_scale):
    T, sigma, drift, m0, s0 = 7, 0.8, 0.3, -0.5, 2.0
    x = torch.randn(T)
    if use_scale:
        d = TimeSeries(Level(sigma, init_mean=m0, init_scale=s0, drift=drift), n_steps=T)
    else:
        d = TimeSeries(Level(sigma, init_mean=m0, init_var=s0 ** 2, drift=drift), n_steps=T)
    assert d._fast_kind == "level"

    mean = m0 + drift * np.arange(T)
    ref = multivariate_normal(mean=mean, cov=grw_covariance(T, sigma, s0)).logpdf(x.numpy())
    assert float(d.log_pdf(x)) == pytest.approx(ref, abs=1e-10)
    torch.testing.assert_close(d.mean(), t(mean))
    torch.testing.assert_close(d.variance(), t(np.diag(grw_covariance(T, sigma, s0))))

    # Fast path matches Kalman path to machine precision
    kalman_lp, _ = d._run_kalman(x)
    torch.testing.assert_close(d.log_pdf(x), kalman_lp, rtol=1e-12, atol=1e-12)
    fast_pgrads = d.log_pdf_param_grads(x)
    kalman_pgrads = d._kalman_gradients(x)[0]
    assert set(fast_pgrads.keys()) == set(kalman_pgrads.keys())
    for k in fast_pgrads:
        torch.testing.assert_close(fast_pgrads[k], kalman_pgrads[k], rtol=1e-11, atol=1e-11)


def test_level_gradients_and_nan_fallback():
    x = torch.randn(3, 6)
    params = {
        "level.scale": t(0.8),
        "level.drift": t(0.3),
        "level.init_mean": t(-0.5),
        "level.init_scale": t(2.0),
        "constant.value": t(0.4),
    }
    make = lambda p: TimeSeries(
        Level(p["level.scale"], init_mean=p["level.init_mean"], init_scale=p["level.init_scale"], drift=p["level.drift"])
        + Constant(p["constant.value"]),
        n_steps=6,
    )
    _fd_check(make, params, x)

    # Verify NaN observations fall back seamlessly to Kalman path with exact gradients
    x_nan = x[0].clone()
    x_nan[2] = math.nan
    d = make(params)
    assert math.isfinite(float(d.log_pdf(x_nan)))
    _fd_check(make, params, x_nan)

    # Mutually exclusive init_var and init_scale
    with pytest.raises(ValueError, match="at most one"):
        Level(0.5, init_var=1.0, init_scale=1.0)


def test_level_batched_parameters_and_sampling():
    d = TimeSeries(Level(t([0.5, 2.0]), init_scale=t([0.5, 2.0]), drift=t([0.0, 0.1])), n_steps=5)
    assert d.batch_shape == (2,) and d.event_shape == (5,)
    s = d.sample(8000)
    assert s.shape == (8000, 2, 5)
    torch.testing.assert_close(s.mean(0), d.mean(), atol=0.07, rtol=0)
    torch.testing.assert_close(s.var(0), d.variance(), rtol=0.09, atol=0)
    lp = d.log_pdf(s[:3])
    assert lp.shape == (3, 2)
    one = TimeSeries(Level(0.5, init_scale=0.5, drift=0.0), n_steps=5)
    torch.testing.assert_close(lp[:, 0], one.log_pdf(s[:3, 0]))


# ============================================================ AR(p)
PHIS = [[0.6], [0.5, -0.3], [0.4, 0.2, -0.1]]


@pytest.mark.parametrize("phi", PHIS)
def test_ar_stationary_matches_dense_normal_and_kalman(phi):
    n, sigma, mu = 10, 1.3, 0.7
    x = torch.randn(n)
    d = TimeSeries(AR(t(phi), sigma) + Constant(mu), n_steps=n)
    assert d._fast_kind == "ar"
    ref = multivariate_normal(mean=np.full(n, mu), cov=ar_autocovariance(phi, sigma, n)).logpdf(x.numpy())
    assert float(d.log_pdf(x)) == pytest.approx(ref, abs=1e-10)
    assert float(d.variance()[0]) == pytest.approx(ar_autocovariance(phi, sigma, 1)[0, 0], rel=1e-10)

    # Fast path matches Kalman path to machine precision
    kalman_lp, _ = d._run_kalman(x)
    torch.testing.assert_close(d.log_pdf(x), kalman_lp, rtol=1e-12, atol=1e-12)
    fast_g = d.log_pdf_param_grads(x)
    kalman_g = d._kalman_gradients(x)[0]
    assert set(fast_g.keys()) == set(kalman_g.keys())
    for k in fast_g:
        torch.testing.assert_close(fast_g[k], kalman_g[k], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("phi", PHIS)
def test_ar_stationary_gradients_and_nan_fallback(phi):
    x = torch.randn(2, 12)
    params = {"ar.phi": t(phi), "ar.scale": t(1.3), "constant.value": t(0.4)}
    make = lambda p: TimeSeries(AR(p["ar.phi"], p["ar.scale"]) + Constant(p["constant.value"]))
    _fd_check(make, params, x)

    # NaN fallback to Kalman
    x_nan = x[0].clone()
    x_nan[4] = math.nan
    _fd_check(make, params, x_nan)


def test_ar_scalar_phi_and_normal_init_match_kalman_and_fd():
    x = torch.randn(10)
    params = {
        "ar.phi": t(0.75),
        "ar.scale": t(0.9),
        "ar.init_mean": t(0.3),
        "ar.init_scale": t(1.5),
        "constant.value": t(-0.2),
    }
    make = lambda p: TimeSeries(
        AR(p["ar.phi"], p["ar.scale"], init="normal", init_mean=p["ar.init_mean"], init_scale=p["ar.init_scale"])
        + Constant(p["constant.value"])
    )
    d = make(params)
    assert d._fast_kind == "ar"
    kalman_lp, _ = d._run_kalman(x)
    torch.testing.assert_close(d.log_pdf(x), kalman_lp, rtol=1e-12, atol=1e-12)
    fast_g = d.log_pdf_param_grads(x)
    kalman_g = d._kalman_gradients(x)[0]
    for k in fast_g:
        torch.testing.assert_close(fast_g[k], kalman_g[k], rtol=1e-11, atol=1e-11)
    _fd_check(make, params, x)


def test_ar_outside_stationary_region_is_minus_infinity_with_zero_gradients():
    x = torch.randn(8)
    for phi in ([1.2], [0.5, 0.7], [-1.0]):
        d = TimeSeries(AR(t(phi), 1.0))
        assert float(d.log_pdf(x)) == -math.inf
        assert all(torch.all(g == 0) for g in d.log_pdf_param_grads(x).values())
        assert torch.all(d.log_pdf_grad(x) == 0)
        assert not bool(is_stationary(t(phi)))
    assert bool(is_stationary(t([0.5, -0.3])))
    # init="normal" needs no stationarity
    assert math.isfinite(float(TimeSeries(AR(t([1.2]), 1.0, init="normal", init_scale=1.0)).log_pdf(x)))


def test_ar_batched_coefficients_agree_with_a_loop():
    phi = t([[0.6, 0.0], [0.5, -0.3], [-0.2, 0.3]])
    sigma = t([1.0, 0.5, 2.0])
    x = torch.randn(4, 3, 9)
    d = TimeSeries(AR(phi, sigma) + Constant(0.1), n_steps=9)
    assert d.batch_shape == (3,)
    lp = d.log_pdf(x)
    assert lp.shape == (4, 3)
    grads = d.log_pdf_param_grads(x)
    for b in range(3):
        one = TimeSeries(AR(phi[b], sigma[b]) + Constant(0.1))
        torch.testing.assert_close(lp[:, b], one.log_pdf(x[:, b]))
        torch.testing.assert_close(grads["ar.phi"][:, b], one.log_pdf_param_grads(x[:, b])["ar.phi"])


def test_ar_sampling_reproduces_stationary_moments():
    phi, sigma, mu = [0.6, -0.25], 1.2, 0.5
    d = TimeSeries(AR(t(phi), sigma) + Constant(mu), n_steps=6)
    s = d.sample(10000)
    assert s.shape == (10000, 6)
    cov = ar_autocovariance(phi, sigma, 6)
    emp = np.cov(s.numpy().T)
    np.testing.assert_allclose(emp, cov, atol=0.12)
    np.testing.assert_allclose(s.mean(0).numpy(), np.full(6, mu), atol=0.06)
    entropy = 0.5 * np.linalg.slogdet(2 * np.pi * np.e * cov)[1]
    assert float(d.log_pdf(s).mean()) == pytest.approx(-entropy, abs=0.08)
    with pytest.raises(ValueError):
        TimeSeries(AR(t([1.1]), 1.0), n_steps=4).sample(2)


def test_series_length_is_needed_for_sampling_only():
    d = TimeSeries(AR(t([0.5]), 1.0))
    assert d.event_shape == ()
    assert math.isfinite(float(d.log_pdf(torch.randn(5))))
    with pytest.raises(ValueError):
        d.sample(2)


# ============================================================ models
def ar_normal_model():
    x = torch.sin(torch.arange(15.0) * 0.7) + 0.3 * torch.randn(15, generator=torch.Generator().manual_seed(2))
    with Model() as model:
        phi = RandomParameter("phi", Uniform(-0.8, 0.8), shape=2)
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        mu = RandomParameter("mu", Normal(0.0, 1.0))
        ObservedParameter("x", TimeSeries(AR(phi, sigma, init="normal", init_scale=2.0) + Constant(mu)), x)
    return model


def ar_stationary_model():
    x = torch.sin(torch.arange(15.0) * 0.7) + 0.3 * torch.randn(15, generator=torch.Generator().manual_seed(2))
    with Model() as model:
        phi = RandomParameter("phi", Uniform(-0.4, 0.4), shape=2)
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        ObservedParameter("x", TimeSeries(AR(phi, sigma) + Constant(0.2)), x)
    return model


def random_walk_model():
    x = torch.cumsum(0.4 * torch.randn(12, generator=torch.Generator().manual_seed(3)), 0)
    with Model() as model:
        sigma = RandomParameter("sigma", HalfNormal(1.0))
        drift = RandomParameter("drift", Normal(0.0, 1.0))
        ObservedParameter("x", TimeSeries(Level(sigma, init_scale=sigma, drift=drift)), x)
    return model


def latent_series_model():
    y = torch.randn(10, generator=torch.Generator().manual_seed(4))
    with Model() as model:
        sigma = RandomParameter("sigma", HalfNormal(1.0))
        level = RandomParameter("level", TimeSeries(Level(sigma, init_scale=sigma), n_steps=10))
        ObservedParameter("y", Normal(level, 0.5), y)
    return model


ZOO = {
    "ar_normal": ar_normal_model,
    "ar_stationary": ar_stationary_model,
    "random_walk": random_walk_model,
    "latent_series": latent_series_model,
}


@pytest.mark.parametrize("name", list(ZOO))
def test_batched_models_equal_chain_by_chain_and_finite_differences(name):
    model = ZOO[name]()
    n_chains = 4
    values = random_values(model, n_chains, torch.Generator().manual_seed(5))
    names = list(model.params)
    expected_lp, expected_grads = chain_by_chain(model, values, names)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with model.batched(n_chains, values=values):
            assert model._batch_mode == "tensor", model.batch_fallback_reason
            lp = model.model_log_prob()
            grads = model.joint_grad_log_prob(names)
    torch.testing.assert_close(lp, expected_lp, rtol=1e-12, atol=1e-12)
    for n in names:
        torch.testing.assert_close(grads[n], expected_grads[n], rtol=1e-9, atol=1e-10)
    for n in names:
        u = model.params[n].unconstrained_value.clone()
        flat = u.reshape(-1)
        fd = torch.zeros_like(flat)
        for i in range(flat.numel()):
            for sign in (1, -1):
                v = flat.clone()
                v[i] += sign * 1e-6
                model.params[n].set_unconstrained_value(v.reshape(u.shape))
                fd[i] += sign * float(model.model_log_prob()) / 2e-6
        model.params[n].set_unconstrained_value(u)
        torch.testing.assert_close(model.joint_grad_log_prob(names)[n].reshape(-1), fd, rtol=1e-5, atol=1e-6)


def _posterior(model, n=120, warmup=100, chains=2, seed=5):
    from BayesianDLL import sample
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sample(n, warmup, n_chains=chains, model=model, progress_bar=False, seed=seed, chain_method="vectorized")


def _covers(draws, truth, k=3.5):
    d = draws.reshape(-1, *draws.shape[2:])
    return bool(torch.all((d.mean(0) - truth).abs() < k * d.std(0)))


def test_nuts_recovers_ar2_parameters_with_the_stationary_likelihood():
    truth = t([0.5, -0.3])
    x = TimeSeries(AR(truth, 0.8) + Constant(1.0), n_steps=150).sample(1)[0]
    with Model() as model:
        phi = RandomParameter("phi", Uniform(-0.9, 0.9), shape=2)
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        mu = RandomParameter("mu", Normal(0.0, 3.0))
        ObservedParameter("x", TimeSeries(AR(phi, sigma) + Constant(mu)), x)
    result = _posterior(model)
    assert _covers(result["phi"], truth) and _covers(result["sigma"], t(0.8)) and _covers(result["mu"], t(1.0))


def test_nuts_recovers_random_walk_drift_and_scale():
    x = TimeSeries(Level(0.5, init_scale=0.5, drift=0.2), n_steps=120).sample(1)[0]
    with Model() as model:
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        drift = RandomParameter("drift", Normal(0.0, 1.0))
        ObservedParameter("x", TimeSeries(Level(sigma, init_scale=sigma, drift=drift)), x)
    result = _posterior(model)
    assert _covers(result["sigma"], t(0.5)) and _covers(result["drift"], t(0.2))


def test_latent_random_walk_prior_gives_the_conjugate_posterior_mean():
    """A random-walk prior and Gaussian noise: the posterior mean of the latent series is the exact smoother."""
    T, sigma, tau = 6, 0.7, 0.5
    y = torch.randn(T, generator=torch.Generator().manual_seed(9))
    cov = grw_covariance(T, sigma, sigma)
    prior_precision = np.linalg.inv(cov)
    precision = prior_precision + np.eye(T) / tau ** 2
    mean = np.linalg.solve(precision, y.numpy() / tau ** 2)
    with Model() as model:
        level = RandomParameter("level", TimeSeries(Level(sigma, init_scale=sigma), n_steps=T))
        ObservedParameter("y", Normal(level, tau), y)
    result = _posterior(model, n=250, warmup=120)
    d = result["level"].reshape(-1, T)
    sd = np.sqrt(np.diag(np.linalg.inv(precision)))
    assert np.all(np.abs(d.mean(0).numpy() - mean) < 0.25 * sd + 0.04)
    assert np.all(np.abs(d.std(0).numpy() / sd - 1) < 0.25)


def test_time_series_priors_support_prior_and_posterior_predictive():
    from BayesianDLL import prior_predictive
    with Model() as model:
        sigma = RandomParameter("sigma", HalfNormal(1.0))
        phi = RandomParameter("phi", Uniform(-0.8, 0.8), shape=1)
        ObservedParameter("x", TimeSeries(AR(phi, sigma), n_steps=20), torch.zeros(20))
    result = prior_predictive(50, samples_per_step=1, model=model, progress_bar=False)
    assert result["x"].shape[-1] == 20 and torch.isfinite(result["x"]).all()
