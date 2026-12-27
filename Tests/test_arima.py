"""Tests for standalone SARIMA distribution (with state-space integration) and SARIMAFilter block."""

import math
import warnings

import numpy as np
import pytest
import torch
from scipy.linalg import toeplitz
from scipy.signal import lfilter
from scipy.stats import multivariate_normal as mvn

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import InvertibleMA, StationaryAR
from BayesianDLL.Deterministic._constraints import pacf_to_ar, pacf_to_ar_vjp
from BayesianDLL.Distributions import HalfNormal, Normal, StudentT, Uniform
from BayesianDLL.TimeSeries import SARIMA, StateSpace
from BayesianDLL.TimeSeries._sarima import _difference_coefficients
from test_vectorized import chain_by_chain, random_values

t = torch.tensor


def ref_cov(ar_poly, ma_poly, sigma, n):
    psi = lfilter(ma_poly, ar_poly, np.r_[1.0, np.zeros(4000)])
    g = np.array([sigma ** 2 * psi[: len(psi) - h] @ psi[h:] for h in range(n)])
    return toeplitz(g)


def ref_loglik(x, ar_poly, ma_poly, sigma, mean=0.0):
    mean_vec = np.full(len(x), mean) if np.ndim(mean) == 0 else np.asarray(mean)
    return mvn(mean_vec, ref_cov(ar_poly, ma_poly, sigma, len(x))).logpdf(np.asarray(x))


# ---------------------------------------------------------------------------
# Stationary SARIMA exact likelihood matches dense MultivariateNormal
# ---------------------------------------------------------------------------
def test_sarima_stationary_matches_dense_normal():
    n, sigma, mu = 14, 1.2, 0.3
    x = torch.randn(n, generator=torch.Generator().manual_seed(0))
    phi, th, Phi, Th = [0.5, -0.2], [0.4, 0.1], [0.3], [0.35]
    cases = [
        (SARIMA(ma=t(th), scale=sigma, mean=mu), [1.0], [1, *th]),
        (SARIMA(ar=t(phi), ma=t(th), scale=sigma, mean=mu), [1, *(-np.array(phi))], [1, *th]),
        (
            SARIMA(ar=t(phi), ma=t(th[:1]), scale=sigma, seasonal_ar=t(Phi), seasonal_ma=t(Th), period=4, mean=mu),
            np.convolve([1, -phi[0], -phi[1]], [1, 0, 0, 0, -Phi[0]]),
            np.convolve([1, th[0]], [1, 0, 0, 0, Th[0]]),
        ),
        (SARIMA(scale=sigma, mean=mu), [1.0], [1.0]),
        # Scalar AR/MA arguments
        (SARIMA(ar=0.5, ma=0.4, scale=sigma, mean=mu), [1.0, -0.5], [1.0, 0.4]),
    ]
    for d, ar_poly, ma_poly in cases:
        assert float(d.log_pdf(x)) == pytest.approx(ref_loglik(x.numpy(), ar_poly, ma_poly, sigma, mu), abs=1e-9)


def test_sarima_with_time_varying_mean_and_obs_scale_matches_dense_normal():
    n = 16
    g = torch.Generator().manual_seed(1)
    X = torch.randn(n, 2, generator=g)
    beta = t([0.7, -0.4])
    mu = 0.25 + X @ beta
    x = torch.randn(n, generator=g)

    obs_sd = 0.5
    d = SARIMA(ar=t([0.5]), ma=t([0.2]), scale=0.9, mean=mu, obs_scale=obs_sd)
    cov = ref_cov([1, -0.5], [1, 0.2], 0.9, n) + (obs_sd ** 2) * np.eye(n)
    ref = mvn(mu.numpy(), cov).logpdf(x.numpy())
    assert float(d.log_pdf(x)) == pytest.approx(ref, abs=1e-9)


def test_sarima_state_space_integration_matches_exact_conditional_in_diffuse_limit():
    """For large init_var, p(y_{k+1:N} | y_{1:k}) converges to the exact differenced SARMA density."""
    g = torch.Generator().manual_seed(2)
    n = 18
    x = torch.randn(n, generator=g).cumsum(0)
    v0 = 1e8

    # d = 1 with drift
    d1 = SARIMA(ar=t([0.4]), ma=t([0.3]), d=1, scale=1.1, drift=0.1, init_var=v0)
    # p(y_{2:N} | y_1) = p(y_{1:N}) - p(y_1) where y_1 ~ N(0, v0)
    ll_cond = float(d1.log_pdf(x)) - float(Normal(0.0, math.sqrt(v0)).log_pdf(x[0]))
    w = (x[1:] - x[:-1]).numpy()
    ref = ref_loglik(w, [1, -0.4], [1, 0.3], 1.1, 0.1)
    assert ll_cond == pytest.approx(ref, abs=1e-5)

    # d = 1, D = 1, period = 4 (k = 5 integrated states)
    s11 = SARIMA(ar=t([0.4]), d=1, D=1, period=4, scale=1.1, init_var=v0)
    ll_prefix = float(s11.log_pdf(x[:5]))
    ll_cond_s = float(s11.log_pdf(x)) - ll_prefix
    c = _difference_coefficients(1, 1, 4)
    w_s = np.array([sum(c[k] * x[i - k].item() for k in range(len(c))) for i in range(5, n)])
    ref_s = ref_loglik(w_s, [1, -0.4], [1.0], 1.1, 0.0)
    assert ll_cond_s == pytest.approx(ref_s, abs=1e-4)

    # Integrated SARIMAX with missing values (interior and trailing NaN) and obs_scale
    X = torch.randn(n, 2, generator=g)
    beta = t([0.8, -0.3])
    y_miss = x.clone()
    y_miss[6] = math.nan
    y_miss[-1] = math.nan
    sarimax = SARIMA(ar=t([0.4]), ma=t([0.2]), d=1, scale=0.8, mean=X @ beta, drift=0.15, obs_scale=0.3, init_var=50.0)
    assert math.isfinite(float(sarimax.log_pdf(y_miss)))
    ss = sarimax.to_state_space(y_miss)
    torch.testing.assert_close(sarimax.log_pdf(y_miss), ss.log_pdf(y_miss.unsqueeze(-1)), rtol=1e-12, atol=1e-12)
    fc = sarimax.forecast(y_miss, steps=4, n_samples=5, future_mean=torch.randn(4, 2, generator=g) @ beta)
    assert fc.shape == (5, 4) and torch.isfinite(fc).all()


# ---------------------------------------------------------------------------
# Finite-difference gradient checks for SARIMA
# ---------------------------------------------------------------------------
def _EXOG():
    return torch.sin(torch.arange(18.0)).reshape(-1, 1) * torch.ones(1, 2) + torch.arange(2.0)


SARIMA_CASES = {
    "arma": lambda p: SARIMA(ar=p["ar"], ma=p["ma"], scale=p["sigma"], mean=p["mu"]),
    "arima_drift_obs": lambda p: SARIMA(
        ar=p["ar"], ma=p["ma"], d=1, scale=p["sigma"], drift=p["drift"], obs_scale=p["obs_scale"], init_var=p["init_var"]
    ),
    "sarima_d2": lambda p: SARIMA(
        ar=p["ar"], ma=p["ma"], d=2, seasonal_ar=p["sar"], seasonal_ma=p["sma"], period=4,
        scale=p["sigma"], drift=p["drift"], init_var=p["init_var"],
    ),
    "sarimax_seasonal_diff": lambda p: SARIMA(
        ar=p["ar"], ma=p["ma"], d=1, seasonal_ar=p["sar"], seasonal_ma=p["sma"], D=1, period=4,
        scale=p["sigma"], mean=p["mean_vec"], drift=p["drift"], obs_scale=p["obs_scale"], init_var=p["init_var"],
    ),
}

SARIMA_KEY_MAP = {
    "ar": "ar",
    "ma": "ma",
    "sigma": "scale",
    "sar": "seasonal_ar",
    "sma": "seasonal_ma",
    "mu": "mean",
    "mean_vec": "mean",
    "drift": "drift",
    "obs_scale": "obs_scale",
    "init_var": "init_var",
}


@pytest.mark.parametrize("case", list(SARIMA_CASES))
def test_sarima_gradients_match_finite_differences(case):
    n = 18
    g = torch.Generator().manual_seed(7)
    x = torch.randn(n, generator=g).cumsum(0) * 0.3 + torch.randn(n, generator=g)
    x[5] = math.nan
    params = {
        "ar": t([0.5, -0.2]),
        "ma": t([0.35]),
        "sigma": t(1.1),
        "mu": t(0.2),
        "mean_vec": _EXOG() @ t([0.5, -0.3]),
        "drift": t(0.15),
        "sar": t([0.3]),
        "sma": t([0.25]),
        "obs_scale": t(0.4),
        "init_var": t(15.0),
    }
    d = SARIMA_CASES[case](params)
    grads = d.log_pdf_param_grads(x)
    for name in params:
        key = SARIMA_KEY_MAP[name]
        if key not in grads:
            continue
        # Avoid testing unused mu/mean_vec mismatch
        if name == "mu" and case == "sarimax_seasonal_diff":
            continue
        if name == "mean_vec" and case == "arma":
            continue
        base = params[name].clone()
        fd = torch.zeros_like(base)
        for i in range(base.numel()):
            for sign in (1, -1):
                q = dict(params)
                v = base.clone().reshape(-1)
                v[i] += sign * 1e-6
                q[name] = v.reshape(base.shape)
                fd.reshape(-1)[i] += sign * float(SARIMA_CASES[case](q).log_pdf(x)) / 2e-6
        actual = grads[key].reshape(-1).sum(0) if base.ndim == 0 else grads[key].reshape(base.shape)
        torch.testing.assert_close(actual, fd, rtol=1e-5, atol=1e-6, msg=lambda m, nm=name: f"{case}.{nm}: {m}")

    gx = d.log_pdf_grad(x)
    fd = torch.zeros(n)
    for i in range(n):
        if math.isnan(float(x[i])):
            continue
        for sign in (1, -1):
            v = x.clone()
            v[i] += sign * 1e-6
            fd[i] += sign * float(d.log_pdf(v)) / 2e-6
    torch.testing.assert_close(gx, fd, rtol=1e-5, atol=1e-6)


def test_non_stationary_sarima_and_validation():
    assert float(SARIMA(ar=t([1.1]), scale=1.0).log_pdf(torch.randn(8))) == -np.inf
    with pytest.raises(ValueError, match="drift"):
        SARIMA(ar=t([0.3]), drift=0.1)
    with pytest.raises(ValueError, match="period"):
        SARIMA(ar=t([0.3]), D=1)
    with pytest.raises(ValueError, match="period"):
        SARIMA(seasonal_ar=t([0.3]))


def test_pacf_parameterisation_is_stationary_and_gradients_match_autograd():
    r = torch.rand(50, 4) * 1.98 - 0.99
    phi, _ = pacf_to_ar(r)
    from BayesianDLL.TimeSeries._lyapunov import _companion
    assert bool((torch.linalg.eigvals(_companion(phi)).abs().amax(-1) < 1.0 - 1e-9).all())
    r1 = r[0].clone().requires_grad_(True)
    out = pacf_to_ar(r1)[0]
    w = torch.randn(4)
    (out * w).sum().backward()
    torch.testing.assert_close(pacf_to_ar_vjp(w, r[0], pacf_to_ar(r[0])[1]), r1.grad)


def _sarimax_model():
    g = torch.Generator().manual_seed(1)
    n = 25
    x = torch.randn(n, generator=g).cumsum(0) * 0.2
    X = torch.randn(n, 2, generator=g)
    with Model() as model:
        r = RandomParameter("r", Uniform(-1, 1), shape=2)
        q = RandomParameter("q", Uniform(-1, 1), shape=1)
        phi = StationaryAR("phi", r)
        theta = InvertibleMA("theta", q)
        sigma = RandomParameter("sigma", HalfNormal(1.0))
        alpha = RandomParameter("alpha", Normal(0.0, 2.0))
        beta = RandomParameter("beta", Normal(0.0, 2.0), shape=2)
        drift = RandomParameter("drift", Normal(0.0, 1.0))
        obs_sd = RandomParameter("obs_sd", HalfNormal(1.0))
        X_node = Data("X", X)
        mu = alpha + X_node @ beta
        ObservedParameter(
            "x",
            SARIMA(ar=phi, ma=theta, d=1, scale=sigma, mean=mu, drift=drift, obs_scale=obs_sd, init_var=25.0),
            x,
        )
    return model


def test_batched_sarimax_model_equals_chain_by_chain():
    model = _sarimax_model()
    values = {k: 0.4 * v for k, v in random_values(model, 3, torch.Generator().manual_seed(3)).items()}
    names = list(model.params)
    lp, g = chain_by_chain(model, values, names)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with model.batched(3, values=values):
            assert model._batch_mode == "tensor", model.batch_fallback_reason
            lpb = model.model_log_prob()
            gb = model.joint_grad_log_prob(names)
    torch.testing.assert_close(lpb, lp, rtol=1e-10, atol=1e-10)
    for n in names:
        torch.testing.assert_close(gb[n], g[n], rtol=1e-8, atol=1e-9)


def test_sarima_sampling_moments_and_forecast():
    d = SARIMA(ar=t([0.6]), ma=t([0.3]), scale=1.0, mean=0.5, n_steps=5)
    s = d.sample(10000)
    np.testing.assert_allclose(np.cov(s.numpy().T), ref_cov([1, -0.6], [1, 0.3], 1.0, 5), atol=0.14)
    torch.testing.assert_close(d.mean(), torch.full((5,), 0.5))
    torch.testing.assert_close(d.variance(), torch.tensor(np.diag(ref_cov([1, -0.6], [1, 0.3], 1.0, 5))))

    # Forecast of AR(1) with scalar mean
    ar = SARIMA(ar=t([0.6]), scale=1.0, mean=0.5)
    x = torch.randn(10, generator=torch.Generator().manual_seed(5))
    f = ar.forecast(x, 3, n_samples=15000)
    for h in (1, 2, 3):
        assert float(f[:, h - 1].mean()) == pytest.approx(0.5 + 0.6 ** h * (float(x[-1]) - 0.5), abs=0.05)
        assert float(f[:, h - 1].var()) == pytest.approx((1 - 0.6 ** (2 * h)) / (1 - 0.36), rel=0.08)

    # Random walk with drift: SARIMA(d=1, scale=0.5, drift=0.2)
    rw = SARIMA(d=1, scale=0.5, drift=0.2, init_var=1e4)
    f_rw = rw.forecast(x, 4, n_samples=12000)
    assert float(f_rw[:, 3].mean()) == pytest.approx(float(x[-1]) + 0.8, abs=0.05)
    assert float(f_rw[:, 3].var()) == pytest.approx(4 * 0.25, rel=0.08)

    # Filter, smooth, sample_states
    fl = ar.filter(x)
    sm = ar.smooth(x)
    st = ar.sample_states(x, n_samples=4)
    assert fl["predicted_mean"].shape == (11, 1)
    assert sm["smoothed_mean"].shape == (10, 1)
    assert st.shape == (4, 10, 1)


def test_nuts_recovers_sarima11():
    truth = SARIMA(ar=t([0.6]), ma=t([0.3]), scale=1.0, n_steps=30).sample(1)[0]
    with Model() as model:
        r = RandomParameter("r", Uniform(-1, 1), shape=1)
        q = RandomParameter("q", Uniform(-1, 1), shape=1)
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        ObservedParameter("x", SARIMA(ar=StationaryAR("phi", r), ma=InvertibleMA("theta", q), scale=sigma), truth)
    from BayesianDLL.Samplers import sample
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sample(40, 40, n_chains=2, max_depth=5, model=model, progress_bar=False, seed=2, chain_method="vectorized")
    assert abs(float(res["sigma"].mean()) - 1.0) < 4.0 * float(res["sigma"].std()) + 0.1


# ---------------------------------------------------------------------------
# SARIMAFilter deterministic block tests
# ---------------------------------------------------------------------------
def _manual_sarima_filter(eps, ar=None, ma=None, d=0, seasonal_ar=None, seasonal_ma=None, D=0, period=None,
                          scale=1.0, drift=0.0, init=None):
    """Reference pure-Python implementation of SARIMAFilter."""
    eps = np.asarray(eps, dtype=np.float64)
    T = len(eps)
    s = 1 if period is None else period
    ar_p = [1.0] if ar is None else [1.0, *(-np.asarray(ar, dtype=np.float64).reshape(-1))]
    sar_p = [1.0]
    if seasonal_ar is not None:
        sar_arr = np.asarray(seasonal_ar, dtype=np.float64).reshape(-1)
        sar_p = [1.0] + [0.0] * (s * len(sar_arr))
        for j, val in enumerate(sar_arr, start=1):
            sar_p[j * s] = -val
    full_ar = np.convolve(ar_p, sar_p)

    ma_p = [1.0] if ma is None else [1.0, *np.asarray(ma, dtype=np.float64).reshape(-1)]
    sma_p = [1.0]
    if seasonal_ma is not None:
        sma_arr = np.asarray(seasonal_ma, dtype=np.float64).reshape(-1)
        sma_p = [1.0] + [0.0] * (s * len(sma_arr))
        for j, val in enumerate(sma_arr, start=1):
            sma_p[j * s] = val
    full_ma = np.convolve(ma_p, sma_p)

    u = lfilter(full_ma, full_ar, float(scale) * eps)
    diff_c = _difference_coefficients(d, D, s)
    k = len(diff_c) - 1
    if k == 0:
        return u
    b = [-a for a in diff_c[1:]]
    if init is None:
        hist = [0.0] * k
    elif np.ndim(init) == 0:
        hist = [float(init)] * k
    else:
        hist = list(np.asarray(init, dtype=np.float64))
    z = list(hist)
    for tt in range(T):
        zt = float(drift) + u[tt] + sum(b[j] * z[-1 - j] for j in range(k))
        z.append(zt)
    return np.array(z[k:])


def test_sarima_filter_matches_reference_and_finite_differences():
    T = 16
    g = torch.Generator().manual_seed(10)
    eps_val = torch.randn(T, generator=g)
    w_cot = torch.randn(T, generator=g)

    with Model() as model:
        eps = RandomParameter("eps", StudentT(4.0, 0.0, 1.0), shape=T, initial_value=eps_val)
        phi = RandomParameter("phi", Uniform(-0.8, 0.8), shape=2, initial_value=t([0.5, -0.2]))
        theta = RandomParameter("theta", Uniform(-0.8, 0.8), shape=1, initial_value=t([0.35]))
        Phi = RandomParameter("Phi", Uniform(-0.8, 0.8), shape=1, initial_value=t([0.25]))
        Theta = RandomParameter("Theta", Uniform(-0.8, 0.8), shape=1, initial_value=t([-0.3]))
        sigma = RandomParameter("sigma", HalfNormal(2.0), initial_value=t([1.2]))
        drift = RandomParameter("drift", Normal(0.0, 1.0), initial_value=t([0.15]))
        init = RandomParameter("init", Normal(0.0, 5.0), shape=5, initial_value=t([0.5, -0.2, 0.3, 0.1, -0.4]))
        u = SARIMA(
            ar=phi, ma=theta, d=1, seasonal_ar=Phi, seasonal_ma=Theta, D=1, period=4,
            scale=sigma, drift=drift,
        ).latent("u", eps, init=init)

    u_out = u.constrained_value
    assert u_out.shape == (T,)
    ref = _manual_sarima_filter(
        eps_val.numpy(), ar=[0.5, -0.2], ma=[0.35], d=1, seasonal_ar=[0.25], seasonal_ma=[-0.3],
        D=1, period=4, scale=1.2, drift=0.15, init=[0.5, -0.2, 0.3, 0.1, -0.4],
    )
    torch.testing.assert_close(u_out, torch.tensor(ref, dtype=u_out.dtype), rtol=1e-11, atol=1e-11)

    # Verify VJP against central finite differences for every input node
    vjp = u.vjp(w_cot)
    for node_name in ("eps", "phi", "theta", "Phi", "Theta", "sigma", "drift", "init"):
        p_node = model.params[node_name]
        orig_u = p_node.unconstrained_value.clone()
        orig_c = p_node.constrained_value.clone()
        fd = torch.zeros_like(orig_c)
        for i in range(orig_c.numel()):
            for sign in (1.0, -1.0):
                val = orig_c.clone().reshape(-1)
                val[i] += sign * 1e-6
                p_node.set_unconstrained_value(p_node.distribution.transform.forward(val.reshape(orig_c.shape)))
                out_i = u.constrained_value
                fd.reshape(-1)[i] += sign * float((out_i * w_cot).sum()) / 2e-6
        p_node.set_unconstrained_value(orig_u)
        torch.testing.assert_close(vjp[node_name], fd, rtol=1e-5, atol=1e-6, msg=lambda m, nm=node_name: f"{nm}: {m}")


def test_sarima_filter_scalar_init_and_batched_student_t_model():
    T = 20
    g = torch.Generator().manual_seed(12)
    X = torch.randn(T, 2, generator=g)
    y = torch.randn(T, generator=g).cumsum(0) * 0.3

    with Model() as model:
        r = RandomParameter("r", Uniform(-1, 1), shape=1)
        q = RandomParameter("q", Uniform(-1, 1), shape=1)
        phi = StationaryAR("phi", r)
        theta = InvertibleMA("theta", q)
        sigma = RandomParameter("sigma", HalfNormal(1.0))
        z0 = RandomParameter("z0", Normal(0.0, 2.0))
        drift = RandomParameter("drift", Normal(0.0, 1.0))
        alpha = RandomParameter("alpha", Normal(0.0, 2.0))
        beta = RandomParameter("beta", Normal(0.0, 2.0), shape=2)
        obs_sd = RandomParameter("obs_sd", HalfNormal(1.0))
        eps = RandomParameter("eps", StudentT(4.0, 0.0, 1.0), shape=T)
        u = SARIMA(ar=phi, ma=theta, d=1, scale=sigma, drift=drift).latent("u", eps, init=z0)
        X_node = Data("X", X)
        ObservedParameter("y", Normal(alpha + X_node @ beta + u, obs_sd), y)

    assert u.constrained_value.shape == (T,)
    n_chains = 3
    values = {k: 0.35 * v for k, v in random_values(model, n_chains, torch.Generator().manual_seed(13)).items()}
    names = list(model.params)
    expected_lp, expected_grads = chain_by_chain(model, values, names)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with model.batched(n_chains, values=values):
            assert model._batch_mode == "tensor", model.batch_fallback_reason
            lp = model.model_log_prob()
            grads = model.joint_grad_log_prob(names)
    torch.testing.assert_close(lp, expected_lp, rtol=1e-10, atol=1e-10)
    for nm in names:
        torch.testing.assert_close(grads[nm], expected_grads[nm], rtol=1e-8, atol=1e-9)

    # Validation checks
    with Model():
        e = RandomParameter("e", Normal(0.0, 1.0), shape=6)
        with pytest.raises(ValueError, match="init"):
            SARIMA(scale=1.0).latent("bad1", e, init=0.1)
        with pytest.raises(ValueError, match="obs_scale"):
            SARIMA(scale=1.0, obs_scale=0.5).latent("bad2", e)
