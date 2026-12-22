"""ARMA, ARIMA, SARIMA, and Integrated+Exogenous tests on unified TimeSeries."""

import warnings

import numpy as np
import pytest
import torch
from scipy.linalg import toeplitz
from scipy.signal import lfilter
from scipy.stats import multivariate_normal as mvn

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import InvertibleMA, StationaryAR
from BayesianDLL.Deterministic._constraints import pacf_to_ar, pacf_to_ar_vjp
from BayesianDLL.Distributions import HalfNormal, Normal, Uniform
from BayesianDLL.TimeSeries import AR, ARMA, Constant, Exogenous, Integrated, TimeSeries, Trend, WhiteNoise
from BayesianDLL.TimeSeries._timeseries import _difference_coefficients, _is_stationary
from test_vectorized import chain_by_chain, random_values

t = torch.tensor


def ref_cov(ar_poly, ma_poly, sigma, n):
    psi = lfilter(ma_poly, ar_poly, np.r_[1.0, np.zeros(4000)])
    g = np.array([sigma ** 2 * psi[: len(psi) - h] @ psi[h:] for h in range(n)])
    return toeplitz(g)


def ref_loglik(x, ar_poly, ma_poly, sigma, mean):
    return mvn(np.full(len(x), mean), ref_cov(ar_poly, ma_poly, sigma, len(x))).logpdf(np.asarray(x))


def test_arma_family_matches_dense_normal():
    n, sigma, mu = 14, 1.2, 0.3
    x = torch.randn(n)
    phi, th, Phi, Th = [0.5, -0.2], [0.4, 0.1], [0.3], [0.35]
    cases = [
        (TimeSeries(ARMA(ma=t(th), scale=sigma) + Constant(mu)), [1.0], [1, *th]),
        (TimeSeries(ARMA(ar=t(phi), ma=t(th), scale=sigma) + Constant(mu)), [1, *(-np.array(phi))], [1, *th]),
        (
            TimeSeries(
                ARMA(ar=t(phi), ma=t(th[:1]), scale=sigma, seasonal_ar=t(Phi), seasonal_ma=t(Th), period=4)
                + Constant(mu)
            ),
            np.convolve([1, -phi[0], -phi[1]], [1, 0, 0, 0, -Phi[0]]),
            np.convolve([1, th[0]], [1, 0, 0, 0, Th[0]]),
        ),
        (TimeSeries(ARMA(scale=sigma) + Constant(mu)), [1.0], [1.0]),
        (TimeSeries(WhiteNoise(sigma) + Constant(mu)), [1.0], [1.0]),
        # Scalar AR/MA arguments
        (TimeSeries(ARMA(ar=0.5, ma=0.4, scale=sigma) + Constant(mu)), [1.0, -0.5], [1.0, 0.4]),
    ]
    for d, ar_poly, ma_poly in cases:
        assert float(d.log_pdf(x)) == pytest.approx(ref_loglik(x.numpy(), ar_poly, ma_poly, sigma, mu), abs=1e-9)


def test_differencing_gives_the_likelihood_of_the_differenced_series():
    x = torch.randn(20).cumsum(0)
    d = TimeSeries(Integrated(ARMA(ar=t([0.4]), ma=t([0.3]), scale=1.1), d=1, drift=0.1))
    w = (x[1:] - x[:-1]).numpy()
    ref = ref_loglik(w, [1, -0.4], [1, 0.3], 1.1, 0.1)
    assert float(d.log_pdf(x)) == pytest.approx(ref, abs=1e-9)

    s = TimeSeries(Integrated(ARMA(ar=t([0.4]), scale=1.1), d=1, D=1, period=4))
    c = _difference_coefficients(1, 1, 4)
    w = np.array([sum(c[k] * x[i - k].item() for k in range(len(c))) for i in range(5, 20)])
    assert float(s.log_pdf(x)) == pytest.approx(ref_loglik(w, [1, -0.4], [1.0], 1.1, 0.0), abs=1e-9)


def test_regression_with_arma_errors_undifferenced_and_integrated():
    n = 16
    X = torch.randn(n, 2)
    beta = t([0.7, -0.4])
    x = torch.randn(n)
    d = TimeSeries(ARMA(ar=t([0.5]), ma=t([0.2]), scale=0.9) + Constant(0.1) + Exogenous(X, beta))
    resid = x.numpy() - 0.1 - (X @ beta).numpy()
    ref = mvn(np.zeros(n), ref_cov([1, -0.5], [1, 0.2], 0.9, n)).logpdf(resid)
    assert float(d.log_pdf(x)) == pytest.approx(ref, abs=1e-9)

    # Inside Integrated: Exogenous features are differenced along with y
    d_int = TimeSeries(Integrated(ARMA(ar=t([0.5]), ma=t([0.2]), scale=0.9) + Exogenous(X, beta), d=1, drift=0.1))
    w = (x[1:] - x[:-1]).numpy()
    Xd = (X[1:] - X[:-1]).numpy()
    resid_d = w - 0.1 - Xd @ beta.numpy()
    ref_d = mvn(np.zeros(n - 1), ref_cov([1, -0.5], [1, 0.2], 0.9, n - 1)).logpdf(resid_d)
    assert float(d_int.log_pdf(x)) == pytest.approx(ref_d, abs=1e-9)


def EXOG():
    return torch.sin(torch.arange(18.0)).reshape(-1, 1) * torch.ones(1, 2) + torch.arange(2.0)


CASES = {
    "arma": lambda p: TimeSeries(ARMA(ar=p["ar"], ma=p["ma"], scale=p["sigma"]) + Constant(p["mu"])),
    "arima_drift": lambda p: TimeSeries(Integrated(ARMA(ar=p["ar"], ma=p["ma"], scale=p["sigma"]), d=1, drift=p["drift"])),
    "sarima": lambda p: TimeSeries(
        Integrated(
            ARMA(ar=p["ar"], ma=p["ma"], scale=p["sigma"], seasonal_ar=p["sar"], seasonal_ma=p["sma"], period=4),
            d=1,
            period=4,
            drift=p["drift"],
        )
    ),
    "sarimax": lambda p: TimeSeries(
        ARMA(ar=p["ar"], scale=p["sigma"]) + Constant(p["mu"]) + Exogenous(EXOG(), p["beta"])
    ),
    "integrated_exog": lambda p: TimeSeries(
        Integrated(
            ARMA(ar=p["ar"], ma=p["ma"], scale=p["sigma"]) + Exogenous(EXOG(), p["beta"]),
            d=1,
            drift=p["drift"],
        )
    ),
}

KEY_MAP = {
    "ar": "arma.ar",
    "ma": "arma.ma",
    "sigma": "arma.scale",
    "sar": "arma.seasonal_ar",
    "sma": "arma.seasonal_ma",
    "mu": "constant.value",
    "drift": "integrated.drift",
    "beta": "exogenous.coefs",
}


@pytest.mark.parametrize("case", list(CASES))
def test_gradients_match_finite_differences(case):
    n = 18
    x = torch.randn(n).cumsum(0) * 0.3 + torch.randn(n)
    params = {
        "ar": t([0.5, -0.2]),
        "ma": t([0.35]),
        "sigma": t(1.1),
        "mu": t(0.2),
        "drift": t(0.15),
        "sar": t([0.3]),
        "sma": t([0.25]),
        "beta": t([0.5, -0.3]),
    }
    d = CASES[case](params)
    grads = d.log_pdf_param_grads(x)
    for name in params:
        key = KEY_MAP[name]
        if key not in grads:
            continue
        base = params[name].clone()
        fd = torch.zeros_like(base)
        for i in range(base.numel()):
            for sign in (1, -1):
                q = dict(params)
                v = base.clone().reshape(-1)
                v[i] += sign * 1e-6
                q[name] = v.reshape(base.shape)
                fd.reshape(-1)[i] += sign * float(CASES[case](q).log_pdf(x)) / 2e-6
        actual = grads[key].reshape(-1).sum(0) if base.ndim == 0 else grads[key].reshape(base.shape)
        torch.testing.assert_close(actual, fd, rtol=1e-5, atol=1e-6)

    gx = d.log_pdf_grad(x)
    fd = torch.zeros(n)
    for i in range(n):
        for sign in (1, -1):
            v = x.clone()
            v[i] += sign * 1e-6
            fd[i] += sign * float(d.log_pdf(v)) / 2e-6
    torch.testing.assert_close(gx, fd, rtol=1e-5, atol=1e-6)


def test_non_stationary_arma_is_minus_infinity():
    assert float(TimeSeries(ARMA(ar=t([1.1]), scale=1.0)).log_pdf(torch.randn(8))) == -np.inf


def test_pacf_parameterisation_is_stationary_and_gradients_match_autograd():
    r = torch.rand(50, 4) * 1.98 - 0.99
    phi, _ = pacf_to_ar(r)
    assert bool(_is_stationary(phi).all())
    r1 = r[0].clone().requires_grad_(True)
    out = pacf_to_ar(r1)[0]
    w = torch.randn(4)
    (out * w).sum().backward()
    torch.testing.assert_close(pacf_to_ar_vjp(w, r[0], pacf_to_ar(r[0])[1]), r1.grad)


def _model():
    x = torch.randn(25, generator=torch.Generator().manual_seed(1)).cumsum(0) * 0.2
    with Model() as model:
        r = RandomParameter("r", Uniform(-1, 1), shape=2)
        q = RandomParameter("q", Uniform(-1, 1), shape=1)
        phi = StationaryAR("phi", r)
        theta = InvertibleMA("theta", q)
        sigma = RandomParameter("sigma", HalfNormal(1.0))
        ObservedParameter("x", TimeSeries(ARMA(ar=phi, ma=theta, scale=sigma)), x)
    return model


def test_batched_model_with_constraint_blocks_equals_chain_by_chain():
    model = _model()
    values = {k: 0.5 * v for k, v in random_values(model, 3, torch.Generator().manual_seed(3)).items()}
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


def test_sampling_forecast_and_integrated_decompose():
    d = TimeSeries(ARMA(ar=t([0.6]), ma=t([0.3]), scale=1.0) + Constant(0.5), n_steps=5)
    s = d.sample(10000)
    np.testing.assert_allclose(np.cov(s.numpy().T), ref_cov([1, -0.6], [1, 0.3], 1.0, 5), atol=0.14)

    # Forecast of AR(1) + Constant
    ar = TimeSeries(ARMA(ar=t([0.6]), scale=1.0) + Constant(0.5))
    x = torch.randn(10)
    f = ar.forecast(x, 3, n_samples=15000)
    for h in (1, 2, 3):
        assert float(f[:, h - 1].mean()) == pytest.approx(0.5 + 0.6 ** h * (float(x[-1]) - 0.5), abs=0.05)
        assert float(f[:, h - 1].var()) == pytest.approx((1 - 0.6 ** (2 * h)) / (1 - 0.36), rel=0.08)

    # Random walk with drift: Integrated(WhiteNoise) and Integrated(ARMA(scale=...))
    for rw in (
        TimeSeries(Integrated(WhiteNoise(0.5), d=1, drift=0.2)),
        TimeSeries(Integrated(ARMA(scale=0.5), d=1, drift=0.2)),
    ):
        f = rw.forecast(x, 4, n_samples=10000)
        assert float(f[:, 3].mean()) == pytest.approx(float(x[-1]) + 0.8, abs=0.04)
        assert float(f[:, 3].var()) == pytest.approx(4 * 0.25, rel=0.08)

    # Integrated decompose + to_state_space + forecast with Exogenous
    X = torch.randn(12, 2)
    X_fut = torch.randn(4, 2)
    beta = t([0.8, -0.3])
    y = torch.randn(12).cumsum(0)
    ts_int = TimeSeries(Integrated(ARMA(ar=t([0.4]), scale=0.6) + Exogenous(X, beta), d=1, drift=0.25))
    dec = ts_int.decompose(y)
    assert set(dec.keys()) == {"arma", "exogenous", "drift"}
    assert dec["arma"]["mean"].shape == (11,)
    torch.testing.assert_close(dec["drift"]["mean"], torch.full((11,), 0.25))
    ss = ts_int.to_state_space(y)
    assert float(ss.log_pdf((y[1:] - y[:-1]).unsqueeze(-1))) == pytest.approx(float(ts_int.log_pdf(y)), abs=1e-10)
    fc = ts_int.forecast(y, 4, n_samples=5, future_features=X_fut)
    assert fc.shape == (5, 4) and torch.isfinite(fc).all()


def test_nuts_recovers_arma11():
    truth = TimeSeries(ARMA(ar=t([0.6]), ma=t([0.3]), scale=1.0), n_steps=30).sample(1)[0]
    with Model() as model:
        r = RandomParameter("r", Uniform(-1, 1), shape=1)
        q = RandomParameter("q", Uniform(-1, 1), shape=1)
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        ObservedParameter("x", TimeSeries(ARMA(ar=StationaryAR("phi", r), ma=InvertibleMA("theta", q), scale=sigma)), truth)
    from BayesianDLL import sample
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sample(40, 40, n_chains=2, max_depth=5, model=model, progress_bar=False, seed=2, chain_method="vectorized")
    assert abs(float(res["sigma"].mean()) - 1.0) < 4.0 * float(res["sigma"].std()) + 0.1


def test_integrated_validation_and_constant_drift_rules():
    x = torch.randn(15).cumsum(0)

    # Constant is rejected inside Integrated
    with pytest.raises(ValueError, match="drift"):
        Integrated(ARMA(ar=t([0.3]), scale=1.0) + Constant(0.0), d=1)

    # Adding components outside Integrated is rejected
    with pytest.raises(ValueError, match="inside Integrated"):
        Integrated(ARMA(ar=t([0.3]), scale=1.0), d=1) + Trend(0.1)
    with pytest.raises(ValueError, match="inside Integrated"):
        Trend(0.1) + Integrated(ARMA(ar=t([0.3]), scale=1.0), d=1)
    with pytest.raises(ValueError, match="inside Integrated"):
        TimeSeries([Integrated(AR(0.3, 1.0), d=1), Trend(0.1)])

    # d=0, D=0 rejected; D>0 without period rejected; nested Integrated rejected
    with pytest.raises(ValueError, match="d >= 1 or D >= 1"):
        Integrated(ARMA(ar=t([0.3]), scale=1.0), d=0, D=0)
    with pytest.raises(ValueError, match="period >= 2"):
        Integrated(ARMA(ar=t([0.3]), scale=1.0), d=0, D=1)
    with pytest.raises(ValueError, match="nest Integrated"):
        Integrated(Integrated(AR(0.3, 1.0), d=1), d=1)

    # Integrated drift matches Constant on the differenced series
    a = TimeSeries(Integrated(ARMA(ar=t([0.3]), scale=1.0), d=1, drift=0.4)).log_pdf(x)
    w = x[1:] - x[:-1]
    assert float(a) == pytest.approx(float(TimeSeries(ARMA(ar=t([0.3]), scale=1.0) + Constant(0.4)).log_pdf(w)), abs=1e-9)

    # Simulated differenced series starts from zero
    s = TimeSeries(Integrated(WhiteNoise(0.1), d=1, drift=0.0), n_steps=5).sample(1)[0]
    assert s.shape == (5,)
    assert float(s[0]) == pytest.approx(0.0)
