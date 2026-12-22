"""Tests for composable TimeSeries models and all structural / AR / ARMA / WhiteNoise / Constant components."""

import math
import warnings

import pytest
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import StationaryAR
from BayesianDLL.Distributions import HalfNormal, Normal, Uniform
from BayesianDLL.TimeSeries import (
    AR,
    ARMA,
    Component,
    Constant,
    Cycle,
    Exogenous,
    Integrated,
    Level,
    Seasonal,
    StateSpace,
    SumComponent,
    TimeSeries,
    Trend,
    WhiteNoise,
)
from test_vectorized import chain_by_chain, random_values

t = torch.tensor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _fd_check_distribution(make_dist, params, y, rtol=1e-5, atol=1e-6, eps=1e-6):
    """Verify hand-derived log_pdf_param_grads and log_pdf_grad against central finite differences."""
    dist = make_dist(params)
    grads = dist.log_pdf_param_grads(y)
    for key, base in params.items():
        base = base.clone()
        fd = torch.zeros_like(base)
        for i in range(base.numel()):
            for sign in (1.0, -1.0):
                p2 = dict(params)
                v = base.clone().reshape(-1)
                v[i] += sign * eps
                p2[key] = v.reshape(base.shape)
                fd.reshape(-1)[i] += sign * float(make_dist(p2).log_pdf(y).sum()) / (2.0 * eps)
        g = grads[key]
        if base.ndim == 0:
            g = g.sum()
        else:
            while g.ndim > base.ndim:
                g = g.sum(0)
        torch.testing.assert_close(g, fd, rtol=rtol, atol=atol, msg=lambda m, k=key: f"param {k}: {m}")

    gy = dist.log_pdf_grad(y)
    assert gy.shape == y.shape
    fd_y = torch.zeros_like(y)
    for i in range(y.numel()):
        if math.isnan(float(y.reshape(-1)[i])):
            continue
        for sign in (1.0, -1.0):
            v = y.clone().reshape(-1)
            v[i] += sign * eps
            fd_y.reshape(-1)[i] += sign * float(dist.log_pdf(v.reshape(y.shape)).sum()) / (2.0 * eps)
    torch.testing.assert_close(gy, fd_y, rtol=rtol, atol=atol, msg=lambda m: f"y grad: {m}")


# ---------------------------------------------------------------------------
# Exact equivalence with hand-built StateSpace
# ---------------------------------------------------------------------------
def test_smooth_trend_exact_equivalence_with_statespace():
    g = torch.Generator().manual_seed(0)
    y = torch.randn(25, generator=g)
    y[8:12] = math.nan
    slope_sd = t(0.08)
    obs_sd = t(0.55)
    init_cov = 25.0 * torch.eye(2)

    ts = TimeSeries(Trend(slope_scale=slope_sd, init_cov=init_cov) + WhiteNoise(obs_sd))
    ss = StateSpace(
        transition=t([[1.0, 1.0], [0.0, 1.0]]),
        design=t([[1.0, 0.0]]),
        state_cov=(slope_sd ** 2).reshape(1, 1),
        observation_cov=(obs_sd ** 2).reshape(1, 1),
        selection=t([[0.0], [1.0]]),
        init_cov=init_cov,
    )

    torch.testing.assert_close(ts.log_pdf(y), ss.log_pdf(y.unsqueeze(-1)), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ts.log_pdf(y.unsqueeze(-1)), ss.log_pdf(y.unsqueeze(-1)), rtol=1e-12, atol=1e-12)

    ss_compiled = ts.to_state_space()
    torch.testing.assert_close(ss_compiled.log_pdf(y.unsqueeze(-1)), ss.log_pdf(y.unsqueeze(-1)), rtol=1e-12, atol=1e-12)

    f_ts, f_ss = ts.filter(y), ss.filter(y.unsqueeze(-1))
    for k in f_ss:
        torch.testing.assert_close(f_ts[k], f_ss[k], rtol=1e-12, atol=1e-12)

    sm_ts, sm_ss = ts.smooth(y), ss.smooth(y.unsqueeze(-1))
    for k in sm_ss:
        torch.testing.assert_close(sm_ts[k], sm_ss[k], rtol=1e-12, atol=1e-12)

    torch.manual_seed(42)
    s_ts = ts.sample_states(y, n_samples=5)
    torch.manual_seed(42)
    s_ss = ss.sample_states(y.unsqueeze(-1), n_samples=5)
    torch.testing.assert_close(s_ts, s_ss, rtol=1e-12, atol=1e-12)

    torch.manual_seed(77)
    fc_ts = ts.forecast(y, steps=8, n_samples=4)
    torch.manual_seed(77)
    fc_ss = ss.forecast(y.unsqueeze(-1), steps=8, n_samples=4)
    assert fc_ts.shape == (4, 8)
    torch.testing.assert_close(fc_ts, fc_ss[..., 0], rtol=1e-12, atol=1e-12)

    torch.manual_seed(77)
    fc_ts_2d = ts.forecast(y.unsqueeze(-1), steps=8, n_samples=4)
    assert fc_ts_2d.shape == (4, 8, 1)
    torch.testing.assert_close(fc_ts_2d, fc_ss, rtol=1e-12, atol=1e-12)


def test_local_level_plus_dummy_seasonal_plus_exog_and_multiple_whitenoise():
    g = torch.Generator().manual_seed(1)
    T_len = 20
    y = torch.randn(T_len, generator=g)
    X = torch.randn(T_len, 2, generator=g)
    beta = t([0.7, -0.4])

    comp = (
        Level(scale=0.3, init_mean=1.2, init_var=10.0)
        + Seasonal(4, scale=0.2, method="dummy", init_var=5.0)
        + Exogenous(X, beta)
        + WhiteNoise(0.3)
        + WhiteNoise(0.4)  # 0.3^2 + 0.4^2 = 0.5^2 = 0.25
    )
    assert isinstance(comp, SumComponent) and len(comp) == 5
    ts = TimeSeries(comp)

    Tm = t([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, -1.0, -1.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ])
    Z = t([[1.0, 1.0, 0.0, 0.0]])
    R = t([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    Q = t([[0.09, 0.0], [0.0, 0.04]])
    H = t([[0.25]])
    a1 = t([1.2, 0.0, 0.0, 0.0])
    P1 = torch.diag(t([10.0, 5.0, 5.0, 5.0]))
    d = (X @ beta).unsqueeze(-1)
    ss = StateSpace(Tm, Z, Q, observation_cov=H, selection=R, init_mean=a1, init_cov=P1, observation_offset=d)

    torch.testing.assert_close(ts.log_pdf(y), ss.log_pdf(y.unsqueeze(-1)), rtol=1e-12, atol=1e-12)
    sm_ts, sm_ss = ts.smooth(y), ss.smooth(y.unsqueeze(-1))
    torch.testing.assert_close(sm_ts["smoothed_mean"], sm_ss["smoothed_mean"], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sm_ts["smoothed_cov"], sm_ss["smoothed_cov"], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Finite-difference gradient checks for every component & combination
# ---------------------------------------------------------------------------
def test_gradients_level():
    y = torch.randn(14, generator=torch.Generator().manual_seed(10))
    y[5] = math.nan
    params = {
        "level.scale": t(0.4),
        "level.init_mean": t(-0.7),
        "level.init_var": t(12.0),
        "noise.scale": t(0.6),
    }
    make = lambda p: TimeSeries(
        Level(p["level.scale"], init_mean=p["level.init_mean"], init_var=p["level.init_var"])
        + WhiteNoise(p["noise.scale"])
    )
    _fd_check_distribution(make, params, y)


@pytest.mark.parametrize("with_level_scale", [False, True])
def test_gradients_trend(with_level_scale):
    y = torch.randn(15, generator=torch.Generator().manual_seed(11))
    y[4] = math.nan
    params = {
        "trend.slope_scale": t(0.15),
        "trend.damping": t(0.85),
        "trend.init_mean": t([0.3, -0.2]),
        "trend.init_cov": t([[4.0, 0.3], [0.3, 2.0]]),
        "noise.scale": t(0.5),
    }
    if with_level_scale:
        params["trend.level_scale"] = t(0.25)
    make = lambda p: TimeSeries(
        Trend(
            slope_scale=p["trend.slope_scale"],
            level_scale=p.get("trend.level_scale"),
            damping=p["trend.damping"],
            init_mean=p["trend.init_mean"],
            init_cov=p["trend.init_cov"],
        )
        + WhiteNoise(p["noise.scale"])
    )
    _fd_check_distribution(make, params, y)


@pytest.mark.parametrize("method,period,harmonics,stochastic", [
    ("dummy", 4, None, False),
    ("dummy", 4, None, True),
    ("trigonometric", 6, 2, True),
    ("trigonometric", 6, 3, True),
    ("trigonometric", 5, None, False),
])
def test_gradients_seasonal(method, period, harmonics, stochastic):
    y = torch.randn(18, generator=torch.Generator().manual_seed(12))
    y[7] = math.nan
    params = {"seasonal.init_var": t(8.0), "noise.scale": t(0.45)}
    if stochastic:
        params["seasonal.scale"] = t(0.2)
    make = lambda p: TimeSeries(
        Seasonal(period, scale=p.get("seasonal.scale"), method=method, harmonics=harmonics, init_var=p["seasonal.init_var"])
        + WhiteNoise(p["noise.scale"])
    )
    _fd_check_distribution(make, params, y)


@pytest.mark.parametrize("stationary", [True, False])
def test_gradients_cycle(stationary):
    y = torch.randn(16, generator=torch.Generator().manual_seed(13))
    y[6] = math.nan
    params = {
        "cycle.period": t(7.5),
        "cycle.damping": t(0.82),
        "cycle.scale": t(0.35),
        "noise.scale": t(0.4),
    }
    if not stationary:
        params["cycle.init_var"] = t(3.0)
    make = lambda p: TimeSeries(
        Cycle(p["cycle.period"], p["cycle.damping"], p["cycle.scale"], init_var=p.get("cycle.init_var"))
        + WhiteNoise(p["noise.scale"])
    )
    _fd_check_distribution(make, params, y)


@pytest.mark.parametrize("order,init", [(1, "stationary"), (2, "stationary"), (2, "normal")])
def test_gradients_ar_component(order, init):
    y = torch.randn(16, generator=torch.Generator().manual_seed(14))
    y[3] = math.nan
    phi = t([0.6]) if order == 1 else t([0.5, -0.25])
    params = {
        "ar.phi": phi,
        "ar.scale": t(0.4),
        "noise.scale": t(0.3),
    }
    if init == "normal":
        params["ar.init_cov"] = t([[1.5, 0.2], [0.2, 1.5]])
    make = lambda p: TimeSeries(
        AR(p["ar.phi"], p["ar.scale"], init=init, init_cov=p.get("ar.init_cov"))
        + WhiteNoise(p["noise.scale"])
    )
    _fd_check_distribution(make, params, y)


def test_gradients_composite_all_components_and_exogenous():
    g = torch.Generator().manual_seed(15)
    N = 18
    y = torch.randn(N, generator=g)
    y[5] = math.nan
    y[11] = math.nan
    X2 = torch.randn(N, 2, generator=g)
    x1 = torch.randn(N, generator=g)

    params = {
        "trend.slope_scale": t(0.1),
        "trend.level_scale": t(0.2),
        "trend.damping": t(0.9),
        "seas.scale": t(0.15),
        "cyc.period": t(6.0),
        "cyc.damping": t(0.8),
        "cyc.scale": t(0.25),
        "ar.phi": t([0.5, -0.2]),
        "ar.scale": t(0.3),
        "arma.ar": t([0.35]),
        "arma.ma": t([0.2]),
        "arma.scale": t(0.25),
        "reg2.coefs": t([0.8, -0.5]),
        "reg2.features": X2,
        "reg1.coefs": t(0.4),
        "reg1.features": x1,
        "const.value": t(1.2),
        "noise.scale": t(0.5),
    }

    def make(p):
        comp = (
            Trend(p["trend.slope_scale"], level_scale=p["trend.level_scale"], damping=p["trend.damping"], name="trend")
            + Seasonal(4, scale=p["seas.scale"], method="trigonometric", name="seas")
            + Cycle(p["cyc.period"], p["cyc.damping"], p["cyc.scale"], name="cyc")
            + AR(p["ar.phi"], p["ar.scale"], name="ar")
            + ARMA(ar=p["arma.ar"], ma=p["arma.ma"], scale=p["arma.scale"], name="arma")
            + Exogenous(p["reg2.features"], p["reg2.coefs"], name="reg2")
            + Exogenous(p["reg1.features"], p["reg1.coefs"], name="reg1")
            + Constant(p["const.value"], name="const")
            + WhiteNoise(p["noise.scale"], name="noise")
        )
        return TimeSeries(comp)

    _fd_check_distribution(make, params, y)


# ---------------------------------------------------------------------------
# Stability / invalid parameter checks
# ---------------------------------------------------------------------------
def test_unstable_stationary_components_return_minus_inf():
    y = torch.randn(12)
    ts_ar = TimeSeries(Trend(0.1) + AR(t([1.2]), 0.5) + WhiteNoise(0.5))
    assert float(ts_ar.log_pdf(y)) == -math.inf
    assert all(torch.all(g == 0) for g in ts_ar.log_pdf_param_grads(y).values())

    ts_cyc = TimeSeries(Cycle(period=8.0, damping=1.05, scale=0.3) + WhiteNoise(0.5))
    assert float(ts_cyc.log_pdf(y)) == -math.inf
    assert all(torch.all(g == 0) for g in ts_cyc.log_pdf_param_grads(y).values())
    with pytest.raises(ValueError):
        ts_cyc.sample_states(y, n_samples=2)

    ts_cyc_init = TimeSeries(Cycle(period=8.0, damping=1.05, scale=0.3, init_var=1.0) + WhiteNoise(0.5))
    assert math.isfinite(float(ts_cyc_init.log_pdf(y)))


# ---------------------------------------------------------------------------
# Decomposition, sampling, forecasting, duplicate names
# ---------------------------------------------------------------------------
def test_decompose_sum_equals_total_signal_and_handles_missing_data():
    g = torch.Generator().manual_seed(20)
    N = 24
    X = torch.randn(N, 2, generator=g)
    beta = t([1.2, -0.8])
    ts = TimeSeries(
        [
            Trend(slope_scale=0.05, level_scale=0.1, name="trend"),
            Seasonal(4, scale=0.1, method="trigonometric", name="seasonal"),
            Cycle(period=10.0, damping=0.85, scale=0.2, name="cycle"),
            Exogenous(X, beta, name="reg"),
            Constant(2.0, name="mean"),
            WhiteNoise(0.4),
        ],
        n_steps=N,
    )
    y = ts.sample(1)[0]
    assert y.shape == (N,)
    y_miss = y.clone()
    y_miss[10:14] = math.nan

    sm = ts.smooth(y_miss)
    s = ts._assemble(n_steps=N)
    Z = s["Z"]
    d = s["d"]

    for method, state_key in (("smooth", "smoothed_mean"), ("filter", "filtered_mean")):
        dec = ts.decompose(y_miss, method=method)
        assert set(dec.keys()) == {"trend", "seasonal", "cycle", "reg", "mean"}
        total = sum(dec[k]["mean"] for k in dec)
        expected = (sm[state_key] @ Z[0]) + d
        torch.testing.assert_close(total, expected, rtol=1e-11, atol=1e-11)
        for k in ("trend", "seasonal", "cycle"):
            assert (dec[k]["variance"] >= 0).all()
            torch.testing.assert_close(dec[k]["std"], dec[k]["variance"].sqrt())
        torch.testing.assert_close(dec["reg"]["mean"], X @ beta)
        torch.testing.assert_close(dec["mean"]["mean"], torch.full((N,), 2.0))
        torch.testing.assert_close(dec["reg"]["variance"], torch.zeros(N))

    torch.manual_seed(99)
    dec_s = ts.decompose(y_miss, method="sample", n_samples=6)
    torch.manual_seed(99)
    state_draws = ts.sample_states(y_miss, n_samples=6)
    total_s = sum(dec_s.values())
    expected_s = (state_draws @ Z[0]) + d
    assert total_s.shape == (6, N)
    torch.testing.assert_close(total_s, expected_s, rtol=1e-11, atol=1e-11)


def test_duplicate_component_names_and_forecast_with_exogenous():
    g = torch.Generator().manual_seed(21)
    N, H = 20, 6
    x1 = torch.randn(N, generator=g)
    x2 = torch.randn(N, 2, generator=g)
    ts = TimeSeries(
        Cycle(6.0, 0.8, 0.2)
        + Cycle(14.0, 0.9, 0.15)
        + Exogenous(x1, 0.5)
        + Exogenous(x2, t([1.0, -0.5]))
        + WhiteNoise(0.3)
    )
    assert ts.component_names == ("cycle", "cycle_2", "exogenous", "exogenous_2", "noise")
    y = torch.randn(N, generator=g)
    dec = ts.decompose(y)
    assert set(dec.keys()) == {"cycle", "cycle_2", "exogenous", "exogenous_2"}

    with pytest.raises(ValueError, match="future_features"):
        ts.forecast(y, H)
    fc = ts.forecast(y, H, n_samples=5, future_features={"exogenous": torch.randn(H), "exogenous_2": torch.randn(H, 2)})
    assert fc.shape == (5, H) and torch.isfinite(fc).all()


# ---------------------------------------------------------------------------
# Vectorized batching and Model DAG / NUTS integration
# ---------------------------------------------------------------------------
def _composite_model():
    g = torch.Generator().manual_seed(30)
    N = 28
    t_idx = torch.arange(N, dtype=torch.float64)
    X = torch.stack([torch.sin(t_idx / 4.0), torch.cos(t_idx / 5.0)], dim=-1)
    y = 0.08 * t_idx + 0.6 * torch.sin(2 * math.pi * t_idx / 4.0) + X @ t([0.9, -0.5]) + 0.3 * torch.randn(N, generator=g)
    y[10:13] = math.nan
    with Model() as model:
        slope_sd = RandomParameter("slope_sd", HalfNormal(0.5))
        seas_sd = RandomParameter("seas_sd", HalfNormal(0.5))
        ar_r = RandomParameter("ar_r", Uniform(-0.9, 0.9), shape=1)
        ar_phi = StationaryAR("ar_phi", ar_r)
        ar_sd = RandomParameter("ar_sd", HalfNormal(0.5))
        beta = RandomParameter("beta", Normal(0.0, 2.0), shape=2)
        obs_sd = RandomParameter("obs_sd", HalfNormal(1.0))
        X_data = Data("X", X)
        ts = TimeSeries(
            Trend(slope_scale=slope_sd)
            + Seasonal(4, scale=seas_sd, method="trigonometric")
            + AR(ar_phi, ar_sd)
            + Exogenous(X_data, beta)
            + WhiteNoise(obs_sd)
        )
        ObservedParameter("y", ts, y)
    return model


def test_model_dag_edges_and_vectorized_batching():
    model = _composite_model()
    parents = set(model.graph.predecessors("y"))
    assert {"slope_sd", "seas_sd", "ar_phi", "ar_sd", "beta", "obs_sd", "X"}.issubset(parents)

    n_chains = 3
    values = {k: 0.4 * v for k, v in random_values(model, n_chains, torch.Generator().manual_seed(31)).items()}
    names = list(model.params)
    expected_lp, expected_grads = chain_by_chain(model, values, names)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with model.batched(n_chains, values=values):
            assert model._batch_mode == "tensor", model.batch_fallback_reason
            lp = model.model_log_prob()
            grads = model.joint_grad_log_prob(names)

    torch.testing.assert_close(lp, expected_lp, rtol=1e-10, atol=1e-10)
    for name in names:
        torch.testing.assert_close(grads[name], expected_grads[name], rtol=1e-8, atol=1e-9)


def test_nuts_recovers_structural_trend_seasonal_exogenous():
    g = torch.Generator().manual_seed(40)
    N = 48
    t_idx = torch.arange(N, dtype=torch.float64)
    trend_true = 0.1 * t_idx
    seas_true = 1.2 * torch.sin(2.0 * math.pi * t_idx / 4.0)
    x_reg = torch.randn(N, generator=g)
    beta_true = 1.5
    obs_sd_true = 0.4
    y = trend_true + seas_true + beta_true * x_reg + obs_sd_true * torch.randn(N, generator=g)
    y[20:24] = math.nan

    with Model() as model:
        slope_sd = RandomParameter("slope_sd", HalfNormal(0.3))
        beta = RandomParameter("beta", Normal(0.0, 3.0))
        obs_sd = RandomParameter("obs_sd", HalfNormal(1.5))
        ts = TimeSeries(
            Trend(slope_scale=slope_sd, init_cov=25.0 * torch.eye(2))
            + Seasonal(4, method="trigonometric")
            + Exogenous(x_reg, beta)
            + WhiteNoise(obs_sd)
        )
        ObservedParameter("y", ts, y)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trace = model.sample(50, 60, n_chains=2, max_depth=6, seed=2, chain_method="vectorized", progress_bar=False)

    beta_draws = trace["beta"].reshape(-1)
    obs_draws = trace["obs_sd"].reshape(-1)
    assert abs(float(beta_draws.mean()) - beta_true) < 3.5 * float(beta_draws.std()) + 0.1
    assert abs(float(obs_draws.mean()) - obs_sd_true) < 3.5 * float(obs_draws.std()) + 0.1

    keep = torch.linspace(0, len(obs_draws) - 1, 20).long()
    post = TimeSeries(
        Trend(slope_scale=trace["slope_sd"].reshape(-1)[keep], init_cov=25.0 * torch.eye(2))
        + Seasonal(4, method="trigonometric")
        + Exogenous(x_reg, beta_draws[keep])
        + WhiteNoise(obs_draws[keep])
    )
    dec = post.decompose(y)
    assert dec["trend"]["mean"].shape == (20, N)
    assert dec["seasonal"]["mean"].shape == (20, N)
    assert dec["exogenous"]["mean"].shape == (20, N)
    fc = post.forecast(y, steps=6, n_samples=1, future_features=torch.randn(6, generator=g))
    assert fc.shape == (1, 20, 6) and torch.isfinite(fc).all()
