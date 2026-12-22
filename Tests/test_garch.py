"""Tests for GARCH(p, q) distribution: exact likelihood, adjoint gradients, batching, sampling, NUTS."""

import math
import warnings

import numpy as np
import pytest
import torch
from scipy.stats import norm, t as student_t

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Distributions import Beta, Exponential, HalfNormal, Normal
from BayesianDLL.TimeSeries._garch import GARCH, _NumPyBackend, _TorchBackend, _garch_backward_loop, _garch_forward_loop
from test_vectorized import chain_by_chain, random_values

t = torch.tensor


# ---------------------------------------------------------------------------
# Reference pure-Python / SciPy GARCH(p, q) log-likelihood
# ---------------------------------------------------------------------------
def reference_garch(y, omega, alpha, beta, mu=0.0, dist="normal", df=None, init_var=None):
    y_np = np.asarray(y, dtype=np.float64)
    T = len(y_np)
    alpha_np = np.atleast_1d(np.asarray(alpha, dtype=np.float64))
    beta_np = np.atleast_1d(np.asarray(beta, dtype=np.float64))
    mu_np = np.broadcast_to(np.asarray(mu, dtype=np.float64), (T,))
    q, p = len(alpha_np), len(beta_np)
    eps = y_np - mu_np
    eps2 = eps ** 2

    if init_var is None:
        h_init = float(omega) / (1.0 - float(alpha_np.sum() + beta_np.sum()))
    else:
        h_init = float(init_var)

    h = np.empty(T, dtype=np.float64)
    for step in range(T):
        val = float(omega)
        for i in range(1, q + 1):
            val += alpha_np[i - 1] * (eps2[step - i] if step - i >= 0 else h_init)
        for j in range(1, p + 1):
            val += beta_np[j - 1] * (h[step - j] if step - j >= 0 else h_init)
        h[step] = val

    if dist == "normal":
        ll = float(norm.logpdf(y_np, loc=mu_np, scale=np.sqrt(h)).sum())
    else:
        scale = np.sqrt(h * (df - 2.0) / df)
        ll = float(student_t.logpdf(y_np, df=df, loc=mu_np, scale=scale).sum())
    return ll, h


def _fd_check_garch(make_dist, params, y, rtol=1e-5, atol=1e-6, eps=1e-6):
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
        while g.ndim > base.ndim:
            g = g.sum(0)
        torch.testing.assert_close(g, fd, rtol=rtol, atol=atol, msg=lambda m, k=key: f"param {k}: {m}")

    gy = dist.log_pdf_grad(y)
    assert gy.shape == y.shape
    fd_y = torch.zeros_like(y)
    for i in range(y.numel()):
        for sign in (1.0, -1.0):
            v = y.clone().reshape(-1)
            v[i] += sign * eps
            fd_y.reshape(-1)[i] += sign * float(dist.log_pdf(v.reshape(y.shape)).sum()) / (2.0 * eps)
    torch.testing.assert_close(gy, fd_y, rtol=rtol, atol=atol, msg=lambda m: f"y grad: {m}")


# ---------------------------------------------------------------------------
# Exact log_pdf and volatility checks
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dist,df", [("normal", None), ("student_t", 5.5)])
@pytest.mark.parametrize("order", [(1, 1), (2, 2), (2, 1)])
@pytest.mark.parametrize("explicit_init", [False, True])
def test_garch_log_pdf_and_volatility_match_reference(dist, df, order, explicit_init):
    p_ord, q_ord = order
    g = torch.Generator().manual_seed(100 + p_ord * 10 + q_ord)
    y = torch.randn(30, generator=g) * 0.8
    omega = 0.08
    alpha = 0.12 if q_ord == 1 else t([0.10, 0.06])
    beta = 0.78 if p_ord == 1 else t([0.55, 0.20])
    mu = 0.05
    init_var = 0.9 if explicit_init else None

    d = GARCH(omega, alpha, beta, mu=mu, dist=dist, df=df, init_var=init_var)
    ref_ll, ref_h = reference_garch(y, omega, alpha, beta, mu=mu, dist=dist, df=df, init_var=init_var)

    assert float(d.log_pdf(y)) == pytest.approx(ref_ll, abs=1e-10)
    vol = d.volatility(y)
    torch.testing.assert_close(vol["variance"], t(ref_h), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(vol["std"], t(np.sqrt(ref_h)), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(vol["standardized_residuals"], (y - mu) / vol["std"], rtol=1e-12, atol=1e-12)


def test_garch_time_varying_mu_matches_reference():
    g = torch.Generator().manual_seed(105)
    y = torch.randn(25, generator=g)
    mu = 0.3 * torch.randn(25, generator=g)
    d = GARCH(0.05, 0.1, 0.82, mu=mu, dist="student_t", df=6.0)
    ref_ll, ref_h = reference_garch(y, 0.05, 0.1, 0.82, mu=mu, dist="student_t", df=6.0)
    assert float(d.log_pdf(y)) == pytest.approx(ref_ll, abs=1e-10)
    torch.testing.assert_close(d.volatility(y)["variance"], t(ref_h), rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Finite-difference gradient checks (Normal & Student-t, GARCH(1,1) & (2,2), batched)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dist", ["normal", "student_t"])
@pytest.mark.parametrize("explicit_init", [False, True])
def test_garch11_gradients_match_finite_differences(dist, explicit_init):
    y = torch.randn(22, generator=torch.Generator().manual_seed(110))
    params = {"omega": t(0.08), "alpha": t(0.14), "beta": t(0.75), "mu": t(0.05)}
    if dist == "student_t":
        params["df"] = t(6.5)
    if explicit_init:
        params["init_var"] = t(0.7)
    make = lambda p: GARCH(
        p["omega"], p["alpha"], p["beta"], mu=p["mu"], dist=dist, df=p.get("df"), init_var=p.get("init_var")
    )
    _fd_check_garch(make, params, y)


@pytest.mark.parametrize("dist", ["normal", "student_t"])
def test_garch22_and_time_varying_mu_gradients_match_finite_differences(dist):
    g = torch.Generator().manual_seed(115)
    y = torch.randn(20, generator=g)
    params = {
        "omega": t(0.06),
        "alpha": t([0.11, 0.07]),
        "beta": t([0.45, 0.25]),
        "mu": 0.2 * torch.randn(20, generator=g),
    }
    if dist == "student_t":
        params["df"] = t(7.0)
    make = lambda p: GARCH(p["omega"], p["alpha"], p["beta"], mu=p["mu"], dist=dist, df=p.get("df"))
    _fd_check_garch(make, params, y)


def test_garch_batched_parameters_and_gradients_agree_with_loop():
    g = torch.Generator().manual_seed(120)
    y = torch.randn(2, 3, 18, generator=g)
    omega = t([0.05, 0.10, 0.15])
    alpha = t([[0.10, 0.05], [0.15, 0.04], [0.08, 0.09]])
    beta = t([[0.60, 0.15], [0.50, 0.20], [0.55, 0.18]])
    mu = t([0.02, -0.05, 0.10])
    df = t([5.0, 8.0, 12.0])

    d = GARCH(omega, alpha, beta, mu=mu, dist="student_t", df=df)
    assert d.batch_shape == (3,)
    lp = d.log_pdf(y)
    assert lp.shape == (2, 3)
    grads = d.log_pdf_param_grads(y)
    gy = d.log_pdf_grad(y)

    for c in range(3):
        one = GARCH(omega[c], alpha[c], beta[c], mu=mu[c], dist="student_t", df=df[c])
        torch.testing.assert_close(lp[:, c], one.log_pdf(y[:, c]), rtol=1e-11, atol=1e-11)
        g1 = one.log_pdf_param_grads(y[:, c])
        for k in ("omega", "alpha", "beta", "mu", "df"):
            torch.testing.assert_close(grads[k][:, c], g1[k], rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(gy[:, c], one.log_pdf_grad(y[:, c]), rtol=1e-10, atol=1e-10)


def test_numpy_and_torch_garch_backends_agree():
    g = torch.Generator().manual_seed(125)
    T_len, B = 20, (3,)
    eps = torch.randn(T_len, *B, generator=g)
    eps2 = eps ** 2
    omega = t([0.05, 0.1, 0.08])
    alpha = t([[0.1, 0.05], [0.12, 0.04], [0.08, 0.07]])
    beta = t([[0.5, 0.2], [0.6, 0.15], [0.55, 0.2]])
    h_init = omega / (1.0 - alpha.sum(-1) - beta.sum(-1))
    dh = torch.randn(T_len, *B, generator=g)
    deps = torch.randn(T_len, *B, generator=g)

    h_np = _garch_forward_loop(_NumPyBackend, eps2.numpy(), omega.numpy(), alpha.numpy(), beta.numpy(), h_init.numpy())
    h_th = _garch_forward_loop(_TorchBackend, eps2, omega, alpha, beta, h_init)
    torch.testing.assert_close(torch.as_tensor(h_np), h_th, rtol=1e-12, atol=1e-12)

    b_np = _garch_backward_loop(
        _NumPyBackend, eps.numpy(), eps2.numpy(), h_np, dh.numpy(), deps.numpy(), alpha.numpy(), beta.numpy(), h_init.numpy()
    )
    b_th = _garch_backward_loop(_TorchBackend, eps, eps2, h_th, dh, deps, alpha, beta, h_init)
    for a, b in zip(b_np, b_th):
        torch.testing.assert_close(torch.as_tensor(a), b, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Invalid / non-stationary parameter handling
# ---------------------------------------------------------------------------
def test_invalid_or_nonstationary_parameters_return_minus_inf():
    y = torch.randn(15)
    bad_cases = [
        GARCH(-0.1, 0.1, 0.8),
        GARCH(0.1, -0.05, 0.8),
        GARCH(0.1, 0.3, 0.75),  # alpha + beta >= 1 with init_var=None
        GARCH(0.1, 0.1, 0.8, dist="student_t", df=1.8),  # df <= 2
        GARCH(0.1, 0.1, 0.8, init_var=-0.5),
    ]
    for d in bad_cases:
        assert float(d.log_pdf(y)) == -math.inf
        assert all(torch.all(g == 0) for g in d.log_pdf_param_grads(y).values())
        assert torch.all(d.log_pdf_grad(y) == 0)

    # Non-stationary IGARCH IS valid when explicit init_var is given
    igarch = GARCH(0.05, 0.2, 0.8, init_var=0.5)
    assert math.isfinite(float(igarch.log_pdf(y)))


# ---------------------------------------------------------------------------
# Sampling & forecasting moments
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dist,df", [("normal", None), ("student_t", 8.0)])
def test_garch_sample_and_forecast_moments(dist, df):
    omega, alpha, beta, mu = 0.08, 0.12, 0.78, 0.05
    uncond_var = omega / (1.0 - alpha - beta)
    d = GARCH(omega, alpha, beta, mu=mu, dist=dist, df=df, n_steps=40)

    torch.manual_seed(0)
    samples = d.sample(15000)
    assert samples.shape == (15000, 40)
    assert float(samples.mean()) == pytest.approx(mu, abs=0.04)
    # Variance at every step equals the unconditional stationary variance
    assert float(samples[:, 0].var()) == pytest.approx(uncond_var, rel=0.08)
    assert float(samples[:, -1].var()) == pytest.approx(uncond_var, rel=0.08)

    # Multi-step forecast conditional variance matches exact analytical formula:
    # E[h_{T+k} | F_{T-1}] = uncond_var + (alpha + beta)^k * (h_T - uncond_var)
    y_hist = samples[0]
    vol_hist = d.volatility(y_hist)
    h_T = omega + alpha * float((y_hist[-1] - mu) ** 2) + beta * float(vol_hist["variance"][-1])

    fc = d.forecast(y_hist, steps=5, n_samples=15000)
    assert fc["observations"].shape == (15000, 5)
    assert fc["variance"].shape == (15000, 5)
    assert fc["std"].shape == (15000, 5)
    # 1-step-ahead variance is deterministic given y_hist
    torch.testing.assert_close(fc["variance"][:, 0], torch.full((15000,), h_T), rtol=1e-11, atol=1e-11)
    for k in range(5):
        expected_var = uncond_var + ((alpha + beta) ** k) * (h_T - uncond_var)
        assert float(fc["variance"][:, k].mean()) == pytest.approx(expected_var, rel=0.04)
        assert float(fc["observations"][:, k].mean()) == pytest.approx(mu, abs=0.04)


# ---------------------------------------------------------------------------
# Vectorized chains & end-to-end NUTS recovery
# ---------------------------------------------------------------------------
def _garch_model(y, dist="student_t"):
    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 0.5))
        omega = RandomParameter("omega", HalfNormal(0.3))
        alpha = RandomParameter("alpha", Beta(2.0, 10.0))
        beta = RandomParameter("beta", Beta(8.0, 2.0))
        if dist == "student_t":
            df_excess = RandomParameter("df_excess", Exponential(0.15))
            df = 2.0 + df_excess
            ObservedParameter("y", GARCH(omega, alpha, beta, mu=mu, dist="student_t", df=df), y)
        else:
            ObservedParameter("y", GARCH(omega, alpha, beta, mu=mu, dist="normal"), y)
    return model


@pytest.mark.parametrize("dist", ["normal", "student_t"])
def test_batched_garch_model_equals_chain_by_chain(dist):
    y = torch.randn(30, generator=torch.Generator().manual_seed(130))
    model = _garch_model(y, dist=dist)
    n_chains = 3
    # Keep alpha + beta < 1 by shifting unconstrained alpha negative and beta moderate
    values = random_values(model, n_chains, torch.Generator().manual_seed(131))
    values["alpha"] = values["alpha"] * 0.3 - 2.0
    values["beta"] = values["beta"] * 0.3 + 0.5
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


def test_nuts_recovers_garch11_parameters_and_volatility():
    torch.manual_seed(7)
    omega_true, alpha_true, beta_true, mu_true = 0.08, 0.14, 0.78, 0.0
    truth = GARCH(omega_true, alpha_true, beta_true, mu=mu_true, dist="normal", n_steps=160)
    y = truth.sample(1)[0]
    true_std = truth.volatility(y)["std"]

    with Model() as model:
        omega = RandomParameter("omega", HalfNormal(0.3))
        persistence = RandomParameter("persistence", Beta(9.0, 1.5))
        share = RandomParameter("share", Beta(2.0, 8.0))
        alpha = persistence * share
        beta = persistence * (1.0 - share)
        ObservedParameter("y", GARCH(omega, alpha, beta, mu=0.0, dist="normal"), y)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trace = model.sample(60, 80, n_chains=2, max_depth=6, seed=1, chain_method="vectorized", progress_bar=False)

    omega_d = trace["omega"].reshape(-1)
    pers_d = trace["persistence"].reshape(-1)
    share_d = trace["share"].reshape(-1)
    alpha_d = (pers_d * share_d).unsqueeze(-1)
    beta_d = (pers_d * (1.0 - share_d)).unsqueeze(-1)

    assert abs(float(omega_d.mean()) - omega_true) < 3.5 * float(omega_d.std()) + 0.05
    assert abs(float(pers_d.mean()) - (alpha_true + beta_true)) < 3.5 * float(pers_d.std()) + 0.05

    post = GARCH(omega_d, alpha_d, beta_d, mu=0.0, dist="normal")
    vol_post = post.volatility(y)["std"].mean(0)
    corr = float(torch.corrcoef(torch.stack([vol_post, true_std]))[0, 1])
    assert corr > 0.92
