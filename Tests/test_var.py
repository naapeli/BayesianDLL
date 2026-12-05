"""Tests for VAR(p): exact likelihood, companion StateSpace equivalence, autograd checks, sampling, NUTS and BBVI."""

import math
import warnings

import numpy as np
import pytest
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter, sample
from BayesianDLL.Distributions import InverseWishart, Normal
from BayesianDLL.TimeSeries import StateSpace, VAR
from BayesianDLL.TimeSeries._var import _is_var_stationary, _var_companion
from BayesianDLL.Variational import bbvi, Guide
from test_vectorized import chain_by_chain, random_values

t = torch.tensor


def make_var_params(seed=0, p=2, k=2, with_intercept=True):
    g = torch.Generator().manual_seed(seed)
    A = 0.25 * torch.randn(p, k, k, generator=g, dtype=torch.float64)
    F = _var_companion(A)
    rad = torch.linalg.eigvals(F).abs().max()
    if rad >= 0.7:
        scale = 0.65 / rad
        for ell in range(p):
            A[ell] = A[ell] * (scale ** (ell + 1))
    L = torch.randn(k, k, generator=g, dtype=torch.float64)
    Sigma = L @ L.T + 0.2 * torch.eye(k, dtype=torch.float64)
    c = 0.4 * torch.randn(k, generator=g, dtype=torch.float64) if with_intercept else None
    return A, Sigma, c


def dense_var_moments(A, Sigma, c, N, init_dist="stationary", init_mean=None, init_cov=None):
    """Differentiable joint mean and covariance of flattened ``y`` ``(N * k,)``."""
    p, k = A.shape[-3], A.shape[-1]
    dtype = Sigma.dtype
    Sigma = 0.5 * (Sigma + Sigma.T)
    F = _var_companion(A)
    pk = p * k

    if init_dist == "stationary":
        K = torch.eye(pk * pk, dtype=dtype) - torch.einsum("ij,kl->ikjl", F, F).reshape(pk * pk, pk * pk)
        Q_F = torch.zeros(pk, pk, dtype=dtype)
        Q_F[:k, :k] = Sigma
        Gam = torch.linalg.solve(K, Q_F.reshape(-1)).reshape(pk, pk)
        Gam = 0.5 * (Gam + Gam.T)
        if c is not None:
            M = torch.eye(k, dtype=dtype) - A.sum(0)
            mu = torch.linalg.solve(M, c)
        else:
            mu = torch.zeros(k, dtype=dtype)
        a_init = mu.repeat(p)
        P_init = Gam
    elif init_dist == "given":
        a_init = torch.zeros(pk, dtype=dtype) if init_mean is None else init_mean
        P_init = 0.5 * (init_cov + init_cov.T)
    else:
        raise ValueError(init_dist)

    q = min(N, p)
    # Represent y as linear transform of (alpha_0, eps_p, ..., eps_{N-1})
    # where alpha_0 = (y_p, ..., y_1) ~ N(a_init, P_init).
    m = max(N - p, 0)
    nx = pk + m * k
    rows = []
    means = []
    # y_1, ..., y_q come directly from the trailing q blocks of alpha_0:
    # block index for y_s (1-indexed, s=1..p) in (y_p, ..., y_1) is (p - s).
    for s in range(1, q + 1):
        row = torch.zeros(k, nx, dtype=dtype)
        pos = (p - s) * k
        row[:, pos : pos + k] = torch.eye(k, dtype=dtype)
        rows.append(row)
        means.append(a_init[pos : pos + k])
    for step in range(p, N):
        row = torch.zeros(k, nx, dtype=dtype)
        for ell in range(1, p + 1):
            row = row + A[ell - 1] @ rows[step - ell]
        row[:, pk + (step - p) * k : pk + (step - p + 1) * k] = torch.eye(k, dtype=dtype)
        rows.append(row)
        mu_step = (c if c is not None else torch.zeros(k, dtype=dtype))
        for ell in range(1, p + 1):
            mu_step = mu_step + A[ell - 1] @ means[step - ell]
        means.append(mu_step)

    L = torch.cat(rows, dim=0)
    mean = torch.cat(means, dim=0)
    S = torch.zeros(nx, nx, dtype=dtype)
    S[:pk, :pk] = P_init
    for j in range(m):
        S[pk + j * k : pk + (j + 1) * k, pk + j * k : pk + (j + 1) * k] = Sigma
    cov = L @ S @ L.T
    cov = 0.5 * (cov + cov.T)
    return mean, cov


def dense_var_loglik(A, Sigma, c, y, init_dist="stationary", init_mean=None, init_cov=None):
    N, k = y.shape
    mean, cov = dense_var_moments(A, Sigma, c, N, init_dist=init_dist, init_mean=init_mean, init_cov=init_cov)
    resid = y.reshape(-1) - mean
    return -0.5 * (N * k * math.log(2 * math.pi) + torch.logdet(cov) + resid @ torch.linalg.solve(cov, resid))


@pytest.mark.parametrize("p,N", [(1, 6), (2, 7), (3, 3), (3, 2)])
@pytest.mark.parametrize("with_intercept", [False, True])
def test_var_stationary_matches_dense_and_autograd(p, N, with_intercept):
    k = 2
    A, Sigma, c = make_var_params(seed=10 + p, p=p, k=k, with_intercept=with_intercept)
    y = torch.randn(N, k, generator=torch.Generator().manual_seed(99), dtype=torch.float64)

    leaves = {"coefficients": A.clone().requires_grad_(True), "noise_cov": Sigma.clone().requires_grad_(True)}
    if with_intercept:
        leaves["intercept"] = c.clone().requires_grad_(True)
    yl = y.clone().requires_grad_(True)

    ref_lp = dense_var_loglik(leaves["coefficients"], leaves["noise_cov"], leaves.get("intercept"), yl)
    ref_lp.backward()

    var = VAR(A, Sigma, intercept=c)
    assert float(var.log_pdf(y)) == pytest.approx(float(ref_lp), abs=1e-9)
    torch.testing.assert_close(var.log_pdf_grad(y), yl.grad, rtol=1e-7, atol=1e-9)
    grads = var.log_pdf_param_grads(y)
    for name, leaf in leaves.items():
        torch.testing.assert_close(grads[name], leaf.grad, rtol=1e-7, atol=1e-9, msg=name)


def test_var1_2d_shorthand_and_statespace_companion_equivalence():
    A, Sigma, c = make_var_params(seed=20, p=2, k=2, with_intercept=True)
    N = 7
    y = torch.randn(N, 2, generator=torch.Generator().manual_seed(21), dtype=torch.float64)

    # Compare VAR(p=2) against companion StateSpace (demeaned state + observation_offset = mu)
    F = _var_companion(A)
    Z = torch.zeros(2, 4, dtype=torch.float64)
    Z[:, :2] = torch.eye(2, dtype=torch.float64)
    R = torch.zeros(4, 2, dtype=torch.float64)
    R[:2, :] = torch.eye(2, dtype=torch.float64)
    mu = torch.linalg.solve(torch.eye(2, dtype=torch.float64) - A.sum(0), c)
    ss = StateSpace(F, Z, Sigma, selection=R, observation_offset=mu.unsqueeze(0))
    var = VAR(A, Sigma, intercept=c)

    assert float(var.log_pdf(y)) == pytest.approx(float(ss.log_pdf(y)), abs=1e-9)
    torch.testing.assert_close(var.log_pdf_grad(y), ss.log_pdf_grad(y), rtol=1e-7, atol=1e-9)

    # Compare 2D VAR(1) shorthand against 3D (1, k, k)
    A1 = A[0]
    var_2d = VAR(A1, Sigma, intercept=c)
    var_3d = VAR(A1.unsqueeze(0), Sigma, intercept=c)
    assert var_2d.order == 1 and var_2d.n_dims == 2
    assert float(var_2d.log_pdf(y)) == pytest.approx(float(var_3d.log_pdf(y)), abs=1e-12)
    torch.testing.assert_close(var_2d.log_pdf_grad(y), var_3d.log_pdf_grad(y))
    g2 = var_2d.log_pdf_param_grads(y)
    g3 = var_3d.log_pdf_param_grads(y)
    torch.testing.assert_close(g2["coefficients"], g3["coefficients"].squeeze(0))
    torch.testing.assert_close(g2["noise_cov"], g3["noise_cov"])
    torch.testing.assert_close(g2["intercept"], g3["intercept"])


def test_var_conditional_and_given_match_autograd():
    p, k, N = 2, 2, 6
    A, Sigma, c = make_var_params(seed=30, p=p, k=k, with_intercept=True)
    # Make A explosive to verify conditional and given do not require stationarity
    A_expl = 1.4 * A
    y = torch.randn(N, k, generator=torch.Generator().manual_seed(31), dtype=torch.float64)

    # Conditional
    leaves = {
        "coefficients": A_expl.clone().requires_grad_(True),
        "noise_cov": Sigma.clone().requires_grad_(True),
        "intercept": c.clone().requires_grad_(True),
    }
    yl = y.clone().requires_grad_(True)
    S_sym = 0.5 * (leaves["noise_cov"] + leaves["noise_cov"].T)
    lp_cond = torch.tensor(0.0, dtype=torch.float64)
    for t_idx in range(p, N):
        pred = leaves["intercept"] + leaves["coefficients"][0] @ yl[t_idx - 1] + leaves["coefficients"][1] @ yl[t_idx - 2]
        res = yl[t_idx] - pred
        lp_cond = lp_cond - 0.5 * (k * math.log(2 * math.pi) + torch.logdet(S_sym) + res @ torch.linalg.solve(S_sym, res))
    lp_cond.backward()

    var_cond = VAR(A_expl, Sigma, intercept=c, init_dist="conditional")
    assert float(var_cond.log_pdf(y)) == pytest.approx(float(lp_cond), abs=1e-10)
    torch.testing.assert_close(var_cond.log_pdf_grad(y), yl.grad, rtol=1e-8, atol=1e-9)
    grads_c = var_cond.log_pdf_param_grads(y)
    for name, leaf in leaves.items():
        torch.testing.assert_close(grads_c[name], leaf.grad, rtol=1e-8, atol=1e-9)

    # Given initial distribution
    a0 = torch.randn(p * k, generator=torch.Generator().manual_seed(32), dtype=torch.float64)
    L0 = torch.randn(p * k, p * k, generator=torch.Generator().manual_seed(33), dtype=torch.float64)
    P0 = L0 @ L0.T + 0.3 * torch.eye(p * k, dtype=torch.float64)
    leaves_g = {
        "coefficients": A_expl.clone().requires_grad_(True),
        "noise_cov": Sigma.clone().requires_grad_(True),
        "intercept": c.clone().requires_grad_(True),
        "init_mean": a0.clone().requires_grad_(True),
        "init_cov": P0.clone().requires_grad_(True),
    }
    yl_g = y.clone().requires_grad_(True)
    lp_given = dense_var_loglik(
        leaves_g["coefficients"], leaves_g["noise_cov"], leaves_g["intercept"], yl_g,
        init_dist="given", init_mean=leaves_g["init_mean"], init_cov=leaves_g["init_cov"],
    )
    lp_given.backward()

    var_given = VAR(A_expl, Sigma, intercept=c, init_dist="given", init_mean=a0, init_cov=P0)
    assert float(var_given.log_pdf(y)) == pytest.approx(float(lp_given), abs=1e-9)
    torch.testing.assert_close(var_given.log_pdf_grad(y), yl_g.grad, rtol=1e-7, atol=1e-9)
    grads_g = var_given.log_pdf_param_grads(y)
    for name, leaf in leaves_g.items():
        torch.testing.assert_close(grads_g[name], leaf.grad, rtol=1e-7, atol=1e-9, msg=name)


def test_var_outside_stationary_region_is_minus_inf_with_zero_grads():
    A = torch.tensor([[[1.1, 0.0], [0.0, 0.5]]], dtype=torch.float64)
    Sigma = torch.eye(2, dtype=torch.float64)
    c = torch.zeros(2, dtype=torch.float64)
    y = torch.randn(6, 2, dtype=torch.float64)
    assert not bool(_is_var_stationary(A))
    var = VAR(A, Sigma, intercept=c)
    assert float(var.log_pdf(y)) == -math.inf
    assert torch.all(var.log_pdf_grad(y) == 0)
    assert all(torch.all(g == 0) for g in var.log_pdf_param_grads(y).values())


def test_var_batched_parameters_and_data_agree_with_loop():
    params = [make_var_params(seed=40 + b, p=2, k=2, with_intercept=True) for b in range(3)]
    A = torch.stack([x[0] for x in params])
    Sigma = torch.stack([x[1] for x in params])
    c = torch.stack([x[2] for x in params])
    y = torch.randn(4, 3, 6, 2, generator=torch.Generator().manual_seed(45), dtype=torch.float64)

    var = VAR(A, Sigma, intercept=c, n_steps=6)
    assert var.batch_shape == (3,)
    assert var.event_shape == (6, 2)
    lp = var.log_pdf(y)
    assert lp.shape == (4, 3)
    grads = var.log_pdf_param_grads(y)
    gy = var.log_pdf_grad(y)
    for b in range(3):
        one = VAR(params[b][0], params[b][1], intercept=params[b][2])
        torch.testing.assert_close(lp[:, b], one.log_pdf(y[:, b]))
        torch.testing.assert_close(gy[:, b], one.log_pdf_grad(y[:, b]))
        g1 = one.log_pdf_param_grads(y[:, b])
        for key in grads:
            torch.testing.assert_close(grads[key][:, b], g1[key], rtol=1e-9, atol=1e-10)


def test_var_sampling_moments_and_forecast():
    A, Sigma, c = make_var_params(seed=50, p=2, k=2, with_intercept=True)
    N = 5
    var = VAR(A, Sigma, intercept=c, n_steps=N)
    torch.manual_seed(0)
    s = var.sample(40000)
    assert s.shape == (40000, N, 2)

    dense_mean, dense_cov = dense_var_moments(A, Sigma, c, N)
    torch.testing.assert_close(s.mean(0), var.mean(), atol=0.04, rtol=0)
    torch.testing.assert_close(s.var(0), var.variance(), atol=0.06, rtol=0.05)
    np.testing.assert_allclose(s.reshape(40000, -1).mean(0).numpy(), dense_mean.numpy(), atol=0.04)
    np.testing.assert_allclose(np.cov(s.reshape(40000, -1).numpy().T), dense_cov.numpy(), rtol=0.04, atol=0.06)

    entropy = 0.5 * np.linalg.slogdet(2 * np.pi * np.e * dense_cov.numpy())[1]
    assert float(var.log_pdf(s[:4000]).mean()) == pytest.approx(-entropy, abs=0.1)

    # Forecast distribution given history y
    y = s[0]
    steps = 3
    f = var.forecast(y, steps, n_samples=40000)
    assert f.shape == (40000, steps, 2)
    _, joint_cov = dense_var_moments(A, Sigma, c, N + steps)
    joint_mean, _ = dense_var_moments(A, Sigma, c, N + steps)
    a = N * 2
    cov_aa, cov_ba, cov_bb = joint_cov[:a, :a], joint_cov[a:, :a], joint_cov[a:, a:]
    cond_mean = joint_mean[a:] + cov_ba @ torch.linalg.solve(cov_aa, y.reshape(-1) - joint_mean[:a])
    cond_cov = cov_bb - cov_ba @ torch.linalg.solve(cov_aa, cov_ba.T)
    np.testing.assert_allclose(f.reshape(40000, -1).mean(0).numpy(), cond_mean.numpy(), atol=0.04)
    np.testing.assert_allclose(np.cov(f.reshape(40000, -1).numpy().T), cond_cov.numpy(), rtol=0.04, atol=0.06)


# ============================================================ inside models
def var1_observed_model():
    A, Sigma, c = make_var_params(seed=60, p=1, k=2, with_intercept=True)
    y = VAR(A[0], Sigma, intercept=c, n_steps=15).sample(1)[0]
    with Model() as model:
        a = RandomParameter("A", Normal(0.0, 0.3), shape=(2, 2))
        s = RandomParameter("Sigma", InverseWishart(5.0, torch.eye(2, dtype=torch.float64)))
        ic = RandomParameter("c", Normal(0.0, 1.0), shape=(2,))
        ObservedParameter("y", VAR(a, s, intercept=ic), y)
    return model


def var2_conditional_model():
    A, Sigma, _ = make_var_params(seed=61, p=2, k=2, with_intercept=False)
    y = VAR(A, Sigma, n_steps=15).sample(1)[0]
    with Model() as model:
        a = RandomParameter("A", Normal(0.0, 0.3), shape=(2, 2, 2))
        ObservedParameter("y", VAR(a, Sigma, init_dist="conditional"), y)
    return model


def var_latent_prior_model():
    A, Sigma, _ = make_var_params(seed=62, p=1, k=2, with_intercept=False)
    obs = torch.randn(6, 2, generator=torch.Generator().manual_seed(63), dtype=torch.float64)
    with Model() as model:
        y = RandomParameter("y", VAR(A[0], Sigma, n_steps=6))
        ObservedParameter("obs", Normal(y, 0.5), obs)
    return model


VAR_ZOO = {
    "var1_observed": var1_observed_model,
    "var2_conditional": var2_conditional_model,
    "var_latent_prior": var_latent_prior_model,
}


@pytest.mark.parametrize("name", list(VAR_ZOO))
def test_var_models_batched_equal_chain_by_chain_and_fd(name):
    model = VAR_ZOO[name]()
    n_chains = 3
    values = random_values(model, n_chains, torch.Generator().manual_seed(70))
    if "A" in values:
        values["A"] = 0.2 * values["A"]
    names = list(model.params)
    expected_lp, expected_grads = chain_by_chain(model, values, names)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with model.batched(n_chains, values=values):
            assert model._batch_mode == "tensor", model.batch_fallback_reason
            lp = model.model_log_prob()
            grads = model.joint_grad_log_prob(names)
    torch.testing.assert_close(lp, expected_lp, rtol=1e-9, atol=1e-10)
    for n in names:
        torch.testing.assert_close(grads[n], expected_grads[n], rtol=1e-7, atol=1e-9)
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


def test_nuts_recovers_var1_parameters():
    from BayesianDLL.Distributions import Uniform

    truth_A = t([[0.5, -0.2], [0.1, 0.4]], dtype=torch.float64)
    truth_c = t([0.3, -0.4], dtype=torch.float64)
    Sigma = t([[0.5, 0.1], [0.1, 0.4]], dtype=torch.float64)
    torch.manual_seed(0)
    y = VAR(truth_A, Sigma, intercept=truth_c, n_steps=180).sample(1)[0]

    with Model() as model:
        A = RandomParameter("A", Uniform(-0.6, 0.6), shape=(2, 2))
        c = RandomParameter("c", Normal(0.0, 1.0), shape=(2,))
        ObservedParameter("y", VAR(A, Sigma, intercept=c), y)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sample(200, 150, n_chains=2, model=model, progress_bar=False, seed=4, chain_method="vectorized")

    A_draws = res["A"].reshape(-1, 2, 2)
    c_draws = res["c"].reshape(-1, 2)
    assert bool(torch.all((A_draws.mean(0) - truth_A).abs() < 3.5 * A_draws.std(0)))
    assert bool(torch.all((c_draws.mean(0) - truth_c).abs() < 3.5 * c_draws.std(0)))


def test_nuts_latent_var_prior_matches_exact_conjugate_posterior():
    A, Sigma, _ = make_var_params(seed=80, p=1, k=2, with_intercept=False)
    N, tau = 5, 0.6
    obs = torch.randn(N, 2, generator=torch.Generator().manual_seed(81), dtype=torch.float64)
    _, prior_cov = dense_var_moments(A, Sigma, None, N)
    prec = torch.linalg.inv(prior_cov) + torch.eye(N * 2, dtype=torch.float64) / (tau ** 2)
    exact_cov = torch.linalg.inv(prec)
    exact_mean = exact_cov @ (obs.reshape(-1) / (tau ** 2))

    with Model() as model:
        y = RandomParameter("y", VAR(A[0], Sigma, n_steps=N))
        ObservedParameter("obs", Normal(y, tau), obs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sample(400, 200, n_chains=2, model=model, progress_bar=False, seed=7, chain_method="vectorized")

    draws = res["y"].reshape(-1, N * 2)
    torch.testing.assert_close(draws.mean(0), exact_mean, rtol=0.0, atol=0.1)
    torch.testing.assert_close(draws.std(0), torch.sqrt(torch.diag(exact_cov)), rtol=0.15, atol=0.05)


def test_bbvi_works_with_var_prior_and_likelihood():
    # Likelihood usage
    A_true = t([[0.45, -0.15], [0.1, 0.35]], dtype=torch.float64)
    Sigma = 0.4 * torch.eye(2, dtype=torch.float64)
    torch.manual_seed(1)
    y_obs = VAR(A_true, Sigma, n_steps=60).sample(1)[0]
    with Model() as lik_model:
        A = RandomParameter("A", Normal(0.0, 0.4), shape=(2, 2))
        ObservedParameter("y", VAR(A, Sigma, init_dist="conditional"), y_obs)
    guide_lik = Guide(lik_model, default_family="mean_field")
    elbo_lik = bbvi(lik_model, guide_lik, n_samples=4, epochs=80, lr=0.03, verbose=False, callback_frequency=10)
    assert math.isfinite(elbo_lik[-1]) and elbo_lik[-1] > elbo_lik[0]

    # Latent series prior usage
    obs = torch.randn(6, 2, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    with Model() as prior_model:
        y = RandomParameter("y", VAR(A_true, Sigma, n_steps=6))
        ObservedParameter("obs", Normal(y, 0.5), obs)
    guide_prior = Guide(prior_model, default_family="mean_field")
    elbo_prior = bbvi(prior_model, guide_prior, n_samples=4, epochs=80, lr=0.03, verbose=False, callback_frequency=10)
    assert math.isfinite(elbo_prior[-1]) and elbo_prior[-1] > elbo_prior[0]
