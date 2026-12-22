"""Tests for Hidden Markov Models (HMM): exact likelihood, gradients, filter, smoother, Viterbi, FFBS, forecast, NUTS."""

import itertools
import math
import warnings

import pytest
import torch

from BayesianDLL import Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Index
from BayesianDLL.Distributions import (
    Categorical,
    Dirichlet,
    Exponential,
    HalfNormal,
    MultivariateNormal,
    Normal,
    Ordered,
    Poisson,
    StudentT,
)
from BayesianDLL.TimeSeries._hmm import HMM
from test_vectorized import chain_by_chain, random_values


def _brute_force_hmm(pi, A, log_B):
    """Exact enumeration over all K^T state sequences for ``pi (K,)``, ``A (K, K)``, ``log_B (T, K)``."""
    T, K = log_B.shape
    dtype = log_B.dtype
    log_pi = torch.where(pi > 0, torch.log(pi.clamp(min=1e-300)), torch.full_like(pi, -math.inf))
    log_A = torch.where(A > 0, torch.log(A.clamp(min=1e-300)), torch.full_like(A, -math.inf))

    paths = list(itertools.product(range(K), repeat=T))
    log_joints = torch.empty(len(paths), dtype=dtype)
    for idx, z in enumerate(paths):
        lp = log_pi[z[0]] + log_B[0, z[0]]
        for t in range(1, T):
            lp = lp + log_A[z[t - 1], z[t]] + log_B[t, z[t]]
        log_joints[idx] = lp

    log_lik = torch.logsumexp(log_joints, dim=0)
    post = torch.exp(log_joints - log_lik)

    smoothed = torch.zeros(T, K, dtype=dtype)
    pairwise = torch.zeros(max(T - 1, 0), K, K, dtype=dtype)
    for idx, z in enumerate(paths):
        w = post[idx]
        for t in range(T):
            smoothed[t, z[t]] += w
        for t in range(T - 1):
            pairwise[t, z[t], z[t + 1]] += w

    best_idx = int(torch.argmax(log_joints))
    best_states = torch.tensor(paths[best_idx], dtype=torch.long)
    best_log_prob = log_joints[best_idx]
    return {
        "log_likelihood": log_lik,
        "smoothed": smoothed,
        "pairwise": pairwise,
        "viterbi_states": best_states,
        "viterbi_log_prob": best_log_prob,
    }


def _make_univariate_params(dtype=torch.float64):
    pi = torch.tensor([0.25, 0.45, 0.30], dtype=dtype)
    A = torch.tensor(
        [
            [0.70, 0.20, 0.10],
            [0.15, 0.65, 0.20],
            [0.25, 0.15, 0.60],
        ],
        dtype=dtype,
    )
    mu = torch.tensor([-2.0, 0.3, 2.5], dtype=dtype)
    sigma = torch.tensor([0.6, 1.1, 0.8], dtype=dtype)
    return pi, A, mu, sigma


def _make_multivariate_params(dtype=torch.float64):
    pi = torch.tensor([0.4, 0.6], dtype=dtype)
    A = torch.tensor([[0.75, 0.25], [0.20, 0.80]], dtype=dtype)
    mu = torch.tensor([[-1.5, 0.5], [1.2, -0.8]], dtype=dtype)
    L = torch.tensor(
        [
            [[0.8, 0.0], [0.25, 0.7]],
            [[1.1, 0.0], [-0.3, 0.9]],
        ],
        dtype=dtype,
    )
    return pi, A, mu, L


def _finite_diff(fn, x, eps=1e-6):
    x0 = x.clone()
    flat = x0.reshape(-1)
    fd = torch.zeros_like(flat)
    for i in range(flat.numel()):
        xp = flat.clone()
        xm = flat.clone()
        xp[i] += eps
        xm[i] -= eps
        fd[i] = (fn(xp.reshape(x.shape)) - fn(xm.reshape(x.shape))) / (2.0 * eps)
    return fd.reshape(x.shape)


# ============================================================ exact likelihood vs brute force
@pytest.mark.parametrize("vectorized", [True, False])
@pytest.mark.parametrize("missing_mode", ["none", "middle", "edges", "all"])
def test_log_pdf_univariate_matches_brute_force(vectorized, missing_mode):
    pi, A, mu, sigma = _make_univariate_params()
    y = torch.tensor([-1.8, -1.2, 0.4, 2.1, 2.7, 0.1], dtype=torch.float64)
    if missing_mode == "middle":
        y[2] = math.nan
        y[3] = math.nan
    elif missing_mode == "edges":
        y[0] = math.nan
        y[-1] = math.nan
    elif missing_mode == "all":
        y[:] = math.nan

    if vectorized:
        hmm = HMM(pi, A, Normal(mu, sigma))
    else:
        emissions = [Normal(mu[k], sigma[k]) for k in range(3)]
        hmm = HMM(pi, A, emissions)

    log_B = torch.zeros(len(y), 3, dtype=torch.float64)
    for t in range(len(y)):
        if not torch.isnan(y[t]):
            for k in range(3):
                log_B[t, k] = Normal(mu[k], sigma[k]).log_pdf(y[t])

    ref = _brute_force_hmm(pi, A, log_B)
    torch.testing.assert_close(hmm.log_pdf(y), ref["log_likelihood"], rtol=1e-12, atol=1e-12)
    if missing_mode == "all":
        assert float(hmm.log_pdf(y)) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("vectorized", [True, False])
@pytest.mark.parametrize("missing", [False, True])
def test_log_pdf_multivariate_matches_brute_force(vectorized, missing):
    pi, A, mu, L = _make_multivariate_params()
    y = torch.tensor(
        [[-1.2, 0.3], [-0.9, 0.8], [1.0, -0.5], [1.5, -1.1], [0.2, -0.1]],
        dtype=torch.float64,
    )
    if missing:
        y[1, 0] = math.nan  # partial NaN -> entire time step marginalized out
        y[3, :] = math.nan

    if vectorized:
        hmm = HMM(pi, A, MultivariateNormal(mu, scale_tril=L))
    else:
        emissions = [MultivariateNormal(mu[k], scale_tril=L[k]) for k in range(2)]
        hmm = HMM(pi, A, emissions)

    log_B = torch.zeros(len(y), 2, dtype=torch.float64)
    for t in range(len(y)):
        if not torch.isnan(y[t]).any():
            for k in range(2):
                log_B[t, k] = MultivariateNormal(mu[k], scale_tril=L[k]).log_pdf(y[t])

    ref = _brute_force_hmm(pi, A, log_B)
    torch.testing.assert_close(hmm.log_pdf(y), ref["log_likelihood"], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("vectorized", [True, False])
def test_log_pdf_discrete_poisson_and_categorical(vectorized):
    pi = torch.tensor([0.3, 0.7], dtype=torch.float64)
    A = torch.tensor([[0.8, 0.2], [0.3, 0.7]], dtype=torch.float64)
    rates = torch.tensor([1.5, 6.0], dtype=torch.float64)
    y_int = torch.tensor([1, 2, 7, 5, 0], dtype=torch.long)
    y_nan = torch.tensor([1.0, float("nan"), 7.0, 5.0, 0.0], dtype=torch.float64)

    em = Poisson(rates) if vectorized else [Poisson(rates[0]), Poisson(rates[1])]
    hmm = HMM(pi, A, em)
    assert hmm.state_space.is_discrete()
    with pytest.raises(NotImplementedError):
        hmm.log_pdf_grad(y_int)

    for y in (y_int, y_nan):
        log_B = torch.zeros(len(y), 2, dtype=torch.float64)
        for t in range(len(y)):
            if not (y.is_floating_point() and torch.isnan(y[t])):
                for k in range(2):
                    log_B[t, k] = Poisson(rates[k]).log_pdf(y[t])
        ref = _brute_force_hmm(pi, A, log_B)
        torch.testing.assert_close(hmm.log_pdf(y), ref["log_likelihood"], rtol=1e-12, atol=1e-12)

    probs = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]], dtype=torch.float64)
    y_cat = torch.tensor([0, 2, 2, 1], dtype=torch.long)
    em_cat = Categorical(probs=probs) if vectorized else [Categorical(probs=probs[0]), Categorical(probs=probs[1])]
    hmm_cat = HMM(pi, A, em_cat)
    log_B = torch.stack([Categorical(probs=probs[k]).log_pdf(y_cat) for k in range(2)], dim=-1)
    ref_cat = _brute_force_hmm(pi, A, log_B)
    torch.testing.assert_close(hmm_cat.log_pdf(y_cat), ref_cat["log_likelihood"], rtol=1e-12, atol=1e-12)


def test_edge_cases_single_step_single_state_zeros_and_impossible():
    # T = 1 reduces to a Mixture
    pi, A, mu, sigma = _make_univariate_params()
    y1 = torch.tensor([0.5], dtype=torch.float64)
    hmm = HMM(pi, A, Normal(mu, sigma))
    expected = torch.logsumexp(torch.log(pi) + Normal(mu, sigma).log_pdf(y1[0]), dim=-1)
    torch.testing.assert_close(hmm.log_pdf(y1), expected, rtol=1e-12, atol=1e-12)
    g1 = hmm.log_pdf_param_grads(y1)
    torch.testing.assert_close(g1["transition_matrix"], torch.zeros_like(A))

    # K = 1 reduces to i.i.d.
    y = torch.tensor([-0.5, 0.2, 1.1], dtype=torch.float64)
    hmm1 = HMM(torch.tensor([1.0], dtype=torch.float64), torch.tensor([[1.0]], dtype=torch.float64), Normal(torch.tensor([0.2], dtype=torch.float64), torch.tensor([0.9], dtype=torch.float64)))
    torch.testing.assert_close(hmm1.log_pdf(y), Normal(0.2, 0.9).log_pdf(y).sum(), rtol=1e-12, atol=1e-12)

    # Left-to-right HMM with exact zeros in pi and A
    pi_lr = torch.tensor([1.0, 0.0], dtype=torch.float64)
    A_lr = torch.tensor([[0.6, 0.4], [0.0, 1.0]], dtype=torch.float64)
    hmm_lr = HMM(pi_lr, A_lr, Normal(torch.tensor([-1.0, 1.5], dtype=torch.float64), torch.tensor([0.5, 0.5], dtype=torch.float64)))
    log_B = torch.stack([Normal(-1.0, 0.5).log_pdf(y), Normal(1.5, 0.5).log_pdf(y)], dim=-1)
    ref_lr = _brute_force_hmm(pi_lr, A_lr, log_B)
    torch.testing.assert_close(hmm_lr.log_pdf(y), ref_lr["log_likelihood"], rtol=1e-12, atol=1e-12)
    g_lr = hmm_lr.log_pdf_param_grads(y)
    assert all(torch.isfinite(v).all() for v in g_lr.values())
    # Verify one-sided finite difference at exact zero entries pi[1] = 0 and A[1, 0] = 0
    eps = 1e-7
    pi_p = pi_lr.clone()
    pi_p[1] = eps
    fd_pi1 = (HMM(pi_p, A_lr, hmm_lr.emissions).log_pdf(y) - hmm_lr.log_pdf(y)) / eps
    torch.testing.assert_close(g_lr["initial_probs"][1], fd_pi1, rtol=1e-5, atol=1e-6)
    A_p = A_lr.clone()
    A_p[1, 0] = eps
    fd_A10 = (HMM(pi_lr, A_p, hmm_lr.emissions).log_pdf(y) - hmm_lr.log_pdf(y)) / eps
    torch.testing.assert_close(g_lr["transition_matrix"][1, 0], fd_A10, rtol=1e-5, atol=1e-6)

    # Impossible observation (negative count for Poisson): -inf log_pdf, zero finite grads
    hmm_pois = HMM(torch.tensor([0.5, 0.5], dtype=torch.float64), torch.tensor([[0.8, 0.2], [0.2, 0.8]], dtype=torch.float64), Poisson(torch.tensor([1.0, 5.0], dtype=torch.float64)))
    y_bad = torch.tensor([1.0, -1.0, 3.0], dtype=torch.float64)
    assert float(hmm_pois.log_pdf(y_bad)) == -math.inf
    for v in hmm_pois.log_pdf_param_grads(y_bad).values():
        assert torch.all(v == 0)


# ============================================================ finite-difference gradient checks
@pytest.mark.parametrize("missing", [False, True])
def test_gradients_vectorized_normal_match_finite_differences(missing):
    pi, A, mu, sigma = _make_univariate_params()
    y = torch.tensor([-1.5, 0.2, 2.3, 1.9, -0.4, 0.8], dtype=torch.float64)
    if missing:
        y[1] = math.nan
        y[4] = math.nan

    hmm = HMM(pi, A, Normal(mu, sigma))
    grads = hmm.log_pdf_param_grads(y)

    fd_pi = _finite_diff(lambda p: HMM(p, A, Normal(mu, sigma)).log_pdf(y), pi)
    fd_A = _finite_diff(lambda a: HMM(pi, a, Normal(mu, sigma)).log_pdf(y), A)
    fd_mu = _finite_diff(lambda m: HMM(pi, A, Normal(m, sigma)).log_pdf(y), mu)
    fd_sigma = _finite_diff(lambda s: HMM(pi, A, Normal(mu, s)).log_pdf(y), sigma)

    torch.testing.assert_close(grads["initial_probs"], fd_pi, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(grads["transition_matrix"], fd_A, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(grads["mean"], fd_mu, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(grads["sigma"], fd_sigma, rtol=1e-6, atol=1e-7)

    gy = hmm.log_pdf_grad(y)
    for t in range(len(y)):
        if torch.isnan(y[t]):
            assert float(gy[t]) == 0.0
        else:
            yp, ym = y.clone(), y.clone()
            yp[t] += 1e-6
            ym[t] -= 1e-6
            fd_yt = (hmm.log_pdf(yp) - hmm.log_pdf(ym)) / 2e-6
            torch.testing.assert_close(gy[t], fd_yt, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("missing", [False, True])
def test_gradients_vectorized_multivariate_normal_match_finite_differences(missing):
    pi, A, mu, L = _make_multivariate_params()
    y = torch.tensor([[-1.3, 0.4], [0.2, -0.3], [1.1, -0.9], [-0.8, 0.6]], dtype=torch.float64)
    if missing:
        y[1, 1] = math.nan

    hmm = HMM(pi, A, MultivariateNormal(mu, scale_tril=L))
    grads = hmm.log_pdf_param_grads(y)

    fd_pi = _finite_diff(lambda p: HMM(p, A, MultivariateNormal(mu, scale_tril=L)).log_pdf(y), pi)
    fd_A = _finite_diff(lambda a: HMM(pi, a, MultivariateNormal(mu, scale_tril=L)).log_pdf(y), A)
    fd_mu = _finite_diff(lambda m: HMM(pi, A, MultivariateNormal(m, scale_tril=L)).log_pdf(y), mu)
    # Perturb only lower-triangular entries of L
    fd_L = torch.zeros_like(L)
    for k in range(2):
        for i in range(2):
            for j in range(i + 1):
                Lp, Lm = L.clone(), L.clone()
                Lp[k, i, j] += 1e-6
                Lm[k, i, j] -= 1e-6
                fd_L[k, i, j] = (
                    HMM(pi, A, MultivariateNormal(mu, scale_tril=Lp)).log_pdf(y)
                    - HMM(pi, A, MultivariateNormal(mu, scale_tril=Lm)).log_pdf(y)
                ) / 2e-6

    torch.testing.assert_close(grads["initial_probs"], fd_pi, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(grads["transition_matrix"], fd_A, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(grads["mean"], fd_mu, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(torch.tril(grads["scale_tril"]), fd_L, rtol=1e-6, atol=1e-7)

    gy = hmm.log_pdf_grad(y)
    for t in range(y.shape[0]):
        if torch.isnan(y[t]).any():
            torch.testing.assert_close(gy[t], torch.zeros(2, dtype=torch.float64))
        else:
            for d in range(2):
                yp, ym = y.clone(), y.clone()
                yp[t, d] += 1e-6
                ym[t, d] -= 1e-6
                fd_y = (hmm.log_pdf(yp) - hmm.log_pdf(ym)) / 2e-6
                torch.testing.assert_close(gy[t, d], fd_y, rtol=1e-6, atol=1e-7)


def test_gradients_list_student_t_and_poisson_match_finite_differences():
    pi = torch.tensor([0.4, 0.6], dtype=torch.float64)
    A = torch.tensor([[0.7, 0.3], [0.2, 0.8]], dtype=torch.float64)
    y = torch.tensor([-1.5, float("nan"), 2.1, 0.4, -0.9], dtype=torch.float64)
    hmm = HMM(pi, A, [StudentT(4.0, -1.0, 0.7), StudentT(8.0, 1.5, 1.2)])
    gy = hmm.log_pdf_grad(y)
    for t in range(len(y)):
        if torch.isnan(y[t]):
            assert float(gy[t]) == 0.0
        else:
            yp, ym = y.clone(), y.clone()
            yp[t] += 1e-6
            ym[t] -= 1e-6
            torch.testing.assert_close(gy[t], (hmm.log_pdf(yp) - hmm.log_pdf(ym)) / 2e-6, rtol=1e-6, atol=1e-7)

    # Poisson vectorized param grads
    rates = torch.tensor([1.8, 5.5], dtype=torch.float64)
    yc = torch.tensor([2.0, float("nan"), 6.0, 4.0, 1.0], dtype=torch.float64)
    hmm_p = HMM(pi, A, Poisson(rates))
    gp = hmm_p.log_pdf_param_grads(yc)
    fd_r = _finite_diff(lambda r: HMM(pi, A, Poisson(r)).log_pdf(yc), rates)
    torch.testing.assert_close(gp["rate"], fd_r, rtol=1e-6, atol=1e-7)


# ============================================================ batched standalone HMM
def test_batched_parameters_and_data_match_loop():
    g = torch.Generator().manual_seed(12)
    B, K, T = 4, 3, 7
    pi = torch.softmax(torch.randn(B, K, generator=g, dtype=torch.float64), dim=-1)
    A = torch.softmax(torch.randn(B, K, K, generator=g, dtype=torch.float64), dim=-1)
    mu = torch.randn(B, K, generator=g, dtype=torch.float64)
    sigma = torch.exp(0.3 * torch.randn(B, K, generator=g, dtype=torch.float64))
    y = torch.randn(2, B, T, generator=g, dtype=torch.float64)
    y[0, 1, 3] = math.nan
    y[1, 2, 0] = math.nan

    hmm = HMM(pi, A, Normal(mu, sigma))
    assert hmm.batch_shape == (B,)
    lp = hmm.log_pdf(y)
    assert lp.shape == (2, B)
    grads = hmm.log_pdf_param_grads(y)
    gy = hmm.log_pdf_grad(y)
    filt = hmm.filter(y)
    sm = hmm.smooth(y)
    vit = hmm.viterbi(y)

    for b in range(B):
        one = HMM(pi[b], A[b], Normal(mu[b], sigma[b]))
        torch.testing.assert_close(lp[:, b], one.log_pdf(y[:, b]), rtol=1e-12, atol=1e-12)
        g1 = one.log_pdf_param_grads(y[:, b])
        for key in ("initial_probs", "transition_matrix", "mean", "sigma"):
            torch.testing.assert_close(grads[key][:, b], g1[key], rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(gy[:, b], one.log_pdf_grad(y[:, b]), rtol=1e-11, atol=1e-11)
        f1 = one.filter(y[:, b])
        for key in f1:
            torch.testing.assert_close(filt[key][:, b], f1[key], rtol=1e-12, atol=1e-12)
        s1 = one.smooth(y[:, b])
        for key in s1:
            torch.testing.assert_close(sm[key][:, b], s1[key], rtol=1e-12, atol=1e-12)
        v1 = one.viterbi(y[:, b])
        torch.testing.assert_close(vit["log_prob"][:, b], v1["log_prob"], rtol=1e-12, atol=1e-12)
        assert torch.equal(vit["states"][:, b], v1["states"])


# ============================================================ filter, smooth, viterbi
@pytest.mark.parametrize("missing", [False, True])
def test_filter_smooth_viterbi_match_brute_force(missing):
    pi, A, mu, sigma = _make_univariate_params()
    y = torch.tensor([-2.1, -1.6, 0.2, 2.6, 2.3, -0.1], dtype=torch.float64)
    if missing:
        y[2] = math.nan
        y[4] = math.nan

    hmm = HMM(pi, A, Normal(mu, sigma))
    log_B = torch.zeros(len(y), 3, dtype=torch.float64)
    for t in range(len(y)):
        if not torch.isnan(y[t]):
            log_B[t] = Normal(mu, sigma).log_pdf(y[t])

    ref = _brute_force_hmm(pi, A, log_B)

    # Filter
    f = hmm.filter(y)
    assert f["filtered_probs"].shape == (len(y), 3)
    assert f["predicted_probs"].shape == (len(y), 3)
    torch.testing.assert_close(f["log_likelihood"], ref["log_likelihood"], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(f["filtered_probs"].sum(-1), torch.ones(len(y), dtype=torch.float64))
    torch.testing.assert_close(f["predicted_probs"].sum(-1), torch.ones(len(y), dtype=torch.float64))
    torch.testing.assert_close(f["predicted_probs"][0], pi)
    for t in range(len(y)):
        ref_t = _brute_force_hmm(pi, A, log_B[: t + 1])
        torch.testing.assert_close(f["filtered_probs"][t], ref_t["smoothed"][-1], rtol=1e-12, atol=1e-12)
        if torch.isnan(y[t]):
            torch.testing.assert_close(f["filtered_probs"][t], f["predicted_probs"][t], rtol=1e-12, atol=1e-12)
        if t > 0:
            torch.testing.assert_close(f["predicted_probs"][t], f["filtered_probs"][t - 1] @ A, rtol=1e-12, atol=1e-12)

    # Smooth
    sm = hmm.smooth(y)
    assert sm["smoothed_probs"].shape == (len(y), 3)
    assert sm["filtered_probs"].shape == (len(y), 3)
    assert sm["pairwise_probs"].shape == (len(y) - 1, 3, 3)
    torch.testing.assert_close(sm["log_likelihood"], ref["log_likelihood"], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sm["smoothed_probs"], ref["smoothed"], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sm["pairwise_probs"], ref["pairwise"], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sm["smoothed_probs"].sum(-1), torch.ones(len(y), dtype=torch.float64))
    torch.testing.assert_close(sm["pairwise_probs"].sum((-2, -1)), torch.ones(len(y) - 1, dtype=torch.float64))
    torch.testing.assert_close(sm["pairwise_probs"].sum(-1), sm["smoothed_probs"][:-1], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sm["pairwise_probs"].sum(-2), sm["smoothed_probs"][1:], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(sm["smoothed_probs"][-1], sm["filtered_probs"][-1], rtol=1e-12, atol=1e-12)

    # Viterbi
    vit = hmm.viterbi(y)
    assert vit["states"].dtype == torch.long
    assert vit["states"].shape == (len(y),)
    torch.testing.assert_close(vit["log_prob"], ref["viterbi_log_prob"], rtol=1e-12, atol=1e-12)
    assert torch.equal(vit["states"], ref["viterbi_states"])


def test_smooth_single_step_has_empty_pairwise():
    pi, A, mu, sigma = _make_univariate_params()
    hmm = HMM(pi, A, Normal(mu, sigma))
    sm = hmm.smooth(torch.tensor([0.3], dtype=torch.float64))
    assert sm["smoothed_probs"].shape == (1, 3)
    assert sm["pairwise_probs"].shape == (0, 3, 3)
    torch.testing.assert_close(sm["smoothed_probs"], sm["filtered_probs"])


# ============================================================ sample_states (FFBS), sample, forecast
def test_sample_states_ffbs_matches_smoothed_and_pairwise_posteriors():
    torch.manual_seed(0)
    pi, A, mu, sigma = _make_univariate_params()
    y = torch.tensor([-1.8, -0.3, math.nan, 1.8, 2.4, 0.5], dtype=torch.float64)
    hmm = HMM(pi, A, Normal(mu, sigma))
    sm = hmm.smooth(y)

    n_draws = 20000
    draws = hmm.sample_states(y, n_samples=n_draws)
    assert draws.shape == (n_draws, len(y))
    assert draws.dtype == torch.long

    emp_single = torch.nn.functional.one_hot(draws, 3).to(torch.float64).mean(dim=0)
    torch.testing.assert_close(emp_single, sm["smoothed_probs"], rtol=0.0, atol=0.02)

    for t in range(len(y) - 1):
        pair_idx = draws[:, t] * 3 + draws[:, t + 1]
        emp_pair = torch.bincount(pair_idx, minlength=9).to(torch.float64).reshape(3, 3) / n_draws
        torch.testing.assert_close(emp_pair, sm["pairwise_probs"][t], rtol=0.0, atol=0.02)


def test_sample_states_respects_zero_transitions():
    torch.manual_seed(1)
    pi = torch.tensor([1.0, 0.0], dtype=torch.float64)
    A = torch.tensor([[0.5, 0.5], [0.0, 1.0]], dtype=torch.float64)
    hmm = HMM(pi, A, Normal(torch.tensor([0.0, 0.5], dtype=torch.float64), torch.tensor([1.0, 1.0], dtype=torch.float64)))
    y = torch.tensor([0.1, 0.3, 0.2, 0.4, 0.2], dtype=torch.float64)
    draws = hmm.sample_states(y, n_samples=500)
    assert torch.all(draws[:, 0] == 0)
    # Non-decreasing state sequence (1 -> 0 is forbidden)
    assert torch.all(draws[:, 1:] >= draws[:, :-1])


@pytest.mark.parametrize("vectorized", [True, False])
def test_unconditional_sample_reproduces_moments(vectorized):
    torch.manual_seed(2)
    pi = torch.tensor([0.6, 0.4], dtype=torch.float64)
    A = torch.tensor([[0.8, 0.2], [0.3, 0.7]], dtype=torch.float64)
    mu = torch.tensor([-2.0, 3.0], dtype=torch.float64)
    sigma = torch.tensor([0.5, 0.8], dtype=torch.float64)

    em = Normal(mu, sigma) if vectorized else [Normal(mu[0], sigma[0]), Normal(mu[1], sigma[1])]
    with pytest.raises(ValueError):
        HMM(pi, A, em).sample(5)

    hmm = HMM(pi, A, em, n_steps=4)
    with pytest.raises(NotImplementedError):
        hmm.sample(5, _reparametrization_trick_grad=True)

    draws = hmm.sample(20000)
    assert draws.shape == (20000, 4)

    p = pi.clone()
    for t in range(4):
        exp_mean = (p * mu).sum()
        exp_second = (p * (sigma ** 2 + mu ** 2)).sum()
        exp_var = exp_second - exp_mean ** 2
        assert float(draws[:, t].mean()) == pytest.approx(float(exp_mean), abs=0.07)
        assert float(draws[:, t].var()) == pytest.approx(float(exp_var), abs=0.18)
        p = p @ A


def test_unconditional_sample_multivariate():
    torch.manual_seed(3)
    pi, A, mu, L = _make_multivariate_params()
    hmm = HMM(pi, A, MultivariateNormal(mu, scale_tril=L), n_steps=3)
    draws = hmm.sample(4000)
    assert draws.shape == (4000, 3, 2)
    exp_mean0 = pi[0] * mu[0] + pi[1] * mu[1]
    torch.testing.assert_close(draws[:, 0].mean(0), exp_mean0, rtol=0.0, atol=0.08)


def test_forecast_matches_exact_predictive_distribution_and_batches():
    torch.manual_seed(4)
    pi, A, mu, sigma = _make_univariate_params()
    y = torch.tensor([-2.1, -1.9, math.nan, 2.4], dtype=torch.float64)
    hmm = HMM(pi, A, Normal(mu, sigma))

    p_last = hmm.filter(y)["filtered_probs"][-1]
    steps = 3
    n_samples = 20000
    fc = hmm.forecast(y, steps=steps, n_samples=n_samples)
    assert fc["states"].shape == (n_samples, steps)
    assert fc["states"].dtype == torch.long
    assert fc["observations"].shape == (n_samples, steps)

    p_h = p_last.clone()
    for h in range(steps):
        p_h = p_h @ A
        emp_state = torch.nn.functional.one_hot(fc["states"][:, h], 3).to(torch.float64).mean(0)
        torch.testing.assert_close(emp_state, p_h, rtol=0.0, atol=0.02)
        exp_mean = (p_h * mu).sum()
        assert float(fc["observations"][:, h].mean()) == pytest.approx(float(exp_mean), abs=0.06)

    # Zero horizon
    fc0 = hmm.forecast(y, steps=0, n_samples=5)
    assert fc0["states"].shape == (5, 0)
    assert fc0["observations"].shape == (5, 0)

    # Batched posterior draws (e.g., M draws) + multivariate emissions
    pi_m, A_m, mu_m, L_m = _make_multivariate_params()
    M = 6
    hmm_batched = HMM(
        pi_m.expand(M, 2),
        A_m.expand(M, 2, 2),
        MultivariateNormal(mu_m.expand(M, 2, 2), scale_tril=L_m.expand(M, 2, 2, 2)),
    )
    y_m = torch.tensor([[-1.2, 0.4], [1.1, -0.7], [math.nan, math.nan]], dtype=torch.float64)
    fc_m = hmm_batched.forecast(y_m, steps=4, n_samples=3)
    assert fc_m["states"].shape == (3, M, 4)
    assert fc_m["observations"].shape == (3, M, 4, 2)
    assert torch.isfinite(fc_m["observations"]).all()


# ============================================================ model integration & batched chains
def _model_vectorized_ordered():
    y = torch.tensor([-2.1, -1.7, math.nan, 0.1, 2.3, 1.9, -1.5, 0.3], dtype=torch.float64)
    with Model() as model:
        pi = RandomParameter("pi", Dirichlet(torch.ones(3, dtype=torch.float64)))
        A = RandomParameter("A", Dirichlet(torch.ones(3, dtype=torch.float64)), shape=(3, 3))
        mu = RandomParameter("mu", Ordered(Normal(0.0, 5.0), 3))
        sigma = RandomParameter("sigma", HalfNormal(2.0), shape=(3,))
        ObservedParameter("y", HMM(pi, A, Normal(mu, sigma)), y)
    return model


def _model_shared_scale():
    y = torch.tensor([-1.5, -1.2, 1.6, 1.9, math.nan, -1.1], dtype=torch.float64)
    with Model() as model:
        pi = RandomParameter("pi", Dirichlet(torch.ones(2, dtype=torch.float64)))
        A = RandomParameter("A", Dirichlet(torch.ones(2, dtype=torch.float64)), shape=(2, 2))
        mu = RandomParameter("mu", Ordered(Normal(0.0, 5.0), 2))
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        ObservedParameter("y", HMM(pi, A, Normal(mu, sigma)), y)
    return model


def _model_list_emissions():
    y = torch.tensor([-1.8, -1.2, 1.4, math.nan, 2.0, -1.4], dtype=torch.float64)
    with Model() as model:
        pi = RandomParameter("pi", Dirichlet(torch.ones(2, dtype=torch.float64)))
        A = RandomParameter("A", Dirichlet(torch.ones(2, dtype=torch.float64)), shape=(2, 2))
        means = RandomParameter("means", Ordered(Normal(0.0, 5.0), 2))
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        emissions = [Normal(Index(f"m{k}", means, [k]), sigma) for k in range(2)]
        ObservedParameter("y", HMM(pi, A, emissions), y)
    return model


def _model_poisson_multi_series():
    y = torch.tensor([[1.0, 2.0, math.nan, 6.0, 5.0], [5.0, 7.0, 2.0, 1.0, 2.0]], dtype=torch.float64)
    with Model() as model:
        pi = RandomParameter("pi", Dirichlet(torch.ones(2, dtype=torch.float64)))
        A = RandomParameter("A", Dirichlet(torch.ones(2, dtype=torch.float64)), shape=(2, 2))
        rates = RandomParameter("rates", Ordered(Exponential(0.5), 2))
        ObservedParameter("y", HMM(pi, A, Poisson(rates)), y)
    return model


MODEL_ZOO = {
    "vectorized_ordered": _model_vectorized_ordered,
    "shared_scale": _model_shared_scale,
    "list_emissions": _model_list_emissions,
    "poisson_multi_series": _model_poisson_multi_series,
}


@pytest.mark.parametrize("name", list(MODEL_ZOO))
def test_model_batched_chains_and_finite_differences(name):
    model = MODEL_ZOO[name]()
    n_chains = 3
    values = random_values(model, n_chains, torch.Generator().manual_seed(17))
    names = list(model.params)
    expected_lp, expected_grads = chain_by_chain(model, values, names)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with model.batched(n_chains, values=values):
            assert model._batch_mode == "tensor", model.batch_fallback_reason
            lp = model.model_log_prob()
            grads = model.joint_grad_log_prob(names)

    torch.testing.assert_close(lp, expected_lp, rtol=1e-10, atol=1e-10)
    for p_name in names:
        torch.testing.assert_close(grads[p_name], expected_grads[p_name], rtol=1e-8, atol=1e-9)

    # Check unbatched joint_grad_log_prob against finite differences in unconstrained space
    for p_name in names:
        model.params[p_name].set_unconstrained_value(values[p_name][0])
    ana = model.joint_grad_log_prob(names)
    for p_name in names:
        u = model.params[p_name].unconstrained_value.clone()
        flat = u.reshape(-1)
        fd = torch.zeros_like(flat)
        for i in range(flat.numel()):
            for sign in (1.0, -1.0):
                v = flat.clone()
                v[i] += sign * 1e-6
                model.params[p_name].set_unconstrained_value(v.reshape(u.shape))
                fd[i] += sign * float(model.model_log_prob()) / 2e-6
        model.params[p_name].set_unconstrained_value(u)
        torch.testing.assert_close(ana[p_name].reshape(-1), fd, rtol=1e-5, atol=1e-6)


# ============================================================ end-to-end NUTS recovery
def test_nuts_recovers_two_state_hmm_parameters():
    torch.manual_seed(42)
    dtype = torch.float64
    T = 140
    pi_true = torch.tensor([0.7, 0.3], dtype=dtype)
    A_true = torch.tensor([[0.90, 0.10], [0.15, 0.85]], dtype=dtype)
    mu_true = torch.tensor([-2.0, 2.0], dtype=dtype)
    sigma_true = torch.tensor([0.5, 1.0], dtype=dtype)

    # Simulate states and observations
    z_true = torch.zeros(T, dtype=torch.long)
    z_true[0] = int(torch.rand(()) > pi_true[0])
    for t in range(1, T):
        z_true[t] = int(torch.rand(()) > A_true[z_true[t - 1], 0])
    y = mu_true[z_true] + sigma_true[z_true] * torch.randn(T, dtype=dtype)

    alpha_A = torch.tensor([[4.0, 1.0], [1.0, 4.0]], dtype=dtype)
    with Model() as model:
        pi = RandomParameter("pi", Dirichlet(torch.ones(2, dtype=dtype)))
        A = RandomParameter("A", Dirichlet(alpha_A), shape=(2, 2))
        mu = RandomParameter("mu", Ordered(Normal(0.0, 5.0), 2))
        sigma = RandomParameter("sigma", HalfNormal(2.0), shape=(2,))
        ObservedParameter("y", HMM(pi, A, Normal(mu, sigma)), y)

    model.find_map(lr=0.05, epochs=120, verbose=False)
    result = model.sample(
        100, 100, n_chains=2, init_scale=0.1, max_depth=6, seed=7, chain_method="vectorized", progress_bar=False
    )

    mu_post = result["mu"].reshape(-1, 2).mean(0)
    sigma_post = result["sigma"].reshape(-1, 2).mean(0)
    A_post = result["A"].reshape(-1, 2, 2).mean(0)

    torch.testing.assert_close(mu_post, mu_true, rtol=0.0, atol=0.35)
    torch.testing.assert_close(sigma_post, sigma_true, rtol=0.0, atol=0.35)
    torch.testing.assert_close(A_post, A_true, rtol=0.0, atol=0.15)

    # Posterior smoothed state decoding matches true latent regimes
    posterior_hmm = HMM(
        result["pi"].reshape(-1, 2),
        result["A"].reshape(-1, 2, 2),
        Normal(result["mu"].reshape(-1, 2), result["sigma"].reshape(-1, 2)),
    )
    smoothed_probs = posterior_hmm.smooth(y)["smoothed_probs"].mean(0)  # (T, 2)
    inferred_states = smoothed_probs.argmax(dim=-1)
    accuracy = float((inferred_states == z_true).to(torch.float64).mean())
    assert accuracy > 0.92, f"Expected > 92% regime decoding accuracy, got {accuracy:.3f}"
