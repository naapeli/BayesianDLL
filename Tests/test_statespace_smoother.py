"""Tests for StateSpace RTS smoother and Durbin-Koopman simulation smoother."""

import math

import numpy as np
import pytest
import torch

from BayesianDLL.TimeSeries import StateSpace, _kalman


def make_system(seed=0, m=3, k=2, r=2):
    g = torch.Generator().manual_seed(seed)
    Tm = 0.5 * torch.randn(m, m, generator=g, dtype=torch.float64)
    Tm = Tm / (1.2 * torch.linalg.eigvals(Tm).abs().max())
    Q0 = torch.randn(r, r, generator=g, dtype=torch.float64)
    H0 = torch.randn(k, k, generator=g, dtype=torch.float64)
    return {
        "transition": Tm,
        "design": torch.randn(k, m, generator=g, dtype=torch.float64),
        "state_cov": Q0 @ Q0.T + 0.2 * torch.eye(r, dtype=torch.float64),
        "observation_cov": H0 @ H0.T + 0.1 * torch.eye(k, dtype=torch.float64),
        "selection": torch.randn(m, r, generator=g, dtype=torch.float64),
    }


def dense_joint_state_obs(params, N, init_mean=None, init_cov=None, offset=None):
    """Exact joint Gaussian moments of stacked states ``(N * m,)`` and observations ``(N * k,)``."""
    Tm, Z, Q, H, R = (params[n] for n in ("transition", "design", "state_cov", "observation_cov", "selection"))
    dtype = Tm.dtype
    k = Z.shape[0]
    m, r = Tm.shape[0], Q.shape[0]
    a1 = torch.zeros(m, dtype=dtype) if init_mean is None else init_mean
    if init_cov is None:
        K = torch.eye(m * m, dtype=dtype) - torch.einsum("ij,kl->ikjl", Tm, Tm).reshape(m * m, m * m)
        init_cov = torch.linalg.solve(K, (R @ Q @ R.T).reshape(-1)).reshape(m, m)
        init_cov = 0.5 * (init_cov + init_cov.T)

    nx = m + (N - 1) * r + N * k
    A_blocks = []
    A0 = torch.cat([torch.eye(m, dtype=dtype), torch.zeros(m, nx - m, dtype=dtype)], dim=1)
    A_blocks.append(A0)
    for s in range(1, N):
        sel = torch.zeros(r, nx, dtype=dtype)
        sel[:, m + (s - 1) * r : m + s * r] = torch.eye(r, dtype=dtype)
        A_blocks.append(Tm @ A_blocks[-1] + R @ sel)
    La = torch.cat(A_blocks, dim=0)

    Y_rows = []
    for s in range(N):
        eps = torch.zeros(k, nx, dtype=dtype)
        eps[:, m + (N - 1) * r + s * k : m + (N - 1) * r + (s + 1) * k] = torch.eye(k, dtype=dtype)
        Y_rows.append(Z @ A_blocks[s] + eps)
    Ly = torch.cat(Y_rows, dim=0)

    S = torch.zeros(nx, nx, dtype=dtype)
    pos = 0
    for b in [init_cov] + [Q] * (N - 1) + [H] * N:
        n = b.shape[0]
        S[pos : pos + n, pos : pos + n] = b
        pos += n

    mean_a = La[:, :m] @ a1
    mean_y = Ly[:, :m] @ a1
    if offset is not None:
        mean_y = mean_y + offset.reshape(-1)
    cov_aa = La @ S @ La.T
    cov_ay = La @ S @ Ly.T
    cov_yy = Ly @ S @ Ly.T
    return mean_a, mean_y, cov_aa, cov_ay, cov_yy


def exact_posterior_states(params, y, init_mean=None, init_cov=None, offset=None):
    """Exact conditional mean and joint covariance of ``alpha_{1:N} | y_obs`` via block-Gaussian conditioning."""
    N = y.shape[0]
    mean_a, mean_y, cov_aa, cov_ay, cov_yy = dense_joint_state_obs(params, N, init_mean, init_cov, offset)
    obs = ~torch.isnan(y.reshape(-1))
    y_obs = y.reshape(-1)[obs]
    mu_y_obs = mean_y[obs]
    cov_yy_obs = cov_yy[obs][:, obs]
    cov_ay_obs = cov_ay[:, obs]
    gain = torch.linalg.solve(cov_yy_obs, cov_ay_obs.T).T
    post_mean = mean_a + gain @ (y_obs - mu_y_obs)
    post_cov = cov_aa - gain @ cov_ay_obs.T
    post_cov = 0.5 * (post_cov + post_cov.T)
    return post_mean, post_cov


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("explicit_init", [False, True])
def test_rts_smoother_matches_exact_block_gaussian_posterior(missing, explicit_init):
    p = make_system(seed=10, m=3, k=2, r=2)
    N = 6
    g = torch.Generator().manual_seed(11)
    y = torch.randn(N, 2, generator=g, dtype=torch.float64)
    if missing:
        y[1, 0] = math.nan
        y[3] = math.nan
        y[4, 1] = math.nan
    offset = 0.3 * torch.randn(N, 2, generator=g, dtype=torch.float64)
    init_mean = torch.randn(3, generator=g, dtype=torch.float64) if explicit_init else None
    init_cov = (0.8 * torch.eye(3, dtype=torch.float64) + 0.1) if explicit_init else None

    ss = StateSpace(**p, init_mean=init_mean, init_cov=init_cov, observation_offset=offset)
    out = ss.smooth(y)

    assert out["smoothed_mean"].shape == (N, 3)
    assert out["smoothed_cov"].shape == (N, 3, 3)
    assert out["filtered_mean"].shape == (N, 3)
    assert out["filtered_cov"].shape == (N, 3, 3)
    assert out["log_likelihood"].shape == ()

    post_mean, post_cov = exact_posterior_states(p, y, init_mean, init_cov, offset)
    expected_sm_mean = post_mean.reshape(N, 3)
    expected_sm_cov = torch.stack([post_cov[3 * t : 3 * (t + 1), 3 * t : 3 * (t + 1)] for t in range(N)])
    torch.testing.assert_close(out["smoothed_mean"], expected_sm_mean, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(out["smoothed_cov"], expected_sm_cov, rtol=1e-9, atol=1e-9)

    # Filtered quantities at step t match exact conditioning on y_{1:t}
    for t in range(N):
        y_part = y.clone()
        y_part[t + 1 :] = math.nan
        fm_all, fc_all = exact_posterior_states(p, y_part, init_mean, init_cov, offset)
        torch.testing.assert_close(out["filtered_mean"][t], fm_all.reshape(N, 3)[t], rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(
            out["filtered_cov"][t], fc_all[3 * t : 3 * (t + 1), 3 * t : 3 * (t + 1)], rtol=1e-9, atol=1e-9
        )


def test_smoother_with_singular_covariances():
    """Companion AR(2) with H = 0 has rank-1 RQR and singular P_{t|t}; smoother must stay exact."""
    Tm = torch.tensor([[0.6, -0.25], [1.0, 0.0]], dtype=torch.float64)
    Z = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    Q = torch.tensor([[0.8]], dtype=torch.float64)
    R = torch.tensor([[1.0], [0.0]], dtype=torch.float64)
    H = torch.zeros(1, 1, dtype=torch.float64)
    p = {"transition": Tm, "design": Z, "state_cov": Q, "observation_cov": H, "selection": R}

    N = 7
    y = torch.randn(N, 1, generator=torch.Generator().manual_seed(21), dtype=torch.float64)
    y[2, 0] = math.nan
    y[5, 0] = math.nan

    ss = StateSpace(**p)
    out = ss.smooth(y)
    post_mean, post_cov = exact_posterior_states(p, y)
    expected_sm_cov = torch.stack([post_cov[2 * t : 2 * (t + 1), 2 * t : 2 * (t + 1)] for t in range(N)])
    torch.testing.assert_close(out["smoothed_mean"], post_mean.reshape(N, 2), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(out["smoothed_cov"], expected_sm_cov, rtol=1e-9, atol=1e-9)

    torch.manual_seed(0)
    draws = ss.sample_states(y, n_samples=12000)
    assert draws.shape == (12000, N, 2)
    torch.testing.assert_close(draws.mean(0), out["smoothed_mean"], rtol=0.0, atol=0.04)
    emp_cov = np.cov(draws.reshape(12000, -1).numpy().T)
    np.testing.assert_allclose(emp_cov, post_cov.numpy(), rtol=0.04, atol=0.04)


def test_smoother_batched_parameters_and_data_agree_with_loop():
    ps = [make_system(s) for s in range(3)]
    stacked = {k: torch.stack([p[k] for p in ps]) for k in ps[0]}
    y = torch.randn(4, 3, 6, 2, generator=torch.Generator().manual_seed(30), dtype=torch.float64)
    y[1, 2, 2, 0] = math.nan
    y[3, 0, 4] = math.nan

    ss = StateSpace(**stacked)
    out = ss.smooth(y)
    assert out["smoothed_mean"].shape == (4, 3, 6, 3)
    assert out["smoothed_cov"].shape == (4, 3, 6, 3, 3)
    for c in range(3):
        one = StateSpace(**ps[c]).smooth(y[:, c])
        for key in out:
            torch.testing.assert_close(out[key][:, c], one[key], rtol=1e-9, atol=1e-10)


def test_numpy_and_torch_smoother_backends_agree():
    g = torch.Generator().manual_seed(40)
    N, B, m, k = 8, (2,), 3, 2
    y = torch.randn(N, *B, k, generator=g, dtype=torch.float64)
    mask = torch.ones(N, *B, k, dtype=torch.float64)
    mask[2, 0, 1] = 0.0
    mask[5] = 0.0
    d = 0.2 * torch.randn(N, *B, k, generator=g, dtype=torch.float64)
    Tm = 0.35 * torch.randn(*B, m, m, generator=g, dtype=torch.float64)
    Z = torch.randn(k, m, generator=g, dtype=torch.float64)
    H = torch.eye(k, dtype=torch.float64).expand(*B, k, k) * 0.4
    L = torch.randn(*B, m, m, generator=g, dtype=torch.float64)
    RQR = L @ L.transpose(-1, -2) + torch.eye(m, dtype=torch.float64)
    a = torch.randn(*B, m, generator=g, dtype=torch.float64)
    P = 1.5 * torch.eye(m, dtype=torch.float64).expand(*B, m, m)
    y_batch = torch.randn(5, *B, N, k, generator=g, dtype=torch.float64)

    inputs = (y, mask, d, Tm, Z, H, RQR, a, P)
    results = {}
    for name, xp, conv in (("numpy", _kalman._NumPy, lambda x: x.numpy()), ("torch", _kalman._Torch, lambda x: x)):
        _, cache, _, _ = _kalman._kalman_forward(xp, *(conv(x) for x in inputs))
        sm = _kalman.kalman_smooth(cache, Tm)
        sb = _kalman.kalman_smooth_mean_batch(cache, Tm, mask, y_batch)
        results[name] = (*sm, sb)

    for first, second in zip(results["numpy"], results["torch"]):
        torch.testing.assert_close(first, second)


def test_simulation_smoother_reproduces_posterior_mean_and_full_joint_covariance():
    p = make_system(seed=50, m=3, k=2, r=2)
    N = 5
    g = torch.Generator().manual_seed(51)
    y = torch.randn(N, 2, generator=g, dtype=torch.float64)
    y[1, 1] = math.nan
    y[3, 0] = math.nan
    offset = torch.randn(N, 2, generator=g, dtype=torch.float64)
    a1 = torch.randn(3, generator=g, dtype=torch.float64)
    P1 = 0.9 * torch.eye(3, dtype=torch.float64) + 0.1

    ss = StateSpace(**p, init_mean=a1, init_cov=P1, observation_offset=offset)
    sm = ss.smooth(y)
    post_mean, post_cov = exact_posterior_states(p, y, a1, P1, offset)

    torch.manual_seed(123)
    n_samples = 20000
    draws = ss.sample_states(y, n_samples=n_samples)
    assert draws.shape == (n_samples, N, 3)

    torch.testing.assert_close(draws.mean(0), sm["smoothed_mean"], rtol=0.0, atol=0.03)
    emp_cov = np.cov(draws.reshape(n_samples, -1).numpy().T)
    np.testing.assert_allclose(emp_cov, post_cov.numpy(), rtol=0.04, atol=0.04)


def test_simulation_smoother_batched_and_unstable_error():
    ps = [make_system(s) for s in range(3)]
    stacked = {k: torch.stack([p[k] for p in ps]) for k in ps[0]}
    y = torch.randn(6, 2, generator=torch.Generator().manual_seed(60), dtype=torch.float64)
    y[2, 0] = math.nan
    ss = StateSpace(**stacked)
    draws = ss.sample_states(y, n_samples=8)
    assert draws.shape == (8, 3, 6, 3)
    assert torch.isfinite(draws).all()

    y_batched = torch.randn(4, 3, 6, 2, generator=torch.Generator().manual_seed(61), dtype=torch.float64)
    y_batched[0, 1, 3, 1] = math.nan
    draws_b = ss.sample_states(y_batched, n_samples=5)
    assert draws_b.shape == (5, 4, 3, 6, 3)
    assert torch.isfinite(draws_b).all()

    unstable = make_system(7)
    unstable["transition"] = 1.2 * torch.eye(3, dtype=torch.float64)
    with pytest.raises(ValueError):
        StateSpace(**unstable).sample_states(y, n_samples=2)
