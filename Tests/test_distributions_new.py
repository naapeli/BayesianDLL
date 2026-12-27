"""Tests for SumToZero, Weibull, LogLogistic, Gumbel, OrderedProbit, MultivariateStudentT, VonMises, and Horseshoe priors.

``torch.distributions``, ``scipy``, and ``torch.autograd`` are used here only as reference oracles.
"""

import math
import pathlib
import warnings

import numpy as np
import pytest
import scipy.stats as st
import torch
import torch.distributions as td

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Samplers import sample
from BayesianDLL.Deterministic import Add, Linear
from BayesianDLL.Distributions import (
    Censored, ContinuousSumToZero, Gumbel, HalfNormal, Horseshoe, LogLogistic,
    MultivariateStudentT, Normal, Ordered, OrderedProbit, RegularizedHorseshoe,
    VonMises, Weibull, ZeroSumNormal,
)
from BayesianDLL.Distributions.Transforms import SumToZeroTransform

t = torch.tensor


def _autograd_param_grads(make, x, params):
    leaves = {k: v.clone().to(torch.float64).requires_grad_(True) for k, v in params.items()}
    make(**leaves).log_pdf(x.to(torch.float64)).sum().backward()
    return {k: v.grad for k, v in leaves.items()}


def _hand_param_grads(make, x, params):
    params64 = {k: v.to(torch.float64) for k, v in params.items()}
    grads = make(**params64).log_pdf_param_grads(x.to(torch.float64))
    out = {}
    for k, v in params64.items():
        g = grads[k]
        while g.ndim > v.ndim:
            g = g.sum(0)
        for dim, (gs, vs) in enumerate(zip(g.shape, v.shape)):
            if gs != vs and vs == 1:
                g = g.sum(dim, keepdim=True)
        out[k] = g
    return out


def _assert_model_gradients_match_autograd(model, rtol=1e-6, atol=1e-8):
    """Compare hand-written ``model.joint_grad_log_prob()`` against ``torch.autograd.grad``."""
    names = list(model.params.keys())
    saved = {n: model.params[n].unconstrained_value.clone() for n in names}
    try:
        hand = model.joint_grad_log_prob(names)
        leaves = {n: saved[n].clone().requires_grad_(True) for n in names}
        for n in names:
            model.params[n].set_unconstrained_value(leaves[n])
        lp = model.model_log_prob()
        auto = torch.autograd.grad(lp, [leaves[n] for n in names])
        for n, expected in zip(names, auto):
            torch.testing.assert_close(hand[n], expected, rtol=rtol, atol=atol)
    finally:
        for n in names:
            model.params[n].set_unconstrained_value(saved[n])


# ============================================================ No autograd inside BayesianDLL/
def test_no_autograd_used_inside_library():
    root = pathlib.Path(__file__).resolve().parent.parent / "BayesianDLL"
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "torch.autograd" not in text, f"Found torch.autograd in {path}"
        assert "requires_grad" not in text, f"Found requires_grad in {path}"
        assert ".backward(" not in text, f"Found .backward( in {path}"


# ============================================================ SumToZeroTransform & ContinuousSumToZero & ZeroSumNormal
@pytest.mark.parametrize("K", [2, 3, 5, 8])
def test_sum_to_zero_transform_orthogonality_jacobian_and_roundtrip(K):
    tr = SumToZeroTransform()
    assert tr.unconstrained_shape((4, K)) == (4, K - 1)
    assert tr.constrained_shape((4, K - 1)) == (4, K)

    Q = tr._basis(K, torch.float64, torch.device("cpu"))
    torch.testing.assert_close(Q.T @ Q, torch.eye(K - 1, dtype=torch.float64))
    torch.testing.assert_close(Q.sum(0), torch.zeros(K - 1, dtype=torch.float64), atol=1e-12, rtol=0)

    z = torch.linspace(-1.2, 1.5, K - 1, dtype=torch.float64)
    x = tr.inverse(z)
    assert ContinuousSumToZero().contains(x)
    torch.testing.assert_close(x.sum(-1), torch.tensor(0.0, dtype=torch.float64), atol=1e-12, rtol=0)
    torch.testing.assert_close((x ** 2).sum(-1), (z ** 2).sum(-1))
    torch.testing.assert_close(tr.forward(x), z)

    jac = torch.autograd.functional.jacobian(tr.inverse, z)
    torch.testing.assert_close(tr.derivative(z), jac)
    # Volume element on the (K-1)-subspace: sqrt(det(J^T J)) == 1 -> log_det == 0
    subspace_log_det = 0.5 * torch.linalg.slogdet(jac.T @ jac)[1]
    torch.testing.assert_close(tr.log_abs_det_jacobian(z), subspace_log_det, atol=1e-12, rtol=0)
    torch.testing.assert_close(tr.log_abs_det_jacobian(z), torch.tensor(0.0, dtype=torch.float64))
    torch.testing.assert_close(tr.grad_log_abs_det_jacobian(z), torch.zeros_like(z))

    cotangent = torch.randn(K, dtype=torch.float64)
    torch.testing.assert_close(tr.vjp(z, cotangent), jac.T @ cotangent)


def test_sum_to_zero_transform_batched_shapes_and_state_space():
    tr = SumToZeroTransform()
    z = torch.randn(3, 4, 5, dtype=torch.float64)
    x = tr.inverse(z)
    assert x.shape == (3, 4, 6)
    torch.testing.assert_close(tr.forward(x), z)
    cotangent = torch.randn(3, 4, 6, dtype=torch.float64)
    jac = tr.derivative(z)
    expected = (jac.transpose(-2, -1) @ cotangent.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(tr.vjp(z, cotangent), expected)

    space = ContinuousSumToZero()
    assert space.is_continuous() and not space.is_discrete()
    assert space.contains(x)
    assert not space.contains(torch.tensor([1.0, 2.0, -2.5], dtype=torch.float64))
    assert not space.contains(torch.tensor([float("nan"), 0.0]))
    assert not space.contains(torch.tensor(0.0))


def test_zero_sum_normal_density_gradients_and_moments():
    torch.manual_seed(42)
    K = 5
    scale = t(1.7, dtype=torch.float64)
    dist = ZeroSumNormal(scale, event_size=K)
    assert dist.event_shape == (K,)
    assert dist.has_rsample

    z = torch.randn(10, K - 1, dtype=torch.float64)
    x = dist.transform.inverse(z)
    # Isometric density matches (K-1) independent Normals in Helmert space
    ref_lp = td.Normal(0.0, scale).log_prob(z).sum(-1)
    torch.testing.assert_close(dist.log_pdf(x), ref_lp)
    torch.testing.assert_close(dist._log_prob_unconstrained(z), ref_lp.sum())

    # Unconstrained grad vs autograd
    z_g = z.clone().requires_grad_(True)
    dist._log_prob_unconstrained(z_g).backward()
    torch.testing.assert_close(dist._log_prob_grad_unconstrained(z), z_g.grad)

    # Parameter gradients vs autograd
    params = {"scale": scale}
    torch.testing.assert_close(
        _hand_param_grads(lambda scale: ZeroSumNormal(scale, event_size=K), x, params)["scale"],
        _autograd_param_grads(lambda scale: ZeroSumNormal(scale, event_size=K), x, params)["scale"],
    )

    # Reparameterized & non-reparameterized sampling moments
    draws, grads = dist.sample(10000, _reparametrization_trick_grad=True)
    assert draws.shape == (10000, K)
    assert grads["scale"].shape == (10000, K)
    torch.testing.assert_close(draws.sum(-1), torch.zeros(10000, dtype=torch.float64), atol=1e-11, rtol=0)
    torch.testing.assert_close(draws.mean(0), dist.mean(), atol=0.06, rtol=0)
    emp_cov = torch.cov(draws.T)
    torch.testing.assert_close(emp_cov, dist.covariance(), atol=0.1, rtol=0.1)
    torch.testing.assert_close(draws.var(0), dist.variance(), atol=0.1, rtol=0.1)


@pytest.mark.parametrize("pass_event_size", [False, True])
def test_zero_sum_normal_model_gradients_and_batched_nuts_anova(pass_event_size):
    torch.manual_seed(7)
    K = 4
    n_per_group = 20
    mu_true = 2.5
    alpha_true = t([-1.2, 0.4, 1.3, -0.5], dtype=torch.float64)
    group_idx = torch.arange(K).repeat_interleave(n_per_group)
    y = mu_true + alpha_true[group_idx] + 0.4 * torch.randn(K * n_per_group, dtype=torch.float64)

    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 5.0))
        sigma_a = RandomParameter("sigma_a", HalfNormal(2.0))
        if pass_event_size:
            alpha = RandomParameter("alpha", ZeroSumNormal(sigma_a, event_size=K))
        else:
            alpha = RandomParameter("alpha", ZeroSumNormal(sigma_a), shape=K)
        sigma_y = RandomParameter("sigma_y", HalfNormal(2.0))
        X = Data("X", torch.nn.functional.one_hot(group_idx, num_classes=K).to(torch.float64))
        eta = Linear("eta", X, alpha, mu)
        ObservedParameter("y", Normal(eta, sigma_y), y)

    model.params["mu"].set_unconstrained_value(t([1.2], dtype=torch.float64))
    model.params["sigma_a"].set_unconstrained_value(t([0.3], dtype=torch.float64))
    model.params["alpha"].set_unconstrained_value(t([0.2, -0.3, 0.4], dtype=torch.float64))
    model.params["sigma_y"].set_unconstrained_value(t([-0.5], dtype=torch.float64))
    _assert_model_gradients_match_autograd(model)

    # Verify vectorized batching has no fallback
    with model.batched(3, check=True) as batched_model:
        assert batched_model.batch_fallback_reason is None
        lp = batched_model.model_log_prob()
        assert lp.shape == (3,)

    if pass_event_size:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sample(100, 100, n_chains=2, model=model, chain_method="vectorized", progress_bar=False, seed=12)
        mu_post = res["mu"].reshape(-1)
        alpha_post = res["alpha"].reshape(-1, K)
        torch.testing.assert_close(alpha_post.sum(-1), torch.zeros_like(mu_post), atol=1e-10, rtol=0)
        assert abs(mu_post.mean().item() - mu_true) < 0.35
        torch.testing.assert_close(alpha_post.mean(0), alpha_true, atol=0.4, rtol=0)


# ============================================================ Weibull, LogLogistic, Gumbel & Censored
SURVIVAL_CASES = [
    (
        "weibull",
        lambda concentration, scale: Weibull(concentration, scale),
        {"concentration": t(2.3), "scale": t(1.7)},
        lambda concentration, scale: st.weibull_min(c=float(concentration), scale=float(scale)),
        t([0.2, 1.1, 2.8, 5.0]),
    ),
    (
        "loglogistic",
        lambda scale, shape: LogLogistic(scale, shape),
        {"scale": t(1.8), "shape": t(2.7)},
        lambda scale, shape: st.fisk(c=float(shape), scale=float(scale)),
        t([0.2, 1.1, 2.8, 5.0]),
    ),
    (
        "gumbel",
        lambda loc, scale: Gumbel(loc, scale),
        {"loc": t(0.6), "scale": t(1.4)},
        lambda loc, scale: st.gumbel_r(loc=float(loc), scale=float(scale)),
        t([-2.5, 0.3, 1.8, 4.2]),
    ),
]


@pytest.mark.parametrize("name,make,params,scipy_make,x", SURVIVAL_CASES)
def test_survival_extreme_densities_cdfs_moments_and_grads(name, make, params, scipy_make, x):
    x64 = x.to(torch.float64)
    p64 = {k: v.to(torch.float64) for k, v in params.items()}
    dist = make(**p64)
    ref = scipy_make(**p64)

    torch.testing.assert_close(dist.log_pdf(x64), t(ref.logpdf(x64.numpy())))
    torch.testing.assert_close(dist.cdf(x64), t(ref.cdf(x64.numpy())))
    torch.testing.assert_close(dist.sf(x64), t(ref.sf(x64.numpy())))
    torch.testing.assert_close(dist.log_cdf(x64), t(ref.logcdf(x64.numpy())))
    torch.testing.assert_close(dist.log_sf(x64), t(ref.logsf(x64.numpy())))

    u = t([0.1, 0.5, 0.9], dtype=torch.float64)
    torch.testing.assert_close(dist.icdf(u), t(ref.ppf(u.numpy())))

    # Value gradient
    xg = x64.clone().requires_grad_(True)
    dist.log_pdf(xg).sum().backward()
    torch.testing.assert_close(dist.log_pdf_grad(x64), xg.grad)

    # Unconstrained density and gradient
    z = dist.transform.forward(x64)
    zg = z.clone().requires_grad_(True)
    dist._log_prob_unconstrained(zg).backward()
    torch.testing.assert_close(dist._log_prob_grad_unconstrained(z), zg.grad)

    # Parameter gradients
    expected_p = _autograd_param_grads(make, x64, p64)
    got_p = _hand_param_grads(make, x64, p64)
    for k in p64:
        torch.testing.assert_close(got_p[k], expected_p[k])

    # CDF parameter gradients
    leaves = {k: v.clone().requires_grad_(True) for k, v in p64.items()}
    make(**leaves).cdf(x64).sum().backward()
    cdf_grads = dist.cdf_param_grads(x64)
    for k in p64:
        torch.testing.assert_close(cdf_grads[k].sum(), leaves[k].grad)

    # Moments & rsample
    torch.testing.assert_close(dist.mean(), t(float(ref.mean()), dtype=torch.float64))
    torch.testing.assert_close(dist.variance(), t(float(ref.var()), dtype=torch.float64))

    torch.manual_seed(0)
    draws, rgrads = dist.sample(15000, _reparametrization_trick_grad=True)
    assert draws.shape == (15000,)
    torch.testing.assert_close(draws.mean(), dist.mean(), atol=0.1, rtol=0.06)
    torch.testing.assert_close(draws.var(), dist.variance(), atol=0.25, rtol=0.28)
    for k in p64:
        assert rgrads[k].shape == (15000,)


def test_log_logistic_infinite_moments_below_threshold():
    d1 = LogLogistic(2.0, 0.8)
    assert math.isinf(float(d1.mean()))
    assert math.isinf(float(d1.variance()))
    d2 = LogLogistic(2.0, 1.5)
    assert math.isfinite(float(d2.mean()))
    assert math.isinf(float(d2.variance()))


@pytest.mark.parametrize("make,params,x,low,high", [
    (lambda concentration, scale: Weibull(concentration, scale),
     {"concentration": t(2.1), "scale": t(1.6)}, t([0.4, 0.9, 1.8, 2.5, 0.2, 3.1]), t(0.4), t(2.5)),
    (lambda scale, shape: LogLogistic(scale, shape),
     {"scale": t(1.7), "shape": t(2.4)}, t([0.4, 0.9, 1.8, 2.5, 0.2, 3.1]), t(0.4), t(2.5)),
    (lambda loc, scale: Gumbel(loc, scale),
     {"loc": t(0.5), "scale": t(1.3)}, t([-0.5, 0.1, 1.2, 2.5, -1.0, 3.0]), t(-0.5), t(2.5)),
])
def test_censored_survival_and_extreme_values_and_grads(make, params, x, low, high):
    x64 = x.to(torch.float64)
    p64 = {k: v.to(torch.float64) for k, v in params.items()}
    low64, high64 = low.to(torch.float64), high.to(torch.float64)
    base = make(**p64)
    dist = Censored(base, low=low64, high=high64)

    expected = torch.where(
        x64 <= low64,
        torch.log(base.cdf(low64)),
        torch.where(x64 >= high64, torch.log(base.sf(high64)), base.log_pdf(x64)),
    )
    torch.testing.assert_close(dist.log_pdf(x64), expected)

    leaves = {k: v.clone().requires_grad_(True) for k, v in p64.items()}
    Censored(make(**leaves), low=low64, high=high64).log_pdf(x64).sum().backward()
    grads = dist.log_pdf_param_grads(x64)
    for k in p64:
        torch.testing.assert_close(grads[k].sum(), leaves[k].grad)

    xg = x64.clone().requires_grad_(True)
    dist.log_pdf(xg).sum().backward()
    torch.testing.assert_close(dist.log_pdf_grad(x64), xg.grad)


def test_censored_weibull_model_gradients():
    with Model() as model:
        k = RandomParameter("k", HalfNormal(2.0))
        lam = RandomParameter("lam", HalfNormal(3.0))
        ObservedParameter("t", Censored(Weibull(k, lam), high=3.0), t([0.5, 1.2, 3.0, 2.1, 3.0], dtype=torch.float64))
    model.params["k"].set_unconstrained_value(t([0.4], dtype=torch.float64))
    model.params["lam"].set_unconstrained_value(t([0.6], dtype=torch.float64))
    _assert_model_gradients_match_autograd(model)


# ============================================================ OrderedProbit
def test_ordered_probit_probs_stability_sampling_and_grads():
    cuts = t([-1.2, 0.1, 1.5], dtype=torch.float64)
    eta = t([-0.7, 0.3, 2.1, 0.0], dtype=torch.float64)
    y = t([0, 2, 3, 1])
    d = OrderedProbit(eta, cuts)

    edges = np.concatenate([[-np.inf], cuts.numpy(), [np.inf]])
    expected = np.log(st.norm.cdf(edges[y.numpy() + 1] - eta.numpy()) - st.norm.cdf(edges[y.numpy()] - eta.numpy()))
    torch.testing.assert_close(d.log_pdf(y), t(expected))
    torch.testing.assert_close(d.probs().sum(-1), torch.ones(4, dtype=torch.float64))
    assert d.log_pdf(t([4.0, -1.0, 0.5, 1.0])).tolist()[:3] == [-math.inf] * 3

    # Extreme predictor stability
    d_ext = OrderedProbit(t([-40.0, 40.0, 0.0], dtype=torch.float64), cuts)
    lp = d_ext.log_pdf(t([3.0, 0.0, 2.0]))
    assert torch.isfinite(lp).all()
    g_ext = d_ext.log_pdf_param_grads(t([3.0, 0.0, 2.0]))
    assert all(torch.isfinite(v).all() for v in g_ext.values())

    # Parameter gradients vs autograd
    for cat in [0.0, 1.0, 2.0, 3.0]:
        yv = t([cat, cat])
        params = {"eta": t([0.4, -0.9], dtype=torch.float64), "cutpoints": cuts}
        make = lambda eta, cutpoints: OrderedProbit(eta, cutpoints)
        expected_g = _autograd_param_grads(make, yv, params)
        got_g = _hand_param_grads(make, yv, params)
        for k in params:
            torch.testing.assert_close(got_g[k], expected_g[k])

    # Sampling frequencies and moments
    torch.manual_seed(1)
    d_batch = OrderedProbit(t([0.0, 1.0], dtype=torch.float64), t([[-1.0, 0.5, 2.0], [-0.5, 0.0, 1.0]], dtype=torch.float64))
    draws = d_batch.sample(10000)
    assert draws.shape == (10000, 2)
    freq = torch.stack([(draws == k).double().mean(0) for k in range(4)], -1)
    torch.testing.assert_close(freq, d_batch.probs(), atol=0.02, rtol=0)
    torch.testing.assert_close(draws.mean(0), d_batch.mean(), atol=0.04, rtol=0)
    torch.testing.assert_close(draws.var(0), d_batch.variance(), atol=0.06, rtol=0)

    # Model integration with Ordered prior
    with Model() as model:
        b = RandomParameter("b", Normal(0.0, 2.0))
        c = RandomParameter("c", Ordered(Normal(0.0, 2.0), 3), shape=3)
        ObservedParameter("y", OrderedProbit(b, c), t([0.0, 1.0, 2.0, 3.0]))
    model.params["b"].set_unconstrained_value(t([0.4], dtype=torch.float64))
    model.params["c"].set_unconstrained_value(t([-0.5, 0.1, 0.3], dtype=torch.float64))
    _assert_model_gradients_match_autograd(model)


# ============================================================ MultivariateStudentT
@pytest.mark.parametrize("parameterisation", ["scale_tril", "covariance_matrix"])
def test_multivariate_student_t_density_grads_and_moments(parameterisation):
    torch.manual_seed(2)
    df = t(5.5, dtype=torch.float64)
    loc = t([0.3, -0.4, 0.2], dtype=torch.float64)
    A = t([[1.0, 0.0, 0.0], [0.4, 1.2, 0.0], [-0.3, 0.2, 0.9]], dtype=torch.float64)
    cov = A @ A.T + 0.3 * torch.eye(3, dtype=torch.float64)
    tril = torch.linalg.cholesky(cov)
    x = t([[0.1, 0.5, -1.0], [1.2, -0.4, 0.3]], dtype=torch.float64)

    if parameterisation == "scale_tril":
        dist = MultivariateStudentT(df, loc, scale_tril=tril)
        mat_param = tril
        make = lambda df, loc, scale_tril: MultivariateStudentT(df, loc, scale_tril=scale_tril)
        params = {"df": df, "loc": loc, "scale_tril": tril}
    else:
        dist = MultivariateStudentT(df, loc, covariance_matrix=cov)
        mat_param = cov
        make = lambda df, loc, covariance_matrix: MultivariateStudentT(df, loc, covariance_matrix=covariance_matrix)
        params = {"df": df, "loc": loc, "covariance_matrix": cov}

    ref = st.multivariate_t(loc=loc.numpy(), shape=cov.numpy(), df=float(df))
    torch.testing.assert_close(dist.log_pdf(x), t(ref.logpdf(x.numpy())))

    xg = x.clone().requires_grad_(True)
    dist.log_pdf(xg).sum().backward()
    torch.testing.assert_close(dist.log_pdf_grad(x), xg.grad)

    expected = _autograd_param_grads(make, x, params)
    got = _hand_param_grads(make, x, params)
    torch.testing.assert_close(got["df"], expected["df"])
    torch.testing.assert_close(got["loc"], expected["loc"])
    if parameterisation == "scale_tril":
        torch.testing.assert_close(got["scale_tril"], expected["scale_tril"])
    else:
        # Cholesky only reads the lower triangle, so fold the symmetric analytic gradient to compare
        actual_mat = got["covariance_matrix"]
        torch.testing.assert_close(actual_mat, actual_mat.T)
        folded = torch.tril(actual_mat) + torch.tril(actual_mat, diagonal=-1)
        exp_mat = expected["covariance_matrix"]
        torch.testing.assert_close(folded, torch.tril(exp_mat + exp_mat.T - torch.diag(torch.diag(exp_mat))))

    torch.testing.assert_close(dist.mean(), loc)
    torch.testing.assert_close(dist.covariance(), cov * df / (df - 2))
    draws, rgrads = dist.sample(15000, _reparametrization_trick_grad=True)
    assert draws.shape == (15000, 3)
    torch.testing.assert_close(draws.mean(0), dist.mean(), atol=0.06, rtol=0)
    torch.testing.assert_close(torch.cov(draws.T), dist.covariance(), atol=0.15, rtol=0.1)
    torch.testing.assert_close(rgrads["loc"], torch.ones_like(draws))


# ============================================================ VonMises
def test_von_mises_normalization_stability_sampling_and_grads():
    loc = t(0.4, dtype=torch.float64)
    kappa = t(2.5, dtype=torch.float64)
    dist = VonMises(loc, kappa)
    assert dist.state_space.contains(t([-math.pi, 0.0, math.pi]))
    assert not dist.state_space.contains(t([3.5]))

    # Normalization by Gauss-Legendre / fine trapezoid quadrature on [-pi, pi]
    grid = torch.linspace(-math.pi, math.pi, 2000, dtype=torch.float64)
    integral = torch.trapezoid(torch.exp(dist.log_pdf(grid)), grid)
    torch.testing.assert_close(integral, t(1.0, dtype=torch.float64), atol=1e-10, rtol=0)

    # Matches scipy.stats.vonmises
    x = t([-2.1, 0.2, 1.4, 2.9], dtype=torch.float64)
    ref = st.vonmises(kappa=float(kappa), loc=float(loc))
    torch.testing.assert_close(dist.log_pdf(x), t(ref.logpdf(x.numpy())))

    # Large-kappa stability (i0(1000) overflows float64, i0e stays finite!)
    d_large = VonMises(t(0.0, dtype=torch.float64), t(1000.0, dtype=torch.float64))
    lp_large = d_large.log_pdf(t([0.0, 0.05], dtype=torch.float64))
    assert torch.isfinite(lp_large).all()
    g_large = d_large.log_pdf_param_grads(t([0.0, 0.05], dtype=torch.float64))
    assert all(torch.isfinite(v).all() for v in g_large.values())

    # Value and parameter gradients vs autograd
    xg = x.clone().requires_grad_(True)
    dist.log_pdf(xg).sum().backward()
    torch.testing.assert_close(dist.log_pdf_grad(x), xg.grad)

    params = {"loc": loc, "concentration": kappa}
    make = lambda loc, concentration: VonMises(loc, concentration)
    expected = _autograd_param_grads(make, x, params)
    got = _hand_param_grads(make, x, params)
    for k in params:
        torch.testing.assert_close(got[k], expected[k])

    # Best & Fisher sampling: support in [-pi, pi] and circular mean/resultant length
    torch.manual_seed(3)
    for k_val in [0.0, 0.3, 4.0]:
        dk = VonMises(t(0.7, dtype=torch.float64), t(k_val, dtype=torch.float64))
        draws = dk.sample(8000)
        assert draws.shape == (8000,)
        assert bool(((draws >= -math.pi) & (draws <= math.pi)).all())
        c_mean = torch.atan2(torch.sin(draws).mean(), torch.cos(draws).mean())
        R = torch.sqrt(torch.cos(draws).mean() ** 2 + torch.sin(draws).mean() ** 2)
        expected_R = 1.0 - dk.circular_variance()
        torch.testing.assert_close(R, expected_R, atol=0.04, rtol=0)
        if k_val > 0.2:
            torch.testing.assert_close(c_mean, dk.mean(), atol=0.12 if k_val < 1.0 else 0.05, rtol=0)

    # Model gradient check
    with Model() as model:
        mu = RandomParameter("mu", VonMises(0.0, 1.0))
        kap = RandomParameter("kap", HalfNormal(2.0))
        ObservedParameter("obs", VonMises(mu, kap), x)
    model.params["mu"].set_unconstrained_value(t([0.3], dtype=torch.float64))
    model.params["kap"].set_unconstrained_value(t([0.5], dtype=torch.float64))
    _assert_model_gradients_match_autograd(model)


# ============================================================ Horseshoe & RegularizedHorseshoe
@pytest.mark.parametrize("cls,kwargs", [
    (Horseshoe, {"scale": 0.5, "local_scale": 1.3}),
    (RegularizedHorseshoe, {"scale_global": 0.5, "slab_scale": 2.0, "slab_df": 4.0}),
])
def test_horseshoe_model_gradients_and_batched_evaluation(cls, kwargs):
    torch.manual_seed(5)
    X = torch.randn(20, 4, dtype=torch.float64)
    y = torch.randn(20, dtype=torch.float64)

    with Model() as model:
        X_data = Data("X", X)
        beta = cls("beta", shape=4, **kwargs)
        eta = Linear("eta", X_data, beta)
        ObservedParameter("y", Normal(eta, 1.0), y)

    for name, p in model.params.items():
        p.set_unconstrained_value(0.3 * torch.randn_like(p.unconstrained_value))

    _assert_model_gradients_match_autograd(model)
    with model.batched(3, check=True) as batched_model:
        assert batched_model.batch_fallback_reason is None
        lp = batched_model.model_log_prob()
        assert lp.shape == (3,)


def test_horseshoe_model_gradients_with_random_scale_parameters():
    torch.manual_seed(9)
    X = torch.randn(15, 3, dtype=torch.float64)
    y = torch.randn(15, dtype=torch.float64)

    with Model() as model_hs:
        X_data = Data("X", X)
        g_scale = RandomParameter("g_scale", HalfNormal(1.0))
        l_scale = RandomParameter("l_scale", HalfNormal(1.0))
        beta = Horseshoe("beta", shape=3, scale=g_scale, local_scale=l_scale)
        ObservedParameter("y", Normal(Linear("eta", X_data, beta), 1.0), y)
    for p in model_hs.params.values():
        p.set_unconstrained_value(0.25 * torch.randn_like(p.unconstrained_value))
    _assert_model_gradients_match_autograd(model_hs)

    with Model() as model_rhs:
        X_data = Data("X", X)
        g_scale = RandomParameter("g_scale", HalfNormal(1.0))
        s_scale = RandomParameter("s_scale", HalfNormal(2.0))
        beta = RegularizedHorseshoe("beta", shape=3, scale_global=g_scale, slab_scale=s_scale, slab_df=4.0)
        ObservedParameter("y", Normal(Linear("eta", X_data, beta), 1.0), y)
    for p in model_rhs.params.values():
        p.set_unconstrained_value(0.25 * torch.randn_like(p.unconstrained_value))
    _assert_model_gradients_match_autograd(model_rhs)


def test_horseshoe_normal_invgamma_matches_halfcauchy_marginal():
    from BayesianDLL.Distributions import HalfCauchy
    from BayesianDLL.Distributions._sum_to_zero import _SoftplusHalfNormal

    torch.manual_seed(0)
    shn = _SoftplusHalfNormal()
    z = torch.tensor([-12.0, -2.0, 0.0, 2.0, 12.0], dtype=torch.float64, requires_grad=True)
    shn._log_prob_unconstrained(z).backward()
    torch.testing.assert_close(shn._log_prob_grad_unconstrained(z.detach()), z.grad)

    n = 15_000
    a = shn.sample(n)
    c = shn.sample(n)
    lam = a / c
    hc = HalfCauchy(1.0)
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        emp_q = torch.quantile(lam, q)
        exact_q = hc.icdf(t(q))
        torch.testing.assert_close(emp_q, exact_q, rtol=0.08, atol=0.08)


def test_regularized_horseshoe_sparse_regression_with_nuts():
    torch.manual_seed(11)
    N, P = 20, 5
    X = torch.randn(N, P, dtype=torch.float64)
    beta_true = t([3.0, -2.5, 0.0, 0.0, 0.0], dtype=torch.float64)
    y = X @ beta_true + 0.4 * torch.randn(N, dtype=torch.float64)

    with Model() as model:
        X_data = Data("X", X)
        beta = RegularizedHorseshoe("beta", shape=P, scale_global=0.2, slab_scale=3.0, slab_df=4.0)
        sigma = RandomParameter("sigma", HalfNormal(1.0))
        eta = Linear("eta", X_data, beta)
        ObservedParameter("y", Normal(eta, sigma), y)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sample(60, 60, n_chains=2, max_depth=4, chain_method="vectorized", model=model, progress_bar=False, seed=42)

    beta_mean = result["beta"].reshape(-1, P).mean(0)

    # Active signals recovered, null coefficients shrunk close to zero
    assert abs(beta_mean[0].item() - 3.0) < 0.6
    assert abs(beta_mean[1].item() + 2.5) < 0.6
    assert float(beta_mean[2:].abs().max()) < 0.45
