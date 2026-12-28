"""Tests for DAG forward memoization, unified Exp/Log/Sigmoid blocks, new math blocks, Index 0-D, and model.evaluate."""

import pytest
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Deterministic import Clamp, Cos, Exp, Log, LogSoftmax, Mean, SiLU, Sigmoid, Sin
from BayesianDLL.Distributions import Normal
from BayesianDLL.Samplers import sample
from BayesianDLL.Variational import Group, Guide, VariationalParameter, bbvi, find_map


torch.set_default_dtype(torch.float64)


def test_forward_memoization_evaluates_diamond_dag_once():
    """A shared deterministic node feeding multiple branches is evaluated once inside _cached_forward."""
    eval_counts = {"h": 0}

    class CountingSin(Sin):
        def _compute(self, values):
            eval_counts["h"] += 1
            return super()._compute(values)

    with Model() as model:
        x = RandomParameter("x", Normal(0.0, 1.0), shape=(4,))
        h = CountingSin("h", x)
        # Multiple branches depend on h (diamond DAG)
        a = Exp("a", h)
        b = Cos("b", h)
        c = a + b + h * 2.0
        ObservedParameter("y", Normal(c, 0.5), torch.zeros(4))

    eval_counts["h"] = 0
    _ = model.model_log_prob()
    assert eval_counts["h"] == 1

    # Also verify exact gradients match PyTorch autograd on the diamond DAG
    x_t = x.constrained_value.detach().clone().requires_grad_(True)
    h_t = torch.sin(x_t)
    c_t = torch.exp(h_t) + torch.cos(h_t) + 2.0 * h_t
    ref_lp = (
        torch.distributions.Normal(0.0, 1.0).log_prob(x_t).sum()
        + torch.distributions.Normal(c_t, 0.5).log_prob(torch.zeros(4)).sum()
    )
    (ref_grad,) = torch.autograd.grad(ref_lp, x_t)
    our_grad = model.joint_grad_log_prob()["x"]
    torch.testing.assert_close(our_grad, ref_grad, atol=1e-10, rtol=1e-10)


def test_exp_log_sigmoid_accept_variational_parameters_in_guide():
    torch.manual_seed(0)
    y = torch.randn(20) + 1.5
    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 3.0))
        with plate("obs", len(y)):
            ObservedParameter("y", Normal(mu, 1.0), y)

    with Guide(model) as guide:
        loc_vp = VariationalParameter("loc_vp", torch.zeros(1))
        raw_sd = VariationalParameter("raw_sd", torch.tensor([-0.3]))
        sd = Exp("sd", raw_sd)
        loc_shift = Sigmoid("shift", VariationalParameter("raw_shift", torch.zeros(1)))
        loc_log = Log("log_pos", Exp("pos", loc_vp))
        RandomParameter("mu", Normal(loc_log + loc_shift, sd))

    history = bbvi(model, guide, n_samples=2, epochs=40, lr=0.05, verbose=False)
    assert len(history) == 40
    assert torch.isfinite(torch.tensor(history)).all()


def test_new_math_blocks_grads_match_autograd_and_batched():
    torch.manual_seed(0)
    with Model() as model:
        x = RandomParameter("x", Normal(0.0, 1.0), shape=(3, 4), initial_value=torch.randn(3, 4) * 0.5)
        s = Sin("s", x)
        c = Cos("c", x)
        cl = Clamp("cl", s + c, min=-0.8, max=0.8)
        ls = LogSoftmax("ls", cl, dim=-1)
        m = Mean("m", ls, dim=-1)
        ObservedParameter("y", Normal(m, 0.5), torch.zeros(3))

    x_t = x.constrained_value.detach().clone().requires_grad_(True)
    cl_t = torch.clamp(torch.sin(x_t) + torch.cos(x_t), min=-0.8, max=0.8)
    m_t = torch.nn.functional.log_softmax(cl_t, dim=-1).mean(dim=-1)
    ref_lp = (
        torch.distributions.Normal(0.0, 1.0).log_prob(x_t).sum()
        + torch.distributions.Normal(m_t, 0.5).log_prob(torch.zeros(3)).sum()
    )
    (ref_grad,) = torch.autograd.grad(ref_lp, x_t)
    torch.testing.assert_close(model.model_log_prob(), ref_lp.detach(), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(model.joint_grad_log_prob()["x"], ref_grad, atol=1e-10, rtol=1e-10)

    # Batched evaluation parity
    x_batch = torch.randn(3, 3, 4) * 0.4
    with model.batched(3, values={"x": x_batch}):
        batched_lp = model.model_log_prob()
        batched_g = model.joint_grad_log_prob()["x"]
    for i in range(3):
        with model.temporarily_set("x", x_batch[i]):
            torch.testing.assert_close(batched_lp[i], model.model_log_prob(), atol=1e-10, rtol=1e-10)
            torch.testing.assert_close(batched_g[i], model.joint_grad_log_prob()["x"], atol=1e-10, rtol=1e-10)


def test_index_scalar_zero_dim_forward_and_grad():
    with Model() as model:
        v = RandomParameter("v", Normal(0.0, 1.0), shape=(3,), initial_value=torch.tensor([0.5, -0.2, 1.1]))
        first = v[0]
        ObservedParameter("y", Normal(first, 0.5), torch.tensor(0.3))

    assert first.constrained_value.shape == ()
    torch.testing.assert_close(first.constrained_value, torch.tensor(0.5))
    v_t = v.constrained_value.detach().clone().requires_grad_(True)
    ref_lp = (
        torch.distributions.Normal(0.0, 1.0).log_prob(v_t).sum()
        + torch.distributions.Normal(v_t[0], 0.5).log_prob(torch.tensor(0.3))
    )
    (ref_grad,) = torch.autograd.grad(ref_lp, v_t)
    torch.testing.assert_close(model.joint_grad_log_prob()["v"], ref_grad, atol=1e-10, rtol=1e-10)


def test_model_evaluate_point_trace_and_data_override():
    torch.manual_seed(0)
    X_train = torch.linspace(-2.0, 2.0, 20).unsqueeze(-1)
    y_train = 0.5 + 1.5 * X_train.squeeze(-1) + 0.1 * torch.randn(20)

    with Model() as model:
        x_in = Data("x_in", X_train, event_ndim=1)
        W = RandomParameter("W", Normal(0.0, 2.0), shape=(1, 4), initial_value=0.3 * torch.randn(1, 4))
        b = RandomParameter("b", Normal(0.0, 2.0), shape=(4,), initial_value=torch.zeros(4))
        w_out = RandomParameter("w_out", Normal(0.0, 2.0), shape=(4,), initial_value=0.2 * torch.randn(4))
        h = SiLU("h", x_in @ W + b)
        f = h @ w_out
        with plate("obs", x_in):
            ObservedParameter("y", Normal(f, 0.2), y_train)

    map_res = find_map(model, lr=0.05, epochs=40, verbose=False)
    X_test = torch.linspace(-3.0, 3.0, 15).unsqueeze(-1)

    # 1. Single node with MAPResult + temporary Data override (original Data untouched!)
    f_map = model.evaluate(f, map_res, data={x_in: X_test})
    assert f_map.shape == (15,)
    torch.testing.assert_close(x_in.value, X_train)
    ref_f = torch.nn.functional.silu(X_test @ map_res["W"] + map_res["b"]) @ map_res["w_out"]
    torch.testing.assert_close(f_map, ref_f, atol=1e-10, rtol=1e-10)

    # 2. Multi-node evaluation on a Guide trace + subsampling n_samples
    guide = Guide(model, default_family="mean_field", init_scale=0.05)
    draws = guide.sample(12, n_chains=2)
    out = model.evaluate(["h", f], draws, data={"x_in": X_test})
    assert out["h"].shape == (2, 12, 15, 4)
    assert out[f.name].shape == (2, 12, 15)

    sub = model.evaluate(f, draws, data={"x_in": X_test}, n_samples=5)
    assert sub.shape == (5, 15)

    # 3. Mixing trace-shaped weights with a point-shaped parameter override
    mixed = model.evaluate(f, {"W": draws["W"], "b": draws["b"], "w_out": map_res["w_out"]}, data={"x_in": X_test})
    assert mixed.shape == (2, 12, 15)
    torch.testing.assert_close(x_in.value, X_train)


def test_exact_gp_predictive_return_moments_dense_and_sparse():
    from BayesianDLL.GP import ConstantMean, ExactGP, RBF
    from BayesianDLL.GP._process import stable_cholesky

    torch.manual_seed(0)
    x_train = torch.linspace(0.0, 1.0, 14, dtype=torch.float64)
    y_train = torch.sin(4.0 * x_train) + 0.05 * torch.randn(14, dtype=torch.float64)
    x_test = torch.linspace(-0.1, 1.1, 10, dtype=torch.float64)

    # 1. Dense ExactGP: exact Cholesky reference parity + observation_noise
    with Model() as dense_model:
        x_in = Data("x_in", x_train)
        ls = Exp("ls", RandomParameter("log_ls", Normal(-1.0, 0.5), initial_value=torch.tensor([-1.0], dtype=torch.float64)))
        var = Exp("var", RandomParameter("log_var", Normal(0.0, 0.5), initial_value=torch.tensor([0.0], dtype=torch.float64)))
        c = RandomParameter("c", Normal(0.0, 1.0), initial_value=torch.tensor([0.2], dtype=torch.float64))
        gp = ExactGP("gp", x_in, RBF(ls, var), noise_variance=0.04, mean=ConstantMean(c))
        ObservedParameter("y", gp, y_train)

    means, covs = gp.predictive(None, y_train, x_test, return_moments=True)
    assert means.shape == (1, 10)
    assert covs.shape == (1, 10, 10)
    torch.testing.assert_close(covs[0], covs[0].T, atol=1e-12, rtol=1e-12)

    # Verify against closed-form Gaussian GP equations
    k = RBF(ls.constrained_value, var.constrained_value)
    K_xx = k(x_train, x_train) + 0.04 * torch.eye(14, dtype=torch.float64)
    K_xs = k(x_train, x_test)
    K_ss = k(x_test, x_test)
    L = stable_cholesky(K_xx, jitter=gp.jitter)
    ref_mean = c.constrained_value + K_xs.T @ torch.cholesky_solve((y_train - c.constrained_value).unsqueeze(-1), L).squeeze(-1)
    ref_cov = K_ss - K_xs.T @ torch.cholesky_solve(K_xs, L)
    torch.testing.assert_close(means[0], ref_mean, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(covs[0], ref_cov, atol=1e-10, rtol=1e-10)

    # Extra observation_noise adds cleanly to diagonal
    means_n, covs_n = gp.predictive(None, y_train, x_test, observation_noise=0.25, return_moments=True)
    torch.testing.assert_close(means_n, means, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(covs_n[0], covs[0] + 0.25 * torch.eye(10, dtype=torch.float64), atol=1e-12, rtol=1e-12)

    # 2. Sparse ExactGP (single-output and multi-output)
    z_ind = torch.linspace(0.0, 1.0, 6, dtype=torch.float64)
    with Model() as sparse_model:
        sx = Data("sx", x_train)
        sgp = ExactGP("sgp", sx, RBF(0.3, 1.0), noise_variance=0.04, inducing_points=z_ind, method="vfe")
        ObservedParameter("y", sgp, y_train)
    s_means, s_covs = sgp.predictive(None, y_train, x_test, return_moments=True)
    assert s_means.shape == (1, 10)
    assert s_covs.shape == (1, 10, 10)
    # Match empirical moments of draws
    s_draws = sgp.predictive(None, y_train, x_test, n_samples=4000)[0]
    torch.testing.assert_close(s_draws.mean(0), s_means[0], atol=0.05, rtol=0.05)

    y_multi = torch.stack([y_train, -y_train], dim=0)
    with Model() as multi_model:
        mx = Data("mx", x_train)
        mgp = ExactGP("mgp", mx, RBF(0.3, 1.0), noise_variance=0.04, inducing_points=z_ind, method="vfe", n_outputs=2)
        ObservedParameter("y", mgp, y_multi)
    m_means, m_covs = mgp.predictive(None, y_multi, x_test, return_moments=True)
    assert m_means.shape == (1, 2, 10)
    assert m_covs.shape == (1, 2, 10, 10)
    torch.testing.assert_close(m_means[0, 0], -m_means[0, 1], atol=1e-10, rtol=1e-10)


def test_fused_distribution_and_model_log_prob_and_grad_parity():
    from BayesianDLL.Distributions import (
        Bernoulli,
        HalfNormal,
        Laplace,
        LogNormal,
        MultivariateNormal,
        Poisson,
        StudentT,
    )
    from BayesianDLL.GP import ConstantMean, ExactGP, RBF

    torch.manual_seed(0)

    # 1. Fused distribution hooks match separate log_pdf / log_pdf_grad / log_pdf_param_grads exactly
    x = torch.tensor([0.4, 1.3, 2.2], dtype=torch.float64)
    for dist in [
        Normal(0.5, 1.7),
        Normal(torch.tensor([0.1, 0.2, 0.3], dtype=torch.float64), torch.tensor([0.7, 1.2, 2.0], dtype=torch.float64)),
        HalfNormal(1.8),
        HalfNormal(torch.tensor([0.8, 1.5, 2.1], dtype=torch.float64)),
        LogNormal(0.2, 0.9),
        Laplace(-0.3, 1.4),
        StudentT(4.5, 0.2, 1.3),
    ]:
        lp, gx = dist.log_pdf_and_grad(x)
        torch.testing.assert_close(lp, dist.log_pdf(x), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(gx, dist.log_pdf_grad(x), atol=1e-12, rtol=1e-12)

        lp2, pg = dist.log_pdf_and_param_grads(x)
        torch.testing.assert_close(lp2, dist.log_pdf(x), atol=1e-12, rtol=1e-12)
        ref_pg = dist.log_pdf_param_grads(x)
        for k, v in ref_pg.items():
            torch.testing.assert_close(pg[k], v, atol=1e-12, rtol=1e-12)

        z = dist.transform.forward(x)
        ul, ug = dist._log_prob_and_grad_unconstrained(z)
        torch.testing.assert_close(ul, dist._log_prob_unconstrained(z), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(ug, dist._log_prob_grad_unconstrained(z), atol=1e-12, rtol=1e-12)

    # MultivariateNormal + discrete Bernoulli / Poisson
    L = torch.tensor([[1.2, 0.0], [0.4, 0.9]], dtype=torch.float64)
    mvn = MultivariateNormal(torch.tensor([0.2, -0.5], dtype=torch.float64), scale_tril=L)
    xv = torch.tensor([0.7, -0.1], dtype=torch.float64)
    lp, gx = mvn.log_pdf_and_grad(xv)
    torch.testing.assert_close(lp, mvn.log_pdf(xv), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(gx, mvn.log_pdf_grad(xv), atol=1e-12, rtol=1e-12)
    lp2, pg = mvn.log_pdf_and_param_grads(xv)
    torch.testing.assert_close(lp2, mvn.log_pdf(xv), atol=1e-12, rtol=1e-12)
    for k, v in mvn.log_pdf_param_grads(xv).items():
        torch.testing.assert_close(pg[k], v, atol=1e-12, rtol=1e-12)

    for dist, obs in [
        (Bernoulli(logits=torch.tensor([-0.4, 0.8, 1.1], dtype=torch.float64)), torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)),
        (Bernoulli(probs=torch.tensor([0.3, 0.7, 0.6], dtype=torch.float64)), torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)),
        (Poisson(torch.tensor([1.2, 3.4, 0.8], dtype=torch.float64)), torch.tensor([1.0, 4.0, 0.0], dtype=torch.float64)),
    ]:
        lp, pg = dist.log_pdf_and_param_grads(obs)
        torch.testing.assert_close(lp, dist.log_pdf(obs), atol=1e-12, rtol=1e-12)
        for k, v in dist.log_pdf_param_grads(obs).items():
            torch.testing.assert_close(pg[k], v, atol=1e-12, rtol=1e-12)

    # 2. Model.log_prob_and_grad matches model_log_prob + joint_grad_log_prob (unbatched & batched, hierarchical & ExactGP)
    xg = torch.linspace(0.0, 2.0, 12, dtype=torch.float64)
    yg = torch.sin(xg) + 0.1 * torch.randn(12, dtype=torch.float64)
    with Model() as hier_model:
        mu = RandomParameter("mu", Normal(0.0, 3.0))
        tau = RandomParameter("tau", HalfNormal(2.0))
        with plate("g", 12):
            alpha = RandomParameter("alpha", Normal(mu, tau), shape=())
            ObservedParameter("y", Normal(alpha, 0.3), yg)

    lp, grads = hier_model.log_prob_and_grad()
    torch.testing.assert_close(lp, hier_model.model_log_prob(), atol=1e-12, rtol=1e-12)
    ref_grads = hier_model.joint_grad_log_prob()
    for name in ref_grads:
        torch.testing.assert_close(grads[name], ref_grads[name], atol=1e-12, rtol=1e-12)

    with hier_model.batch(3):
        lp_b, grads_b = hier_model.log_prob_and_grad()
        torch.testing.assert_close(lp_b, hier_model.model_log_prob(), atol=1e-12, rtol=1e-12)
        ref_grads_b = hier_model.joint_grad_log_prob()
        for name in ref_grads_b:
            torch.testing.assert_close(grads_b[name], ref_grads_b[name], atol=1e-12, rtol=1e-12)

    with Model() as gp_model:
        xi = Data("x", xg)
        ls = Exp("ls", RandomParameter("log_ls", Normal(-0.5, 0.5), initial_value=torch.tensor([-0.5], dtype=torch.float64)))
        var = Exp("var", RandomParameter("log_var", Normal(0.0, 0.5), initial_value=torch.tensor([0.0], dtype=torch.float64)))
        c = RandomParameter("c", Normal(0.0, 1.0), initial_value=torch.tensor([0.1], dtype=torch.float64))
        ObservedParameter("y", ExactGP("gp", xi, RBF(ls, var), noise_variance=0.05, mean=ConstantMean(c)), yg)

    lp_gp, g_gp = gp_model.log_prob_and_grad()
    torch.testing.assert_close(lp_gp, gp_model.model_log_prob(), atol=1e-12, rtol=1e-12)
    ref_gp = gp_model.joint_grad_log_prob()
    for name in ref_gp:
        torch.testing.assert_close(g_gp[name], ref_gp[name], atol=1e-12, rtol=1e-12)


def test_compiled_evaluator_parity_dynamic_inputs_and_fallback():
    from BayesianDLL import Data, DeterministicParameter, Model, ObservedParameter, RandomParameter
    from BayesianDLL.Deterministic import SiLU
    from BayesianDLL.Distributions import HalfNormal, Normal
    from BayesianDLL.Samplers._vectorized import VectorizedBlock
    from BayesianDLL.TimeSeries import SARIMA
    from BayesianDLL._compiled import CompiledEvaluator

    torch.manual_seed(0)
    X1 = torch.randn(20, 2)
    y1 = torch.sin(X1[:, 0]) + 0.2 * X1[:, 1]
    with Model() as m:
        xd = Data("X", X1)
        w1 = RandomParameter("w1", Normal(0.0, 1.0), shape=(2, 6))
        b1 = RandomParameter("b1", Normal(0.0, 1.0), shape=(6,))
        w2 = RandomParameter("w2", Normal(0.0, 1.0), shape=(6,))
        b2 = RandomParameter("b2", Normal(0.0, 1.0))
        h = SiLU("h", xd @ w1 + b1)
        mu = h @ w2 + b2
        sigma = RandomParameter("sigma", HalfNormal(1.0))
        obs = ObservedParameter("y", Normal(mu, sigma), y1)

    m.compile()
    # 1. Batched packed compiled evaluator matches eager and tracks Data.set_value & obs updates
    with m.batched(3):
        blk = VectorizedBlock(m, list(m.params), "nuts")
        th = torch.randn(3, blk.total_dim) * 0.3
        # Preserve global RNG across compilation
        torch.manual_seed(999)
        expected_rand = torch.randn(5)
        torch.manual_seed(999)
        comp = CompiledEvaluator(
            m, blk.param_names, blk._random_terms, blk._observed_terms,
            nodes=blk._grad_nodes, packed=True, slices=blk.slices, batched=True,
        )
        res = comp(th)
        assert res is not None
        after_rand = torch.randn(5)
        torch.testing.assert_close(after_rand, expected_rand)

        # Update Data & Observed values with same shape -> must reflect new data without re-tracing!
        X2 = torch.randn(20, 2)
        y2 = torch.randn(20)
        xd.set_value(X2)
        obs.observed_values = y2
        res2 = comp(th)
        assert res2 is not None
        blk.unpack_and_set(th)
        lp_ref, g_ref_dict = m._value_and_grad_of_terms(
            blk.param_names, blk._random_terms, blk._observed_terms, nodes=blk._grad_nodes
        )
        g_ref = torch.cat([g_ref_dict[n].reshape(3, -1) for n in blk.param_names], dim=1)
        torch.testing.assert_close(res2[0], lp_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(res2[1], g_ref, atol=1e-5, rtol=1e-5)

        # Multi-block: external parameter updated outside block must NOT be frozen!
        blk_sub = VectorizedBlock(m, ["w1", "b1", "w2", "b2"], "nuts")
        comp_sub = CompiledEvaluator(
            m, blk_sub.param_names, blk_sub._random_terms, blk_sub._observed_terms,
            nodes=blk_sub._grad_nodes, packed=True, slices=blk_sub.slices, batched=True,
        )
        th_sub = torch.randn(3, blk_sub.total_dim) * 0.2
        r_a = comp_sub(th_sub)
        assert r_a is not None
        # Move external parameter sigma
        m.params["sigma"].set_unconstrained_value(torch.tensor([0.5, -0.4, 0.9]))
        r_b = comp_sub(th_sub)
        assert r_b is not None
        blk_sub.unpack_and_set(th_sub)
        lp_ref_b, g_ref_b = m._value_and_grad_of_terms(
            blk_sub.param_names, blk_sub._random_terms, blk_sub._observed_terms, nodes=blk_sub._grad_nodes
        )
        g_ref_b_flat = torch.cat([g_ref_b[n].reshape(3, -1) for n in blk_sub.param_names], dim=1)
        torch.testing.assert_close(r_b[0], lp_ref_b, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(r_b[1], g_ref_b_flat, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(r_a[0], r_b[0])

    # 2. Custom Python data-dependent branch must fail parity check and cleanly fall back (return None)
    with Model() as m_branch:
        x = RandomParameter("x", Normal(0.0, 1.0))
        def branch_fn(v):
            return 2.0 * v if float(v.item()) >= 0.0 else -3.0 * v
        def branch_vjp(g, v):
            return {"x": (2.0 if float(v.item()) >= 0.0 else -3.0) * g}
        d = DeterministicParameter("d", branch_fn, [x], vjp_func=branch_vjp)
        ObservedParameter("y", Normal(d, 1.0), torch.tensor(0.5))
    m_branch.compile()
    comp_b = CompiledEvaluator(
        m_branch, ["x"], list(m_branch.params.values()), list(m_branch.observed_params.values()),
        packed=False, batched=False,
    )
    assert comp_b(torch.tensor(0.3)) is None

    # 3. SARIMA skips tracing upfront cleanly
    with Model() as m_ts:
        ar = RandomParameter("ar", Normal(0.0, 0.3))
        sc = RandomParameter("sc", HalfNormal(1.0))
        ObservedParameter("y", SARIMA(ar=ar, scale=sc), torch.randn(30))
    m_ts.compile()
    comp_ts = CompiledEvaluator(
        m_ts, ["ar", "sc"], list(m_ts.params.values()), list(m_ts.observed_params.values()),
        packed=False, batched=False,
    )
    assert comp_ts._disabled is True
    assert comp_ts(torch.tensor(0.1), torch.tensor(0.0)) is None

    # 4. Data-backed ObservedParameter must keep its Data link after compilation & condition()
    x_a = torch.linspace(-1.0, 1.0, 12, dtype=torch.float64)
    y_a = 1.5 + 2.0 * x_a
    with Model() as m_cond:
        xd_c = Data("x", x_a)
        yd_c = Data("y", y_a)
        a_p = RandomParameter("a", Normal(0.0, 3.0))
        b_p = RandomParameter("b", Normal(0.0, 3.0))
        ObservedParameter("y_obs", Normal(a_p + b_p * xd_c, 0.5), yd_c)
    m_cond.compile()
    with m_cond.batched(2):
        blk_c = VectorizedBlock(m_cond, ["a", "b"], "nuts")
        comp_c = CompiledEvaluator(
            m_cond, blk_c.param_names, blk_c._random_terms, blk_c._observed_terms,
            nodes=blk_c._grad_nodes, packed=True, slices=blk_c.slices, batched=True,
        )
        assert comp_c(torch.zeros(2, 2, dtype=torch.float64)) is not None
    # Original Data link must be intact and conditioning on a different dataset size must work
    assert isinstance(m_cond.observed_params["y_obs"]._observed_values, Data)
    x_b = torch.linspace(-2.0, 2.0, 7, dtype=torch.float64)
    y_b = -0.5 + 0.8 * x_b
    m_new = m_cond.condition(x=x_b, y=y_b)
    lp_new, g_new = m_new.log_prob_and_grad()
    assert torch.isfinite(lp_new) and all(torch.isfinite(v).all() for v in g_new.values())


def test_tier3_fused_distributions_kernels_and_batched_elbo():
    from BayesianDLL import Model, ObservedParameter, RandomParameter
    from BayesianDLL.Distributions import (
        Beta, Categorical, Cauchy, Dirichlet, Exponential, Gamma, HalfCauchy,
        HalfNormal, LKJCholesky, NegativeBinomial, Normal, Weibull,
    )
    from BayesianDLL.GP import Matern, Matern32, Matern52, Periodic, RBF, RationalQuadratic
    from BayesianDLL.Variational import Guide
    from BayesianDLL.Variational._ELBO import estimate_elbo
    import BayesianDLL._compiled as comp

    # 1. All newly fused continuous & discrete distributions
    cont_cases = [
        (Beta(2.3, 1.7), torch.tensor([0.2, 0.7], dtype=torch.float64)),
        (Exponential(1.8), torch.tensor([0.3, 1.5], dtype=torch.float64)),
        (Gamma(2.5, 1.3), torch.tensor([0.4, 2.1], dtype=torch.float64)),
        (HalfCauchy(1.5), torch.tensor([0.2, 3.0], dtype=torch.float64)),
        (Cauchy(0.4, 1.2), torch.tensor([-0.5, 2.0], dtype=torch.float64)),
        (Weibull(1.7, 2.3), torch.tensor([0.5, 1.9], dtype=torch.float64)),
        (Dirichlet(torch.tensor([1.5, 2.5, 0.8, 3.0], dtype=torch.float64)),
         torch.tensor([0.2, 0.3, 0.1, 0.4], dtype=torch.float64)),
        (LKJCholesky(4, eta=2.3),
         LKJCholesky(4, eta=2.3).transform.inverse(torch.tensor([0.3, -0.4, 0.2, 0.5, -0.1, 0.6], dtype=torch.float64))),
    ]
    for dist, x in cont_cases:
        lp, gx = dist.log_pdf_and_grad(x)
        torch.testing.assert_close(lp, dist.log_pdf(x), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(gx, dist.log_pdf_grad(x), atol=1e-12, rtol=1e-12)
        lp2, pg = dist.log_pdf_and_param_grads(x)
        torch.testing.assert_close(lp2, dist.log_pdf(x), atol=1e-12, rtol=1e-12)
        for k, v in dist.log_pdf_param_grads(x).items():
            torch.testing.assert_close(pg[k], v, atol=1e-12, rtol=1e-12)
        z = dist.transform.forward(x)
        ul, ug = dist._log_prob_and_grad_unconstrained(z)
        torch.testing.assert_close(ul, dist._log_prob_unconstrained(z), atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(ug, dist._log_prob_grad_unconstrained(z), atol=1e-12, rtol=1e-12)

    disc_cases = [
        (NegativeBinomial(total_count=3.5, logits=torch.tensor([-0.3, 0.7], dtype=torch.float64)),
         torch.tensor([0.0, 4.0], dtype=torch.float64)),
        (NegativeBinomial(total_count=3.5, probs=torch.tensor([0.3, 0.6], dtype=torch.float64)),
         torch.tensor([1.0, 2.0], dtype=torch.float64)),
        (Categorical(logits=torch.tensor([[0.2, -0.5, 1.1], [-0.3, 0.4, 0.0]], dtype=torch.float64)),
         torch.tensor([2, 0])),
        (Categorical(probs=torch.tensor([[0.2, 0.5, 0.3], [0.1, 0.2, 0.7]], dtype=torch.float64)),
         torch.tensor([1, 2])),
    ]
    for dist, x in disc_cases:
        lp, pg = dist.log_pdf_and_param_grads(x)
        torch.testing.assert_close(lp, dist.log_pdf(x), atol=1e-12, rtol=1e-12)
        for k, v in dist.log_pdf_param_grads(x).items():
            torch.testing.assert_close(pg[k], v, atol=1e-12, rtol=1e-12)

    # 2. Fused GP kernels (spatial & spectral)
    torch.manual_seed(0)
    x1 = torch.randn(2, 8, 2, dtype=torch.float64)
    x2 = torch.randn(2, 6, 2, dtype=torch.float64)
    freqs = torch.linspace(0.1, 2.0, 10, dtype=torch.float64).reshape(5, 2)
    with Model() as km:
        ls = RandomParameter("ls", HalfNormal(1.0), shape=(2,))
        var = RandomParameter("var", HalfNormal(1.0))
        per = RandomParameter("per", HalfNormal(1.0))
        alp = RandomParameter("alp", HalfNormal(1.0))
        ls2 = RandomParameter("ls2", HalfNormal(1.0))
        var2 = RandomParameter("var2", HalfNormal(1.0))
    pv = {
        "ls": torch.tensor([[0.7, 1.2], [1.1, 0.5]], dtype=torch.float64),
        "var": torch.tensor([[1.3], [0.8]], dtype=torch.float64),
        "per": torch.tensor([[2.1], [1.4]], dtype=torch.float64),
        "alp": torch.tensor([[1.7], [0.9]], dtype=torch.float64),
        "ls2": torch.tensor([[0.9], [1.5]], dtype=torch.float64),
        "var2": torch.tensor([[0.6], [1.2]], dtype=torch.float64),
    }
    for k in [
        RBF(ls, var), Periodic(ls, var, per), Matern(ls, var, nu=0.5),
        Matern32(ls, var), Matern52(ls, var), RationalQuadratic(ls, var, alp),
        RBF(ls, var) + Matern32(ls2, var2), RBF(ls, var) * Periodic(ls2, var2, per),
    ]:
        c1, d1 = k.batch_evaluate_and_derivatives(x1, x2, pv)
        torch.testing.assert_close(c1, k.batch_evaluate(x1, x2, pv), atol=1e-12, rtol=1e-12)
        d0 = k.batch_derivatives(x1, x2, pv)
        for n in d0:
            torch.testing.assert_close(d1[n], d0[n], atol=1e-12, rtol=1e-12)
    for k in [RBF(ls, var), Matern52(ls, var), RBF(ls, var) + Matern32(ls2, var2)]:
        s1, sd1 = k.batch_spectral_density_and_derivatives(freqs, pv)
        torch.testing.assert_close(s1, k.batch_spectral_density(freqs, pv), atol=1e-12, rtol=1e-12)
        sd0 = k.batch_spectral_density_derivatives(freqs, pv)
        for n in sd0:
            torch.testing.assert_close(sd1[n], sd0[n], atol=1e-12, rtol=1e-12)

    # 3. Batched n_samples > 1 estimate_elbo matches sequential eager identically
    torch.manual_seed(0)
    X = torch.randn(25, 3)
    y = X @ torch.tensor([0.5, -1.0, 0.3]) + 0.2 * torch.randn(25)
    with Model() as vm:
        w = RandomParameter("w", Normal(0.0, 2.0), shape=(3,))
        sigma = RandomParameter("sigma", HalfNormal(1.0))
        ObservedParameter("y", Normal(X @ w, sigma), y)
    guide = Guide(vm, default_family="mean_field")
    pieces = guide.validate(vm)
    # Warm up so batched evaluator compiles on call 2
    estimate_elbo(vm, pieces, n_samples=4)
    torch.manual_seed(42)
    elbo_batched, grads_batched = estimate_elbo(vm, pieces, n_samples=4)
    assert any(k[0] == "elbo_batched" for k in vm._compiled_evaluators)
    # Compare against eager (compilation disabled) with identical seed
    orig = comp._is_traceable_model
    try:
        comp._is_traceable_model = lambda *a, **k: False
        vm._compiled_evaluators.clear()
        torch.manual_seed(42)
        elbo_eager, grads_eager = estimate_elbo(vm, pieces, n_samples=4)
    finally:
        comp._is_traceable_model = orig
    torch.testing.assert_close(elbo_batched, elbo_eager, atol=1e-5, rtol=1e-5)
    for k in grads_eager:
        torch.testing.assert_close(grads_batched[k], grads_eager[k], atol=1e-5, rtol=1e-5)
