"""Tests for model-node operator overloading and neural/model deterministic blocks.

All gradients, VJPs, and batched VJPs are verified against ``torch.autograd.grad``
(used exclusively inside tests as an oracle).
"""

import pytest
import torch
import torch.nn.functional as F

from BayesianDLL import (
    Data,
    DeterministicParameter,
    Group,
    Guide,
    Model,
    ObservedParameter,
    RandomParameter,
    VariationalParameter,
    plate,
)
from BayesianDLL.Deterministic import (
    GELU,
    LayerNorm,
    Power,
    ReLU,
    Reshape,
    SiLU,
    Softplus,
    Transpose,
)
import BayesianDLL.Deterministic as Det
from BayesianDLL.Distributions import Bernoulli, HalfNormal, Normal
from BayesianDLL.Distributions.Transforms import LogTransform
from BayesianDLL.Variational import bbvi, elbo


# ----------------------------------------------------------------- helpers
def _randomize(model, scale=0.6):
    for parameter in model.params.values():
        parameter.set_unconstrained_value(scale * torch.randn_like(parameter.unconstrained_value))


def _autograd_grads(model):
    names = list(model.params)
    leaves = {
        name: model.params[name].unconstrained_value.detach().clone().requires_grad_(True)
        for name in names
    }
    with model.temporarily_set_many(leaves):
        log_prob = model.model_log_prob()
        grads = torch.autograd.grad(log_prob, [leaves[name] for name in names], allow_unused=True)
    return {
        name: torch.zeros_like(leaves[name]) if grad is None else grad
        for name, grad in zip(names, grads)
    }


def _assert_unbatched_grads_match(model):
    _randomize(model)
    expected = _autograd_grads(model)
    actual = model.joint_grad_log_prob()
    assert actual.keys() == expected.keys()
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], msg=f"unbatched grad of {name}")


def _assert_batched_grads_match(model, n_chains=3, check_node=None):
    values = {
        name: 0.6 * torch.randn((n_chains, *p.unconstrained_value.shape), dtype=p.unconstrained_value.dtype)
        for name, p in model.params.items()
    }
    expected_lp = []
    expected_grads = {name: [] for name in values}
    expected_nodes = []
    for chain in range(n_chains):
        leaves = {name: val[chain].clone().requires_grad_(True) for name, val in values.items()}
        with model.temporarily_set_many(leaves):
            lp = model.model_log_prob()
            grads = torch.autograd.grad(lp, list(leaves.values()), allow_unused=True)
            if check_node is not None:
                expected_nodes.append(check_node.constrained_value.detach().clone())
        expected_lp.append(lp.detach())
        for name, grad in zip(leaves, grads):
            expected_grads[name].append(torch.zeros_like(leaves[name]) if grad is None else grad)

    with model.batched(n_chains, values=values):
        assert model._batch_mode == "tensor", model.batch_fallback_reason
        batched_lp = model.model_log_prob()
        batched_grads = model.joint_grad_log_prob(list(values))
        batched_node = check_node.constrained_value.clone() if check_node is not None else None

    torch.testing.assert_close(batched_lp, torch.stack(expected_lp))
    if check_node is not None:
        torch.testing.assert_close(batched_node, torch.stack(expected_nodes))
    for name in values:
        torch.testing.assert_close(batched_grads[name], torch.stack(expected_grads[name]), msg=f"batched grad of {name}")


def _normal(name, shape=()):
    return RandomParameter(name, Normal(0.0, 1.0), shape=shape)


def _observe(name, loc, sigma=0.8):
    with torch.no_grad():
        shape = torch.as_tensor(loc.constrained_value).shape
    return ObservedParameter(name, Normal(loc, sigma), torch.randn(shape, dtype=torch.float64))


# ----------------------------------------------------------------- exports
def test_deterministic_exports():
    for cls_name in ("Power", "ReLU", "GELU", "SiLU", "LayerNorm", "Reshape", "Transpose"):
        assert cls_name in Det.__all__
        assert hasattr(Det, cls_name)


# ----------------------------------------------------------------- operator overloading
def test_arithmetic_operators_forward_and_reverse():
    torch.manual_seed(0)
    x_data = torch.randn(3, 4, dtype=torch.float64)
    with Model() as model:
        x = Data("x", x_data)
        a = _normal("a", (3, 1))
        b = _normal("b", (4,))
        c = RandomParameter("c", HalfNormal(1.0), shape=(3, 4))
        expr = ((2.0 + a) - (b - 1.5)) * (-a) / (3.0 / (c + 0.5))
        obs = _observe("obs", expr + x)
        # ObservedParameter also supports operators
        derived = obs - expr
        assert isinstance(derived, DeterministicParameter)

    with torch.no_grad():
        av, bv, cv = a.constrained_value, b.constrained_value, c.constrained_value
        expected = ((2.0 + av) - (bv - 1.5)) * (-av) / (3.0 / (cv + 0.5))
    torch.testing.assert_close(expr.constrained_value, expected)
    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=expr)


def test_power_operator_and_block_edge_cases():
    torch.manual_seed(1)
    with Model() as model:
        a = _normal("a", (4,))
        b = RandomParameter("b", HalfNormal(1.0), shape=(4,))
        c = RandomParameter("c", HalfNormal(1.0), shape=(4,))
        sq = a ** 2
        zero_exp = a ** 0
        pos_pow = b ** c
        rev_pow = 2.5 ** a
        direct = Power("direct", b, 0.5)
        out = sq + zero_exp + pos_pow + rev_pow + direct
        _observe("y", out)

    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=out)

    # Zero base edge cases in direct vjp
    with Model():
        base = _normal("base", (3,))
        exp = _normal("exp", (3,))
        p = Power("p", base, exp)

    z = torch.tensor([0.0, 0.0, 2.0], dtype=torch.float64)
    e = torch.tensor([0.0, 2.0, 3.0], dtype=torch.float64)
    cot = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    grads = p.vjp(cot, [z, e])
    zb = z.clone().requires_grad_(True)
    eb = e.clone().requires_grad_(True)
    ref_b, ref_e = torch.autograd.grad((zb ** eb).sum(), (zb, eb))
    torch.testing.assert_close(grads["base"], ref_b)
    torch.testing.assert_close(grads["exp"], ref_e)


@pytest.mark.parametrize(
    "shape_a, shape_b",
    [
        ((6, 3), (3,)),       # (N, D) @ (D,) -> (N,)
        ((6, 1), (1,)),       # (N, 1) @ (1,) -> (N,)
        ((6, 3), (3, 2)),     # (N, D) @ (D, K) -> (N, K)
        ((3,), (3, 4)),       # (D,) @ (D, K) -> (K,)
        ((4,), (4,)),         # (D,) @ (D,) -> ()
        ((2, 4, 3), (3,)),       # (2, N, D) @ (D,)
        ((2, 4, 3), (2, 3, 2)),  # (2, N, D) @ (2, D, K)
    ],
)
def test_matmul_operator_shapes_unbatched_and_batched(shape_a, shape_b):
    torch.manual_seed(2)
    with Model() as model:
        a = _normal("a", shape_a)
        b = _normal("b", shape_b)
        prod = a @ b
        _observe("y", prod)
    torch.testing.assert_close(prod.constrained_value, a.constrained_value @ b.constrained_value)
    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=prod)


def test_matmul_operator_with_data_and_mixed_dtypes():
    torch.manual_seed(3)
    x_f32 = torch.randn(5, 3, dtype=torch.float32)
    x_int = torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int64)
    with Model() as model:
        X = Data("X", x_f32)
        Xi = Data("Xi", x_int)
        w = _normal("w", (3,))
        b = _normal("b", (1,))
        w2 = _normal("w2", (2,))
        pred = X @ w + b
        pred2 = Xi @ w2
        _observe("y1", pred)
        _observe("y2", pred2)
    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=pred)

    # Tensor @ node (__rmatmul__)
    with Model() as model2:
        w = _normal("w", (3, 2))
        y = x_f32 @ w
        _observe("obs", y)
    _assert_unbatched_grads_match(model2)
    _assert_batched_grads_match(model2, check_node=y)


def test_index_operator_slices_tuples_ellipsis_and_repeated():
    torch.manual_seed(4)
    with Model() as model:
        x = _normal("x", (4, 5, 3))
        idx_data = Data("idx", torch.tensor([0, 2, 2, 1]))
        mask = torch.tensor([True, False, True, False])

        s0 = x[0]
        s_neg = x[-1]
        s_slice = x[1:3, ::2, -1]
        s_ell = x[..., 1]
        s_none = x[None, :, 0, :]
        s_fancy = x[:, idx_data, 0]
        s_dup = x[idx_data, idx_data, :]
        s_mask = x[mask]

        _observe("o0", s0)
        _observe("on", s_neg)
        _observe("os", s_slice)
        _observe("oe", s_ell)
        _observe("oN", s_none)
        _observe("of", s_fancy)
        _observe("od", s_dup)
        _observe("om", s_mask)

    xv = x.constrained_value
    iv = idx_data.value
    torch.testing.assert_close(s0.constrained_value, xv[0])
    torch.testing.assert_close(s_neg.constrained_value, xv[-1])
    torch.testing.assert_close(s_slice.constrained_value, xv[1:3, ::2, -1])
    torch.testing.assert_close(s_ell.constrained_value, xv[..., 1])
    torch.testing.assert_close(s_none.constrained_value, xv[None, :, 0, :])
    torch.testing.assert_close(s_fancy.constrained_value, xv[:, iv, 0])
    torch.testing.assert_close(s_dup.constrained_value, xv[iv, iv, :])
    torch.testing.assert_close(s_mask.constrained_value, xv[mask])

    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=s_fancy)


def test_index_operator_with_batched_discrete_random_index():
    torch.manual_seed(5)
    with Model() as model:
        means = _normal("means", (3, 4))
        with plate("obs", 5):
            z = RandomParameter("z", Bernoulli(0.5), shape=(), marginalize=True)
        picked_col = means[:, z]
        picked_row = means[z, 1:3]
        _observe("y1", picked_col)
        _observe("y2", picked_row)

    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=picked_col)


def test_auto_names_multiple_models_and_errors():
    with pytest.raises(RuntimeError, match="active model"):
        vp = VariationalParameter("vp", 1.0)
        _ = vp + 1.0

    with Model() as m1:
        # Pre-occupy _add_0 manually to ensure collision avoidance.
        a = _normal("a", (2,))
        DeterministicParameter("_add_0", lambda v: v, lambda v: {"a": torch.ones_like(v)}, [a])
        b = a + 1.0
        assert b.name == "_add_1"
        with pytest.raises(TypeError):
            _ = a + "invalid"

    with Model() as m2:
        c = _normal("c", (2,))
        d = c + 1.0
        # Counter is per-model, starting at 0 in a new model.
        assert d.name == "_add_0"


# ----------------------------------------------------------------- NN blocks
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_relu_gelu_silu_forward_vjp_and_batched(approximate):
    torch.manual_seed(6)
    with Model() as model:
        x = _normal("x", (3, 4))
        r = ReLU("r", x)
        g = GELU("g", x, approximate=approximate)
        s = SiLU("s", x)
        out = r + g + s
        _observe("y", out)

    xv = x.constrained_value
    torch.testing.assert_close(r.constrained_value, F.relu(xv))
    torch.testing.assert_close(g.constrained_value, F.gelu(xv, approximate=approximate))
    torch.testing.assert_close(s.constrained_value, F.silu(xv))
    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=out)

    with Model():
        x_bad = _normal("x_bad", (2,))
        with pytest.raises(ValueError, match="approximate"):
            GELU("bad", x_bad, approximate="invalid")


@pytest.mark.parametrize("normalized_shape", [None, 4, (3, 4)])
@pytest.mark.parametrize("affine", [False, True])
def test_layernorm_forward_vjp_and_batched(normalized_shape, affine):
    torch.manual_seed(7)
    norm_tuple = (4,) if normalized_shape is None else ((normalized_shape,) if isinstance(normalized_shape, int) else normalized_shape)
    with Model() as model:
        x = _normal("x", (2, 3, 4))
        w = _normal("w", norm_tuple) if affine else None
        b = _normal("b", norm_tuple) if affine else None
        ln = LayerNorm("ln", x, normalized_shape=normalized_shape, weight=w, bias=b, eps=1e-5)
        _observe("y", ln)

    expected = F.layer_norm(
        x.constrained_value,
        norm_tuple,
        w.constrained_value if affine else None,
        b.constrained_value if affine else None,
        eps=1e-5,
    )
    torch.testing.assert_close(ln.constrained_value, expected)
    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=ln)


def test_layernorm_data_input_with_batched_weight_and_bias():
    torch.manual_seed(8)
    x_val = torch.randn(5, 4, dtype=torch.float64)
    with Model() as model:
        x = Data("x", x_val)
        w = _normal("w", (4,))
        b = _normal("b", (4,))
        ln = LayerNorm("ln", x, weight=w, bias=b)
        _observe("y", ln)
    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=ln)


@pytest.mark.parametrize("target_shape", [-1, (6, 2), (1, 12), (2, -1, 3)])
def test_reshape_forward_vjp_and_batched(target_shape):
    torch.manual_seed(9)
    with Model() as model:
        x = _normal("x", (3, 2, 2))
        r = Reshape("r", x, target_shape)
        _observe("y", r)
    torch.testing.assert_close(r.constrained_value, x.constrained_value.reshape(target_shape))
    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=r)


def test_reshape_to_scalar():
    torch.manual_seed(10)
    with Model() as model:
        x = _normal("x", (1, 1))
        r = Reshape("r", x, ())
        _observe("y", r)
    assert r.constrained_value.shape == ()
    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=r)


@pytest.mark.parametrize("dim0, dim1", [(-2, -1), (0, 2), (1, -1)])
def test_transpose_forward_vjp_and_batched(dim0, dim1):
    torch.manual_seed(11)
    with Model() as model:
        x = _normal("x", (2, 3, 4))
        t = Transpose("t", x, dim0=dim0, dim1=dim1)
        _observe("y", t)
    torch.testing.assert_close(t.constrained_value, x.constrained_value.transpose(dim0, dim1))
    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=t)


def test_transpose_out_of_range_dim_raises_in_batched():
    with Model() as model:
        x = _normal("x", (2, 3))
        t = Transpose("t", x, dim0=0, dim1=2)
    with model.batched(3, check=False):
        with pytest.raises(IndexError):
            t.batched_forward(t.input_values())


# ----------------------------------------------------------------- Guide & Inference integration
def test_operators_and_nn_blocks_in_guide_with_variational_parameters():
    torch.manual_seed(12)
    with Model() as model:
        mu = _normal("mu", (1,))
        theta = RandomParameter("theta", Normal(mu, 0.5), shape=(3, 1))
        ObservedParameter("y", Normal(theta, 0.5), torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float64))

    def vp(name, val, shape=(1,), **kwargs):
        return VariationalParameter(name, torch.full(shape, float(val)), **kwargs)

    with Guide(model) as guide:
        with Group(["mu", "theta"]):
            q_mu = RandomParameter("mu", Normal(vp("m", 0.2), vp("s", 0.7, transform=LogTransform())))
            # Build loc via operator overloading on VariationalParameters + RandomParameter
            loc = vp("a", 0.6, (3, 1)) * q_mu + vp("b", -0.1, (3, 1))
            RandomParameter("theta", Normal(loc, vp("t", 0.5, (3, 1), transform=LogTransform())), shape=(3, 1))

    table = guide.variational_parameters()
    for p in table.values():
        p.value.requires_grad_(True)
    torch.manual_seed(0)
    value, grads = elbo(model, guide, n_samples=4)
    expected = torch.autograd.grad(value, [table[k].value for k in grads])
    for key, ref in zip(grads, expected):
        torch.testing.assert_close(grads[key], ref, msg=f"guide grad of {key}")


def test_variational_vjp_on_layernorm_and_power():
    torch.manual_seed(13)
    with Model():
        x = Data("x", torch.randn(3, 4))
        w = VariationalParameter("w", torch.ones(4))
        b = VariationalParameter("b", torch.zeros(4))
        p = VariationalParameter("p", torch.tensor(2.0))
        ln = LayerNorm("ln", x, weight=w, bias=b)
        sp = Softplus("sp", ln)
        out = sp ** p

    cot = torch.randn(3, 4)
    w_t = w.value.detach().clone().requires_grad_(True)
    b_t = b.value.detach().clone().requires_grad_(True)
    p_t = p.value.detach().clone().requires_grad_(True)
    ref_out = F.softplus(F.layer_norm(x.value, (4,), w_t, b_t)) ** p_t
    ref_gw, ref_gb, ref_gp = torch.autograd.grad(ref_out, (w_t, b_t, p_t), cot)

    vjp_out = out.vjp(cot)
    vjp_sp = sp.vjp(vjp_out[sp.name])
    vp_out = out.variational_vjp(cot)
    vp_ln = ln.variational_vjp(vjp_sp[ln.name])
    torch.testing.assert_close(vp_out["p"], ref_gp.reshape(p.value.shape))
    torch.testing.assert_close(vp_ln["w"], ref_gw)
    torch.testing.assert_close(vp_ln["b"], ref_gb)


def test_end_to_end_nuts_bbvi_map_with_operators_and_nn_blocks():
    torch.manual_seed(42)
    X_val = torch.randn(20, 2, dtype=torch.float64)
    true_w = torch.tensor([1.5, -1.0], dtype=torch.float64)
    true_b = torch.tensor([0.5], dtype=torch.float64)
    y_val = X_val @ true_w + true_b + 0.1 * torch.randn(20, dtype=torch.float64)

    with Model() as model:
        X = Data("X", X_val)
        w = RandomParameter("w", Normal(0.0, 2.0), shape=(2,))
        b = RandomParameter("b", Normal(0.0, 2.0))
        sigma = RandomParameter("sigma", HalfNormal(1.0))
        mu = X @ w + b
        ObservedParameter("y", Normal(mu, sigma), y_val)

    # find_map
    map_res = model.find_map(lr=0.05, epochs=200, verbose=False)
    torch.testing.assert_close(map_res.mode()["w"], true_w, atol=0.25, rtol=0)

    # BBVI
    guide = Guide(model, default_family="mean_field")
    bbvi(model, guide, n_samples=4, epochs=300, lr=0.05, verbose=False)
    vi_w = guide.moments().mean("w")
    torch.testing.assert_close(vi_w, true_w, atol=0.35, rtol=0)

    # NUTS (vectorized)
    trace = model.sample(150, 150, n_chains=2, progress_bar=False, seed=0)
    nuts_w = trace.mean()["w"]
    torch.testing.assert_close(nuts_w, true_w, atol=0.25, rtol=0)
    df = trace.summary(include_deterministic=True)
    assert any(idx.startswith(mu.name) for idx in df.index)


def test_mlp_with_nn_blocks_and_operators_matches_autograd():
    torch.manual_seed(14)
    x_val = torch.randn(6, 3, dtype=torch.float64)
    with Model() as model:
        X = Data("X", x_val)
        w1 = _normal("w1", (3, 4))
        b1 = _normal("b1", (4,))
        w2 = _normal("w2", (4, 2))
        b2 = _normal("b2", (2,))
        ln_w = _normal("ln_w", (4,))
        ln_b = _normal("ln_b", (4,))

        h1 = GELU("h1", LayerNorm("ln1", X @ w1 + b1, weight=ln_w, bias=ln_b), approximate="tanh")
        h2 = SiLU("h2", h1) + ReLU("r1", h1)
        out = Transpose("out", Reshape("res", h2 @ w2 + b2, (2, 3, 2)), 0, 1)
        _observe("y", out)

    _assert_unbatched_grads_match(model)
    _assert_batched_grads_match(model, check_node=out)
