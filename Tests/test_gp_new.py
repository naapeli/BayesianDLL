"""Tests for Polynomial, Cosine, ArcCosine kernels, warped ExactGP, and derivative ExactGP."""

import warnings
from types import SimpleNamespace

import pytest
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter
from BayesianDLL.Deterministic import Exp
from BayesianDLL.Distributions import Exponential, Normal
import BayesianDLL.GP as GP
from BayesianDLL.GP import (
    RBF,
    ArcCosine,
    ChainWarp,
    Constant,
    ConstantMean,
    Cosine,
    ExactGP,
    KumaraswamyWarp,
    LatentGP,
    Linear,
    LinearMean,
    Matern32,
    Matern52,
    Polynomial,
    ProductKernel,
    RationalQuadratic,
    SumKernel,
    TanhWarp,
    WarpedKernel,
)
from BayesianDLL.GP._derivative_gp import _kernel_derivative_blocks

DTYPE = torch.float64
C = 4


def _name(name):
    return SimpleNamespace(name=name)


def _finite_difference_check(model, eps=1e-6, rtol=1e-4, atol=1e-5):
    gradients = model.joint_grad_log_prob()
    for name, parameter in model.params.items():
        start = parameter.unconstrained_value.clone()
        numerical = torch.zeros_like(start).reshape(-1)
        for index in range(start.numel()):
            shift = torch.zeros_like(start).reshape(-1)
            shift[index] = eps
            parameter.set_unconstrained_value(start + shift.reshape(start.shape))
            upper = model.model_log_prob()
            parameter.set_unconstrained_value(start - shift.reshape(start.shape))
            lower = model.model_log_prob()
            numerical[index] = (upper - lower) / (2 * eps)
        parameter.set_unconstrained_value(start)
        torch.testing.assert_close(gradients[name].reshape(-1), numerical, rtol=rtol, atol=atol, msg=f"gradient of {name}")
    return gradients


def _assert_batched_equals_loop(model, seed=0, scale=0.15):
    generator = torch.Generator().manual_seed(seed)
    values = {}
    for name, parameter in model.params.items():
        u = parameter.unconstrained_value
        values[name] = u.unsqueeze(0) + scale * torch.randn((C, *u.shape), generator=generator, dtype=u.dtype)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with model.batched(C, values=values, mode="auto"):
            assert model._batch_mode == "tensor", model.batch_fallback_reason
            batched_lp = model.model_log_prob()
            batched_grads = model.joint_grad_log_prob()
    with model.batched(C, values=values, mode="loop"):
        loop_lp = model.model_log_prob()
        loop_grads = model.joint_grad_log_prob()
    torch.testing.assert_close(batched_lp, loop_lp, atol=1e-9, rtol=1e-9)
    for name, gradient in loop_grads.items():
        torch.testing.assert_close(batched_grads[name], gradient, atol=1e-9, rtol=1e-9, msg=f"gradient of {name}")


def _assert_kernel_matches_reference(kernel, ref_fn, x1, x2, values, test_diag_input=True, atol=1e-10, rtol=1e-10):
    expected = ref_fn(x1, x2, **values)
    torch.testing.assert_close(kernel(x1, x2, parameter_values=values), expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(
        kernel.diag(x1, parameter_values=values),
        torch.diagonal(ref_fn(x1, x1, **values)),
        atol=atol,
        rtol=rtol,
    )

    names = list(values)
    analytic = kernel.derivatives(x1, x2, parameter_values=values)
    jacobians = torch.autograd.functional.jacobian(
        lambda *args: ref_fn(x1, x2, **dict(zip(names, args))),
        tuple(values[n] for n in names),
    )
    for name, jac in zip(names, jacobians):
        p_ndim = values[name].ndim
        expected_deriv = jac
        for _ in range(p_ndim):
            expected_deriv = expected_deriv.movedim(-1, 0)
        expected_deriv = expected_deriv.reshape(*values[name].shape, x1.shape[0], x2.shape[0])
        torch.testing.assert_close(analytic[name], expected_deriv, atol=atol, rtol=rtol, msg=f"deriv {name}")

    diag_analytic = kernel.diag_derivatives(x1, parameter_values=values)
    full_analytic = kernel.derivatives(x1, x1, parameter_values=values)
    for name in names:
        torch.testing.assert_close(
            diag_analytic[name],
            torch.diagonal(full_analytic[name], dim1=-2, dim2=-1),
            atol=atol,
            rtol=rtol,
            msg=f"diag deriv {name}",
        )

    g = torch.Generator().manual_seed(42)
    cot = torch.randn(x1.shape[0], x2.shape[0], generator=g, dtype=x1.dtype)
    sq = torch.randn(x1.shape[0], x1.shape[0], generator=g, dtype=x1.dtype)
    d_w = torch.randn(x1.shape[0], generator=g, dtype=x1.dtype)

    leaf = x1.clone().requires_grad_(True)
    (cot * ref_fn(leaf, x2, **values)).sum().backward()
    torch.testing.assert_close(kernel.input_vjp(x1, x2, cot, parameter_values=values), leaf.grad, atol=atol, rtol=rtol)

    if test_diag_input:
        leaf = x1.clone().requires_grad_(True)
        (sq * ref_fn(leaf, leaf, **values)).sum().backward()
        torch.testing.assert_close(kernel.input_vjp_symmetric(x1, sq, parameter_values=values), leaf.grad, atol=atol, rtol=rtol)

        leaf = x1.clone().requires_grad_(True)
        (d_w * torch.diagonal(ref_fn(leaf, leaf, **values))).sum().backward()
        torch.testing.assert_close(kernel.diag_input_vjp(x1, d_w, parameter_values=values), leaf.grad, atol=atol, rtol=rtol)


def _assert_batched_kernel(kernel, draw_values, d=3):
    g = torch.Generator().manual_seed(7)
    batch = 3
    values = draw_values(batch, g)
    x1 = torch.randn(batch, 4, d, generator=g, dtype=DTYPE)
    x2 = torch.randn(5, d, generator=g, dtype=DTYPE)
    cot = torch.randn(batch, 4, 5, generator=g, dtype=DTYPE)
    weights = torch.randn(batch, 4, generator=g, dtype=DTYPE)
    cov = kernel.batch_evaluate(x1, x2.unsqueeze(0), values)
    derivs = kernel.batch_derivatives(x1, x2.unsqueeze(0), values)
    diag = kernel.batch_diag(x1, values)
    diag_derivs = kernel.batch_diag_derivatives(x1, values)
    vjp = kernel.batch_input_vjp(x1, x2.unsqueeze(0), cot, values)
    diag_vjp = kernel.batch_diag_input_vjp(x1, weights, values)
    for b in range(batch):
        single = {k: v[b] for k, v in values.items()}
        torch.testing.assert_close(cov[b], kernel(x1[b], x2, parameter_values=single))
        for k, d_single in kernel.derivatives(x1[b], x2, parameter_values=single).items():
            torch.testing.assert_close(derivs[k].expand(batch, *d_single.shape)[b], d_single)
        torch.testing.assert_close(diag.expand(batch, -1)[b], kernel.diag(x1[b], parameter_values=single))
        for k, dd_single in kernel.diag_derivatives(x1[b], parameter_values=single).items():
            torch.testing.assert_close(diag_derivs[k].expand(batch, *dd_single.shape)[b], dd_single)
        torch.testing.assert_close(vjp[b], kernel.input_vjp(x1[b], x2, cot[b], parameter_values=single))
        torch.testing.assert_close(diag_vjp[b], kernel.diag_input_vjp(x1[b], weights[b], parameter_values=single))


_X1 = torch.tensor([[0.2, -0.4, 0.7], [0.9, 0.3, -0.2], [-0.5, 0.8, 0.1], [0.1, 0.2, -0.9]], dtype=DTYPE)
_X2 = torch.tensor([[0.4, 0.1, -0.3], [-0.7, 0.5, 0.6], [0.2, -0.4, 0.7]], dtype=DTYPE)


# ----------------------------------------------------------------------------
# Polynomial kernel
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("active_dims", [None, [0, 2], slice(1, 3)])
def test_polynomial_kernel_values_and_gradients_match_autograd(degree, active_dims):
    kernel = Polynomial(degree=degree, variance=_name("variance"), offset=_name("offset"), active_dims=active_dims)
    values = {"variance": torch.tensor([1.4], dtype=DTYPE), "offset": torch.tensor([0.7], dtype=DTYPE)}

    def ref(a, b, variance, offset):
        if active_dims is not None:
            a = a[..., active_dims]
            b = b[..., active_dims]
        return variance * (a @ b.T + offset) ** degree

    _assert_kernel_matches_reference(kernel, ref, _X1, _X2, values)


def test_polynomial_kernel_batched_and_exact_gp():
    kernel = Polynomial(degree=2, variance=_name("variance"), offset=_name("offset"), active_dims=[0, 2])
    _assert_batched_kernel(
        kernel,
        lambda b, g: {
            "variance": 0.5 + torch.rand(b, 1, generator=g, dtype=DTYPE),
            "offset": 0.2 + torch.rand(b, 1, generator=g, dtype=DTYPE),
        },
    )
    x = torch.linspace(-1.0, 1.0, 8, dtype=DTYPE).unsqueeze(-1)
    y = 1.5 * x[:, 0] ** 2 + 0.3 * x[:, 0] + 0.1
    with Model() as model:
        inputs = Data("x", x)
        var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
        off = Exp("off", RandomParameter("log_off", Normal(0.0, 1.0)))
        gp = ExactGP("gp", inputs, Polynomial(degree=2, variance=var, offset=off), noise_variance=0.05)
        ObservedParameter("y", gp, y)
    _finite_difference_check(model)
    _assert_batched_equals_loop(model)


# ----------------------------------------------------------------------------
# Cosine kernel
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("ard", [False, True])
@pytest.mark.parametrize("active_dims", [None, [0, 2]])
def test_cosine_kernel_values_and_gradients_match_autograd(ard, active_dims):
    d_active = 3 if active_dims is None else len(active_dims)
    ls = torch.tensor([0.8, 1.3, 0.6][:d_active], dtype=DTYPE) if ard else torch.tensor([0.9], dtype=DTYPE)
    kernel = Cosine(lengthscale=_name("lengthscale"), variance=_name("variance"), active_dims=active_dims)
    values = {"lengthscale": ls, "variance": torch.tensor([1.2], dtype=DTYPE)}

    def ref(a, b, lengthscale, variance):
        if active_dims is not None:
            a = a[..., active_dims]
            b = b[..., active_dims]
        tau = a[:, None, :] - b[None, :, :]
        return variance * torch.cos(tau / lengthscale).prod(dim=-1)

    _assert_kernel_matches_reference(kernel, ref, _X1, _X2, values)


def test_cosine_kernel_coincident_points_no_nan_and_psd():
    x = torch.randn(10, 3, generator=torch.Generator().manual_seed(0), dtype=DTYPE)
    kernel = Cosine(lengthscale=torch.tensor([0.7, 1.2, 0.9], dtype=DTYPE), variance=1.5)
    cov = kernel(x, x)
    assert torch.linalg.eigvalsh(cov).min() >= -1e-12
    vjp = kernel.input_vjp(x, x, torch.ones(10, 10, dtype=DTYPE))
    assert torch.isfinite(vjp).all()
    torch.testing.assert_close(kernel.diag_input_vjp(x, torch.ones(10, dtype=DTYPE)), torch.zeros_like(x))


def test_cosine_kernel_batched_and_exact_gp():
    kernel = Cosine(lengthscale=_name("lengthscale"), variance=_name("variance"))
    _assert_batched_kernel(
        kernel,
        lambda b, g: {
            "lengthscale": 0.4 + torch.rand(b, 3, generator=g, dtype=DTYPE),
            "variance": 0.5 + torch.rand(b, 1, generator=g, dtype=DTYPE),
        },
    )
    x = torch.linspace(0.0, 3.0, 8, dtype=DTYPE)
    y = torch.cos(2.0 * x)
    with Model() as model:
        inputs = Data("x", x)
        ls = Exp("ls", RandomParameter("log_ls", Normal(0.0, 1.0)))
        var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
        gp = ExactGP("gp", inputs, Cosine(lengthscale=ls, variance=var), noise_variance=0.05)
        ObservedParameter("y", gp, y)
    _finite_difference_check(model)
    _assert_batched_equals_loop(model)


# ----------------------------------------------------------------------------
# ArcCosine kernel
# ----------------------------------------------------------------------------


def _reference_arccosine(order, active_dims=None):
    def ref(a, b, variance, weight_variance, bias_variance):
        if active_dims is not None:
            a = a[..., active_dims]
            b = b[..., active_dims]
        u11 = (a ** 2 * weight_variance).sum(-1, keepdim=True) + bias_variance
        u22 = (b ** 2 * weight_variance).sum(-1).unsqueeze(-2) + bias_variance
        u12 = (a * weight_variance) @ b.T + bias_variance
        norm_prod = torch.sqrt(u11 * u22)
        ratio = u12 / norm_prod
        if a.requires_grad or b.requires_grad:
            cos_theta = ratio.clamp(-1.0 + 1e-12, 1.0 - 1e-12)
        else:
            cos_theta = ratio.clamp(-1.0, 1.0)
        theta = torch.acos(cos_theta)
        sin_theta = torch.sin(theta)
        if order == 0:
            j = torch.pi - theta
            scale = 1.0
        elif order == 1:
            j = sin_theta + (torch.pi - theta) * cos_theta
            scale = norm_prod
        else:
            j = 3.0 * sin_theta * cos_theta + (torch.pi - theta) * (1.0 + 2.0 * cos_theta ** 2)
            scale = u11 * u22
        return variance * (1.0 / torch.pi) * scale * j

    return ref


@pytest.mark.parametrize("order", [0, 1, 2])
@pytest.mark.parametrize("ard", [False, True])
def test_arccosine_kernel_values_and_gradients_match_autograd(order, ard):
    w = torch.tensor([0.7, 1.3, 0.5], dtype=DTYPE) if ard else torch.tensor([0.9], dtype=DTYPE)
    kernel = ArcCosine(
        order=order,
        variance=_name("variance"),
        weight_variance=_name("weight_variance"),
        bias_variance=_name("bias_variance"),
    )
    values = {
        "variance": torch.tensor([1.2], dtype=DTYPE),
        "weight_variance": w,
        "bias_variance": torch.tensor([0.6], dtype=DTYPE),
    }
    # Use distinct x1, x2 for order=0 so theta > 0 (away from cusp); test coincident points separately below.
    x2_distinct = _X2[:2]
    _assert_kernel_matches_reference(
        kernel,
        _reference_arccosine(order),
        _X1,
        x2_distinct,
        values,
        test_diag_input=(order > 0),
        atol=1e-7,
        rtol=1e-7,
    )


@pytest.mark.parametrize("order", [0, 1, 2])
def test_arccosine_boundary_theta_zero_and_pi_no_nan(order):
    # Include identical points (theta=0), opposite points (theta=pi when bias=0), and zero point
    x = torch.tensor([[1.0, 0.5], [-1.0, -0.5], [0.0, 0.0], [0.4, -0.8]], dtype=DTYPE)
    kernel = ArcCosine(
        order=order,
        variance=_name("v"),
        weight_variance=_name("w"),
        bias_variance=_name("b"),
    )
    vals = {
        "v": torch.tensor([1.1], dtype=DTYPE),
        "w": torch.tensor([0.8, 1.2], dtype=DTYPE),
        "b": torch.tensor([0.0], dtype=DTYPE),
    }
    cov = kernel(x, x, parameter_values=vals)
    assert torch.isfinite(cov).all()
    assert torch.linalg.eigvalsh(cov).min() >= -1e-12
    for deriv in kernel.derivatives(x, x, parameter_values=vals).values():
        assert torch.isfinite(deriv).all()
    vjp = kernel.input_vjp(x, x, torch.ones(4, 4, dtype=DTYPE), parameter_values=vals)
    assert torch.isfinite(vjp).all()
    diag_vjp = kernel.diag_input_vjp(x, torch.ones(4, dtype=DTYPE), parameter_values=vals)
    assert torch.isfinite(diag_vjp).all()


def test_arccosine_batched_and_exact_gp():
    kernel = ArcCosine(
        order=1,
        variance=_name("variance"),
        weight_variance=_name("weight_variance"),
        bias_variance=_name("bias_variance"),
        active_dims=[0, 2],
    )
    _assert_batched_kernel(
        kernel,
        lambda b, g: {
            "variance": 0.5 + torch.rand(b, 1, generator=g, dtype=DTYPE),
            "weight_variance": 0.3 + torch.rand(b, 2, generator=g, dtype=DTYPE),
            "bias_variance": 0.2 + torch.rand(b, 1, generator=g, dtype=DTYPE),
        },
    )
    x = torch.linspace(-1.0, 1.0, 7, dtype=DTYPE)
    y = torch.relu(x) + 0.2
    with Model() as model:
        inputs = Data("x", x)
        var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
        w = Exp("w", RandomParameter("log_w", Normal(0.0, 1.0)))
        b = Exp("b", RandomParameter("log_b", Normal(0.0, 1.0)))
        gp = ExactGP("gp", inputs, ArcCosine(order=1, variance=var, weight_variance=w, bias_variance=b), noise_variance=0.05)
        ObservedParameter("y", gp, y)
    _finite_difference_check(model)
    _assert_batched_equals_loop(model)


# ----------------------------------------------------------------------------
# WarpedKernel, KumaraswamyWarp, and WarpedGP
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("per_feature", [False, True])
def test_warped_kernel_values_and_gradients_match_autograd(per_feature):
    a_val = torch.tensor([1.6, 0.7, 2.2], dtype=DTYPE) if per_feature else torch.tensor([1.5], dtype=DTYPE)
    b_val = torch.tensor([0.8, 1.9, 1.1], dtype=DTYPE) if per_feature else torch.tensor([1.3], dtype=DTYPE)
    bounds = (torch.tensor([-1.0, -1.0, -1.0], dtype=DTYPE), torch.tensor([1.5, 1.5, 1.5], dtype=DTYPE))
    warp = KumaraswamyWarp(a=_name("a"), b=_name("b"), bounds=bounds)
    base = RBF(_name("lengthscale"), _name("variance")) + Linear(0.3)
    kernel = WarpedKernel(base, warp)
    values = {
        "a": a_val,
        "b": b_val,
        "lengthscale": torch.tensor([0.6], dtype=DTYPE),
        "variance": torch.tensor([1.4], dtype=DTYPE),
    }

    def ref(x1, x2, a, b, lengthscale, variance):
        def w(z):
            u = ((z - bounds[0]) / (bounds[1] - bounds[0])).clamp(1e-6, 1.0 - 1e-6)
            return 1.0 - (1.0 - u ** a) ** b

        w1, w2 = w(x1), w(x2)
        sq = ((w1[:, None, :] - w2[None, :, :]) ** 2).sum(-1) / lengthscale ** 2
        return variance * torch.exp(-0.5 * sq) + 0.3 * (w1 @ w2.T)

    _assert_kernel_matches_reference(kernel, ref, _X1, _X2, values, atol=1e-8, rtol=1e-8)


def test_kumaraswamy_warp_identity_and_monotonicity():
    x = torch.linspace(0.01, 0.99, 20, dtype=DTYPE).unsqueeze(-1)
    identity_warp = KumaraswamyWarp(a=1.0, b=1.0, bounds=(0.0, 1.0))
    torch.testing.assert_close(identity_warp(x), x)

    warp = KumaraswamyWarp(a=2.5, b=0.6, bounds=(0.0, 1.0))
    w = warp(x)
    assert (w[1:] > w[:-1]).all()
    assert (w >= 0.0).all() and (w <= 1.0).all()


def test_unified_exact_gp_public_exports_and_validation():
    assert not hasattr(GP, "WarpedGP")
    assert not hasattr(GP, "DerivativeExactGP")
    assert "ExactGP" in GP.__all__
    assert "KumaraswamyWarp" in GP.__all__
    assert "TanhWarp" in GP.__all__
    assert "ChainWarp" in GP.__all__
    assert "WarpedKernel" in GP.__all__

    x = torch.linspace(0.0, 1.0, 6, dtype=DTYPE)
    with Model():
        inputs = Data("x", x)
        with pytest.raises(ValueError, match="inducing_points"):
            ExactGP("gp", inputs, RBF(0.5, 1.0), inducing_points=x[:3], observe_derivatives=True)
        with pytest.raises(NotImplementedError, match="warping"):
            ExactGP("gp2", inputs, RBF(0.5, 1.0), warp=KumaraswamyWarp(1.2, 0.9), observe_derivatives=True)


def test_warped_kernel_batched_and_exact_gp_with_warp():
    warp = KumaraswamyWarp(a=_name("a"), b=_name("b"), bounds=(-1.2, 1.2))
    kernel = WarpedKernel(Matern52(_name("ls"), _name("var")), warp)
    _assert_batched_kernel(
        kernel,
        lambda batch, g: {
            "a": 0.5 + torch.rand(batch, 3, generator=g, dtype=DTYPE),
            "b": 0.5 + torch.rand(batch, 3, generator=g, dtype=DTYPE),
            "ls": 0.4 + torch.rand(batch, 1, generator=g, dtype=DTYPE),
            "var": 0.5 + torch.rand(batch, 1, generator=g, dtype=DTYPE),
        },
    )

    x = torch.linspace(-2.0, 3.0, 12, dtype=DTYPE)
    y = torch.sin(10.0 * ((x + 2.0) / 5.0) ** 3)
    with Model() as model:
        inputs = Data("x", x)
        a = Exp("a", RandomParameter("log_a", Normal(0.0, 1.0), initial_value=torch.tensor([0.3], dtype=DTYPE)))
        b = Exp("b", RandomParameter("log_b", Normal(0.0, 1.0), initial_value=torch.tensor([-0.2], dtype=DTYPE)))
        ls = Exp("ls", RandomParameter("log_ls", Normal(0.0, 1.0)))
        var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
        inferred_warp = KumaraswamyWarp(a=a, b=b)
        assert inferred_warp.bounds is None
        gp = ExactGP("gp", inputs, RBF(ls, var), warp=inferred_warp, noise_variance=0.05)
        assert isinstance(gp, ExactGP)
        assert isinstance(gp.kernel, WarpedKernel)
        assert inferred_warp.bounds is not None
        torch.testing.assert_close(inferred_warp.bounds[0], torch.tensor([-2.0], dtype=DTYPE))
        torch.testing.assert_close(inferred_warp.bounds[1], torch.tensor([3.0], dtype=DTYPE))
        ObservedParameter("y", gp, y)
    _finite_difference_check(model)
    _assert_batched_equals_loop(model)

    # Passing WarpedKernel directly to ExactGP matches ExactGP(..., warp=...)
    with Model() as direct_model:
        dx = Data("x", x)
        da = Exp("a", RandomParameter("log_a", Normal(0.0, 1.0), initial_value=torch.tensor([0.3], dtype=DTYPE)))
        db = Exp("b", RandomParameter("log_b", Normal(0.0, 1.0), initial_value=torch.tensor([-0.2], dtype=DTYPE)))
        dls = Exp("ls", RandomParameter("log_ls", Normal(0.0, 1.0)))
        dvar = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
        dgp = ExactGP("gp", dx, WarpedKernel(RBF(dls, dvar), KumaraswamyWarp(da, db, bounds=(-2.0, 3.0))), noise_variance=0.05)
        ObservedParameter("y", dgp, y)
    torch.testing.assert_close(model.model_log_prob(), direct_model.model_log_prob())


def test_warped_exact_gp_improves_fit_on_nonstationary_signal_and_predicts():
    x_train = torch.linspace(0.0, 1.0, 18, dtype=DTYPE)
    x_test = torch.linspace(0.02, 0.98, 40, dtype=DTYPE)
    # Sharp non-stationary transition near x = 0.2 followed by smooth tail
    f_true = lambda t: torch.tanh(25.0 * (t - 0.2)) + 0.3 * torch.sin(4.0 * t)
    y_train = f_true(x_train)
    y_test = f_true(x_test)

    # Stationary ExactGP
    with Model() as stat_model:
        sx = Data("x", x_train)
        s_ls = Exp("ls", RandomParameter("log_ls", Normal(-1.5, 1.0)))
        s_var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
        s_gp = ExactGP("gp", sx, RBF(s_ls, s_var), noise_variance=1e-4)
        ObservedParameter("y", s_gp, y_train)
    stat_map = stat_model.find_map(epochs=250, lr=0.05, verbose=False)
    stat_model.set_params(stat_map)
    sx.set_value(x_test)
    stat_pred = stat_model.predict(samples_per_step=10)

    with Model() as warp_model:
        wx = Data("x", x_train)
        a = Exp("a", RandomParameter("log_a", Normal(0.0, 1.5), initial_value=torch.tensor([-0.5], dtype=DTYPE)))
        b = Exp("b", RandomParameter("log_b", Normal(0.0, 1.5), initial_value=torch.tensor([0.5], dtype=DTYPE)))
        w_ls = Exp("ls", RandomParameter("log_ls", Normal(-1.5, 1.0)))
        w_var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
        w_gp = ExactGP("gp", wx, RBF(w_ls, w_var), warp=KumaraswamyWarp(a=a, b=b), noise_variance=1e-4)
        ObservedParameter("y", w_gp, y_train)
    warp_map = warp_model.find_map(epochs=300, lr=0.05, verbose=False)
    warp_model.set_params(warp_map)
    wx.set_value(x_test)
    warp_pred = warp_model.predict(samples_per_step=10)

    assert warp_pred.deterministic["gp"].shape == (1, 10, 40)
    warp_mse = ((warp_pred.deterministic["gp"].mean(dim=(0, 1)) - y_test) ** 2).mean()
    stat_mse = ((stat_pred.deterministic["gp"].mean(dim=(0, 1)) - y_test) ** 2).mean()
    assert warp_mse < stat_mse
    assert warp_mse < 0.02

    # Also verify sparse ExactGP(..., warp=...) construction and gradient evaluation
    with Model() as sparse_warp:
        zx = Data("x", x_train)
        sw_gp = ExactGP(
            "gp",
            zx,
            RBF(0.3, 1.0),
            warp=KumaraswamyWarp(a=1.3, b=0.8),
            inducing_points=x_train[::3].clone(),
            noise_variance=1e-2,
        )
        assert isinstance(sw_gp, ExactGP)
        ObservedParameter("y", sw_gp, y_train)
    assert torch.isfinite(sparse_warp.model_log_prob())


def test_tanh_warp_values_and_gradients_match_autograd():
    g = torch.Generator().manual_seed(77)
    x = torch.randn(6, 3, generator=g, dtype=DTYPE)
    cot = torch.randn(6, 3, generator=g, dtype=DTYPE)

    # Test scalar, shared (M,), and per-feature (M, D_active) parameter shapes + active_dims
    cases = [
        ("scalar", None, (1,), (1,), (1,)),
        ("shared_M", None, (3,), (3,), (3,)),
        ("per_feature", [0, 2], (2, 2), (2, 2), (2, 2)),
    ]
    for label, active_dims, sa, sb, sc in cases:
        a = (0.3 + torch.rand(sa, generator=g, dtype=DTYPE)).requires_grad_(True)
        b = (0.4 + torch.rand(sb, generator=g, dtype=DTYPE)).requires_grad_(True)
        c = torch.randn(sc, generator=g, dtype=DTYPE).requires_grad_(True)
        x_ag = x.clone().requires_grad_(True)

        x_sub = x_ag if active_dims is None else x_ag[:, active_dims]
        a_v = a.reshape(-1, 1) if a.ndim == 1 else a
        b_v = b.reshape(-1, 1) if b.ndim == 1 else b
        c_v = c.reshape(-1, 1) if c.ndim == 1 else c
        w_sub_ag = x_sub + (a_v.unsqueeze(0) * torch.tanh(b_v.unsqueeze(0) * (x_sub.unsqueeze(-2) - c_v.unsqueeze(0)))).sum(dim=-2)
        if active_dims is None:
            w_ag = w_sub_ag
        else:
            w_ag = x_ag.clone()
            w_ag[:, active_dims] = w_sub_ag
        loss = (w_ag * cot).sum()
        gx_ag, ga_ag, gb_ag, gc_ag = torch.autograd.grad(loss, (x_ag, a, b, c))

        warp = TanhWarp(_name("a"), _name("b"), _name("c"), active_dims=active_dims)
        pvals = {"a": a.detach().unsqueeze(0), "b": b.detach().unsqueeze(0), "c": c.detach().unsqueeze(0)}
        w_out = warp.batch_transform(x.unsqueeze(0), pvals)[0]
        torch.testing.assert_close(w_out, w_ag.detach(), rtol=1e-6, atol=1e-6)

        gx = warp.batch_transform_input_vjp(x.unsqueeze(0), cot.unsqueeze(0), pvals)[0]
        gp = warp.batch_transform_param_vjp(x.unsqueeze(0), cot.unsqueeze(0), pvals)
        torch.testing.assert_close(gx, gx_ag, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(gp["a"][0], ga_ag, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(gp["b"][0], gb_ag, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(gp["c"][0], gc_ag, rtol=1e-6, atol=1e-6)

        # Also verify WarpedKernel full & diagonal derivatives with batched chains
        kernel = WarpedKernel(RBF(_name("ls"), _name("var")), warp)
        _assert_batched_kernel(
            kernel,
            lambda batch, gen, sa=sa, sb=sb, sc=sc: {
                "a": 0.2 + torch.rand(batch, *sa, generator=gen, dtype=DTYPE),
                "b": 0.4 + torch.rand(batch, *sb, generator=gen, dtype=DTYPE),
                "c": torch.randn(batch, *sc, generator=gen, dtype=DTYPE),
                "ls": 0.5 + torch.rand(batch, 1, generator=gen, dtype=DTYPE),
                "var": 0.5 + torch.rand(batch, 1, generator=gen, dtype=DTYPE),
            },
        )


def test_chain_warp_composition_gradients_and_exact_gp():
    # Nested ChainWarp flattening and validation
    with pytest.raises(ValueError, match="at least one"):
        ChainWarp()
    with pytest.raises(TypeError, match="InputWarp"):
        ChainWarp(TanhWarp(), "not_a_warp")

    w1 = KumaraswamyWarp(_name("a1"), _name("b1"), bounds=(-1.5, 1.5))
    w2 = TanhWarp(_name("amp"), _name("slope"), _name("center"))
    w3 = TanhWarp(_name("amp"), 1.2, 0.5)  # shares "amp" with w2 to test gradient accumulation
    chain = ChainWarp(ChainWarp([w1, w2]), w3)
    assert len(chain.warps) == 3

    kernel = WarpedKernel(Matern52(_name("ls"), _name("var")), chain)
    _assert_batched_kernel(
        kernel,
        lambda batch, gen: {
            "a1": 0.6 + torch.rand(batch, 1, generator=gen, dtype=DTYPE),
            "b1": 0.6 + torch.rand(batch, 1, generator=gen, dtype=DTYPE),
            "amp": 0.2 + torch.rand(batch, 2, generator=gen, dtype=DTYPE),
            "slope": 0.5 + torch.rand(batch, 2, generator=gen, dtype=DTYPE),
            "center": torch.randn(batch, 2, generator=gen, dtype=DTYPE),
            "ls": 0.5 + torch.rand(batch, 1, generator=gen, dtype=DTYPE),
            "var": 0.5 + torch.rand(batch, 1, generator=gen, dtype=DTYPE),
        },
    )

    # Full model check: ExactGP(..., warp=ChainWarp(KumaraswamyWarp(...), TanhWarp(...)))
    x = torch.linspace(-2.0, 2.0, 14, dtype=DTYPE)
    y = torch.tanh(8.0 * (x + 1.0)) - torch.tanh(8.0 * (x - 1.0))
    with Model() as model:
        inputs = Data("x", x)
        a1 = Exp("a1", RandomParameter("log_a1", Normal(0.0, 0.8), initial_value=torch.tensor([0.2], dtype=DTYPE)))
        b1 = Exp("b1", RandomParameter("log_b1", Normal(0.0, 0.8), initial_value=torch.tensor([-0.1], dtype=DTYPE)))
        amp = Exp("amp", RandomParameter("log_amp", Normal(-0.3, 0.8), shape=(2,)))
        slope = Exp("slope", RandomParameter("log_slope", Normal(0.5, 0.5), shape=(2,)))
        center = RandomParameter("center", Normal(0.0, 1.0), shape=(2,), initial_value=torch.tensor([0.25, 0.75], dtype=DTYPE))
        ls = Exp("ls", RandomParameter("log_ls", Normal(-0.5, 0.8)))
        var = Exp("var", RandomParameter("log_var", Normal(0.0, 0.8)))
        kw = KumaraswamyWarp(a=a1, b=b1)
        assert kw.bounds is None
        composed = ChainWarp(kw, TanhWarp(amplitude=amp, slope=slope, center=center))
        gp = ExactGP("gp", inputs, RBF(ls, var), warp=composed, noise_variance=0.02)
        assert kw.bounds is not None
        torch.testing.assert_close(kw.bounds[0], torch.tensor([-2.0], dtype=DTYPE))
        torch.testing.assert_close(kw.bounds[1], torch.tensor([2.0], dtype=DTYPE))
        ObservedParameter("y", gp, y)

    _finite_difference_check(model)
    _assert_batched_equals_loop(model)

    # Verify TanhWarp improves fit on an interior two-step function on [-3, 3]
    x_tr = torch.linspace(-3.0, 3.0, 30, dtype=DTYPE)
    x_te = torch.linspace(-2.9, 2.9, 80, dtype=DTYPE)
    f_steps = lambda t: torch.tanh(12.0 * (t + 1.2)) - torch.tanh(12.0 * (t - 1.2))
    y_tr, y_te = f_steps(x_tr), f_steps(x_te)
    with Model() as tanh_model:
        tx = Data("x", x_tr)
        t_amp = Exp("amp", RandomParameter("log_amp", Normal(0.5, 1.0), shape=(2,)))
        t_slope = Exp("slope", RandomParameter("log_slope", Normal(1.2, 0.8), shape=(2,)))
        t_center = RandomParameter("center", Normal(0.0, 2.0), shape=(2,), initial_value=torch.tensor([-1.2, 1.2], dtype=DTYPE))
        t_ls = Exp("ls", RandomParameter("log_ls", Normal(0.0, 1.0)))
        t_var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
        t_gp = ExactGP("gp", tx, RBF(t_ls, t_var), warp=TanhWarp(t_amp, t_slope, t_center), noise_variance=1e-3)
        ObservedParameter("y", t_gp, y_tr)
    t_map = tanh_model.find_map(epochs=250, lr=0.05, verbose=False)
    tanh_model.set_params(t_map)
    tx.set_value(x_te)
    t_pred = tanh_model.predict(samples_per_step=20).deterministic["gp"].mean(dim=(0, 1))
    assert ((t_pred - y_te) ** 2).mean() < 0.01


# ----------------------------------------------------------------------------
# DerivativeExactGP: block values, cross-derivatives, Hessian blocks, and GP
# ----------------------------------------------------------------------------


def _scalar_kernel_fn(spec, x1, x2, params):
    if spec == "rbf":
        return params["variance"] * torch.exp(-0.5 * ((x1 - x2) ** 2 / params["lengthscale"] ** 2).sum(-1))
    if spec == "matern32":
        r = torch.sqrt(((x1 - x2) ** 2 / params["lengthscale"] ** 2).sum(-1) + 1e-30)
        u = (3.0 ** 0.5) * r
        return params["variance"] * (1.0 + u) * torch.exp(-u)
    if spec == "matern52":
        r = torch.sqrt(((x1 - x2) ** 2 / params["lengthscale"] ** 2).sum(-1) + 1e-30)
        u = (5.0 ** 0.5) * r
        return params["variance"] * (1.0 + u + u ** 2 / 3.0) * torch.exp(-u)
    if spec == "rq":
        r2 = ((x1 - x2) ** 2 / params["lengthscale"] ** 2).sum(-1)
        return params["variance"] * (1.0 + r2 / (2.0 * params["alpha"])) ** (-params["alpha"])
    if spec == "linear":
        return params["variance"] * ((x1 - params["offset"]) * (x2 - params["offset"])).sum(-1)
    if spec == "constant":
        return params["variance"].reshape(())
    if spec == "poly":
        return params["variance"] * ((x1 * x2).sum(-1) + params["offset"]) ** 3
    if spec == "cosine":
        return params["variance"] * torch.cos((x1 - x2) / params["lengthscale"]).prod(-1)
    if spec == "sum":
        return _scalar_kernel_fn("rbf", x1, x2, params) + params["c"] * ((x1 - 0.1) * (x2 - 0.1)).sum(-1)
    if spec == "prod":
        return _scalar_kernel_fn("rbf", x1, x2, params) * torch.cos((x1 - x2) / params["c_ls"]).prod(-1)
    raise ValueError(spec)


@pytest.mark.parametrize("spec", ["rbf", "matern32", "matern52", "rq", "linear", "constant", "poly", "cosine", "sum", "prod"])
@pytest.mark.parametrize("ard", [False, True])
def test_derivative_kernel_blocks_and_param_grads_match_autograd(spec, ard):
    if spec in ("linear", "constant", "poly") and ard:
        return
    d = 2
    x1 = torch.tensor([[0.2, -0.3], [0.7, 0.5], [-0.4, 0.8]], dtype=DTYPE)
    x2 = torch.tensor([[0.2, -0.3], [-0.1, 0.6]], dtype=DTYPE)  # includes coincident pair (0, 0)

    ls = torch.tensor([0.7, 1.3], dtype=DTYPE) if ard else torch.tensor([0.85], dtype=DTYPE)
    if spec == "rbf":
        kernel = RBF(_name("lengthscale"), _name("variance"))
        params = {"lengthscale": ls, "variance": torch.tensor([1.3], dtype=DTYPE)}
    elif spec == "matern32":
        kernel = Matern32(_name("lengthscale"), _name("variance"))
        params = {"lengthscale": ls, "variance": torch.tensor([1.3], dtype=DTYPE)}
    elif spec == "matern52":
        kernel = Matern52(_name("lengthscale"), _name("variance"))
        params = {"lengthscale": ls, "variance": torch.tensor([1.3], dtype=DTYPE)}
    elif spec == "rq":
        kernel = RationalQuadratic(_name("lengthscale"), _name("variance"), _name("alpha"))
        params = {"lengthscale": ls, "variance": torch.tensor([1.3], dtype=DTYPE), "alpha": torch.tensor([1.4], dtype=DTYPE)}
    elif spec == "linear":
        kernel = Linear(_name("variance"), _name("offset"))
        params = {"variance": torch.tensor([1.3], dtype=DTYPE), "offset": torch.tensor([0.2, -0.4], dtype=DTYPE)}
    elif spec == "constant":
        kernel = Constant(_name("variance"))
        params = {"variance": torch.tensor([1.7], dtype=DTYPE)}
    elif spec == "poly":
        kernel = Polynomial(degree=3, variance=_name("variance"), offset=_name("offset"))
        params = {"variance": torch.tensor([1.1], dtype=DTYPE), "offset": torch.tensor([0.8], dtype=DTYPE)}
    elif spec == "cosine":
        kernel = Cosine(lengthscale=_name("lengthscale"), variance=_name("variance"))
        params = {"lengthscale": ls, "variance": torch.tensor([1.2], dtype=DTYPE)}
    elif spec == "sum":
        kernel = RBF(_name("lengthscale"), _name("variance")) + Linear(_name("c"), 0.1)
        params = {"lengthscale": ls, "variance": torch.tensor([1.3], dtype=DTYPE), "c": torch.tensor([0.6], dtype=DTYPE)}
    else:
        kernel = RBF(_name("lengthscale"), _name("variance")) * Cosine(_name("c_ls"), 1.0)
        params = {"lengthscale": ls, "variance": torch.tensor([1.3], dtype=DTYPE), "c_ls": torch.tensor([0.9], dtype=DTYPE)}

    b_params = {k: v.unsqueeze(0) for k, v in params.items()}
    blocks, p_blocks = _kernel_derivative_blocks(kernel, x1.unsqueeze(0), x2.unsqueeze(0), b_params, compute_param_grads=True)
    k_ff, k_fg, k_gf, k_gg = [b[0] for b in blocks]

    # Reference via scalar autograd for every pair (i, j)
    n1, n2 = x1.shape[0], x2.shape[0]
    ref_ff = torch.zeros(n1, n2, dtype=DTYPE)
    ref_fg = torch.zeros(n1, n2, d, dtype=DTYPE)
    ref_gf = torch.zeros(n1, d, n2, dtype=DTYPE)
    ref_gg = torch.zeros(n1, d, n2, d, dtype=DTYPE)

    for i in range(n1):
        for j in range(n2):
            a = x1[i].clone().requires_grad_(True)
            b = x2[j].clone().requires_grad_(True)
            val = _scalar_kernel_fn(spec, a, b, params)
            ref_ff[i, j] = val.detach()
            if val.requires_grad:
                g_a = torch.autograd.grad(val, a, create_graph=True, allow_unused=True)[0]
                g_b = torch.autograd.grad(val, b, create_graph=True, allow_unused=True)[0]
                if g_a is not None:
                    ref_gf[i, :, j] = g_a.detach()
                    for idx_a in range(d):
                        h_ab = torch.autograd.grad(g_a[idx_a], b, retain_graph=True, allow_unused=True)[0]
                        if h_ab is not None:
                            ref_gg[i, idx_a, j, :] = h_ab.detach()
                if g_b is not None:
                    ref_fg[i, j, :] = g_b.detach()

    # At coincident pair (0, 0) for Matern32/52, exact Hessian is c*v/l^2 (1e-30 autograd loses precision in 1 + u)
    if spec in ("matern32", "matern52"):
        c_m = 3.0 if spec == "matern32" else 5.0 / 3.0
        ref_gg[0, :, 0, :] = torch.diag(c_m * params["variance"] / params["lengthscale"].square().expand(d))

    torch.testing.assert_close(k_ff, ref_ff, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(k_fg, ref_fg, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(k_gf, ref_gf, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(k_gg, ref_gg, atol=1e-7, rtol=1e-7)

    # Check parameter derivatives of every block via finite differences on the blocks (and autograd where smooth)
    eps = 1e-6
    for p_name, p_val in params.items():
        dk_ff, dk_fg, dk_gf, dk_gg = [pb[0] for pb in p_blocks[p_name]]
        flat_p = p_val.reshape(-1)
        for idx in range(flat_p.numel()):
            p_plus = {k: v.clone() for k, v in params.items()}
            p_minus = {k: v.clone() for k, v in params.items()}
            p_plus[p_name].reshape(-1)[idx] += eps
            p_minus[p_name].reshape(-1)[idx] -= eps
            b_plus, _ = _kernel_derivative_blocks(
                kernel, x1.unsqueeze(0), x2.unsqueeze(0), {k: v.unsqueeze(0) for k, v in p_plus.items()}, compute_param_grads=False
            )
            b_minus, _ = _kernel_derivative_blocks(
                kernel, x1.unsqueeze(0), x2.unsqueeze(0), {k: v.unsqueeze(0) for k, v in p_minus.items()}, compute_param_grads=False
            )
            fd = [(bp[0] - bm[0]) / (2 * eps) for bp, bm in zip(b_plus, b_minus)]
            torch.testing.assert_close(dk_ff[idx], fd[0], atol=1e-6, rtol=1e-6, msg=f"{spec} {p_name}[{idx}] ff")
            torch.testing.assert_close(dk_fg[idx], fd[1], atol=1e-6, rtol=1e-6, msg=f"{spec} {p_name}[{idx}] fg")
            torch.testing.assert_close(dk_gf[idx], fd[2], atol=1e-6, rtol=1e-6, msg=f"{spec} {p_name}[{idx}] gf")
            torch.testing.assert_close(dk_gg[idx], fd[3], atol=1e-6, rtol=1e-6, msg=f"{spec} {p_name}[{idx}] gg")


@pytest.mark.parametrize("observe_values", [True, False])
@pytest.mark.parametrize("separate_grad_inputs", [False, True])
def test_derivative_exact_gp_gradients_and_batching(observe_values, separate_grad_inputs):
    if not observe_values and separate_grad_inputs:
        return
    x = torch.tensor([[0.0, 0.2], [0.5, -0.4], [1.0, 0.7], [-0.3, 0.5]], dtype=DTYPE)
    x_g = torch.tensor([[0.1, 0.0], [0.8, 0.2]], dtype=DTYPE)
    f_vals = torch.sin(x[:, 0]) + 0.5 * x[:, 1] ** 2
    g_vals = torch.stack([torch.cos(x[:, 0]), x[:, 1]], dim=-1)

    with Model() as model:
        inputs = Data("x", x)
        g_inputs = Data("x_g", x_g) if separate_grad_inputs else None
        ls = Exp("ls", RandomParameter("log_ls", Normal(0.0, 1.0), shape=2))
        var = Exp("var", RandomParameter("log_var", Normal(0.0, 1.0)))
        noise = Exp("noise", RandomParameter("log_noise", Normal(-2.0, 1.0)))
        g_noise = Exp("g_noise", RandomParameter("log_g_noise", Normal(-2.0, 1.0)))
        w = RandomParameter("w", Normal(0.0, 1.0), shape=2)
        b = RandomParameter("b", Normal(0.0, 1.0))
        mean = LinearMean(w, b) + ConstantMean(0.2)
        kernel = RBF(ls, var) + Polynomial(degree=2, variance=0.3, offset=1.0, active_dims=[0])
        gp = ExactGP(
            "gp",
            inputs,
            kernel,
            noise_variance=noise,
            grad_noise_variance=g_noise,
            grad_inputs=g_inputs,
            observe_derivatives=True,
            observe_values=observe_values,
            mean=mean,
        )
        assert isinstance(gp, ExactGP)
        if not observe_values:
            y_obs = g_vals
        elif separate_grad_inputs:
            y_g_sep = torch.stack([torch.cos(x_g[:, 0]), x_g[:, 1]], dim=-1)
            y_obs = torch.cat([f_vals, y_g_sep.reshape(-1)], dim=0)
        else:
            y_obs = torch.cat([f_vals.unsqueeze(-1), g_vals], dim=-1)
        ObservedParameter("y", gp, y_obs)

    _finite_difference_check(model)
    _assert_batched_equals_loop(model)

    # Also verify log_pdf_grad against finite differences on y_obs
    grad_y = gp.log_pdf_grad(y_obs)
    assert grad_y.shape == y_obs.shape
    eps = 1e-6
    num_y = torch.zeros_like(y_obs).reshape(-1)
    for idx in range(y_obs.numel()):
        yp = y_obs.clone()
        ym = y_obs.clone()
        yp.reshape(-1)[idx] += eps
        ym.reshape(-1)[idx] -= eps
        num_y[idx] = (gp.log_pdf(yp) - gp.log_pdf(ym)) / (2 * eps)
    torch.testing.assert_close(grad_y.reshape(-1), num_y, atol=1e-6, rtol=1e-6)


def test_derivative_exact_gp_improves_prediction_and_supports_predict():
    # Sparse observations of f(x) = sin(4x) at only 3 points: values + derivatives give near-exact fit!
    x_train = torch.tensor([0.1, 0.5, 0.9], dtype=DTYPE)
    f_true = lambda t: torch.sin(4.0 * t)
    df_true = lambda t: 4.0 * torch.cos(4.0 * t)
    y_val = f_true(x_train)
    y_joint = torch.stack([y_val, df_true(x_train)], dim=-1)

    x_test = torch.linspace(0.0, 1.0, 25, dtype=DTYPE)
    y_test = f_true(x_test)
    dy_test = df_true(x_test)

    # Standard ExactGP (values only)
    with Model() as std_model:
        sx = Data("x", x_train)
        s_gp = ExactGP("gp", sx, RBF(0.35, 1.0), noise_variance=1e-5)
        ObservedParameter("y", s_gp, y_val)
    sx.set_value(x_test)
    std_pred = std_model.predict(samples_per_step=50)
    std_mse = ((std_pred.deterministic["gp"].mean(dim=(0, 1)) - y_test) ** 2).mean()

    # ExactGP with derivative observations (values + derivatives)
    with Model() as degp_model:
        dx = Data("x", x_train)
        ls = Exp("ls", RandomParameter("log_ls", Normal(-1.0, 0.5), initial_value=torch.tensor([-1.05], dtype=DTYPE)))
        var = Exp("var", RandomParameter("log_var", Normal(0.0, 0.5), initial_value=torch.tensor([0.0], dtype=DTYPE)))
        d_gp = ExactGP(
            "gp",
            dx,
            RBF(ls, var),
            noise_variance=1e-5,
            grad_noise_variance=1e-4,
            observe_derivatives=True,
        )
        assert isinstance(d_gp, ExactGP)
        ObservedParameter("y", d_gp, y_joint)

    map_res = degp_model.find_map(epochs=100, lr=0.05, verbose=False)
    degp_model.set_params(map_res)

    # Direct predictive() with include_derivatives=True and False
    means_joint, _ = d_gp.predictive(map_res, y_joint, x_test, include_derivatives=True, return_moments=True)
    assert means_joint.shape == (1, 25, 2)
    f_err = ((means_joint[0, :, 0] - y_test) ** 2).mean()
    df_err = ((means_joint[0, :, 1] - dy_test) ** 2).mean()
    assert f_err < std_mse
    assert f_err < 1e-2
    assert df_err < 0.1

    samples_f = d_gp.predictive(map_res, y_joint, x_test, n_samples=5, include_derivatives=False)
    assert samples_f.shape == (1, 5, 25)

    # Built-in model.predict() after Data.set_value
    dx.set_value(x_test)
    pred = degp_model.predict(samples_per_step=15)
    assert pred["y"].shape == (1, 15, 25, 2)
    assert pred.deterministic["gp"].shape == (1, 15, 25, 2)
    torch.testing.assert_close(pred.deterministic["gp"].mean(dim=(0, 1))[:, 0], y_test, atol=0.15, rtol=0.0)
    torch.testing.assert_close(pred.deterministic["gp"].mean(dim=(0, 1))[:, 1], dy_test, atol=0.5, rtol=0.0)

    # NUTS sampling + posterior_predicative() + predictive(trace, ...) with full SamplingResult
    dx.set_value(x_train)
    trace = degp_model.sample(10, 15, n_chains=2, max_depth=6, seed=0, progress_bar=False)
    draws_from_trace = d_gp.predictive(trace, y_joint, x_test, n_samples=2, include_derivatives=True)
    assert draws_from_trace.shape == (20, 2, 25, 2)
    dx.set_value(x_test)
    pp = degp_model.posterior_predicative(trace, n_samples=6, samples_per_step=2, progress_bar=False)
    assert pp["y"].shape == (6, 2, 25, 2)
    assert pp.deterministic["gp"].shape == (6, 2, 25, 2)
