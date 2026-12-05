"""Gaussian Process with derivative observations and hand-derived block derivatives."""

from __future__ import annotations

import math

import torch

from .._data import Data
from ..Distributions._resolve import resolve
from ._kernels import (
    Constant,
    Cosine,
    Kernel,
    Linear,
    Matern,
    Polynomial,
    ProductKernel,
    RBF,
    RationalQuadratic,
    SumKernel,
    _blengthscale,
    _bparam,
    _bscalar,
    _differences,
    _is_named,
    _lengthscale_derivative,
    _prod_except,
    _scalar_derivative,
    _select_active_dims,
    _view,
)
from ._means import ConstantMean, LinearMean, SumMean, ZeroMean
from ._process import (
    ExactGP,
    _BatchContext,
    _accumulate,
    _as_tensor,
    _batched_noise,
    _draw,
    _draw_count,
    _draws_of,
    _expand_batch,
    _feature_count,
    _finish,
    _input_value,
    _is_learnable,
    _jitter_cotangent,
    _noise_diagonal,
    _noise_draws,
    _noise_view,
    _parameter_draws,
    _parameter_shape,
    _resolved_value,
    _sum_to_shape,
    _to_parameter_shape,
    batched_stable_cholesky,
    stable_cholesky,
)


# ----------------------------------------------------------------------------
# Hand-derived kernel value, cross-derivative, and Hessian blocks
# ----------------------------------------------------------------------------


def _accumulate_block_derivs(target, name, blocks):
    """Accumulate ``(dk_ff, dk_fg, dk_gf, dk_gg)`` under parameter ``name``."""
    if name not in target:
        target[name] = blocks
    else:
        prev = target[name]
        target[name] = tuple(a + b for a, b in zip(prev, blocks))


def _broadcast_block_batch(blocks, batch_size):
    return tuple(_expand_batch(b, batch_size) for b in blocks)


def _radial_blocks_from_derivatives(tau_tilde, inv_l2, psi, psi1, psi2, scale, d_features):
    """Build ``(k_ff, k_fg, k_gf, k_gg)`` for ``k = scale * psi(s)`` with ``s = 0.5 * sum_d tau_d^2 / l_d^2``."""
    scale3 = scale.reshape(-1, 1, 1)
    scale4 = scale.reshape(-1, 1, 1, 1)
    scale5 = scale.reshape(-1, 1, 1, 1, 1)
    k_ff = scale3 * psi
    tau_tilde_gf = tau_tilde.movedim(-1, -2)  # (B, N, D, M)
    k_fg = -scale4 * psi1.unsqueeze(-1) * tau_tilde
    k_gf = scale4 * psi1.unsqueeze(-2) * tau_tilde_gf
    inv_l2_mat = torch.diag_embed(inv_l2.expand(inv_l2.shape[0], d_features))[:, None, :, None, :]
    outer_tau = tau_tilde_gf.unsqueeze(-1) * tau_tilde[:, :, None, :, :]  # (B, N, D, M, D)
    k_gg = -scale5 * (psi1[:, :, None, :, None] * inv_l2_mat + psi2[:, :, None, :, None] * outer_tau)
    return k_ff, k_fg, k_gf, k_gg


def _radial_lengthscale_derivs(l_val, l_flat, inv_l2, tau, tau_tilde, v, psi1, psi2, psi3, d_features):
    """Derivative of radial ``(k_ff, k_fg, k_gf, k_gg)`` w.r.t. ``lengthscale``."""
    l_view = _view(l_flat, 4)
    ds_dl = (-(tau_tilde * tau) / l_view).movedim(-1, 1)  # (B, D, N, M)
    tau_tilde_c = tau_tilde.movedim(-1, 1)  # (B, D, N, M)
    tau_tilde_gf = tau_tilde.movedim(-1, -2)  # (B, N, D, M)
    outer_tau = tau_tilde_gf.unsqueeze(-1) * tau_tilde[:, :, None, :, :]  # (B, N, D, M, D)
    inv_l_c = (1.0 / l_flat.expand(-1, d_features))  # (B, D)
    inv_l2_c = inv_l2.expand(-1, d_features)  # (B, D)
    inv_l2_mat = torch.diag_embed(inv_l2_c)[:, None, :, None, :]  # (B, 1, D, 1, D)
    eye_d = torch.eye(d_features, dtype=tau.dtype, device=tau.device)

    v4 = v.reshape(-1, 1, 1, 1)
    v5 = v.reshape(-1, 1, 1, 1, 1)
    v6 = v.reshape(-1, 1, 1, 1, 1, 1)

    dk_ff = v4 * psi1.unsqueeze(1) * ds_dl

    gf_main = psi2[:, None, :, None, :] * ds_dl.unsqueeze(3) * tau_tilde_gf.unsqueeze(1)
    gf_diag_val = -2.0 * inv_l_c[:, :, None, None] * psi1.unsqueeze(1) * tau_tilde_c
    dk_gf = v5 * (gf_main + torch.einsum("ca,bcnm->bcnam", eye_d, gf_diag_val))

    fg_main = -psi2[:, None, :, :, None] * ds_dl.unsqueeze(-1) * tau_tilde.unsqueeze(1)
    fg_diag_val = 2.0 * inv_l_c[:, :, None, None] * psi1.unsqueeze(1) * tau_tilde_c
    dk_fg = v5 * (fg_main + torch.einsum("cd,bcnm->bcnmd", eye_d, fg_diag_val))

    gg_t1 = psi2[:, None, :, None, :, None] * ds_dl[:, :, :, None, :, None] * inv_l2_mat.unsqueeze(1)
    gg_t2 = psi3[:, None, :, None, :, None] * ds_dl[:, :, :, None, :, None] * outer_tau.unsqueeze(1)
    gg_t3_val = -2.0 * (inv_l_c * inv_l2_c)[:, :, None, None] * psi1.unsqueeze(1)
    gg_t3 = torch.einsum("ca,cd,bcnm->bcnamd", eye_d, eye_d, gg_t3_val)
    delta_ac_plus_bc = eye_d[:, None, :, None, None] + eye_d[:, None, None, None, :]
    gg_t4 = (
        -2.0
        * inv_l_c[:, :, None, None, None, None]
        * psi2[:, None, :, None, :, None]
        * outer_tau.unsqueeze(1)
        * delta_ac_plus_bc.unsqueeze(0)
    )
    dk_gg = -v6 * (gg_t1 + gg_t2 + gg_t3 + gg_t4)

    if l_val[0].numel() == 1:
        return (
            dk_ff.sum(dim=1, keepdim=True),
            dk_fg.sum(dim=1, keepdim=True),
            dk_gf.sum(dim=1, keepdim=True),
            dk_gg.sum(dim=1, keepdim=True),
        )
    target_shape = l_val.shape[1:]
    return (
        dk_ff.reshape(dk_ff.shape[0], *target_shape, *dk_ff.shape[2:]),
        dk_fg.reshape(dk_fg.shape[0], *target_shape, *dk_fg.shape[2:]),
        dk_gf.reshape(dk_gf.shape[0], *target_shape, *dk_gf.shape[2:]),
        dk_gg.reshape(dk_gg.shape[0], *target_shape, *dk_gg.shape[2:]),
    )


def _radial_kernel_blocks(kernel, x1, x2, parameter_values, compute_param_grads):
    """Shared block evaluation and derivatives for RBF, Matern32, Matern52, and RationalQuadratic."""
    name = type(kernel).__name__
    l_val, l_flat = _blengthscale(kernel.lengthscale, parameter_values, x1, name)
    v = _bscalar(kernel.variance, parameter_values, x1, "variance", name)
    d = x1.shape[-1]
    tau = _differences(x1, x2)
    inv_l2 = 1.0 / l_flat.square()
    tau_tilde = tau * _view(inv_l2, 4)
    s = 0.5 * (tau * tau_tilde).sum(dim=-1)

    alpha = None
    if isinstance(kernel, RBF):
        psi = torch.exp(-s)
        psi1, psi2, psi3 = -psi, psi, -psi
    elif isinstance(kernel, Matern):
        if kernel.nu == 1.5:
            u = torch.sqrt((6.0 * s).clamp_min(0.0))
            exp_u = torch.exp(-u)
            psi = (1.0 + u) * exp_u
            psi1 = -3.0 * exp_u
            thresh = 1e-12 if u.dtype == torch.float64 else 1e-6
            pos = u > thresh
            safe_u = torch.where(pos, u, torch.ones_like(u))
            psi2 = torch.where(pos, 9.0 * exp_u / safe_u, torch.zeros_like(u))
            psi3 = torch.where(pos, -27.0 * exp_u * (1.0 + u) / safe_u.pow(3), torch.zeros_like(u))
        elif kernel.nu == 2.5:
            u = torch.sqrt((10.0 * s).clamp_min(0.0))
            exp_u = torch.exp(-u)
            psi = (1.0 + u + (1.0 / 3.0) * u.square()) * exp_u
            psi1 = -(5.0 / 3.0) * (1.0 + u) * exp_u
            psi2 = (25.0 / 3.0) * exp_u
            thresh = 1e-12 if u.dtype == torch.float64 else 1e-6
            pos = u > thresh
            safe_u = torch.where(pos, u, torch.ones_like(u))
            psi3 = torch.where(pos, -(125.0 / 3.0) * exp_u / safe_u, torch.zeros_like(u))
        else:
            raise NotImplementedError(
                f"ExactGP (derivative observations) supports Matern32 (nu=1.5) and Matern52 (nu=2.5); got nu={kernel.nu}."
            )
    elif isinstance(kernel, RationalQuadratic):
        alpha = _bscalar(kernel.alpha, parameter_values, x1, "alpha", name).reshape(-1, 1, 1)
        q = 1.0 + s / alpha
        psi = q.pow(-alpha)
        psi1 = -q.pow(-alpha - 1.0)
        psi2 = ((alpha + 1.0) / alpha) * q.pow(-alpha - 2.0)
        psi3 = -((alpha + 1.0) * (alpha + 2.0) / alpha.square()) * q.pow(-alpha - 3.0)
    else:
        raise TypeError(f"Unsupported radial kernel: {name}")

    unit_blocks = _radial_blocks_from_derivatives(tau_tilde, inv_l2, psi, psi1, psi2, torch.ones_like(v), d)
    v_shapes = (v.reshape(-1, 1, 1), v.reshape(-1, 1, 1, 1), v.reshape(-1, 1, 1, 1), v.reshape(-1, 1, 1, 1, 1))
    blocks = tuple(vs * ub for vs, ub in zip(v_shapes, unit_blocks))
    if not compute_param_grads:
        return blocks, {}

    param_blocks = {}
    if _is_named(kernel.variance):
        _accumulate_block_derivs(param_blocks, kernel.variance.name, tuple(ub.unsqueeze(1) for ub in unit_blocks))
    if _is_named(kernel.lengthscale):
        l_derivs = _radial_lengthscale_derivs(l_val, l_flat, inv_l2, tau, tau_tilde, v, psi1, psi2, psi3, d)
        _accumulate_block_derivs(param_blocks, kernel.lengthscale.name, l_derivs)
    if isinstance(kernel, RationalQuadratic) and _is_named(kernel.alpha):
        log_q = torch.log(q)
        d_psi = psi * (s / (alpha * q) - log_q)
        d_psi1 = -psi1 * (log_q - (alpha + 1.0) * s / (alpha.square() * q))
        d_psi2 = psi2 * (-1.0 / (alpha * (alpha + 1.0)) - log_q + (alpha + 2.0) * s / (alpha.square() * q))
        a_blocks = _radial_blocks_from_derivatives(tau_tilde, inv_l2, d_psi, d_psi1, d_psi2, v, d)
        _accumulate_block_derivs(param_blocks, kernel.alpha.name, tuple(ab.unsqueeze(1) for ab in a_blocks))
    return blocks, param_blocks


def _constant_kernel_blocks(kernel, x1, x2, parameter_values, compute_param_grads):
    v = _bscalar(kernel.variance, parameter_values, x1, "variance", "Constant")
    b, n, m, d = v.shape[0], x1.shape[1], x2.shape[1], x1.shape[2]
    ones = torch.ones((1, n, m), dtype=x1.dtype, device=x1.device)
    zeros_fg = torch.zeros((1, n, m, d), dtype=x1.dtype, device=x1.device)
    zeros_gf = torch.zeros((1, n, d, m), dtype=x1.dtype, device=x1.device)
    zeros_gg = torch.zeros((1, n, d, m, d), dtype=x1.dtype, device=x1.device)
    blocks = (v.reshape(b, 1, 1) * ones, zeros_fg, zeros_gf, zeros_gg)
    if not compute_param_grads or not _is_named(kernel.variance):
        return blocks, {}
    return blocks, {kernel.variance.name: (ones.unsqueeze(1), zeros_fg.unsqueeze(1), zeros_gf.unsqueeze(1), zeros_gg.unsqueeze(1))}


def _linear_kernel_blocks(kernel, x1, x2, parameter_values, compute_param_grads):
    v, offset_val, offset, left, right = kernel._centred(x1, x2, parameter_values)
    b = max(v.shape[0], left.shape[0], right.shape[0])
    n, m, d = x1.shape[1], x2.shape[1], x1.shape[2]
    unit_ff = left @ right.transpose(-2, -1)  # (B_x, N, M)
    unit_fg = left.unsqueeze(-2).expand(-1, n, m, d)  # ∂k/∂x2_b = x1_b - c_b
    unit_gf = right.transpose(-2, -1).unsqueeze(1).expand(-1, n, d, m)  # ∂k/∂x1_a = x2_a - c_a
    eye_d = torch.eye(d, dtype=x1.dtype, device=x1.device)[None, None, :, None, :].expand(1, n, d, m, d)
    unit_blocks = (unit_ff, unit_fg, unit_gf, eye_d)
    v_shapes = (v.reshape(-1, 1, 1), v.reshape(-1, 1, 1, 1), v.reshape(-1, 1, 1, 1), v.reshape(-1, 1, 1, 1, 1))
    blocks = tuple(vs * ub for vs, ub in zip(v_shapes, unit_blocks))
    if not compute_param_grads:
        return blocks, {}

    param_blocks = {}
    if _is_named(kernel.variance):
        _accumulate_block_derivs(param_blocks, kernel.variance.name, tuple(ub.unsqueeze(1) for ub in unit_blocks))
    if _is_named(kernel.offset):
        v5 = v.reshape(-1, 1, 1, 1, 1)
        d_ff_feat = v.reshape(-1, 1, 1, 1) * (2.0 * offset.unsqueeze(1) - x1.unsqueeze(-2) - x2.unsqueeze(-3))
        d_ff = d_ff_feat.movedim(-1, 1)  # (B, D, N, M)
        eye_c = torch.eye(d, dtype=x1.dtype, device=x1.device)
        d_fg = -v5 * eye_c[:, None, None, :].expand(1, d, n, m, d)
        d_gf = -v5 * eye_c[:, None, :, None].expand(1, d, n, d, m)
        d_gg = torch.zeros((1, d, n, d, m, d), dtype=x1.dtype, device=x1.device)
        if offset_val[0].numel() == 1:
            o_blocks = (d_ff.sum(dim=1, keepdim=True), d_fg.sum(dim=1, keepdim=True), d_gf.sum(dim=1, keepdim=True), d_gg[:, :1])
        else:
            o_blocks = (
                d_ff.reshape(d_ff.shape[0], *offset_val.shape[1:], n, m),
                d_fg.reshape(d_fg.shape[0], *offset_val.shape[1:], n, m, d),
                d_gf.reshape(d_gf.shape[0], *offset_val.shape[1:], n, d, m),
                d_gg.reshape(1, *offset_val.shape[1:], n, d, m, d),
            )
        _accumulate_block_derivs(param_blocks, kernel.offset.name, o_blocks)
    return blocks, param_blocks


def _scatter_derivative_blocks(blocks, active_dims, d_full, dtype, device):
    """Scatter ``(k_ff, k_fg, k_gf, k_gg)`` from active-dim space ``D_sub`` into full ``D_full``."""
    if active_dims is None:
        return blocks
    k_ff, k_fg, k_gf, k_gg = blocks
    b_fg = k_fg.shape[:-3]
    n, m = k_fg.shape[-3], k_fg.shape[-2]
    out_fg = torch.zeros((*b_fg, n, m, d_full), dtype=dtype, device=device)
    out_gf = torch.zeros((*k_gf.shape[:-3], n, d_full, m), dtype=dtype, device=device)
    out_gg = torch.zeros((*k_gg.shape[:-4], n, d_full, m, d_full), dtype=dtype, device=device)
    if isinstance(active_dims, slice):
        out_fg[..., active_dims] = k_fg
        out_gf[..., active_dims, :] = k_gf
        out_gg[..., active_dims, :, active_dims] = k_gg
    else:
        idx = torch.tensor([d % d_full for d in active_dims], dtype=torch.long, device=device)
        out_fg.index_add_(-1, idx, k_fg)
        out_gf.index_add_(-2, idx, k_gf)
        tmp_gg = torch.zeros((*k_gg.shape[:-4], n, d_full, m, k_gg.shape[-1]), dtype=dtype, device=device)
        tmp_gg.index_add_(-3, idx, k_gg)
        out_gg.index_add_(-1, idx, tmp_gg)
    return k_ff, out_fg, out_gf, out_gg


def _polynomial_kernel_blocks(kernel, x1, x2, parameter_values, compute_param_grads):
    v, _, x1_sub, x2_sub, inner = kernel._geometry(x1, x2, parameter_values)
    d_full = x1.shape[-1]
    deg = kernel.degree
    s0 = inner.pow(deg)
    s1 = float(deg) * (torch.ones_like(inner) if deg == 1 else inner.pow(deg - 1))
    s2 = float(deg * (deg - 1)) * (torch.zeros_like(inner) if deg < 2 else (torch.ones_like(inner) if deg == 2 else inner.pow(deg - 2)))
    s3 = float(deg * (deg - 1) * (deg - 2)) * (torch.zeros_like(inner) if deg < 3 else (torch.ones_like(inner) if deg == 3 else inner.pow(deg - 3)))

    def build_blocks(c0, c1, c2, scale):
        sc3 = scale.reshape(-1, 1, 1)
        sc4 = scale.reshape(-1, 1, 1, 1)
        sc5 = scale.reshape(-1, 1, 1, 1, 1)
        ff = sc3 * c0
        fg = sc4 * c1.unsqueeze(-1) * x1_sub.unsqueeze(-2)
        gf = sc4 * c1.unsqueeze(-2) * x2_sub.transpose(-2, -1).unsqueeze(1)
        eye_sub = torch.eye(x1_sub.shape[-1], dtype=x1.dtype, device=x1.device)[None, None, :, None, :]
        outer = x2_sub.transpose(-2, -1).unsqueeze(1).unsqueeze(-1) * x1_sub.unsqueeze(-2).unsqueeze(-3)
        gg = sc5 * (c1[:, :, None, :, None] * eye_sub + c2[:, :, None, :, None] * outer)
        return _scatter_derivative_blocks((ff, fg, gf, gg), kernel.active_dims, d_full, x1.dtype, x1.device)

    unit_blocks = build_blocks(s0, s1, s2, torch.ones_like(v))
    blocks = build_blocks(s0, s1, s2, v)
    if not compute_param_grads:
        return blocks, {}
    param_blocks = {}
    if _is_named(kernel.variance):
        _accumulate_block_derivs(param_blocks, kernel.variance.name, tuple(ub.unsqueeze(1) for ub in unit_blocks))
    if _is_named(kernel.offset):
        off_blocks = build_blocks(s1, s2, s3, v)
        _accumulate_block_derivs(param_blocks, kernel.offset.name, tuple(ob.unsqueeze(1) for ob in off_blocks))
    return blocks, param_blocks


def _prod_except_two(values):
    """For ``values`` ``(..., D)``, return ``(..., D, D)`` where entry ``(a, b)`` for ``a != b`` is ``Π_{d != a, b} values[..., d]``."""
    d = values.shape[-1]
    if d <= 1:
        return torch.ones((*values.shape[:-1], d, d), dtype=values.dtype, device=values.device)
    if d == 2:
        return torch.ones((*values.shape[:-1], 2, 2), dtype=values.dtype, device=values.device)
    result = torch.ones((*values.shape[:-1], d, d), dtype=values.dtype, device=values.device)
    for a in range(d):
        for b in range(a + 1, d):
            others = [k for k in range(d) if k != a and k != b]
            prod = values[..., others].prod(dim=-1)
            result[..., a, b] = prod
            result[..., b, a] = prod
    return result


def _cosine_kernel_blocks(kernel, x1, x2, parameter_values, compute_param_grads):
    value, lengthscale, l_view, v, phase, cosines, product, _ = kernel._geometry(x1, x2, parameter_values)
    d_full = x1.shape[-1]
    d_sub = cosines.shape[-1]
    sines = torch.sin(phase)
    p_ex1 = _prod_except(cosines)  # (B, N, M, D_sub)
    p_ex2 = _prod_except_two(cosines)  # (B, N, M, D_sub, D_sub)
    l_flat = l_view.reshape(l_view.shape[0], -1).expand(-1, d_sub)  # (B, D_sub)
    l_4 = l_flat[:, None, None, :]
    s_over_l = sines / l_4  # (B, N, M, D_sub)

    eye_sub = torch.eye(d_sub, dtype=x1.dtype, device=x1.device)
    off_diag = (1.0 - eye_sub)[None, None, None, :, :]

    def build_blocks(scale):
        sc3 = scale.reshape(-1, 1, 1)
        sc4 = scale.reshape(-1, 1, 1, 1)
        sc5 = scale.reshape(-1, 1, 1, 1, 1)
        ff = sc3 * product
        fg_sub = sc4 * p_ex1 * s_over_l
        gf_sub = -fg_sub.movedim(-1, -2)
        diag_gg = product.unsqueeze(-1) / l_4.square()  # (B, N, M, D_sub)
        off_gg = -p_ex2 * s_over_l.unsqueeze(-1) * s_over_l.unsqueeze(-2)  # (B, N, M, D_sub, D_sub)
        gg_sub_nmab = off_diag * off_gg + torch.diag_embed(diag_gg)  # (B, N, M, D_a, D_b)
        gg_sub = sc5 * gg_sub_nmab.movedim(-2, -3)  # (B, N, D_a, M, D_b)
        return _scatter_derivative_blocks((ff, fg_sub, gf_sub, gg_sub), kernel.active_dims, d_full, x1.dtype, x1.device)

    unit_blocks = build_blocks(torch.ones_like(v))
    blocks = build_blocks(v)
    if not compute_param_grads:
        return blocks, {}

    param_blocks = {}
    if _is_named(kernel.variance):
        _accumulate_block_derivs(param_blocks, kernel.variance.name, tuple(ub.unsqueeze(1) for ub in unit_blocks))
    if _is_named(kernel.lengthscale):
        # Differentiate each block w.r.t. l_c for c in 0..d_sub-1
        n, m = x1.shape[1], x2.shape[1]
        b_size = max(v.shape[0], cosines.shape[0])
        # All tensors with batch B:
        cos_b = _expand_batch(cosines, b_size)
        sin_b = _expand_batch(sines, b_size)
        ph_b = _expand_batch(phase, b_size)
        l_b = _expand_batch(l_flat, b_size)  # (B, D_sub)
        v_b = _expand_batch(v, b_size)
        dk_ff_list, dk_fg_list, dk_gf_list, dk_gg_list = [], [], [], []
        for c in range(d_sub):
            # Replace factor c by dc_c/dl_c, ds_c/dl_c, etc.
            l_c = l_b[:, c].reshape(b_size, 1, 1)
            u_c = ph_b[..., c]
            c_c = cos_b[..., c]
            s_c = sin_b[..., c]
            dc_dl = u_c * s_c / l_c  # (B, N, M)
            d_sol_dl = -(s_c + u_c * c_c) / l_c.square()  # d(sin(u_c)/l_c)/dl_c
            d_col2_dl = (u_c * s_c - 2.0 * c_c) / l_c.pow(3)  # d(cos(u_c)/l_c^2)/dl_c

            p_ex_c = p_ex1[..., c]  # (B, N, M)
            dk_ff_c = v_b.reshape(b_size, 1, 1) * p_ex_c * dc_dl  # (B, N, M)

            # dk_fg_c: (B, N, M, D_sub)
            fg_cols = []
            for b_dim in range(d_sub):
                if b_dim == c:
                    fg_cols.append(v_b.reshape(b_size, 1, 1) * p_ex_c * d_sol_dl)
                else:
                    fg_cols.append(v_b.reshape(b_size, 1, 1) * p_ex2[..., b_dim, c] * (sin_b[..., b_dim] / l_b[:, b_dim].reshape(b_size, 1, 1)) * dc_dl)
            dk_fg_c = torch.stack(fg_cols, dim=-1)  # (B, N, M, D_sub)
            dk_gf_c = -dk_fg_c.movedim(-1, -2)  # (B, N, D_sub, M)

            # dk_gg_c: (B, N, D_sub, M, D_sub)
            gg_rows = []
            for a_dim in range(d_sub):
                gg_cols = []
                for b_dim in range(d_sub):
                    if a_dim == b_dim:
                        if a_dim == c:
                            entry = v_b.reshape(b_size, 1, 1) * p_ex_c * d_col2_dl
                        else:
                            l_a = l_b[:, a_dim].reshape(b_size, 1, 1)
                            entry = v_b.reshape(b_size, 1, 1) * p_ex2[..., a_dim, c] * (cos_b[..., a_dim] / l_a.square()) * dc_dl
                    else:
                        if a_dim == c:
                            l_b_d = l_b[:, b_dim].reshape(b_size, 1, 1)
                            entry = -v_b.reshape(b_size, 1, 1) * p_ex2[..., a_dim, b_dim] * (sin_b[..., b_dim] / l_b_d) * d_sol_dl
                        elif b_dim == c:
                            l_a_d = l_b[:, a_dim].reshape(b_size, 1, 1)
                            entry = -v_b.reshape(b_size, 1, 1) * p_ex2[..., a_dim, b_dim] * (sin_b[..., a_dim] / l_a_d) * d_sol_dl
                        else:
                            others = [k for k in range(d_sub) if k not in (a_dim, b_dim, c)]
                            p_ex3 = cos_b[..., others].prod(dim=-1) if others else torch.ones_like(dc_dl)
                            l_a_d = l_b[:, a_dim].reshape(b_size, 1, 1)
                            l_b_d = l_b[:, b_dim].reshape(b_size, 1, 1)
                            entry = -v_b.reshape(b_size, 1, 1) * p_ex3 * (sin_b[..., a_dim] / l_a_d) * (sin_b[..., b_dim] / l_b_d) * dc_dl
                    gg_cols.append(entry)
                gg_rows.append(torch.stack(gg_cols, dim=-1))  # (B, N, M, D_sub)
            dk_gg_c = torch.stack(gg_rows, dim=2)  # (B, N, D_sub, M, D_sub)
            s_ff, s_fg, s_gf, s_gg = _scatter_derivative_blocks(
                (dk_ff_c, dk_fg_c, dk_gf_c, dk_gg_c), kernel.active_dims, d_full, x1.dtype, x1.device
            )
            dk_ff_list.append(s_ff)
            dk_fg_list.append(s_fg)
            dk_gf_list.append(s_gf)
            dk_gg_list.append(s_gg)

        dk_ff = torch.stack(dk_ff_list, dim=1)
        dk_fg = torch.stack(dk_fg_list, dim=1)
        dk_gf = torch.stack(dk_gf_list, dim=1)
        dk_gg = torch.stack(dk_gg_list, dim=1)
        if value[0].numel() == 1:
            l_blocks = (
                dk_ff.sum(dim=1, keepdim=True),
                dk_fg.sum(dim=1, keepdim=True),
                dk_gf.sum(dim=1, keepdim=True),
                dk_gg.sum(dim=1, keepdim=True),
            )
        else:
            p_shape = value.shape[1:]
            l_blocks = (
                dk_ff.reshape(b_size, *p_shape, n, m),
                dk_fg.reshape(b_size, *p_shape, n, m, d_full),
                dk_gf.reshape(b_size, *p_shape, n, d_full, m),
                dk_gg.reshape(b_size, *p_shape, n, d_full, m, d_full),
            )
        _accumulate_block_derivs(param_blocks, kernel.lengthscale.name, l_blocks)
    return blocks, param_blocks


def _binary_product_blocks(a, b):
    """Product rule for two block tuples ``(ff, fg, gf, gg)``."""
    a_ff, a_fg, a_gf, a_gg = a
    b_ff, b_fg, b_gf, b_gg = b
    c_ff = a_ff * b_ff
    c_fg = a_ff.unsqueeze(-1) * b_fg + a_fg * b_ff.unsqueeze(-1)
    c_gf = a_ff.unsqueeze(-2) * b_gf + a_gf * b_ff.unsqueeze(-2)
    c_gg = (
        a_ff[:, :, None, :, None] * b_gg
        + a_gg * b_ff[:, :, None, :, None]
        + a_gf.unsqueeze(-1) * b_fg[:, :, None, :, :]
        + b_gf.unsqueeze(-1) * a_fg[:, :, None, :, :]
    )
    return c_ff, c_fg, c_gf, c_gg


def _multiply_blocks_with_deriv(a, da):
    """Apply ``da`` (with parameter axes ``*P`` after ``B``) against ``b`` via product rule."""
    # Helper: broadcast a's (B, ...) with da's (B, *P, ...)
    return tuple(
        da_i * b_i.reshape(b_i.shape[0], *([1] * (da_i.ndim - b_i.ndim)), *b_i.shape[1:])
        for da_i, b_i in zip(da, a)
    )


def _binary_product_derivs(a, da_dict, b, db_dict):
    """Differentiate ``_binary_product_blocks(a, b)`` w.r.t. all parameters in ``da_dict`` and ``db_dict``."""
    a_ff, a_fg, a_gf, a_gg = a
    b_ff, b_fg, b_gf, b_gg = b
    result = {}

    def add_half(d_dict, other):
        o_ff, o_fg, o_gf, o_gg = other
        for name, (d_ff, d_fg, d_gf, d_gg) in d_dict.items():
            pad = (1,) * (d_ff.ndim - 3)
            off = o_ff.reshape(o_ff.shape[0], *pad, *o_ff.shape[1:])
            ofg = o_fg.reshape(o_fg.shape[0], *pad, *o_fg.shape[1:])
            ogf = o_gf.reshape(o_gf.shape[0], *pad, *o_gf.shape[1:])
            ogg = o_gg.reshape(o_gg.shape[0], *pad, *o_gg.shape[1:])
            c_ff = d_ff * off
            c_fg = d_ff.unsqueeze(-1) * ofg + d_fg * off.unsqueeze(-1)
            c_gf = d_ff.unsqueeze(-2) * ogf + d_gf * off.unsqueeze(-2)
            c_gg = (
                d_ff[..., :, None, :, None] * ogg
                + d_gg * off[..., :, None, :, None]
                + d_gf.unsqueeze(-1) * ofg[..., :, None, :, :]
                + ogf.unsqueeze(-1) * d_fg[..., :, None, :, :]
            )
            _accumulate_block_derivs(result, name, (c_ff, c_fg, c_gf, c_gg))

    add_half(da_dict, b)
    add_half(db_dict, a)
    return result


def _kernel_derivative_blocks(kernel, x1, x2, parameter_values, compute_param_grads=True):
    """Compute ``(blocks, param_blocks)`` for supported kernels."""
    if isinstance(kernel, (RBF, Matern, RationalQuadratic)):
        return _radial_kernel_blocks(kernel, x1, x2, parameter_values, compute_param_grads)
    if isinstance(kernel, Constant):
        return _constant_kernel_blocks(kernel, x1, x2, parameter_values, compute_param_grads)
    if isinstance(kernel, Linear):
        return _linear_kernel_blocks(kernel, x1, x2, parameter_values, compute_param_grads)
    if isinstance(kernel, Polynomial):
        return _polynomial_kernel_blocks(kernel, x1, x2, parameter_values, compute_param_grads)
    if isinstance(kernel, Cosine):
        return _cosine_kernel_blocks(kernel, x1, x2, parameter_values, compute_param_grads)
    if isinstance(kernel, SumKernel):
        total_blocks = None
        total_params = {}
        for part in kernel.kernels:
            if isinstance(part, Kernel):
                blocks, p_blocks = _kernel_derivative_blocks(part, x1, x2, parameter_values, compute_param_grads)
            elif not callable(part):
                val = torch.as_tensor(part, dtype=x1.dtype, device=x1.device)
                n, m, d = x1.shape[1], x2.shape[1], x1.shape[2]
                blocks = (
                    val.reshape(1, 1, 1).expand(1, n, m),
                    torch.zeros((1, n, m, d), dtype=x1.dtype, device=x1.device),
                    torch.zeros((1, n, d, m), dtype=x1.dtype, device=x1.device),
                    torch.zeros((1, n, d, m, d), dtype=x1.dtype, device=x1.device),
                )
                p_blocks = {}
            else:
                raise NotImplementedError("ExactGP (derivative observations) does not support plain callables in SumKernel.")
            total_blocks = blocks if total_blocks is None else tuple(a + b for a, b in zip(total_blocks, blocks))
            for name, p_b in p_blocks.items():
                _accumulate_block_derivs(total_params, name, p_b)
        return total_blocks, total_params
    if isinstance(kernel, ProductKernel):
        acc_blocks = None
        acc_params = {}
        for part in kernel.kernels:
            if isinstance(part, Kernel):
                blocks, p_blocks = _kernel_derivative_blocks(part, x1, x2, parameter_values, compute_param_grads)
            elif not callable(part):
                val = torch.as_tensor(part, dtype=x1.dtype, device=x1.device)
                n, m, d = x1.shape[1], x2.shape[1], x1.shape[2]
                blocks = (
                    val.reshape(1, 1, 1).expand(1, n, m),
                    torch.zeros((1, n, m, d), dtype=x1.dtype, device=x1.device),
                    torch.zeros((1, n, d, m), dtype=x1.dtype, device=x1.device),
                    torch.zeros((1, n, d, m, d), dtype=x1.dtype, device=x1.device),
                )
                p_blocks = {}
            else:
                raise NotImplementedError("ExactGP (derivative observations) does not support plain callables in ProductKernel.")
            if acc_blocks is None:
                acc_blocks, acc_params = blocks, p_blocks
            else:
                acc_params = _binary_product_derivs(acc_blocks, acc_params, blocks, p_blocks)
                acc_blocks = _binary_product_blocks(acc_blocks, blocks)
        return acc_blocks, acc_params
    raise NotImplementedError(
        f"ExactGP (derivative observations) does not support kernel {type(kernel).__name__}. "
        "Supported kernels: RBF, Matern32, Matern52, RationalQuadratic, Linear, Constant, "
        "Polynomial, Cosine, SumKernel, and ProductKernel."
    )


def _assemble_joint_blocks(
    kernel,
    x_f,
    x_g,
    parameter_values,
    observe_values=True,
    compute_param_grads=True,
    predict_values=True,
    predict_grads=True,
    x_test=None,
):
    """Assemble flattened covariance matrix and parameter derivatives.

    When ``x_test is None`` builds the square training matrix on ``(x_f, x_g)``.
    When ``x_test is not None`` builds the cross matrix between ``x_test``
    (rows) and ``(x_f, x_g)`` (columns).
    """
    if x_test is None:
        # Training-training covariance matrix
        d = x_g.shape[-1]
        if not observe_values:
            blocks, p_blocks = _kernel_derivative_blocks(kernel, x_g, x_g, parameter_values, compute_param_grads)
            n_g = x_g.shape[1]
            k_mat = blocks[3].reshape(blocks[3].shape[0], n_g * d, n_g * d)
            p_mats = {
                name: pb[3].reshape(*pb[3].shape[:-4], n_g * d, n_g * d)
                for name, pb in p_blocks.items()
            }
            return k_mat, p_mats

        n_f, n_g = x_f.shape[1], x_g.shape[1]
        same = (x_f is x_g) or (x_f.shape == x_g.shape and torch.equal(x_f, x_g))
        if same:
            blocks, p_blocks = _kernel_derivative_blocks(kernel, x_f, x_f, parameter_values, compute_param_grads)
            k_ff, k_fg, k_gf, k_gg = blocks
            b_size = max(k_ff.shape[0], k_fg.shape[0], k_gf.shape[0], k_gg.shape[0])
            k_ff = _expand_batch(k_ff, b_size)
            k_fg = _expand_batch(k_fg, b_size).reshape(b_size, n_f, n_g * d)
            k_gf = _expand_batch(k_gf, b_size).reshape(b_size, n_g * d, n_f)
            k_gg = _expand_batch(k_gg, b_size).reshape(b_size, n_g * d, n_g * d)
            top = torch.cat([k_ff, k_fg], dim=-1)
            bot = torch.cat([k_gf, k_gg], dim=-1)
            k_mat = torch.cat([top, bot], dim=-2)
            p_mats = {}
            for name, (dk_ff, dk_fg, dk_gf, dk_gg) in p_blocks.items():
                pb_size = max(dk_ff.shape[0], dk_fg.shape[0], dk_gf.shape[0], dk_gg.shape[0])
                p_shape = dk_ff.shape[1:-2]
                dk_ff_e = _expand_batch(dk_ff, pb_size)
                dk_fg_e = _expand_batch(dk_fg, pb_size).reshape(pb_size, *p_shape, n_f, n_g * d)
                dk_gf_e = _expand_batch(dk_gf, pb_size).reshape(pb_size, *p_shape, n_g * d, n_f)
                dk_gg_e = _expand_batch(dk_gg, pb_size).reshape(pb_size, *p_shape, n_g * d, n_g * d)
                p_top = torch.cat([dk_ff_e, dk_fg_e], dim=-1)
                p_bot = torch.cat([dk_gf_e, dk_gg_e], dim=-1)
                p_mats[name] = torch.cat([p_top, p_bot], dim=-2)
            return k_mat, p_mats

        # Separate x_f and x_g
        b_ff, p_ff = _kernel_derivative_blocks(kernel, x_f, x_f, parameter_values, compute_param_grads)
        b_fg, p_fg = _kernel_derivative_blocks(kernel, x_f, x_g, parameter_values, compute_param_grads)
        b_gg, p_gg = _kernel_derivative_blocks(kernel, x_g, x_g, parameter_values, compute_param_grads)
        k_ff = b_ff[0]
        k_fg = b_fg[1].reshape(b_fg[1].shape[0], n_f, n_g * d)
        k_gf = k_fg.transpose(-2, -1)
        k_gg = b_gg[3].reshape(b_gg[3].shape[0], n_g * d, n_g * d)
        b_size = max(k_ff.shape[0], k_fg.shape[0], k_gg.shape[0])
        top = torch.cat([_expand_batch(k_ff, b_size), _expand_batch(k_fg, b_size)], dim=-1)
        bot = torch.cat([_expand_batch(k_gf, b_size), _expand_batch(k_gg, b_size)], dim=-1)
        k_mat = torch.cat([top, bot], dim=-2)
        p_mats = {}
        for name in p_ff:
            dk_ff = p_ff[name][0]
            dk_fg = p_fg[name][1]
            dk_gg = p_gg[name][3]
            pb_size = max(dk_ff.shape[0], dk_fg.shape[0], dk_gg.shape[0])
            p_shape = dk_ff.shape[1:-2]
            dk_ff_e = _expand_batch(dk_ff, pb_size)
            dk_fg_e = _expand_batch(dk_fg, pb_size).reshape(pb_size, *p_shape, n_f, n_g * d)
            dk_gf_e = dk_fg_e.transpose(-2, -1)
            dk_gg_e = _expand_batch(dk_gg, pb_size).reshape(pb_size, *p_shape, n_g * d, n_g * d)
            p_top = torch.cat([dk_ff_e, dk_fg_e], dim=-1)
            p_bot = torch.cat([dk_gf_e, dk_gg_e], dim=-1)
            p_mats[name] = torch.cat([p_top, p_bot], dim=-2)
        return k_mat, p_mats

    # Cross covariance: x_test vs (x_f, x_g)
    n_test = x_test.shape[1]
    d = x_test.shape[-1]
    rows = []
    if observe_values:
        b_tf, _ = _kernel_derivative_blocks(kernel, x_test, x_f, parameter_values, compute_param_grads=False)
        n_f = x_f.shape[1]
        if predict_values and predict_grads:
            rows_f = [b_tf[0]]
            rows_g = [b_tf[2].reshape(b_tf[2].shape[0], n_test * d, n_f)]
        elif predict_values:
            rows_f = [b_tf[0]]
            rows_g = []
        else:
            rows_f = []
            rows_g = [b_tf[2].reshape(b_tf[2].shape[0], n_test * d, n_f)]
    else:
        rows_f, rows_g = [], []

    b_tg, _ = _kernel_derivative_blocks(kernel, x_test, x_g, parameter_values, compute_param_grads=False)
    n_g = x_g.shape[1]
    if predict_values:
        rows_f.append(b_tg[1].reshape(b_tg[1].shape[0], n_test, n_g * d))
    if predict_grads:
        rows_g.append(b_tg[3].reshape(b_tg[3].shape[0], n_test * d, n_g * d))

    parts = []
    if rows_f:
        b_f = max(r.shape[0] for r in rows_f)
        parts.append(torch.cat([_expand_batch(r, b_f) for r in rows_f], dim=-1))
    if rows_g:
        b_g = max(r.shape[0] for r in rows_g)
        parts.append(torch.cat([_expand_batch(r, b_g) for r in rows_g], dim=-1))
    b_all = max(p.shape[0] for p in parts)
    return torch.cat([_expand_batch(p, b_all) for p in parts], dim=-2), {}


# ----------------------------------------------------------------------------
# Mean function values and gradients
# ----------------------------------------------------------------------------


def _mean_values_and_grads(mean, x, parameter_values):
    """Return ``(m(x), dm_dx)`` with shapes ``(B, N)`` and ``(B, N, D)``."""
    b, n, d = x.shape
    if isinstance(mean, ZeroMean):
        return (
            torch.zeros((1, n), dtype=x.dtype, device=x.device),
            torch.zeros((1, n, d), dtype=x.dtype, device=x.device),
        )
    if isinstance(mean, ConstantMean):
        val = mean.batch_evaluate(x, parameter_values)
        return val, torch.zeros((1, n, d), dtype=x.dtype, device=x.device)
    if isinstance(mean, LinearMean):
        _, weights = mean._weights(x, parameter_values)
        val = mean.batch_evaluate(x, parameter_values)
        grad = weights.unsqueeze(-2).expand(weights.shape[0], n, d)
        return val, grad
    if isinstance(mean, SumMean):
        total_val, total_grad = None, None
        for part in mean.means:
            v, g = _mean_values_and_grads(part, x, parameter_values)
            total_val = v if total_val is None else total_val + v
            total_grad = g if total_grad is None else total_grad + g
        return total_val, total_grad
    raise NotImplementedError(
        f"ExactGP (derivative observations) does not support mean function {type(mean).__name__}; "
        "supported means are ZeroMean, ConstantMean, LinearMean, and SumMean."
    )


def _mean_joint_param_grads(mean, x_f, x_g, cot_f, cot_g, parameter_values, context, shape_of):
    """Add ``⟨cot_f, ∂m(x_f)/∂θ⟩ + ⟨cot_g, ∂∇m(x_g)/∂θ⟩`` to ``grads``."""
    grads = {}
    if isinstance(mean, ZeroMean):
        return grads

    def add_for(part):
        if isinstance(part, ZeroMean):
            return
        if isinstance(part, ConstantMean):
            if cot_f is not None and _is_named(part.value):
                g = cot_f.sum(dim=-1, keepdim=True)
                _accumulate(grads, part.value.name, _to_parameter_shape(g, shape_of(part.value)))
            return
        if isinstance(part, LinearMean):
            if _is_named(part.coefficients):
                _, weights = part._weights(x_g, parameter_values)
                b_size = max(x_f.shape[0], x_g.shape[0], weights.shape[0], cot_g.shape[0])
                grad_w = torch.zeros((b_size, x_g.shape[-1]), dtype=x_g.dtype, device=x_g.device)
                if cot_f is not None:
                    grad_w = grad_w + (cot_f.unsqueeze(-1) * x_f).sum(dim=-2)
                if cot_g is not None:
                    grad_w = grad_w + cot_g.sum(dim=-2)
                _accumulate(grads, part.coefficients.name, _to_parameter_shape(grad_w, shape_of(part.coefficients)))
            if cot_f is not None and _is_named(part.intercept):
                g = cot_f.sum(dim=-1, keepdim=True)
                _accumulate(grads, part.intercept.name, _to_parameter_shape(g, shape_of(part.intercept)))
            return
        if isinstance(part, SumMean):
            for sub in part.means:
                add_for(sub)
            return
        raise NotImplementedError(f"ExactGP (derivative observations) does not support mean function {type(part).__name__}.")

    add_for(mean)
    return grads


# ----------------------------------------------------------------------------
# _DerivativeExactGP
# ----------------------------------------------------------------------------


class _DerivativeExactGP(ExactGP):
    r""":class:`ExactGP` variant conditioned on function values and/or partial derivatives.

    Models joint observations of :math:`f(\mathbf{x})` and :math:`\nabla f(\mathbf{x})`
    with independent Gaussian noise :math:`\sigma_f^2` on values and
    :math:`\sigma_\nabla^2` on derivatives.
    """

    _description = "Exact GP"
    _training_grad_inputs_data = None
    _training_grad_noise_data = None

    def _init_variant(self, inducing_points, method, n_outputs, observe_values, grad_inputs, grad_noise_variance):
        if method is not None or n_outputs is not None:
            raise ValueError("ExactGP method and n_outputs need inducing_points.")
        if self.warp is not None:
            raise NotImplementedError("ExactGP with derivative observations does not support input warping.")
        self.observe_derivatives = True
        self._shared_noise = grad_noise_variance is None
        self.grad_noise_variance = self.noise_variance if grad_noise_variance is None else grad_noise_variance
        self.grad_inputs = grad_inputs
        self.observe_values = bool(observe_values)
        if grad_inputs is not None:
            self.add_dependency(grad_inputs)
        if not self._shared_noise:
            self.add_dependency(self.grad_noise_variance)

    def _validate_noise(self):
        n_f = _feature_count(self.inputs)
        g_src = self.inputs if self.grad_inputs is None else self.grad_inputs
        n_g = _feature_count(g_src)
        d = self._feature_dim(g_src)
        if self.observe_values:
            _noise_view(self._training_noise_value(), (n_f,), "Exact GP noise_variance")
        g_noise = self._training_grad_noise_value()
        if not (
            self._shared_noise
            and self.observe_values
            and self.grad_inputs is None
            and g_noise.numel() == n_f
            and n_f > 1
            and g_noise.ndim == 1
        ):
            _noise_view(g_noise, (n_g, d), "Exact GP grad_noise_variance")

    @staticmethod
    def _feature_dim(x):
        x = _as_tensor(_input_value(x))
        if x.ndim <= 1:
            return 1
        return x.shape[-1]

    @property
    def event_shape(self):
        if not self.observe_values:
            g_src = self.inputs if self.grad_inputs is None else self.grad_inputs
            return (_feature_count(g_src), self._feature_dim(g_src))
        if self.grad_inputs is None:
            return (_feature_count(self.inputs), 1 + self._feature_dim(self.inputs))
        n_f = _feature_count(self.inputs)
        n_g = _feature_count(self.grad_inputs)
        d = self._feature_dim(self.inputs)
        return (n_f + n_g * d,)

    def _capture_training_data(self):
        super()._capture_training_data()
        if self._observed_node is None:
            return
        if self.grad_inputs is None or _is_learnable(self.grad_inputs):
            self._training_grad_inputs_data = None
        else:
            self._training_grad_inputs_data = _as_tensor(_input_value(self.grad_inputs)).detach().clone()
        if isinstance(self.grad_noise_variance, Data):
            self._training_grad_noise_data = _as_tensor(_input_value(self.grad_noise_variance)).detach().clone()
        else:
            self._training_grad_noise_data = None

    def _training_grad_input_value(self):
        if self.grad_inputs is None:
            return self._training_input_value()
        if self._training_grad_inputs_data is None:
            return _as_tensor(_input_value(self.grad_inputs))
        return self._training_grad_inputs_data

    def _training_grad_noise_value(self, dtype=None, device=None):
        if self._shared_noise:
            return self._training_noise_value(dtype, device)
        if self._training_grad_noise_data is not None:
            value = self._training_grad_noise_data
        else:
            node = self.grad_noise_variance
            value = _as_tensor(_input_value(node) if _is_named(node) else resolve(node))
        return value if dtype is None else value.to(dtype=dtype, device=device)

    @staticmethod
    def _as_2d_inputs(x, dtype, device):
        x = torch.as_tensor(x, dtype=dtype, device=device)
        if x.ndim == 0:
            return x.reshape(1, 1)
        if x.ndim == 1:
            return x.reshape(-1, 1)
        return x

    def _split_observed(self, observed, n_f, n_g, d, dtype, device):
        """Return ``(y_f, y_g, y_joint, original_shape)``."""
        obs = torch.as_tensor(observed, dtype=dtype, device=device)
        original_shape = obs.shape
        if not self.observe_values:
            if obs.numel() != n_g * d:
                raise ValueError(
                    f"ExactGP (derivative observations) with observe_values=False expects {n_g * d} gradient values "
                    f"for {n_g} points in {d}D; got {obs.numel()}."
                )
            y_g = obs.reshape(n_g, d)
            return None, y_g, y_g.reshape(-1), original_shape
        if self.grad_inputs is None:
            expected = n_f * (1 + d)
            if obs.numel() != expected:
                raise ValueError(
                    f"ExactGP (derivative observations) expects ({n_f}, {1 + d}) observations; got shape {tuple(obs.shape)}."
                )
            obs_2d = obs.reshape(n_f, 1 + d)
            y_f = obs_2d[:, 0]
            y_g = obs_2d[:, 1:]
            return y_f, y_g, torch.cat([y_f, y_g.reshape(-1)], dim=-1), original_shape
        expected = n_f + n_g * d
        if obs.numel() != expected:
            raise ValueError(
                f"ExactGP (derivative observations) expects {expected} joint observations ({n_f} values + {n_g}x{d} grads); "
                f"got {obs.numel()}."
            )
        flat = obs.reshape(-1)
        return flat[:n_f], flat[n_f:].reshape(n_g, d), flat, original_shape

    def _unpack_joint(self, vec, n_f, n_g, d):
        """Inverse of joint packing for ``vec`` of shape ``(..., M_tot)``."""
        if not self.observe_values:
            return vec.reshape(*vec.shape[:-1], n_g, d)
        if self.grad_inputs is None:
            return torch.cat(
                [vec[..., :n_f].unsqueeze(-1), vec[..., n_f:].reshape(*vec.shape[:-1], n_f, d)],
                dim=-1,
            )
        return vec

    def _batched_joint_noise(self, context, dtype, device, n_f, n_g, d, raw=None):
        """Return ``(noise_joint, f_noise_shape, g_noise_shape, f_len, g_len)``."""
        g_raw = None if raw is None else raw.get(getattr(self.grad_noise_variance, "name", None))
        f_raw = None if raw is None else raw.get(getattr(self.noise_variance, "name", None))
        if self.observe_values:
            f_val = context.value(self.noise_variance, dtype, device, raw=f_raw)
            f_shape = tuple(f_val.shape[1:])
            f_view = _noise_view(f_val[0], (n_f,), "ExactGP (derivative observations) noise_variance")
            noise_f = f_val.reshape(f_val.shape[0], *f_view.shape).expand(f_val.shape[0], n_f)
        else:
            f_shape = ()
            noise_f = None

        if self._shared_noise:
            g_val = context.value(self.noise_variance, dtype, device, raw=f_raw)
            g_shape = tuple(g_val.shape[1:])
            if self.observe_values and self.grad_inputs is None and g_val[0].numel() == n_f and n_f > 1 and g_val[0].ndim == 1:
                g_expanded = g_val.reshape(g_val.shape[0], n_f, 1).expand(g_val.shape[0], n_f, d)
            else:
                g_view = _noise_view(g_val[0], (n_g, d), "ExactGP (derivative observations) grad_noise_variance")
                g_expanded = g_val.reshape(g_val.shape[0], *g_view.shape).expand(g_val.shape[0], n_g, d)
        else:
            g_val = context.value(self.grad_noise_variance, dtype, device, raw=g_raw)
            g_shape = tuple(g_val.shape[1:])
            g_view = _noise_view(g_val[0], (n_g, d), "ExactGP (derivative observations) grad_noise_variance")
            g_expanded = g_val.reshape(g_val.shape[0], *g_view.shape).expand(g_val.shape[0], n_g, d)

        noise_g = g_expanded.reshape(g_expanded.shape[0], n_g * d)
        if noise_f is None:
            return noise_g, f_shape, g_shape, 0, n_g * d
        b_size = max(noise_f.shape[0], noise_g.shape[0])
        noise_joint = torch.cat([_expand_batch(noise_f, b_size), _expand_batch(noise_g, b_size)], dim=-1)
        return noise_joint, f_shape, g_shape, n_f, n_g * d

    def _components(self, observed, compute_param_grads=False):
        context = _BatchContext()
        x_val = _as_tensor(_input_value(self.inputs))
        dtype = x_val.dtype if x_val.is_floating_point() else torch.get_default_dtype()
        device = x_val.device
        x_f = context.inputs(self.inputs, dtype, device)
        if self.grad_inputs is None:
            x_g = x_f
        elif _is_named(self.grad_inputs):
            x_g = context.inputs(self.grad_inputs, dtype, device)
        else:
            x_g = self._as_2d_inputs(self.grad_inputs, dtype, device).unsqueeze(0)
        if x_f.shape[-1] != x_g.shape[-1]:
            raise ValueError(
                f"ExactGP (derivative observations) inputs ({x_f.shape[-1]}D) and grad_inputs ({x_g.shape[-1]}D) "
                "must have the same number of features."
            )
        n_f, n_g, d = x_f.shape[1], x_g.shape[1], x_f.shape[-1]
        y_f, y_g, y_joint, orig_shape = self._split_observed(observed, n_f, n_g, d, dtype, device)

        kernel_values = context.kernel_values(self.kernel, dtype, device)
        mean_values = context.kernel_values(self.mean, dtype, device)
        k_joint, param_mats = _assemble_joint_blocks(
            self.kernel, x_f, x_g, kernel_values,
            observe_values=self.observe_values, compute_param_grads=compute_param_grads,
        )
        noise_joint, f_noise_shape, g_noise_shape, f_len, g_len = self._batched_joint_noise(
            context, dtype, device, n_f, n_g, d
        )
        m_g, dm_g = _mean_values_and_grads(self.mean, x_g, mean_values)
        if self.observe_values:
            if x_f is x_g:
                m_f = m_g
            else:
                m_f, _ = _mean_values_and_grads(self.mean, x_f, mean_values)
            b_m = max(m_f.shape[0], dm_g.shape[0])
            mean_joint = torch.cat(
                [_expand_batch(m_f, b_m), _expand_batch(dm_g, b_m).reshape(b_m, n_g * d)],
                dim=-1,
            )
        else:
            mean_joint = dm_g.reshape(dm_g.shape[0], n_g * d)

        size = max(k_joint.shape[0], noise_joint.shape[0], mean_joint.shape[0])
        covariance = _expand_batch(k_joint, size) + torch.diag_embed(_expand_batch(noise_joint, size))
        factor, jitter_info = batched_stable_cholesky(covariance, jitter=self.jitter)
        residual = y_joint.unsqueeze(0) - mean_joint
        alpha = torch.cholesky_solve(residual.unsqueeze(-1), factor).squeeze(-1)
        alpha = _expand_batch(alpha, size)
        m_tot = y_joint.numel()
        log_det = 2.0 * torch.log(torch.diagonal(factor, dim1=-2, dim2=-1)).sum(-1)
        log_probability = -0.5 * ((residual * alpha).sum(-1) + log_det + m_tot * math.log(2.0 * math.pi))
        nodes = [self.inputs, self.noise_variance, *self.mean.parameters, *self.kernel.parameters]
        if self.grad_inputs is not None:
            nodes.append(self.grad_inputs)
        if not self._shared_noise:
            nodes.append(self.grad_noise_variance)
        batched = context.any(nodes)
        return {
            "context": context, "x_f": x_f, "x_g": x_g, "n_f": n_f, "n_g": n_g, "d": d,
            "orig_shape": orig_shape, "factor": factor, "jitter_info": jitter_info,
            "alpha": alpha, "log_probability": log_probability, "batched": batched,
            "param_mats": param_mats, "mean_values": mean_values,
            "f_noise_shape": f_noise_shape, "g_noise_shape": g_noise_shape,
            "f_len": f_len, "g_len": g_len,
        }

    def log_pdf(self, x):
        parts = self._components(x, compute_param_grads=False)
        return _finish(parts["log_probability"], parts["batched"])

    def log_pdf_grad(self, x):
        parts = self._components(x, compute_param_grads=False)
        grad = self._unpack_joint(-parts["alpha"], parts["n_f"], parts["n_g"], parts["d"])
        if grad.shape[1:] != parts["orig_shape"]:
            grad = grad.reshape(grad.shape[0], *parts["orig_shape"])
        return _finish(grad, parts["batched"])

    def log_pdf_param_grads(self, x):
        parts = self._components(x, compute_param_grads=True)
        context, factor, alpha, jitter_info = parts["context"], parts["factor"], parts["alpha"], parts["jitter_info"]
        inverse = torch.cholesky_inverse(factor)
        sensitivity = 0.5 * (alpha.unsqueeze(-1) * alpha.unsqueeze(-2) - inverse)
        sensitivity = _jitter_cotangent(jitter_info, sensitivity)
        gradients = {}

        for name, dk_mat in parts["param_mats"].items():
            parameter = next(p for p in self.kernel.parameters if p.name == name)
            if dk_mat.ndim == 3:
                dk_mat = dk_mat.unsqueeze(1)
            view = sensitivity.reshape(sensitivity.shape[0], *([1] * (dk_mat.ndim - 3)), *sensitivity.shape[-2:])
            contracted = (view * dk_mat).sum(dim=(-2, -1))
            _accumulate(gradients, name, _to_parameter_shape(contracted, _parameter_shape(context, parameter)))

        diag_sens = torch.diagonal(sensitivity, dim1=-2, dim2=-1)
        f_len, n_g, d = parts["f_len"], parts["n_g"], parts["d"]
        if self.observe_values and _is_named(self.noise_variance):
            noise_f_grad = diag_sens[:, :f_len]
            _accumulate(gradients, self.noise_variance.name, _sum_to_shape(noise_f_grad, parts["f_noise_shape"]))
        if _is_named(self.grad_noise_variance):
            noise_g_raw = diag_sens[:, f_len:]
            if self._shared_noise and self.observe_values and self.grad_inputs is None and parts["f_noise_shape"] == (parts["n_f"],) and parts["n_f"] > 1:
                noise_g_grad = noise_g_raw.reshape(noise_g_raw.shape[0], n_g, d).sum(dim=-1)
            else:
                noise_g_grad = noise_g_raw.reshape(noise_g_raw.shape[0], n_g, d)
            _accumulate(gradients, self.grad_noise_variance.name, _sum_to_shape(noise_g_grad, parts["g_noise_shape"]))

        cot_f = alpha[:, :f_len] if self.observe_values else None
        cot_g = alpha[:, f_len:].reshape(alpha.shape[0], n_g, d)
        mean_grads = _mean_joint_param_grads(
            self.mean, parts["x_f"], parts["x_g"], cot_f, cot_g,
            parts["mean_values"], context, lambda node: _parameter_shape(context, node),
        )
        for name, grad in mean_grads.items():
            _accumulate(gradients, name, grad)

        return _finish(gradients, parts["batched"])

    def _named_parameter_values(self):
        nodes = [*self.kernel.parameters, self.noise_variance, *self.mean.parameters]
        if not self._shared_noise:
            nodes.append(self.grad_noise_variance)
        return {p.name: resolve(p) for p in nodes if _is_named(p)}

    def _current_trace(self):
        nodes = [*self.kernel.parameters, self.noise_variance, *self.mean.parameters]
        if not self._shared_noise:
            nodes.append(self.grad_noise_variance)
        if _is_learnable(self.inputs):
            nodes.append(self.inputs)
        if self.grad_inputs is not None and _is_learnable(self.grad_inputs):
            nodes.append(self.grad_inputs)
        trace = {}
        for node in nodes:
            if _is_named(node) and node.name not in trace:
                value = _as_tensor(_input_value(node))
                trace[node.name] = value.reshape(1, 1, *value.shape)
        if _is_named(self.noise_variance):
            val = self._training_noise_value()
            trace[self.noise_variance.name] = val.reshape(1, 1, *val.shape)
        if not self._shared_noise and _is_named(self.grad_noise_variance):
            val = self._training_grad_noise_value()
            trace[self.grad_noise_variance.name] = val.reshape(1, 1, *val.shape)
        return trace

    def _prior_latent(self, n_samples):
        x_val = _as_tensor(_input_value(self.inputs))
        dtype = x_val.dtype if x_val.is_floating_point() else torch.get_default_dtype()
        device = x_val.device
        x_f = self._as_2d_inputs(x_val, dtype, device).unsqueeze(0)
        x_g = x_f if self.grad_inputs is None else self._as_2d_inputs(_input_value(self.grad_inputs), dtype, device).unsqueeze(0)
        n_f, n_g, d = x_f.shape[1], x_g.shape[1], x_f.shape[-1]
        k_vals = {p.name: torch.as_tensor(resolve(p), dtype=dtype, device=device).unsqueeze(0) for p in self.kernel.parameters}
        m_vals = {p.name: torch.as_tensor(resolve(p), dtype=dtype, device=device).unsqueeze(0) for p in self.mean.parameters}
        k_mat, _ = _assemble_joint_blocks(
            self.kernel, x_f, x_g, k_vals, observe_values=self.observe_values, compute_param_grads=False
        )
        m_g, dm_g = _mean_values_and_grads(self.mean, x_g, m_vals)
        if self.observe_values:
            m_f = m_g if x_f is x_g else _mean_values_and_grads(self.mean, x_f, m_vals)[0]
            mean_vec = torch.cat([m_f[0], dm_g[0].reshape(-1)], dim=-1)
        else:
            mean_vec = dm_g[0].reshape(-1)
        factor = stable_cholesky(k_mat[0], jitter=self.jitter)
        draws = mean_vec + torch.randn((n_samples, mean_vec.numel()), dtype=dtype, device=device) @ factor.transpose(-2, -1)
        return self._unpack_joint(draws, n_f, n_g, d)

    def _posterior_latent(self, n_samples):
        trace = self._current_trace()
        if self.grad_inputs is not None and self.observe_values:
            # Predict at current (inputs, grad_inputs) matching event_shape
            new_inputs = _input_value(self.inputs)
            new_grad = _input_value(self.grad_inputs)
            return self._predict_at(
                trace, self._training_observed_data, new_inputs, n_samples,
                include_derivatives=True, new_grad_inputs=new_grad,
            )[0]
        return self.predictive(
            trace, self._training_observed_data, _input_value(self.inputs),
            n_samples=n_samples, include_derivatives=True,
        )[0]

    def sample(self, n_samples=1):
        latent = self._posterior_latent(n_samples) if self._predicting() else self._prior_latent(n_samples)
        self._last_latent_samples = latent
        dtype, device = latent.dtype, latent.device
        f_noise = _resolved_value(self.noise_variance, dtype=dtype, device=device)
        g_noise = f_noise if self._shared_noise else _resolved_value(self.grad_noise_variance, dtype=dtype, device=device)
        if not self.observe_values:
            g_view = _noise_view(g_noise, tuple(latent.shape[1:]), "ExactGP (derivative observations) grad_noise_variance")
            return latent + g_view.sqrt() * torch.randn_like(latent)
        if self.grad_inputs is None:
            n_pts, plus_d = latent.shape[1], latent.shape[2]
            d = plus_d - 1
            f_view = _noise_view(f_noise, (n_pts,), "ExactGP (derivative observations) noise_variance").expand(n_pts)
            if self._shared_noise and f_noise.numel() == n_pts and n_pts > 1 and f_noise.ndim == 1:
                g_view = f_noise.reshape(n_pts, 1).expand(n_pts, d)
            else:
                g_view = _noise_view(g_noise, (n_pts, d), "ExactGP (derivative observations) grad_noise_variance").expand(n_pts, d)
            noise_full = torch.cat([f_view.unsqueeze(-1), g_view], dim=-1)
            return latent + noise_full.sqrt() * torch.randn_like(latent)
        n_f = _feature_count(self.inputs)
        n_g = _feature_count(self.grad_inputs)
        d = self._feature_dim(self.inputs)
        f_view = _noise_view(f_noise, (n_f,), "ExactGP (derivative observations) noise_variance").expand(n_f)
        g_view = _noise_view(g_noise, (n_g, d), "ExactGP (derivative observations) grad_noise_variance").expand(n_g, d).reshape(-1)
        noise_full = torch.cat([f_view, g_view], dim=-1)
        return latent + noise_full.sqrt() * torch.randn_like(latent)

    def _predict(self, trace, observed_values, inputs, n_samples, observation_noise=None):
        return self._predict_at(
            self._normalize_trace(trace),
            observed_values,
            inputs,
            n_samples,
            include_derivatives=True,
            observation_noise=observation_noise,
        )

    def predictive(
        self,
        trace_or_params,
        observed_values,
        inputs,
        n_samples=1,
        include_derivatives=None,
        observation_noise=None,
        grad_observation_noise=None,
        return_moments=False,
    ):
        if n_samples < 1:
            raise ValueError("n_samples must be at least 1.")
        if include_derivatives is None:
            include_derivatives = True
        return self._predict_at(
            self._normalize_trace(trace_or_params),
            observed_values,
            inputs,
            n_samples,
            include_derivatives=bool(include_derivatives),
            observation_noise=observation_noise,
            grad_observation_noise=grad_observation_noise,
            return_moments=return_moments,
        )

    def _predict_at(
        self,
        trace,
        observed_values,
        inputs,
        n_samples,
        include_derivatives=True,
        observation_noise=None,
        grad_observation_noise=None,
        return_moments=False,
        new_grad_inputs=None,
    ):
        train_x_f = self._training_input_value()
        dtype = train_x_f.dtype if train_x_f.is_floating_point() else torch.get_default_dtype()
        device = train_x_f.device
        train_x_f = self._as_2d_inputs(train_x_f, dtype, device)
        train_x_g = self._as_2d_inputs(self._training_grad_input_value(), dtype, device)
        n_f, n_g, d = train_x_f.shape[0], train_x_g.shape[0], train_x_f.shape[-1]
        _, _, y_joint, _ = self._split_observed(_input_value(observed_values), n_f, n_g, d, dtype, device)

        new_x = self._as_2d_inputs(_input_value(inputs), dtype, device)
        n_new = new_x.shape[0]
        new_g_x = None if new_grad_inputs is None else self._as_2d_inputs(_input_value(new_grad_inputs), dtype, device)

        n_draws = _draw_count(trace)
        kernel_draws = _parameter_draws(trace, self.kernel.parameters, n_draws, dtype, device)
        mean_draws = _parameter_draws(trace, self.mean.parameters, n_draws, dtype, device)
        noise_draws = _noise_draws(self, trace, n_draws, dtype, device)
        if self._shared_noise:
            grad_noise_draws = noise_draws
        else:
            g_node = self.grad_noise_variance
            if _is_named(g_node) and g_node.name in trace:
                gv = torch.as_tensor(trace[g_node.name])
                gv = gv.reshape(-1, *gv.shape[2:]) if gv.ndim >= 2 else gv.reshape(-1, 1)
                grad_noise_draws = gv.to(dtype=dtype, device=device)
            elif _is_learnable(g_node):
                raise KeyError(f"Trace does not contain the model parameter '{g_node.name}'.")
            else:
                grad_noise_draws = self._training_grad_noise_value(dtype, device).unsqueeze(0)

        train_f_draws = _draws_of(trace, self.inputs, n_draws, dtype, device) if _is_learnable(self.inputs) else None
        train_g_draws = (
            _draws_of(trace, self.grad_inputs, n_draws, dtype, device)
            if (self.grad_inputs is not None and _is_learnable(self.grad_inputs))
            else None
        )

        # Normalize extra observation noise if provided
        extra_f = None if observation_noise is None else _noise_diagonal(
            _resolved_value(observation_noise, dtype=dtype, device=device), (n_new,), "observation_noise"
        )
        extra_g = None if grad_observation_noise is None else _noise_diagonal(
            _resolved_value(grad_observation_noise, dtype=dtype, device=device), (n_new, d), "grad_observation_noise"
        ).reshape(-1)

        outputs, means_out, covs_out = [], [], []
        for idx in range(n_draws):
            k_vals = {name: val.unsqueeze(0) for name, val in _draw(kernel_draws, idx).items()}
            m_vals = {name: val.unsqueeze(0) for name, val in _draw(mean_draws, idx).items()}
            xf_i = train_x_f if train_f_draws is None else self._as_2d_inputs(
                train_f_draws[idx if train_f_draws.shape[0] > 1 else 0], dtype, device
            )
            xg_i = (
                xf_i
                if self.grad_inputs is None
                else (
                    train_x_g
                    if train_g_draws is None
                    else self._as_2d_inputs(train_g_draws[idx if train_g_draws.shape[0] > 1 else 0], dtype, device)
                )
            )
            xf_b, xg_b = xf_i.unsqueeze(0), xg_i.unsqueeze(0)

            k_train, _ = _assemble_joint_blocks(
                self.kernel, xf_b, xg_b, k_vals, observe_values=self.observe_values, compute_param_grads=False
            )
            fn_raw = noise_draws[idx if noise_draws.shape[0] > 1 else 0]
            gn_raw = grad_noise_draws[idx if grad_noise_draws.shape[0] > 1 else 0]
            fn_diag = _noise_diagonal(fn_raw, (n_f,), "ExactGP (derivative observations) noise_variance") if self.observe_values else None
            if self._shared_noise and self.observe_values and self.grad_inputs is None and gn_raw.numel() == n_f and n_f > 1 and gn_raw.ndim == 1:
                gn_diag = gn_raw.reshape(n_f, 1).expand(n_f, d).reshape(-1)
            else:
                gn_diag = _noise_diagonal(gn_raw, (n_g, d), "ExactGP (derivative observations) grad_noise_variance").reshape(-1)
            train_noise = gn_diag if fn_diag is None else torch.cat([fn_diag, gn_diag], dim=-1)
            factor = stable_cholesky(k_train[0] + torch.diag_embed(train_noise), jitter=self.jitter)

            m_g_train, dm_g_train = _mean_values_and_grads(self.mean, xg_b, m_vals)
            if self.observe_values:
                m_f_train = m_g_train if xf_b is xg_b else _mean_values_and_grads(self.mean, xf_b, m_vals)[0]
                m_train = torch.cat([m_f_train[0], dm_g_train[0].reshape(-1)], dim=-1)
            else:
                m_train = dm_g_train[0].reshape(-1)

            alpha = torch.cholesky_solve((y_joint - m_train).unsqueeze(-1), factor).squeeze(-1)

            new_b = new_x.unsqueeze(0)
            if new_g_x is not None:
                # Separate test locations for values (new_x) and gradients (new_g_x), matching event_shape
                k_cross_f, _ = _assemble_joint_blocks(
                    self.kernel, xf_b, xg_b, k_vals, observe_values=self.observe_values,
                    compute_param_grads=False, predict_values=True, predict_grads=False, x_test=new_b,
                )
                k_cross_g, _ = _assemble_joint_blocks(
                    self.kernel, xf_b, xg_b, k_vals, observe_values=self.observe_values,
                    compute_param_grads=False, predict_values=False, predict_grads=True, x_test=new_g_x.unsqueeze(0),
                )
                k_cross = torch.cat([k_cross_f[0], k_cross_g[0]], dim=-2)
                b_tf, _ = _kernel_derivative_blocks(self.kernel, new_b, new_b, k_vals, compute_param_grads=False)
                b_tg, _ = _kernel_derivative_blocks(self.kernel, new_b, new_g_x.unsqueeze(0), k_vals, compute_param_grads=False)
                b_gg, _ = _kernel_derivative_blocks(self.kernel, new_g_x.unsqueeze(0), new_g_x.unsqueeze(0), k_vals, compute_param_grads=False)
                ng_new = new_g_x.shape[0]
                k_fg_new = b_tg[1][0].reshape(n_new, ng_new * d)
                k_gg_new = b_gg[3][0].reshape(ng_new * d, ng_new * d)
                k_new = torch.cat([torch.cat([b_tf[0][0], k_fg_new], dim=-1), torch.cat([k_fg_new.T, k_gg_new], dim=-1)], dim=-2)
                m_new_f, _ = _mean_values_and_grads(self.mean, new_b, m_vals)
                _, dm_new_g = _mean_values_and_grads(self.mean, new_g_x.unsqueeze(0), m_vals)
                m_new = torch.cat([m_new_f[0], dm_new_g[0].reshape(-1)], dim=-1)
            else:
                pred_vals = True if self.observe_values or not include_derivatives else include_derivatives
                # When observe_values=False and include_derivatives=True during predict(), event_shape is (N, D)
                if new_grad_inputs is None and not self.observe_values and self._predicting():
                    pred_vals = False
                k_cross_b, _ = _assemble_joint_blocks(
                    self.kernel, xf_b, xg_b, k_vals, observe_values=self.observe_values,
                    compute_param_grads=False,
                    predict_values=pred_vals, predict_grads=include_derivatives,
                    x_test=new_b,
                )
                k_cross = k_cross_b[0]
                b_new, _ = _kernel_derivative_blocks(self.kernel, new_b, new_b, k_vals, compute_param_grads=False)
                m_new_f, dm_new_g = _mean_values_and_grads(self.mean, new_b, m_vals)
                if include_derivatives and pred_vals:
                    k_ff_n = b_new[0][0]
                    k_fg_n = b_new[1][0].reshape(n_new, n_new * d)
                    k_gf_n = b_new[2][0].reshape(n_new * d, n_new)
                    k_gg_n = b_new[3][0].reshape(n_new * d, n_new * d)
                    k_new = torch.cat([torch.cat([k_ff_n, k_fg_n], dim=-1), torch.cat([k_gf_n, k_gg_n], dim=-1)], dim=-2)
                    m_new = torch.cat([m_new_f[0], dm_new_g[0].reshape(-1)], dim=-1)
                elif include_derivatives:
                    k_new = b_new[3][0].reshape(n_new * d, n_new * d)
                    m_new = dm_new_g[0].reshape(-1)
                else:
                    k_new = b_new[0][0]
                    m_new = m_new_f[0]

            pred_mean = m_new + k_cross @ alpha
            pred_cov = k_new - k_cross @ torch.cholesky_solve(k_cross.transpose(-2, -1), factor)
            if extra_f is not None or extra_g is not None:
                if include_derivatives and pred_vals:
                    ef = extra_f if extra_f is not None else torch.zeros(n_new, dtype=dtype, device=device)
                    eg = extra_g if extra_g is not None else torch.zeros(n_new * d, dtype=dtype, device=device)
                    pred_cov = pred_cov + torch.diag_embed(torch.cat([ef, eg], dim=-1))
                elif include_derivatives and extra_g is not None:
                    pred_cov = pred_cov + torch.diag_embed(extra_g)
                elif not include_derivatives and extra_f is not None:
                    pred_cov = pred_cov + torch.diag_embed(extra_f)
            pred_cov = 0.5 * (pred_cov + pred_cov.transpose(-2, -1))

            if return_moments:
                if include_derivatives and pred_vals and new_g_x is None:
                    pred_mean = torch.cat([pred_mean[:n_new].unsqueeze(-1), pred_mean[n_new:].reshape(n_new, d)], dim=-1)
                elif include_derivatives and not pred_vals:
                    pred_mean = pred_mean.reshape(n_new, d)
                means_out.append(pred_mean)
                covs_out.append(pred_cov)
            else:
                pred_factor = stable_cholesky(pred_cov, jitter=self.jitter)
                draws = pred_mean + torch.randn((n_samples, pred_mean.numel()), dtype=dtype, device=device) @ pred_factor.transpose(-2, -1)
                if include_derivatives and pred_vals and new_g_x is None:
                    draws = torch.cat([draws[:, :n_new].unsqueeze(-1), draws[:, n_new:].reshape(n_samples, n_new, d)], dim=-1)
                elif include_derivatives and not pred_vals:
                    draws = draws.reshape(n_samples, n_new, d)
                outputs.append(draws)

        if return_moments:
            return torch.stack(means_out), torch.stack(covs_out)
        return torch.stack(outputs)
