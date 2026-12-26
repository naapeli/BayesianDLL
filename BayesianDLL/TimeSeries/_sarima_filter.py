"""Private differentiable deterministic SARIMA filter backing ``SARIMA.latent(...)``."""

from __future__ import annotations

import numpy as np
import torch

from ..Deterministic._blocks import _Block
from ..Distributions._resolve import resolve
from ._sarima import (
    _ar_polynomial,
    _ar_polynomial_vjp,
    _difference_coefficients,
    _ma_polynomial,
    _ma_polynomial_vjp,
)


def _unbatched_shape(arg):
    if isinstance(arg, (int, float)):
        return ()
    if isinstance(arg, torch.Tensor):
        return tuple(arg.shape)
    return tuple(resolve(arg).shape)


def _scalar_event_ndim(arg):
    """Return 1 for a 1-element scalar node/tensor ``(..., 1)`` so it broadcasts without adding a dim, else 0."""
    shape = _unbatched_shape(arg)
    return 1 if (len(shape) >= 1 and shape[-1] == 1) else 0


def _ar_iir_forward(v, c):
    """Solve ``u_t = v_t + sum_{i=1}^p c_i u_{t-i}`` for ``t = 0..T-1`` (zero initial history)."""
    p = c.shape[-1]
    T = v.shape[-1]
    if p == 0 or T == 0:
        return v
    if v.device.type == "cpu":
        v_np = v.detach().numpy()
        c_np = c.detach().numpy()
        u_list = [None] * T
        for t in range(T):
            ut = v_np[..., t]
            max_i = min(p, t)
            for i in range(1, max_i + 1):
                ut = ut + c_np[..., i - 1] * u_list[t - i]
            u_list[t] = ut
        return torch.as_tensor(np.stack(u_list, axis=-1), dtype=v.dtype, device=v.device)
    u_list = [None] * T
    for t in range(T):
        ut = v[..., t]
        max_i = min(p, t)
        for i in range(1, max_i + 1):
            ut = ut + c[..., i - 1] * u_list[t - i]
        u_list[t] = ut
    return torch.stack(u_list, dim=-1)


def _ar_iir_backward(g_u, c):
    """Reverse-mode adjoint ``u_tilde_t = g_u_t + sum_{i=1}^p c_i u_tilde_{t+i}``."""
    p = c.shape[-1]
    T = g_u.shape[-1]
    if p == 0 or T == 0:
        return g_u
    if g_u.device.type == "cpu":
        gu_np = g_u.detach().numpy()
        c_np = c.detach().numpy()
        ut_list = [None] * T
        for t in range(T - 1, -1, -1):
            val = gu_np[..., t]
            max_i = min(p, T - 1 - t)
            for i in range(1, max_i + 1):
                val = val + c_np[..., i - 1] * ut_list[t + i]
            ut_list[t] = val
        return torch.as_tensor(np.stack(ut_list, axis=-1), dtype=g_u.dtype, device=g_u.device)
    ut_list = [None] * T
    for t in range(T - 1, -1, -1):
        val = g_u[..., t]
        max_i = min(p, T - 1 - t)
        for i in range(1, max_i + 1):
            val = val + c[..., i - 1] * ut_list[t + i]
        ut_list[t] = val
    return torch.stack(ut_list, dim=-1)


def _integrate_forward(u, b_coeffs, drift, init_hist):
    """Solve ``z_t = drift + u_t + sum_{j=1}^k b_j z_{t-j}`` for ``t = 0..T-1``."""
    k = len(b_coeffs)
    T = u.shape[-1]
    if k == 0 or T == 0:
        return u
    rhs = u if drift is None else u + drift.unsqueeze(-1)
    if rhs.device.type == "cpu":
        rhs_np = rhs.detach().numpy()
        if init_hist is None:
            hist = [np.zeros(rhs_np.shape[:-1], dtype=rhs_np.dtype) for _ in range(k)]
        else:
            ih_np = init_hist.detach().numpy()
            hist = [ih_np[..., r] for r in range(k)]
        z_all = list(hist)
        for t in range(T):
            zt = rhs_np[..., t]
            for j, bj in enumerate(b_coeffs, start=1):
                if bj != 0.0:
                    zt = zt + bj * z_all[-j]
            z_all.append(zt)
        return torch.as_tensor(np.stack(z_all[k:], axis=-1), dtype=u.dtype, device=u.device)
    if init_hist is None:
        hist = [torch.zeros(rhs.shape[:-1], dtype=rhs.dtype, device=rhs.device) for _ in range(k)]
    else:
        hist = list(init_hist.unbind(-1))
    z_all = list(hist)
    for t in range(T):
        zt = rhs[..., t]
        for j, bj in enumerate(b_coeffs, start=1):
            if bj != 0.0:
                zt = zt + bj * z_all[-j]
        z_all.append(zt)
    return torch.stack(z_all[k:], dim=-1)


def _integrate_backward(g_z, b_coeffs):
    """Reverse-mode adjoint ``z_tilde_t = g_z_t + sum_{j=1}^k b_j z_tilde_{t+j}``."""
    k = len(b_coeffs)
    T = g_z.shape[-1]
    if k == 0 or T == 0:
        return g_z
    if g_z.device.type == "cpu":
        gz_np = g_z.detach().numpy()
        zt_list = [None] * T
        for t in range(T - 1, -1, -1):
            val = gz_np[..., t]
            max_j = min(k, T - 1 - t)
            for j in range(1, max_j + 1):
                bj = b_coeffs[j - 1]
                if bj != 0.0:
                    val = val + bj * zt_list[t + j]
            zt_list[t] = val
        return torch.as_tensor(np.stack(zt_list, axis=-1), dtype=g_z.dtype, device=g_z.device)
    zt_list = [None] * T
    for t in range(T - 1, -1, -1):
        val = g_z[..., t]
        max_j = min(k, T - 1 - t)
        for j in range(1, max_j + 1):
            bj = b_coeffs[j - 1]
            if bj != 0.0:
                val = val + bj * zt_list[t + j]
        zt_list[t] = val
    return torch.stack(zt_list, dim=-1)


class _SARIMAFilter(_Block):
    """Deterministic SARIMA linear filter node created by :meth:`SARIMA.latent`."""

    def __init__(
        self,
        name,
        innovations,
        ar=None,
        ma=None,
        d=0,
        seasonal_ar=None,
        seasonal_ma=None,
        D=0,
        period=None,
        scale=1.0,
        mean=None,
        mean_time_varying=False,
        drift=None,
        init=None,
        dims=None,
    ):
        d = int(d)
        D = int(D)
        if d < 0 or D < 0:
            raise ValueError("Integration orders d and D must be non-negative integers.")
        has_seasonal = seasonal_ar is not None or seasonal_ma is not None or D > 0
        if has_seasonal and (period is None or int(period) < 2):
            raise ValueError("Seasonal AR/MA/integration terms require period >= 2.")
        s = 1 if period is None else int(period)
        diff_coeffs = _difference_coefficients(d, D, s)
        k = len(diff_coeffs) - 1
        if drift is not None and k == 0:
            raise ValueError("drift is only valid for integrated filters (d > 0 or D > 0).")
        if init is not None and k == 0:
            raise ValueError("init is only valid for integrated filters (d > 0 or D > 0).")

        self.d = d
        self.D = D
        self.period = None if period is None else int(period)
        self._s = s
        self._b_coeffs = [-a for a in diff_coeffs[1:]]
        self._k = k

        args = [innovations, scale]
        self._slots = {"innovations": 0, "scale": 1}
        self._ev_ndims = [1, _scalar_event_ndim(scale)]
        self._scale_ev = self._ev_ndims[1]

        def _add_poly(key, val):
            if val is None:
                return False, 0
            shape = _unbatched_shape(val)
            is_scalar = len(shape) == 0
            order = 1 if is_scalar else int(shape[-1])
            self._slots[key] = len(args)
            args.append(val)
            self._ev_ndims.append(0 if is_scalar else 1)
            return is_scalar, order

        self._ar_scalar, self._p = _add_poly("ar", ar)
        self._ma_scalar, self._q = _add_poly("ma", ma)
        self._sar_scalar, self._P = _add_poly("seasonal_ar", seasonal_ar)
        self._sma_scalar, self._Q = _add_poly("seasonal_ma", seasonal_ma)

        self._mean_tv = bool(mean_time_varying)
        self._mean_ev = None
        if mean is not None:
            self._slots["mean"] = len(args)
            args.append(mean)
            self._mean_ev = 1 if self._mean_tv else _scalar_event_ndim(mean)
            self._ev_ndims.append(self._mean_ev)

        self._drift_ev = None
        if drift is not None:
            self._slots["drift"] = len(args)
            args.append(drift)
            self._drift_ev = _scalar_event_ndim(drift)
            self._ev_ndims.append(self._drift_ev)

        self._init_ev = None
        self._init_is_scalar = False
        if init is not None:
            ishape = _unbatched_shape(init)
            if len(ishape) == 0:
                self._init_is_scalar = True
                self._init_ev = 0
            elif ishape[-1] == 1 and k > 1:
                self._init_is_scalar = True
                self._init_ev = 1
            elif ishape[-1] == k:
                self._init_is_scalar = (k == 1)
                self._init_ev = 1
            else:
                raise ValueError(
                    f"init for SARIMA.latent() with d={d}, D={D}, period={period} must be scalar "
                    f"or have trailing dimension {k}; got shape {ishape}."
                )
            self._slots["init"] = len(args)
            args.append(init)
            self._ev_ndims.append(self._init_ev)

        super().__init__(name, args, dims=dims)

    def _arg_event_ndims(self, unbatched_ndims):
        return list(self._ev_ndims)

    def _unpack(self, values):
        eps = values[0]
        dtype, device = eps.dtype, eps.device
        T = eps.shape[-1]

        batch_shapes = [tuple(eps.shape[:-1])]
        for idx, ev in enumerate(self._ev_ndims[1:], start=1):
            v = values[idx]
            batch_shapes.append(tuple(v.shape) if ev == 0 else tuple(v.shape[:-ev]))
        B = torch.broadcast_shapes(*batch_shapes)

        eps_b = eps.expand(*B, T)

        sc_raw = values[1]
        scale = (sc_raw[..., 0] if self._scale_ev == 1 else sc_raw).expand(B)

        def _poly(key, is_scalar):
            if key not in self._slots:
                return torch.zeros(*B, 0, dtype=dtype, device=device)
            v = values[self._slots[key]]
            if is_scalar:
                return v.expand(B).unsqueeze(-1)
            return v.expand(*B, v.shape[-1])

        phi = _poly("ar", self._ar_scalar)
        Phi = _poly("seasonal_ar", self._sar_scalar)
        theta = _poly("ma", self._ma_scalar)
        Theta = _poly("seasonal_ma", self._sma_scalar)

        mean = None
        if "mean" in self._slots:
            m_raw = values[self._slots["mean"]]
            if self._mean_tv:
                mean = m_raw.expand(*B, T)
            else:
                m_sc = (m_raw[..., 0] if self._mean_ev == 1 else m_raw).expand(B)
                mean = m_sc.unsqueeze(-1).expand(*B, T)

        drift = None
        if "drift" in self._slots:
            dr_raw = values[self._slots["drift"]]
            drift = (dr_raw[..., 0] if self._drift_ev == 1 else dr_raw).expand(B)

        init_hist = None
        if "init" in self._slots:
            in_raw = values[self._slots["init"]]
            if self._init_ev == 0:
                init_hist = in_raw.expand(B).unsqueeze(-1).expand(*B, self._k)
            elif self._init_is_scalar and self._k > 1:
                init_hist = in_raw[..., 0].expand(B).unsqueeze(-1).expand(*B, self._k)
            else:
                init_hist = in_raw.expand(*B, self._k)

        return eps_b, scale, phi, Phi, theta, Theta, mean, drift, init_hist, B

    def _forward_with_cache(self, values):
        eps, scale, phi, Phi, theta, Theta, mean, drift, init_hist, B = self._unpack(values)
        s = self._s
        T = eps.shape[-1]

        eta = eps * scale.unsqueeze(-1)

        e = _ma_polynomial(theta, Theta, s)
        q_tot = e.shape[-1]
        if q_tot > 0 and T > 0:
            v = eta.clone()
            for j in range(1, min(q_tot, T - 1) + 1):
                v[..., j:] = v[..., j:] + e[..., j - 1 : j] * eta[..., :-j]
        else:
            v = eta

        c = _ar_polynomial(phi, Phi, s)
        u = _ar_iir_forward(v, c)
        z = _integrate_forward(u, self._b_coeffs, drift, init_hist)
        if mean is not None:
            z = z + mean

        cache = (eps, scale, phi, Phi, theta, Theta, c, e, eta, u)
        return z, cache

    def _compute(self, values):
        return self._forward_with_cache(values)[0]

    def _arg_grads(self, g, values, out, needs):
        _, cache = self._forward_with_cache(values)
        eps, scale, phi, Phi, theta, Theta, c, e, eta, u = cache
        s = self._s
        T = eps.shape[-1]
        p_tot = c.shape[-1]
        q_tot = e.shape[-1]
        k = self._k

        g_z = g.expand_as(eps)
        grads = [None] * len(values)

        if "mean" in self._slots and needs[self._slots["mean"]]:
            if self._mean_tv:
                grads[self._slots["mean"]] = g_z
            else:
                gm = g_z.sum(-1)
                grads[self._slots["mean"]] = gm.unsqueeze(-1) if self._mean_ev == 1 else gm

        if k > 0:
            z_tilde = _integrate_backward(g_z, self._b_coeffs)
            g_u = z_tilde
            if "drift" in self._slots and needs[self._slots["drift"]]:
                g_dr = z_tilde.sum(-1)
                grads[self._slots["drift"]] = g_dr.unsqueeze(-1) if self._drift_ev == 1 else g_dr
            if "init" in self._slots and needs[self._slots["init"]]:
                g_in_list = []
                for r in range(k):
                    acc = torch.zeros(z_tilde.shape[:-1], dtype=z_tilde.dtype, device=z_tilde.device)
                    for t in range(min(r + 1, T)):
                        bj = self._b_coeffs[k - r + t - 1]
                        if bj != 0.0:
                            acc = acc + bj * z_tilde[..., t]
                    g_in_list.append(acc)
                g_in = torch.stack(g_in_list, dim=-1)
                if self._init_ev == 0:
                    grads[self._slots["init"]] = g_in.sum(-1)
                elif self._init_is_scalar and k > 1:
                    grads[self._slots["init"]] = g_in.sum(-1, keepdim=True)
                else:
                    grads[self._slots["init"]] = g_in
        else:
            g_u = g_z

        u_tilde = _ar_iir_backward(g_u, c)
        g_v = u_tilde
        need_ar = "ar" in self._slots and needs[self._slots["ar"]]
        need_sar = "seasonal_ar" in self._slots and needs[self._slots["seasonal_ar"]]
        if p_tot > 0 and (need_ar or need_sar):
            g_c_list = []
            for i in range(1, p_tot + 1):
                if i < T:
                    g_c_list.append((u_tilde[..., i:] * u[..., :-i]).sum(-1))
                else:
                    g_c_list.append(torch.zeros(u.shape[:-1], dtype=u.dtype, device=u.device))
            g_c = torch.stack(g_c_list, dim=-1)
            g_phi, g_Phi = _ar_polynomial_vjp(g_c, phi, Phi, s)
            if need_ar:
                grads[self._slots["ar"]] = g_phi[..., 0] if self._ar_scalar else g_phi
            if need_sar:
                grads[self._slots["seasonal_ar"]] = g_Phi[..., 0] if self._sar_scalar else g_Phi

        need_ma = "ma" in self._slots and needs[self._slots["ma"]]
        need_sma = "seasonal_ma" in self._slots and needs[self._slots["seasonal_ma"]]
        if q_tot > 0 and (need_ma or need_sma):
            g_e_list = []
            for j in range(1, q_tot + 1):
                if j < T:
                    g_e_list.append((g_v[..., j:] * eta[..., :-j]).sum(-1))
                else:
                    g_e_list.append(torch.zeros(eta.shape[:-1], dtype=eta.dtype, device=eta.device))
            g_e = torch.stack(g_e_list, dim=-1)
            g_theta, g_Theta = _ma_polynomial_vjp(g_e, theta, Theta, s)
            if need_ma:
                grads[self._slots["ma"]] = g_theta[..., 0] if self._ma_scalar else g_theta
            if need_sma:
                grads[self._slots["seasonal_ma"]] = g_Theta[..., 0] if self._sma_scalar else g_Theta

        if needs[0] or needs[1]:
            if q_tot > 0 and T > 0:
                g_eta = g_v.clone()
                for j in range(1, min(q_tot, T - 1) + 1):
                    g_eta[..., :-j] = g_eta[..., :-j] + e[..., j - 1 : j] * g_v[..., j:]
            else:
                g_eta = g_v

            if needs[0]:
                grads[0] = g_eta * scale.unsqueeze(-1)
            if needs[1]:
                g_sc = (g_eta * eps).sum(-1)
                grads[1] = g_sc.unsqueeze(-1) if self._scale_ev == 1 else g_sc

        return grads
