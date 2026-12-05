import math

import torch

from ._Metropolis import _CachedTarget

_LOG_2PI = math.log(2.0 * math.pi)


def _as_float(value):
    value = float(value)
    return value if math.isfinite(value) else -math.inf


class EllipticalSlice(_CachedTarget):
    """Elliptical slice sampler for models with Gaussian priors (Murray, Adams, and MacKay, 2010).

    Selected in models with ``sampler="elliptical_slice"``. Draws from a
    posterior proportional to a Gaussian prior ``N(prior_mean, Sigma)`` times a
    likelihood ``exp(log_likelihood(theta))`` without tuning any step size or
    proposal scale. Each step draws ``v ~ N(0, Sigma)``, forms an ellipse
    through ``theta`` and ``prior_mean + v``, slices the log-likelihood at
    ``log_y = log_likelihood(theta) - Exp(1)``, and shrinks the angle bracket
    until a proposal exceeds ``log_y``.

    Parameters
    ----------
    log_likelihood : callable
        Maps a state tensor ``theta`` to its scalar log-likelihood (all non-prior
        log-density terms).
    prior_mean : float or Tensor, default 0.0
        Prior mean ``mu``, scalar or broadcastable/reshapable to ``theta.shape``.
    prior_cov : float, Tensor, or callable, optional
        Prior covariance ``Sigma`` (scalar variance, 1-D diagonal variances, or
        2-D covariance matrix) or a callable returning a zero-mean prior draw
        ``v ~ N(0, Sigma)``. Defaults to an isotropic unit-variance prior
        ``N(prior_mean, I)`` when no covariance or prior callable is given.
    prior_scale_tril : float or Tensor, optional
        Lower-triangular Cholesky factor ``L`` such that ``Sigma = L @ L.T``
        (or scalar/1-D standard deviations).
    prior_precision : float or Tensor, optional
        Prior precision matrix ``Sigma^{-1}`` (or scalar/1-D precisions).
    prior_sample_fn : callable, optional
        Callable returning a zero-mean prior draw ``v ~ N(0, Sigma)``.
    prior_fn : callable, optional
        Internal callable returning ``(mu, v)`` for the current conditional state.
    log_prior : callable, optional
        Optional callable returning the scalar prior log-density at ``theta``
        for recording joint ``lp`` in ``last_stats``.
    max_shrinks : int, default 1000
        Maximum number of bracket shrinkage iterations per step.

    Notes
    -----
    :meth:`step` returns ``(theta, 1.0, 1.0, False)``. After each call,
    ``last_stats`` holds ``n_evals`` (likelihood evaluations of the step),
    ``accept_stat`` (always 1.0), ``step_size`` (1.0), and ``lp`` (the joint log
    density when the prior log-density is available, else the log-likelihood).
    """

    def __init__(
        self,
        log_likelihood,
        prior_mean=0.0,
        prior_cov=None,
        *,
        prior_scale_tril=None,
        prior_precision=None,
        prior_sample_fn=None,
        prior_fn=None,
        log_prior=None,
        max_shrinks=1000,
    ):
        if callable(prior_cov) and prior_sample_fn is None:
            prior_sample_fn = prior_cov
            prior_cov = None

        specs = [
            name
            for name, val in (
                ("prior_cov", prior_cov),
                ("prior_scale_tril", prior_scale_tril),
                ("prior_precision", prior_precision),
                ("prior_sample_fn", prior_sample_fn),
                ("prior_fn", prior_fn),
            )
            if val is not None
        ]
        if len(specs) > 1:
            raise ValueError(f"Specify at most one prior covariance/sampler specification, got {specs}.")
        if int(max_shrinks) < 1:
            raise ValueError(f"max_shrinks must be at least 1, got {max_shrinks}.")

        self.log_likelihood = log_likelihood
        self.log_target = log_likelihood
        self.prior_mean = prior_mean
        self.prior_cov = prior_cov
        self.prior_scale_tril = prior_scale_tril
        self.prior_precision = prior_precision
        self.prior_sample_fn = prior_sample_fn
        self.prior_fn = prior_fn
        self.log_prior = log_prior
        self.max_shrinks = int(max_shrinks)

        self.m = 0
        self.last_stats = {}
        self._cached_factor = None
        self._cached_factor_meta = None
        self._init_cache()

    def _resolve_mean(self, theta):
        mu = torch.as_tensor(self.prior_mean, dtype=theta.dtype, device=theta.device)
        if mu.shape == theta.shape:
            return mu
        if mu.numel() == theta.numel():
            return mu.reshape(theta.shape)
        return mu.expand(theta.shape)

    def _prepare_diag(self, tensor, theta, invert=False, is_std=False):
        t = torch.as_tensor(tensor, dtype=theta.dtype, device=theta.device)
        if not bool((t > 0).all()):
            raise ValueError("Prior variance/scale/precision must be positive.")
        if t.ndim == 0 or t.numel() == 1:
            t = t.reshape(()).expand(theta.shape)
        elif t.shape == theta.shape:
            pass
        elif t.numel() == theta.numel():
            t = t.reshape(theta.shape)
        else:
            t = t.expand(theta.shape)
        if is_std:
            return t
        return torch.rsqrt(t) if invert else torch.sqrt(t)

    def _prepare_matrix_factor(self, matrix, theta):
        dim = theta.numel()
        mat = torch.as_tensor(matrix, dtype=theta.dtype, device=theta.device)
        if mat.ndim != 2 or mat.shape != (dim, dim):
            raise ValueError(f"Expected 2-D matrix of shape ({dim}, {dim}), got {tuple(mat.shape)}.")
        meta = (theta.dtype, theta.device, dim)
        if self._cached_factor is not None and self._cached_factor_meta == meta:
            return self._cached_factor
        chol = torch.linalg.cholesky(mat)
        self._cached_factor = chol
        self._cached_factor_meta = meta
        return chol

    def _sample_prior(self, theta):
        """Return ``(mu, nu, factor_info)`` where ``nu ~ N(0, Sigma)`` has shape ``theta.shape``."""
        if self.prior_fn is not None:
            mu, nu = self.prior_fn()
            mu = torch.as_tensor(mu, dtype=theta.dtype, device=theta.device)
            nu = torch.as_tensor(nu, dtype=theta.dtype, device=theta.device)
            if mu.shape != theta.shape:
                mu = mu.reshape(theta.shape) if mu.numel() == theta.numel() else mu.expand(theta.shape)
            if nu.shape != theta.shape:
                nu = nu.reshape(theta.shape) if nu.numel() == theta.numel() else nu.expand(theta.shape)
            return mu, nu, None

        mu = self._resolve_mean(theta)

        if self.prior_sample_fn is not None:
            nu = torch.as_tensor(self.prior_sample_fn(), dtype=theta.dtype, device=theta.device)
            if nu.shape != theta.shape:
                nu = nu.reshape(theta.shape) if nu.numel() == theta.numel() else nu.expand(theta.shape)
            return mu, nu, None

        if self.prior_scale_tril is not None:
            t = torch.as_tensor(self.prior_scale_tril, dtype=theta.dtype, device=theta.device)
            if t.ndim <= 1:
                std = self._prepare_diag(t, theta, is_std=True)
                return mu, std * torch.randn_like(theta), ("diag", std)
            if t.ndim == 2:
                dim = theta.numel()
                if t.shape != (dim, dim):
                    raise ValueError(f"Expected prior_scale_tril of shape ({dim}, {dim}), got {tuple(t.shape)}.")
                eps = torch.randn(dim, dtype=theta.dtype, device=theta.device)
                return mu, (t @ eps).reshape(theta.shape), ("tril", t)
            raise ValueError(f"prior_scale_tril must have at most 2 dimensions, got {t.ndim}.")

        if self.prior_precision is not None:
            t = torch.as_tensor(self.prior_precision, dtype=theta.dtype, device=theta.device)
            if t.ndim <= 1:
                std = self._prepare_diag(t, theta, invert=True)
                return mu, std * torch.randn_like(theta), ("diag", std)
            if t.ndim == 2:
                chol_prec = self._prepare_matrix_factor(t, theta)
                eps = torch.randn(theta.numel(), dtype=theta.dtype, device=theta.device)
                nu = torch.linalg.solve_triangular(chol_prec.mT, eps.unsqueeze(-1), upper=True).squeeze(-1)
                return mu, nu.reshape(theta.shape), ("prec_tril", chol_prec)
            raise ValueError(f"prior_precision must have at most 2 dimensions, got {t.ndim}.")

        if self.prior_cov is not None:
            t = torch.as_tensor(self.prior_cov, dtype=theta.dtype, device=theta.device)
            if t.ndim <= 1:
                std = self._prepare_diag(t, theta)
                return mu, std * torch.randn_like(theta), ("diag", std)
            if t.ndim == 2:
                chol = self._prepare_matrix_factor(t, theta)
                eps = torch.randn(theta.numel(), dtype=theta.dtype, device=theta.device)
                return mu, (chol @ eps).reshape(theta.shape), ("tril", chol)
            raise ValueError(f"prior_cov must have at most 2 dimensions, got {t.ndim}.")

        # Default: isotropic standard normal prior N(mu, I).
        std = torch.ones_like(theta)
        return mu, torch.randn_like(theta), ("diag", std)

    @staticmethod
    def _gaussian_log_prior(theta, mu, factor_info):
        diff = theta - mu
        kind, factor = factor_info
        dim = theta.numel()
        if kind == "diag":
            z = diff / factor
            return float(-0.5 * (z * z).sum() - torch.log(factor).sum() - 0.5 * dim * _LOG_2PI)
        if kind == "tril":
            y = torch.linalg.solve_triangular(factor, diff.reshape(dim, 1), upper=False).squeeze(-1)
            log_det = torch.log(torch.diagonal(factor)).sum()
            return float(-0.5 * (y * y).sum() - log_det - 0.5 * dim * _LOG_2PI)
        # kind == "prec_tril": Lambda = L @ L.T
        y = factor.mT @ diff.reshape(dim)
        log_det_prec_half = torch.log(torch.diagonal(factor)).sum()
        return float(-0.5 * (y * y).sum() + log_det_prec_half - 0.5 * dim * _LOG_2PI)

    def step(self, theta, warmup=False):
        current_ll = _as_float(self._current_log_prob(theta))
        if current_ll == -math.inf:
            raise RuntimeError("The elliptical slice sampler was started at a point with zero likelihood.")

        mu, nu, factor_info = self._sample_prior(theta)
        diff = theta - mu
        log_y = current_ll - float(torch.empty(()).exponential_())

        alpha = float(torch.rand(())) * (2.0 * math.pi)
        alpha_min = alpha - 2.0 * math.pi
        alpha_max = alpha

        n_evals = 0
        new_theta, new_ll = theta, current_ll
        for _ in range(self.max_shrinks):
            proposal = mu + diff * math.cos(alpha) + nu * math.sin(alpha)
            n_evals += 1
            lp_prop = _as_float(self.log_likelihood(proposal))
            if lp_prop > log_y:
                new_theta, new_ll = proposal, lp_prop
                break
            if alpha < 0.0:
                alpha_min = alpha
            else:
                alpha_max = alpha
            alpha = alpha_min + float(torch.rand(())) * (alpha_max - alpha_min)

        self.m += 1
        self._store_cache(new_theta, torch.tensor(new_ll, dtype=theta.dtype, device=theta.device))

        if self.log_prior is not None:
            lp_total = new_ll + _as_float(self.log_prior(new_theta))
        elif factor_info is not None:
            lp_total = new_ll + self._gaussian_log_prior(new_theta, mu, factor_info)
        else:
            lp_total = new_ll

        self.last_stats = {
            "n_evals": float(n_evals),
            "accept_stat": 1.0,
            "step_size": 1.0,
            "lp": lp_total,
        }
        return new_theta, 1.0, 1.0, False

    def init_sampler(self):
        pass

    def reset(self):
        self.m = 0
        self._cached_factor = None
        self._cached_factor_meta = None
        self.invalidate_cache()
