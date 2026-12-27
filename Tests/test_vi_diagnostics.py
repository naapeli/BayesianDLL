"""Unit tests for PSIS-VI diagnostics and importance-weighted correction."""

import math
import pytest
import torch

from BayesianDLL import DeterministicParameter, Model, ObservedParameter, RandomParameter
from BayesianDLL.Variational import Group, Guide, VariationalParameter
from BayesianDLL.Distributions import Exponential, HalfNormal, LogNormal, Normal
from BayesianDLL.Distributions.Transforms import LogTransform
from BayesianDLL.Evaluation import VIDiagnosticsResult, check_diagnostics
from BayesianDLL.Samplers import SamplingResult
from BayesianDLL.Variational import BaseGuide, bbvi, elbo, laplace
from BayesianDLL.Variational._groups import LatentLayout
from BayesianDLL.Variational._guide import trace_from_unconstrained


def _conjugate_normal_model(y_vals=(2.0, 2.5, 1.8, 2.2), prior_mean=0.0, prior_sd=2.0, lik_sd=0.8):
    """Normal-Normal conjugate model with known analytical posterior and log marginal likelihood."""
    y = torch.tensor(y_vals, dtype=torch.float64)
    n = len(y)
    with Model() as model:
        mu = RandomParameter("mu", Normal(prior_mean, prior_sd))
        mu_sq = DeterministicParameter(
            "mu_sq",
            lambda x: x * x,
            derivative_func=lambda x: {"mu": 2.0 * x},
            inputs=[mu],
        )
        ObservedParameter("y", Normal(mu, lik_sd), y)

    prec0 = 1.0 / (prior_sd ** 2)
    prec_lik = n / (lik_sd ** 2)
    post_var = 1.0 / (prec0 + prec_lik)
    post_sd = math.sqrt(post_var)
    post_mean = post_var * (prec0 * prior_mean + (y.sum().item()) / (lik_sd ** 2))

    # Exact log p(y) for y_i ~ N(mu, lik_sd^2), mu ~ N(prior_mean, prior_sd^2):
    # log p(y) = log p(mu=0) + sum log p(y_i | mu=0) - log p(mu=0 | y)
    def _norm_logpdf(val, m, s):
        return -0.5 * ((val - m) / s) ** 2 - math.log(s * math.sqrt(2.0 * math.pi))

    log_z = (
        _norm_logpdf(0.0, prior_mean, prior_sd)
        + sum(_norm_logpdf(float(yi), 0.0, lik_sd) for yi in y)
        - _norm_logpdf(0.0, post_mean, post_sd)
    )
    return model, post_mean, post_sd, log_z


def _correlated_gaussian_model():
    """2D strongly correlated Gaussian posterior: x1 ~ N(0, 1.5), x2 | x1 ~ N(1.5*x1, 0.3)."""
    with Model() as model:
        x1 = RandomParameter("x1", Normal(0.0, 1.5))
        x2 = RandomParameter("x2", Normal(1.5 * x1, 0.3))
    return model


class _CustomFlatGuide(BaseGuide):
    """Custom BaseGuide returning flat tensor (n, D) from sample_and_log_prob."""

    def __init__(self, model, loc, scale):
        self.model = model
        self.layout = LatentLayout(model, purpose="CustomFlatGuide")
        self.loc = torch.as_tensor(loc, dtype=self.layout.dtype).reshape(self.layout.dim)
        self.scale = torch.as_tensor(scale, dtype=self.layout.dtype).reshape(self.layout.dim)

    def validate(self, model=None):
        target = self.model if model is None else model
        self.layout.check(target)

    def variational_parameters(self):
        return {}

    def _elbo(self, model, n_samples, scales=None, kl_weight=1.0):
        raise NotImplementedError

    def sample_and_log_prob(self, n_samples):
        eps = torch.randn(n_samples, self.layout.dim, dtype=self.layout.dtype)
        z = self.loc + eps * self.scale
        log_q = (-0.5 * eps ** 2 - torch.log(self.scale) - 0.5 * math.log(2.0 * math.pi)).sum(dim=-1)
        return z, log_q

    def sample(self, n_samples=1000, n_chains=1):
        z, _ = self.sample_and_log_prob(n_chains * n_samples)
        return trace_from_unconstrained(self.model, self.layout, z.reshape(n_chains, n_samples, self.layout.dim))


class _CustomDictGuide(_CustomFlatGuide):
    """Custom BaseGuide returning batched dict {name: (n, *shape)} from sample_and_log_prob."""

    def sample_and_log_prob(self, n_samples):
        z, log_q = super().sample_and_log_prob(n_samples)
        return self.layout.unpack(z), log_q


class _CustomListOfDictsGuide(_CustomFlatGuide):
    """Custom BaseGuide returning list of n dicts from sample_and_log_prob."""

    def sample_and_log_prob(self, n_samples):
        z, log_q = super().sample_and_log_prob(n_samples)
        return [self.layout.unpack(z[i]) for i in range(n_samples)], log_q


class _UnsupportedGuide(BaseGuide):
    """Custom BaseGuide without pieces or sample_and_log_prob."""

    def validate(self, model=None):
        return None

    def variational_parameters(self):
        return {}

    def _elbo(self, model, n_samples, scales=None, kl_weight=1.0):
        raise NotImplementedError

    def sample(self, n_samples=1000, n_chains=1):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Core PSIS-VI accuracy and status tests
# ---------------------------------------------------------------------------

def test_exact_conjugate_posterior_diagnostics():
    model, post_mean, post_sd, exact_log_z = _conjugate_normal_model()
    guide = Guide(model, default_family="mean_field")
    vp = guide.variational_parameters()
    vp["mu_loc"].set_new_value(torch.tensor([post_mean], dtype=torch.float64))
    vp["mu_scale"].set_new_value(torch.tensor([post_sd], dtype=torch.float64))

    res = check_diagnostics(guide, model=model, n_samples=400, seed=0)

    assert isinstance(res, VIDiagnosticsResult)
    assert res.ok is True
    assert res.status == "good"
    assert res.khat < 0.5
    assert res.warnings == []
    assert res.elbo == pytest.approx(exact_log_z, abs=1e-10)
    assert res.log_z == pytest.approx(exact_log_z, abs=1e-10)
    assert res.log_z_psis == pytest.approx(exact_log_z, abs=1e-10)
    assert res.ess == pytest.approx(400.0, rel=1e-8)
    assert res.weights.shape == (400,)
    assert res.log_ratios.shape == (400,)
    assert float(res.weights.sum()) == pytest.approx(1.0, abs=1e-12)
    assert isinstance(res.draws, SamplingResult)
    assert res.draws["mu"].shape == (1, 400, 1)
    assert "mu_sq" in res.draws.deterministic_trace
    assert res.draws["mu_sq"].shape == (1, 400, 1)
    assert "status='good'" in repr(res)


def test_underdispersed_guide_flagged_as_bad():
    model, post_mean, post_sd, _ = _conjugate_normal_model()
    guide = Guide(model, default_family="mean_field")
    vp = guide.variational_parameters()
    # Severely underdispersed + shifted guide => heavy-tailed importance ratios => khat >= 0.7
    vp["mu_loc"].set_new_value(torch.tensor([post_mean + 2.0 * post_sd], dtype=torch.float64))
    vp["mu_scale"].set_new_value(torch.tensor([0.25 * post_sd], dtype=torch.float64))

    res = check_diagnostics(guide, model=model, n_samples=1000, seed=1)

    assert res.khat >= 0.7
    assert res.ok is False
    assert res.status == "bad"
    assert len(res.warnings) >= 1
    assert any("upgrading" in w.lower() or "k-hat" in w.lower() for w in res.warnings)


def test_moderate_mismatch_ok_status_and_warning():
    model, post_mean, post_sd, _ = _conjugate_normal_model()
    guide = Guide(model, default_family="mean_field")
    vp = guide.variational_parameters()
    # Slightly underdispersed guide chosen to land in 0.5 <= khat < 0.7
    vp["mu_loc"].set_new_value(torch.tensor([post_mean], dtype=torch.float64))
    vp["mu_scale"].set_new_value(torch.tensor([0.62 * post_sd], dtype=torch.float64))

    res = check_diagnostics(guide, model=model, n_samples=2000, seed=42)

    assert 0.5 <= res.khat < 0.7
    assert res.ok is True
    assert res.status == "ok"
    assert len(res.warnings) >= 1
    assert any("reweighting" in w.lower() for w in res.warnings)


def test_psis_reweighting_and_resampling_correct_bias():
    model, post_mean, post_sd, exact_log_z = _conjugate_normal_model()
    guide = Guide(model, default_family="mean_field")
    vp = guide.variational_parameters()
    # Overdispersed and shifted guide: low khat, raw mean/sd strongly biased, PSIS corrects both!
    vp["mu_loc"].set_new_value(torch.tensor([post_mean + 0.8 * post_sd], dtype=torch.float64))
    vp["mu_scale"].set_new_value(torch.tensor([1.6 * post_sd], dtype=torch.float64))

    res = check_diagnostics(guide, model=model, n_samples=2000, seed=7)

    assert res.status == "good"
    assert res.ok is True
    assert res.log_z_psis == pytest.approx(exact_log_z, abs=0.05)

    raw_mean = float(res.draws["mu"].flatten().mean())
    raw_sd = float(res.draws["mu"].flatten().std())
    psis_mean = float(res.psis_mean("mu").item())
    psis_sd = float(res.psis_sd("mu").item())

    assert abs(psis_mean - post_mean) < 0.25 * abs(raw_mean - post_mean)
    assert abs(psis_sd - post_sd) < 0.25 * abs(raw_sd - post_sd)
    assert abs(psis_mean - post_mean) < 0.03
    assert abs(psis_sd - post_sd) < 0.03

    # Dict return forms & deterministic inclusion
    mean_dict = res.psis_mean()
    sd_dict = res.psis_sd()
    assert list(mean_dict.keys()) == ["mu"]
    assert list(sd_dict.keys()) == ["mu"]
    assert torch.allclose(mean_dict["mu"], res.psis_mean("mu"))
    assert torch.allclose(sd_dict["mu"], res.psis_sd("mu"))

    mean_with_det = res.psis_mean(include_deterministic=True)
    sd_with_det = res.psis_sd(include_deterministic=True)
    assert "mu_sq" in mean_with_det and "mu_sq" in sd_with_det
    expected_mu_sq = post_mean ** 2 + post_sd ** 2
    assert float(mean_with_det["mu_sq"].item()) == pytest.approx(expected_mu_sq, abs=0.15)

    # Systematic resampling
    resampled = res.resample(n_samples=2000, seed=11)
    assert isinstance(resampled, SamplingResult)
    assert resampled["mu"].shape == (1, 2000, 1)
    assert "mu_sq" in resampled.deterministic_trace
    assert resampled["mu_sq"].shape == (1, 2000, 1)
    assert float(resampled["mu"].flatten().mean()) == pytest.approx(psis_mean, abs=0.02)
    assert float(resampled["mu"].flatten().std()) == pytest.approx(psis_sd, abs=0.02)

    # Reproducibility of resample with seed and default n_samples
    resampled_a = res.resample(seed=5)
    resampled_b = res.resample(seed=5)
    assert resampled_a["mu"].shape == (1, 2000, 1)
    assert torch.equal(resampled_a["mu"], resampled_b["mu"])


# ---------------------------------------------------------------------------
# Coverage of all BaseGuide types
# ---------------------------------------------------------------------------

def test_mean_field_vs_full_rank_and_low_rank_on_correlated_model():
    model = _correlated_gaussian_model()

    mf = Guide(model, default_family="mean_field", init_scale=0.5)
    fr = Guide(model, default_family="full_rank", init_scale=0.5)
    lr = Guide(model, default_family="low_rank", rank=1, init_scale=0.5)

    torch.manual_seed(0)
    bbvi(model, mf, n_samples=4, epochs=300, lr=0.05, lrd=0.995, verbose=False)
    torch.manual_seed(0)
    bbvi(model, fr, n_samples=4, epochs=600, lr=0.05, lrd=0.995, verbose=False)
    torch.manual_seed(0)
    bbvi(model, lr, n_samples=4, epochs=600, lr=0.05, lrd=0.995, verbose=False)

    d_mf = check_diagnostics(mf, model=model, n_samples=1000, seed=0)
    d_fr = check_diagnostics(fr, model=model, n_samples=1000, seed=0)
    d_lr = check_diagnostics(lr, model=model, n_samples=1000, seed=0)

    # Mean-field fails on strong correlation; full-rank and rank-1 low-rank succeed
    assert d_mf.khat >= 0.7
    assert d_mf.status == "bad"
    assert d_fr.khat < 0.5
    assert d_fr.status == "good"
    assert d_fr.log_z_psis == pytest.approx(0.0, abs=0.05)
    assert d_lr.khat < 0.5
    assert d_lr.status == "good"
    assert d_lr.log_z_psis == pytest.approx(0.0, abs=0.05)


def test_laplace_approximation_full_rank_and_mean_field():
    model, _, _, exact_log_z = _conjugate_normal_model()
    lap_fr = laplace(model, epochs=200, newton_steps=10, family="full_rank", verbose=False)
    lap_mf = laplace(model, epochs=200, newton_steps=10, family="mean_field", verbose=False)

    d_fr = check_diagnostics(lap_fr, model=model, n_samples=400, seed=0)
    d_mf = check_diagnostics(lap_mf, model=model, n_samples=400, seed=0)

    assert d_fr.status == "good"
    assert d_fr.log_z_psis == pytest.approx(exact_log_z, abs=1e-6)
    assert d_fr.log_z_psis == pytest.approx(float(lap_fr.log_marginal_likelihood), abs=1e-6)
    assert d_mf.status == "good"
    assert d_mf.log_z_psis == pytest.approx(exact_log_z, abs=1e-6)


def test_constrained_handwritten_entry_jacobian_and_deterministic_trace():
    """Constrained-space LogNormal guide for a positive latent includes exact transform log-Jacobian."""
    with Model() as model:
        sigma = RandomParameter("sigma", LogNormal(0.3, 0.6))
        sigma_double = DeterministicParameter(
            "sigma_double",
            lambda s: 2.0 * s,
            derivative_func=lambda s: {"sigma": 2.0 * torch.ones_like(s)},
            inputs=[sigma],
        )

    # Exact constrained-space guide matching the prior LogNormal(0.3, 0.6) => exact log Z = 0!
    with Guide(model) as guide:
        RandomParameter(
            "sigma",
            LogNormal(
                VariationalParameter("loc", torch.tensor([0.3], dtype=torch.float64)),
                VariationalParameter("scale", torch.tensor([0.6], dtype=torch.float64), transform=LogTransform()),
            ),
        )

    res = check_diagnostics(guide, model=model, n_samples=300, seed=0)
    assert res.status == "good"
    assert res.ok is True
    assert res.elbo == pytest.approx(0.0, abs=1e-10)
    assert res.log_z_psis == pytest.approx(0.0, abs=1e-10)
    assert res.ess == pytest.approx(300.0, rel=1e-8)
    assert bool((res.draws["sigma"] > 0).all())
    assert torch.allclose(res.draws["sigma_double"], 2.0 * res.draws["sigma"])

    # Also test a slightly mismatched constrained guide vs elbo()
    with Model() as model2:
        s = RandomParameter("s", HalfNormal(1.0))
        ObservedParameter("y", Exponential(s), torch.tensor([0.5, 1.2, 0.8], dtype=torch.float64))
    with Guide(model2) as guide2:
        RandomParameter(
            "s",
            LogNormal(
                VariationalParameter("loc", torch.tensor([0.0], dtype=torch.float64)),
                VariationalParameter("scale", torch.tensor([0.5], dtype=torch.float64), transform=LogTransform()),
            ),
        )
    bbvi(model2, guide2, n_samples=4, epochs=150, lr=0.05, verbose=False)
    res2 = check_diagnostics(guide2, model=model2, n_samples=600, seed=3)
    elbo_ref, _ = elbo(model2, guide2, n_samples=600)
    assert res2.elbo == pytest.approx(float(elbo_ref), abs=0.1)
    assert res2.status == "good"


def test_structured_group_guide():
    model = _correlated_gaussian_model()
    with Guide(model) as structured:
        with Group(["x1", "x2"]):
            q1 = RandomParameter(
                "x1",
                Normal(
                    VariationalParameter("m1", torch.tensor([0.0], dtype=torch.float64)),
                    VariationalParameter("s1", torch.tensor([1.5], dtype=torch.float64), transform=LogTransform()),
                ),
            )
            RandomParameter(
                "x2",
                Normal(
                    VariationalParameter("a", torch.tensor([1.5], dtype=torch.float64)) * q1,
                    VariationalParameter("s2", torch.tensor([0.3], dtype=torch.float64), transform=LogTransform()),
                ),
            )

    res = check_diagnostics(structured, model=model, n_samples=300, seed=0)
    assert res.status == "good"
    assert res.ok is True
    assert res.elbo == pytest.approx(0.0, abs=1e-10)
    assert res.log_z_psis == pytest.approx(0.0, abs=1e-10)
    assert res.ess == pytest.approx(300.0, rel=1e-8)


@pytest.mark.parametrize("guide_cls", [_CustomFlatGuide, _CustomDictGuide, _CustomListOfDictsGuide])
def test_custom_duck_typed_sample_and_log_prob(guide_cls):
    model, post_mean, post_sd, exact_log_z = _conjugate_normal_model()
    guide = guide_cls(model, loc=[post_mean], scale=[post_sd])

    res = check_diagnostics(guide, model=model, n_samples=300, seed=0)
    assert res.status == "good"
    assert res.elbo == pytest.approx(exact_log_z, abs=1e-10)
    assert res.log_z_psis == pytest.approx(exact_log_z, abs=1e-10)
    assert res.ess == pytest.approx(300.0, rel=1e-8)


# ---------------------------------------------------------------------------
# Reproducibility, side effects, high-D caveat, and error handling
# ---------------------------------------------------------------------------

def test_reproducibility_and_no_side_effects():
    model, post_mean, post_sd, _ = _conjugate_normal_model()
    orig_mu = model.params["mu"].unconstrained_value.clone()

    guide = Guide(model, default_family="mean_field")
    vp = guide.variational_parameters()
    vp["mu_loc"].set_new_value(torch.tensor([post_mean + 0.3], dtype=torch.float64))
    vp["mu_scale"].set_new_value(torch.tensor([1.2 * post_sd], dtype=torch.float64))

    torch.manual_seed(999)
    before_rng = torch.get_rng_state()
    r1 = check_diagnostics(guide, model=model, n_samples=250, seed=123)
    after_rng = torch.get_rng_state()
    r2 = check_diagnostics(guide, model=model, n_samples=250, seed=123)

    assert torch.equal(before_rng, after_rng)
    assert torch.equal(model.params["mu"].unconstrained_value, orig_mu)
    assert r1.khat == r2.khat
    assert r1.elbo == r2.elbo
    assert r1.log_z == r2.log_z
    assert r1.log_z_psis == r2.log_z_psis
    assert r1.ess == r2.ess
    assert torch.equal(r1.weights, r2.weights)
    assert torch.equal(r1.log_ratios, r2.log_ratios)


def test_high_dimensional_caveat_warning():
    with Model() as model:
        RandomParameter("z", Normal(0.0, 1.0), shape=(25,))

    guide = Guide(model, default_family="mean_field", init_scale=1.0)
    res = check_diagnostics(guide, model=model, n_samples=200, seed=0)

    assert res.status == "good"
    assert res.ok is True
    assert any("high-dimensional" in w.lower() and "25" in w for w in res.warnings)


def test_validation_errors():
    model, _, _, _ = _conjugate_normal_model()
    guide = Guide(model, default_family="mean_field")

    # Works with single argument (uses guide.model automatically)
    res_auto = check_diagnostics(guide, n_samples=50, seed=0)
    assert isinstance(res_auto, VIDiagnosticsResult)
    assert isinstance(res_auto.issues, list)

    with pytest.raises(TypeError):
        check_diagnostics(object())

    with pytest.raises(ValueError, match="n_samples"):
        check_diagnostics(guide, model=model, n_samples=0)

    with pytest.raises(ValueError, match="bool"):
        check_diagnostics(guide, model=model, n_samples=True)

    with pytest.raises(TypeError, match="sample_and_log_prob"):
        check_diagnostics(_UnsupportedGuide(), model=model, n_samples=50)

    res = check_diagnostics(guide, model=model, n_samples=50, seed=0)
    with pytest.raises(ValueError, match="n_samples"):
        res.resample(n_samples=0)
    with pytest.raises(ValueError, match="bool"):
        res.resample(n_samples=False)
    with pytest.raises(KeyError):
        res.psis_mean("nonexistent")
