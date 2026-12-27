"""Gauss-Newton Laplace approximation: curvature, mode finding, subset Laplace and the linearised predictive."""

import pytest
import torch

from BayesianDLL import Data, DeterministicParameter, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Samplers import sample
from BayesianDLL.Variational import BaseGuide, Guide, LaplaceApproximation, bbvi, elbo, find_map, laplace
from BayesianDLL.Deterministic import Exp, Linear, Tanh
from BayesianDLL.Distributions import Bernoulli, Binomial, HalfNormal, MultivariateNormal, Normal, Poisson
from BayesianDLL.Variational._ggn import GaussNewtonCurvature, NodeJacobians
from BayesianDLL.Variational._groups import LatentLayout
from BayesianDLL.Variational._laplace import finite_difference_hessian, ggn_hessian


def _regression(n=25, scale=0.3, prior=2.0, dynamic_plate=False):
    X = torch.randn(n, 3)
    y = X @ torch.tensor([1.0, -2.0, 0.5]) + 0.7 + scale * torch.randn(n)
    with Model() as model:
        x = Data("X", X, event_ndim=1 if dynamic_plate else 0)
        w = RandomParameter("w", Normal(0.0, prior), shape=(3,))
        b = RandomParameter("b", Normal(0.0, prior), shape=(1,))
        f = Linear("f", x, coefficients=w, intercept=b)
        with plate("obs", x if dynamic_plate else n):
            ObservedParameter("y", Normal(f, scale), y)
    return model, X, y


def _exact_posterior(X, y, scale, prior):
    design = torch.cat([X, torch.ones(len(y), 1)], dim=1)
    precision = design.T @ design / scale ** 2 + torch.eye(4) / prior ** 2
    return torch.linalg.solve(precision, design.T @ y / scale ** 2), precision


def test_ggn_equals_exact_hessian_for_linear_gaussian_model():
    model, X, y = _regression()
    layout = LatentLayout(model)
    flat = layout.current(model) + torch.randn(4)
    ggn = ggn_hessian(model, layout, flat)
    exact = finite_difference_hessian(model, layout, flat)
    torch.testing.assert_close(ggn, exact, atol=1e-6, rtol=1e-6)
    _, precision = _exact_posterior(X, y, 0.3, 2.0)
    torch.testing.assert_close(-ggn, precision, atol=1e-8, rtol=1e-8)


def test_ggn_laplace_is_exact_for_bayesian_linear_regression():
    model, X, y = _regression()
    approximation = laplace(model, epochs=0, hessian="ggn")
    mean, precision = _exact_posterior(X, y, 0.3, 2.0)
    torch.testing.assert_close(approximation.mean, mean, atol=1e-8, rtol=0)
    torch.testing.assert_close(approximation.cov, torch.linalg.inv(precision), atol=1e-8, rtol=1e-6)
    design = torch.cat([X, torch.ones(len(y), 1)], dim=1)
    evidence = torch.distributions.MultivariateNormal(
        torch.zeros(len(y)), 0.3 ** 2 * torch.eye(len(y)) + 4.0 * design @ design.T).log_prob(y)
    assert approximation.log_marginal_likelihood.item() == pytest.approx(evidence.item(), abs=1e-6)
    assert approximation.method == "ggn"


def test_ggn_matches_exact_hessian_for_canonical_links():
    X = torch.randn(30, 2)
    counts = torch.poisson(torch.exp(0.3 * X[:, 0] - 0.2 * X[:, 1]))
    labels = (torch.rand(30) < torch.sigmoid(X[:, 0] - X[:, 1])).to(torch.get_default_dtype())
    for likelihood in ("poisson", "bernoulli_logits", "binomial_logits"):
        with Model() as model:
            x = Data("X", X)
            w = RandomParameter("w", Normal(0.0, 1.5), shape=(2,))
            eta = Linear("eta", x, coefficients=w)
            with plate("obs", 30):
                if likelihood == "poisson":
                    ObservedParameter("y", Poisson(Exp("rate", eta)), counts)
                elif likelihood == "bernoulli_logits":
                    ObservedParameter("y", Bernoulli(logits=eta), labels)
                else:
                    ObservedParameter("y", Binomial(4, logits=eta), torch.clamp(counts, max=4))
        layout = LatentLayout(model)
        flat = torch.tensor([0.4, -0.3])
        torch.testing.assert_close(ggn_hessian(model, layout, flat), finite_difference_hessian(model, layout, flat), atol=1e-5, rtol=1e-5)


class _NoCurvatureNormal(Normal):
    def log_pdf_param_curvature(self, x):
        raise NotImplementedError


def test_terms_without_curvature_fall_back_to_the_exact_hessian():
    X = torch.randn(15, 2)
    y = X @ torch.tensor([1.0, -1.0]) + 0.2 * torch.randn(15)
    with Model() as model:
        w = RandomParameter("w", Normal(0.0, 1.0), shape=(2,))
        f = Linear("f", Data("X", X), coefficients=w)
        with plate("obs", 15):
            ObservedParameter("y", _NoCurvatureNormal(f, 0.5), y)
    layout = LatentLayout(model)
    flat = torch.tensor([0.3, 0.1])
    curvature = GaussNewtonCurvature(model, layout)
    assert curvature.fallback_terms == ["y"]
    torch.testing.assert_close(-curvature.matrix, finite_difference_hessian(model, layout, flat), atol=1e-6, rtol=1e-6)


def test_ggn_is_positive_semidefinite_for_hierarchical_models():
    groups = torch.arange(5).repeat_interleave(4)
    y = torch.randn(20) + torch.randn(5)[groups]
    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 3.0))
        tau = RandomParameter("tau", HalfNormal(2.0))
        theta = RandomParameter("theta", Normal(mu, tau), shape=(5,))
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        mean = DeterministicParameter("mean", lambda t: t[groups], None, [theta],
                                      vjp_func=lambda c, t: {"theta": torch.zeros_like(t).index_add_(0, groups, c)})
        with plate("obs", 20):
            ObservedParameter("y", Normal(mean, sigma), y)
    layout = LatentLayout(model)
    for _ in range(3):
        flat = layout.current(model) + torch.randn(layout.dim)
        with model.temporarily_set_many(layout.unpack(flat)):
            matrix = GaussNewtonCurvature(model, layout).matrix
        assert torch.isfinite(matrix).all()
        assert torch.linalg.eigvalsh(matrix).min() > -1e-8
    approximation = laplace(model, epochs=60, lr=0.08, hessian="ggn")
    assert torch.isfinite(approximation.cov).all()


def test_ggn_with_latent_covariance_and_vector_events():
    """A multivariate normal likelihood with latent mean and covariance (the covariance part is differentiated by finite differences)."""
    y = torch.randn(6, 2)
    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 2.0), shape=(2,))
        s = RandomParameter("s", HalfNormal(1.0))
        cov = DeterministicParameter(
            "cov", lambda s: s * torch.eye(2) + 0.3, lambda s: {"s": torch.eye(2).reshape(-1, 1)}, [s],
        )
        with plate("obs", 6):
            ObservedParameter("y", MultivariateNormal(mu, covariance=cov), y)
    layout = LatentLayout(model)
    curvature = GaussNewtonCurvature(model, layout)
    assert curvature.fallback_terms == ["y"]
    assert torch.linalg.eigvalsh(curvature.matrix).min() > -1e-8
    with Model() as mean_only:
        mu = RandomParameter("mu", Normal(0.0, 2.0), shape=(2,))
        with plate("obs", 6):
            ObservedParameter("y", MultivariateNormal(mu, covariance=torch.tensor([[1.0, 0.4], [0.4, 2.0]])), y)
    layout = LatentLayout(mean_only)
    flat = torch.tensor([0.2, -0.1])
    curvature = GaussNewtonCurvature(mean_only, layout)
    assert curvature.fallback_terms == []
    torch.testing.assert_close(-curvature.matrix, finite_difference_hessian(mean_only, layout, flat), atol=1e-6, rtol=1e-6)


def test_node_jacobians_match_autograd():
    X = torch.randn(7, 1)
    with Model() as model:
        x = Data("X", X)
        w1 = RandomParameter("w1", Normal(0.0, 1.0), shape=(1, 3))
        b1 = RandomParameter("b1", Normal(0.0, 1.0), shape=(3,))
        w2 = RandomParameter("w2", Normal(0.0, 1.0), shape=(3,))
        sigma = RandomParameter("sigma", HalfNormal(1.0))
        h = Tanh("h", Linear("lin", x, coefficients=w1, intercept=b1))
        f = Linear("f", h, coefficients=w2)
        with plate("obs", 7):
            ObservedParameter("y", Normal(f, sigma), torch.randn(7))
    layout = LatentLayout(model)
    flat = layout.current(model) + 0.3 * torch.randn(layout.dim)
    jacobians = NodeJacobians(model, layout)

    def forward(vector):
        values = layout.unpack(vector)
        w1_, b1_, w2_ = values["w1"], values["b1"], values["w2"]
        return torch.tanh(X @ w1_ + b1_) @ w2_

    with model.temporarily_set_many(layout.unpack(flat)):
        jacobian = jacobians.jacobian("f")
    expected = torch.autograd.functional.jacobian(forward, flat)
    torch.testing.assert_close(jacobian, expected, atol=1e-10, rtol=1e-8)


def test_ggn_levenberg_marquardt_finds_the_mode_from_a_poor_start():
    X = torch.randn(40, 2)
    counts = torch.poisson(torch.exp(0.6 * X[:, 0] - 0.4 * X[:, 1] + 0.5))
    with Model() as model:
        w = RandomParameter("w", Normal(0.0, 2.0), shape=(2,), initial_value=torch.tensor([2.0, -2.0]))
        b = RandomParameter("b", Normal(0.0, 2.0), shape=(1,), initial_value=torch.tensor([-1.5]))
        eta = Linear("eta", Data("X", X), coefficients=w, intercept=b)
        with plate("obs", 40):
            ObservedParameter("y", Poisson(Exp("rate", eta)), counts)
    approximation = laplace(model, epochs=0, hessian="ggn", newton_steps=50)
    layout = approximation.layout
    assert float(model.joint_grad_log_prob()["w"].abs().max()) < 1e-7
    reference = laplace(model, epochs=0, hessian="fd")
    torch.testing.assert_close(approximation.mean, reference.mean, atol=1e-6, rtol=0)
    torch.testing.assert_close(approximation.cov, reference.cov, atol=1e-5, rtol=1e-4)


def test_subset_laplace_is_the_conditional_posterior():
    model, X, y = _regression()
    approximation = laplace(model, epochs=0, hessian="ggn", params=["w"])
    assert approximation.names == ["w"]
    mean, precision = _exact_posterior(X, y, 0.3, 2.0)
    # b is held at its starting value 0 (no refinement of the others), so condition on that.
    design = X
    conditional_precision = design.T @ design / 0.3 ** 2 + torch.eye(3) / 2.0 ** 2
    torch.testing.assert_close(approximation.cov, torch.linalg.inv(conditional_precision), atol=1e-8, rtol=1e-6)
    expected_mean = torch.linalg.solve(conditional_precision, design.T @ y / 0.3 ** 2)
    torch.testing.assert_close(approximation.mean, expected_mean, atol=1e-8, rtol=0)
    trace = approximation.sample(5, n_chains=1)
    assert trace["w"].shape == (1, 5, 3)
    assert torch.allclose(trace["b"], torch.zeros(1, 5, 1))
    for method in ("fd", "ggn"):
        again = laplace(model, epochs=0, hessian=method, params=[model.params["w"]])
        torch.testing.assert_close(again.cov, approximation.cov, atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="Unknown latent"):
        laplace(model, epochs=0, params=["nothing"])


def test_linearised_predictive_is_exact_for_linear_models():
    model, X, y = _regression(scale=0.3, dynamic_plate=True)
    approximation = laplace(model, epochs=0, hessian="ggn")
    X_new = torch.randn(6, 3)
    model.data["X"].set_value(X_new)
    assert approximation.linearised_outputs() == ["f"]
    result = approximation.predictive(n_samples=4000, samples_per_step=1, linearise=True)
    f = result["f"]
    design = torch.cat([X_new, torch.ones(6, 1)], dim=1)
    torch.testing.assert_close(f.mean(0), design @ approximation.mean, atol=0.04, rtol=0)
    torch.testing.assert_close(torch.cov(f.T), design @ approximation.cov @ design.T, atol=1e-3, rtol=0.12)
    observations = result["y"]
    assert observations.shape == (4000, 1, 6)
    torch.testing.assert_close(observations[:, 0].var(0), torch.diagonal(design @ approximation.cov @ design.T) + 0.09, atol=6e-3, rtol=0.12)
    plain = approximation.predictive(n_samples=4000, linearise=False)
    torch.testing.assert_close(torch.cov(plain["f"].T), torch.cov(f.T), atol=3e-3, rtol=0.18)
    assert model.deterministic_params["f"]._value_override is None


def test_linearised_predictive_is_the_first_order_expansion_of_a_network():
    torch.manual_seed(1)
    x = torch.linspace(-2, 2, 15).unsqueeze(-1)
    y = torch.sin(x[:, 0]) + 0.1 * torch.randn(15)
    with Model() as model:
        data = Data("x", x)
        w1 = RandomParameter("w1", Normal(0.0, 1.0), shape=(1, 4), initial_value=torch.randn(1, 4))
        b1 = RandomParameter("b1", Normal(0.0, 1.0), shape=(4,))
        w2 = RandomParameter("w2", Normal(0.0, 1.0), shape=(4,), initial_value=torch.randn(4))
        sigma = Exp("sigma", RandomParameter("log_sigma", Normal(-2.0, 0.5), initial_value=torch.tensor([-2.0])))
        f = Linear("f", Tanh("h", Linear("lin", data, coefficients=w1, intercept=b1)), coefficients=w2)
        with plate("obs", 15):
            ObservedParameter("y", Normal(f, sigma), y)
    approximation = laplace(model, epochs=100, lr=0.05, hessian="ggn", newton_steps=20)
    assert approximation.linearised_outputs() == ["f"]
    layout = approximation.layout

    def network(vector):
        values = layout.unpack(vector)
        return torch.tanh(x @ values["w1"] + values["b1"]) @ values["w2"]

    torch.manual_seed(5)
    expected_draws = approximation.sample_unconstrained(20)
    torch.manual_seed(5)
    linear = approximation.predictive(n_samples=20, linearise=True)
    jacobian = torch.autograd.functional.jacobian(network, approximation.mean)
    expected = network(approximation.mean) + (expected_draws - approximation.mean) @ jacobian.T
    torch.testing.assert_close(linear["f"], expected, atol=1e-8, rtol=1e-8)
    nonlinear = approximation.predictive(n_samples=20, linearise=False)
    assert nonlinear["f"].shape == linear["f"].shape == (20, 15)
    assert not torch.allclose(nonlinear["f"], linear["f"])
    # The noise scale is not an output: it is evaluated at the draws.
    assert linear["y"].shape == (20, 1, 15)
    with pytest.raises(ValueError, match="not a deterministic"):
        approximation.predictive(n_samples=2, outputs=["w1"])


def test_ggn_with_enumerated_latents():
    """The summed-out mixture indicators are handled through the exact gradient of their group."""
    y = torch.cat([torch.randn(12) - 2.0, torch.randn(28) + 2.0])
    with Model() as model:
        mu0 = RandomParameter("mu0", Normal(-2.0, 1.0), initial_value=torch.tensor([-1.0]))
        mu1 = RandomParameter("mu1", Normal(2.0, 1.0), initial_value=torch.tensor([1.0]))
        with plate("n", len(y)):
            z = RandomParameter("z", Bernoulli(0.7), shape=(), marginalize=True)
            mean = DeterministicParameter(
                "mean", lambda a, b, z: a + (b - a) * z,
                lambda a, b, z: {"mu0": 1 - z, "mu1": z}, [mu0, mu1, z],
            )
            ObservedParameter("y", Normal(mean, 1.0), y)
    layout = LatentLayout(model)
    curvature = GaussNewtonCurvature(model, layout)
    assert torch.isfinite(curvature.matrix).all()
    assert torch.linalg.eigvalsh(curvature.matrix).min() > -1e-8
    before = model.model_log_prob()
    approximation = laplace(model, epochs=0, hessian="ggn", newton_steps=30)
    assert model.model_log_prob() > before
    assert torch.isfinite(approximation.cov).all()


def test_laplace_mean_field_family_and_moments():
    model, X, y = _regression()
    full = laplace(model, epochs=0, hessian="ggn", family="full_rank")
    mf = laplace(model, epochs=0, hessian="ggn", family="mean_field")

    assert isinstance(full, BaseGuide)
    assert isinstance(mf, BaseGuide)
    assert full.family == "full_rank"
    assert mf.family == "mean_field"

    # Mean-field precision is the diagonal of -H; off-diagonals of cov are zero.
    expected_var = 1.0 / (-torch.diagonal(mf.hessian))
    torch.testing.assert_close(mf.cov, torch.diag(expected_var), atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(mf.scale_tril, torch.diag(expected_var.sqrt()), atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(mf.mean, full.mean, atol=1e-8, rtol=1e-6)

    # moments() matches mean and cov exactly in unconstrained space
    u_moments = full.moments("unconstrained")
    torch.testing.assert_close(u_moments.mean(), full.mean, atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(u_moments.matrix, full.cov, atol=1e-8, rtol=1e-6)

    mf_moments = mf.moments("unconstrained")
    torch.testing.assert_close(mf_moments.matrix, mf.cov, atol=1e-8, rtol=1e-6)

    with pytest.raises(ValueError, match="Unknown family"):
        laplace(model, epochs=0, family="low_rank")


def test_laplace_as_base_guide_elbo_and_bbvi_refinement():
    torch.manual_seed(0)
    model, X, y = _regression()
    mean_exact, precision = _exact_posterior(X, y, 0.3, 2.0)
    cov_exact = torch.linalg.inv(precision)

    # Full-rank Laplace is exact on Bayesian linear regression -> ELBO equals exact log marginal likelihood
    lap = model.laplace(epochs=0, hessian="ggn", family="full_rank")
    elbo_val, grads = elbo(model, lap, n_samples=16)
    assert torch.isfinite(elbo_val)
    assert abs(float(elbo_val) - float(lap.log_marginal_likelihood)) < 1e-4
    assert set(grads) == set(lap.variational_parameters())

    # Mean-field Laplace has strictly lower ELBO than full-rank, and bbvi() refines it in place
    lap_mf = laplace(model, epochs=0, hessian="ggn", family="mean_field")
    torch.manual_seed(1)
    before_elbo = float(elbo(model, lap_mf, n_samples=32)[0])
    # Perturb loc slightly so bbvi clearly improves it and updates mean/cov live
    for p in lap_mf.variational_parameters().values():
        if p.name.endswith("_loc"):
            p.set_new_value(p.value + 0.5)
    perturbed_elbo = float(elbo(model, lap_mf, n_samples=32)[0])
    assert perturbed_elbo < before_elbo
    history = model.bbvi(lap_mf, n_samples=6, epochs=100, lr=0.08, verbose=False)
    after_elbo = float(elbo(model, lap_mf, n_samples=32)[0])
    assert len(history) == 100
    assert after_elbo > perturbed_elbo
    torch.testing.assert_close(lap_mf.mean, mean_exact, atol=0.18, rtol=0.18)
    # The ELBO-optimal mean-field variance of N(mu, Lambda^-1) is 1 / diag(Lambda).
    torch.testing.assert_close(torch.diagonal(lap_mf.cov), 1.0 / torch.diagonal(precision), atol=0.06, rtol=0.35)


def test_laplace_constrained_moments_for_log_transform():
    torch.manual_seed(0)
    y = torch.randn(20) * 1.5
    with Model() as model:
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        with plate("obs", 20):
            ObservedParameter("y", Normal(0.0, sigma), y)
    lap = laplace(model, epochs=80, lr=0.08)
    c_moments = lap.moments("constrained")
    # Exact log-normal mean: exp(mu + var / 2)
    mu = lap.mean[0]
    var = lap.cov[0, 0]
    expected_mean = torch.exp(mu + 0.5 * var)
    expected_var = torch.expm1(var) * torch.exp(2 * mu + var)
    assert c_moments.estimated == []
    torch.testing.assert_close(c_moments.mean("sigma").reshape(()), expected_mean, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(c_moments.matrix[0, 0], expected_var, atol=1e-6, rtol=1e-6)


def test_subset_laplace_rejects_elbo_and_bbvi():
    model, _, _ = _regression()
    sub = laplace(model, epochs=0, hessian="ggn", params=["w"])
    with pytest.raises(ValueError, match="does not cover"):
        sub.variational_parameters()
    with pytest.raises(ValueError, match="does not cover"):
        elbo(model, sub)
    with pytest.raises(ValueError, match="does not cover"):
        bbvi(model, sub, epochs=1, verbose=False)


def test_fitting_functions_import_and_model_method_parity():
    import BayesianDLL
    from BayesianDLL.Samplers import sample as sampler_sample
    from BayesianDLL.Variational import bbvi as var_bbvi, find_map as var_find_map, laplace as var_laplace

    assert sample is sampler_sample
    assert find_map is var_find_map
    assert laplace is var_laplace
    assert bbvi is var_bbvi
    for subpkg_symbol in ("Linear", "sample", "find_map", "laplace", "bbvi", "Guide", "Group"):
        assert not hasattr(BayesianDLL, subpkg_symbol)

    model, _, _ = _regression()
    res = model.find_map(epochs=5, lr=0.05, verbose=False)
    assert "w" in res
    lap = model.laplace(epochs=0, hessian="ggn")
    assert isinstance(lap, LaplaceApproximation) and isinstance(lap, BaseGuide)
    guide = Guide(model, default_family="mean_field")
    hist = model.bbvi(guide, epochs=3, lr=0.05, verbose=False)
    assert len(hist) == 3
