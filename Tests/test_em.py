import pytest
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Variational import EMResult, Guide, em
from BayesianDLL.Distributions import Bernoulli, Beta, HalfNormal, Normal, Ordered


def _build_two_lines_model(seed=42, n_obs=140):
    """Two intersecting lines mixture with explicit binary latent assignments ``z``."""
    gen = torch.Generator().manual_seed(seed)
    true_slopes = torch.tensor([-1.2, 1.8], dtype=torch.float64)
    true_intercepts = torch.tensor([0.4, -0.3], dtype=torch.float64)
    true_sigma = 0.35
    true_pi = 0.4

    x = torch.empty(n_obs, dtype=torch.float64).uniform_(-2.5, 2.5, generator=gen)
    true_z = (torch.rand(n_obs, dtype=torch.float64, generator=gen) < true_pi).long()
    eps = torch.randn(n_obs, dtype=torch.float64, generator=gen)
    y = true_slopes[true_z] * x + true_intercepts[true_z] + true_sigma * eps

    with Model() as model:
        slopes = RandomParameter("slopes", Ordered(Normal(0.0, 5.0), 2))
        intercepts = RandomParameter("intercepts", Normal(0.0, 5.0), shape=2)
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        pi = RandomParameter("pi", Beta(2.0, 2.0))

        x_data = Data("x", x)
        with plate("observations", x_data):
            z = RandomParameter("z", Bernoulli(pi), shape=())
            mean = slopes[z] * x_data + intercepts[z]
            ObservedParameter("y", Normal(mean, sigma), y)

    truth = {
        "slopes": true_slopes,
        "intercepts": true_intercepts,
        "sigma": true_sigma,
        "pi": true_pi,
        "z": true_z,
    }
    return model, truth


def _build_hierarchical_normal_model(seed=7, n_groups=16, n_per_group=8):
    """Continuous-latent hierarchical model: group means ``u_g ~ N(mu, tau)``."""
    gen = torch.Generator().manual_seed(seed)
    true_mu = 2.5
    true_tau = 1.2
    true_sigma = 0.5

    true_u = true_mu + true_tau * torch.randn(n_groups, dtype=torch.float64, generator=gen)
    y = true_u.unsqueeze(1) + true_sigma * torch.randn(n_groups, n_per_group, dtype=torch.float64, generator=gen)
    group_idx = torch.arange(n_groups).repeat_interleave(n_per_group)
    y_flat = y.reshape(-1)

    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 5.0))
        tau = RandomParameter("tau", HalfNormal(3.0))
        sigma = RandomParameter("sigma", HalfNormal(3.0))
        u = RandomParameter("u", Normal(mu, tau), shape=n_groups)
        g_data = Data("g", group_idx)
        with plate("observations", g_data):
            ObservedParameter("y", Normal(u[g_data], sigma), y_flat)

    truth = {"mu": true_mu, "tau": true_tau, "sigma": true_sigma, "u": true_u, "y_group_mean": y.mean(dim=1), "n_per_group": n_per_group}
    return model, truth


@pytest.mark.parametrize("method", ["saem", "mc"])
def test_em_two_lines_discrete_latents(method):
    model, truth = _build_two_lines_model(seed=42, n_obs=140)
    result = em(
        model,
        latents=["z"],
        method=method,
        n_iters=50,
        e_samples=20,
        m_steps=15,
        m_lr=0.05,
        seed=0,
        verbose=False,
    )

    assert isinstance(result, EMResult)
    assert result.method == method
    assert result.guide is None
    assert len(result.history) == 50
    assert result.history[-1] > result.history[0]
    assert torch.isfinite(torch.tensor(result.log_prob))

    assert torch.allclose(result["slopes"], truth["slopes"], atol=0.25)
    assert torch.allclose(result["intercepts"], truth["intercepts"], atol=0.25)
    assert abs(result["sigma"].item() - truth["sigma"]) < 0.12
    assert abs(result["pi"].item() - truth["pi"]) < 0.15

    assert result.latents["z"].shape == (20, 140)
    assert result.latent_means["z"].shape == (140,)
    assert bool(((result.latent_means["z"] >= 0.0) & (result.latent_means["z"] <= 1.0)).all())
    accuracy = ((result.latent_means["z"] > 0.5).long() == truth["z"]).double().mean().item()
    assert accuracy > 0.85


@pytest.mark.parametrize("method", ["saem", "variational"])
def test_em_hierarchical_continuous_latents(method):
    model, truth = _build_hierarchical_normal_model(seed=7, n_groups=16, n_per_group=8)
    kwargs = {"e_warmup": 15} if method == "saem" else {"e_epochs": 40, "e_lr": 0.05}
    result = em(
        model,
        latents="u",
        method=method,
        n_iters=35,
        e_samples=8,
        m_steps=15,
        m_lr=0.05,
        seed=1,
        verbose=False,
        **kwargs,
    )

    assert isinstance(result, EMResult)
    assert result.method == method
    if method == "variational":
        assert isinstance(result.guide, Guide)
    else:
        assert result.guide is None

    # Empirical group means give the exact target around true_mu/tau/sigma for this finite sample.
    sample_u_mean = truth["u"].mean().item()
    sample_u_std = truth["u"].std().item()
    assert abs(result["mu"].item() - sample_u_mean) < 0.35
    assert abs(result["tau"].item() - sample_u_std) < 0.45
    assert abs(result["sigma"].item() - truth["sigma"]) < 0.15

    assert result.latents["u"].shape == (8, 16)
    assert result.latent_means["u"].shape == (16,)

    # Exact analytical conditional posterior mean E[u_g | y, mu_hat, tau_hat, sigma_hat]
    mu_hat = result["mu"].item()
    tau_hat = result["tau"].item()
    sigma_hat = result["sigma"].item()
    n_g = truth["n_per_group"]
    prec_prior = 1.0 / (tau_hat ** 2)
    prec_lik = n_g / (sigma_hat ** 2)
    exact_u_post_mean = (prec_prior * mu_hat + prec_lik * truth["y_group_mean"]) / (prec_prior + prec_lik)
    assert torch.allclose(result.latent_means["u"], exact_u_post_mean, atol=0.35)
    rmse_vs_truth = torch.sqrt(((result.latent_means["u"] - truth["u"]) ** 2).mean()).item()
    assert rmse_vs_truth < 0.35


def test_em_variational_with_discrete_latent_auto_guide():
    """Variational EM auto-builds a Bernoulli guide for discrete binary latents."""
    gen = torch.Generator().manual_seed(11)
    n_obs = 60
    true_z = (torch.rand(n_obs, dtype=torch.float64, generator=gen) < 0.5).long()
    means_true = torch.tensor([-2.0, 2.0], dtype=torch.float64)
    y = means_true[true_z] + 0.5 * torch.randn(n_obs, dtype=torch.float64, generator=gen)

    with Model() as model:
        means = RandomParameter("means", Ordered(Normal(0.0, 5.0), 2))
        pi = RandomParameter("pi", Beta(2.0, 2.0))
        with plate("obs", n_obs):
            z = RandomParameter("z", Bernoulli(pi), shape=())
            ObservedParameter("y", Normal(means[z], 0.5), y)

    result = em(
        model,
        latents=["z"],
        method="variational",
        n_iters=25,
        e_samples=12,
        e_epochs=30,
        e_lr=0.1,
        m_steps=10,
        m_lr=0.05,
        seed=0,
        verbose=False,
    )

    assert isinstance(result.guide, Guide)
    assert result.latents["z"].shape == (12, n_obs)
    assert torch.allclose(result["means"], means_true, atol=0.5)


def test_em_result_mapping_interface_and_reproducibility():
    model_a, _ = _build_two_lines_model(seed=42, n_obs=40)
    model_b, _ = _build_two_lines_model(seed=42, n_obs=40)

    res_a = em(model_a, latents=["z"], method="saem", n_iters=6, e_samples=5, m_steps=5, callback_frequency=2, seed=123, verbose=False)
    res_b = em(model_b, latents=["z"], method="saem", n_iters=6, e_samples=5, m_steps=5, callback_frequency=2, seed=123, verbose=False)

    # Mapping protocol
    expected_keys = {"slopes", "intercepts", "sigma", "pi"}
    assert set(res_a.keys()) == expected_keys
    assert set(res_a.params.keys()) == expected_keys
    assert len(res_a) == len(expected_keys)
    assert "z" not in res_a
    assert "z" in res_a.latents
    assert "z" in res_a.latent_means
    assert len(res_a.history) == 3  # iterations 0, 2, 4
    assert "EMResult" in repr(res_a)

    with pytest.raises(KeyError):
        _ = res_a["does_not_exist"]

    # mode() returns cloned tensors
    mode = res_a.mode()
    mode["sigma"].fill_(-999.0)
    assert res_a["sigma"].item() > 0.0

    # Reproducibility with seed
    for key in expected_keys:
        assert torch.allclose(res_a[key], res_b[key])
    assert torch.equal(res_a.latents["z"], res_b.latents["z"])


def test_em_validation_errors():
    model, _ = _build_two_lines_model(seed=42, n_obs=20)

    # Unknown latent name
    with pytest.raises(ValueError, match="not found"):
        em(model, latents=["nonexistent"], verbose=False)

    # Empty latents
    with pytest.raises(ValueError, match="at least one"):
        em(model, latents=[], verbose=False)

    # Duplicate latent name
    with pytest.raises(ValueError, match="more than once"):
        em(model, latents=["z", "z"], verbose=False)

    # All model params in latents (no global params left)
    with pytest.raises(ValueError, match="at least one global"):
        em(model, latents=list(model.params.keys()), verbose=False)

    # Discrete parameter left as global parameter (not in latents)
    with pytest.raises(ValueError, match="discrete"):
        em(model, latents=["slopes"], verbose=False)

    # Invalid method
    with pytest.raises(ValueError, match="method must be one of"):
        em(model, latents=["z"], method="exact_magic", verbose=False)

    # Invalid numeric arguments
    with pytest.raises(ValueError, match="saem_power"):
        em(model, latents=["z"], saem_power=1.5, verbose=False)

    with pytest.raises(ValueError, match="guide is only supported"):
        em(model, latents=["z"], method="saem", guide=object(), verbose=False)


def test_em_custom_guide_and_verbose():
    model, truth = _build_hierarchical_normal_model(seed=7, n_groups=8, n_per_group=6)
    result = em(
        model,
        latents=["u"],
        method="variational",
        guide=lambda e_model: Guide(e_model, default_family="mean_field"),
        n_iters=10,
        e_samples=6,
        e_epochs=15,
        e_lr=0.05,
        m_steps=8,
        m_lr=0.05,
        seed=0,
        verbose=True,
        callback_frequency=5,
    )
    assert isinstance(result, EMResult)
    assert isinstance(result.guide, Guide)
    assert len(result.history) == 2
    assert torch.isfinite(result["mu"]).all()


def test_em_coupled_discrete_latents_sweep_fallback():
    """Coupled discrete latents where coordinates do not factorise fall back cleanly to FiniteGibbs sweep."""
    # z_0, z_1 are coupled through their sum z.sum() entering y ~ Normal(mu * z.sum(), sigma).
    from BayesianDLL import DeterministicParameter

    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 5.0))
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        z = RandomParameter("z", Bernoulli(0.5), shape=2)
        z_sum = DeterministicParameter(
            "z_sum",
            lambda zv: zv.sum(dim=-1, keepdim=True),
            inputs=[z],
            derivative_func=lambda zv: {"z": torch.ones_like(zv)},
        )
        y_obs = torch.tensor([3.9, 4.1, 4.0, 3.8, 4.2], dtype=torch.float64)
        ObservedParameter("y", Normal(mu * z_sum, sigma), y_obs)

    result = em(
        model,
        latents=["z"],
        method="saem",
        n_iters=15,
        e_samples=6,
        e_warmup=4,
        m_steps=10,
        m_lr=0.08,
        seed=0,
        verbose=False,
    )
    assert isinstance(result, EMResult)
    assert result.latents["z"].shape == (6, 2)
    assert torch.isfinite(result["mu"]).all()
    assert torch.isfinite(result["sigma"]).all()


def test_em_deterministic_global_param_and_set_params():
    """Global deterministic parameters are exposed on EMResult and mode() works with model.set_params."""
    from BayesianDLL.Deterministic import Exp

    gen = torch.Generator().manual_seed(3)
    y = 2.0 + 0.6 * torch.randn(30, dtype=torch.float64, generator=gen)

    with Model() as model:
        log_sigma = RandomParameter("log_sigma", Normal(0.0, 2.0))
        sigma = Exp("sigma", log_sigma)
        mu = RandomParameter("mu", Normal(0.0, 5.0))
        z = RandomParameter("z", Normal(mu, sigma), shape=30)
        ObservedParameter("y", Normal(z, 0.2), y)

    result = em(
        model,
        latents=["z"],
        method="saem",
        n_iters=12,
        e_samples=6,
        e_warmup=10,
        m_steps=10,
        m_lr=0.05,
        seed=0,
        verbose=False,
    )
    assert "sigma" in result
    assert torch.allclose(result["sigma"], torch.exp(result["log_sigma"]))
    model.set_params(result)
    assert torch.allclose(model.params["mu"].constrained_value, result["mu"])

