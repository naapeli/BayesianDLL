"""Tests for amortized variational inference, local latent subsampling, and delta guides."""

import math
import pytest
import torch

from BayesianDLL import (
    Data,
    Group,
    Guide,
    Model,
    ObservedParameter,
    RandomParameter,
    VariationalParameter,
    bbvi,
    elbo,
    find_map,
    plate,
)
from BayesianDLL.Deterministic import Exp, SiLU
from BayesianDLL.Distributions import HalfNormal, Normal
from BayesianDLL.Variational import _ELBO
from BayesianDLL.Variational._minibatch import Subsampler


torch.set_default_dtype(torch.float64)


def _vae_model_and_guide(n=40, d_x=4, d_z=2, h=6, default_family="delta", seed=0):
    torch.manual_seed(seed)
    z_true = torch.randn(n, d_z)
    W_true = torch.randn(d_z, d_x) * 0.8
    X = z_true @ W_true + 0.2 * torch.randn(n, d_x)

    with Model() as vae:
        x_data = Data("x", X, event_ndim=1)
        W1_dec = RandomParameter("W1_dec", Normal(0.0, 1.0), shape=(d_z, h), initial_value=0.1 * torch.randn(d_z, h))
        b1_dec = RandomParameter("b1_dec", Normal(0.0, 1.0), shape=(h,), initial_value=torch.zeros(h))
        W2_dec = RandomParameter("W2_dec", Normal(0.0, 1.0), shape=(h, d_x), initial_value=0.1 * torch.randn(h, d_x))
        b2_dec = RandomParameter("b2_dec", Normal(0.0, 1.0), shape=(d_x,), initial_value=torch.zeros(d_x))

        with plate("data", x_data):
            z = RandomParameter("z", Normal(0.0, 1.0), shape=(d_z,))
            dec_h = SiLU("dec_h", z @ W1_dec + b1_dec)
            x_hat = dec_h @ W2_dec + b2_dec
            ObservedParameter("x_obs", Normal(x_hat, 0.3), x_data)

    with Guide(vae, default_family=default_family) as guide:
        W1_enc = VariationalParameter("W1_enc", 0.1 * torch.randn(d_x, h))
        b1_enc = VariationalParameter("b1_enc", torch.zeros(h))
        W_mu = VariationalParameter("W_mu", 0.1 * torch.randn(h, d_z))
        b_mu = VariationalParameter("b_mu", torch.zeros(d_z))
        W_ls = VariationalParameter("W_ls", 0.05 * torch.randn(h, d_z))
        b_ls = VariationalParameter("b_ls", torch.full((d_z,), -0.5))

        with plate("data", x_data):
            h_enc = SiLU("enc_h", x_data @ W1_enc + b1_enc)
            z_mu = h_enc @ W_mu + b_mu
            z_sd = Exp("z_sd", h_enc @ W_ls + b_ls)
            RandomParameter("z", Normal(z_mu, z_sd))

    return vae, guide, x_data, X


def test_delta_guide_matches_map_and_has_exact_zero_covariance():
    torch.manual_seed(0)
    y = torch.randn(30) * 0.5 + 2.0

    with Model() as model:
        mu = RandomParameter("mu", Normal(0.0, 5.0))
        sigma = RandomParameter("sigma", HalfNormal(2.0))
        with plate("obs", len(y)):
            ObservedParameter("y", Normal(mu, sigma), y)

    map_res = find_map(model, lr=0.05, epochs=400, verbose=False)
    mode = map_res.mode()
    mu_map = mode["mu"].clone()
    sigma_map = mode["sigma"].clone()

    # Reset and fit with a delta guide
    model.params["mu"].set_unconstrained_value(torch.zeros(1))
    model.params["sigma"].set_unconstrained_value(torch.zeros(1))
    guide = Guide(model, default_family="delta")
    bbvi(model, guide, n_samples=1, epochs=400, lr=0.05, verbose=False)

    moments_u = guide.moments(space="unconstrained")
    moments_c = guide.moments(space="constrained")
    assert moments_c.estimated == []
    torch.testing.assert_close(moments_c.mean("mu"), mu_map, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(moments_c.mean("sigma"), sigma_map, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(moments_u.matrix, torch.zeros_like(moments_u.matrix))
    torch.testing.assert_close(moments_c.matrix, torch.zeros_like(moments_c.matrix))

    trace = guide.sample(5)
    assert trace["mu"].shape == (1, 5, 1)
    torch.testing.assert_close(trace["mu"][0, 0], trace["mu"][0, 4])


@pytest.mark.parametrize("batch_size,kl_weight", [(None, 1.0), (10, 1.0), (10, 0.4)])
def test_amortized_vae_elbo_gradients_match_autograd(batch_size, kl_weight):
    vae, guide, x_data, X = _vae_model_and_guide(n=20, d_x=3, d_z=2, h=4, default_family="delta", seed=1)
    pieces = guide.validate(vae)
    table = guide.variational_parameters()

    subsampler = Subsampler(vae, batch_size, allow_local_latents=True, guide=guide) if batch_size is not None else None
    gen = torch.Generator().manual_seed(7)

    if subsampler is None:
        torch.manual_seed(42)
        elbo_val, grads = _ELBO.estimate_elbo(vae, pieces, n_samples=3, kl_weight=kl_weight)
        X_batch = X
        scale = 1.0
    else:
        with subsampler.minibatch(generator=gen) as scales:
            X_batch = x_data.value.clone()
            scale = float(scales["x_obs"])
            torch.manual_seed(42)
            elbo_val, grads = _ELBO.estimate_elbo(vae, pieces, n_samples=3, scales=scales, kl_weight=kl_weight)

    # Recompute exact same Monte Carlo objective with PyTorch autograd.
    # Replay the exact same standard normal draws by grabbing the parameters.
    # Extract encoder & decoder tensors with requires_grad=True.
    vp_by_name = {vp.name: vp.value.detach().clone().requires_grad_(True) for vp in table.values()}
    key_to_vp_name = {k: vp.name for k, vp in table.items()}

    # Recover the exact noise draws by reseeding identically and calling piece.draw.
    torch.manual_seed(42)
    if subsampler is None:
        for p in pieces:
            p.draw(3)
        z_draws = next(p for p in pieces if isinstance(p, _ELBO.HandWrittenEntries))._draws["z"]
    else:
        gen2 = torch.Generator().manual_seed(7)
        with subsampler.minibatch(generator=gen2):
            for p in pieces:
                p.draw(3)
            z_draws = next(p for p in pieces if isinstance(p, _ELBO.HandWrittenEntries))._draws["z"]

    W1_enc = vp_by_name["W1_enc"]
    b1_enc = vp_by_name["b1_enc"]
    W_mu = vp_by_name["W_mu"]
    b_mu = vp_by_name["b_mu"]
    W_ls = vp_by_name["W_ls"]
    b_ls = vp_by_name["b_ls"]
    W1_dec = vp_by_name["default_W1_dec_loc"]
    b1_dec = vp_by_name["default_b1_dec_loc"]
    W2_dec = vp_by_name["default_W2_dec_loc"]
    b2_dec = vp_by_name["default_b2_dec_loc"]

    h_enc = torch.nn.functional.silu(X_batch @ W1_enc + b1_enc)
    z_mu = h_enc @ W_mu + b_mu
    z_sd = torch.exp(h_enc @ W_ls + b_ls)
    eps = ((z_draws - z_mu.detach()) / z_sd.detach()).detach()

    log_p_global = (
        torch.distributions.Normal(0.0, 1.0).log_prob(W1_dec).sum()
        + torch.distributions.Normal(0.0, 1.0).log_prob(b1_dec).sum()
        + torch.distributions.Normal(0.0, 1.0).log_prob(W2_dec).sum()
        + torch.distributions.Normal(0.0, 1.0).log_prob(b2_dec).sum()
    )

    total_elbo = 0.0
    total_obj = 0.0
    for i in range(3):
        z_i = z_mu + z_sd * eps[i]
        dec_h = torch.nn.functional.silu(z_i @ W1_dec + b1_dec)
        x_hat = dec_h @ W2_dec + b2_dec
        log_lik = scale * torch.distributions.Normal(x_hat, 0.3).log_prob(X_batch).sum()
        log_pz = scale * torch.distributions.Normal(0.0, 1.0).log_prob(z_i).sum()
        log_qz = scale * torch.distributions.Normal(z_mu, z_sd).log_prob(z_i).sum()
        total_elbo = total_elbo + log_lik + log_p_global + log_pz - log_qz
        total_obj = total_obj + log_lik + kl_weight * (log_p_global + log_pz - log_qz)

    total_elbo = total_elbo / 3
    total_obj = total_obj / 3
    torch.testing.assert_close(elbo_val, total_elbo.detach(), atol=1e-10, rtol=1e-10)

    ordered_keys = list(grads.keys())
    tensors = [vp_by_name[key_to_vp_name[k]] for k in ordered_keys]
    ref_grads = torch.autograd.grad(total_obj, tensors)
    for k, ref in zip(ordered_keys, ref_grads):
        torch.testing.assert_close(grads[k], ref, atol=1e-9, rtol=1e-9, msg=f"Mismatch for {k}")


@pytest.mark.parametrize("default_family", ["delta", "mean_field"])
def test_vae_minibatch_training_and_test_encoding(default_family):
    vae, guide, x_data, X = _vae_model_and_guide(n=60, d_x=4, d_z=2, h=8, default_family=default_family, seed=3)

    torch.manual_seed(0)
    history = bbvi(
        vae,
        guide,
        n_samples=1,
        epochs=200,
        lr=0.03,
        batch_size=20,
        kl_annealing=40,
        verbose=False,
    )
    assert all(math.isfinite(v) for v in history)
    assert sum(history[-10:]) / 10 > sum(history[:10]) / 10

    # Encode unseen test data of a different batch size without rebuilding model or guide.
    X_test = X[:12].clone()
    x_data.set_value(X_test)
    trace = guide.sample(10)
    assert trace["z"].shape == (1, 10, 12, 2)
    assert trace["dec_h"].shape == (1, 10, 12, 8)
    assert torch.isfinite(trace["z"]).all()


def test_non_amortized_local_latent_still_rejected_for_minibatch():
    vae, _, _, _ = _vae_model_and_guide(n=20, d_x=3, d_z=2, h=4, default_family="mean_field", seed=0)
    plain_guide = Guide(vae, default_family="mean_field")
    with pytest.raises(ValueError, match="local latents cannot be subsampled"):
        bbvi(vae, plain_guide, batch_size=5, epochs=5, verbose=False)


def test_structured_amortized_hierarchical_vae_minibatch():
    torch.manual_seed(2)
    n, d_x, d_z1, d_z2 = 24, 3, 2, 2
    X = torch.randn(n, d_x)

    with Model() as model:
        x_data = Data("x", X, event_ndim=1)
        W_dec = RandomParameter("W_dec", Normal(0.0, 1.0), shape=(d_z1, d_x), initial_value=0.1 * torch.randn(d_z1, d_x))
        with plate("data", x_data):
            z2 = RandomParameter("z2", Normal(0.0, 1.0), shape=(d_z2,))
            z1 = RandomParameter("z1", Normal(z2, 1.0), shape=(d_z1,))
            ObservedParameter("x_obs", Normal(z1 @ W_dec, 0.5), x_data)

    from BayesianDLL.Distributions.Transforms import LogTransform

    with Guide(model, default_family="delta") as guide:
        W_enc2 = VariationalParameter("W_enc2", 0.1 * torch.randn(d_x, d_z2))
        W_enc1 = VariationalParameter("W_enc1", 0.1 * torch.randn(d_z2, d_z1))
        s2 = VariationalParameter("s2", torch.full((d_z2,), 0.5), transform=LogTransform())
        s1 = VariationalParameter("s1", torch.full((d_z1,), 0.5), transform=LogTransform())
        with Group(["z2", "z1"]):
            with plate("data", x_data):
                q_z2 = RandomParameter("z2", Normal(x_data @ W_enc2, s2))
                RandomParameter("z1", Normal(q_z2 @ W_enc1, s1))

    history = bbvi(model, guide, n_samples=1, epochs=30, lr=0.02, batch_size=8, verbose=False)
    assert len(history) == 30 and all(math.isfinite(v) for v in history)

    x_data.set_value(X[:5])
    draws = guide.sample(4)
    assert draws["z1"].shape == (1, 4, 5, d_z1)
    assert draws["z2"].shape == (1, 4, 5, d_z2)
