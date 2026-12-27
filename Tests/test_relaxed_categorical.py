"""Tests for RelaxedOneHotCategorical (Gumbel-Softmax / Concrete) and discrete VAEs."""

import math
import pytest
import torch

from BayesianDLL import Data, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Samplers import sample
from BayesianDLL.Variational import Guide, VariationalParameter, bbvi
from BayesianDLL.Deterministic import SiLU
from BayesianDLL.Distributions import Normal, RelaxedOneHotCategorical
from BayesianDLL.Variational import _ELBO
from BayesianDLL.Variational._minibatch import Subsampler


torch.set_default_dtype(torch.float64)


@pytest.mark.parametrize("use_probs", [False, True])
def test_relaxed_onehot_log_pdf_and_grads_match_autograd(use_probs):
    torch.manual_seed(0)
    tau = torch.tensor(0.6, requires_grad=True)
    raw = torch.randn(4, 3)
    if use_probs:
        param = torch.softmax(raw, dim=-1).detach().clone().requires_grad_(True)
        dist = RelaxedOneHotCategorical(tau.detach(), probs=param.detach())
    else:
        param = raw.detach().clone().requires_grad_(True)
        dist = RelaxedOneHotCategorical(tau.detach(), logits=param.detach())

    y_raw = torch.softmax(torch.randn(4, 3), dim=-1)
    y = y_raw.detach().clone().requires_grad_(True)

    # Compare against PyTorch's RelaxedOneHotCategorical
    ref_dist = (
        torch.distributions.RelaxedOneHotCategorical(tau, probs=param)
        if use_probs
        else torch.distributions.RelaxedOneHotCategorical(tau, logits=param)
    )
    ref_lp = ref_dist.log_prob(y)
    our_lp = dist.log_pdf(y.detach())
    torch.testing.assert_close(our_lp, ref_lp.detach(), atol=1e-10, rtol=1e-10)

    # Exact gradients w.r.t. y, param, tau
    ref_y_grad, ref_p_grad, ref_tau_grad = torch.autograd.grad(ref_lp.sum(), [y, param, tau])
    our_y_grad = dist.log_pdf_grad(y.detach())
    our_p_grads = dist.log_pdf_param_grads(y.detach())
    key = "probs" if use_probs else "logits"

    torch.testing.assert_close(our_y_grad, ref_y_grad, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(our_p_grads[key], ref_p_grad, atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(our_p_grads["temperature"].sum(), ref_tau_grad, atol=1e-9, rtol=1e-9)


def test_relaxed_onehot_unconstrained_grad_matches_autograd():
    torch.manual_seed(1)
    logits = torch.tensor([0.3, -0.5, 0.8, -0.2])
    dist = RelaxedOneHotCategorical(0.5, logits=logits)
    z = torch.randn(3, 3, requires_grad=True)

    # Reference unconstrained log prob via stick-breaking inverse + log_abs_det_jacobian
    log_y = dist.transform.log_simplex(z)
    u = logits - 0.5 * log_y
    ref_lp = (
        math.lgamma(4)
        + 3 * math.log(0.5)
        + u.sum(dim=-1)
        - log_y.sum(dim=-1)
        - 4 * torch.logsumexp(u, dim=-1)
    ).sum() + dist.transform.log_abs_det_jacobian(z)
    (ref_grad,) = torch.autograd.grad(ref_lp, z)

    our_lp = dist._log_prob_unconstrained(z.detach())
    our_grad = dist._log_prob_grad_unconstrained(z.detach())
    torch.testing.assert_close(our_lp, ref_lp.detach(), atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(our_grad, ref_grad, atol=1e-9, rtol=1e-9)


@pytest.mark.parametrize("batch_size,kl_weight", [(None, 1.0), (8, 1.0), (8, 0.5)])
def test_gumbel_softmax_amortized_elbo_gradients_match_autograd(batch_size, kl_weight):
    torch.manual_seed(2)
    n, d_x, K, h = 16, 2, 4, 6
    tau = 0.6
    X = torch.randn(n, d_x)

    with Model() as model:
        x_data = Data("x", X, event_ndim=1)
        W_dec = RandomParameter("W_dec", Normal(0.0, 2.0), shape=(K, d_x), initial_value=0.3 * torch.randn(K, d_x))
        with plate("data", x_data):
            z = RandomParameter("z", RelaxedOneHotCategorical(tau, probs=torch.full((K,), 1.0 / K)))
            ObservedParameter("x_obs", Normal(z @ W_dec, 0.4), x_data)

    with Guide(model, default_family="delta") as guide:
        W1 = VariationalParameter("W1", 0.2 * torch.randn(d_x, h))
        b1 = VariationalParameter("b1", torch.zeros(h))
        W2 = VariationalParameter("W2", 0.2 * torch.randn(h, K))
        b2 = VariationalParameter("b2", torch.zeros(K))
        with plate("data", x_data):
            h_enc = SiLU("h_enc", x_data @ W1 + b1)
            enc_logits = h_enc @ W2 + b2
            RandomParameter("z", RelaxedOneHotCategorical(tau, logits=enc_logits))

    pieces = guide.validate(model)
    table = guide.variational_parameters()
    subsampler = Subsampler(model, batch_size, allow_local_latents=True, guide=guide) if batch_size is not None else None
    gen = torch.Generator().manual_seed(5)

    if subsampler is None:
        torch.manual_seed(99)
        elbo_val, grads = _ELBO.estimate_elbo(model, pieces, n_samples=2, kl_weight=kl_weight)
        X_batch = X
        scale = 1.0
    else:
        with subsampler.minibatch(generator=gen) as scales:
            X_batch = x_data.value.clone()
            scale = float(scales["x_obs"])
            torch.manual_seed(99)
            elbo_val, grads = _ELBO.estimate_elbo(model, pieces, n_samples=2, scales=scales, kl_weight=kl_weight)

    # Replay exact same Gumbel draws by reseeding identically
    torch.manual_seed(99)
    if subsampler is None:
        for p in pieces:
            p.draw(2)
        z_draws = next(p for p in pieces if isinstance(p, _ELBO.HandWrittenEntries))._draws["z"]
    else:
        gen2 = torch.Generator().manual_seed(5)
        with subsampler.minibatch(generator=gen2):
            for p in pieces:
                p.draw(2)
            z_draws = next(p for p in pieces if isinstance(p, _ELBO.HandWrittenEntries))._draws["z"]

    vp_by_name = {vp.name: vp.value.detach().clone().requires_grad_(True) for vp in table.values()}
    key_to_vp_name = {k: vp.name for k, vp in table.items()}

    W1_t, b1_t = vp_by_name["W1"], vp_by_name["b1"]
    W2_t, b2_t = vp_by_name["W2"], vp_by_name["b2"]
    W_dec_t = vp_by_name["default_W_dec_loc"]

    enc_logits_t = torch.nn.functional.silu(X_batch @ W1_t + b1_t) @ W2_t + b2_t
    # Recover exact gumbel noise up to an additive constant: log(y) * tau - logits
    g_recovered = (tau * torch.log(z_draws) - enc_logits_t.detach().unsqueeze(0)).detach()

    prior_dist = torch.distributions.RelaxedOneHotCategorical(
        torch.tensor(tau), probs=torch.full((K,), 1.0 / K)
    )
    q_dist = torch.distributions.RelaxedOneHotCategorical(torch.tensor(tau), logits=enc_logits_t)
    log_p_global = torch.distributions.Normal(0.0, 2.0).log_prob(W_dec_t).sum()

    total_elbo = 0.0
    total_obj = 0.0
    for i in range(2):
        z_i = torch.softmax((enc_logits_t + g_recovered[i]) / tau, dim=-1)
        log_lik = scale * torch.distributions.Normal(z_i @ W_dec_t, 0.4).log_prob(X_batch).sum()
        log_pz = scale * prior_dist.log_prob(z_i).sum()
        log_qz = scale * q_dist.log_prob(z_i).sum()
        total_elbo = total_elbo + log_lik + log_p_global + log_pz - log_qz
        total_obj = total_obj + log_lik + kl_weight * (log_p_global + log_pz - log_qz)

    total_elbo = total_elbo / 2
    total_obj = total_obj / 2
    torch.testing.assert_close(elbo_val, total_elbo.detach(), atol=1e-9, rtol=1e-9)

    ordered_keys = list(grads.keys())
    ref_grads = torch.autograd.grad(total_obj, [vp_by_name[key_to_vp_name[k]] for k in ordered_keys])
    for k, ref in zip(ordered_keys, ref_grads):
        torch.testing.assert_close(grads[k], ref, atol=1e-8, rtol=1e-8, msg=f"Mismatch for {k}")


def test_gumbel_softmax_discrete_vae_learns_clusters():
    torch.manual_seed(0)
    centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    n_per = 20
    X = torch.cat([c + 0.2 * torch.randn(n_per, 2) for c in centers], dim=0)
    K = 3
    tau = 0.5

    with Model() as model:
        x_data = Data("x", X, event_ndim=1)
        W_dec = RandomParameter("W_dec", Normal(0.0, 3.0), shape=(K, 2), initial_value=0.3 * torch.randn(K, 2))
        with plate("data", x_data):
            z = RandomParameter("z", RelaxedOneHotCategorical(tau, probs=torch.full((K,), 1.0 / K)))
            ObservedParameter("x_obs", Normal(z @ W_dec, 0.35), x_data)

    with Guide(model, default_family="delta") as guide:
        W1 = VariationalParameter("W1", 0.3 * torch.randn(2, 12))
        b1 = VariationalParameter("b1", torch.zeros(12))
        W2 = VariationalParameter("W2", 0.2 * torch.randn(12, K))
        b2 = VariationalParameter("b2", torch.zeros(K))
        with plate("data", x_data):
            h = SiLU("h", x_data @ W1 + b1)
            RandomParameter("z", RelaxedOneHotCategorical(tau, logits=h @ W2 + b2))

    history = bbvi(model, guide, n_samples=1, epochs=250, lr=0.04, batch_size=20, kl_annealing=50, verbose=False)
    assert all(math.isfinite(v) for v in history)
    assert sum(history[-10:]) / 10 > sum(history[:10]) / 10

    # Check NUTS compatibility on RelaxedOneHotCategorical prior
    with Model() as tiny:
        p = RandomParameter("p", RelaxedOneHotCategorical(0.7, probs=torch.tensor([0.2, 0.5, 0.3])))
        ObservedParameter("y", Normal(p[0:1], 0.3), torch.tensor([0.25]))
    res = sample(20, 10, n_chains=1, model=tiny, progress_bar=False, check_convergence=False, seed=0)
    assert res["p"].shape == (1, 20, 3)
    torch.testing.assert_close(res["p"].sum(dim=-1), torch.ones(1, 20), atol=1e-6, rtol=1e-6)
