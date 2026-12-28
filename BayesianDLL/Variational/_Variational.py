import operator

import torch

from .._model import Model
from ._guide import BaseGuide


def _kl_schedule(kl_annealing):
    """``epoch -> KL weight`` for :func:`bbvi`, or ``None`` without annealing."""
    if kl_annealing is None:
        return None
    if callable(kl_annealing):
        def schedule(epoch):
            weight = float(kl_annealing(epoch))
            if not 0 < weight <= 1:
                raise ValueError(f"kl_annealing({epoch}) must be in (0, 1], got {weight}.")
            return weight
        return schedule
    try:
        warmup = None if isinstance(kl_annealing, bool) else operator.index(kl_annealing)
    except TypeError:
        warmup = None
    if warmup is None or warmup < 0:
        raise TypeError(
            "kl_annealing must be None, a non-negative number of warm-up epochs or a callable epoch -> weight, "
            f"got {kl_annealing!r}."
        )
    if warmup == 0:
        return None
    return lambda epoch: min(1.0, epoch / warmup)


def bbvi(model: Model, guide, n_samples=1, epochs=100, lr=1e-2, betas=(0.9, 0.999), clip_norm=10.0, lrd=1.0, callback_frequency=1, verbose=True, batch_size=None, subsample_plate=None, kl_annealing=None):
    """Black-box variational inference with a hand-written, clipped Adam optimiser.

    The ELBO gradient uses the reparameterisation trick for guide
    distributions with ``has_rsample`` and the score-function estimator with
    a baseline otherwise (see :func:`BayesianDLL.Variational.elbo`).

    Args:
        model: the model.
        guide: a :class:`BaseGuide` bound to ``model`` (a :class:`Guide` or a
            :class:`LaplaceApproximation`).
        n_samples: Monte Carlo samples per ELBO estimate.
        epochs: number of optimisation steps.
        lr: learning rate.
        betas: Adam parameters (beta1, beta2).
        clip_norm: maximum L2 norm of each parameter's gradient.
        lrd: learning-rate decay factor per epoch (applied before every
            step, so step ``t`` uses ``lr * lrd**t``).
        callback_frequency: record (and print) the ELBO every this many epochs.
        verbose: print the ELBO.
        batch_size: when given, every epoch uses a random minibatch of
            ``batch_size`` observations along a plate whose size comes from
            ``Data`` (stochastic variational inference). The likelihood of
            the minibatch is scaled by ``N / batch_size``, and the ``Data``
            inputs whose batch dimension is the plate dimension are sliced
            consistently.
        subsample_plate: name of the plate to subsample; needed only when
            several plates qualify.
        kl_annealing: down-weight the prior and entropy part of the ELBO early
            in training. Epoch ``t`` (from 1) follows the gradient of
            ``E_q[log p(y | theta) + w_t (log p(theta) - log q(theta))]``
            with the KL weight ``w_t`` in ``(0, 1]``: with an integer ``W``,
            ``w_t = min(1, t / W)`` (a linear warm-up over ``W`` epochs;
            ``0`` switches annealing off); with a callable, ``w_t =
            kl_annealing(t)``. The likelihood then shapes the guide before the
            prior pulls weakly determined latents back towards it (e.g. the
            hidden units of a Bayesian neural network). ``None`` (default):
            ``w_t = 1``, plain BBVI. ``log p(theta)`` is the sum of the
            latents' prior terms in the unconstrained space; everything else
            (the observations, with the minibatch scaling, and the log
            marginal of enumerated latents) counts as ``log p(y | theta)``,
            and the log-Jacobians of hand-written entries count with
            ``log q``. The gradient is computed as ``w_t`` times the ELBO
            gradient of the model with its likelihood raised to the power
            ``1 / w_t``, so every kind of guide piece works unchanged.

    Variational parameters may be tensors of any shape (e.g. matrices). Each
    one takes its Adam steps in its ``unconstrained_value`` coordinates
    (``log`` scale, or a log-diagonal lower-triangular parameterisation for
    ``scale_tril``).

    Returns the list of recorded ELBO values. They are always estimates of
    the true ELBO (``w = 1``), also during a KL warm-up, from the draws of
    that epoch (with minibatches, of the minibatch ELBO).
    """
    if not isinstance(guide, BaseGuide):
        raise TypeError(f"guide must be a BaseGuide, got {type(guide).__name__}.")
    schedule = _kl_schedule(kl_annealing)
    guide.validate(model)
    model._capture_training_data()
    table = guide.variational_parameters()
    m = {key: torch.zeros_like(parameter.unconstrained_value) for key, parameter in table.items()}
    v = {key: torch.zeros_like(parameter.unconstrained_value) for key, parameter in table.items()}
    current_lr = lr
    history = []

    subsampler = None
    if batch_size is not None:
        from ._groups import Group
        from ._guide import Guide
        from ._minibatch import Subsampler

        pieces = guide.validate(model)
        if isinstance(guide, Guide):
            subsampler = Subsampler(model, batch_size, subsample_plate, allow_local_latents=True, guide=guide)
            if subsampler.local_latents:
                local_names = {p.name for p in subsampler.local_latents}
                for piece in pieces:
                    if isinstance(piece, Group) and (set(piece.names) & local_names):
                        bad = sorted(set(piece.names) & local_names)
                        raise ValueError(
                            f"The latent '{bad[0]}' is inside the plate '{subsampler.plate_name}'; "
                            "local latents cannot be subsampled unless covered by an amortized hand-written guide."
                        )
        else:
            subsampler = Subsampler(model, batch_size, subsample_plate)

    b1, b2 = betas
    one_minus_b1 = 1.0 - b1
    one_minus_b2 = 1.0 - b2
    for epoch in range(1, epochs + 1):
        current_lr *= lrd
        options = {} if schedule is None else {"kl_weight": schedule(epoch)}
        if subsampler is None:
            current_elbo, grads = guide._elbo(model, n_samples, **options)
        else:
            with subsampler.minibatch() as scales:
                current_elbo, grads = guide._elbo(model, n_samples, scales=scales, **options)

        step_size = current_lr / (1.0 - b1 ** epoch)
        inv_sqrt_b2 = (1.0 - b2 ** epoch) ** -0.5
        for key, grad in grads.items():
            if key not in table:
                raise ValueError(f"Parameter {key} not found in guide.")
            parameter = table[key]
            grad = parameter.unconstrained_grad(grad)
            grad_norm = torch.linalg.norm(grad.reshape(-1))
            clip_coef = torch.clamp(clip_norm / (grad_norm + 1e-8), max=1.0)
            clipped_grad = grad * clip_coef

            m_t = m[key]
            v_t = v[key]
            m_t.mul_(b1).add_(clipped_grad, alpha=one_minus_b1)
            v_t.mul_(b2).addcmul_(clipped_grad, clipped_grad, value=one_minus_b2)
            denom = v_t.sqrt().mul_(inv_sqrt_b2).add_(1e-8)
            new_value = parameter.unconstrained_value + step_size * (m_t / denom)
            parameter.set_unconstrained_value(new_value)

        if epoch % callback_frequency == 0:
            history.append(float(current_elbo))
            if verbose:
                weight = "" if not options or options["kl_weight"] == 1 else f" | KL weight: {options['kl_weight']:.3g}"
                print(f"Epoch {epoch} | ELBO: {float(current_elbo):.4f}{weight}")

    return history
