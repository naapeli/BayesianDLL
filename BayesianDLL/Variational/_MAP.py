from collections.abc import Mapping

import torch

from .. import Model


class MAPResult(Mapping):
    """The result of :func:`find_map`: a read-only mapping from parameter names to their values at the mode.

    ``result["sigma"]``, ``result.keys()``, ``result.items()``, ``len(result)``
    and iteration all refer to the parameters, like a dictionary.

    Attributes
    ----------
    params : dict[str, torch.Tensor]
        The constrained values of the random and deterministic parameters at the mode.
    history : list[float]
        The log joint density recorded every ``callback_frequency`` epochs.
    log_prob : float
        The log joint density at the returned values (the objective of :func:`find_map`).
    """

    def __init__(self, mode: dict[str, torch.Tensor], history: list[float], log_prob: float):
        self._mode = dict(mode)
        self.history = list(history)
        self.log_prob = log_prob

    def mode(self) -> dict[str, torch.Tensor]:
        """Return a copy of the parameter values at the mode."""
        return {name: value.clone() for name, value in self._mode.items()}

    @property
    def params(self) -> dict[str, torch.Tensor]:
        return dict(self._mode)

    def __getitem__(self, name):
        if name not in self._mode:
            raise KeyError(f"Parameter '{name}' not found in the MAP result.")
        return self._mode[name]

    def __iter__(self):
        return iter(self._mode)

    def __len__(self):
        return len(self._mode)

    def __repr__(self):
        params_str = ", ".join(f"{k}: {tuple(v.shape)}" for k, v in self._mode.items())
        return f"MAPResult(log_prob={self.log_prob:.3f}, params={{{params_str}}})"


def find_map(model: Model, lr=1e-2, epochs=100, betas=(0.9, 0.999), callback_frequency=1, verbose=True):
    """Maximise the model's log joint density with Adam, in place.

    Every latent takes ``epochs`` Adam ascent steps (learning rate ``lr``,
    moment decay rates ``betas``) on its unconstrained value, using the
    hand-written gradient ``model.joint_grad_log_prob``. The objective is
    the log joint in the unconstrained space, which includes the
    ``log|det J|`` of every transform: the result is the mode of the
    posterior of the unconstrained values, which in general differs from
    the mode of the constrained parameters (e.g. for a ``HalfNormal``
    scale). For a GP likelihood (:class:`~BayesianDLL.GP.ExactGP`, ...)
    with priors on the hyperparameters this is a type-II MAP estimate; it
    is a type-II maximum-likelihood estimate only with flat priors in the
    unconstrained space.

    The model's latents are left at the final values. Every
    ``callback_frequency`` epochs the log joint is recorded (and printed if
    ``verbose``).

    Parameters
    ----------
    model : Model
        The probabilistic model to optimize.
    lr : float, default 1e-2
        Learning rate (step size) for Adam optimization.
    epochs : int, default 100
        Number of optimization steps.
    betas : tuple[float, float], default (0.9, 0.999)
        Exponential decay rates for the first and second moment estimates in Adam.
    callback_frequency : int, default 1
        Frequency (in epochs) at which log joint probability is recorded and printed.
    verbose : bool, default True
        Whether to print log joint probability during optimization.

    Returns
    -------
    MAPResult
        Object containing the mode parameters, history of log joint probabilities,
        and final log probability.
    """
    model._capture_training_data()
    if not model._compiled:
        model.compile()
    history = []

    param_names = list(model.params.keys())
    m = {}
    v = {}
    u = {}
    t = 0

    for name in param_names:
        val = model.params[name].unconstrained_value
        m[name] = torch.zeros_like(val)
        v[name] = torch.zeros_like(val)
        u[name] = val

    compiled = None
    if epochs >= 5 and param_names:
        comp_key = ("map", tuple(param_names))
        compiled = model._compiled_evaluators.get(comp_key)
        if compiled is None:
            from .._compiled import CompiledEvaluator
            compiled = CompiledEvaluator(
                model,
                param_names,
                list(model.params.values()) + list(model.enumerated_params.values()),
                list(model.observed_params.values()),
                packed=False,
                batched=False,
            )
            model._compiled_evaluators[comp_key] = compiled

    for epoch in range(epochs):
        t += 1

        res = None
        if epoch >= 1 and compiled is not None:
            res = compiled(*(u[name] for name in param_names))
        if res is not None:
            logp, grads = res
            if epoch % callback_frequency == 0:
                history.append(logp.item())
                if verbose:
                    print(f"Epoch: {epoch + 1} - Log_prob: {logp.item():.2f}")
        else:
            for name in param_names:
                model.params[name].set_unconstrained_value(u[name])
            if epoch % callback_frequency == 0:
                logp, grads = model.log_prob_and_grad()
                history.append(logp.item())
                if verbose:
                    print(f"Epoch: {epoch + 1} - Log_prob: {logp.item():.2f}")
            else:
                grads = model.joint_grad_log_prob()

        step_size = lr / (1.0 - betas[0] ** t)
        inv_sqrt_b2 = (1.0 - betas[1] ** t) ** -0.5
        b1, b2 = betas
        one_minus_b1 = 1.0 - b1
        one_minus_b2 = 1.0 - b2
        for name in param_names:
            grad = grads[name]
            m_t = m[name]
            v_t = v[name]
            m_t.mul_(b1).add_(grad, alpha=one_minus_b1)
            v_t.mul_(b2).addcmul_(grad, grad, value=one_minus_b2)
            denom = v_t.sqrt().mul_(inv_sqrt_b2).add_(1e-8)
            u[name] = u[name] + step_size * (m_t / denom)

    for name in param_names:
        model.params[name].set_unconstrained_value(u[name])

    final_logp = model.model_log_prob().item()
    mode = {
        name: param.constrained_value.detach().clone()
        for name, param in model.params.items()
    }
    for name, param in model.deterministic_params.items():
        val = getattr(param, "constrained_value", getattr(param, "value", None))
        if val is not None:
            mode[name] = torch.as_tensor(val).detach().clone()

    return MAPResult(mode, history, final_logp)

