"""Tests for named coordinates and dimensions (coords & dims)."""

import io

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from BayesianDLL import Data, DeterministicParameter, Model, ObservedParameter, RandomParameter, plate
from BayesianDLL.Variational import Guide
from BayesianDLL.Distributions import Bernoulli, Dirichlet, MultivariateNormal, Normal
from BayesianDLL.Evaluation import summary
from BayesianDLL.Evaluation.Graphics import (
    plot_forest,
    plot_pair,
    plot_posterior,
    plot_rank,
)
from BayesianDLL.Samplers import SamplingResult


# ------------------------------------------------------------ Model.coords
def test_model_coords_normalization_and_add_coords():
    model = Model(
        coords={
            "school": ["A", "B", "C"],
            "year": range(2020, 2023),
            "np_dim": np.array(["x", "y"]),
            "torch_dim": torch.tensor([10, 20, 30]),
        }
    )
    assert model.coords == {
        "school": ("A", "B", "C"),
        "year": (2020, 2021, 2022),
        "np_dim": ("x", "y"),
        "torch_dim": (10, 20, 30),
    }
    assert all(isinstance(v, int) for v in model.coords["torch_dim"])
    assert all(isinstance(v, str) for v in model.coords["np_dim"])
    assert model.dims == {}

    returned = model.add_coords({"extra": ("u", "v")})
    assert returned is model
    assert model.coords["extra"] == ("u", "v")


def test_model_coords_validation_errors():
    with pytest.raises(TypeError, match="mapping"):
        Model(coords=[("a", [1, 2])])
    with pytest.raises(TypeError, match="sequence of labels"):
        Model(coords={"school": "ABC"})
    with pytest.raises(ValueError, match="1-dimensional"):
        Model(coords={"bad": torch.zeros(2, 2)})
    with pytest.raises(ValueError, match="1-dimensional"):
        Model(coords={"bad": np.zeros((2, 2))})
    with pytest.raises(ValueError, match="non-empty string"):
        Model(coords={"": ["a"]})

    with Model(coords={"school": ["A", "B"]}) as model:
        RandomParameter("theta", Normal(0.0, 1.0), dims="school")

    with pytest.raises(ValueError, match="Cannot change length"):
        model.add_coords({"school": ["A", "B", "C"]})
    # Same length update is allowed
    model.add_coords({"school": ["X", "Y"]})
    assert model.coords["school"] == ("X", "Y")


# ------------------------------------------------------------ node dims
def test_random_parameter_dims_shape_inference_and_validation():
    coords = {"school": ["A", "B", "C"], "feature": ["age", "income"]}
    with Model(coords=coords) as model:
        mu = RandomParameter("mu", Normal(0.0, 1.0))
        theta = RandomParameter("theta", Normal(mu, 1.0), dims="school")
        beta = RandomParameter("beta", Normal(0.0, 1.0), dims=("school", "feature"))
        explicit_match = RandomParameter("explicit_match", Normal(0.0, 1.0), shape=3, dims="school")
        trailing = RandomParameter("trailing", Normal(0.0, 1.0), shape=(3, 4), dims="school")
        mvn = RandomParameter("mvn", MultivariateNormal(torch.zeros(2), covariance=torch.eye(2)), dims="feature")
        mvn_batched = RandomParameter(
            "mvn_batched",
            MultivariateNormal(torch.zeros(2), covariance=torch.eye(2)),
            dims=("school", "feature"),
        )
        simplex = RandomParameter("simplex", Dirichlet(torch.ones(3)), dims="school")
        z = RandomParameter("z", Bernoulli(0.5), marginalize=True, dims="school")

    assert mu.dims is None
    assert theta.dims == ("school",)
    assert theta.constrained_value.shape == (3,)
    assert beta.dims == ("school", "feature")
    assert beta.constrained_value.shape == (3, 2)
    assert explicit_match.constrained_value.shape == (3,)
    assert trailing.constrained_value.shape == (3, 4)
    assert mvn.constrained_value.shape == (2,)
    assert mvn_batched.constrained_value.shape == (3, 2)
    assert simplex.constrained_value.shape == (3,)
    assert z.dims == ("school",)
    assert z.constrained_value.shape == (3,)
    assert model.dims == {
        "theta": ("school",),
        "beta": ("school", "feature"),
        "explicit_match": ("school",),
        "trailing": ("school",),
        "mvn": ("feature",),
        "mvn_batched": ("school", "feature"),
        "simplex": ("school",),
        "z": ("school",),
    }


def test_random_parameter_dims_with_plates():
    coords = {"school": ["A", "B", "C"], "feature": ["f1", "f2"]}
    with Model(coords=coords) as model:
        with plate("schools", 3):
            a = RandomParameter("a", Normal(0.0, 1.0), dims="school")
            b = RandomParameter("b", Normal(0.0, 1.0), dims=("school", "feature"))
            mvn = RandomParameter(
                "mvn",
                MultivariateNormal(torch.zeros(2), covariance=torch.eye(2)),
                dims=("school", "feature"),
            )

    assert a.constrained_value.shape == (3, 1)
    assert b.constrained_value.shape == (3, 2)
    assert mvn.constrained_value.shape == (3, 2)

    with Model(coords=coords):
        with plate("wrong", 4):
            with pytest.raises(ValueError, match="Shape mismatch"):
                RandomParameter("bad", Normal(0.0, 1.0), dims="school")


def test_node_dims_error_messages_and_no_leaked_nodes():
    coords = {"school": ["A", "B", "C"], "feature": ["f1", "f2"]}
    with Model(coords=coords) as model:
        theta = RandomParameter("theta", Normal(0.0, 1.0), dims="school")

        # Unknown dim name
        with pytest.raises(ValueError, match="Unknown dimension 'missing'"):
            RandomParameter("bad_dim", Normal(0.0, 1.0), dims="missing")
        assert "bad_dim" not in model.params and "bad_dim" not in model.graph

        # Explicit shape mismatch
        with pytest.raises(ValueError, match="Shape mismatch"):
            RandomParameter("bad_shape", Normal(0.0, 1.0), shape=5, dims="school")
        assert "bad_shape" not in model.params

        # Multivariate distribution shape mismatch
        with pytest.raises(ValueError, match="Shape mismatch"):
            RandomParameter("bad_mvn", MultivariateNormal(torch.zeros(4), covariance=torch.eye(4)), dims="school")
        assert "bad_mvn" not in model.params

        # Too many dims for rank
        with pytest.raises(ValueError, match="requires at least 2"):
            RandomParameter("too_many", Normal(0.0, 1.0), shape=(3,), dims=("school", "feature"))

        # DeterministicParameter mismatch leaves no leaked node
        with pytest.raises(ValueError, match="Shape mismatch"):
            DeterministicParameter(
                "bad_det",
                lambda t: t[:2],
                vjp_func=lambda g, t: {"theta": torch.cat([g, torch.zeros(1, dtype=g.dtype)])},
                inputs=[theta],
                dims="school",
            )
        assert "bad_det" not in model.deterministic_params
        assert "bad_det" not in model.graph
        assert "bad_det" not in model.dims

        # ObservedParameter mismatch
        with pytest.raises(ValueError, match="Shape mismatch"):
            ObservedParameter("bad_obs", Normal(theta, 1.0), torch.zeros(5), dims="school")
        assert "bad_obs" not in model.observed_params

        # Data mismatch
        with pytest.raises(ValueError, match="Shape mismatch"):
            Data("bad_data", torch.zeros(5), dims="school")
        assert "bad_data" not in model.data


def test_deterministic_observed_and_data_dims_and_set_value():
    coords = {"school": ["A", "B", "C"], "feature": ["x", "z"]}
    with Model(coords=coords) as model:
        x = Data("x", torch.ones(3, 2, dtype=torch.float64), event_ndim=1, dims=("school", "feature"))
        beta = RandomParameter("beta", Normal(0.0, 1.0), dims="feature")
        lin = DeterministicParameter(
            "lin",
            lambda x_val, b: x_val @ b,
            vjp_func=lambda g, x_val, b: {"beta": x_val.T @ g},
            inputs=[x, beta],
            dims="school",
        )
        y = ObservedParameter("y", Normal(lin, 1.0), torch.zeros(3, dtype=torch.float64), dims="school")

    assert x.dims == ("school", "feature")
    assert lin.dims == ("school",)
    assert y.dims == ("school",)
    assert model.dims == {
        "x": ("school", "feature"),
        "beta": ("feature",),
        "lin": ("school",),
        "y": ("school",),
    }

    # Data.set_value must still allow resizing batch dimension for prediction
    x.set_value(torch.ones(5, 2, dtype=torch.float64))
    assert x.value.shape == (5, 2)


# --------------------------------------------- condition & marginalize
def test_condition_and_marginalize_preserve_coords_and_dims():
    coords = {"school": ["A", "B", "C"]}
    with Model(coords=coords) as model:
        mu = RandomParameter("mu", Normal(0.0, 1.0))
        theta = RandomParameter("theta", Normal(mu, 1.0), dims="school")
        z = RandomParameter("z", Bernoulli(0.5), dims="school")
        ObservedParameter("y", Normal(theta + z, 1.0), torch.zeros(3, dtype=torch.float64), dims="school")

    cond = model.condition(theta=torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))
    assert cond.coords == model.coords
    assert cond.dims == model.dims
    assert cond.observed_params["theta"].dims == ("school",)
    # Independent copies
    cond.add_coords({"extra": ["k"]})
    assert "extra" not in model.coords

    marg = model.marginalize("z")
    assert marg.coords == model.coords
    assert marg.dims == model.dims
    assert marg.enumerated_params["z"].dims == ("school",)


# ----------------------------------------- SamplingResult, sel, thin, IO
def test_sampling_result_format_sel_thin_and_io(tmp_path):
    coords = {"school": ["A", "B", "C"], "coef": ["intercept", "slope"], "year": [2020, 2021]}
    dims = {"theta": ("school",), "beta": ("school", "coef"), "trailing": ("school",), "yr": ("year",)}
    theta_t = torch.arange(2 * 10 * 3, dtype=torch.float64).reshape(2, 10, 3)
    beta_t = torch.arange(2 * 10 * 3 * 2, dtype=torch.float64).reshape(2, 10, 3, 2)
    trailing_t = torch.arange(2 * 10 * 3 * 2, dtype=torch.float64).reshape(2, 10, 3, 2)
    yr_t = torch.arange(2 * 10 * 2, dtype=torch.float64).reshape(2, 10, 2)
    mu_t = torch.randn(2, 10, 1, dtype=torch.float64)

    res = SamplingResult(
        {"mu": mu_t, "theta": theta_t, "beta": beta_t, "trailing": trailing_t, "yr": yr_t},
        [0, 0],
        [[0.8], [0.8]],
        [[0.2], [0.2]],
        deterministic_trace={"theta_det": theta_t * 2.0},
        coords=coords,
        dims={**dims, "theta_det": ("school",)},
    )

    # format_index & coord_labels
    assert res.format_index("mu", (0,)) == "mu[0]"
    assert res.format_index("theta", (0,)) == "theta[A]"
    assert res.format_index("theta", 2) == "theta[C]"
    assert res.format_index("beta", (1, 1)) == "beta[B,slope]"
    assert res.format_index("trailing", (0, 1)) == "trailing[A,1]"
    assert res.format_index("yr", (1,)) == "yr[2021]"
    assert res.coord_labels("theta") == [((0,), "theta[A]"), ((1,), "theta[B]"), ((2,), "theta[C]")]

    # sel: single label, list of labels, multi-dim orthogonal, int coord, deterministic
    torch.testing.assert_close(res.sel("theta", school="B"), theta_t[:, :, 1])
    torch.testing.assert_close(res.sel("theta", school=["C", "A"]), theta_t[:, :, [2, 0]])
    torch.testing.assert_close(res.sel("beta", school="A", coef="slope"), beta_t[:, :, 0, 1])
    torch.testing.assert_close(res.sel("beta", school=["C", "A"], coef=["slope", "intercept"]), beta_t[:, :, [2, 0]][:, :, :, [1, 0]])
    torch.testing.assert_close(res.sel("beta", school="B", coef=["slope"]), beta_t[:, :, 1, [1]])
    torch.testing.assert_close(res.sel("yr", year=2021), yr_t[:, :, 1])
    torch.testing.assert_close(res.sel("theta_det", school="A"), theta_t[:, :, 0] * 2.0)

    # sel errors
    with pytest.raises(ValueError, match="no named dimensions"):
        res.sel("mu", school="A")
    with pytest.raises(ValueError, match="not in dims"):
        res.sel("theta", coef="slope")
    with pytest.raises(KeyError, match="not found in dimension"):
        res.sel("theta", school="Z")
    with pytest.raises(KeyError, match="not found in dimension"):
        res.sel("theta", school=["A", "Z"])

    # thin preserves coords and dims
    thinned = res.thin(2)
    assert thinned.coords == res.coords
    assert thinned.dims == res.dims
    torch.testing.assert_close(thinned.sel("theta", school="A"), theta_t[:, ::2, 0])

    # save / load round-trip
    buf = io.BytesIO()
    res.save(buf)
    buf.seek(0)
    loaded = SamplingResult.load(buf)
    assert loaded.coords == res.coords
    assert loaded.dims == res.dims
    torch.testing.assert_close(loaded.sel("theta", school="B"), theta_t[:, :, 1])
    torch.testing.assert_close(loaded.sel("yr", year=2020), yr_t[:, :, 0])

    # Backwards-compatible load of legacy v1 file without coords/dims keys
    legacy_path = tmp_path / "legacy.pt"
    torch.save(
        {
            "format_version": 1,
            "trace": {"mu": mu_t},
            "deterministic_trace": {},
            "divergences": [0, 0],
            "acceptance_probabilities": [[0.8], [0.8]],
            "step_sizes": [[0.2], [0.2]],
            "sample_stats": [],
        },
        legacy_path,
    )
    legacy = SamplingResult.load(legacy_path)
    assert legacy.coords == {}
    assert legacy.dims == {}
    assert legacy.format_index("mu", (0,)) == "mu[0]"


# ------------------------------------------ end-to-end MCMC & VI sampling
@pytest.mark.integration
def test_mcmc_and_guide_propagate_coords_and_dims():
    schools = ["A", "B", "C"]
    y_obs = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    with Model(coords={"school": schools}) as model:
        mu = RandomParameter("mu", Normal(0.0, 5.0))
        theta = RandomParameter("theta", Normal(mu, 1.0), dims="school")
        shifted = DeterministicParameter(
            "shifted",
            lambda t: t + 1.0,
            vjp_func=lambda g, t: {"theta": g},
            inputs=[theta],
            dims="school",
        )
        ObservedParameter("y", Normal(shifted, 1.0), y_obs, dims="school")

    mcmc_res = model.sample(
        20, 20, n_chains=2, progress_bar=False, check_convergence=False, seed=0, chain_method="vectorized"
    )
    assert mcmc_res.coords == {"school": ("A", "B", "C")}
    assert mcmc_res.dims["theta"] == ("school",)
    assert mcmc_res.dims["shifted"] == ("school",)
    assert mcmc_res.sel("theta", school="B").shape == (2, 20)

    prior_pred = model.prior_predictive(n_samples=5, samples_per_step=2, progress_bar=False)
    assert prior_pred.prior.coords == {"school": ("A", "B", "C")}
    assert prior_pred.prior.dims["theta"] == ("school",)

    guide = Guide(model, default_family="mean_field")
    vi_res = guide.sample(n_samples=30, n_chains=2)
    assert vi_res.coords == {"school": ("A", "B", "C")}
    assert vi_res.dims["theta"] == ("school",)
    assert vi_res.dims["shifted"] == ("school",)
    assert vi_res.sel("shifted", school="C").shape == (2, 30)


# ---------------------------------------- Evaluation & Graphics labels
def test_summary_and_graphics_use_coord_labels_and_preserve_defaults():
    rng = torch.Generator().manual_seed(42)
    mu = torch.randn(2, 40, 1, generator=rng, dtype=torch.float64)
    theta = torch.randn(2, 40, 3, generator=rng, dtype=torch.float64)
    beta = torch.randn(2, 40, 2, 2, generator=rng, dtype=torch.float64)
    det = theta * 2.0

    named = SamplingResult(
        {"mu": mu, "theta": theta, "beta": beta},
        [0, 0],
        [[0.8], [0.8]],
        [[0.2], [0.2]],
        deterministic_trace={"det": det},
        coords={"school": ["A", "B", "C"], "row": ["r0", "r1"], "col": ["c0", "c1"]},
        dims={"theta": ("school",), "beta": ("row", "col"), "det": ("school",)},
    )
    unnamed = SamplingResult(
        {"mu": mu, "theta": theta, "beta": beta},
        [0, 0],
        [[0.8], [0.8]],
        [[0.2], [0.2]],
        deterministic_trace={"det": det},
    )

    # summary()
    tbl_named = named.summary()
    assert list(tbl_named.index) == [
        "mu[0]",
        "theta[A]",
        "theta[B]",
        "theta[C]",
        "beta[r0,c0]",
        "beta[r0,c1]",
        "beta[r1,c0]",
        "beta[r1,c1]",
    ]
    tbl_det = named.summary(include_deterministic=True)
    assert ["det[A]", "det[B]", "det[C]"] == list(tbl_det.index[-3:])

    tbl_unnamed = unnamed.summary()
    assert list(tbl_unnamed.index) == [
        "mu[0]",
        "theta[0]",
        "theta[1]",
        "theta[2]",
        "beta[0,0]",
        "beta[0,1]",
        "beta[1,0]",
        "beta[1,1]",
    ]
    # Plain dict summary unchanged
    tbl_dict = summary({"theta": theta})
    assert list(tbl_dict.index) == ["theta[0]", "theta[1]", "theta[2]"]

    # plot_posterior (non-aggregate and aggregate)
    axes_post = plot_posterior(named, parameters=["theta"], method="hist", bins=8)
    assert [ax.get_title() for ax in axes_post[:, 0]] == ["theta[A]", "theta[B]", "theta[C]"]

    axes_agg = plot_posterior(named, parameters=["theta"], method="hist", bins=8, aggregate=True)
    assert axes_agg[0, 0].get_title() == "theta"
    assert [t.get_text() for t in axes_agg[0, 0].get_legend().get_texts()] == ["theta[A]", "theta[B]", "theta[C]"]

    axes_post_def = plot_posterior(unnamed, parameters=["theta"], method="hist", bins=8)
    assert [ax.get_title() for ax in axes_post_def[:, 0]] == ["theta[0]", "theta[1]", "theta[2]"]

    # plot_forest
    ax_forest = plot_forest(named, parameters=["mu", "theta"])
    assert [t.get_text() for t in ax_forest.get_yticklabels()] == ["mu", "theta[A]", "theta[B]", "theta[C]"]

    ax_forest_def = plot_forest(unnamed, parameters=["mu", "theta"])
    assert [t.get_text() for t in ax_forest_def.get_yticklabels()] == ["mu", "theta[0]", "theta[1]", "theta[2]"]

    # plot_rank
    axes_rank = plot_rank(named, parameters=["mu", "theta"], kind="ecdf_diff")
    assert [ax.get_title() for ax in axes_rank] == ["mu", "theta[A]", "theta[B]", "theta[C]"]

    axes_rank_def = plot_rank(unnamed, parameters=["mu", "theta"], kind="ecdf_diff")
    assert [ax.get_title() for ax in axes_rank_def] == ["mu", "theta[0]", "theta[1]", "theta[2]"]

    # plot_pair
    axes_pair = plot_pair(named, parameters=["theta"])
    assert [axes_pair[i, i].get_title() for i in range(3)] == ["theta[A]", "theta[B]", "theta[C]"]
    assert [axes_pair[2, j].get_xlabel() for j in range(3)] == ["theta[A]", "theta[B]", "theta[C]"]
    assert [axes_pair[i, 0].get_ylabel() for i in range(1, 3)] == ["theta[B]", "theta[C]"]

    axes_pair_def = plot_pair(unnamed, parameters=["theta"])
    assert [axes_pair_def[i, i].get_title() for i in range(3)] == ["theta[0]", "theta[1]", "theta[2]"]

    plt.close("all")
