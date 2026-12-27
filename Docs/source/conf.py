import os
import sys

import matplotlib
from sphinx_gallery.sorting import ExplicitOrder

matplotlib.use("Agg")

sys.path.insert(0, os.path.abspath("../../"))

# -- Project information --
project = "Bayesian Deep Learning Library"
copyright = "2025, Aatu Selkee"
author = "Aatu Selkee"
release = "0.1.0"

# -- General configuration --
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.viewcode",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx_gallery.gen_gallery",
]

modindex_common_prefix = ["BayesianDLL."]
add_module_names = True
templates_path = ["_templates"]
exclude_patterns = []
autodoc_member_order = "bysource"

# -- Options for HTML output --
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "collapse_navigation": False,
    "sticky_navigation": True,
    "navigation_depth": 4,
}

# -- Sphinx-Gallery configuration --
sphinx_gallery_conf = {
    "examples_dirs": ["../../examples"],  # example scripts
    "gallery_dirs": ["auto_examples"],  # where the generated gallery is written
    "filename_pattern": r".*\.py$",  # execute every example
    "ignore_pattern": r".*NO_DOCS_.*\.py$",  # prefix a file with NO_DOCS_ to leave it out
    "image_scrapers": ("matplotlib",),
    "plot_gallery": True,
    "backreferences_dir": "gen_modules/backreferences",
    "doc_module": ("BayesianDLL",),
    "reference_url": {"BayesianDLL": None},
    "subsection_order": ExplicitOrder([
        "../../examples/getting_started",
        "../../examples/bayesian_regression",
        "../../examples/hierarchical_models",
        "../../examples/likelihoods",
        "../../examples/gaussian_mixture_models",
        "../../examples/gaussian_processes",
        "../../examples/time_series",
        "../../examples/bayesian_neural_networks",
        "../../examples/generative_models",
        "../../examples/sampling",
        "../../examples/variational_inference",
        "../../examples/map_laplace_and_em",
        "../../examples/evaluation",
    ]),
    "within_subsection_order": "FileNameSortKey",
    "nested_sections": False,  # keeps each section once in the sidebar
    # Number of examples run at the same time (set GALLERY_JOBS; 1 runs them one by one)
    "parallel": int(os.environ.get("GALLERY_JOBS", "1")),
}

# Re-exported top-level functions: resolve links like ``BayesianDLL.laplace``
# directly to their canonical documentation page under their subpackage.
_TOP_LEVEL_ALIASES = {
    "BayesianDLL.sample": "BayesianDLL.Samplers.sample",
    "BayesianDLL.sample_smc": "BayesianDLL.Samplers.sample_smc",
    "BayesianDLL.prior_predictive": "BayesianDLL.Samplers.prior_predictive",
    "BayesianDLL.posterior_predictive": "BayesianDLL.Samplers.posterior_predictive",
    "BayesianDLL.find_map": "BayesianDLL.Variational.find_map",
    "BayesianDLL.laplace": "BayesianDLL.Variational.laplace",
    "BayesianDLL.bbvi": "BayesianDLL.Variational.bbvi",
    "BayesianDLL.elbo": "BayesianDLL.Variational.elbo",
    "BayesianDLL.em": "BayesianDLL.Variational.em",
}


def _register_top_level_aliases(app, env):
    objects = env.domains["py"].objects
    for alias, target in _TOP_LEVEL_ALIASES.items():
        if alias not in objects and target in objects:
            objects[alias] = objects[target]._replace(aliased=True)


def setup(app):
    app.connect("env-updated", _register_top_level_aliases)
