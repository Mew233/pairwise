import os
import sys

sys.path.insert(0, os.path.abspath(".."))

project = "PAIRWISE"
copyright = "2026, Chengqi Xu"
author = "Chengqi Xu"
release = "1.1.0"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
]

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

autodoc_mock_imports = [
    "torch",
    "torch_geometric",
    "dgl",
    "dgllife",
    "rdkit",
    "shap",
    "xgboost",
    "lightgbm",
    "sklearn",
    "scipy",
    "numpy",
    "pandas",
    "networkx",
    "tqdm",
    "joblib",
    "seaborn",
    "matplotlib",
]

autodoc_member_order = "bysource"
napoleon_google_docstring = True
napoleon_numpy_docstring = True

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_theme_options = {
    "navigation_depth": 3,
    "collapse_navigation": False,
    "titles_only": False,
}
