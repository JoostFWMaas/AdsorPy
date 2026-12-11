# Copyright (c) 2025-2026 Contributors to the AdsorPy project.
# SPDX-License-Identifier: MIT
"""Sphinx config to generate documentation automatically."""
import sys
from pathlib import Path

from sphinx_pyproject import SphinxConfig

import adsorpy.types as _types

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

config = SphinxConfig(Path("../../pyproject.toml"), globalns=globals())

project = config.name
copyright = f"2025-%Y, {config.author}"
author = config.author
version = config.version
description = config.description
# release = "1.0.0"

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.duration",
    "sphinx.ext.doctest",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx_autodoc_typehints",
    "sphinx.ext.viewcode",
    "sphinx.ext.githubpages",
    "sphinx.ext.intersphinx",
    "sphinx_design",
]

intersphinx_mapping = {
    "numpy": ("https://numpy.org/doc/stable/", None),
    "python": ("https://docs.python.org/3/", None),
    "pydantic": ("https://pydantic.dev/docs/validation/latest/", None),
    "shapely": ("https://shapely.readthedocs.io/en/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "rtree": ("https://rtree.readthedocs.io/en/latest/", None),
    "pyside6": ("https://doc.qt.io/qtforpython-6/", None),
    "numpydantic": ("https://numpydantic.readthedocs.io/en/stable/", None),
}

sd_custom_directives = {
    "dropdown-syntax": {
        "inherit": "dropdown",
        "argument": "Syntax",
        "options": {
            "color": "primary",
            "icon": "code",
        },
    },
}

templates_path = ["_templates"]
# source_dir = "."

# autodoc_member_order = "bysource"


# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "scripts/*.rst"]

automodule_path = [""]
automodule_members = True
autoclass_content = "both"


autodoc_type_aliases = {
    name: f"adsorpy.types.{name}"
    for name, obj in vars(_types).items()
    if not name.startswith("_")
    and name[0].isupper()
    and getattr(obj, "__module__", None) in (None, "adsorpy.types", "typing", "numpydantic.ndarray")
}


autodoc_default_options = {
    "members": True,
    "undoc-members": True,
    "private-members": True,
    "special-members": "__init__",
    "inherited-members": False,
    "show-inheritance": True,
}

autodoc_member_order = "bysource"

suppress_warnings = [
    "config.cache",
    "sphinx_autodoc_typehints.guarded_import",
    "sphinx_autodoc_typehints.forward_reference",
]

# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = "furo"
html_title = "AdsorPy 2D lattice-based random sequential adsorption (RSA)"

# Get the path to the directory containing the Python modules to mock
module_directory = Path("../../src/adsorpy/")

# Get the path to the directory containing the Python modules to mock

# Get a list of all .py files in the directory
py_files = module_directory.glob("*.py")

# Extract the module names from the filenames
module_names = [f.stem for f in py_files]
print(module_names)

autodoc_typehints = "description"

# List of modules to mock during documentation build
autodoc_mock_imports = module_names

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
