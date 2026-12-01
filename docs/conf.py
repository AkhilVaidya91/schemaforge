"""Sphinx configuration for schemaforge."""
import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "schemaforge"
author = "Akhil Vaidya"
copyright = "2026, Akhil Vaidya"
release = "0.1.0"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinxcontrib.mermaid",
    "sphinx_copybutton",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
myst_enable_extensions = ["colon_fence", "deflist", "tasklist"]
myst_fence_as_directive = ["mermaid"]
myst_heading_anchors = 3

# heavy runtime deps are mocked so the docs build without PyTorch
autodoc_mock_imports = ["torch", "transformers", "psutil", "datasets", "huggingface_hub", "uvicorn", "matplotlib"]
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_member_order = "bysource"
autodoc_typehints = "description"

html_theme = "furo"
html_title = "schemaforge"
html_static_path = ["_static"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "requirements.txt"]
