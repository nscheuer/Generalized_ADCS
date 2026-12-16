"""Visualization asset pipeline: raw public datasets -> viewer-ready cube maps and tables.

From the repository root, install Pillow with
``python -m pip install -e ".[viewer]"``. For usage, run
``python -m GenADCS.backends.shared.viewer.assets --help``.
"""

from .fetch import cache_dir, fetch, load_sources
from .products import (
           PRODUCTS,
           build,
           current_products,
           verify_processed,
           write_attribution,
)

__all__ = ["PRODUCTS", "build", "cache_dir", "current_products", "fetch", "load_sources",
           "verify_processed", "write_attribution"]
