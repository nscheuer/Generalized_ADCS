"""Shared pytest configuration."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Python 3.8+ on Windows ignores PATH when loading extension-module DLLs.
# When h5py is built from the sdist against HDF5_DIR (no cp315 wheel yet),
# register HDF5_DIR/bin so ``import h5py`` can locate hdf5.dll.
if sys.platform == "win32":
    hdf5_dir = os.environ.get("HDF5_DIR")
    if hdf5_dir:
        bin_dir = Path(hdf5_dir) / "bin"
        if bin_dir.is_dir():
            os.add_dll_directory(str(bin_dir))
