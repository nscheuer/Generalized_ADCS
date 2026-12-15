"""The C++ extensions must read the imported package's kernels after relocation."""

import subprocess
import sys
from pathlib import Path


def test_cpp_kernel_directory_follows_imported_package(tmp_path: Path) -> None:
    """Use a new interpreter because the native modules cache paths at import."""
    package = tmp_path / "relocated package" / "GenADCS"
    package.mkdir(parents=True)
    init = package / "__init__.py"
    # Load the actual Python and extension modules from this installation,
    # but give the package a new root with no data. The constructors should
    # look there even if the compilation checkout still has valid kernels.
    source = Path(__file__).resolve().parents[3]
    init.write_text(f"__path__.append({str(source)!r})\n", encoding="utf-8")
    script = """
import os
from pathlib import Path

import GenADCS
from GenADCS.backends.cpp.environment import CHAOS8, DE421, IGRF14, WMM, StarCatalogue

root = Path(GenADCS.__file__).resolve().parent / "kernels" / "environment"
for make, filename in (
    (DE421, "ephemeris/de421/de421.bsp"),
    (IGRF14, "magnetic_field_model/igrf14/IGRF14.shc"),
    (CHAOS8, "magnetic_field_model/chaos8/CHAOS-8.7_core.shc"),
    (WMM, "magnetic_field_model/wmm/WMM2025.COF"),
    (StarCatalogue.bright_star, "star_catalogue/bsc5/bsc5_catalog.dat"),
):
    try:
        make()
    except RuntimeError as exc:
        # Native Windows paths may contain both directory separators.
        assert (root / filename).as_posix() in str(exc).replace(os.sep, "/"), exc
    else:
        raise AssertionError(f"{filename} loaded from the build tree")
"""
    subprocess.run([sys.executable, "-c", script], cwd=package.parent, check=True)
