"""The viewer uses the same IGRF-14 release as the simulation kernels."""

from importlib.resources import files
from pathlib import Path

import pytest

from GenADCS.backends.shared.viewer.asset_manager import AssetManager


def test_igrf14_accepts_bundled_coefficients_and_rejects_stale_cache(tmp_path: Path) -> None:
    manager = AssetManager(locations=[], cache_dir=tmp_path)
    cached = tmp_path / "IGRF14.shc"
    kernel = files("GenADCS.kernels.environment.magnetic_field_model.igrf14") / cached.name
    cached.write_bytes(kernel.read_bytes().replace(b"\r\n", b"\n"))
    assert manager.get("igrf14", interactive=False) == cached

    cached.write_bytes(b"wrong version")
    with pytest.raises(ValueError, match="Checksum mismatch for igrf14"):
        manager.get("igrf14", interactive=False)
    assert cached.read_bytes() == b"wrong version"
