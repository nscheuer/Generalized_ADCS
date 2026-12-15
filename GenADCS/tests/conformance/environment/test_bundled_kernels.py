"""Detect unintended changes to the simulator data in a source checkout.

The SHA-256 values record the repository bytes at fe05cfb2c. They do not
authenticate an upstream download. For an intentional refresh, verify the
source and version recorded in NOTICE before updating the corresponding pin.
"""

from hashlib import sha256
from pathlib import Path

import pytest

KERNELS = Path(__file__).resolve().parents[3] / "kernels" / "environment"
SHA256 = {
    "ephemeris/de421/de421.bsp": "a20a7139da04cbc462454634918e9a9ca69127044e2cc9d4f9c16e238d2deedc",
    "magnetic_field_model/chaos8/CHAOS-8.7_core.shc": "69d78c0258d6d717dcadc005a3c7020d6692711e72ca9346c22ad1089d9b6c29",
    "magnetic_field_model/chaos8/CHAOS-8.7_static.shc": "79ecd3ff5d03d795af6c35949fefa73f6a0bbccdfeaca14b55e9255a2afe04d0",
    "magnetic_field_model/igrf14/IGRF14.shc": "717f6dce821a8f2bfcc6a77f79cc227ba91f61aeb458d5433e8c72450d48f8e0",
    "magnetic_field_model/wmm/WMM2025.COF": "06791cd95faba7bdf4a709808f2715a53fe689b29c23b9886bc2196fa9b3eb13",
    "star_catalogue/bsc5/bsc5_catalog.dat": "69797549cc1605aad7ff94e9325e29a1661f2a253917faaa056d9bf20b809afd",
}


def test_bundled_kernel_inventory() -> None:
    """Every kernel in a format listed in the package data has a pin."""
    files = {
        path.relative_to(KERNELS).as_posix()
        for path in KERNELS.rglob("*")
        if path.is_file() and path.suffix.lower() in {".bsp", ".shc", ".cof", ".dat"}
    }
    assert files == set(SHA256)


@pytest.mark.parametrize("name", SHA256)
def test_bundled_kernel_content(name: str) -> None:
    """Check the same bytes that the loaders read or embed."""
    digest = sha256()
    with (KERNELS / name).open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    assert digest.hexdigest() == SHA256[name]
