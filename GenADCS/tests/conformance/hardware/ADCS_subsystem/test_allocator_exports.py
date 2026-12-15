"""The hardware packages re-export each backend's ADCS allocators."""

from importlib import import_module
from types import ModuleType

import pytest


@pytest.mark.parametrize("name", ("LPAllocator", "QPAllocator"))
def test_hardware_exports_allocator(adcs_api: ModuleType, name: str) -> None:
    hardware = import_module(adcs_api.__name__.rsplit(".", 1)[0])
    assert getattr(hardware, name) is getattr(adcs_api, name)
    if hasattr(hardware, "__all__"):
        assert name in hardware.__all__
