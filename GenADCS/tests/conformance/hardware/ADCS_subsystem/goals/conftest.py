from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.helpers.math.frames.conversions import ecef_to_gcrf_matrix

from ._fmc_geometry import EPOCH_JD


@pytest.fixture(params=("python", "cpp", "rust"), ids=lambda name: name)
def goals_api(request: Any) -> ModuleType:
    try:
        return import_module(
            f"GenADCS.backends.{request.param}.hardware.ADCS_subsystem.goals"
        )
    except ImportError as exc:
        pytest.fail(f"{request.param} ADCS goals unavailable: {exc}")


@pytest.fixture(scope="session")
def earth_orientation() -> np.ndarray:
    """Earth-fixed to inertial rotation at the reference epoch (an input, read once)."""
    return np.asarray(ecef_to_gcrf_matrix(EPOCH_JD, EPOCH_JD), dtype=np.float64)
