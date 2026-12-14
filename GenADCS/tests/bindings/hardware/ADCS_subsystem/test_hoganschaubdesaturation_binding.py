"""Python binding behavior for native HoganSchaubManagement per-wheel targets."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest


def _desat_module(name: str) -> Any:
    return import_module(
        f"GenADCS.backends.{name}.hardware.ADCS_subsystem.controllers.desaturation"
    )


def test_scalar_target_stays_a_float(subsystem_backend_name: str) -> None:
    mod = _desat_module(subsystem_backend_name)
    hs = mod.HoganSchaubManagement(0.5, 0.02, 0.1)
    assert isinstance(hs.target_momentum, float)
    assert hs.target_momentum == 0.02
    assert not hs.per_wheel
    assert mod.HoganSchaubManagement(0.5).target_momentum == 0.0
    # 0-d arrays and NumPy scalars are scalars.
    assert not mod.HoganSchaubManagement(0.5, np.array(0.02)).per_wheel
    assert not mod.HoganSchaubManagement(0.5, np.float64(0.02)).per_wheel


@pytest.mark.parametrize("target", ([0.1, -0.2, 0.0], (0.1, -0.2, 0.0), np.array([0.1, -0.2, 0.0])))
def test_per_wheel_target_converts_to_ndarray(subsystem_backend_name: str, target: Any) -> None:
    mod = _desat_module(subsystem_backend_name)
    hs = mod.HoganSchaubManagement(0.5, target_momentum=target, mtq_gain=0.1)
    assert hs.per_wheel
    assert isinstance(hs.target_momentum, np.ndarray)
    assert hs.target_momentum.dtype == np.float64
    np.testing.assert_array_equal(hs.target_momentum, [0.1, -0.2, 0.0])
    vec = hs.target_vector(3)
    assert isinstance(vec, np.ndarray) and vec.shape == (3,)
    with pytest.raises(ValueError):
        hs.target_vector(4)


@pytest.mark.parametrize("bad", ([0.1, np.nan], [], [[0.1, 0.2]]))
def test_bad_targets_raise_value_error(subsystem_backend_name: str, bad: Any) -> None:
    mod = _desat_module(subsystem_backend_name)
    with pytest.raises(ValueError):
        mod.HoganSchaubManagement(0.5, target_momentum=bad)


def test_u0_accepts_scalar_or_vector(subsystem_backend_name: str) -> None:
    mod = _desat_module(subsystem_backend_name)
    h = np.array([0.3, -0.1, 0.1])
    out = mod.hogan_schaub_u0(h, 0.5, [0.1, -0.2, 0.0])
    assert isinstance(out, np.ndarray) and out.dtype == np.float64
    np.testing.assert_allclose(out, [0.1, 0.05, 0.05], rtol=0.0, atol=1e-15)
    assert np.array_equal(mod.hogan_schaub_u0(h, 0.5, 0.1), mod.hogan_schaub_u0(h, 0.5, [0.1] * 3))
    with pytest.raises(ValueError):
        mod.hogan_schaub_u0(h, 0.5, [0.1, 0.2])
