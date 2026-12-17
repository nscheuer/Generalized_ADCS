"""Public model and measurement inputs must be usable on all backends."""

from importlib import import_module

import numpy as np
import pytest

BACKENDS = ("python", "cpp", "rust")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("model", ("WMM", "IGRF14", "CHAOS8"))
def test_nonfinite_direct_magnetic_inputs(backend: str, model: str) -> None:
    api = import_module(f"GenADCS.backends.{backend}.environment")
    instance = getattr(api, model)()
    jd = 2460857.5
    for evaluate in (instance.field, instance.field_inertial_tesla):
        assert np.isfinite(evaluate(np.array([7000000.0, 0.0, 0.0]), jd)).all()
        for bad in (np.nan, np.inf, -np.inf):
            with pytest.raises(ValueError):
                evaluate(np.array([bad, 0.0, 0.0]), jd)
            with pytest.raises(ValueError):
                evaluate(np.array([7000000.0, 0.0, 0.0]), bad)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("frames", "args"),
    [
        ("gcrf_to_ecef", (2451545.0, 2451545.0, 0.0, 0.0)),
        ("ecef_to_gcrf", (2451545.0, 2451545.0, 0.0, 0.0)),
        ("teme_to_gcrf", (2451545.0,)),
        ("gcrf_to_teme", (2451545.0,)),
        ("ecef_to_teme", (2451545.0, 0.0, 0.0)),
        ("teme_to_ecef", (2451545.0, 0.0, 0.0)),
    ],
)
def test_nonfinite_frame_matrix_arguments(
    backend: str, frames: str, args: tuple[float, ...]
) -> None:
    api = import_module(f"GenADCS.backends.{backend}.helpers.math.frames")
    rotation = getattr(api, frames + "_matrix")
    assert np.isfinite(rotation(*args)).all()
    for index in range(len(args)):
        for value in (np.nan, np.inf):
            invalid = list(args)
            invalid[index] = value
            with pytest.raises(ValueError):
                rotation(*invalid)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ("Gyroscope", "Magnetometer", "Accelerometer"))
def test_vector_sensor_requires_valid_mounts_and_finite_noise(
    backend: str, kind: str
) -> None:
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.sensors")
    sensor = getattr(api, kind)
    args = [
        np.zeros(3),
        2.0 * IDENTITY,
        IDENTITY,
        np.inf,
        np.eye(3) * 1e-12,
        np.zeros(3),
    ]
    np.testing.assert_array_equal(sensor(*args).orientation, IDENTITY)
    for index in (1, 2):
        for bad in (np.zeros(4), np.full(4, np.nan), np.full(4, np.inf)):
            invalid = args.copy()
            invalid[index] = bad
            with pytest.raises(ValueError):
                sensor(*invalid)
    invalid = args.copy()
    invalid[4] = np.eye(3)
    invalid[4][0, 2] = np.nan
    with pytest.raises(ValueError):
        sensor(*invalid)


@pytest.mark.parametrize("backend", BACKENDS)
def test_magnetorquer_requires_a_three_element_axis(backend: str) -> None:
    api = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem")
    for bad in ([], [1, 2], [[0, 0, 1]], [0, 0, 1, 0]):
        with pytest.raises(ValueError, match="orientation"):
            api.Magnetorquer(np.zeros(3), bad, 0.5)
