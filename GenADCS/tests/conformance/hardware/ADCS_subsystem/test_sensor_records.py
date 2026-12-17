"""Sensor setup records, and the readings they produce for every source and backend."""

from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    Gyroscope,
    OrbitalState,
    RandomWalkBias,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import sensors as python_sensors
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    SENSOR_NAMES,
    WIDTHS,
)
from GenADCS.backends.shared.sensor_records import (
    SPECS,
    STAR_TRACKER,
    BiasModel,
    lower_sensor,
    lower_sensors,
)

BACKENDS = ("python", "cpp", "rust")
IDENTITY = (1.0, 0.0, 0.0, 0.0)
P = (1.0, 2.0, 3.0)
RATE = np.array([0.02, -0.01, 0.03])


def _array(*values: float) -> np.ndarray:
    return np.array(values, dtype=np.float64)


def _sensors(api: ModuleType) -> list[Any]:
    """One of each sensor, in kind order. Each noise level is different."""
    mount = (_array(*P), _array(*IDENTITY), _array(*IDENTITY))
    gyro_bias = _array(0.01, -0.02, 0.03)
    return [
        api.Gyroscope(*mount, 5.0, np.eye(3) * 1e-6, gyro_bias, estimate_bias=True),
        api.Magnetometer(*mount, 1e-3, np.eye(3) * 4e-18, _array(1e-9, 2e-9, 3e-9)),
        api.AutonomousStarTracker(
            *mount, np.pi, np.eye(3) * 1e-8, np.zeros(3), 0.1, earth_limb_margin=0.2
        ),
        api.CoarseSunSensor(
            *mount, _array(0.0, 0.0, 2.0), 3.0, 4.0, 2.5e-5, 0.125, 1.5, albedo=0.25
        ),
        api.FineSunSensor(*mount, np.eye(2) * 9e-8, _array(1e-3, 2e-3), _array(1.0, 1.25)),
        api.FineEarthSensor(*mount, np.eye(2) * 16e-8, _array(3e-3, 4e-3), _array(1.5, 1.25)),
        api.GNSS(np.diag([4.0, 4.0, 4.0, 0.01, 0.01, 0.01]), _array(1, 2, 3, 0.1, 0.2, 0.3)),
        api.Accelerometer(*mount, 6.0, np.eye(3) * 1e-4, np.zeros(3)),
    ]


def _run(sensors: list[Any], backend: str) -> Any:
    state = State(
        AttitudeState(_array(*IDENTITY), RATE.copy()),
        OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
    )
    satellite = Satellite(SatelliteGeometry(4.0, np.eye(3)), adcs=ADCSSubsystem(sensors=sensors))
    readings = {f"{name}_reading": True for name in SENSOR_NAMES}
    return (
        import_module(f"GenADCS.backends.{backend}.simulate")
        .simulate(
            satellite,
            Environment(magnetic_field=IGRF14(), ephemeris=DE421()),
            DynamicsConfig(),
            state,
            CoupledSolver(CoupledRK4Propagator(0.5), tf=2.0, progress=False),
            resultsformat=ResultsFormat(N=1, **readings),
            seed=11,
        )
        .satellites["sat_000"]
    )


def test_kinds_match_the_sampling_tables() -> None:
    assert [spec.name.lower() for spec in SPECS.values()] == [
        name.replace("_", "") for name in SENSOR_NAMES
    ]
    # A tracker reports a quaternion with three independent error components.
    widths = [4 if kind == STAR_TRACKER else spec.error_width for kind, spec in SPECS.items()]
    assert tuple(widths) == WIDTHS


def test_records_hold_the_constructor_values(adcs_api: ModuleType) -> None:
    api = import_module(f"{adcs_api.__name__}.sensors")
    records: list[Any] = lower_sensors(_sensors(api))
    assert [record.kind for record in records] == list(SPECS)
    gyro, _, tracker, coarse, fine, earth, gnss, _ = records
    assert gyro.position == P
    assert gyro.orientation == IDENTITY
    assert gyro.saturation_value == 5.0
    assert gyro.estimate_bias
    assert gyro.bias == gyro.bias_model.bias == (0.01, -0.02, 0.03)
    assert gyro.bias_model.is_constant
    np.testing.assert_allclose(gyro.noise_cholesky, np.eye(3) * 1e-3, rtol=1e-15)
    assert (tracker.fov_half_angle, tracker.earth_limb_margin) == (0.1, 0.2)
    assert (tracker.min_stars, tracker.use_environment_catalogue) == (0, False)
    assert tracker.star_catalogue is None
    assert coarse.normal == (0.0, 0.0, 1.0)
    assert (coarse.sensitivity, coarse.saturation_value, coarse.fov_half_angle) == (3.0, 4.0, 1.5)
    assert coarse.bias == (0.125,)
    assert (coarse.albedo, coarse.earth_radius) == (0.25, 6378137.0)
    np.testing.assert_allclose((coarse.noise_variance, coarse.noise_std), (2.5e-5, 5e-3))
    assert fine.fov_half_angles == (1.0, 1.25)
    np.testing.assert_allclose(fine.noise_cholesky, np.eye(2) * 3e-4, rtol=1e-15)
    np.testing.assert_allclose(earth.noise_cholesky, np.eye(2) * 4e-4, rtol=1e-15)
    assert gnss.bias == (1.0, 2.0, 3.0, 0.1, 0.2, 0.3)
    assert all(record.enabled for record in records)


@pytest.mark.parametrize("backend", BACKENDS)
def test_readings_do_not_depend_on_which_backend_built_the_sensor(
    adcs_api: ModuleType, backend: str
) -> None:
    api = import_module(f"{adcs_api.__name__}.sensors")
    run = _run(_sensors(api), backend)
    expected = _run(_sensors(python_sensors), backend)
    for name in SENSOR_NAMES:
        np.testing.assert_allclose(
            getattr(run, f"{name}_reading"),
            getattr(expected, f"{name}_reading"),
            rtol=1e-12,
            atol=1e-15,
            err_msg=name,
        )
    # Independent of any sensor code: a sphere keeps its rate, and the mean of
    # five readings with a 1e-3 rad/s sigma lies within 5 sigma of rate + bias.
    mean = np.mean(run.gyroscope_reading, axis=0)
    np.testing.assert_allclose(mean, RATE + [0.01, -0.02, 0.03], atol=5 * 1e-3 / np.sqrt(5))


def test_record_copies_the_current_bias_and_its_model() -> None:
    walk = RandomWalkBias(1e-3, 0.5)
    gyro: Any = Gyroscope(
        _array(*P), _array(*IDENTITY), _array(*IDENTITY), 5.0, np.eye(3) * 1e-6, walk
    )
    gyro.bias = _array(0.1, 0.2, 0.3)
    record: Any = lower_sensor(gyro, 0)
    gyro.bias[:] = 9.0
    gyro.enabled = False
    assert record.enabled
    assert record.bias_model == BiasModel(
        bias=(0.1, 0.2, 0.3),
        std_bias=(1e-3,) * 3,
        bounds=((-np.inf,) * 3, (np.inf,) * 3),
        drift_rate=(0.0,) * 3,
        scale_factor_error=(0.0,) * 3,
    )
    assert not record.bias_model.is_constant


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ("Gyroscope", "CustomGyroscope"))
def test_sensor_subclass_is_rejected(backend: str, name: str) -> None:
    subclass = type(name, (Gyroscope,), {})
    sensors = _sensors(python_sensors)[:1]
    sensors.append(
        subclass(_array(*P), _array(*IDENTITY), _array(*IDENTITY), 5.0, np.eye(3), np.zeros(3))
    )
    with pytest.raises(NotImplementedError, match=rf"Sensor\[1\] '{name}'.*built-in"):
        _run(sensors, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "index, field",
    ((0, "bias_model"), (0, "noise_cholesky"), (2, "min_stars"), (3, "_earth_radius")),
)
def test_missing_field_is_an_error_not_a_default(backend: str, index: int, field: str) -> None:
    sensors = _sensors(python_sensors)
    delattr(sensors[index], field)
    with pytest.raises(ValueError, match=f"missing required field {field.lstrip('_')}"):
        _run(sensors, backend)


@pytest.mark.parametrize(
    "field, value", (("bias", np.zeros(2)), ("noise_cholesky", np.eye(2)), ("orientation", P))
)
def test_wrong_shape_names_the_sensor_and_field(field: str, value: Any) -> None:
    sensors = _sensors(python_sensors)
    setattr(sensors[1], field, value)
    with pytest.raises(ValueError, match=rf"Magnetometer\[1\]\.{field} must be"):
        lower_sensors(sensors)
