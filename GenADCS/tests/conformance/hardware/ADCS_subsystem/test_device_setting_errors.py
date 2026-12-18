"""Setup errors name the device and the setting that is wrong."""

from types import ModuleType
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ReactionWheel,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    CoarseSunSensor,
    FineSunSensor,
    Gyroscope,
)
from GenADCS.backends.shared.validation import validate_model_satellite

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)


def _devices() -> dict[str, list[Any]]:
    """Two of each device, so that the errors must give the right index."""
    return {
        "reaction_wheels": [
            ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-3, 0.1, 1.0) for _ in range(2)
        ],
        "sensors": [
            Gyroscope(ZERO, IDENTITY, IDENTITY, 1.0, np.eye(3), ZERO),
            FineSunSensor(ZERO, IDENTITY, IDENTITY, np.eye(2), np.zeros(2), np.full(2, 1.0)),
            CoarseSunSensor(
                ZERO, IDENTITY, IDENTITY, np.array([0.0, 0.0, 1.0]), 1.0, 2.0, 1e-4, 0.0, 1.0
            ),
            AutonomousStarTracker(ZERO, IDENTITY, IDENTITY, np.inf, np.eye(3), ZERO, np.pi),
        ],
    }


def _satellite(devices: dict[str, list[Any]]) -> Satellite:
    return Satellite(
        SatelliteGeometry(4.0, np.diag((0.1, 0.1, 0.12)), panels=[]),
        adcs=ADCSSubsystem(reaction_wheels=devices["reaction_wheels"], sensors=devices["sensors"]),
    )


CASES = (
    (
        "reaction_wheels",
        1,
        "position",
        (0.0, 1.0),
        r"ReactionWheel\[1\]\.position must be a finite 3-vector",
    ),
    (
        "reaction_wheels",
        0,
        "position",
        (0.0, np.nan, 0.0),
        r"ReactionWheel\[0\]\.position must be a finite",
    ),
    (
        "reaction_wheels",
        1,
        "max_torque",
        -1.0,
        r"ReactionWheel\[1\]\.max_torque must be finite and positive",
    ),
    (
        "sensors",
        0,
        "orientation",
        np.zeros(4),
        r"Gyroscope\[0\]\.orientation must be a nonzero finite 4-vector",
    ),
    (
        "sensors",
        0,
        "saturation_value",
        -1.0,
        r"Gyroscope\[0\]\.saturation_value must be finite and positive",
    ),
    (
        "sensors",
        1,
        "fov_half_angles",
        np.array([1.0, 2.0]),
        r"FineSunSensor\[1\]\.fov_half_angles must be in",
    ),
    (
        "sensors",
        2,
        "fov_half_angle",
        np.nan,
        r"CoarseSunSensor\[2\]\.fov_half_angle must be in \(0, pi/2\]",
    ),
    (
        "sensors",
        3,
        "fov_half_angle",
        4.0,
        r"AutonomousStarTracker\[3\]\.fov_half_angle must be in \(0, pi\]",
    ),
    (
        "sensors",
        0,
        "noise",
        np.diag((1.0, np.nan, 1.0)),
        r"Gyroscope\[0\]\.noise must be a finite 3x3 covariance",
    ),
    (
        "sensors",
        1,
        "noise",
        np.eye(3),
        r"FineSunSensor\[1\]\.noise must be a finite 2x2 covariance",
    ),
    (
        "sensors",
        2,
        "noise_variance",
        -1e-4,
        r"CoarseSunSensor\[2\]\.noise_variance must be finite and positive",
    ),
)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize(("group", "index", "field", "value", "message"), CASES)
def test_simulate_names_the_edited_setting(
    backend: str, group: str, index: int, field: str, value: Any, message: str
) -> None:
    devices = _devices()
    setattr(devices[group][index], field, value)
    environment = Environment(planetary_body=Earth())
    state = State(
        AttitudeState(IDENTITY, ZERO),
        OrbitalState.from_cartesian((6.9e6, 0.0, 0.0), (0.0, 7.6e3, 0.0), 2_461_000.5),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=1.0, progress=False)
    with pytest.raises(ValueError, match=f"^{message}"):
        simulate(
            _satellite(devices),
            environment,
            DynamicsConfig(forces=[], torques=[]),
            state,
            solver,
            backend=backend,
        )


@pytest.mark.parametrize(("group", "index", "field", "value", "message"), CASES)
def test_model_satellite_errors_name_the_setting(
    group: str, index: int, field: str, value: Any, message: str
) -> None:
    devices = _devices()
    truth = _satellite(devices)
    edited = _devices()
    validate_model_satellite(truth, _satellite(edited))
    setattr(edited[group][index], field, value)
    with pytest.raises(ValueError, match=f"^{message}"):
        validate_model_satellite(truth, _satellite(edited))


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("normal", ZERO),
        ("sensitivity", 0.0),
        ("saturation_value", 0.0),
        ("noise_variance", 0.0),
        ("fov_half_angle", 2.0),
    ),
)
def test_coarse_sun_sensor_constructor_names_the_setting(
    adcs_api: ModuleType, field: str, value: Any
) -> None:
    settings: dict[str, Any] = {
        "position": ZERO,
        "orientation": IDENTITY,
        "misalignment": IDENTITY,
        "normal": np.array([0.0, 0.0, 1.0]),
        "sensitivity": 1.0,
        "saturation_value": 2.0,
        "noise_variance": 1e-4,
        "bias": 0.0,
        "fov_half_angle": 1.0,
    }
    settings[field] = value
    with pytest.raises(ValueError, match=f"^{field} must be"):
        adcs_api.sensors.CoarseSunSensor(**settings)
