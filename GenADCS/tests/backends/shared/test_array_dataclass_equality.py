"""Dataclass equality must return a bool for array fields.

Python 3.13+ dataclasses compare fields one by one, so the generated
``__eq__`` returns an ndarray (or raises on its truth value) for
multi-element array fields. These types compare with ``np.array_equal``
instead, like the Python ``SatelliteGeometry``.
"""

import numpy as np

from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.desaturation.hoganschaubdesaturation import (
    HoganSchaubManagement,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.base import (
    OrbitEstimate,
)
from GenADCS.backends.python.hardware.satellite_geometry import SatelliteGeometry
from GenADCS.backends.python.state import (
    AttitudeState,
    InternalState,
    OrbitalState,
    State,
)
from GenADCS.backends.shared.montecarlo_model import SatelliteWithDipole
from GenADCS.backends.shared.session import Telemetry
from GenADCS.backends.shared.simulationresult.simulationresult import SatelliteResult
from GenADCS.backends.shared.viewer.fov import SensorFOV

Q = np.array([1.0, 0.0, 0.0, 0.0])
RATES = np.array([0.01, -0.02, 0.03])
POSITION = np.array([7.0e6, 0.0, 0.0])
VELOCITY = np.array([0.0, 7_500.0, 0.0])


def _state() -> State:
    return State(
        AttitudeState(Q.copy(), RATES.copy()),
        OrbitalState.from_cartesian(POSITION.copy(), VELOCITY.copy(), 2461000.5),
        InternalState(np.array([0.01, -0.02])),
    )


def test_state_equality_returns_bool() -> None:
    assert _state() == _state()
    assert type(_state() == _state()) is bool
    other = _state()
    other.attitude.rates = np.zeros(3)
    assert _state() != other
    assert _state() != "not a state"


def test_orbital_state_without_cartesian_vectors() -> None:
    first = OrbitalState(None, None, 2461000.5)
    assert first == OrbitalState(None, None, 2461000.5)
    assert first != OrbitalState(None, None, 2461000.6)


def test_orbit_estimate_equality() -> None:
    first = OrbitEstimate(
        POSITION.copy(), VELOCITY.copy(), np.eye(6) * 1e-4, 2461000.5, True, False
    )
    assert first == OrbitEstimate(
        POSITION.copy(), VELOCITY.copy(), np.eye(6) * 1e-4, 2461000.5, True, False
    )
    assert first != OrbitEstimate(
        POSITION.copy(), VELOCITY.copy(), np.eye(6) * 2e-4, 2461000.5, True, False
    )


def test_telemetry_and_sensor_fov_equality() -> None:
    telemetry = Telemetry(
        1.0, "idle", Q.copy(), RATES.copy(), POSITION.copy(), VELOCITY.copy(), np.array([0.1])
    )
    assert telemetry == Telemetry(
        1.0, "idle", Q.copy(), RATES.copy(), POSITION.copy(), VELOCITY.copy(), np.array([0.1])
    )
    assert telemetry != Telemetry(
        2.0, "idle", Q.copy(), RATES.copy(), POSITION.copy(), VELOCITY.copy(), np.array([0.1])
    )
    fov = SensorFOV(np.array([0.0, 0.0, 1.0]), 0.5)
    assert fov == SensorFOV(np.array([0.0, 0.0, 1.0]), 0.5)
    assert fov != SensorFOV(np.array([1.0, 0.0, 0.0]), 0.5)


def test_satellite_result_equality() -> None:
    def make() -> SatelliteResult:
        return SatelliteResult(
            np.array([0.0, 1.0]),
            {"satellite_rate": np.zeros((2, 3))},
            {"geometry": {"mass": 1.0, "inertia": np.eye(3)}},
            estimated_bias_sensors=[{"sensor": 0, "kind": "Gyroscope", "axis": "x"}],
        )

    assert make() == make()
    assert type(make() == make()) is bool
    changed = make()
    changed.fields["satellite_rate"][0, 0] = 1.0
    assert make() != changed
    changed_cfg = make()
    changed_cfg.satellite_config["geometry"]["inertia"][0, 0] = 2.0
    assert make() != changed_cfg


def test_hogan_schaub_management_equality() -> None:
    first = HoganSchaubManagement(0.5, np.array([0.1, 0.2, 0.3]), 0.1)
    assert first == HoganSchaubManagement(0.5, np.array([0.1, 0.2, 0.3]), 0.1)
    assert type(first == HoganSchaubManagement(0.5, np.array([0.1, 0.2, 0.3]), 0.1)) is bool
    assert first != HoganSchaubManagement(0.5, np.array([0.1, 0.2, 0.4]), 0.1)
    assert HoganSchaubManagement(0.5, 0.0) == HoganSchaubManagement(0.5, 0.0)


def test_satellite_with_dipole_equality() -> None:
    design = object()
    assert SatelliteWithDipole(design, np.array([0.1, 0.2, 0.3])) == SatelliteWithDipole(
        design, np.array([0.1, 0.2, 0.3])
    )
    assert SatelliteWithDipole(design, np.array([0.1, 0.2, 0.3])) != SatelliteWithDipole(
        design, np.array([0.1, 0.2, 0.4])
    )


def test_geometry_distinct_arrays() -> None:
    assert SatelliteGeometry(1.0, np.eye(3)) == SatelliteGeometry(1.0, np.eye(3))
    assert SatelliteGeometry(1.0, np.eye(3)) != SatelliteGeometry(1.0, 2.0 * np.eye(3))
