"""Differential test: mixed estimators switched by the ADCS state machine.

QUEST, then the 7x7 EKF, then an augmented MEKF with a gyro bias block, then
a plain MEKF, in Python, C++ and Rust. The switch happens on the tick the mode
changes in all three, and the carried estimates and covariances agree.
"""

import math

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import DE421, Earth, Environment, IGRF14
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSSubsystem,
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeQUEST,
    AugmentedAttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)
from GenADCS.backends.python.propagation import CoupledRK4Propagator
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import CoupledSolver
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
JD0 = 2_461_000.5
BACKENDS = ("Python", "C", "Rust")
# Mode index -> covariance size of its estimator (QUEST, EKF, augmented, MEKF).
SIZES = (6, 7, 9, 6)


def _sun_direction(jd: float) -> np.ndarray:
    n = jd - 2451545.0
    mean_lon = math.radians((280.460 + 0.9856474 * n) % 360.0)
    mean_anom = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lon = mean_lon + math.radians(1.915) * math.sin(mean_anom) + math.radians(0.020) * math.sin(
        2.0 * mean_anom
    )
    eps = math.radians(23.439 - 3.6e-7 * n)
    v = np.array([math.cos(lon), math.cos(eps) * math.sin(lon), math.sin(eps) * math.sin(lon)])
    return v / np.linalg.norm(v)


def _attitude() -> np.ndarray:
    """Lights the +x, +y and +z coarse Sun faces, none head-on."""
    a = _sun_direction(JD0)
    b = np.array([0.5, 0.4, 0.768])
    b /= np.linalg.norm(b)
    q = np.concatenate(([1.0 + np.dot(a, b)], np.cross(a, b)))
    return q / np.linalg.norm(q)


def _sensors() -> list:
    normals = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    return [
        Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * (5e-8) ** 2, np.zeros(3)),
        *(
            CoarseSunSensor(
                np.zeros(3), IDENTITY, IDENTITY, np.array(n, float), 1.0, 10.0, 1e-3, 0.0,
                np.pi / 2.0,
            )
            for n in normals
        ),
        Gyroscope(
            np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * (1e-4) ** 2, np.zeros(3),
            estimate_bias=True,
        ),
    ]


def _state() -> State:
    radius = 6_878_137.0
    pos = radius * _sun_direction(JD0)
    axis = np.array([0.0, 0.0, 1.0])
    vel = math.sqrt(3.986004418e14 / radius) * np.cross(axis, pos) / np.linalg.norm(
        np.cross(axis, pos)
    )
    return State(
        AttitudeState(_attitude(), (0.002, -0.001, 0.0015)),
        OrbitalState.from_cartesian(tuple(pos), tuple(vel), JD0),
    )


def run_mixed(backend: str, reset_fine: bool = False) -> dict:
    """QUEST (t < 4), EKF (4-8), augmented MEKF (8-12), MEKF (12-16)."""
    modes = [
        ADCSMode(name="safe", estimator=AttitudeQUEST()),
        ADCSMode(
            name="fine",
            estimator=AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7) * 1e-2, 1e-10),
            reset_estimator=reset_fine,
        ),
        ADCSMode(
            name="bias",
            estimator=AugmentedAttitudeMEKF(
                IDENTITY, np.zeros(3), np.eye(9) * 1e-4, 1e-10, sensor_bias_psd=1e-14
            ),
        ),
        ADCSMode(
            name="nominal",
            estimator=AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-2, 1e-10),
        ),
    ]
    machine = ADCSStateMachine(
        initial="safe", modes=modes, timeline=[(4.0, "fine"), (8.0, "bias"), (12.0, "nominal")]
    )
    satellite = Satellite(
        SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []),
        ADCSSubsystem(sensors=_sensors(), state_machine=machine),
    )
    return (
        simulate(
            satellite,
            Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421()),
            DynamicsConfig(forces=[], torques=[]),
            _state(),
            CoupledSolver(CoupledRK4Propagator(1.0), tf=16.0),
            backend=backend,
            resultsformat=ResultsFormat(
                N=1,
                satellite_attitude=True,
                estimated_attitude=True,
                estimated_covariance=True,
                estimated_sensor_biases=True,
                adcs_mode=True,
            ),
            seed=3,
            onboard_inputs=OnboardInputs(orbit="ideal"),
        )
        .satellites["sat_000"]
        .fields
    )


def _error_rad(q: np.ndarray, q_true: np.ndarray) -> float:
    # The chord keeps resolution for nearly coincident unit quaternions.
    chord = min(np.linalg.norm(q - q_true), np.linalg.norm(q + q_true))
    return float(4.0 * np.arcsin(chord / 2.0))


@pytest.mark.parametrize("reset_fine", [False, True])
def test_mixed_switching_matches_across_backends(reset_fine: bool) -> None:
    results = {backend: run_mixed(backend, reset_fine) for backend in BACKENDS}
    python = results["Python"]
    modes = python["adcs_mode"][:, 0].astype(int)
    np.testing.assert_array_equal(modes, [0] * 4 + [1] * 4 + [2] * 4 + [3] * 5)
    for name, fields in results.items():
        np.testing.assert_array_equal(fields["adcs_mode"][:, 0].astype(int), modes)
        covariance = fields["estimated_covariance"]
        assert covariance.shape == (17, 81), name
        for row, mode in enumerate(modes):
            n = SIZES[mode]
            # The switch happens on the mode tick: each row holds the
            # covariance of that mode's estimator, NaN after its n^2 entries.
            assert np.all(np.isfinite(covariance[row, : n * n])), (name, row)
            assert np.all(np.isnan(covariance[row, n * n :])), (name, row)
            biases = fields["estimated_sensor_biases"][row]
            assert np.all(np.isfinite(biases) if mode == 2 else np.isnan(biases)), (name, row)
    for name in ("C", "Rust"):
        other = results[name]
        # Compare all 17 rows, including the reset tick and subsequent handoffs.
        for row, (q_b, q_py) in enumerate(zip(other["estimated_attitude"], python["estimated_attitude"])):
            assert _error_rad(q_b, q_py) < 1e-7, (name, row)
        for mode in np.unique(modes):
            selected = modes == mode
            # The carried EKF's symmetric off-diagonal entries near -1.33e-8
            # differ by up to 2.6e-14 (Windows, and Rust on macOS): about 1e-9
            # of the covariance, the rounding of the EKF transition, which is
            # still a central difference with a 1e-7 step on each backend
            # (issue #882). Keep this floor local to that mode.
            carried_ekf = mode == 1 and not reset_fine
            np.testing.assert_allclose(
                other["estimated_covariance"][selected],
                python["estimated_covariance"][selected],
                rtol=1e-6,
                atol=3e-14 if carried_ekf else 1e-14,
                err_msg=f"{name} covariance in mode {mode}, reset_fine={reset_fine}",
            )
        np.testing.assert_allclose(
            other["estimated_sensor_biases"],
            python["estimated_sensor_biases"],
            rtol=1e-6,
            atol=1e-14,
            err_msg=f"{name} sensor biases, reset_fine={reset_fine}",
        )
    # Carried, the EKF starts on QUEST's attitude; reset, on its own prior.
    first_fine = 4
    for name, fields in results.items():
        error = _error_rad(fields["estimated_attitude"][first_fine], fields["satellite_attitude"][first_fine])
        if reset_fine:
            assert error > math.radians(20.0), name
        else:
            assert error < math.radians(1.0), name


def test_mode_without_estimator_matches_across_backends() -> None:
    """MEKF, then a mode without an estimator, then the MEKF again (no subsystem estimator).

    Coming back, the MEKF starts from the held attitude with its prior
    covariance and predicts over one sensor interval; the rows of the mode
    without an estimator are NaN.
    """
    results = {}
    for backend in BACKENDS:
        machine = ADCSStateMachine(
            initial="on",
            modes=[
                ADCSMode(
                    name="on",
                    estimator=AttitudeMEKF(_attitude(), np.zeros(3), np.eye(6) * 1e-2, 1e-10),
                ),
                ADCSMode(name="off"),
            ],
            timeline=[(4.0, "off"), (7.0, "on")],
        )
        satellite = Satellite(
            SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []),
            ADCSSubsystem(sensors=_sensors(), state_machine=machine),
        )
        results[backend] = (
            simulate(
                satellite,
                Environment(planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421()),
                DynamicsConfig(forces=[], torques=[]),
                _state(),
                CoupledSolver(CoupledRK4Propagator(1.0), tf=10.0),
                backend=backend,
                resultsformat=ResultsFormat(
                    N=1, estimated_attitude=True, estimated_covariance=True
                ),
                seed=3,
                onboard_inputs=OnboardInputs(orbit="ideal"),
            )
            .satellites["sat_000"]
            .fields
        )
    python = results["Python"]
    off = np.zeros(11, dtype=bool)
    off[4:7] = True
    for name, fields in results.items():
        assert np.all(np.isnan(fields["estimated_attitude"][off])), name
        assert np.all(np.isfinite(fields["estimated_attitude"][~off])), name
        for q_b, q_py in zip(fields["estimated_attitude"][~off], python["estimated_attitude"][~off]):
            assert _error_rad(q_b, q_py) < 1e-7, name
        np.testing.assert_allclose(
            fields["estimated_covariance"][~off],
            python["estimated_covariance"][~off],
            rtol=1e-6,
            atol=1e-14,
        )
