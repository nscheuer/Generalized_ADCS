"""Differential tests comparing Python, C++, and Rust QUEST/TRIAD and mode switching."""

import math
from typing import Any, cast

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import DE421, Earth, Environment, IGRF14
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSSubsystem,
    AttitudeMEKF,
    AttitudeQUEST,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor,
    Gyroscope,
    Magnetometer,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.propagation import CoupledRK4Propagator
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import CoupledSolver
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State
from GenADCS.backends.shared.simulationresult import SatelliteResult

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
JD0 = 2_461_000.5


def _error_rad(q: np.ndarray, q_true: np.ndarray) -> float:
    return float(2.0 * np.arccos(min(1.0, abs(float(np.dot(q, q_true))))))


def _sun_direction(jd: float) -> np.ndarray:
    n = jd - 2451545.0
    mean_lon = math.radians((280.460 + 0.9856474 * n) % 360.0)
    mean_anom = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lon = (
        mean_lon
        + math.radians(1.915) * math.sin(mean_anom)
        + math.radians(0.020) * math.sin(2.0 * mean_anom)
    )
    eps = math.radians(23.439 - 3.6e-7 * n)
    v = np.array(
        [math.cos(lon), math.cos(eps) * math.sin(lon), math.sin(eps) * math.sin(lon)]
    )
    return v / np.linalg.norm(v)


def _sun_aligned_attitude(jd: float) -> np.ndarray:
    a = _sun_direction(jd)
    b = np.array([0.0, 0.0, 1.0])
    q = np.concatenate(([1.0 + np.dot(a, b)], np.cross(a, b)))
    return q / np.linalg.norm(q)


def _sensors(sun_limit: float) -> list[Sensor]:
    return cast(
        list[Sensor],
        [
            Magnetometer(
                np.zeros(3),
                IDENTITY,
                IDENTITY,
                1.0,
                np.eye(3) * (5e-8) ** 2,
                np.zeros(3),
            ),
            CoarseSunSensor(
                np.zeros(3),
                IDENTITY,
                IDENTITY,
                np.array([0.0, 0.0, 1.0]),
                1.0,
                sun_limit,
                1e-6,
                0.0,
                np.pi / 2.0,
            ),
            Gyroscope(
                np.zeros(3),
                IDENTITY,
                IDENTITY,
                1.0,
                np.eye(3) * (1e-4) ** 2,
                np.zeros(3),
            ),
        ],
    )


def _sunlit_state(q: np.ndarray) -> State:
    sun = _sun_direction(JD0)
    radius = 6_878_137.0
    speed = math.sqrt(3.986004418e14 / radius)
    pos = radius * sun
    axis = np.array([0.0, 0.0, 1.0])
    vel = speed * np.cross(axis, pos) / np.linalg.norm(np.cross(axis, pos))
    return State(
        AttitudeState(q, (0.0, 0.0, 0.0)),
        OrbitalState.from_cartesian(tuple(pos), tuple(vel), JD0),
    )


def test_quest_and_triad_resolve_match_across_backends(
    adcs_backends: dict[str, Any],
) -> None:
    rng = np.random.default_rng(42)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    q_true = np.concatenate(([np.cos(0.6)], np.sin(0.6) * axis))
    A = quaternion_to_dcm(q_true)
    refs = rng.normal(size=(4, 3))
    bodies = (A @ refs.T).T
    weights = np.array([1.0, 2.5, 0.7, 1.3])

    q_quest = {
        name: api.AttitudeQUEST(weights=weights).resolve(bodies, refs)
        for name, api in adcs_backends.items()
    }
    q_triad = {
        name: api.AttitudeTRIAD().resolve(bodies[0], bodies[1], refs[0], refs[1])
        for name, api in adcs_backends.items()
    }
    for name in ("cpp", "rust"):
        assert _error_rad(q_quest[name], q_quest["python"]) < 1e-11
        assert _error_rad(q_triad[name], q_triad["python"]) < 1e-11


# The aligned face produces a unit signal. Leave headroom for noise when
# testing a valid handoff, and force clipping for the missing-solution case.
@pytest.mark.parametrize(
    ("reset_estimator", "sun_limit"),
    [(False, 2.0), (True, 2.0), (False, 0.5)],
    ids=["carry", "reset", "clipped"],
)
def test_simulate_quest_to_mekf_switching_matches_across_backends(
    reset_estimator: bool,
    sun_limit: float,
) -> None:
    q_init = _sun_aligned_attitude(JD0)
    results: dict[str, SatelliteResult] = {}
    for backend in ("Python", "C", "Rust"):
        sm = ADCSStateMachine(
            initial="safe",
            modes=[
                ADCSMode(name="safe", estimator=AttitudeQUEST()),
                ADCSMode(
                    name="nominal",
                    estimator=AttitudeMEKF(
                        IDENTITY, np.zeros(3), np.eye(6) * 1e-12, 1e-12
                    ),
                    reset_estimator=reset_estimator,
                ),
            ],
            timeline=[(10.0, "nominal")],
        )
        sat = Satellite(
            SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []),
            ADCSSubsystem(sensors=_sensors(sun_limit), state_machine=sm),
        )
        results[backend] = simulate(
            sat,
            Environment(
                planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421()
            ),
            DynamicsConfig(forces=[], torques=[]),
            _sunlit_state(q_init),
            CoupledSolver(CoupledRK4Propagator(1.0), tf=20.0),
            backend=backend,
            resultsformat=ResultsFormat(
                N=1,
                satellite_attitude=True,
                estimated_attitude=True,
                estimated_covariance=True,
                adcs_mode=True,
            ),
            seed=3,
            onboard_inputs=OnboardInputs(orbit="ideal"),
        ).satellites["sat_000"]

    # All three backends step the OBC/ADCS state machine, switch the estimator,
    # and run the estimator update in the same per-tick order, so the mode
    # switch and the warm-start handoff line up row for row.
    c_sat, r_sat, py_sat = results["C"], results["Rust"], results["Python"]
    for q_c, q_r in zip(
        c_sat.fields["estimated_attitude"], r_sat.fields["estimated_attitude"]
    ):
        assert _error_rad(q_c, q_r) < 1e-7
    np.testing.assert_allclose(
        c_sat.fields["estimated_covariance"],
        r_sat.fields["estimated_covariance"],
        atol=1e-12,
        rtol=1e-9,
    )

    # Python tracks C++ and Rust across the whole timeline, before and after
    # the switch, in both attitude and covariance.
    for q_b, q_py in zip(
        c_sat.fields["estimated_attitude"],
        py_sat.fields["estimated_attitude"],
    ):
        assert _error_rad(q_b, q_py) < 1e-7
    np.testing.assert_allclose(
        c_sat.fields["estimated_covariance"],
        py_sat.fields["estimated_covariance"],
        atol=1e-12,
        rtol=1e-9,
    )

    # The MEKF can inherit a solution only if QUEST had a second direction
    # on the last tick before handoff. A clipped lone face gives only a bound.
    for name, sat in results.items():
        np.testing.assert_array_equal(sat.fields["adcs_mode"][:, 0], [0] * 10 + [1] * 11)
        last_quest = sat.fields["estimated_covariance"][9].reshape(6, 6)[:3, :3]
        if sun_limit < 1.0:
            assert np.isnan(last_quest).all(), name
        else:
            assert np.isfinite(last_quest).all(), name
        q_after = sat.fields["estimated_attitude"][10:]
        q_true_after = sat.fields["satellite_attitude"][10:]
        errs = [_error_rad(qe, qt) for qe, qt in zip(q_after, q_true_after)]
        if reset_estimator or sun_limit < 1.0:
            assert all(e > np.radians(20.0) for e in errs), name
        else:
            assert all(e < np.radians(2.0) for e in errs), name
