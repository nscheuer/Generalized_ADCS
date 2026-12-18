"""``ADCSSubsystem(controller=...)`` with no ADCS state machine runs on every backend.

Python, C++ and Rust run coupled RK4. Rust also runs split and coupled DOP853,
which build their control loop the same way. Each run is checked against the
same expectations, derived here rather than taken from another backend:

- B-dot law: ``m_k = -k (B_k - B_{k-1}) / dt`` on that backend's recorded
  magnetometer readings. The first tick only stores ``B``, so ``m_0 = 0``.
- With no disturbance torques, B-dot only removes rotational kinetic energy
  ``T = w^T J w / 2``. For the continuous law,
  ``dT/dt = w . (m x B) = -k |w x B|^2 <= 0``. The sampled law used here (a
  one-tick difference that also sees the field change along the orbit) only
  approximates this, but closely enough that ``T`` still falls at every row.
  The rate norm alone is not monotonic for this inertia, so the check uses
  ``T``.
"""

import numpy as np
import pytest

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    KeplerianOrbitalPropagator,
    Magnetorquer,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, BDot
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

GAIN = 3.0e4
DT = 0.5
TF = 60.0
MAX_DIPOLE = 0.3
INERTIA = np.diag((0.08, 0.06, 0.03))
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _solver(path: str, tf: float = TF):
    if path == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(dt=DT)),
            tf=tf,
            progress=False,
        )
    propagator = {
        "coupled_rk4": CoupledRK4Propagator,
        "coupled_dop853": CoupledDOP853Propagator,
    }[path]
    return CoupledSolver(propagator(dt=DT), tf=tf, progress=False)


@pytest.mark.parametrize(
    ("backend", "path"),
    (
        ("Python", "coupled_rk4"),
        ("C", "coupled_rk4"),
        ("Rust", "coupled_rk4"),
        ("Rust", "split"),
        ("Rust", "coupled_dop853"),
    ),
)
def test_controller_without_state_machine_detumbles(backend: str, path: str) -> None:
    magnetometer = Magnetometer(
        position=np.zeros(3),
        orientation=IDENTITY,
        misalignment=IDENTITY,
        saturation_value=1.0,
        noise=1e-18 * np.eye(3),
        bias=np.zeros(3),
    )
    adcs = ADCSSubsystem(
        magnetorquers=[
            Magnetorquer((0.0, 0.0, 0.0), tuple(axis), MAX_DIPOLE) for axis in np.eye(3)
        ],
        sensors=[magnetometer],
        controller=BDot(gain=GAIN),
        N=1,
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=6.0, inertia=INERTIA, panels=[]), adcs=adcs
    )
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    mu = environment.planetary_body.gravitational_parameter
    radius = 6_900_000.0
    speed = np.sqrt(mu / radius)
    state = State(
        attitude=AttitudeState(orientation=IDENTITY, rates=(0.06, -0.05, 0.04)),
        orbit=OrbitalState.from_cartesian(
            position=(radius, 0.0, 0.0),
            velocity=(0.0, speed * np.cos(1.0), speed * np.sin(1.0)),
            julian_date=2_461_000.5,
        ),
    )
    sat = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(path),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1,
            satellite_rate=True,
            commanded_magnetic_dipole=True,
            magnetometer_reading=True,
        ),
    ).satellites["sat_000"]

    rate = np.asarray(sat.satellite_rate, dtype=np.float64)
    dipole = np.asarray(sat.commanded_magnetic_dipole, dtype=np.float64)
    field = np.asarray(sat.magnetometer_reading, dtype=np.float64).reshape(
        len(rate), -1
    )
    assert rate.shape == (int(TF / DT) + 1, 3)
    assert np.all(np.isfinite(dipole))

    np.testing.assert_array_equal(dipole[0], np.zeros(3))
    expected_first = -GAIN * (field[1, :3] - field[0, :3]) / DT
    assert np.max(np.abs(expected_first)) > 1e-2
    assert np.max(np.abs(expected_first)) < MAX_DIPOLE
    np.testing.assert_allclose(dipole[1], expected_first, rtol=1e-9, atol=1e-12)
    assert np.max(np.abs(dipole)) > 1e-2

    energy = 0.5 * np.einsum("ij,jk,ik->i", rate, INERTIA, rate)
    assert np.all(np.diff(energy) <= 1e-12 * energy[0])
    assert energy[-1] < 0.99 * energy[0]


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("path", ("coupled_rk4", "coupled_dop853", "split"))
@pytest.mark.parametrize("record", (False, True))
def test_bdot_only_needs_the_nadir_frame_for_recording(
    backend: str, path: str, record: bool
) -> None:
    """At rest there is no tangent for the active nadir frame at the first tick."""
    machine = ADCSStateMachine(
        initial="detumble",
        modes=[ADCSMode("detumble", goal=NadirGoal(), controller=BDot(gain=GAIN))],
    )
    adcs = ADCSSubsystem(
        magnetorquers=[
            Magnetorquer((0.0, 0.0, 0.0), tuple(axis), MAX_DIPOLE) for axis in np.eye(3)
        ],
        sensors=[
            Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-18 * np.eye(3), np.zeros(3))
        ],
        state_machine=machine,
        N=1,
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=6.0, inertia=INERTIA, panels=[]), adcs=adcs
    )
    state = State(
        attitude=AttitudeState(orientation=IDENTITY, rates=(0.06, -0.05, 0.04)),
        orbit=OrbitalState.from_cartesian(
            position=(6_900_000.0, 0.0, 0.0),
            velocity=(0.0, 0.0, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    args = (
        satellite,
        Environment(planetary_body=Earth(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(path, tf=0.0),
    )
    fields = ResultsFormat(N=1, goal_attitude=record, commanded_magnetic_dipole=True)
    if record:
        with pytest.raises(ValueError, match="reference direction is undefined"):
            simulate(*args, backend=backend, resultsformat=fields)
        return

    # B-dot consumes magnetometer readings only. It has no navigation solution.
    run = simulate(*args, backend=backend, resultsformat=fields)
    np.testing.assert_array_equal(
        run.satellites["sat_000"].fields["commanded_magnetic_dipole"][0], np.zeros(3)
    )

    # Pre-policy runs evaluated the goal even for a sensor-only controller.
    config = run.configuration
    assert config is not None
    config["version"] = 1
    del config["onboard_inputs"], config["has_model_block"]
    with pytest.raises(ValueError, match="reference direction is undefined"):
        run.rerun()
