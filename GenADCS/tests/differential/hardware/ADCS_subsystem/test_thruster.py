"""Fast differential tests for Thruster across Python, C++, and Rust backends."""

import math

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    Thruster,
    simulate,
)
from GenADCS.backends.python.hardware import (
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    Telecommand,
    Transition,
)

BACKENDS = ("Python", "C", "Rust")


def _base_env_and_state():
    earth = Earth()
    mu = earth.gravitational_parameter
    r0 = 6_878_137.0
    v0 = math.sqrt(mu / r0)
    env = Environment(planetary_body=earth, ephemeris=DE421())
    dyn = DynamicsConfig(forces=[], torques=[])
    geom = SatelliteGeometry(
        mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[]
    )
    state = State(
        attitude=AttitudeState(
            orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)
        ),
        orbit=OrbitalState.from_cartesian(
            (r0, 0.0, 0.0), (0.0, v0, 0.0), julian_date=2_461_000.5
        ),
    )
    return env, dyn, geom, state


def test_thruster_misaligned_torque_parity():
    env, dyn, geom, state = _base_env_and_state()
    thr = Thruster(
        position=(0.2, 0.0, 0.0),
        orientation=(1.0, 0.0, 0.0),
        thrust=0.5,
        isp=220.0,
        misalignment=(0.0, 0.0, 0.2),
        enabled=True,
    )
    sat = Satellite(geometry=geom, adcs=ADCSSubsystem(thrusters=[thr]))
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=10.0)
    rf = ResultsFormat(
        N=1, satellite_position=True, satellite_velocity=True, satellite_rate=True
    )

    results = {
        b: simulate(sat, env, dyn, state, solver, backend=b, resultsformat=rf).satellites[
            "sat_000"
        ]
        for b in BACKENDS
    }
    expected_wz = 20.0 * math.sin(0.2)
    ref = results["Python"]
    assert abs(ref.satellite_rate[-1, 2] - expected_wz) < 1e-6

    for b in ("C", "Rust"):
        cur = results[b]
        assert np.max(np.abs(cur.satellite_position - ref.satellite_position)) < 1e-6
        assert np.max(np.abs(cur.satellite_velocity - ref.satellite_velocity)) < 1e-8
        assert np.max(np.abs(cur.satellite_rate - ref.satellite_rate)) < 1e-10


def test_thruster_rcs_couple_cancels_force_parity():
    env, dyn, geom, state = _base_env_and_state()
    t1 = Thruster(
        position=(0.2, 0.0, 0.0),
        orientation=(0.0, 1.0, 0.0),
        thrust=0.5,
        isp=220.0,
        enabled=True,
    )
    t2 = Thruster(
        position=(-0.2, 0.0, 0.0),
        orientation=(0.0, -1.0, 0.0),
        thrust=0.5,
        isp=220.0,
        enabled=True,
    )
    sat = Satellite(geometry=geom, adcs=ADCSSubsystem(thrusters=[t1, t2]))
    sat_empty = Satellite(geometry=geom, adcs=ADCSSubsystem(thrusters=[]))
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=10.0)
    rf = ResultsFormat(
        N=1, satellite_position=True, satellite_velocity=True, satellite_rate=True
    )

    baseline = simulate(
        sat_empty, env, dyn, state, solver, backend="Python", resultsformat=rf
    ).satellites["sat_000"]

    for b in BACKENDS:
        res = simulate(
            sat, env, dyn, state, solver, backend=b, resultsformat=rf
        ).satellites["sat_000"]
        assert res.satellite_rate[-1, 2] == pytest.approx(40.0, abs=1e-6)
        assert np.max(np.abs(res.satellite_position - baseline.satellite_position)) < 1e-8
        assert np.max(np.abs(res.satellite_velocity - baseline.satellite_velocity)) < 1e-10


def test_thruster_telecommand_toggle_parity():
    env, dyn, geom, state = _base_env_and_state()
    q_prograde = np.array(
        [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)], dtype=float
    )
    state = State(
        attitude=AttitudeState(orientation=q_prograde, rates=(0.0, 0.0, 0.0)),
        orbit=state.orbit,
    )
    thr = Thruster(
        position=(0.0, 0.0, 0.0),
        orientation=(1.0, 0.0, 0.0),
        thrust=0.5,
        isp=220.0,
        enabled=False,
        name="main_thruster",
    )
    obc_sm = OBCStateMachine(
        modes=[
            Mode("COAST", bindings={"actuators": {"main_thruster": False}}),
            Mode("BURN", bindings={"actuators": {"main_thruster": True}}),
        ],
        initial="COAST",
        transitions=[
            Transition(
                source="COAST",
                target="BURN",
                trigger=Telecommand("THRUSTER_ON", actuators={"main_thruster": True}),
            ),
            Transition(
                source="BURN",
                target="COAST",
                trigger=Telecommand("THRUSTER_OFF", actuators={"main_thruster": False}),
            ),
        ],
        timeline=[(5.0, "THRUSTER_ON"), (15.0, "THRUSTER_OFF")],
    )
    sat = Satellite(
        geometry=geom,
        adcs=ADCSSubsystem(thrusters=[thr]),
        obc=OBCSubsystem(state_machine=obc_sm, N=1),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=20.0)
    rf = ResultsFormat(
        N=1, satellite_position=True, satellite_velocity=True, obc_mode=True
    )

    results = {
        b: simulate(sat, env, dyn, state, solver, backend=b, resultsformat=rf).satellites[
            "sat_000"
        ]
        for b in BACKENDS
    }
    ref = results["Python"]
    assert ref.obc_mode[0, 0] == 0
    assert ref.obc_mode[10, 0] == 1
    assert ref.obc_mode[-1, 0] == 0

    for b in ("C", "Rust"):
        cur = results[b]
        assert np.array_equal(cur.obc_mode, ref.obc_mode)
        assert np.max(np.abs(cur.satellite_position - ref.satellite_position)) < 1e-6
        assert np.max(np.abs(cur.satellite_velocity - ref.satellite_velocity)) < 1e-8
