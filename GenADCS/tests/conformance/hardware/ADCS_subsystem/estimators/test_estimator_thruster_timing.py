"""A thruster change at t affects the following span, including between samples."""

from contextlib import nullcontext

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    After,
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    Transition,
)
from GenADCS.backends.shared.split_solver import ThrusterForceIgnoredWarning

from ._plain_propagation_scenarios import (
    BACKENDS,
    IDENTITY,
    KIND_NAMES,
    estimator,
    orbit,
)


def _solver(name):
    if name == "split":
        return g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(1.0)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(1.0)),
            tf=8.0,
            progress=False,
            ignore_thruster_force=True,
        )
    cls = g.CoupledRK4Propagator if name == "rk4" else g.CoupledDOP853Propagator
    return g.CoupledSolver(cls(1.0), tf=8.0, progress=False)


def _run(backend, solver, kind, clock, first):
    obc, machine = None, None
    if clock == "adcs":
        period = 1
        machine = ADCSStateMachine(
            initial="first",
            modes=[
                ADCSMode(name="first", actuators={"Thruster": first}),
                ADCSMode(name="second", actuators={"Thruster": not first}),
            ],
            timeline=[(1.0, "second"), (2.0, "first")],
        )
    else:
        period = 4
        obc = OBCSubsystem(
            N=1,
            state_machine=OBCStateMachine(
                initial="first",
                modes=[
                    Mode("first", bindings={"actuators": {"Thruster": first}}),
                    Mode("second", bindings={"actuators": {"Thruster": not first}}),
                    Mode("last", bindings={"actuators": {"Thruster": first}}),
                ],
                transitions=[
                    Transition("first", "second", After(1.0)),
                    Transition("second", "last", After(1.0)),
                ],
            ),
        )
    sat = g.Satellite(
        g.SatelliteGeometry(mass=10.0, inertia=np.diag([0.13, 0.10, 0.05])),
        adcs=g.ADCSSubsystem(
            N=period,
            sensors=[],
            estimator=estimator(
                kind,
                IDENTITY,
                np.zeros(3),
                1e-15,
                1e-20,
                disturbance_torques=("thruster",),
            ),
            state_machine=machine,
            thrusters=[
                g.Thruster(
                    position=(0, 0.1, 0), orientation=(1, 0, 0), thrust=0.01, isp=220.0
                )
            ],
        ),
        obc=obc,
    )
    with (
        pytest.warns(ThrusterForceIgnoredWarning)
        if solver == "split"
        else nullcontext()
    ):
        out = g.simulate(
            sat,
            g.Environment(),
            g.DynamicsConfig(forces=[], torques=[]),
            g.State(g.AttitudeState(IDENTITY, np.zeros(3)), orbit()),
            _solver(solver),
            backend=backend,
            resultsformat=g.ResultsFormat(
                N=period,
                estimated_rate=True,
                estimated_attitude=True,
                satellite_rate=True,
            ),
        ).satellites["sat_000"]
    # On [1,2) the pulse reverses the initial on/off setting. Torque
    # r cross F = -0.001 N m gives -0.02 rad/s^2 about a principal axis.
    t = np.arange(0.0, 8.1, period)
    a = np.maximum(t - 1, 0)
    b = np.maximum(t - 2, 0)
    sign = -1 if first else 1
    rate = -0.02 * (first * t + sign * (a - b))
    angle = -0.01 * (first * t**2 + sign * (a**2 - b**2))
    np.testing.assert_allclose(out.satellite_rate[:, 2], rate, atol=1e-12, rtol=0)
    np.testing.assert_allclose(out.estimated_rate[:, 2], rate, atol=1e-10, rtol=0)
    # Inertial to body. An averaged torque can match the rate but miss the angle.
    # Allow RK4 truncation over 4 s. Smearing the pulse over those
    # four seconds instead gives a 0.01 rad discrepancy at the first tick.
    q = out.estimated_attitude
    np.testing.assert_allclose(
        -2 * np.arctan2(q[:, 3], q[:, 0]), angle, atol=5e-6, rtol=0
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("solver", ["rk4", "dop853", "split"])
@pytest.mark.parametrize("first", [False, True])
@pytest.mark.parametrize("clock", ["obc", "adcs"])
def test_thruster_switch(backend, solver, first, clock):
    _run(backend, solver, "AttitudeMEKF", clock, first)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "kind",
    KIND_NAMES[1:] + ("AugmentedAttitudeMEKF", "AugmentedAttitudeUKF", "AugmentedAttitudeSRUKF"),
)
def test_interior_thruster_pulse(backend, kind):
    _run(backend, "rk4", kind, "obc", False)
