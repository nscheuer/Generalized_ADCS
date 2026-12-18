"""``integrate()`` of the coupled propagators runs the dynamics and nothing else."""

import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS import OnboardInputs
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    QuaternionPD,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import AngularRateGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.python.state import WheelMomentumState

Q = np.array([1.0, 0.0, 0.0, 0.0])
RATE = np.array([0.01, 0.02, 0.03])


def _wheels() -> list[ReactionWheel]:
    return [
        ReactionWheel((0, 0, 0), axis, 1e-4, 0.01, 1.0)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]


def _controlled() -> g.ADCSSubsystem:
    controller = AttitudeController(feedback=QuaternionPD(kp=0.1, kd=0.5))
    sensors: list[Any] = [Gyroscope(np.zeros(3), Q, Q, 10.0, 1e-8 * np.eye(3), np.zeros(3))]
    return g.ADCSSubsystem(
        reaction_wheels=_wheels(),
        sensors=sensors,
        estimator=AttitudeMEKF(Q, RATE, np.eye(6) * 1e-4, 1e-9),
        state_machine=ADCSStateMachine(
            "stop", [ADCSMode("stop", goal=AngularRateGoal(np.zeros(3)), controller=controller)]
        ),
    )


@pytest.mark.parametrize("method", ("CoupledRK4Propagator", "CoupledDOP853Propagator"))
def test_controllers_and_modes_do_not_run(
    propagation_backend: SimpleNamespace, method: str
) -> None:
    state = g.State(
        g.AttitudeState(Q, RATE),
        g.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7546.0, 0.0], 2_461_000.5),
        WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    runs: list[tuple[np.ndarray, ...]] = []
    for adcs in (_controlled(), g.ADCSSubsystem(reaction_wheels=_wheels())):
        satellite = g.Satellite(g.SatelliteGeometry(4.0, np.diag([0.08, 0.09, 0.1])), adcs=adcs)
        propagator = getattr(propagation_backend.propagation, method)(0.5)
        runs.append(
            propagator.integrate(
                state, satellite, g.Environment(), g.DynamicsConfig(), tf=5.0, record_every=1
            )
        )
    for run in runs:
        assert len(run) == 2
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    np.testing.assert_array_equal(runs[0][1], runs[1][1])
    # The body rotates freely: the controller would have slowed it down.
    assert np.linalg.norm(runs[0][1][-1, 4:7]) > 0.9 * np.linalg.norm(RATE)


@pytest.mark.parametrize("method", ("CoupledRK4Propagator", "CoupledDOP853Propagator"))
@pytest.mark.parametrize("kind", ("sensors", "modes", "controller", "estimator", "obc", "bare"))
def test_python_direct_integration_explains_skipped_control(method: str, kind: str) -> None:
    from GenADCS.backends.python import propagation
    from GenADCS.backends.python.hardware.OBC_subsystem import FDIR, OBCSubsystem

    adcs = _controlled()
    if kind == "controller":
        adcs.controller = AttitudeController(feedback=QuaternionPD(kp=0.1, kd=0.5))
    if kind != "sensors":
        adcs.sensors = ()
    if kind != "estimator":
        adcs.estimator = None
    if kind != "modes":
        adcs.state_machine = None
    satellite = g.Satellite(g.SatelliteGeometry(4.0, np.diag([0.08, 0.09, 0.1])), adcs=adcs)
    if kind == "obc":
        satellite.obc = OBCSubsystem(fdir=FDIR())
    state = g.State(
        g.AttitudeState(Q, RATE),
        g.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7546.0, 0.0], 2_461_000.5),
        WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    propagator = getattr(propagation, method)(0.5)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always", FutureWarning)
        propagator.integrate(state, satellite, g.Environment(), g.DynamicsConfig(), tf=0.5)
    notices = [w for w in seen if "runs dynamics only" in str(w.message)]
    if kind == "bare":
        assert not notices
    else:
        assert len(notices) == 1
        assert notices[0].category is FutureWarning
        assert "simulate()" in str(notices[0].message)
        assert notices[0].filename == __file__


@pytest.mark.parametrize("method", ("CoupledRK4Propagator", "CoupledDOP853Propagator"))
def test_python_full_simulation_has_no_integration_warning(method: str) -> None:
    from GenADCS.backends.python import propagation

    satellite = g.Satellite(
        g.SatelliteGeometry(4.0, np.diag([0.08, 0.09, 0.1])), adcs=_controlled()
    )
    state = g.State(
        g.AttitudeState(Q, RATE),
        g.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7546.0, 0.0], 2_461_000.5),
        WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    solver = g.CoupledSolver(getattr(propagation, method)(0.5), tf=0.5, progress=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*runs dynamics only.*")
        # The optional estimator_models parameter has no public type annotation yet.
        g.simulate(  # pyright: ignore[reportUnknownMemberType]
            satellite,
            g.Environment(),
            g.DynamicsConfig(),
            state,
            solver,
            backend="Python",
            onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
        )
