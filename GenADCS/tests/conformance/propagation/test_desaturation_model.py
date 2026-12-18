"""Desaturation checks use the controller design. Physical wheels enforce their own limits."""

import numpy as np
import pytest

import GenADCS as g
from GenADCS import OnboardInputs
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    HoganSchaubManagement,
    L2Allocator,
    QuaternionPD,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
TARGET = np.array([0.0004, 0.0, 0.0, -0.0004])


def _satellite(capacity: float):
    wheels = [
        g.ReactionWheel((0.0, 0.0, 0.0), tuple(axis), 1e-5, 0.001, capacity)
        for axis in np.vstack((np.eye(3), [1.0, 0.0, 0.0]))
    ]
    controller = AttitudeController(
        feedback=QuaternionPD(kp=0.01, kd=0.05),
        allocator=L2Allocator(),
        desaturation=HoganSchaubManagement(gain=5.0, target_momentum=TARGET),
    )
    hold = ADCSMode("hold", goal=QuaternionGoal(IDENTITY), controller=controller)
    adcs = g.ADCSSubsystem(
        reaction_wheels=wheels, N=1, state_machine=ADCSStateMachine(initial="hold", modes=[hold])
    )
    return g.Satellite(g.SatelliteGeometry(4.0, 0.125 * np.eye(3)), adcs)


def _run(backend: str, actual: float, assumed: float | None):
    return g.simulate(
        _satellite(actual),
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        g.State(
            g.AttitudeState(IDENTITY, np.zeros(3)),
            g.OrbitalState.from_cartesian((6_900_000.0, 0, 0), (0, 0, 7600.0), 2461000.5),
            g.WheelMomentumState(wheel_momentum=np.zeros(4)),
        ),
        g.CoupledSolver(g.CoupledRK4Propagator(0.1), tf=0.5, progress=False),
        backend=backend,
        model_satellite=None if assumed is None else _satellite(assumed),
        resultsformat=g.ResultsFormat(satellite_wheel_momenta=True),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    ).satellites["sat_000"]


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_valid_design_target_can_exceed_actual_capacity(backend: str) -> None:
    # Two parallel wheels command equal and opposite changes, hence no net torque.
    # The controller accepts its own rated limit. Both wheels then saturate at
    # the lower physical limit, even though the controller keeps asking for more.
    sat = _run(backend, actual=0.0002, assumed=0.0004)
    assert sat.satellite_wheel_momenta is not None
    np.testing.assert_allclose(sat.satellite_wheel_momenta[-1], TARGET / 2, atol=1e-14)


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize(("actual", "assumed"), [(0.0005, 0.0002), (0.0002, None)])
def test_target_exceeding_the_effective_model_is_rejected(
    backend: str, actual: float, assumed: float | None
) -> None:
    with pytest.raises(ValueError, match="desaturation target .*wheel 0.*max_momentum"):
        _run(backend, actual, assumed)
