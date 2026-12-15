"""Controller-free logs and strict validation of missing active controls."""

from contextlib import nullcontext

import numpy as np
import pytest

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    DynamicsConfig,
    Environment,
    Magnetorquer,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    Thruster,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    QuaternionPD,
)
from GenADCS.backends.shared.simulationresult.record import record_samples
from GenADCS.backends.shared.split_solver import ThrusterForceIgnoredWarning
from GenADCS.tests.conformance.propagation.test_force_torque_fields import (
    BACKENDS,
    _orbit,
    _solver,
)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["coupled_rk4", "coupled_dop853", "split"])
@pytest.mark.parametrize("devices", [False, True])
def test_requested_logs_without_controller(backend, kind, devices):
    """No controller means no reference and zero device commands, even while a thruster burns."""
    origin, axis = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    thruster = Thruster(origin, axis, thrust=0.01, isp=220.0, enabled=True)
    adcs = ADCSSubsystem(N=4, thrusters=[thruster])
    initial = State(AttitudeState((1.0, 0.0, 0.0, 0.0), origin), _orbit())
    if devices:
        adcs.reaction_wheels.append(ReactionWheel(origin, axis, 0.001, 0.04, 0.5))
        adcs.magnetorquers.append(Magnetorquer(origin, axis, 0.5))
        initial = State(initial.attitude, initial.orbit, WheelMomentumState(wheel_momentum=[0.0]))
    satellite = Satellite(SatelliteGeometry(4.0, np.eye(3)), adcs)
    fmt = ResultsFormat(
        N=2,
        reference_torque=True,
        goal_rate=True,
        goal_attitude=True,
        feedforward_torque=True,
        feedforward_rate=True,
        feedforward_attitude=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
        thruster_enabled=True,
    )
    opts = {"ignore_thruster_force": True} if kind == "split" else {}
    with pytest.warns(ThrusterForceIgnoredWarning) if kind == "split" else nullcontext():
        out = simulate(
            satellite,
            Environment(magnetic_field=IGRF14()),
            DynamicsConfig(),
            initial,
            _solver(kind, 0.25, 1.0, **opts),
            backend=backend,
            resultsformat=fmt,
        ).satellites["sat_000"]
    np.testing.assert_array_equal(out.times_s, [0.0, 0.5, 1.0])
    for name in (
        "reference_torque",
        "goal_rate",
        "goal_attitude",
        "feedforward_torque",
        "feedforward_rate",
        "feedforward_attitude",
    ):
        width = 4 if name.endswith("attitude") else 3
        np.testing.assert_array_equal(out.fields[name], np.full((3, width), np.nan))
    for field in (out.commanded_wheel_torque, out.commanded_magnetic_dipole):
        np.testing.assert_array_equal(field, np.zeros((3, int(devices))))
    np.testing.assert_array_equal(out.thruster_enabled, np.ones((3, 1)))


@pytest.mark.parametrize("source", ["controller", "state_machine"])
def test_missing_log_still_detected_when_commands_can_change(source):
    adcs = ADCSSubsystem()
    if source == "controller":
        adcs.controller = AttitudeController(feedback=QuaternionPD(kp=0.01, kd=0.1))
    else:
        adcs.state_machine = ADCSStateMachine(modes=[ADCSMode("idle")], initial="idle")
    with pytest.raises(ValueError, match="reference_torque was requested"):
        record_samples(
            [0.0],
            np.zeros((1, 13)),
            ResultsFormat(reference_torque=True),
            Satellite(SatelliteGeometry(4.0, np.eye(3)), adcs),
            Environment(),
            DynamicsConfig(),
            2461000.5,
            "Python",
        )
