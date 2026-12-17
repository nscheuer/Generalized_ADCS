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


def _passive_satellite() -> Satellite:
    origin, axis = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    adcs = ADCSSubsystem(
        reaction_wheels=[ReactionWheel(origin, axis, 0.001, 0.04, 0.5)],
        magnetorquers=[Magnetorquer(origin, axis, 0.5)],
        thrusters=[Thruster(origin, axis, thrust=0.01, isp=220.0, enabled=True)],
    )
    return Satellite(SatelliteGeometry(4.0, np.eye(3)), adcs)


def _record_controls(satellite: Satellite, fmt: ResultsFormat, samples: dict[str, object] | None):
    states = np.zeros((2, 14))
    states[:, 0] = 1.0
    states[:, 7] = 7.0e6
    return record_samples(
        [0.0, 0.5],
        states,
        fmt,
        satellite,
        Environment(),
        DynamicsConfig(),
        2461000.5,
        "Python",
        sensor_samples=samples,
    ).satellites["sat_000"]


def test_passive_histories_are_defined_even_without_any_native_trace() -> None:
    # A Python simulation can supply the logs itself and skip the fallback.
    fmt = ResultsFormat(
        reference_torque=True,
        goal_attitude=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
        thruster_enabled=True,
    )
    out = _record_controls(_passive_satellite(), fmt, None)
    np.testing.assert_array_equal(out.reference_torque, np.full((2, 3), np.nan))
    np.testing.assert_array_equal(out.goal_attitude, np.full((2, 4), np.nan))
    np.testing.assert_array_equal(out.commanded_wheel_torque, np.zeros((2, 1)))
    np.testing.assert_array_equal(out.commanded_magnetic_dipole, np.zeros((2, 1)))
    np.testing.assert_array_equal(out.thruster_enabled, np.ones((2, 1)))


@pytest.mark.parametrize(
    "name", ["commanded_wheel_torque", "commanded_magnetic_dipole", "thruster_enabled"]
)
@pytest.mark.parametrize("width", [0, 2])
def test_explicit_history_must_match_the_device_count(name: str, width: int) -> None:
    sat = _passive_satellite()
    sat.adcs.controller = AttitudeController(feedback=QuaternionPD(kp=0.01, kd=0.1))
    fmt = ResultsFormat(**{name: True})
    with pytest.raises(ValueError, match=name):
        _record_controls(sat, fmt, {name: np.zeros((2, width))})


@pytest.mark.parametrize("devices", [None, ()])
@pytest.mark.parametrize("explicit", [False, True])
def test_no_devices_have_zero_columns(devices: tuple[()] | None, explicit: bool) -> None:
    adcs = ADCSSubsystem()
    # Exercise both backend representations of empty device lists at recording time.
    for collection in ("reaction_wheels", "magnetorquers", "thrusters"):
        setattr(adcs, collection, devices)
    sat = Satellite(SatelliteGeometry(4.0, np.eye(3)), adcs)
    names = ("commanded_wheel_torque", "commanded_magnetic_dipole", "thruster_enabled")
    fmt = ResultsFormat(**dict.fromkeys(names, True))
    samples: dict[str, object] | None = (
        {name: np.empty((2, 0)) for name in names} if explicit else None
    )
    out = _record_controls(sat, fmt, samples)
    for name in names:
        assert out.fields[name].shape == (2, 0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_mode_masks_keep_installed_hardware_columns(backend: str) -> None:
    sat = _passive_satellite()
    sat.adcs.reaction_wheels.append(
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.001, 0.04, 0.5)
    )
    sat.adcs.state_machine = ADCSStateMachine(
        initial="idle",
        modes=[
            ADCSMode("idle", actuators={"ReactionWheel": False, "Thruster": False}),
            ADCSMode("burn", actuators={"ReactionWheel": True, "Thruster": True}),
        ],
        timeline=[(0.25, "burn"), (0.5, "idle")],
    )
    initial = State(
        AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        _orbit(),
        WheelMomentumState(wheel_momentum=[0.0, 0.0]),
    )
    fmt = ResultsFormat(
        N=1,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
        thruster_enabled=True,
    )
    out = simulate(
        sat,
        Environment(magnetic_field=IGRF14()),
        DynamicsConfig(),
        initial,
        _solver("coupled_rk4", 0.25, 0.75),
        backend=backend,
        resultsformat=fmt,
    ).satellites["sat_000"]
    np.testing.assert_array_equal(out.fields["thruster_enabled"][:, 0], [0.0, 1.0, 0.0, 0.0])
    np.testing.assert_array_equal(out.commanded_wheel_torque, np.zeros((4, 2)))
    np.testing.assert_array_equal(out.commanded_magnetic_dipole, np.zeros((4, 1)))
