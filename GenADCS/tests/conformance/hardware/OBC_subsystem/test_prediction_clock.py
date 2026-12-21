"""Commands describe the interval just finished. Corrections occur at its right endpoint."""

from contextlib import nullcontext
from typing import Literal

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.OBC_subsystem import (
    After,
    Mode,
    OBCSubsystem,
    StateMachine,
    Transition,
)
from GenADCS.backends.shared.split_solver import ThrusterForceIgnoredWarning

Q = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)
X = np.array([1.0, 0.0, 0.0])
ORIGIN = (0.0, 0.0, 0.0)
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
INERTIA = 0.125
pytestmark = [
    pytest.mark.parametrize("backend", ["Python", "C", "Rust"]),
    pytest.mark.parametrize("path", ["rk4", "dop853", "split"]),
]


def _check_x_rotation(q: np.ndarray, angle: np.ndarray) -> None:
    # The tested angles are small enough for a unique positive scalar part.
    signed = q * np.sign(q[:, :1])
    np.testing.assert_allclose(signed[:, 0], np.cos(angle / 2), atol=5e-9, rtol=0)
    np.testing.assert_allclose(signed[:, 1:], np.sin(angle[:, None] / 2) * X, atol=5e-9, rtol=0)


def _run(
    backend: str,
    path: str,
    adcs: g.ADCSSubsystem,
    machine: StateMachine,
    inputs: g.OnboardInputs,
    rate: np.ndarray,
    results: g.ResultsFormat,
    dt: float = 0.5,
) -> dict[str, np.ndarray]:
    sat = g.Satellite(
        g.SatelliteGeometry(5.0, INERTIA * np.eye(3)),
        adcs,
        obc=OBCSubsystem(N=1, state_machine=machine),
    )
    state = g.State(
        g.AttitudeState(Q, rate),
        g.OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7200.0, 2100.0), 2461000.5),
        g.InternalState(wheel_momentum=np.zeros(len(adcs.reaction_wheels))),
    )
    if path == "split":
        solver = g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(dt)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(dt)),
            tf=5 * dt,
            progress=False,
            ignore_thruster_force=bool(adcs.thrusters),
        )
    else:
        prop = g.CoupledRK4Propagator(dt) if path == "rk4" else g.CoupledDOP853Propagator(dt)
        solver = g.CoupledSolver(prop, tf=5 * dt, progress=False)
    return (
        g.simulate(
            sat,
            g.Environment(magnetic_field=g.IGRF14()),
            g.DynamicsConfig(forces=[], torques=[]),
            state,
            solver,
            backend=backend,
            seed=2501,
            onboard_inputs=inputs,
            resultsformat=results,
        )
        .satellites["sat_000"]
        .fields
    )


@pytest.mark.parametrize("cut", [1.0, 2.5, 3.0])
@pytest.mark.parametrize("model", ["command", "encoder", "impulse"])
def test_wheel_prediction_uses_command_before_disable(
    backend: str, path: str, cut: float, model: str
) -> None:
    # Saturate the request at the motor torque limit, far below the momentum limit.
    rotor, torque = 2.0**-14, 2e-4
    # The physical-parameter filter infers the delivered torque from the
    # change in wheel momentum. It must not add the requested torque again.
    estimator = (
        g.AugmentedAttitudeMEKF(Q, ZERO, 1e-8 * np.eye(9), 1e-10, estimate_external_torque=True)
        if model == "impulse"
        else g.AttitudeMEKF(Q, ZERO, 1e-8 * np.eye(6), 1e-10)
    )
    sensor = g.WheelSpeedSensor() if model == "encoder" else None
    mode = ADCSMode(
        "spin",
        goal=g.AngularRateGoal(0.1 * X),
        controller=g.AttitudeController(feedback=g.QuaternionPD(kp=0.001, kd=0.01)),
        estimator=estimator,
    )
    adcs = g.ADCSSubsystem(
        N=5,
        reaction_wheels=[
            g.ReactionWheel(ORIGIN, AXES[0], rotor, torque, 0.01, speed_sensor=sensor)
        ],
        sensors=[g.Gyroscope(ZERO, Q, Q, 1.0, 1e-12 * np.eye(3), ZERO)],
        state_machine=ADCSStateMachine("spin", [mode]),
    )
    machine = StateMachine(
        initial="run",
        modes=[
            Mode("run", bindings={"sensors": {"*": False}}),
            Mode("off", bindings={"actuators": {"ReactionWheel": False}, "sensors": {"*": False}}),
        ],
        transitions=[Transition("run", "off", After(cut))],
    )
    fields = _run(
        backend,
        path,
        adcs,
        machine,
        g.OnboardInputs(
            wheel_momentum="measured" if model == "encoder" else "ideal", orbit="ideal"
        ),
        ZERO,
        g.ResultsFormat(satellite_rate=True, estimated_rate=True, estimated_attitude=True),
    )
    active = min(cut, 2.5)
    rate = torque * active / (INERTIA - rotor)
    # Accelerate until cutoff, then coast for the rest of the prediction.
    angle = rate * (2.5 - active / 2)
    for field in ("satellite_rate", "estimated_rate"):
        np.testing.assert_allclose(fields[field][-1], rate * X, atol=1e-12, rtol=0)
    _check_x_rotation(fields["estimated_attitude"][-1:], np.array([-angle]))


@pytest.mark.parametrize("cut", [1.0, 2.5])
def test_rod_prediction_uses_held_dipole(backend: str, path: str, cut: float) -> None:
    rate = np.array([0.002, -0.003, 0.004])
    mode = ADCSMode(
        "damp",
        goal=g.QuaternionGoal(Q),
        controller=g.BCross(0.001),
        estimator=g.AttitudeMEKF(Q, rate, np.eye(6) * 1e-14, 0.0),
    )
    adcs = g.ADCSSubsystem(
        N=5,
        magnetorquers=[g.Magnetorquer(ORIGIN, axis, 1.0) for axis in AXES],
        sensors=[
            g.Gyroscope(ZERO, Q, Q, 1.0, 1e-16 * np.eye(3), ZERO),
            g.Magnetometer(ZERO, Q, Q, 1.0, 1e-18 * np.eye(3), ZERO),
        ],
        state_machine=ADCSStateMachine("damp", [mode]),
    )
    machine = StateMachine(
        initial="run",
        modes=[
            Mode("run"),
            Mode("off", bindings={"actuators": {"*": False}, "sensors": {"*": False}}),
        ],
        transitions=[Transition("run", "off", After(cut))],
    )
    fields = _run(
        backend,
        path,
        adcs,
        machine,
        g.OnboardInputs(orbit="ideal"),
        rate,
        g.ResultsFormat(
            estimated_rate=True,
            satellite_attitude=True,
            magnetic_field=True,
            commanded_magnetic_dipole=True,
            gyroscope_reading=True,
        ),
    )
    assert np.isnan(fields["gyroscope_reading"][-1]).all()
    # Spherical body. Integrate m x B / J using the held command on both
    # ends of every active segment, even where the endpoint command is zero.
    count = int(cut / 0.5)
    # Rotate the inertial magnetic field into the body by q (0, B) q*.
    q = fields["satellite_attitude"]
    inertial = fields["magnetic_field"]
    twice_cross = 2 * np.cross(q[:, 1:], inertial)
    field = inertial + q[:, :1] * twice_cross + np.cross(q[:, 1:], twice_cross)
    mean_field = 0.5 * (field[:count] + field[1 : count + 1])
    dipole = fields["commanded_magnetic_dipole"][0]
    change = (0.5 / INERTIA) * np.cross(dipole, mean_field).sum(axis=0)
    assert np.linalg.norm(change) > 1e-5
    estimate = fields["estimated_rate"]
    np.testing.assert_allclose(estimate[-1] - estimate[0], change, rtol=0, atol=2e-8)


@pytest.mark.parametrize("delay", [0.25, 1.0])
def test_first_fix_advances_from_the_prior_epoch(backend: str, path: str, delay: float) -> None:
    # Gravity gradient requires navigation but exerts zero torque on a sphere.
    # Start the plant at a different rate so truth feedback cannot pass.
    adcs = g.ADCSSubsystem(
        sensors=[g.GNSS(1e-10 * np.eye(6), np.zeros(6))],
        orbit_estimator=g.OrbitGNSS(),
        estimator=g.AttitudeMEKF(
            Q, 0.1 * X, 1e-4 * np.eye(6), 1e-10, disturbance_torques=("gravity_gradient",)
        ),
    )
    machine = StateMachine(
        initial="wait",
        modes=[
            Mode("wait", bindings={"sensors": {"*": False}}),
            Mode("track", bindings={"sensors": {"*": True}}),
        ],
        transitions=[Transition("wait", "track", After(delay))],
    )
    fields = _run(
        backend,
        path,
        adcs,
        machine,
        g.OnboardInputs(on_missing="inhibit"),
        -0.02 * X,
        g.ResultsFormat(estimated_attitude=True, estimated_rate=True),
        dt=0.25,
    )
    first = round(delay / 0.25)
    attitude = fields["estimated_attitude"]
    assert np.isnan(attitude[:first]).all()
    times = 0.25 * np.arange(first, 6)
    _check_x_rotation(attitude[first:], -0.1 * times)


@pytest.mark.parametrize("cut_early", [False, True])
def test_first_fix_restarts_only_if_a_maneuver_boundary_was_lost(
    backend: str, path: str, cut_early: bool
) -> None:
    # The thruster produces a constant -Z torque. Gravity gradient requires
    # an orbit at each prediction boundary, even though this body is spherical.
    adcs = g.ADCSSubsystem(
        sensors=[g.GNSS(1e-10 * np.eye(6), np.zeros(6))],
        orbit_estimator=g.OrbitGNSS(),
        estimator=g.AttitudeMEKF(
            Q, ZERO, 1e-7 * np.eye(6), 1e-10, disturbance_torques=("gravity_gradient", "thruster")
        ),
        thrusters=[
            g.Thruster(position=(0.0, 0.1, 0.0), orientation=AXES[0], thrust=0.01, isp=220.0)
        ],
    )
    machine = StateMachine(
        initial="burn",
        modes=[
            Mode("burn", bindings={"sensors": {"*": False}, "actuators": {"Thruster": True}}),
            Mode(
                "wait", bindings={"sensors": {"*": False}, "actuators": {"Thruster": not cut_early}}
            ),
            Mode("track", bindings={"sensors": {"*": True}, "actuators": {"Thruster": False}}),
        ],
        transitions=[
            Transition("burn", "wait", After(0.5)),
            Transition("wait", "track", After(0.5)),
        ],
    )
    with pytest.warns(ThrusterForceIgnoredWarning) if path == "split" else nullcontext():
        fields = _run(
            backend,
            path,
            adcs,
            machine,
            g.OnboardInputs(on_missing="inhibit"),
            ZERO,
            g.ResultsFormat(estimated_rate=True, satellite_rate=True),
            dt=0.25,
        )
    rate = fields["estimated_rate"]
    expected = -0.1 * 0.01 * (0.5 if cut_early else 1.0) / INERTIA
    np.testing.assert_allclose(fields["satellite_rate"][4:, 2], expected, atol=1e-12, rtol=0)
    assert np.isnan(rate[:4]).all()
    # An early cutoff leaves no orbit for the intermediate prediction.
    # Start at the prior, with no truth injection or partial burn replay.
    # A cutoff on the fix itself can still propagate the entire burn.
    np.testing.assert_allclose(rate[4:, 2], 0.0 if cut_early else expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("on_missing", ["inhibit", "raise"])
def test_first_fix_starts_filter_after_bcross_damping(
    backend: str, path: str, on_missing: Literal["inhibit", "raise"]
) -> None:
    rate = np.array([0.002, -0.003, 0.004])
    mode = ADCSMode(
        "damp",
        goal=g.QuaternionGoal(Q),
        controller=g.BCross(0.001),
        estimator=g.AttitudeMEKF(Q, rate, 1e-8 * np.eye(6), 1e-14),
    )
    adcs = g.ADCSSubsystem(
        magnetorquers=[g.Magnetorquer(ORIGIN, axis, 1.0) for axis in AXES],
        sensors=[
            g.Gyroscope(ZERO, Q, Q, 1.0, 1e-16 * np.eye(3), ZERO),
            g.Magnetometer(ZERO, Q, Q, 1.0, 1e-18 * np.eye(3), ZERO),
            g.GNSS(1e-10 * np.eye(6), np.zeros(6)),
        ],
        state_machine=ADCSStateMachine("damp", [mode]),
        orbit_estimator=g.OrbitGNSS(),
    )
    machine = StateMachine(
        initial="wait",
        modes=[
            Mode("wait", bindings={"sensors": {"GNSS": False}}),
            Mode("track", bindings={"sensors": {"GNSS": True}}),
        ],
        transitions=[Transition("wait", "track", After(1.0))],
    )
    fields = _run(
        backend,
        path,
        adcs,
        machine,
        g.OnboardInputs(on_missing=on_missing),
        rate,
        g.ResultsFormat(
            estimated_attitude=True,
            estimated_rate=True,
            estimated_position=True,
            commanded_magnetic_dipole=True,
            satellite_rate=True,
        ),
        dt=0.25,
    )
    assert len(np.unique(fields["commanded_magnetic_dipole"][:4], axis=0)) > 1
    assert np.linalg.norm(fields["satellite_rate"][4] - rate) > 1e-6
    for name in ("estimated_position", "estimated_attitude", "estimated_rate"):
        assert np.isnan(fields[name][:4]).all()
        assert np.isfinite(fields[name][4:]).all()
    # Correct with the gyro on the first valid fix, not one tick later.
    np.testing.assert_allclose(
        fields["estimated_rate"][4], fields["satellite_rate"][4], atol=1e-7, rtol=0
    )


def test_first_fix_cannot_restart_a_running_filter(backend: str, path: str) -> None:
    # At t=0 the MEKF can step without an orbit. Enabling the magnetometer
    # makes navigation necessary before a mid-gap thruster cutoff.
    adcs = g.ADCSSubsystem(
        sensors=[
            g.Magnetometer(ZERO, Q, Q, 1.0, 1e-18 * np.eye(3), ZERO),
            g.GNSS(1e-10 * np.eye(6), np.zeros(6)),
        ],
        orbit_estimator=g.OrbitGNSS(),
        estimator=g.AttitudeMEKF(
            Q, ZERO, 1e-7 * np.eye(6), 1e-10, disturbance_torques=("thruster",)
        ),
        thrusters=[
            g.Thruster(position=(0.0, 0.1, 0.0), orientation=AXES[0], thrust=0.01, isp=220.0)
        ],
    )
    machine = StateMachine(
        initial="burn",
        modes=[
            Mode("burn", bindings={"sensors": {"*": False}, "actuators": {"Thruster": True}}),
            Mode("observe", bindings={"sensors": {"Magnetometer": True}}),
            Mode("wait", bindings={"actuators": {"Thruster": False}}),
            Mode("track", bindings={"sensors": {"*": True}}),
        ],
        transitions=[
            Transition("burn", "observe", After(0.25)),
            Transition("observe", "wait", After(0.25)),
            Transition("wait", "track", After(0.5)),
        ],
    )
    with pytest.warns(ThrusterForceIgnoredWarning) if path == "split" else nullcontext():
        fields = _run(
            backend,
            path,
            adcs,
            machine,
            g.OnboardInputs(on_missing="inhibit"),
            ZERO,
            g.ResultsFormat(estimated_rate=True, estimated_position=True, satellite_rate=True),
            dt=0.25,
        )
    assert np.isfinite(fields["estimated_rate"][0]).all()
    assert np.isnan(fields["estimated_rate"][1:]).all()
    assert np.isnan(fields["estimated_position"][:4]).all()
    assert np.isfinite(fields["estimated_position"][4:]).all()
    np.testing.assert_allclose(fields["satellite_rate"][4:, 2], -0.004, atol=1e-12, rtol=0)


def _encoder_prediction(
    backend: str, path: str, event: str, when: float, source: Literal["ideal", "measured"]
) -> dict[str, np.ndarray]:
    """Predict one ADCS interval with a spinning body and a torquing X wheel."""
    rotor, torque = 2.0**-14, 2e-3
    rate = np.array([0.0, 0.2, 0.1])
    thruster = event == "thruster"
    mode = ADCSMode(
        "spin",
        goal=g.AngularRateGoal(rate + 0.1 * X),
        controller=g.AttitudeController(feedback=g.QuaternionPD(kp=0.001, kd=0.1)),
        estimator=g.AttitudeMEKF(
            Q, rate, 1e-8 * np.eye(6), 1e-10, disturbance_torques=("thruster",) if thruster else ()
        ),
    )
    sensor = g.WheelSpeedSensor() if source == "measured" else None
    adcs = g.ADCSSubsystem(
        N=5,
        reaction_wheels=[
            g.ReactionWheel(ORIGIN, AXES[0], rotor, torque, 0.01, speed_sensor=sensor)
        ],
        sensors=[g.Gyroscope(ZERO, Q, Q, 1.0, 1e-12 * np.eye(3), ZERO)],
        # Through the centre of mass: a force with zero torque.
        thrusters=[g.Thruster(position=ORIGIN, orientation=AXES[0], thrust=0.01, isp=220.0)]
        if thruster
        else [],
        state_machine=ADCSStateMachine("spin", [mode]),
    )
    quiet: dict[str, dict[str, bool]] = {"sensors": {"*": False}}
    if thruster:
        quiet["actuators"] = {"Thruster": False}
    changed: dict[str, dict[str, bool]] = {
        "none": quiet,
        "wheel": {"sensors": {"*": False}, "actuators": {"ReactionWheel": False}},
        "thruster": {"sensors": {"*": False}, "actuators": {"Thruster": True}},
    }[event]
    machine = StateMachine(
        initial="run",
        modes=[Mode("run", bindings=quiet), Mode("changed", bindings=changed)],
        transitions=[] if event == "none" else [Transition("run", "changed", After(when))],
    )
    with (
        pytest.warns(ThrusterForceIgnoredWarning) if thruster and path == "split" else nullcontext()
    ):
        return _run(
            backend,
            path,
            adcs,
            machine,
            g.OnboardInputs(wheel_momentum=source, orbit="ideal"),
            rate,
            g.ResultsFormat(
                satellite_rate=True,
                satellite_attitude=True,
                estimated_rate=True,
                estimated_attitude=True,
            ),
        )


def _prediction_error(fields: dict[str, np.ndarray]) -> tuple[float, float]:
    """Largest rate and quaternion component error of the last estimate."""
    q, estimate = fields["satellite_attitude"][-1], fields["estimated_attitude"][-1]
    rate = np.abs(fields["estimated_rate"][-1] - fields["satellite_rate"][-1]).max()
    return rate, np.abs(estimate * np.sign(estimate @ q) - q).max()


@pytest.mark.parametrize("event", ["wheel", "thruster"])
def test_change_between_updates_keeps_measured_wheel_momentum(
    backend: str, path: str, event: str
) -> None:
    # A change at t=1.0 splits the prediction from 0 to 2.5 s. No encoder
    # sample exists there, so the second part must start from the momentum
    # the first part predicts, not from the reading taken at t=0. The lost
    # momentum would give a rate error near 5e-3 rad/s.
    between = _encoder_prediction(backend, path, event, 1.0, "measured")
    on_update = _encoder_prediction(backend, path, event, 2.5, "measured")
    assert abs(between["satellite_rate"][-1, 0]) > 0.01  # The wheel did torque.
    for fields in (between, on_update):
        rate, attitude = _prediction_error(fields)
        assert rate < 1e-9
        assert attitude < 5e-7
    # The simulated momentum at the change gives the same prediction.
    ideal = _encoder_prediction(backend, path, event, 1.0, "ideal")
    for name in ("estimated_rate", "estimated_attitude"):
        np.testing.assert_allclose(between[name][-1], ideal[name][-1], atol=1e-11, rtol=0)
    if event == "thruster":
        # A zero-torque firing only splits the interval. The estimate may
        # differ from the unsplit one by the integration error alone.
        whole = _encoder_prediction(backend, path, "none", 0.0, "measured")
        np.testing.assert_allclose(
            between["estimated_rate"][-1], whole["estimated_rate"][-1], atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(
            between["estimated_attitude"][-1], whole["estimated_attitude"][-1], atol=1e-7, rtol=0
        )
