"""Onboard state sources are per run, independent of the hardware model."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.OBC_subsystem import (
    FDIR,
    HoldFor,
    Mode,
    Not,
    OBCSubsystem,
    StateMachine,
    Transition,
    WheelAbove,
    WheelSaturationMonitor,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import quaternion_to_dcm

from .conftest import cartesian_state, satellite

BACKENDS = ["Python", "C", "Rust"]
IDEAL = g.OnboardInputs(
    attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
)


@pytest.mark.parametrize(
    "field", ["attitude", "angular_rate", "orbit", "wheel_momentum", "on_missing"]
)
def test_source_names_are_validated(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        replace(IDEAL, **{field: "truth"})


def _setup(*, navigation: bool, use_estimated: bool = True) -> tuple[Any, ...]:
    wheels = [g.ReactionWheel((0.0, 0.0, 0.0), tuple(axis), 1e-4, 0.01, 0.1) for axis in np.eye(3)]
    orbit = g.OrbitalState.from_cartesian((7e6, 0.0, 0.0), (0.0, 7500.0, 0.0), 2461000.5)
    state = g.State(
        g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        orbit,
        g.WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    controller = g.AttitudeController(feedback=g.QuaternionPD(kp=0.01, kd=0.1))
    mode = ADCSMode("point", goal=g.NadirGoal(), controller=controller, sensors={"*": False})
    # The prior deliberately puts the spacecraft on +Y, while its actual orbit starts on +X.
    prior = g.OrbitEKF(
        np.array([0.0, 7e6, 0.0]), np.array([-7500.0, 0.0, 0.0]), np.eye(6), np.zeros((6, 6))
    )
    adcs = g.ADCSSubsystem(
        reaction_wheels=wheels,
        sensors=[g.GNSS(np.eye(6), np.zeros(6))] if navigation else [],
        orbit_estimator=prior if navigation else None,
        use_estimated_orbit=use_estimated,
        state_machine=ADCSStateMachine("point", [mode]),
    )
    sat = g.Satellite(g.SatelliteGeometry(4.0, 0.1 * np.eye(3)), adcs)
    solver = g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=0.25, progress=False)
    return sat, g.Environment(), g.DynamicsConfig(), state, solver


def _boresight(sat: Any) -> np.ndarray:
    return quaternion_to_dcm(sat.fields["feedforward_attitude"][0]).T @ np.array([0.0, 0.0, 1.0])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("use_estimated", [True, False])
def test_each_fleet_member_selects_its_own_navigation(
    backend: str, use_estimated: bool, tmp_path: Path
) -> None:
    sat, env, dyn, state, solver = _setup(navigation=True, use_estimated=use_estimated)
    inputs = [IDEAL, replace(IDEAL, orbit="estimated")]
    result = g.simulate_constellation(
        sat,
        env,
        dyn,
        [state, state],
        solver,
        backend=backend,
        onboard_inputs=inputs,
        model_satellites=[sat, sat],
        resultsformat=g.ResultsFormat(feedforward_attitude=True),
    )
    assert sat.adcs.use_estimated_orbit is use_estimated
    saved = g.SimulationResult.load(result.save(tmp_path / "flight.h5"))
    assert saved.to_inputs()["onboard_inputs"] == inputs
    for run in (result, saved.rerun()):
        for i, axis in enumerate(-np.eye(3)[:2]):
            member = run.satellites[f"sat_{i:03d}"]
            np.testing.assert_allclose(_boresight(member), axis, atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("source", ["attitude", "angular_rate", "orbit", "wheel_momentum"])
def test_exact_hardware_never_opts_in_to_ideal_state(backend: str, source: str) -> None:
    args = _setup(navigation=False)
    missing = None if source == "wheel_momentum" else "estimated"
    with pytest.raises(ValueError, match=f"sat_000.*{source}"):
        g.simulate(
            *args,
            backend=backend,
            model_satellite=args[0],
            onboard_inputs=replace(IDEAL, **{source: missing}),
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_mc_keeps_the_policy_and_hardware_model_separate(backend: str) -> None:
    args = _setup(navigation=True)
    policy = replace(IDEAL, orbit="estimated")
    study = g.simulate_mc(
        *args,
        backend=backend,
        model_satellite=args[0],
        onboard_inputs=policy,
        n_runs=1,
        max_workers=1,
        resultsformat=g.ResultsFormat(feedforward_attitude=True),
    )
    assert not study.failures
    run = study[0]
    assert run.to_inputs()["onboard_inputs"] == policy
    np.testing.assert_allclose(_boresight(run.satellites["sat_000"]), [0.0, -1.0, 0.0], atol=1e-12)


def test_passive_runs_need_no_state_source(api: SimpleNamespace, tmp_path: Path) -> None:
    sat = satellite(api, sensors=False)
    state = cartesian_state(api)
    env = api.env.Environment(magnetic_field=api.env.IGRF14())
    dyn = api.config.DynamicsConfig()
    solver = api.solver.Solver(
        dynamics=dyn,
        orbital=api.solver.OrbitalSolver(api.propagation.KeplerianOrbitalPropagator(0.5)),
        attitude=api.solver.AttitudeSolver(api.propagation.RK4AttitudePropagator(0.5)),
        tf=0.5,
        progress=False,
    )
    inputs = g.OnboardInputs()
    result = api.simulate(
        sat,
        env,
        dyn,
        state,
        solver,
        backend=api.backend,
        model_satellite=sat,
        onboard_inputs=inputs,
    )
    restored = g.SimulationResult.load(result.save(tmp_path / "passive.h5"))
    call = restored.to_inputs()
    assert call["model_satellite"] is call["satellite"]
    assert call["onboard_inputs"] == inputs
    assert restored.rerun().to_inputs()["onboard_inputs"] == inputs


@pytest.mark.parametrize("backend", BACKENDS)
def test_wrong_number_of_sources_reports_configuration_error(backend: str) -> None:
    sat, env, dyn, state, solver = _setup(navigation=False)
    with pytest.raises(ValueError, match="expected 2 onboard_inputs"):
        g.simulate_constellation(
            sat, env, dyn, [state, state], solver, backend=backend, onboard_inputs=[IDEAL]
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("monitor", [True, False])
def test_wheel_consumers_require_explicit_telemetry(backend: str, monitor: bool) -> None:
    sat, env, dyn, state, solver = _setup(navigation=False)
    sat.adcs.state_machine = None
    trigger = HoldFor(Not(WheelAbove(0.001)), 0.5)
    sat.obc = OBCSubsystem(
        state_machine=StateMachine(
            initial="track",
            modes=[Mode("track"), Mode("safe")],
            transitions=[] if monitor else [Transition("track", "safe", trigger)],
        ),
        fdir=FDIR([WheelSaturationMonitor(0.8)], safe_mode="safe") if monitor else None,
    )
    with pytest.raises(ValueError, match="wheel_momentum"):
        g.simulate(sat, env, dyn, state, solver, backend=backend, onboard_inputs=g.OnboardInputs())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("law", ["BDot", "BCross"])
def test_sensor_only_controller_needs_no_state_estimator(backend: str, law: str) -> None:
    sat, _, dyn, state, solver = _setup(navigation=False)
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    devices = [
        sensor(np.zeros(3), identity, identity, 1.0, 1e-20 * np.eye(3), np.zeros(3))
        for sensor in (g.Magnetometer, g.Gyroscope)
    ]
    sat.adcs = g.ADCSSubsystem(
        magnetorquers=[g.Magnetorquer((0.0, 0.0, 0.0), tuple(axis), 0.1) for axis in np.eye(3)],
        reaction_wheels=sat.adcs.reaction_wheels,
        # The requested sensor-only law can run while its unused nadir
        # reference lacks both attitude and navigation.
        state_machine=ADCSStateMachine(
            initial="detumble",
            modes=[ADCSMode("detumble", goal=g.NadirGoal(), controller=getattr(g, law)(gain=1.0))],
        ),
        sensors=devices,
    )
    result = g.simulate(
        sat,
        g.Environment(magnetic_field=g.IGRF14()),
        dyn,
        state,
        solver,
        backend=backend,
        onboard_inputs=g.OnboardInputs(),
        resultsformat=g.ResultsFormat(commanded_magnetic_dipole=True),
    )
    commands = result.satellites["sat_000"].fields["commanded_magnetic_dipole"]
    assert np.isfinite(commands).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_rate_only_control_needs_no_attitude_or_orbit(backend: str) -> None:
    sat, env, dyn, state, solver = _setup(navigation=False)
    mode = ADCSMode(
        "rate",
        goal=g.AngularRateGoal([0.02, 0.0, 0.0]),
        controller=g.AttitudeController(feedback=g.QuaternionPD(kp=0.01, kd=0.1)),
    )
    sat.adcs.state_machine = ADCSStateMachine("rate", [mode])
    run = g.simulate(
        sat,
        env,
        dyn,
        state,
        solver,
        backend=backend,
        onboard_inputs=g.OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
        resultsformat=g.ResultsFormat(commanded_wheel_torque=True),
    )
    tau = run.satellites["sat_000"].fields["commanded_wheel_torque"][0]
    # No attitude error. With zero initial rate, -Kd (omega - target) is +0.002 Nm.
    np.testing.assert_allclose(tau, [0.002, 0.0, 0.0], atol=1e-15)


def test_controller_subclass_cannot_read_undeclared_wheel_momentum() -> None:
    class FlightLaw(g.CustomController):
        pass

    seen: list[np.ndarray] = []

    def command(
        inputs: g.ControllerInput, _memory: np.ndarray, wheels: np.ndarray, _dipoles: np.ndarray
    ) -> None:
        seen.append(inputs.wheel_momenta.copy())
        wheels[:] = 0.1 * inputs.wheel_momenta

    sat, env, dyn, state, solver = _setup(navigation=False)
    sat.adcs.state_machine = None
    sat.adcs.controller = FlightLaw.from_python(command)
    state.internal = g.WheelMomentumState(wheel_momentum=np.array([0.031, 0.0, 0.0]))
    for source in ("wheel_momentum", "attitude"):
        policy = replace(IDEAL, **{source: None if source == "wheel_momentum" else "estimated"})
        with pytest.raises(ValueError, match=source):
            g.simulate(sat, env, dyn, state, solver, backend="Python", onboard_inputs=policy)
        assert not seen

    result = g.simulate(
        sat,
        env,
        dyn,
        state,
        solver,
        backend="Python",
        onboard_inputs=IDEAL,
        resultsformat=g.ResultsFormat(commanded_wheel_torque=True),
    )
    np.testing.assert_array_equal(seen[0], [0.031, 0.0, 0.0])
    command_row = result.satellites["sat_000"].fields["commanded_wheel_torque"][0]
    np.testing.assert_allclose(command_row, [0.0031, 0.0, 0.0], atol=1e-15)


def test_estimator_callback_subclass_needs_no_wheel_telemetry() -> None:
    class FlightEstimator(g.CustomEstimator):
        pass

    def update(
        inputs: g.EstimatorInput,
        _memory: np.ndarray,
        _q: np.ndarray,
        rate: np.ndarray,
        _covariance: np.ndarray,
    ) -> None:
        assert not hasattr(inputs, "wheel_momenta")
        rate[:] = (0.001, 0.0, 0.0)

    sat, env, dyn, state, solver = _setup(navigation=False)
    sat.adcs.state_machine = None
    sat.adcs.estimator = FlightEstimator.from_python(
        update, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), np.eye(6)
    )
    result = g.simulate(
        sat,
        env,
        dyn,
        state,
        solver,
        backend="Python",
        onboard_inputs=g.OnboardInputs(),
        resultsformat=g.ResultsFormat(estimated_rate=True),
    )
    np.testing.assert_array_equal(
        result.satellites["sat_000"].fields["estimated_rate"][0], [0.001, 0.0, 0.0]
    )


def test_monitor_subclass_cannot_read_undeclared_wheel_momentum() -> None:
    class WheelLimit(WheelSaturationMonitor):
        pass

    sat, env, dyn, state, solver = _setup(navigation=False)
    sat.adcs.state_machine = None
    sat.obc = OBCSubsystem(
        state_machine=StateMachine(initial="track", modes=[Mode("track"), Mode("safe")]),
        fdir=FDIR([WheelLimit(0.8)], safe_mode="safe"),
    )
    with pytest.raises(ValueError, match="wheel_momentum"):
        g.simulate(sat, env, dyn, state, solver, backend="Python", onboard_inputs=g.OnboardInputs())


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("use_estimated", [True, False])
def test_pre_policy_replay_keeps_the_navigation_switch(
    backend: str, use_estimated: bool, tmp_path: Path
) -> None:
    args = _setup(navigation=True, use_estimated=use_estimated)
    run = g.simulate(
        *args,
        backend=backend,
        onboard_inputs=replace(IDEAL, orbit="estimated" if use_estimated else "ideal"),
        resultsformat=g.ResultsFormat(feedforward_attitude=True),
    )
    saved = run.configuration
    assert saved is not None
    saved["version"] = 1
    del saved["onboard_inputs"], saved["has_model_block"]
    loaded = g.SimulationResult.load(run.save(tmp_path / "legacy-orbit.h5"))
    axis = [0.0, -1.0, 0.0] if use_estimated else [-1.0, 0.0, 0.0]
    np.testing.assert_allclose(_boresight(loaded.rerun().satellites["sat_000"]), axis, atol=1e-12)
