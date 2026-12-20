"""Monte Carlo draws remain attached to the intended run, member and filter."""

from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any, NoReturn

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.shared.montecarlo import _apply_mc_config  # pyright: ignore[reportPrivateUsage]

Q = np.array([1.0, 0.0, 0.0, 0.0])
POSITION = np.array([7e6, 0.0, 0.0])
VELOCITY = np.array([0.0, 7500.0, 0.0])
JD = 2461000.5


def _inputs() -> tuple[g.Satellite, g.Environment, g.DynamicsConfig, g.State]:
    satellite = g.Satellite(g.SatelliteGeometry(10.0, np.eye(3)), g.ADCSSubsystem())
    state = g.State(
        g.AttitudeState(Q, np.zeros(3)),
        g.OrbitalState.from_cartesian(POSITION, VELOCITY, JD),
    )
    return satellite, g.Environment(), g.DynamicsConfig(forces=[], torques=[]), state


def _config(**fields: Any) -> g.MonteCarloConfig:
    # Exercise fixed values as well as callable samplers.
    return g.MCConfig(**fields)


def _run(
    config: g.MonteCarloConfig,
    backend: str = "Python",
    *,
    native: ModuleType | None = None,
    fleet: bool = False,
    trials: int = 1,
) -> g.MonteCarloResult:
    sat, env, dyn, state = _inputs()
    if native:
        state = native.State(
            native.AttitudeState(Q, np.zeros(3)),
            native.OrbitalState.from_cartesian(POSITION, VELOCITY, JD),
        )
    return g.simulate_mc(
        sat,
        env,
        dyn,
        [state, state] if fleet else state,
        g.CoupledSolver(g.CoupledRK4Propagator(0.1), tf=0.1, progress=False),
        config,
        n_runs=trials,
        max_workers=1,
        backend=backend,
        seed=14,
        resultsformat=g.ResultsFormat(satellite_rate=True),
    )


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_shared_rate_buffer_drives_four_different_trajectories(
    backend: str, tmp_path: Path
) -> None:
    def draw(_rng: np.random.Generator):
        buf[0] += 0.125
        return buf

    # Use float64 as well, since conversion from longdouble can force a copy.
    for dtype in (np.float64, np.longdouble):
        buf = np.zeros(3, dtype=dtype)
        batch = _run(_config(w=draw), backend, fleet=True, trials=2)
        assert not batch.failures
        file = tmp_path / "trials.h5"
        batch.save(file)
        for i, run in enumerate(g.MonteCarloResult.load(file).runs.values()):
            for j, sat in enumerate(run.satellites.values()):
                expected = 0.125 * (2 * i + j + 1)
                np.testing.assert_allclose(sat.fields["satellite_rate"][:, 0], expected)


@pytest.mark.parametrize("field", ["inertia", "h", "position", "estimator_covariance"])
def test_drawn_arrays_do_not_alias_sampler_memory(field: str) -> None:
    sat, env, dyn, state = _inputs()
    est = g.AttitudeMEKF(Q, np.zeros(3), np.eye(6), 0.0)
    sat = replace(sat, adcs=replace(sat.adcs, estimator=est))
    buf = {
        "inertia": np.eye(3),
        "h": np.zeros(1),
        "position": POSITION.copy(),
        "estimator_covariance": np.eye(6),
    }[field]

    def draw(_rng: np.random.Generator):
        return buf

    cfg = _config(**{field: draw})
    sat, _, state, _ = _apply_mc_config(
        np.random.default_rng(3), sat, dyn, state, cfg, environment=env
    )
    actual = {
        "inertia": sat.geometry.inertia,
        "h": state.internal.wheel_momentum,
        "position": state.orbit.position,
        "estimator_covariance": sat.adcs.estimator.covariance,
    }
    expected = buf.copy()
    buf.fill(3.0)
    np.testing.assert_array_equal(actual[field], expected)


def test_missing_satellite_is_a_failed_trial(tmp_path: Path) -> None:
    invalid = iter((False, True, False))

    def custom(_rng: np.random.Generator, sat: g.Satellite, dyn: g.DynamicsConfig, state: g.State):
        return None if next(invalid) else sat, dyn, state

    result = _run(_config(q=Q, custom=custom), trials=3)
    result.save(tmp_path / "missing.h5")
    for batch in (result, g.MonteCarloResult.load(tmp_path / "missing.h5")):
        assert list(batch.runs) == ["run_000", "run_002"]
        assert batch.failures is not None
        assert [entry["index"] for entry in batch.failures] == [1]
        assert batch.failures[0]["parameters"]["q"] == Q.tolist()


def test_failed_draw_keeps_earlier_parameters() -> None:
    def fail(_rng: np.random.Generator) -> NoReturn:
        raise ValueError("failed sampler")

    invalid = [7e6, 1.1, 0.0, 0.0, 0.0, 0.0]
    for config, key, value in [
        (_config(q=Q, w=fail), "q", Q),
        (_config(position=POSITION, velocity=fail), "position", POSITION),
        (_config(keplerian_elements=invalid), "keplerian_elements", invalid),
    ]:
        result = _run(config)
        assert result.failures is not None
        np.testing.assert_array_equal(result.failures[0]["parameters"][key], value)


@pytest.mark.parametrize(("backend", "package"), [("C", "cpp"), ("Rust", "rust")])
def test_native_state_and_fixed_goal(backend: str, package: str) -> None:
    root = "GenADCS.backends." + package
    state = import_module(root + ".state")
    for cfg in (_config(), _config(w=np.array([0.2, 0.0, 0.0]))):
        batch = _run(cfg, backend, native=state)
        assert not batch.failures
        expected = 0.0 if cfg.w is None else 0.2
        assert batch[0].satellites["sat_000"].fields["satellite_rate"][0, 0] == expected
    goal = import_module(root + ".hardware.ADCS_subsystem.goals").QuaternionGoal(Q)
    sat, env, dyn, initial = _inputs()
    machine = ADCSStateMachine("point", [ADCSMode("point")])
    sat = replace(sat, adcs=replace(sat.adcs, state_machine=machine))

    def draw_goal(_rng: np.random.Generator) -> Any:
        return goal

    for value in (goal, {"point": goal}, draw_goal):
        result, _, _, _ = _apply_mc_config(
            np.random.default_rng(1), sat, dyn, initial, _config(goal=value), environment=env
        )
        assert result.adcs.state_machine.modes[0].goal is goal


def test_shared_estimator_receives_the_draw_once_alongside_goal_override() -> None:
    original = g.AttitudeMEKF(Q, np.zeros(3), np.eye(6), 0.0)
    independent = g.AttitudeMEKF(Q, np.zeros(3), np.eye(6), 0.0)
    modes = [ADCSMode("a", estimator=original), ADCSMode("b", estimator=independent)]
    sat, env, dyn, initial = _inputs()
    sat = replace(
        sat, adcs=g.ADCSSubsystem(estimator=original, state_machine=ADCSStateMachine("a", modes))
    )
    goal = g.QuaternionGoal(Q)
    cfg = _config(goal={"a": goal}, estimator_rate=np.array([0.0, 0.02, 0.0]))
    sampled, _, _, _ = _apply_mc_config(
        np.random.default_rng(2), sat, dyn, initial, cfg, environment=env
    )
    a, b = sampled.adcs.state_machine.modes
    assert a.goal is goal and a.estimator is sampled.adcs.estimator
    assert b.estimator is independent
    np.testing.assert_array_equal(a.estimator.rate, cfg.estimator_rate)
    np.testing.assert_array_equal(original.rate, np.zeros(3))


@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
@pytest.mark.parametrize("workers", [1, 2])
def test_goal_and_orbit_draws_own_their_buffers(backend: str, workers: int, tmp_path: Path) -> None:
    from GenADCS.backends.python.hardware import AttitudeController, QuaternionPD, ReactionWheel

    rate = np.zeros(3)
    position, velocity = POSITION.copy(), VELOCITY.copy()

    def draw_goal(_rng: np.random.Generator) -> g.AngularRateGoal:
        rate[2] += 0.01
        return g.AngularRateGoal(rate)

    def draw_orbit(_rng: np.random.Generator) -> g.OrbitalState:
        position[0] += 1000.0
        velocity[1] += 1.0
        return g.OrbitalState.from_cartesian(position, velocity, JD)

    mode = ADCSMode("track", controller=AttitudeController(feedback=QuaternionPD(kp=0.1, kd=0.025)))
    sat, env, dyn, state = _inputs()
    adcs = g.ADCSSubsystem(
        N=1,
        reaction_wheels=[ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.001, 0.004, 0.01)],
        state_machine=ADCSStateMachine("track", [mode]),
    )
    result = g.simulate_mc(
        replace(sat, adcs=adcs),
        env,
        dyn,
        replace(state, internal=g.WheelMomentumState(wheel_momentum=np.zeros(1))),
        g.CoupledSolver(g.CoupledRK4Propagator(0.1), tf=0.1, progress=False),
        g.MCConfig(goal=draw_goal, orbit=draw_orbit),
        n_runs=4,
        max_workers=workers,
        backend=backend,
        seed=4,
        resultsformat=g.ResultsFormat(
            goal_rate=True,
            satellite_position=True,
            satellite_velocity=True,
            commanded_wheel_torque=True,
        ),
        onboard_inputs=g.OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
    )
    assert not result.failures
    path = result.save(tmp_path / "draws.h5")
    for batch in (result, g.MonteCarloResult.load(path).rerun()):
        assert not batch.failures and len(batch.runs) == 4
        for i, run in enumerate(batch, start=1):
            fields = run.satellites["sat_000"].fields
            np.testing.assert_allclose(fields["goal_rate"][0, 2], 0.01 * i)
            assert fields["satellite_position"][0, 0] == POSITION[0] + 1000 * i
            assert fields["satellite_velocity"][0, 1] == VELOCITY[1] + i
            # At rest, with one aligned wheel, the first command is kd * target rate.
            np.testing.assert_allclose(fields["commanded_wheel_torque"][0, 0], 0.00025 * i)


def test_each_mode_owns_its_goal_before_the_next_sampler_call() -> None:
    sat, env, dyn, state = _inputs()
    machine = ADCSStateMachine("a", [ADCSMode("a"), ADCSMode("b")])
    sat = replace(sat, adcs=replace(sat.adcs, state_machine=machine))
    rate = np.zeros(3)

    def draw(_rng: np.random.Generator) -> g.QuaternionGoal:
        rate[0] += 1.0
        return g.QuaternionGoal(Q, rate=rate)

    plant, _, _, _ = _apply_mc_config(
        np.random.default_rng(1),
        sat,
        dyn,
        state,
        _config(goal={"a": draw, "b": draw}),
        environment=env,
    )
    rate.fill(10.0)
    a, b = plant.adcs.state_machine.modes
    np.testing.assert_array_equal(a.goal.rate, [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(b.goal.rate, [2.0, 0.0, 0.0])


@pytest.mark.parametrize("package", ["python", "cpp", "rust"])
def test_sampled_orbit_preserves_elements_and_epoch_remainder(package: str) -> None:
    orbital = import_module(f"GenADCS.backends.{package}.state").OrbitalState
    sat, env, dyn, initial = _inputs()
    elements = (7e6, 0.01, 0.2, 0.3, 0.4, 0.5)
    cartesian = orbital.from_cartesian(POSITION, VELOCITY, JD)
    cartesian._sgp4_epoch = (JD, 1e-6)
    for orbit in (cartesian, orbital.from_keplerian(*elements, JD)):
        _, _, state, _ = _apply_mc_config(
            np.random.default_rng(2), sat, dyn, initial, _config(orbit=orbit), environment=env
        )
        assert type(state.orbit) is orbital
        assert state.orbit._sgp4_epoch == orbit._sgp4_epoch
        np.testing.assert_array_equal(state.orbit._keplerian_elements, orbit._keplerian_elements)
