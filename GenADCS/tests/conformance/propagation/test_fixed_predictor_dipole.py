"""The magnetic moment used by a filter is independent of the installed one."""

from pathlib import Path

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.dynamics import StaticResidualDipoleModel
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine

BACKENDS = ("Python", "C", "Rust")
UNIT = np.array([1.0, 0.0, 0.0, 0.0])
STEP = 0.01
# The predictor needs the orbit for the magnetic field, even with a fixed zero moment.
ORBIT = g.OnboardInputs(orbit="ideal")
MOMENT = np.array([1.0, 0.0, 0.0])


def _satellite(*, estimate: bool = False, propagation: str = "dynamics") -> g.Satellite:
    if estimate:
        predictor = g.AugmentedAttitudeMEKF(
            UNIT,
            np.zeros(3),
            1e-12 * np.eye(9),
            0.0,
            estimate_residual_dipole=True,
            initial_residual_dipole=np.zeros(3),
            disturbance_torques=("residual_dipole",),
            propagation=propagation,
        )
    else:
        predictor = g.AttitudeMEKF(
            UNIT,
            np.zeros(3),
            1e-12 * np.eye(6),
            0.0,
            disturbance_torques=("residual_dipole",),
            propagation=propagation,
        )
    return g.Satellite(
        g.SatelliteGeometry(4.0, np.diag([0.08, 0.06, 0.05])),
        g.ADCSSubsystem(estimator=predictor, N=1),
    )


def _inputs() -> tuple[g.Environment, g.DynamicsConfig, g.State, g.CoupledSolver]:
    return (
        g.Environment(magnetic_field=g.IGRF14()),
        g.DynamicsConfig(torques=[StaticResidualDipoleModel(MOMENT.copy())]),
        g.State(
            g.AttitudeState(UNIT, np.zeros(3)),
            g.OrbitalState.from_cartesian((6_778_137, 0, 0), (0, 0, 7600), 2460442.75),
        ),
        g.CoupledSolver(g.CoupledRK4Propagator(STEP), tf=STEP, progress=False),
    )


def _results() -> g.ResultsFormat:
    return g.ResultsFormat(estimated_rate=True, satellite_rate=True)


@pytest.mark.parametrize("backend", BACKENDS)
def test_known_hardware_does_not_implicitly_share_dynamics(backend: str) -> None:
    sat = _satellite()
    args = _inputs()
    for model in (None, sat, _satellite()):
        with pytest.raises(ValueError, match="residual_dipole.*with_model_dipole"):
            g.simulate(sat, *args, backend=backend, model_satellite=model)
    with pytest.raises(ValueError, match="residual_dipole"):
        g.simulate(
            sat,
            *args,
            backend=backend,
            model_satellite=g.with_model_dipole(sat, MOMENT),
            estimator_models=[(sat.adcs.estimator, None)],
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_later_mode_also_needs_a_fixed_moment(backend: str) -> None:
    sat = _satellite()
    sat.adcs.state_machine = ADCSStateMachine(
        initial="standby",
        modes=[ADCSMode("standby"), ADCSMode("active", estimator=sat.adcs.estimator)],
    )
    sat.adcs.estimator = None
    with pytest.raises(ValueError, match="with_model_dipole"):
        g.simulate(sat, *_inputs(), backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_filter_override_and_replay_keep_a_zero_moment(backend: str, tmp_path: Path) -> None:
    sat = _satellite()
    env, dyn, state, solver = _inputs()
    args = (sat, env, dyn, state, solver)
    moment = np.zeros(3)
    fixed = g.with_model_dipole(sat, moment)
    moment[:] = MOMENT
    run = g.simulate(
        *args,
        backend=backend,
        onboard_inputs=ORBIT,
        model_satellite=fixed,
        resultsformat=_results(),
    )
    replay = g.SimulationResult.load(run.save(tmp_path / "fixed.h5")).rerun()
    overridden = g.simulate(
        *args,
        backend=backend,
        model_satellite=g.with_model_dipole(sat, dyn),
        estimator_models=[(sat.adcs.estimator, fixed)],
        onboard_inputs=ORBIT,
        resultsformat=_results(),
    )
    from_file = g.SimulationResult.load(overridden.save(tmp_path / "overridden.h5"))
    assert from_file.configuration is not None and from_file.configuration["version"] == 4
    for result in (run, replay, overridden, from_file.rerun()):
        fields = result.satellites["sat_000"].fields
        np.testing.assert_array_equal(fields["estimated_rate"][-1], np.zeros(3))
        assert abs(fields["satellite_rate"][-1, 1]) > 1e-6


@pytest.mark.parametrize("backend", BACKENDS)
def test_no_fixed_moment_for_estimated_or_unused_torque(backend: str) -> None:
    for sat in (_satellite(estimate=True), _satellite(propagation="constant_rate")):
        run = g.simulate(
            sat, *_inputs(), backend=backend, onboard_inputs=ORBIT, resultsformat=_results()
        )
        np.testing.assert_allclose(
            run.satellites["sat_000"].fields["estimated_rate"][-1], 0.0, atol=1e-15
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_fleet_has_independent_moments(backend: str) -> None:
    sat = _satellite()
    env, dyn, state, solver = _inputs()
    models = [g.with_model_dipole(sat, np.zeros(3)), g.with_model_dipole(sat, dyn)]
    run = g.simulate_constellation(
        sat,
        env,
        dyn,
        [state, state],
        solver,
        backend=backend,
        model_satellites=models,
        onboard_inputs=ORBIT,
        resultsformat=_results(),
    )
    a, b = run.satellites.values()
    np.testing.assert_array_equal(a.fields["satellite_rate"], b.fields["satellite_rate"])
    np.testing.assert_array_equal(a.fields["estimated_rate"][-1], np.zeros(3))
    assert abs(b.fields["estimated_rate"][-1, 1]) > 1e-6


@pytest.mark.parametrize("moment", ([0.0], [[1, 2, 3]], [0, np.inf, 0], [0, 0, np.nan]))
def test_invalid_fixed_moment(moment: object) -> None:
    with pytest.raises(ValueError, match="finite 3-vector"):
        g.with_model_dipole(_satellite(), moment)


@pytest.mark.parametrize("backend", BACKENDS)
def test_old_run_preserves_its_recorded_prediction(backend: str) -> None:
    sat = _satellite()
    args = _inputs()
    run = g.simulate(
        sat,
        *args,
        backend=backend,
        model_satellite=g.with_model_dipole(sat, args[1]),
        onboard_inputs=ORBIT,
        resultsformat=_results(),
    )
    expected = run.satellites["sat_000"].fields["estimated_rate"]
    # Before explicit moments, version 1 recorded the dynamics alone.
    config = run.configuration
    assert config is not None
    config["version"] = 1
    del config["model_satellite"], config["onboard_inputs"], config["has_model_block"]
    with pytest.raises(ValueError, match="with_model_dipole"):
        run.rerun()
    del config["explicit_dipoles"]
    with pytest.warns(UserWarning, match="legacy residual_dipole"):
        replay = run.rerun()
    np.testing.assert_array_equal(replay.satellites["sat_000"].fields["estimated_rate"], expected)


@pytest.mark.parametrize("backend", BACKENDS)
def test_explicit_moment_keeps_each_members_own_hardware(backend: str, tmp_path: Path) -> None:
    # Reusing one physical design in a fleet is common. On reload each
    # member becomes its own object, so edits must follow that member.
    sat = g.Satellite(g.SatelliteGeometry(4.0, np.diag([0.08, 0.06, 0.05])), g.ADCSSubsystem())
    env, dyn, state, solver = _inputs()
    models = [g.with_model_dipole(sat, np.zeros(3)), g.with_model_dipole(sat, dyn)]
    result = g.simulate_constellation(
        [sat, sat], env, dyn, [state, state], solver, backend=backend, model_satellites=models
    )
    restored = g.SimulationResult.load(result.save(tmp_path / "members.h5")).to_inputs()
    first, second = restored["satellites"]
    a, b = restored["model_satellites"]
    assert first is not second
    assert a.design_satellite is first
    assert b.design_satellite is second
    np.testing.assert_array_equal(a.model_residual_dipole, 0.0)
    np.testing.assert_array_equal(b.model_residual_dipole, MOMENT)
