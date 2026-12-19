"""A single run format records the exact onboard sources and hardware."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from GenADCS import OnboardInputs, SimulationResult, simulate_mc
from GenADCS.backends.shared.simulationresult.configuration import NotStoredError

from .conftest import IDENTITY, assert_identical, module_of, split_run

IDEAL = OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal")


@pytest.mark.parametrize("fleet", [False, True])
@pytest.mark.parametrize("calibrated", [False, True])
def test_replay_keeps_explicit_sources_without_changing_new_calls(
    api: SimpleNamespace, fleet: bool, calibrated: bool, tmp_path: Path
) -> None:
    # Select ideal attitude and rate without a filter or tachometer.
    satellite, env, dynamics, state, solver, _ = split_run(api)
    hw = api.hardware
    goals = module_of(api, "hardware.ADCS_subsystem.goals")
    control = hw.AttitudeController(feedback=hw.QuaternionPD(kp=0.01, kd=0.1))
    satellite.adcs.state_machine = hw.ADCSStateMachine(
        initial="point",
        modes=[hw.ADCSMode("point", goal=goals.QuaternionGoal(IDENTITY), controller=control)],
    )
    options: dict[str, Any] = {
        "backend": api.backend,
        "resultsformat": api.ResultsFormat(commanded_wheel_torque=True),
    }
    if calibrated:
        model = split_run(api)[0]
        options["model_satellites" if fleet else "model_satellite"] = model
    simulate = api.simulate_constellation if fleet else api.simulate
    original = simulate(
        satellite,
        env,
        dynamics,
        [state, state] if fleet else state,
        solver,
        onboard_inputs=IDEAL,
        **options,
    )
    loaded = SimulationResult.load(original.save(tmp_path / "policy.h5"))
    args = loaded.to_inputs()
    assert args["onboard_inputs"] == IDEAL
    for replay in (loaded.rerun(), simulate(**args)):
        configuration = replay.configuration
        assert configuration is not None
        assert configuration["version"] == 4
        assert configuration["estimator_models"]["members"] == ([[], []] if fleet else [[]])
        assert_identical(original, replay)

    # A Monte Carlo trial without dispersions must use the same sources.
    if not fleet:
        study = simulate_mc(**args, n_runs=1, max_workers=1)
        assert not study.failures
        assert_identical(original, study[0])

    # Removing the explicit ideal inputs must request today's strict policy, even
    # while reusing exactly the same reconstructed hardware and solver.
    del args["onboard_inputs"]
    with pytest.raises(ValueError, match="sat_000.*attitude"):
        simulate(**args)
    with pytest.raises(ValueError, match="sat_000.*attitude"):
        simulate(**args, onboard_inputs=None)


@pytest.mark.parametrize("version", (1, 2, 3))
def test_older_runs_keep_samples_but_reject_replay(
    api: SimpleNamespace, version: int, tmp_path: Path
) -> None:
    original = api.simulate(*split_run(api)[:5], backend=api.backend)
    saved = original.configuration
    assert saved["version"] == 4
    saved["version"] = version
    del saved["estimator_models"]
    if version < 3:
        del saved["onboard_inputs"]
    loaded = SimulationResult.load(original.save(tmp_path / "previous.h5"))
    assert_identical(original, loaded)
    assert not loaded.rerunnable
    for retry in (loaded.to_inputs, loaded.rerun):
        with pytest.raises(ValueError, match=f"Unsupported run configuration version {version}"):
            retry()


def test_damaged_policy_cannot_restore_implicit_sources(api: SimpleNamespace) -> None:
    result = api.simulate(*split_run(api)[:5], backend=api.backend)
    saved = result.configuration
    assert saved is not None
    del saved["onboard_inputs"]
    with pytest.raises(NotStoredError, match="onboard_inputs"):
        result.rerun()


def test_fleet_validates_seed_before_policy_and_reports_bad_policies(api: SimpleNamespace) -> None:
    simulate = api.simulate_constellation
    with pytest.raises(ValueError, match="seed must be an unsigned 64-bit integer"):
        simulate(None, None, None, None, None, seed=-1, onboard_inputs=[IDEAL])

    sat, env, dynamics, state, solver, _ = split_run(api)
    args = (sat, env, dynamics, [state, state], solver)
    with pytest.raises(ValueError, match="expected 2 onboard_inputs entries, got 1"):
        simulate(*args, backend=api.backend, onboard_inputs=[IDEAL])
    with pytest.raises(TypeError, match="each onboard_inputs entry must be OnboardInputs"):
        simulate(*args, backend=api.backend, onboard_inputs=[IDEAL, None])
    with pytest.raises(TypeError, match="onboard_inputs must be OnboardInputs"):
        simulate(*args, backend=api.backend, onboard_inputs="ideal")
