"""Only a legacy configuration may replay its old implicit input choices."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from GenADCS import OnboardInputs, SimulationResult, simulate_mc
from GenADCS.backends.shared.simulationresult.configuration import NotStoredError

from .conftest import IDENTITY, assert_identical, module_of, split_run

IDEAL = OnboardInputs(attitude="ideal", angular_rate="ideal", wheel_momentum="ideal")


@pytest.mark.parametrize("fleet", [False, True])
@pytest.mark.parametrize("version", [1, 2])
def test_replay_uses_original_sources_without_leaking_into_new_calls(
    api: SimpleNamespace, fleet: bool, version: int, tmp_path: Path
) -> None:
    # The old run used true attitude and rate with no filter or tachometer.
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
    if version == 2:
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
    # Recreate the original layout without a source policy.
    saved = original.configuration
    assert saved["version"] == 3
    saved["version"] = version
    del saved["onboard_inputs"], saved["has_model_block"]
    loaded = SimulationResult.load(original.save(tmp_path / "old.h5"))
    args = loaded.to_inputs()
    for replay in (loaded.rerun(), simulate(**args)):
        configuration = replay.configuration
        assert configuration is not None
        assert configuration["version"] == version
        assert "onboard_inputs" not in configuration
        assert_identical(original, replay)

    # An undispersed Monte Carlo trial must also honor the replay marker.
    if not fleet:
        study = simulate_mc(**args, n_runs=1, max_workers=1)
        assert not study.failures
        assert_identical(original, study[0])

    # Removing the replay marker must request today's strict policy, even
    # while reusing exactly the same reconstructed hardware and solver.
    del args["onboard_inputs"]
    with pytest.raises(ValueError, match="sat_000.*attitude"):
        simulate(**args)
    with pytest.raises(ValueError, match="sat_000.*attitude"):
        simulate(**args, onboard_inputs=None)


def test_damaged_policy_cannot_restore_implicit_sources(api: SimpleNamespace) -> None:
    result = api.simulate(*split_run(api)[:5], backend=api.backend)
    saved = result.configuration
    assert saved is not None
    saved["version"] = 1
    with pytest.raises(NotStoredError, match="source selection"):
        result.rerun()
    saved["version"] = 3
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
