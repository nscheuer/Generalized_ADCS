"""Per-filter calibration must still refer to the right objects after loading."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.shared.simulationresult.configuration import CodecError, NotStoredError

from .conftest import cartesian_state, module_of
from .conftest import satellite as native_satellite

BACKENDS = pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
Q = np.array([1.0, 0.0, 0.0, 0.0])
RATE = np.array([0.03, 0.01, -0.02])
OFFSET = np.array([0.01, 0.0, 0.0])


def predictor() -> g.AttitudeMEKF:
    return g.AttitudeMEKF(Q, np.zeros(3), 1e-4 * np.eye(6), 1e-6)


def satellite(bias: float, estimator: g.AttitudeMEKF | None = None) -> g.Satellite:
    sensor = g.Gyroscope(np.zeros(3), Q, Q, 5.0, 1e-14 * np.eye(3), bias * OFFSET)
    return g.Satellite(
        g.SatelliteGeometry(4.0, 0.12 * np.eye(3)),
        g.ADCSSubsystem(sensors=[sensor], estimator=estimator, N=1),
    )


def initial() -> g.State:
    return g.State(
        g.AttitudeState(Q, RATE),
        g.OrbitalState.from_cartesian([7e6, 0.0, 0.0], [0.0, 7500.0, 0.0], 2461000.5),
    )


def options(backend: str = "Python") -> dict[str, Any]:
    return {
        "environment": g.Environment(),
        "dynamics": g.DynamicsConfig(),
        "solver": g.CoupledSolver(g.CoupledRK4Propagator(1.0), tf=2.0, progress=False),
        "resultsformat": g.ResultsFormat(estimated_rate=True),
        "backend": backend,
        "seed": 117,
    }


def rates(result: g.SimulationResult, member: int = 0) -> np.ndarray:
    return result.satellites[f"sat_{member:03d}"].fields["estimated_rate"]


@BACKENDS
@pytest.mark.parametrize("empty_map", (False, True))
def test_no_overrides_use_same_model_table_and_preserve_inheritance(
    backend: str, empty_map: bool, tmp_path: Path
) -> None:
    plant = satellite(1, predictor())
    options_ = options(backend)
    if empty_map:
        options_["estimator_models"] = {}
    result = g.simulate(plant, state=initial(), **options_)
    loaded = g.SimulationResult.load(result.save(tmp_path / "nominal.h5"))
    config = loaded.configuration
    assert config is not None and config["version"] == 4
    assert config["estimator_models"] == {
        "hardware": [],
        "default": None,
        "members": [[{"slots": [None], "kind": "AttitudeMEKF", "inherit": True}]],
    }
    assert "estimator_models" not in loaded.to_inputs()
    repeated = loaded.rerun()
    np.testing.assert_array_equal(rates(repeated), rates(result))
    np.testing.assert_allclose(rates(repeated)[0], RATE + OFFSET, atol=1e-6)


@BACKENDS
def test_replay_rebinds_shared_filter_and_distinct_models(backend: str, tmp_path: Path) -> None:
    first, second, third = predictor(), predictor(), predictor()
    plant = satellite(1, first)
    plant.adcs.state_machine = ADCSStateMachine(
        "a",
        [
            ADCSMode("a", estimator=first),
            ADCSMode("b", estimator=second),
            ADCSMode("c", estimator=third),
        ],
        timeline=[(1.0, "b"), (2.0, "c")],
    )
    shared = satellite(2)
    # The third calibration has identical values but an independent identity.
    pairs = iter([(third, satellite(2)), (first, shared), (second, None)])
    result = g.simulate(
        plant, state=initial(), model_satellite=shared, estimator_models=pairs, **options(backend)
    )
    loaded = g.SimulationResult.load(result.save(tmp_path / "modes.h5"))
    assert loaded.rerunnable
    inputs = loaded.to_inputs(backend=backend)
    adcs = inputs["satellite"].adcs
    a, b, c = adcs.state_machine.modes
    assert a.estimator is adcs.estimator
    restored = dict(inputs["estimator_models"])
    assert len(restored) == 3
    assert restored[a.estimator] is inputs["model_satellite"]
    assert restored[b.estimator] is None
    assert restored[c.estimator] is not inputs["model_satellite"]
    repeated = loaded.rerun()
    np.testing.assert_array_equal(rates(repeated), rates(result))
    # The gyroscope sees RATE + OFFSET. The filter removes its assumed bias.
    np.testing.assert_allclose(rates(repeated), [RATE - OFFSET, RATE, RATE - OFFSET], atol=1e-6)


@BACKENDS
def test_fleet_keeps_default_and_override_references(backend: str, tmp_path: Path) -> None:
    estimator = predictor()
    plant, model = satellite(1, estimator), satellite(2)
    moment = g.with_model_dipole(model, [0.1, -0.2, 0.3])
    overrides = [None, {estimator: moment}, [(estimator, plant)], {estimator: None}]
    kwargs = options(backend)
    kwargs["estimator_models"] = iter(overrides)
    result = g.simulate_constellation(
        [plant] * 4,
        states=[initial()] * 4,
        model_satellites=[model, model, moment, model],
        **kwargs,
    )
    loaded = g.SimulationResult.load(result.save(tmp_path / "fleet.h5"))
    inputs = loaded.to_inputs()
    defaults = inputs["model_satellites"]
    members = inputs["estimator_models"]
    plants = inputs["satellites"]
    assert members[0] == []
    assert members[1][0][1] is defaults[2]
    assert defaults[0] is defaults[1] is defaults[2].design_satellite
    np.testing.assert_array_equal(defaults[2].model_residual_dipole, [0.1, -0.2, 0.3])
    assert members[2][0][1] is plants[2]
    assert members[3][0][1] is None
    for i in (1, 2, 3):
        assert members[i][0][0] is plants[i].adcs.estimator
    repeated = loaded.rerun()
    for i in range(4):
        np.testing.assert_array_equal(rates(repeated, i), rates(result, i))
        np.testing.assert_allclose(
            rates(repeated, i)[0], RATE - OFFSET if i < 2 else RATE, atol=1e-6
        )


@BACKENDS
def test_omitted_filter_uses_nominal_sensors_but_explicit_none_uses_plant(backend: str) -> None:
    nominal, calibrated = predictor(), predictor()
    plant = satellite(1, nominal)
    plant.adcs.state_machine = ADCSStateMachine(
        "a",
        [ADCSMode("a", estimator=nominal), ADCSMode("b", estimator=calibrated)],
        timeline=[(1.0, "b")],
    )
    result = g.simulate(
        plant,
        state=initial(),
        estimator_models={calibrated: None},
        **options(backend),
    )
    inputs = result.to_inputs()
    assert "model_satellite" not in inputs
    [(target, model)] = inputs["estimator_models"]
    assert target is inputs["satellite"].adcs.state_machine.modes[1].estimator
    assert model is None
    replay = result.rerun()
    np.testing.assert_array_equal(rates(replay), rates(result))
    np.testing.assert_allclose(rates(replay)[:2], [RATE + OFFSET, RATE], atol=1e-6)


def test_broadcast_default_and_override_follow_each_repeated_plant() -> None:
    estimator = predictor()
    plant = satellite(1, estimator)
    moment = g.with_model_dipole(plant, np.zeros(3))
    result = g.simulate_constellation(
        [plant, plant],
        states=[initial(), initial()],
        model_satellites=moment,
        estimator_models=[{estimator: moment}, {estimator: moment}],
        **options(),
    )
    inputs = result.to_inputs()
    for i, member in enumerate(inputs["satellites"]):
        assumed = inputs["model_satellites"][i]
        [(target, model)] = inputs["estimator_models"][i]
        assert target is member.adcs.estimator
        assert model is assumed
        assert model.design_satellite is member


@BACKENDS
def test_native_inputs_rebind_to_the_requested_backend(
    api: SimpleNamespace, backend: str, tmp_path: Path
) -> None:
    plant = native_satellite(api)
    module = module_of(api, "hardware.ADCS_subsystem.estimator.attitude_estimator")
    estimator = module.AttitudeMEKF(Q, np.zeros(3), 1e-6 * np.eye(6), 1e-7)
    plant.adcs.estimator = estimator
    result = api.simulate(
        satellite=plant,
        state=cartesian_state(api),
        environment=api.env.Environment(magnetic_field=api.env.IGRF14()),
        dynamics=api.config.DynamicsConfig(),
        solver=api.solver.CoupledSolver(
            api.propagation.CoupledRK4Propagator(0.5), tf=1.0, progress=False
        ),
        backend=api.backend,
        resultsformat=api.ResultsFormat(estimated_rate=True),
        onboard_inputs=g.OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
        model_satellite=plant,
        estimator_models=iter([(estimator, native_satellite(api))]),
    )
    saved = g.SimulationResult.load(result.save(tmp_path / "cross.h5"))
    restored = saved.to_inputs(backend=backend)
    assert restored["backend"] == backend
    assert restored["model_satellite"] is restored["satellite"]
    [(target, model)] = restored["estimator_models"]
    assert target is restored["satellite"].adcs.estimator
    assert model is not restored["satellite"]
    repeated = saved.rerun(backend=backend)
    assert np.isfinite(rates(repeated)[0]).all()
    np.testing.assert_allclose(rates(repeated), rates(result), rtol=1e-8, atol=1e-12)


@BACKENDS
@pytest.mark.parametrize("fleet", (False, True))
def test_mc_replays_realized_overrides(backend: str, fleet: bool, tmp_path: Path) -> None:
    estimator = predictor()
    plant = satellite(1, estimator)
    pairs = {estimator: satellite(2)}
    result = g.simulate_mc(
        satellite=plant,
        state=[initial(), initial()] if fleet else initial(),
        mc_config=g.MCConfig(rate=lambda rng: 0.01 * rng.standard_normal(3)),
        n_runs=2,
        max_workers=1,
        estimator_models=[pairs, {estimator: None}] if fleet else pairs,
        **options(backend),
    )
    assert result.rerunnable, result.failures
    path = tmp_path / "ensemble.h5"
    result.save(path)
    loaded = g.MonteCarloResult.load(path)
    repeated = loaded.rerun()
    assert not np.array_equal(rates(repeated[0]), rates(repeated[1]))
    for original, replay in zip(result, repeated, strict=True):
        np.testing.assert_array_equal(rates(replay), rates(original))
        if fleet:
            np.testing.assert_array_equal(rates(replay, 1), rates(original, 1))


@pytest.mark.parametrize(
    "corruption",
    [
        "missing",
        "legacy",
        "moment",
        "members",
        "selection",
        "bad_ref",
        "boolean",
        "slots",
        "kind",
        "alias",
        "hardware",
    ],
)
def test_bad_overrides_cannot_silently_revert_to_defaults(corruption: str) -> None:
    estimator = predictor()
    result = g.simulate(
        satellite(1, estimator),
        state=initial(),
        estimator_models={estimator: satellite(2)},
        **options(),
    )
    config = result.configuration
    assert config is not None and config["version"] == 4
    block = config["estimator_models"]
    binding = block["members"][0][0]
    if corruption == "missing":
        del config["estimator_models"]
    elif corruption == "legacy":
        config["model_is_satellite"] = True
    elif corruption == "moment":
        del config["explicit_dipoles"]
    elif corruption == "members":
        block["members"].clear()
    elif corruption == "selection":
        del binding["model"]
    elif corruption == "bad_ref":
        binding["model"] = -1
    elif corruption == "boolean":
        binding["model"] = False
    elif corruption == "slots":
        binding["slots"] = ["unknown"]
    elif corruption == "kind":
        binding["kind"] = "AttitudeEKF"
    elif corruption == "alias":
        block["members"][0].append(binding)
    else:
        block["hardware"].clear()
    with pytest.raises((NotStoredError, CodecError), match="estimator model"):
        result.to_inputs()
