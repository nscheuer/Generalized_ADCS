"""Conformance: every estimator measures through its own model satellite.

The plant's gyroscope is mounted with the quaternion ``o_t`` and has the bias
``b_t``. The body is a sphere without torques, so its rate ``w`` never
changes and the gyroscope reads ``z = C(o_t) w + b_t`` (the noise is 1e-7
rad/s). An ``AttitudeMEKF`` that believes the gyroscope is mounted with
``o_m`` and has the bias ``b_m`` solves ``z = C(o_m) w_est + b_m``. Its prior
rate variance (1e-4) and its process noise per tick (1e-6) are far above the
gyroscope's variance (1e-14), so every update leaves

    w_est = C(o_m)^T (C(o_t) w + b_t - b_m).

``C(q) = (q0^2 - v.v) I + 2 v v^T + 2 q0 [v x]`` is the direction cosine
matrix of a scalar-first quaternion ``(q0, v)``, coded here by hand; a sensor
mounted with ``o`` reads the body vector ``u`` as ``C(o) u``. Expected values are this formula, never GenADCS output.

* Without a model the estimator knows the nominal mounting only: it assumes
  zero misalignment and zero bias, and the plant's errors shift its estimate.
* With ``model_satellite=satellite`` it is given the true values and reports ``w``.
* With ``model_satellite`` the estimator follows the model, not the truth.
* ``estimator_models`` gives each estimator of the estimator table its own
  model: an ADCS state machine switches between three ``AttitudeMEKF`` modes
  and each reports the rate its own model implies. If the sensor parameters
  belonged to the run instead of to the table entry, at least two of the
  three modes would report another mode's rate.

"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pytest

import GenADCS as g
from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    KeplerianOrbitalPropagator,
    OrbitalSolver,
    OrbitalState,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)
from GenADCS.backends.shared.simulationresult import SatelliteResult, SimulationResult
from GenADCS.backends.shared.simulationresult.configuration import NotStoredError

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
SINGLE_RUNS = tuple(
    (backend, solver)
    for backend in ("Python", "C", "Rust")
    for solver in ("split", "rk4", "dop853")
)
DT = 1.0
W0 = np.array([0.03, -0.01, 0.04])
INERTIA = 0.05 * np.eye(3)  # a sphere: the torque-free rate is constant
GYRO_VARIANCE = 1e-14
MISALIGNMENT = np.array([np.cos(0.025), np.sin(0.025), 0.0, 0.0])
FIRST_SWITCH, SECOND_SWITCH, TICKS = 4, 8, 11
# 10 sigma of the gyroscope noise; the models below differ by 1e-3 rad/s and more.
ATOL = 1e-6
# Rate process noise per tick (1e-6 rad^2/s^2), far above the gyroscope's
# variance: every update, also the first after a switch, lands on the reading.
ACCELERATION_PSD = 1e-6


def _rotation(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    unit = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    return np.concatenate(([np.cos(angle / 2.0)], np.sin(angle / 2.0) * unit))


def _dcm(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float) / np.linalg.norm(q)
    w, v = q[0], q[1:]
    skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return (w * w - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * w * skew


# The plant's gyroscope, and what three estimators believe about it.
TRUTH = (_rotation((0.0, 0.0, 1.0), 0.30), np.array([2.0e-3, -1.0e-3, 3.0e-3]))
MODEL_A = (_rotation((0.0, 0.0, 1.0), 0.30), np.zeros(3))  # right mounting, no bias
MODEL_B = (_rotation((1.0, 0.0, 0.0), 0.10), np.array([2.0e-3, -1.0e-3, 3.0e-3]))  # wrong mounting
MODEL_C = (_rotation((0.0, 1.0, 0.0), -0.20), np.array([-1.0e-3, 4.0e-3, 0.5e-3]))  # both wrong


def _expected_rate(model: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """``C(o_m)^T (C(o_t) w + b_t - b_m)``."""
    reading = _dcm(TRUTH[0]) @ W0 + TRUTH[1]
    return _dcm(model[0]).T @ (reading - model[1])


def _gyroscope(
    parameters: tuple[np.ndarray, np.ndarray], variance: float = GYRO_VARIANCE
) -> Gyroscope:
    orientation, bias = parameters
    return Gyroscope(
        np.zeros(3), orientation, IDENTITY, 10.0, variance * np.eye(3), bias.copy()
    )


def _mekf() -> AttitudeMEKF:
    return AttitudeMEKF(
        IDENTITY, np.zeros(3), np.diag([1e-2, 1e-2, 1e-2, 1e-4, 1e-4, 1e-4]), ACCELERATION_PSD
    )


def _satellite(
    parameters: tuple[np.ndarray, np.ndarray],
    estimator: AttitudeMEKF | None = None,
    machine: ADCSStateMachine | None = None,
    *,
    variance: float = GYRO_VARIANCE,
) -> Satellite:
    return Satellite(
        SatelliteGeometry(4.0, INERTIA, []),
        ADCSSubsystem(
            sensors=[_gyroscope(parameters, variance)], estimator=estimator, state_machine=machine
        ),
    )


def _solver(name: str) -> CoupledSolver | Solver:
    tf = float(TICKS) * DT
    if name == "split":
        return Solver(
            orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
            attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
            tf=tf,
            progress=False,
        )
    propagator = CoupledRK4Propagator if name == "rk4" else CoupledDOP853Propagator
    return CoupledSolver(propagator(DT), tf=tf, progress=False)


def _state() -> State:
    return State(
        AttitudeState(IDENTITY, tuple(W0)),
        OrbitalState.from_cartesian((6_878_137.0, 0.0, 0.0), (0.0, 5_383.0, 5_383.0), 2_461_000.5),
    )


def _run(satellite: Satellite, backend: str, solver: str, **models: Any) -> dict[str, np.ndarray]:
    result = simulate(
        satellite,
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        _state(),
        _solver(solver),
        backend=backend,
        seed=1,
        resultsformat=ResultsFormat(
            N=1, estimated_attitude=True, estimated_rate=True, estimated_covariance=True,
            adcs_mode=satellite.adcs.state_machine is not None, gyroscope_reading=True,
        ),
        **models,
    )
    return result.satellites["sat_000"].fields


def test_the_models_can_be_told_apart() -> None:
    """The expected rates differ from the truth and from each other by > 1e3 ATOL."""
    rates = [W0, *(_expected_rate(m) for m in (MODEL_A, MODEL_B, MODEL_C))]
    for i, first in enumerate(rates):
        for second in rates[i + 1 :]:
            assert np.linalg.norm(first - second) > 1e-3
    # The plant's own parameters give back the true rate.
    np.testing.assert_allclose(_expected_rate(TRUTH), W0, rtol=0, atol=1e-15)


@pytest.mark.parametrize(("backend", "solver"), SINGLE_RUNS)
def test_the_satellite_as_its_own_model_gives_the_true_parameters(
    backend: str, solver: str
) -> None:
    satellite = _satellite(TRUTH, estimator=_mekf())
    fields = _run(satellite, backend, solver, model_satellite=satellite)
    rate = np.asarray(fields["estimated_rate"])
    np.testing.assert_allclose(rate, np.tile(W0, (TICKS + 1, 1)), rtol=0, atol=ATOL)
    # The body rate is constant and the reading carries the plant's bias.
    reading = np.asarray(fields["gyroscope_reading"])[:, :3]
    np.testing.assert_allclose(
        reading, np.tile(_dcm(TRUTH[0]) @ W0 + TRUTH[1], (TICKS + 1, 1)), rtol=0, atol=ATOL
    )


def _misaligned_satellite(estimator: AttitudeMEKF) -> Satellite:
    """``TRUTH`` with a misalignment of 0.05 rad about x behind its mounting."""
    gyroscope = Gyroscope(
        np.zeros(3), TRUTH[0], MISALIGNMENT, 10.0, GYRO_VARIANCE * np.eye(3), TRUTH[1].copy()
    )
    return Satellite(
        SatelliteGeometry(4.0, INERTIA, []),
        ADCSSubsystem(sensors=[gyroscope], estimator=estimator),
    )


@pytest.mark.parametrize(("backend", "solver"), SINGLE_RUNS)
def test_by_default_misalignment_and_bias_shift_the_estimate(backend: str, solver: str) -> None:
    """``C(o)^T (C(m) C(o) w + b)``: the filter knows ``o`` but neither ``m`` nor ``b``."""
    estimator = _mekf()
    satellite = _misaligned_satellite(estimator)
    reading = _dcm(MISALIGNMENT) @ _dcm(TRUTH[0]) @ W0 + TRUTH[1]
    shifted = _dcm(TRUTH[0]).T @ reading
    assert np.linalg.norm(shifted - W0) > 1e-3
    cases: tuple[tuple[dict[str, object], np.ndarray], ...] = (
        ({}, shifted),
        ({"model_satellite": satellite}, W0),
        ({"estimator_models": {estimator: None}}, W0),
    )
    for models, expected in cases:
        fields = _run(satellite, backend, solver, **models)
        np.testing.assert_allclose(
            np.asarray(fields["gyroscope_reading"])[:, :3],
            np.tile(reading, (TICKS + 1, 1)),
            rtol=0,
            atol=ATOL,
        )
        np.testing.assert_allclose(
            fields["estimated_rate"], np.tile(expected, (TICKS + 1, 1)), rtol=0, atol=ATOL
        )
    # The simulation must not change the configured sensor.
    np.testing.assert_array_equal(satellite.adcs.sensors[0].bias, TRUTH[1])


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("solver", ("rk4", "dop853"))
def test_constellation_default_ignores_sensor_errors(backend: str, solver: str) -> None:
    satellite = _satellite(TRUTH, estimator=_mekf())
    result = simulate_constellation(
        satellite,
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        [_state(), _state()],
        _solver(solver),
        backend=backend,
        seed=1,
        resultsformat=ResultsFormat(N=1, estimated_rate=True),
        model_satellites=[None, satellite],
    )
    for name, expected in (("sat_000", _expected_rate(MODEL_A)), ("sat_001", W0)):
        np.testing.assert_allclose(
            result.satellites[name].fields["estimated_rate"],
            np.tile(expected, (TICKS + 1, 1)),
            rtol=0,
            atol=ATOL,
        )


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_saved_run_repeats_what_the_filter_knew(backend: str, tmp_path: Path) -> None:
    satellite = _satellite(TRUTH, estimator=_mekf())
    for model, expected in (
        (None, _expected_rate(MODEL_A)),
        (satellite, W0),
        (_satellite(MODEL_C), _expected_rate(MODEL_C)),
    ):
        result = simulate(
            satellite,
            Environment(planetary_body=Earth()),
            DynamicsConfig(forces=[], torques=[]),
            _state(),
            _solver("rk4"),
            backend=backend,
            seed=1,
            resultsformat=ResultsFormat(N=1, estimated_rate=True),
            model_satellite=model,
        )
        loaded = SimulationResult.load(result.save(tmp_path / "run.h5"))
        rate = loaded.rerun().satellites["sat_000"].fields["estimated_rate"]
        np.testing.assert_array_equal(rate, result.satellites["sat_000"].estimated_rate)
        np.testing.assert_allclose(rate, np.tile(expected, (TICKS + 1, 1)), rtol=0, atol=ATOL)


@pytest.mark.parametrize("fleet", [False, True])
def test_v1_before_the_calibration_flag_keeps_known_bias(fleet: bool, tmp_path: Path) -> None:
    """These runs predate the nominal sensor default and knew the true gyro bias."""
    satellite = _satellite(TRUTH, estimator=_mekf())
    env = Environment(planetary_body=Earth())
    dyn = DynamicsConfig(forces=[], torques=[])
    fmt = ResultsFormat(N=1, estimated_rate=True)
    if fleet:
        run = simulate_constellation(
            satellite, env, dyn, [_state(), _state()], _solver("rk4"), resultsformat=fmt
        )
    else:
        run = simulate(satellite, env, dyn, _state(), _solver("rk4"), resultsformat=fmt)
    import h5py  # pyright: ignore[reportMissingTypeStubs]

    path = run.save(tmp_path / "legacy.h5")
    with h5py.File(path, "r+") as file:
        configuration = file["configuration"]
        assert isinstance(configuration, h5py.Group)
        configuration.attrs["version"] = 1
        del configuration["onboard_inputs"]
        del configuration.attrs["has_model_block"]
        del configuration.attrs["model_is_satellite"]
    saved = SimulationResult.load(path)
    for member in saved.rerun().satellites.values():
        np.testing.assert_allclose(
            member.fields["estimated_rate"], np.tile(W0, (TICKS + 1, 1)), rtol=0, atol=ATOL
        )


@pytest.mark.parametrize(("backend", "solver"), SINGLE_RUNS)
@pytest.mark.parametrize("model", [MODEL_A, MODEL_B, MODEL_C], ids=["bias", "mounting", "both"])
def test_the_estimate_follows_the_model_satellite(backend: str, solver: str, model) -> None:
    """A wrong bias or mounting in the model moves the estimate by the closed form."""
    fields = _run(
        _satellite(TRUTH, estimator=_mekf()), backend, solver, model_satellite=_satellite(model)
    )
    rate = np.asarray(fields["estimated_rate"])
    np.testing.assert_allclose(
        rate, np.tile(_expected_rate(model), (TICKS + 1, 1)), rtol=0, atol=ATOL
    )
    # The plant's sensor still samples the truth.
    reading = np.asarray(fields["gyroscope_reading"])[:, :3]
    np.testing.assert_allclose(
        reading, np.tile(_dcm(TRUTH[0]) @ W0 + TRUTH[1], (TICKS + 1, 1)), rtol=0, atol=ATOL
    )


@pytest.mark.parametrize(("backend", "solver"), SINGLE_RUNS)
def test_assumed_noise_changes_gain_but_not_plant_draws(backend: str, solver: str) -> None:
    """At t=0 the prior rate variance and assumed R match, so the gain is 1/2."""
    satellite = _satellite(TRUTH, estimator=_mekf())
    truth = _run(satellite, backend, solver)
    model = _satellite(MODEL_C, variance=1e-4)
    fields = _run(satellite, backend, solver, model_satellite=model)
    np.testing.assert_array_equal(fields["gyroscope_reading"], truth["gyroscope_reading"])
    reading = np.asarray(fields["gyroscope_reading"])[0, :3]
    corrected = _dcm(MODEL_C[0]).T @ (reading - MODEL_C[1])
    np.testing.assert_allclose(fields["estimated_rate"][0], 0.5 * corrected, rtol=0, atol=1e-12)
    posterior = np.asarray(fields["estimated_covariance"])[0].reshape(6, 6)
    np.testing.assert_allclose(posterior[3:, 3:], 5e-5 * np.eye(3), rtol=0, atol=1e-12)


def _switching_satellite() -> tuple[Satellite, list[AttitudeMEKF]]:
    estimators = [_mekf(), _mekf(), _mekf()]
    machine = ADCSStateMachine(
        initial="first",
        modes=[
            ADCSMode(name="first", estimator=estimators[0]),
            ADCSMode(name="second", estimator=estimators[1]),
            ADCSMode(name="third", estimator=estimators[2]),
        ],
        timeline=[(FIRST_SWITCH * DT, "second"), (SECOND_SWITCH * DT, "third")],
    )
    return _satellite(TRUTH, machine=machine), estimators


def _expected_by_mode(models: tuple[tuple[np.ndarray, np.ndarray], ...]) -> np.ndarray:
    counts = (FIRST_SWITCH, SECOND_SWITCH - FIRST_SWITCH, TICKS - SECOND_SWITCH + 1)
    return np.vstack(
        [np.tile(_expected_rate(model), (count, 1)) for model, count in zip(models, counts)]
    )


@pytest.mark.parametrize(("backend", "solver"), SINGLE_RUNS)
def test_each_table_entry_measures_through_its_own_model(backend: str, solver: str) -> None:
    satellite, estimators = _switching_satellite()
    fields = _run(
        satellite,
        backend,
        solver,
        estimator_models=[
            (estimators[0], _satellite(MODEL_A)),
            (estimators[1], _satellite(MODEL_B)),
            (estimators[2], _satellite(MODEL_C)),
        ],
    )
    modes = np.asarray(fields["adcs_mode"])[:, 0]
    expected_modes = (
        [0] * FIRST_SWITCH + [1] * (SECOND_SWITCH - FIRST_SWITCH) + [2] * (TICKS - SECOND_SWITCH + 1)
    )
    np.testing.assert_array_equal(modes, expected_modes)
    np.testing.assert_allclose(
        np.asarray(fields["estimated_rate"]),
        _expected_by_mode((MODEL_A, MODEL_B, MODEL_C)),
        rtol=0,
        atol=ATOL,
    )


@pytest.mark.parametrize(("backend", "solver"), SINGLE_RUNS)
@pytest.mark.parametrize("as_generator", [False, True], ids=["mapping", "generator"])
def test_unnamed_entries_take_the_model_satellite_and_none_is_the_truth(
    backend: str, solver: str, as_generator: bool
) -> None:
    """``model_satellite`` is the default; a pair overrides it, ``None`` means the plant."""
    satellite, estimators = _switching_satellite()
    overrides = {estimators[1]: _satellite(MODEL_C), estimators[2]: None}
    fields = _run(
        satellite,
        backend,
        solver,
        model_satellite=_satellite(MODEL_A),
        estimator_models=(pair for pair in overrides.items()) if as_generator else overrides,
    )
    np.testing.assert_allclose(
        np.asarray(fields["estimated_rate"]),
        _expected_by_mode((MODEL_A, MODEL_C, TRUTH)),
        rtol=0,
        atol=ATOL,
    )


@pytest.mark.parametrize("backend", ("C", "Rust"))
def test_constellation_model_applies_to_every_mode_estimator(backend: str) -> None:
    """The native constellation loops support mode switches even without a subsystem filter."""
    satellite, _ = _switching_satellite()
    result = simulate_constellation(
        satellite,
        Environment(planetary_body=Earth()),
        DynamicsConfig(forces=[], torques=[]),
        [_state(), _state()],
        _solver("rk4"),
        backend=backend,
        seed=1,
        resultsformat=ResultsFormat(N=1, estimated_rate=True),
        model_satellites=[_satellite(MODEL_C), None],
    )
    for name, model in (("sat_000", MODEL_C), ("sat_001", MODEL_A)):
        np.testing.assert_allclose(
            result.satellites[name].fields["estimated_rate"],
            np.tile(_expected_rate(model), (TICKS + 1, 1)),
            rtol=0,
            atol=ATOL,
        )


@pytest.mark.parametrize(("backend", "solver"), SINGLE_RUNS)
def test_models_equal_to_the_truth_change_nothing(backend: str, solver: str) -> None:
    """The satellite as its own model, a copy of it and per-entry copies give the same bits."""
    satellite, estimators = _switching_satellite()
    plain = _run(satellite, backend, solver, model_satellite=satellite)
    cases = (
        {"model_satellite": copy.deepcopy(satellite)},
        {"estimator_models": [(e, _satellite(TRUTH)) for e in estimators]},
        {"estimator_models": [(e, None) for e in estimators]},
        {"model_satellite": satellite, "estimator_models": [(estimators[1], None)]},
    )
    for models in cases:
        other = _run(satellite, backend, solver, **models)
        for name in ("estimated_attitude", "estimated_rate", "estimated_covariance", "adcs_mode"):
            assert np.array_equal(
                np.asarray(other[name]), np.asarray(plain[name]), equal_nan=True
            ), (name, sorted(models))


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_estimator_models_must_name_estimators_of_the_run(backend: str) -> None:
    satellite, estimators = _switching_satellite()
    with pytest.raises(ValueError, match="not adcs.estimator or the estimator of an ADCS mode"):
        _run(satellite, backend, "rk4", estimator_models=[(_mekf(), _satellite(MODEL_A))])
    with pytest.raises(ValueError, match="names the same estimator twice"):
        _run(
            satellite,
            backend,
            "rk4",
            estimator_models=[
                (estimators[0], _satellite(MODEL_A)),
                (estimators[0], _satellite(MODEL_B)),
            ],
        )
    two_gyroscopes = Satellite(
        SatelliteGeometry(4.0, INERTIA, []),
        ADCSSubsystem(sensors=[_gyroscope(MODEL_A), _gyroscope(MODEL_A)]),
    )
    with pytest.raises(ValueError, match="model_satellite has 2 sensors; the satellite has 1"):
        _run(satellite, backend, "rk4", estimator_models=[(estimators[0], two_gyroscopes)])


BACKENDS = ("Python", "C", "Rust")


class _Options(TypedDict):
    environment: Environment
    dynamics: DynamicsConfig
    backend: str
    resultsformat: ResultsFormat
    seed: int


def _options(backend: str) -> _Options:
    return _Options(
        environment=g.Environment(planetary_body=g.Earth()),
        dynamics=g.DynamicsConfig(),
        backend=backend,
        resultsformat=g.ResultsFormat(estimated_rate=True, gyroscope_reading=True),
        seed=1,
    )


def _check_member(member: SatelliteResult, model: tuple[np.ndarray, np.ndarray]) -> None:
    expected = _expected_rate(model)
    raw = _dcm(TRUTH[0]) @ W0 + TRUTH[1]
    np.testing.assert_allclose(
        member.fields["estimated_rate"], np.tile(expected, (TICKS + 1, 1)), rtol=0, atol=ATOL
    )
    np.testing.assert_allclose(
        member.fields["gyroscope_reading"][:, :3], np.tile(raw, (TICKS + 1, 1)), rtol=0, atol=ATOL
    )


@pytest.mark.parametrize(("backend", "solver"), SINGLE_RUNS)
def test_independent_overrides_for_broadcast_satellite(backend: str, solver: str) -> None:
    filter_ = _mekf()
    plant = _satellite(TRUTH, estimator=filter_)
    result = g.simulate_constellation(
        satellites=plant,
        states=[_state()] * 4,
        solver=_solver(solver),
        model_satellites=_satellite(MODEL_A),
        estimator_models=[
            None,
            {filter_: None},
            {filter_: _satellite(MODEL_C)},
            iter([(filter_, _satellite(MODEL_B))]),
        ],
        **_options(backend),
    )
    for member, model in zip(
        result.satellites.values(), (MODEL_A, TRUTH, MODEL_C, MODEL_B), strict=True
    ):
        _check_member(member, model)
    assert result.rerunnable
    for member, model in zip(
        result.rerun().satellites.values(), (MODEL_A, TRUTH, MODEL_C, MODEL_B), strict=True
    ):
        _check_member(member, model)


@pytest.mark.parametrize("backend", ("C", "Rust"))
def test_native_mode_uses_its_own_model(backend: str) -> None:
    plant, estimators = _switching_satellite()
    result = g.simulate_constellation(
        satellites=plant,
        states=[_state()] * 2,
        solver=_solver("rk4"),
        model_satellites=_satellite(MODEL_A),
        estimator_models=[None, {estimators[1]: _satellite(MODEL_C), estimators[2]: None}],
        **_options(backend),
    )
    _check_member(result.satellites["sat_000"], MODEL_A)
    np.testing.assert_allclose(
        result.satellites["sat_001"].fields["estimated_rate"],
        _expected_by_mode((MODEL_A, MODEL_C, TRUTH)),
        rtol=0,
        atol=ATOL,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_wrong_member_and_length_fail_before_any_run(backend: str) -> None:
    first = _satellite(TRUTH, estimator=_mekf())
    second = _satellite(TRUTH, estimator=_mekf())
    for invalid, reason in (
        ([None], "2 estimator_models"),
        ([None, {first.adcs.estimator: None}], "not adcs.estimator"),
        ([None, [(second.adcs.estimator, None)] * 2], "twice"),
    ):
        with pytest.raises(ValueError, match=reason):
            g.simulate_constellation(
                satellites=[first, second],
                states=[_state()] * 2,
                solver=_solver("rk4"),
                estimator_models=invalid,
                **_options(backend),
            )
        with pytest.raises(ValueError, match=reason):
            g.simulate_mc(
                satellite=[first, second],
                state=[_state()] * 2,
                solver=_solver("rk4"),
                mc_config=g.MCConfig(mass=lambda rng: pytest.fail("drawn before validation")),
                estimator_models=invalid,
                n_runs=1,
                **_options(backend),
            )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("fleet", [False, True])
def test_copied_estimators_rebind_in_workers(backend: str, fleet: bool) -> None:
    filter_ = _mekf()
    plant = _satellite(TRUTH, estimator=filter_)
    pairs = iter([(filter_, _satellite(MODEL_C))])
    options: dict[str, Any] = (
        {"model_satellites": _satellite(MODEL_A), "estimator_models": [pairs, {filter_: None}]}
        if fleet
        else {"model_satellite": _satellite(MODEL_A), "estimator_models": pairs}
    )
    result = g.simulate_mc(
        satellite=plant,
        state=[_state()] * 2 if fleet else _state(),
        solver=_solver("rk4"),
        mc_config=g.MCConfig(estimator_rate=lambda _: np.zeros(3)),
        n_runs=2,
        max_workers=2,
        **options,
        **_options(backend),
    )
    assert not result.failures, result.failures
    for i in range(2):
        _check_member(result[i].satellites["sat_000"], MODEL_C)
        if fleet:
            _check_member(result[i].satellites["sat_001"], TRUTH)


def test_python_mode_override_fails_instead_of_silently_ignoring_it():
    plant, estimators = _switching_satellite()
    with pytest.raises(NotImplementedError, match="per-mode estimator switching"):
        g.simulate_constellation(
            satellites=plant,
            states=[_state()],
            solver=_solver("rk4"),
            estimator_models=[{estimators[1]: _satellite(MODEL_C)}],
            **_options("Python"),
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_empty_maps_still_replay(backend: str) -> None:
    result = g.simulate_constellation(
        satellites=_satellite(TRUTH, estimator=_mekf()),
        states=[_state()] * 2,
        solver=_solver("rk4"),
        estimator_models=[None, {}],
        **_options(backend),
    )
    assert result.rerunnable
    _check_member(result.rerun().satellites["sat_001"], MODEL_A)


@pytest.mark.parametrize("backend", BACKENDS)
def test_custom_draw_replacing_the_filter_is_reported(backend: str) -> None:
    def remove_filter(
        rng: np.random.Generator, satellite: Satellite, dynamics: DynamicsConfig, state: State
    ) -> tuple[Satellite, DynamicsConfig, State]:
        satellite.adcs.estimator = None
        return satellite, dynamics, state

    filter_ = _mekf()
    result = g.simulate_mc(
        satellite=_satellite(TRUTH, estimator=filter_),
        state=_state(),
        solver=_solver("rk4"),
        mc_config=g.MCConfig(custom=remove_filter),
        n_runs=1,
        estimator_models={filter_: _satellite(MODEL_C)},
        **_options(backend),
    )
    assert result.failures is not None and len(result.failures) == 1
    assert "estimator_models target changed" in result.failures[0]["message"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_calibrating_one_filter_does_not_reveal_the_drawn_dipole(backend: str) -> None:
    from GenADCS.backends.python.dynamics import StaticResidualDipoleModel

    filter_ = g.AttitudeMEKF(
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.zeros(3),
        np.eye(6) * 1e-6,
        0.0,
        disturbance_torques=("residual_dipole",),
    )
    plant = g.Satellite(
        g.SatelliteGeometry(4.0, np.diag([0.08, 0.06, 0.05])),
        g.ADCSSubsystem(estimator=filter_, N=1),
    )
    result = g.simulate_mc(
        plant,
        g.Environment(magnetic_field=g.IGRF14()),
        g.DynamicsConfig(torques=[StaticResidualDipoleModel(np.zeros(3))]),
        _state(),
        g.CoupledSolver(g.CoupledRK4Propagator(0.01), tf=0.01, progress=False),
        g.MCConfig(residual_dipole=lambda _: [1.0, 0.0, 0.0]),
        n_runs=1,
        estimator_models={filter_: None},
        onboard_inputs=g.OnboardInputs(orbit="ideal"),
        backend=backend,
        resultsformat=g.ResultsFormat(estimated_rate=True, satellite_rate=True),
    )
    assert not result.failures, result.failures
    member = result[0].satellites["sat_000"]
    np.testing.assert_array_equal(member.fields["estimated_rate"][-1], np.zeros(3))
    assert np.linalg.norm(member.fields["satellite_rate"][-1] - W0) > 1e-6


@pytest.mark.parametrize("backend", BACKENDS)
def test_mc_preserves_overrides_by_mode_after_deep_copy(backend: str) -> None:
    plant, estimators = _switching_satellite()

    def draw(
        rng: np.random.Generator, satellite: Satellite, dynamics: DynamicsConfig, state: State
    ) -> tuple[Satellite, DynamicsConfig, State]:
        return satellite, dynamics, state

    result = g.simulate_mc(
        satellite=plant,
        state=_state(),
        solver=_solver("rk4"),
        mc_config=g.MCConfig(custom=draw),
        n_runs=1,
        model_satellite=_satellite(MODEL_A),
        estimator_models=[(estimators[1], _satellite(MODEL_B)), (estimators[2], None)],
        **_options(backend),
    )
    assert not result.failures, result.failures
    np.testing.assert_allclose(
        result[0].satellites["sat_000"].fields["estimated_rate"],
        _expected_by_mode((MODEL_A, MODEL_B, TRUTH)),
        rtol=0,
        atol=ATOL,
    )
