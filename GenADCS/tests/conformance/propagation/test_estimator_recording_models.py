"""Requested bias histories must follow the hardware used by each filter."""

from typing import Any, cast
from unittest.mock import patch

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AttitudeMEKF,
    AugmentedAttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Sensor

BACKENDS = ("Python", "C", "Rust")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _satellite(bias: bool, estimator: Any = None) -> g.Satellite:
    gyro = Gyroscope(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        10.0,
        np.eye(3) * 1e-6,
        np.zeros(3),
        estimate_bias=bias,
    )
    return g.Satellite(
        g.SatelliteGeometry(4.0, np.eye(3)),
        g.ADCSSubsystem(sensors=cast(list[Sensor], [gyro]), estimator=estimator, N=1),
    )


def _filter(bias: bool, record: tuple[str, ...] = ()) -> AugmentedAttitudeMEKF:
    return AugmentedAttitudeMEKF(
        IDENTITY, np.zeros(3), np.eye(9 if bias else 6) * 1e-4, 1e-8, record=record
    )


def _state() -> g.State:
    return g.State(
        g.AttitudeState(IDENTITY, np.array([0.01, -0.02, 0.03])),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2460442.75),
    )


def _solver(kind: str) -> Any:
    if kind == "split":
        return g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(0.1)),
            attitude=g.AttitudeSolver(g.RK4AttitudePropagator(0.1)),
            tf=0.2,
            progress=False,
        )
    method = g.CoupledDOP853Propagator if kind == "dop853" else g.CoupledRK4Propagator
    return g.CoupledSolver(method(0.1), tf=0.2, progress=False)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("source", ("default", "override", "truth"))
@pytest.mark.parametrize("bias", (True, False))
def test_only_the_effective_model_supplies_bias_states(
    backend: str, source: str, bias: bool
) -> None:
    est = _filter(bias)
    plant = _satellite(bias if source == "truth" else not bias, est)
    model = _satellite(bias if source == "default" else not bias)
    overrides = None
    if source != "default":
        overrides = iter([(est, None if source == "truth" else _satellite(bias))])

    def run() -> g.SimulationResult:
        return g.simulate(
            plant,
            g.Environment(),
            g.DynamicsConfig(),
            _state(),
            _solver("rk4"),
            backend=backend,
            model_satellite=model,
            estimator_models=overrides,
            resultsformat=g.ResultsFormat(estimated_sensor_biases=True, gyroscope_reading=True),
        )

    if bias:
        fields = run().satellites["sat_000"].fields
        # At t=0 the rate and bias have equal prior variance and covariance with the gyro.
        expected = fields["gyroscope_reading"][0] * 1e-4 / (2e-4 + 1e-6)
        np.testing.assert_allclose(fields["estimated_sensor_biases"][0], expected, atol=1e-12)
    else:
        with pytest.raises(ValueError, match="estimated_sensor_biases.*estimate_bias=True"):
            run()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bias", (True, False))
def test_biases_must_belong_to_the_augmented_mode(backend: str, bias: bool) -> None:
    plain = AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-4, 1e-8, record=("estimated_rate",))
    aug = _filter(bias, ("estimated_sensor_biases",))
    plant = _satellite(not bias, plain)
    plant.adcs.state_machine = ADCSStateMachine(
        initial="coast",
        modes=[ADCSMode("coast"), ADCSMode("estimate", estimator=aug)],
        timeline=[(0.1, "estimate")],
    )

    def run() -> g.SimulationResult:
        return g.simulate(
            plant,
            g.Environment(),
            g.DynamicsConfig(),
            _state(),
            _solver("rk4"),
            backend=backend,
            estimator_models=[(aug, _satellite(bias))],
        )

    if bias:
        fields = run().satellites["sat_000"].fields
        assert np.isfinite(fields["estimated_rate"]).all()
        assert np.isnan(fields["estimated_sensor_biases"][0]).all()
        assert np.isfinite(fields["estimated_sensor_biases"][1:]).all()
    else:
        # The plain filter sees a sensor marked estimate_bias=True.
        with pytest.raises(ValueError, match="estimated_sensor_biases.*estimate_bias=True"):
            run()


@pytest.mark.parametrize("backend", BACKENDS)
def test_constellation_rejects_bias_free_model_despite_plant_flag(backend: str) -> None:
    plant = _satellite(True, _filter(False, ("estimated_sensor_biases",)))
    with pytest.raises(ValueError, match="estimated_sensor_biases.*estimate_bias=True"):
        g.simulate_constellation(
            plant,
            g.Environment(),
            g.DynamicsConfig(),
            [_state(), _state()],
            _solver("rk4"),
            backend=backend,
            model_satellites=_satellite(False),
        )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ("rk4", "split", "dop853"))
@pytest.mark.parametrize("separate_model", (False, True))
def test_fleet_allows_different_bias_widths(backend: str, kind: str, separate_model: bool) -> None:
    # A mode can request a history shared with a zero-width member. An
    # explicit format must also work when no model satellite is supplied.
    est = _filter(True, ("estimated_sensor_biases",) if separate_model else ())
    second = _satellite(not separate_model)
    if backend == "Python":
        second.adcs.estimator = est
    else:
        second.adcs.state_machine = ADCSStateMachine(
            initial="estimate", modes=[ADCSMode("estimate", estimator=est)]
        )
    sats = [_satellite(False, _filter(False)), second]
    fmt = g.ResultsFormat(estimated_sensor_biases=not separate_model)
    result = g.simulate_constellation(
        sats,
        g.Environment(),
        g.DynamicsConfig(),
        [_state(), _state()],
        _solver(kind),
        backend=backend,
        model_satellites=[None, _satellite(True)] if separate_model else None,
        resultsformat=fmt,
    )
    assert result.satellites["sat_000"].fields["estimated_sensor_biases"].shape == (3, 0)
    assert result.satellites["sat_001"].fields["estimated_sensor_biases"].shape == (3, 3)
    if not separate_model:
        replay = result.rerun()
        for key, sat in result.satellites.items():
            np.testing.assert_array_equal(
                sat.fields["estimated_sensor_biases"],
                replay.satellites[key].fields["estimated_sensor_biases"],
            )
        # Reusing a member outside the fleet cannot inherit the shared request policy.
        with pytest.raises(ValueError, match="estimated_sensor_biases.*estimate_bias=True"):
            g.simulate(
                sats[0],
                g.Environment(),
                g.DynamicsConfig(),
                _state(),
                _solver(kind),
                backend=backend,
                resultsformat=fmt,
            )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ("rk4", "split", "dop853"))
@pytest.mark.parametrize("missing", ("bias", "augmented", "filter"))
def test_fleet_checks_effective_bias_states_before_start(
    backend: str, kind: str, missing: str
) -> None:
    first = _satellite(True, _filter(missing != "bias", ("estimated_sensor_biases",)))
    second = _satellite(False)
    if missing == "bias":
        second.adcs.estimator = _filter(False)
    elif missing == "augmented":
        second.adcs.estimator = AttitudeMEKF(IDENTITY, np.zeros(3), 1e-4 * np.eye(6), 1e-8)
    package = {"C": "cpp", "Rust": "rust", "Python": "python"}[backend]
    hook = "simulate"
    if kind == "rk4":
        hook = "sample_sensors" if backend == "Python" else "_integrate_rk4"
    with patch(
        f"GenADCS.backends.{package}.simulate_constellation.{hook}",
        side_effect=AssertionError("a member started before validation"),
    ) as launch:
        with pytest.raises(
            ValueError, match="estimated_sensor_biases requires an augmented estimator"
        ):
            g.simulate_constellation(
                [first, second],
                g.Environment(),
                g.DynamicsConfig(),
                [_state(), _state()],
                _solver(kind),
                backend=backend,
                model_satellites=[_satellite(missing != "bias"), None],
            )
        launch.assert_not_called()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ("rk4", "dop853", "split"))
@pytest.mark.parametrize("bias", (True, False))
@pytest.mark.parametrize("use_plant", (False, True))
def test_fleet_bias_fields_follow_the_filter_override(
    backend: str, kind: str, bias: bool, use_plant: bool
) -> None:
    # The filter either names the plant explicitly or supplies its own
    # hardware. Both override the opposite setting on the member's model.
    est = _filter(bias, ("estimated_sensor_biases",))
    first = _satellite(bias if use_plant else not bias, est)
    override = None if use_plant else _satellite(bias)

    def run() -> g.SimulationResult:
        return g.simulate_constellation(
            [first, _satellite(False, _filter(False))],
            g.Environment(),
            g.DynamicsConfig(),
            [_state(), _state()],
            _solver(kind),
            backend=backend,
            model_satellites=[_satellite(not bias), None],
            estimator_models=[[(est, override)], None],
            resultsformat=g.ResultsFormat(gyroscope_reading=True),
        )

    if not bias:
        with pytest.raises(ValueError, match="estimated_sensor_biases.*estimate_bias=True"):
            run()
        return
    result = run()
    fields = result.satellites["sat_000"].fields
    # Initial priors are independent, with 1e-4 variance each in rate and bias.
    expected = fields["gyroscope_reading"][0] * 1e-4 / (2e-4 + 1e-6)
    np.testing.assert_allclose(fields["estimated_sensor_biases"][0], expected, atol=1e-12)
    assert result.satellites["sat_001"].fields["estimated_sensor_biases"].shape == (3, 0)
