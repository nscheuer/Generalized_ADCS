"""Requested bias histories must follow the hardware used by each filter."""

from typing import Any, cast

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.dynamics import ProjectedAreaDragTorqueModel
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
@pytest.mark.parametrize("kind", ("rk4", "split", "dop853"))
def test_mode_record_is_added_to_the_requested_format(backend: str, kind: str) -> None:
    est = _filter(
        True, ("estimated_sensor_biases", "estimated_rate", "estimated_rate_covariance")
    )
    plant = _satellite(True)
    plant.adcs.state_machine = ADCSStateMachine(
        initial="estimate", modes=[ADCSMode("estimate", estimator=est)]
    )
    fmt = g.ResultsFormat(gyroscope_reading=True, N=2)
    sat = g.simulate(
        plant,
        g.Environment(),
        g.DynamicsConfig(),
        _state(),
        _solver(kind),
        backend=backend,
        resultsformat=fmt,
    ).satellites["sat_000"]
    # At t=0 gyro = rate + bias + noise. Both independent prior variances are 1e-4.
    gain = 1e-4 / (2e-4 + 1e-6)
    expected = gain * sat.fields["gyroscope_reading"][0]
    np.testing.assert_allclose(
        sat.fields["estimated_rate"][0], expected, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        sat.fields["estimated_sensor_biases"][0], expected, atol=1e-12, rtol=0
    )
    covariance = sat.fields["estimated_rate_covariance"][0].reshape(3, 3)
    np.testing.assert_allclose(
        covariance, (1 - gain) * 1e-4 * np.eye(3), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(sat.times_s, [0.0, 0.2])
    assert not fmt.estimated_sensor_biases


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
            resultsformat=g.ResultsFormat(estimated_sensor_biases=True),
        )

    if bias:
        assert run().satellites["sat_000"].fields["estimated_sensor_biases"].shape == (
            3,
            3,
        )
    else:
        with pytest.raises(
            ValueError, match="estimated_sensor_biases.*estimate_bias=True"
        ):
            run()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bias", (True, False))
def test_biases_must_belong_to_the_augmented_mode(backend: str, bias: bool) -> None:
    plain = AttitudeMEKF(
        IDENTITY, np.zeros(3), np.eye(6) * 1e-4, 1e-8, record=("estimated_rate",)
    )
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
        with pytest.raises(
            ValueError, match="estimated_sensor_biases.*estimate_bias=True"
        ):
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


@pytest.mark.parametrize(
    ("backend", "kind"),
    [
        ("Python", "rk4"),
        *((b, k) for b in ("C", "Rust") for k in ("rk4", "split", "dop853")),
    ],
)
def test_fleet_allows_different_bias_widths(backend: str, kind: str) -> None:
    # Only the second model has a bias to estimate. Both plants have the flag off.
    est = _filter(True, ("estimated_sensor_biases",))
    if backend == "Python":
        # Python constellations support only the subsystem estimator.
        second = _satellite(False, est)
    else:
        second = _satellite(False)
        second.adcs.state_machine = ADCSStateMachine(
            initial="estimate", modes=[ADCSMode("estimate", estimator=est)]
        )
    sats = [_satellite(False, _filter(False)), second]
    result = g.simulate_constellation(
        sats,
        g.Environment(),
        g.DynamicsConfig(),
        [_state(), _state()],
        _solver(kind),
        backend=backend,
        model_satellites=[None, _satellite(True)],
    )
    assert result.satellites["sat_000"].fields["estimated_sensor_biases"].shape == (
        3,
        0,
    )
    assert result.satellites["sat_001"].fields["estimated_sensor_biases"].shape == (
        3,
        3,
    )


@pytest.mark.parametrize("backend", ("C", "Rust"))
@pytest.mark.parametrize("kind", ("split", "dop853"))
def test_native_fleet_warns_once_on_fallback(backend: str, kind: str) -> None:
    """The constellation has already checked the shared weather record."""
    plant = _satellite(False)
    weather = g.SpaceWeather.from_arrays(
        2460439.5, [240.0], [230.0], [180.0], estimated=[False]
    )
    env = g.Environment(atmosphere=g.NRLMSISE00(space_weather=weather))
    dynamics = g.DynamicsConfig(torques=[ProjectedAreaDragTorqueModel(plant.geometry)])
    with pytest.warns(UserWarning, match="space-weather record covers") as caught:
        g.simulate_constellation(
            plant, env, dynamics, [_state(), _state()], _solver(kind), backend=backend
        )
    assert sum("space-weather record covers" in str(w.message) for w in caught) == 1
