"""``sensor_biases`` is the bias that each backend put in the readings."""

import warnings
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.bias.linear_drift import LinearDrift
from GenADCS.backends.python.bias.random_walk_bias import RandomWalkBias
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AugmentedAttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    GNSS,
    Accelerometer,
    AutonomousStarTracker,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.shared.plotting import EstimatedBiasPlot
from GenADCS.backends.shared.simulationresult import SimulationResult

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)
TINY = 1e-32  # noise variance; it must be positive
every_backend = pytest.mark.parametrize("backend", ("Python", "C", "Rust"))


def _satellite(every: int = 2, gyroscope_bias: Any = None) -> Satellite:
    """Sensors with negligible noise, so that reading minus clean value is the bias."""
    if gyroscope_bias is None:
        gyroscope_bias = RandomWalkBias(1e-3, initial_value=2e-3)
    sensors = [
        Gyroscope(ZERO, IDENTITY, IDENTITY, 5.0, TINY * np.eye(3), gyroscope_bias, True),
        Magnetometer(ZERO, IDENTITY, IDENTITY, 1e-3, TINY * np.eye(3), LinearDrift(1e-7)),
        AutonomousStarTracker(ZERO, IDENTITY, IDENTITY, np.pi, 1e-8 * np.eye(3), np.ones(3)),
        GNSS(TINY * np.eye(6), np.arange(6.0)),
        Accelerometer(ZERO, IDENTITY, IDENTITY, 60.0, TINY * np.eye(3), np.full(3, 1e-4)),
    ]
    estimator = AugmentedAttitudeMEKF(
        quaternion=IDENTITY,
        rate=ZERO,
        covariance=1e-3 * np.eye(9),
        acceleration_psd=1e-8,
        sensor_bias_psd=1e-8,
    )
    return Satellite(
        SatelliteGeometry(4.0, np.diag([0.04, 0.05, 0.03])),
        ADCSSubsystem(sensors=sensors, estimator=estimator, N=every),
    )


def _run(
    backend: str, satellite: Satellite, every: int = 1, record: bool = True, members: int = 1
) -> SimulationResult:
    state = State(
        AttitudeState(IDENTITY, np.array([0.01, -0.02, 0.005])),
        OrbitalState.from_cartesian([7.0e6, 0.0, 0.0], [0.0, 5300.0, 5300.0], 2_461_000.5),
    )
    arguments: tuple[Any, ...] = (
        Environment(magnetic_field=IGRF14(), ephemeris=DE421()),
        DynamicsConfig(forces=[], torques=[]),
        state if members == 1 else [state] * members,
        CoupledSolver(CoupledRK4Propagator(0.1), tf=2.0, progress=False),
    )
    fields = ResultsFormat(
        N=every,
        gyroscope_clean=True,
        gyroscope_reading=True,
        magnetometer_clean=True,
        magnetometer_reading=True,
        gnss_clean=True,
        gnss_reading=True,
        accelerometer_clean=True,
        accelerometer_reading=True,
        estimated_sensor_biases=True,
        sensor_biases=record,
    )
    run = simulate if members == 1 else simulate_constellation
    # Isolate sensor errors with a known orbit for magnetic references.
    return run(
        satellite,
        *arguments,
        backend=backend,
        resultsformat=fields,
        seed=11,
        onboard_inputs=OnboardInputs(orbit="ideal"),
    )


def _check(fields: dict[str, np.ndarray]) -> None:
    recorded = fields["sensor_biases"]
    columns = {
        "gyroscope": slice(0, 3),
        "magnetometer": slice(3, 6),
        "gnss": slice(9, 15),
        "accelerometer": slice(15, 18),
    }
    assert recorded.shape[1] == 18
    assert not np.any(recorded[:, 6:9])  # a star tracker applies no bias
    for name, column in columns.items():
        applied = fields[name + "_reading"] - fields[name + "_clean"]
        seen = np.isfinite(applied).all(axis=1)
        assert seen.sum() >= 2
        np.testing.assert_allclose(recorded[seen, column], applied[seen], rtol=1e-6, atol=1e-13)
    assert np.ptp(recorded[:, 0]) > 1e-4


@every_backend
@pytest.mark.parametrize("every", (1, 4))
def test_the_field_is_the_bias_in_the_readings(every: int, backend: str) -> None:
    _check(_run(backend, _satellite(), every).satellites["sat_000"].fields)


@every_backend
def test_constellation_members_have_their_own_bias(backend: str) -> None:
    members = _run(backend, _satellite(), members=2).satellites
    for member in members.values():
        _check(member.fields)
    first, second = (member.fields["sensor_biases"] for member in members.values())
    assert not np.array_equal(first[-1], second[-1])


def test_the_bias_is_held_between_adcs_ticks() -> None:
    biases = _run("Python", _satellite(every=3)).satellites["sat_000"].fields["sensor_biases"]
    changed = np.flatnonzero(np.any(np.diff(biases, axis=0) != 0.0, axis=1)) + 1
    np.testing.assert_array_equal(changed, np.arange(3, 21, 3))


def _drawn(result: SimulationResult) -> dict[str, np.ndarray]:
    figure, axes = plt.subplots()
    estimated: Any = EstimatedBiasPlot()
    estimated.draw(axes, [result], "single")
    lines = {str(line.get_label()): np.asarray(line.get_ydata()) for line in axes.get_lines()}
    plt.close(figure)
    return lines


def test_the_plot_draws_the_recorded_bias() -> None:
    result = _run("Python", _satellite())
    recorded = result.satellites["sat_000"].fields["sensor_biases"]
    np.testing.assert_array_equal(_drawn(result)["Gyroscope x (real)"], recorded[:, 0])


def test_the_plot_leaves_out_a_changing_bias_that_was_not_recorded() -> None:
    result = _run("Python", _satellite(), record=False)
    with pytest.warns(UserWarning, match=r"Gyroscope\[0\] changes.*sensor_biases=True"):
        lines = _drawn(result)
    assert not any("(real)" in label for label in lines)


def test_the_plot_draws_a_constant_bias_without_the_field() -> None:
    result = _run("Python", _satellite(gyroscope_bias=np.full(3, 2e-3)), record=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        real = _drawn(result)["Gyroscope x (real)"]
    np.testing.assert_array_equal(real, 2e-3)
