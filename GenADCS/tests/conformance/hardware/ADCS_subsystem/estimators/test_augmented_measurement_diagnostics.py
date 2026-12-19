"""Public diagnostics from the last accepted augmented correction."""

from typing import Any

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    ADCSSubsystem,
    DynamicsConfig,
    Environment,
    OnboardInputs,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    FineEarthSensor,
    Gyroscope,
    Magnetometer,
)
from GenADCS.tests.conformance.hardware.ADCS_subsystem.estimators.plain_ukf_simulate_scenarios import (
    BACKENDS,
    IDENTITY,
    _solver,
    _state,
)

FILTERS = (AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF)
MEASUREMENTS = (
    "measurement_innovation",
    "measurement_innovation_covariance",
    "normalized_innovation_squared",
    "measurement_residual",
    "kalman_gain",
)
RATE = np.array([0.01, -0.02, 0.03])


def _run(
    backend: str, cls: Any, solver: str, diagnostics: bool, two: bool,
    *, output_every: int = 1, tf: float = 0.5,
) -> dict[str, np.ndarray]:
    noise = np.array([[3.0, 1.0, 0.0], [1.0, 5.0, -1.0], [0.0, -1.0, 7.0]]) * 1e-6
    gyros = [
        Gyroscope(
            np.zeros(3), IDENTITY, IDENTITY, 1.0, noise, np.zeros(3), estimate_bias=True
        )
    ]
    if two:
        gyros.append(
            Gyroscope(
                np.zeros(3), IDENTITY, IDENTITY, 1.0, 2e-6 * np.eye(3), np.zeros(3)
            )
        )
    estimator = cls(
        IDENTITY,
        np.zeros(3),
        np.diag([1e-3] * 3 + [1e-4, 2e-4, 3e-4] + [1e-6] * 3),
        0.0,
        initial_sensor_bias=np.zeros(3),
    )
    result = simulate(
        Satellite(
            SatelliteGeometry(4.0, np.eye(3)),
            ADCSSubsystem(sensors=gyros, estimator=estimator, N=2),
        ),
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        _state(RATE),
        _solver(solver, 0.25, tf),
        backend=backend,
        seed=101,
        resultsformat=ResultsFormat(
            N=output_every,
            gyroscope_reading=True,
            estimated_rate=True,
            estimated_attitude=True,
            estimated_sensor_biases=True,
            estimated_covariance=True,
            normalized_estimation_error_squared=True,
            **{key: diagnostics for key in MEASUREMENTS},
        ),
    )
    return result.satellites["sat_000"].fields


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("cls", FILTERS)
@pytest.mark.parametrize("solver,two", [("rk4", False), ("split", True)])
def test_augmented_gyro_diagnostics(
    backend: str, cls: Any, solver: str, two: bool
) -> None:
    """Independent linear Gaussian update for rate and a three-axis gyro bias."""
    fields = _run(backend, cls, solver, True, two)
    control = _run(backend, cls, solver, False, two)
    for key in (
        "estimated_rate",
        "estimated_attitude",
        "estimated_sensor_biases",
        "estimated_covariance",
    ):
        np.testing.assert_array_equal(fields[key], control[key])
    eye = np.eye(3)
    mean = np.zeros(6)
    p = np.diag([1e-4, 2e-4, 3e-4, 1e-6, 1e-6, 1e-6])
    # Rate and bias remain constant between updates for this spherical body.
    for row in (0, 2):
        for i, z in enumerate(fields["gyroscope_reading"][row].reshape(-1, 3)):
            h = np.hstack((eye, eye if i == 0 else np.zeros((3, 3))))
            r = (
                np.array([[3, 1, 0], [1, 5, -1], [0, -1, 7]]) if i == 0 else 2 * eye
            ) * 1e-6
            innovation = z - h @ mean
            s = h @ p @ h.T + r
            k = np.linalg.solve(s, h @ p).T
            mean += k @ innovation
            p -= k @ s @ k.T
        expected = (
            innovation,
            s.ravel(),
            np.array([innovation @ np.linalg.solve(s, innovation)]),
            z - h @ mean,
        )
        for key, value in zip(MEASUREMENTS[:4], expected):
            np.testing.assert_allclose(fields[key][row], value, rtol=5e-9, atol=1e-12)
        gain = fields["kalman_gain"][row].reshape(6, 3)
        np.testing.assert_allclose(gain[3:], k[:3], rtol=5e-9, atol=1e-12)
        if row == 0:
            np.testing.assert_allclose(gain[:3], 0.0, atol=1e-12)
    for key in MEASUREMENTS:
        assert np.isnan(fields[key][1]).all(), key


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("cls", FILTERS)
def test_augmented_bearing_padding(backend: str, cls: Any) -> None:
    """An Earth bearing has only two angles, even in an augmented state."""
    mount = np.array([1.0, 0.0, 1.0, 0.0]) / np.sqrt(2.0)
    sensor = FineEarthSensor(
        np.zeros(3),
        mount,
        IDENTITY,
        np.eye(2) * 1e-6,
        np.zeros(2),
        np.deg2rad([60.0, 60.0]),
    )
    estimator = cls(IDENTITY, np.zeros(3), np.eye(6) * 1e-4, 0.0)
    run = simulate(
        Satellite(
            SatelliteGeometry(4.0, np.eye(3)),
            ADCSSubsystem(sensors=[sensor], estimator=estimator),
        ),
        Environment(ephemeris=DE421()),
        DynamicsConfig(forces=[], torques=[]),
        _state(RATE),
        _solver("rk4", 0.25, 0.0),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        seed=101,
        resultsformat=ResultsFormat(**{key: True for key in MEASUREMENTS}),
    ).satellites["sat_000"]
    for key in ("measurement_innovation", "measurement_residual"):
        z = run.fields[key][0]
        assert np.isfinite(z[:2]).all() and np.isnan(z[2])
    for key in ("measurement_innovation_covariance", "kalman_gain"):
        value = run.fields[key][0].reshape(-1, 3)
        width = 2 if key == "measurement_innovation_covariance" else 6
        assert np.isfinite(value[:width, :2]).all()
        assert np.isnan(value[:, 2]).all() and np.isnan(value[width:]).all()
    s = run.fields["measurement_innovation_covariance"][0].reshape(3, 3)[:2, :2]
    innovation = run.fields["measurement_innovation"][0, :2]
    np.testing.assert_allclose(
        run.fields["normalized_innovation_squared"][0, 0],
        innovation @ np.linalg.solve(s, innovation),
        rtol=1e-10,
        atol=1e-12,
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("estimate_bias", (False, True))
def test_augmented_mekf_reports_three_axis_magnetic_statistics(
    backend: str, estimate_bias: bool
) -> None:
    """Compare the recorded quantities to a full 3D solve with radial noise."""
    noise = np.array([[3, 1, 0], [1, 4, 1], [0, 1, 6]]) * 1e-14
    bias = np.array([2e-8, -1e-8, 3e-8])
    sensor = Magnetometer(
        np.zeros(3), IDENTITY, IDENTITY, 1e-3, noise, bias, estimate_bias=estimate_bias
    )
    p = np.diag([1e-4] * 3 + [1e-6] * 3 + ([1e-14] * 3 if estimate_bias else []))
    estimator = AugmentedAttitudeMEKF(
        IDENTITY,
        np.zeros(3),
        p.copy(),
        0.0,
        initial_sensor_bias=bias.copy() if estimate_bias else None,
    )
    satellite = Satellite(
        SatelliteGeometry(4.0, np.eye(3)),
        ADCSSubsystem(sensors=[sensor], estimator=estimator),
    )
    run = (
        simulate(
            satellite,
            Environment(magnetic_field=IGRF14()),
            DynamicsConfig(forces=[], torques=[]),
            _state(RATE),
            _solver("rk4", 0.25, 0.0),
            onboard_inputs=OnboardInputs(orbit="ideal"),
            backend=backend,
            seed=101,
            model_satellite=satellite,
            resultsformat=ResultsFormat(
                magnetometer_reading=True,
                magnetic_field=True,
                **{key: True for key in MEASUREMENTS},
            ),
        )
        .satellites["sat_000"]
        .fields
    )
    x, y, z = run["magnetic_field"][0]
    h = np.zeros((3, len(p)))
    # The left perturbation rotates the vector by delta x B = -[B]x delta.
    h[:, :3] = [[0, z, -y], [-z, 0, x], [y, -x, 0]]
    if estimate_bias:
        h[:, 6:] = np.eye(3)
    r = run["magnetometer_reading"][0] - run["magnetic_field"][0] - bias
    s = h @ p @ h.T + noise
    k = np.linalg.solve(s, h @ p).T
    np.testing.assert_allclose(run["measurement_innovation"][0], r, atol=1e-16)
    np.testing.assert_allclose(
        run["measurement_innovation_covariance"][0].reshape(3, 3), s, atol=1e-21
    )
    np.testing.assert_allclose(
        run["kalman_gain"][0].reshape(6, 3), k[:6], atol=1e-4, rtol=2e-7
    )
    np.testing.assert_allclose(
        run["measurement_residual"][0], r - h @ k @ r, atol=1e-14
    )
    np.testing.assert_allclose(
        run["normalized_innovation_squared"][0, 0], r @ np.linalg.solve(s, r), rtol=1e-7
    )


@pytest.mark.parametrize("solver", ("rk4", "dop853", "split"))
@pytest.mark.parametrize("cls", FILTERS)
def test_sparse_augmented_diagnostics_record_sensor_intersections(
    solver: str, cls: Any
) -> None:
    """Sampling every 2 steps and saving every 5 coincide only at 0, 10 and 20."""
    fields = _run("Python", cls, solver, True, False, output_every=5, tf=5.0)
    dense = _run("Python", cls, solver, True, False, tf=5.0)
    for field in (*MEASUREMENTS, "normalized_estimation_error_squared"):
        assert np.isfinite(fields[field][::2].reshape(3, -1)[:, 0]).all()
        assert np.isnan(fields[field][1::2]).all()
        np.testing.assert_array_equal(fields[field], dense[field][::5])
