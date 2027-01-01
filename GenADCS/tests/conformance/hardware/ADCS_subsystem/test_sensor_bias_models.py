"""Sensor bias models through ``simulate()`` on every backend, against closed forms.

The recorded ``*_clean`` value is the ideal measurement ``h`` and ``*_reading``
is what the sensor reports, so with negligible noise ``reading - clean`` is the
truth bias ``b`` plus the scale-factor term ``f h``.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    DE421,
    IGRF14,
    AttitudeSolver,
    AttitudeState,
    Bias,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
    FixedBias,
    KeplerianOrbitalPropagator,
    LinearDrift,
    OrbitalSolver,
    OrbitalState,
    RandomWalkBias,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    ScaleFactorError,
    Solver,
    State,
    simulate,
    simulate_constellation,
)
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_mekf import (
    AttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    GNSS,
    Accelerometer,
    CoarseSunSensor,
    FineEarthSensor,
    FineSunSensor,
    Gyroscope,
    Magnetometer,
)

BACKENDS = ("Python", "C", "Rust")
SOLVERS = ("rk4", "dop853", "separate")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)
DT = 0.5  # integration step, s
EVERY = 2  # sensor tick every EVERY steps: 1 s
QUIET = 1e-24  # noise variance; 1e-12 (1 sigma) is far below every tolerance


def _gyro(bias: object, limit: float = 10.0) -> Gyroscope:
    return Gyroscope(ZERO, IDENTITY, IDENTITY, limit, np.eye(3) * QUIET, bias)


def _solver(kind: str, tf: float):
    if kind == "rk4":
        return CoupledSolver(CoupledRK4Propagator(dt=DT), tf=tf, progress=False)
    if kind == "dop853":
        return CoupledSolver(CoupledDOP853Propagator(dt=DT), tf=tf, progress=False)
    return Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(DT)),
        attitude=AttitudeSolver(RK4AttitudePropagator(DT)),
        tf=tf,
    )


def _run(
    backend: str,
    sensors: list[Any],
    names: tuple[str, ...] = ("gyroscope",),
    *,
    solver: str = "rk4",
    tf: float = 200.0,
    seed: int = 7,
    environment: Environment | None = None,
    estimator: Any = None,
    extra: tuple[str, ...] = (),
    sunlit: bool = False,
    state_machine: ADCSStateMachine | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run one satellite; return sensor-tick times and the requested fields at those ticks."""
    satellite = Satellite(
        geometry=SatelliteGeometry(
            mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]
        ),
        adcs=ADCSSubsystem(
            sensors=sensors, estimator=estimator, N=EVERY, state_machine=state_machine
        ),
    )
    state = State(
        attitude=AttitudeState(orientation=tuple(IDENTITY), rates=(0.01, -0.02, 0.03)),
        # At this epoch the Sun is towards -X: the +X side of the orbit is in
        # eclipse and the -X side is sunlit.
        orbit=OrbitalState.from_cartesian(
            position=(-6_878_137.0 if sunlit else 6_878_137.0, 0.0, 0.0),
            velocity=(0.0, -7_612.6 if sunlit else 7_612.6, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    fields = [f"{name}_{kind}" for name in names for kind in ("reading", "clean")]
    fields += list(extra)
    result = simulate(
        satellite,
        environment or Environment(),
        DynamicsConfig(forces=[], torques=[]),
        state,
        _solver(solver, tf),
        backend=backend,
        seed=seed,
        resultsformat=ResultsFormat(**{field: True for field in fields}),
    )
    run = result.satellites["sat_000"]
    times = np.asarray(run.times_s)
    ticks = np.isclose(times / (DT * EVERY), np.round(times / (DT * EVERY)))
    return times[ticks], {
        field: np.asarray(run.fields[field], dtype=float)[ticks] for field in fields
    }


def _error(fields: dict[str, np.ndarray], name: str = "gyroscope") -> np.ndarray:
    return fields[f"{name}_reading"] - fields[f"{name}_clean"]


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_linear_drift_slope_is_the_rate_and_intercept_the_initial_value(
    backend: str, solver: str
) -> None:
    rate, initial = 2e-6, 1e-3
    times, fields = _run(backend, [_gyro(LinearDrift(rate, initial))], solver=solver)
    error = _error(fields)
    assert times.size == 201
    np.testing.assert_allclose(
        error, np.outer(initial + rate * times, np.ones(3)), atol=1e-10
    )
    for axis in range(3):
        slope, intercept = np.polyfit(times, error[:, axis], 1)
        assert slope == pytest.approx(rate, rel=1e-6)
        assert intercept == pytest.approx(initial, rel=1e-9)


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_random_walk_variance_grows_as_sigma_squared_t(
    backend: str, solver: str
) -> None:
    sigma, initial, count = 1e-5, 1e-3, 100
    sensors = [_gyro(RandomWalkBias(sigma, initial)) for _ in range(count)]
    times, fields = _run(backend, sensors, solver=solver)
    walks = _error(fields) - initial  # (ticks, 3 * count) independent walks
    steps = times.size - 1
    assert np.abs(walks[0]).max() < 1e-10  # the first reading uses the initial bias
    increments = np.diff(walks, axis=0)
    interval = DT * EVERY
    assert np.mean(increments**2) == pytest.approx(
        sigma**2 * interval, rel=5.0 * np.sqrt(2.0 / increments.size)
    )
    assert np.mean(walks[-1] ** 2) == pytest.approx(
        sigma**2 * interval * steps, rel=5.0 * np.sqrt(2.0 / walks.shape[1])
    )
    assert abs(np.mean(walks[-1])) < 5.0 * sigma * np.sqrt(times[-1] / walks.shape[1])
    # Successive increments of one walk are uncorrelated.
    first, second = increments[:-1].ravel(), increments[1:].ravel()
    assert abs(np.corrcoef(first, second)[0, 1]) < 5.0 / np.sqrt(first.size)


@pytest.mark.parametrize("backend", BACKENDS)
def test_scale_factor_error_multiplies_the_ideal_reading(backend: str) -> None:
    fraction = 0.01
    _, fields = _run(backend, [_gyro(ScaleFactorError(fraction))])
    clean, reading = fields["gyroscope_clean"], fields["gyroscope_reading"]
    assert np.ptp(clean[:, :2], axis=0).min() > 1e-3  # the measured rate changes
    np.testing.assert_allclose(reading, (1.0 + fraction) * clean, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_saturation_applies_to_the_scaled_reading(backend: str) -> None:
    # The initial X rate of 0.01 rad/s is below the 0.0105 limit; 1.1 times it is not.
    _, fields = _run(backend, [_gyro(ScaleFactorError(0.1), limit=0.0105)], tf=2.0)
    assert fields["gyroscope_clean"][0, 0] == pytest.approx(0.01, abs=1e-12)
    assert fields["gyroscope_reading"][0, 0] == 0.0105


@pytest.mark.parametrize("backend", BACKENDS)
def test_scale_factor_of_a_saturated_sun_sensor_uses_the_unsaturated_value(backend: str) -> None:
    fraction, limit = -0.3, 1.0

    def css(saturation: float) -> list[object]:
        return [
            CoarseSunSensor(
                ZERO,
                IDENTITY,
                IDENTITY,
                normal,
                2.0,
                saturation,
                QUIET,
                ScaleFactorError(fraction),
                np.pi / 2,
            )
            for normal in np.vstack((np.eye(3), -np.eye(3)))
        ]

    def run(saturation: float) -> dict[str, np.ndarray]:
        return _run(
            backend,
            css(saturation),
            ("coarse_sun_sensor",),
            tf=2.0,
            sunlit=True,
            environment=Environment(ephemeris=DE421()),
        )[1]

    ideal = run(100.0)["coarse_sun_sensor_clean"]
    assert ideal.max() > limit
    fields = run(limit)
    np.testing.assert_allclose(
        fields["coarse_sun_sensor_clean"], np.minimum(ideal, limit), atol=1e-10
    )
    np.testing.assert_allclose(
        fields["coarse_sun_sensor_reading"],
        np.clip((1.0 + fraction) * ideal, 0.0, limit),
        atol=1e-10,
    )


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("backend", BACKENDS)
def test_bias_keeps_drifting_while_every_sensor_is_off(backend: str, solver: str) -> None:
    rate, initial, switch_on = 1e-4, 1e-3, 20.0
    gyro = _gyro(LinearDrift(rate, initial))
    machine = ADCSStateMachine(
        initial="off",
        modes=[
            ADCSMode("off", sensors={gyro: False}),
            ADCSMode("on", sensors={gyro: True}),
        ],
        timeline=[(switch_on, "on")],
    )
    times, fields = _run(backend, [gyro], solver=solver, tf=30.0, state_machine=machine)
    error = _error(fields)
    off = times < switch_on
    assert np.isnan(error[off]).all()
    np.testing.assert_allclose(
        error[~off],
        np.outer(initial + rate * times[~off], np.ones(3)),
        atol=1e-10,
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_bounds_hold_and_are_reached(backend: str) -> None:
    bound = 2e-4
    model = Bias(0.0, 1e-4, (-bound, bound))
    _, fields = _run(backend, [_gyro(model) for _ in range(20)])
    error = _error(fields)
    assert np.abs(error).max() <= bound + 1e-10
    assert np.abs(error).max() >= bound - 1e-10


@pytest.mark.parametrize("backend", BACKENDS)
def test_combined_model_is_offset_drift_and_scale_factor(backend: str) -> None:
    model = Bias(
        [1e-3, 2e-3, 3e-3],
        drift_rate=[0.0, 1e-6, -2e-6],
        scale_factor_error=[0.01, 0.0, -0.02],
    )
    times, fields = _run(backend, [_gyro(model)])
    expected = (
        np.array([1e-3, 2e-3, 3e-3])
        + np.outer(times, [0.0, 1e-6, -2e-6])
        + np.array([0.01, 0.0, -0.02]) * fields["gyroscope_clean"]
    )
    np.testing.assert_allclose(_error(fields), expected, atol=1e-10)


@pytest.mark.parametrize("backend", BACKENDS)
def test_same_seed_repeats_the_walk_and_another_seed_does_not(backend: str) -> None:
    sensors = [_gyro(RandomWalkBias(1e-5))]
    first = _run(backend, sensors, tf=50.0, seed=3)[1]["gyroscope_reading"]
    again = _run(backend, sensors, tf=50.0, seed=3)[1]["gyroscope_reading"]
    other = _run(backend, sensors, tf=50.0, seed=4)[1]["gyroscope_reading"]
    np.testing.assert_array_equal(first, again)
    assert np.abs(first[-1] - other[-1]).min() > 1e-7
    # The sensor objects are not advanced by a run.
    np.testing.assert_array_equal(sensors[0].bias, np.zeros(3))


@pytest.mark.parametrize("backend", BACKENDS)
def test_adding_a_sensor_leaves_the_first_sensor_unchanged(backend: str) -> None:
    alone = _run(backend, [_gyro(RandomWalkBias(1e-5))], tf=50.0)[1]
    both = _run(
        backend,
        [_gyro(RandomWalkBias(1e-5)), _gyro(RandomWalkBias(1e-5))],
        tf=50.0,
    )[1]
    np.testing.assert_array_equal(
        both["gyroscope_reading"][:, :3], alone["gyroscope_reading"]
    )
    assert (
        np.abs(both["gyroscope_reading"][-1, 3:] - alone["gyroscope_reading"][-1]).min()
        > 1e-7
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_constant_vector_and_fixed_bias_give_the_same_run_with_an_estimator(
    backend: str,
) -> None:
    def run(bias: object) -> dict[str, np.ndarray]:
        estimator = AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-2, 1e-8)
        gyro = Gyroscope(ZERO, IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8, bias)
        return _run(
            backend,
            [gyro],
            tf=50.0,
            estimator=estimator,
            extra=("estimated_attitude", "estimated_rate"),
        )[1]

    vector, fixed = run(np.full(3, 1e-3)), run(FixedBias(1e-3))
    for field in vector:
        np.testing.assert_array_equal(fixed[field], vector[field])
    assert np.isfinite(vector["estimated_rate"]).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_every_sensor_type_follows_its_bias_model(backend: str) -> None:
    drift, initial, fraction = 1e-3, 0.5, 0.02

    def model(scale: float) -> Bias:
        # Sized to each sensor's units so the drift is visible against the signal.
        return Bias(
            initial * scale, drift_rate=drift * scale, scale_factor_error=fraction
        )

    covariance = np.eye(3) * QUIET
    half = np.sqrt(0.5)
    # One optical head on each of the six faces, so the Sun and the Earth are
    # always inside the field of view of at least one of them.
    faces = [
        np.array(q)
        for q in (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (half, half, 0.0, 0.0),
            (half, -half, 0.0, 0.0),
            (half, 0.0, half, 0.0),
            (half, 0.0, -half, 0.0),
        )
    ]
    normals = [np.array(n, dtype=float) for n in np.vstack((np.eye(3), -np.eye(3)))]
    sensors = [
        _gyro(model(1e-3)),
        Magnetometer(ZERO, IDENTITY, IDENTITY, 1.0, covariance, model(1e-6)),
        Accelerometer(ZERO, IDENTITY, IDENTITY, 100.0, covariance, model(1e-3)),
        GNSS(np.eye(6) * QUIET, model(1.0)),
    ]
    for face in faces:
        for cls in (FineEarthSensor, FineSunSensor):
            sensors.append(
                cls(
                    ZERO,
                    face,
                    IDENTITY,
                    np.eye(2) * QUIET,
                    model(1e-3),
                    np.full(2, 1.5),
                )
            )
    sensors += [
        CoarseSunSensor(
            ZERO, IDENTITY, IDENTITY, normal, 1.0, 10.0, QUIET, model(1e-3), np.pi / 2
        )
        for normal in normals
    ]
    names = (
        "gyroscope",
        "magnetometer",
        "accelerometer",
        "gnss",
        "fine_earth_sensor",
        "fine_sun_sensor",
        "coarse_sun_sensor",
    )
    scales = (1e-3, 1e-6, 1e-3, 1.0, 1e-3, 1e-3, 1e-3)
    times, fields = _run(
        backend,
        sensors,
        names,
        tf=100.0,
        sunlit=True,
        environment=Environment(ephemeris=DE421(), magnetic_field=IGRF14()),
    )
    for name, scale in zip(names, scales):
        clean = fields[f"{name}_clean"]
        seen = np.isfinite(
            clean
        )  # optical heads report only inside their field of view
        assert seen.sum() > 20 * clean.shape[1] // 6, name
        expected = (initial + drift * times[:, None]) * scale + fraction * clean
        tolerance = 1e-9 * max(1.0, float(np.nanmax(np.abs(clean))))
        np.testing.assert_allclose(
            _error(fields, name)[seen], expected[seen], atol=tolerance, err_msg=name
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_constellation_satellites_each_follow_their_bias_models(backend: str) -> None:
    rate, initial, sigma, count = 2e-6, 1e-3, 1e-5, 100
    satellite = Satellite(
        geometry=SatelliteGeometry(
            mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]
        ),
        adcs=ADCSSubsystem(
            sensors=[_gyro(LinearDrift(rate, initial))]
            + [_gyro(RandomWalkBias(sigma)) for _ in range(count)],
            N=EVERY,
        ),
    )
    states = [
        State(
            attitude=AttitudeState(
                orientation=tuple(IDENTITY), rates=(0.01, -0.02, 0.03)
            ),
            orbit=OrbitalState.from_cartesian(
                position=(radius, 0.0, 0.0),
                velocity=(0.0, 7_612.6, 0.0),
                julian_date=2_461_000.5,
            ),
        )
        for radius in (6_878_137.0, 6_978_137.0)
    ]
    result = simulate_constellation(
        satellite,
        Environment(),
        DynamicsConfig(forces=[], torques=[]),
        states,
        CoupledSolver(CoupledRK4Propagator(dt=DT), tf=200.0, progress=False),
        backend=backend,
        seed=7,
        resultsformat=ResultsFormat(gyroscope_reading=True, gyroscope_clean=True),
    )
    assert len(result.satellites) == 2
    for run in result.satellites.values():
        times = np.asarray(run.times_s)
        ticks = np.isclose(times / (DT * EVERY), np.round(times / (DT * EVERY)))
        error = (
            np.asarray(run.fields["gyroscope_reading"], dtype=float)
            - np.asarray(run.fields["gyroscope_clean"], dtype=float)
        )[ticks]
        np.testing.assert_allclose(
            error[:, :3],
            np.outer(initial + rate * times[ticks], np.ones(3)),
            atol=1e-10,
        )
        walks = error[:, 3:]
        assert np.abs(walks[0]).max() < 1e-10
        increments = np.diff(walks, axis=0)
        assert np.mean(increments**2) == pytest.approx(
            sigma**2 * DT * EVERY, rel=5.0 * np.sqrt(2.0 / increments.size)
        )


@pytest.mark.parametrize("backend", ("C", "Rust"))
def test_post_hoc_sample_sensors_follows_the_bias_model(backend: str) -> None:
    """The native post-hoc ``sample_sensors`` (Python has none) advances the model."""
    rate, initial, fraction, sigma, count = 2e-6, 1e-3, 0.05, 1e-5, 100
    model = Bias(initial, drift_rate=rate, scale_factor_error=fraction)
    sensors = [_gyro(model)] + [_gyro(RandomWalkBias(sigma)) for _ in range(count)]
    satellite = Satellite(
        geometry=SatelliteGeometry(
            mass=4.0, inertia=np.diag((0.0333, 0.0333, 0.00667)), panels=[]
        ),
        adcs=ADCSSubsystem(sensors=sensors, N=EVERY),
    )
    environment, dynamics = Environment(), DynamicsConfig(forces=[], torques=[])
    times = np.arange(0.0, 100.0 + DT / 2, DT)  # rows between sensor ticks are skipped
    states = np.zeros((times.size, 13))
    states[:, 0] = 1.0
    states[:, 4:7] = (0.01, -0.02, 0.03)
    states[:, 7], states[:, 11] = 6_878_137.0, 7_612.6
    interval = DT * EVERY
    package = "cpp" if backend == "C" else "rust"
    base = f"GenADCS.backends.{package}.propagation.coupled_propagators"
    sample = importlib.import_module(f"{base}._coupled").sample_sensors
    prepare = importlib.import_module(f"{base}._coupled_dynamics")._prepare
    runtime = prepare(satellite, environment, dynamics)
    if backend == "C":
        from GenADCS.backends.cpp.simulate import _as_cpp_adcs

        adcs = _as_cpp_adcs(satellite.adcs)
        rows = sample(times, states, 2_461_000.5, interval, runtime, adcs, 7)
    else:
        rows = sample(
            times, states, 2_461_000.5, interval, runtime, sensors, environment, 7
        )
    reading = np.asarray(rows["gyroscope_reading"], dtype=float)
    clean = np.asarray(rows["gyroscope_clean"], dtype=float)
    ticks = np.isfinite(reading[:, 0])
    np.testing.assert_array_equal(
        ticks, np.isclose(times / interval, np.round(times / interval))
    )
    error, clean = (reading - clean)[ticks], clean[ticks]
    np.testing.assert_allclose(
        error[:, :3],
        initial + rate * times[ticks, None] + fraction * clean[:, :3],
        atol=1e-10,
    )
    walks = error[:, 3:]
    assert np.abs(walks[0]).max() < 1e-10  # the first sample uses the initial bias
    increments = np.diff(walks, axis=0)
    assert np.mean(increments**2) == pytest.approx(
        sigma**2 * interval, rel=5.0 * np.sqrt(2.0 / increments.size)
    )
