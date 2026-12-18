"""The C++ and Rust bias packages expose the model classes, and sensors accept them."""

import pickle
from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import pytest

NAMES = ("Bias", "FixedBias", "LinearDrift", "RandomWalkBias", "ScaleFactorError")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)
NOISE = np.eye(3) * 1e-8


@pytest.fixture(params=("cpp", "rust"), ids=lambda name: name)
def native(request: Any) -> str:
    return request.param


@pytest.fixture(params=("python", "cpp", "rust"), ids=lambda name: f"model-{name}")
def models(request: Any) -> ModuleType:
    return import_module(f"GenADCS.backends.{request.param}.bias")


def _sensors(backend: str) -> ModuleType:
    return import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.sensors")


def test_package_exports_the_five_model_classes(native: str) -> None:
    package = import_module(f"GenADCS.backends.{native}.bias")
    assert sorted(package.__all__) == sorted(NAMES)
    for name in NAMES[1:]:
        assert issubclass(getattr(package, name), package.Bias)


def test_named_classes_fill_the_model_record(native: str) -> None:
    package = import_module(f"GenADCS.backends.{native}.bias")
    fixed = package.FixedBias(1e-3)
    assert fixed.value == 1e-3
    assert np.asarray(fixed.bias).item() == 1e-3
    drift = package.LinearDrift(2e-6, 5e-4)
    assert (drift.rate, drift.initial_value) == (2e-6, 5e-4)
    assert np.asarray(drift.drift_rate).item() == 2e-6
    assert np.asarray(drift.bias).item() == 5e-4
    walk = package.RandomWalkBias(3e-5, -1e-3)
    assert (walk.standard_deviation, walk.initial_value) == (3e-5, -1e-3)
    assert np.asarray(walk.std_bias).item() == 3e-5
    scale = package.ScaleFactorError(0.02)
    assert scale.fraction == 0.02
    assert np.asarray(scale.scale_factor_error).item() == 0.02
    for model in (fixed, drift, walk, scale):
        assert bool(model)
    assert not package.Bias()


@pytest.mark.parametrize("fraction", [-1.0, -1.5, np.nan])
def test_scale_factor_gain_and_drift_rate_are_checked(
    native: str, fraction: float
) -> None:
    # 0.2.2 rejected a sensor gain 1 + f that is not positive and finite.
    package = import_module(f"GenADCS.backends.{native}.bias")
    with pytest.raises(ValueError, match="greater than -1"):
        package.Bias([0.0, 0.0], scale_factor_error=[0.0, fraction])
    with pytest.raises(ValueError, match="greater than -1"):
        package.ScaleFactorError(fraction)
    with pytest.raises(ValueError, match="finite"):
        package.Bias([0.0, 0.0], drift_rate=[0.0, np.nan])
    with pytest.raises(ValueError, match="finite"):
        package.LinearDrift(np.inf)


def test_bias_accepts_drift_and_scale_factor_keywords(native: str) -> None:
    package = import_module(f"GenADCS.backends.{native}.bias")
    model = package.Bias(
        [1.0, 2.0, 3.0],
        0.5,
        (-9.0, 9.0),
        drift_rate=0.25,
        scale_factor_error=[0.1, 0.0, -0.1],
    )
    np.testing.assert_array_equal(model.bias, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(model.std_bias, np.full(3, 0.5))
    np.testing.assert_array_equal(model.drift_rate, np.full(3, 0.25))
    np.testing.assert_array_equal(model.scale_factor_error, [0.1, 0.0, -0.1])
    np.testing.assert_array_equal(model.bounds[0], np.full(3, -9.0))
    with pytest.raises(TypeError):
        package.Bias(0.0, 0.0, (-1.0, 1.0), 0.25)  # drift_rate is keyword-only


def test_process_noise_matrices_are_numpy_arrays(native: str) -> None:
    package = import_module(f"GenADCS.backends.{native}.bias")
    model = package.Bias([1.0, -2.0], [0.5, 2.0])
    psd = model.process_psd()
    assert isinstance(psd, np.ndarray)
    np.testing.assert_array_equal(psd, np.diag([0.25, 4.0]))
    np.testing.assert_array_equal(model.process_covariance(4.0), np.diag([1.0, 16.0]))


def test_advance_uses_the_given_draw_and_the_shared_default_stream(native: str) -> None:
    package = import_module(f"GenADCS.backends.{native}.bias")
    reference = import_module("GenADCS.backends.python.bias")
    model = package.Bias([1.0, -2.0], [0.5, 2.0], (-10.0, 10.0), drift_rate=[0.25, 0.0])
    model.advance(4.0, [1.0, -1.0])
    np.testing.assert_allclose(model.bias, [1.0 + 1.0 + 1.0, -2.0 - 4.0], rtol=1e-15)
    model.advance(0.0, [5.0, 5.0])
    model.advance(-1.0, [5.0, 5.0])
    np.testing.assert_allclose(model.bias, [3.0, -6.0], rtol=1e-15)
    # Without a draw every backend steps on the same Philox stream.
    ours = package.Bias(np.zeros(3), 1.0)
    theirs = reference.Bias(np.zeros(3), 1.0)
    for _ in range(3):
        ours.advance(2.0, seed=5)
        theirs.advance(2.0, seed=5)
    np.testing.assert_allclose(ours.bias, theirs.bias, rtol=1e-14)
    assert np.abs(np.asarray(ours.bias)).min() > 0.0


@pytest.mark.parametrize("name", ["LinearDrift", "RandomWalkBias"])
def test_apply_reads_the_current_bias_without_advancing(
    models: ModuleType, name: str
) -> None:
    model = getattr(models, name)(0.5, 2.0)
    rng = np.random.default_rng(52)
    value = np.array([10.0])
    # A one-second drift and a unit walk draw each add 0.5 per advance.
    for expected in (12.0, 12.5, 13.0):
        np.testing.assert_array_equal(model.apply(value, dt=1.0, rng=rng), expected)
        np.testing.assert_array_equal(model.apply(value, dt=0.0, rng=rng), expected)
        if models.__name__ == "GenADCS.backends.rust.bias":
            np.testing.assert_array_equal(
                model.apply([10.0, 20.0], dt=1.0, rng=rng), [expected, expected + 10.0]
            )
        model.advance(1.0, [1.0])
    assert rng.random() == np.random.default_rng(52).random()


@pytest.mark.parametrize("name", NAMES[1:])
def test_named_bias_uses_updated_state(
    models: ModuleType, name: str
) -> None:
    model = getattr(models, name)(0.5)
    model.bias = np.array([1.0])
    gain = 1.5 if name == "ScaleFactorError" else 1.0
    value = np.array([10.0, 20.0])
    np.testing.assert_array_equal(model.apply(value[:1], 0.0), gain * 10.0 + 1.0)
    if models.__name__ == "GenADCS.backends.rust.bias":
        # A named scalar model still applies one common bias to an entire vector.
        np.testing.assert_array_equal(model.apply(value, 0.0), gain * value + 1.0)
        np.testing.assert_array_equal(model.apply(value[:, None], 0.0), gain * value[:, None] + 1.0)
    else:
        with pytest.raises(ValueError, match="matching shapes"):
            model.apply(value, 0.0)
    vector = model.broadcast_to(2)
    np.testing.assert_array_equal(vector.apply(value, 0.0), gain * value + 1.0)


def test_sensors_accept_a_model_from_any_backend(
    native: str, models: ModuleType
) -> None:
    sensors = _sensors(native)
    model = models.Bias(
        [0.01, -0.02, 0.03],
        [1e-5, 2e-5, 0.0],
        drift_rate=[0.0, 1e-6, -2e-6],
        scale_factor_error=[0.01, 0.0, -0.02],
    )
    gyro = sensors.Gyroscope(ZERO, IDENTITY, IDENTITY, 100.0, NOISE, model)
    rate = np.array([0.1, -0.2, 0.3])
    np.testing.assert_allclose(
        gyro.noiseless_biased_measurement(rate),
        np.array([1.01, 1.0, 0.98]) * rate + [0.01, -0.02, 0.03],
        rtol=1e-14,
    )
    owned = gyro.bias_model
    np.testing.assert_array_equal(owned.std_bias, [1e-5, 2e-5, 0.0])
    np.testing.assert_array_equal(owned.drift_rate, [0.0, 1e-6, -2e-6])
    np.testing.assert_array_equal(owned.scale_factor_error, [0.01, 0.0, -0.02])
    gyro.advance_bias(4.0, [0.5, -1.5, 3.0])
    np.testing.assert_allclose(
        gyro.bias,
        [
            0.01 + 1e-5 * 2.0 * 0.5,
            -0.02 + 1e-6 * 4.0 - 2e-5 * 2.0 * 1.5,
            0.03 - 2e-6 * 4.0,
        ],
        rtol=1e-14,
    )


def test_scalar_models_are_repeated_and_wrong_sizes_rejected(
    native: str, models: ModuleType
) -> None:
    sensors = _sensors(native)
    gyro = sensors.Gyroscope(
        ZERO, IDENTITY, IDENTITY, 100.0, NOISE, models.LinearDrift(2e-6, 1e-3)
    )
    np.testing.assert_array_equal(gyro.bias, np.full(3, 1e-3))
    np.testing.assert_array_equal(gyro.bias_model.drift_rate, np.full(3, 2e-6))
    gnss = sensors.GNSS(np.eye(6), models.RandomWalkBias(0.5, 2.0))
    np.testing.assert_array_equal(gnss.bias, np.full(6, 2.0))
    coarse = sensors.CoarseSunSensor(
        ZERO,
        IDENTITY,
        IDENTITY,
        np.array([0.0, 0.0, 1.0]),
        1.0,
        10.0,
        1e-8,
        models.FixedBias(0.05),
        np.pi / 2,
    )
    assert coarse.bias == 0.05
    fine = sensors.FineSunSensor(
        ZERO,
        IDENTITY,
        IDENTITY,
        np.eye(2) * 1e-10,
        models.ScaleFactorError(0.01),
        np.array([1.0, 1.0]),
    )
    np.testing.assert_array_equal(fine.bias_model.scale_factor_error, np.full(2, 0.01))
    earth = sensors.FineEarthSensor(
        ZERO,
        IDENTITY,
        IDENTITY,
        np.eye(2) * 1e-10,
        models.FixedBias(1e-3),
        np.array([1.0, 1.0]),
    )
    np.testing.assert_array_equal(earth.bias, np.full(2, 1e-3))
    for cls in (sensors.Magnetometer, sensors.Accelerometer):
        sensor = cls(ZERO, IDENTITY, IDENTITY, 100.0, NOISE, models.FixedBias(1e-3))
        np.testing.assert_array_equal(sensor.bias, np.full(3, 1e-3))
    with pytest.raises(ValueError):
        sensors.Gyroscope(
            ZERO, IDENTITY, IDENTITY, 100.0, NOISE, models.Bias([1.0, 2.0])
        )


def test_constant_bias_vectors_still_work(native: str) -> None:
    sensors = _sensors(native)
    gyro = sensors.Gyroscope(ZERO, IDENTITY, IDENTITY, 100.0, NOISE, np.full(3, 1e-3))
    np.testing.assert_array_equal(gyro.bias, np.full(3, 1e-3))
    model = gyro.bias_model
    assert not np.any(model.std_bias) and not np.any(model.drift_rate)
    assert not np.any(model.scale_factor_error)
    gyro.advance_bias(10.0)
    np.testing.assert_array_equal(gyro.bias, np.full(3, 1e-3))
    with pytest.raises(ValueError):
        sensors.Gyroscope(ZERO, IDENTITY, IDENTITY, 100.0, NOISE, np.zeros(2))


def test_star_tracker_rejects_a_bias_model_it_would_ignore(
    native: str, models: ModuleType
) -> None:
    sensors = _sensors(native)
    for model in (
        models.FixedBias(1e-3),
        models.LinearDrift(1e-6),
        models.ScaleFactorError(0.01),
    ):
        with pytest.raises(ValueError, match="applies no bias"):
            sensors.AutonomousStarTracker(ZERO, IDENTITY, IDENTITY, 1.0, NOISE, model)
    sensors.AutonomousStarTracker(ZERO, IDENTITY, IDENTITY, 1.0, NOISE, np.zeros(3))
    sensors.AutonomousStarTracker(ZERO, IDENTITY, IDENTITY, 1.0, NOISE, models.Bias())


def test_cpp_accelerometer_pickle_keeps_the_bias_model() -> None:
    sensors = _sensors("cpp")
    model = import_module("GenADCS.backends.cpp.bias").Bias(
        [0.01, -0.02, 0.03], 1e-4, drift_rate=1e-6, scale_factor_error=0.02
    )
    sensor = sensors.Accelerometer(ZERO, IDENTITY, IDENTITY, 100.0, NOISE, model)
    sensor.advance_bias(4.0, [1.0, 0.0, -1.0])
    restored = pickle.loads(pickle.dumps(sensor))
    np.testing.assert_array_equal(restored.bias, sensor.bias)
    for name in ("std_bias", "drift_rate", "scale_factor_error"):
        np.testing.assert_array_equal(
            getattr(restored.bias_model, name), getattr(sensor.bias_model, name)
        )
    args = (np.array([0.1, 0.2, -9.0]), np.array([0.0, 0.0, -9.8]), IDENTITY)
    np.testing.assert_array_equal(
        restored.noiseless_biased_measurement(*args),
        sensor.noiseless_biased_measurement(*args),
    )


@pytest.mark.parametrize("shape", [(2, 1), (1, 2)])
def test_apply_rejects_matrix_with_correct_width(
    models: ModuleType, shape: tuple[int, int]
) -> None:
    model = models.Bias([1.0, 2.0])
    with pytest.raises(ValueError, match="matching shapes"):
        model.apply(np.ones(shape), 0.0)


def test_apply_requires_a_vector_even_for_one_channel(models: ModuleType) -> None:
    model = models.Bias(1.0)
    with pytest.raises(ValueError, match="matching shapes"):
        model.apply(20.0, 0.0)
    result = model.apply([20.0], 0.0)
    assert np.shape(result) == (1,)
    np.testing.assert_array_equal(result, [21.0])


def test_apply_preserves_strided_vector_order(models: ModuleType) -> None:
    model = models.Bias([1.0, 2.0])
    result = model.apply(np.array([30.0, 20.0])[::-1], 0.0)
    np.testing.assert_array_equal(result, [21.0, 32.0])


@pytest.mark.parametrize(
    "name", ["bias", "std_bias", "drift_rate", "scale_factor_error", "lower", "upper"]
)
@pytest.mark.parametrize("shape", [(2, 1), (1, 2), (1, 1, 1)])
def test_bias_constructor_rejects_extra_axes(
    models: ModuleType, name: str, shape: tuple[int, ...]
) -> None:
    value = np.zeros(shape)
    kwargs: dict[str, Any]
    if name == "lower":
        kwargs = {"bounds": (value, 1.0)}
    elif name == "upper":
        kwargs = {"bounds": (-1.0, value)}
    else:
        kwargs = {name: value}
    with pytest.raises(ValueError, match="scalar or one-dimensional"):
        models.Bias(**kwargs)


def test_bias_constructor_rejects_empty_channels(models: ModuleType) -> None:
    with pytest.raises(ValueError):
        models.Bias([])


@pytest.mark.parametrize("bounds", [(), (-1.0,), (-1.0, 1.0, 2.0)])
def test_bias_constructor_requires_two_bounds(
    models: ModuleType, bounds: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError):
        models.Bias(0.0, bounds=bounds)


def test_bias_constructor_strided_broadcast(models: ModuleType) -> None:
    offsets = np.array([2.0, 1.0])[::-1]
    model = models.Bias(offsets, 0.0, (0.0, [10.0, 20.0]), drift_rate=0.5)
    model.advance(2.0)
    np.testing.assert_array_equal(model.apply([10.0, 20.0], 0.0), [12.0, 23.0])
