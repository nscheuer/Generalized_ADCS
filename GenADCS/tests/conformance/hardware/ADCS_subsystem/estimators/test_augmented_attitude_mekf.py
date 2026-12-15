"""Conformance tests for AugmentedAttitudeMEKF across Python, C++, and Rust backends."""

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _backend_name(adcs_api: Any) -> str:
    return adcs_api.__name__.split(".")[2]


def _estimator_module(adcs_api: Any) -> Any:
    return import_module(f"{adcs_api.__name__}.estimator.attitude_estimator")


def _build_sensors(adcs_api: Any) -> tuple[list[Any], Any]:
    gyro = Gyroscope(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True
    )
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)
    )
    if _backend_name(adcs_api) == "cpp":
        s_cls = import_module(
            "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator._attitude_estimator"
        ).Sensor
        s_gyro = s_cls()
        s_gyro.code = 0
        s_gyro.offset = 0
        s_gyro.noise_std = 1e-3
        s_gyro.noise_cholesky = np.eye(3) * 1e-3
        s_gyro.estimate_bias = True
        s_tracker = s_cls()
        s_tracker.code = 2
        s_tracker.offset = 3
        s_tracker.noise_std = 1e-3
        s_tracker.noise_cholesky = np.eye(3) * 1e-3
        s_tracker.estimate_bias = False
        return [s_gyro, s_tracker], [s_gyro, s_tracker]

    step_sensors = prepare_sensors(
        cast(list[Sensor], [gyro, tracker]),
        Environment(ephemeris=cast(EphemerisModel, object())),
    )
    return [gyro, tracker], step_sensors


def test_augmented_mekf_constructor_prepare_and_config(adcs_api: Any) -> None:
    cfg_sensors, _ = _build_sensors(adcs_api)
    record_arg: Any = (
        {"estimated_external_torque"}
        if _backend_name(adcs_api) == "cpp"
        else ("estimated_external_torque",)
    )
    est = adcs_api.AugmentedAttitudeMEKF(
        np.array([2.0, 0.0, 0.0, 0.0]),
        np.array([0.05, -0.02, 0.01]),
        np.eye(12) * 0.1,
        1e-5,
        sensor_bias_psd=1e-8,
        estimate_external_torque=True,
        initial_external_torque=np.array([1e-5, -2e-5, 3e-5]),
        external_torque_psd=1e-10,
        inertia=np.diag([0.2, 0.15, 0.1]),
        record=record_arg,
    )
    np.testing.assert_allclose(est.quaternion, IDENTITY, atol=1e-14)
    np.testing.assert_allclose(est.rate, [0.05, -0.02, 0.01], atol=1e-14)
    assert "estimated_external_torque" in est.record

    q, w, p, a = est.prepare()
    q[0] = -10.0
    w[0] = -10.0
    p[0, 0] = -10.0
    a[0, 0] = -10.0
    np.testing.assert_allclose(est.quaternion, IDENTITY, atol=1e-14)
    np.testing.assert_allclose(est.covariance, np.eye(12) * 0.1, atol=1e-14)

    aug_state, aug_psd, aug_meta, bias_map, nom_inertia = est.build_augmented_config(
        sensors=cfg_sensors
    )
    assert aug_state.shape == (6,)
    assert aug_psd.shape == (6,)
    assert tuple(aug_meta) == (3, 0, 3, 0, 3, 1, 3, 6)
    assert bias_map.tolist() == [[0, 3], [-1, -1]]
    np.testing.assert_allclose(nom_inertia, np.diag([0.2, 0.15, 0.1]), atol=1e-14)
    np.testing.assert_allclose(aug_state[3:6], [1e-5, -2e-5, 3e-5], atol=1e-14)


def test_augmented_mekf_predict_correct_and_step(adcs_api: Any) -> None:
    mod = _estimator_module(adcs_api)
    cfg_sensors, step_sensors = _build_sensors(adcs_api)
    est = adcs_api.AugmentedAttitudeMEKF(
        IDENTITY,
        np.array([0.1, -0.05, 0.02]),
        np.eye(12) * 0.05,
        1e-5,
        sensor_bias_psd=1e-7,
        estimate_external_torque=True,
        external_torque_psd=1e-9,
        inertia=np.diag([0.2, 0.15, 0.1]),
    )
    aug_state, aug_psd, aug_meta, bias_map, nom_inertia = est.build_augmented_config(
        sensors=cfg_sensors
    )
    q, w, p, accel_psd = est.prepare()

    q0, w0, aug0, p0 = mod.predict_augmented(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
        np.zeros(3), np.zeros(3), np.full(3, np.nan), 0.0,
    )
    np.testing.assert_allclose(q0, q, atol=1e-14)
    np.testing.assert_allclose(w0, w, atol=1e-14)
    np.testing.assert_allclose(aug0, aug_state, atol=1e-14)
    np.testing.assert_allclose(p0, p0.T, atol=1e-14)

    q1, w1, aug1, p1 = mod.predict_augmented(
        q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
        np.zeros(3), np.zeros(3), np.full(3, np.nan), 0.1,
    )
    assert np.all(np.isfinite(q1)) and np.all(np.isfinite(w1))
    assert np.all(np.isfinite(aug1)) and np.all(np.isfinite(p1))
    np.testing.assert_allclose(np.linalg.norm(q1), 1.0, atol=1e-13)
    np.testing.assert_allclose(p1, p1.T, atol=1e-13)
    assert np.linalg.eigvalsh(p1).min() >= -1e-12

    h = np.zeros((3, 12))
    h[:, :3] = np.eye(3)
    q_c, w_c, aug_c, p_c = mod.correct_augmented(
        q1, w1, aug1, p1, np.array([0.01, -0.01, 0.005]), h, np.eye(3) * 1e-5
    )
    assert np.all(np.isfinite(w_c)) and np.all(np.isfinite(aug_c))
    np.testing.assert_allclose(np.linalg.norm(q_c), 1.0, atol=1e-13)
    np.testing.assert_allclose(p_c, p_c.T, atol=1e-13)
    assert np.linalg.eigvalsh(p_c).min() >= -1e-12

    readings = np.array([0.1, -0.05, 0.02, 1.0, 0.0, 0.0, 0.0])
    q2, w2, aug2, p2 = mod.step_augmented(
        q1, w1, aug1, p1, accel_psd, aug_psd, aug_meta, bias_map, nom_inertia,
        np.zeros(3), np.zeros(3), 0.1, readings, step_sensors,
    )
    assert np.all(np.isfinite(q2)) and np.all(np.isfinite(w2))
    assert np.all(np.isfinite(aug2)) and np.all(np.isfinite(p2))
    np.testing.assert_allclose(np.linalg.norm(q2), 1.0, atol=1e-13)
    np.testing.assert_allclose(p2, p2.T, atol=1e-13)
    assert np.linalg.eigvalsh(p2).min() >= -1e-12


def test_augmented_mekf_validation(adcs_api: Any) -> None:
    mod = _estimator_module(adcs_api)
    with pytest.raises(ValueError):
        adcs_api.AugmentedAttitudeMEKF(np.zeros(4), np.zeros(3), np.eye(6), 1e-5)
    with pytest.raises(ValueError):
        adcs_api.AugmentedAttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5, estimate_inertia=True)
    with pytest.raises(ValueError):
        adcs_api.AugmentedAttitudeMEKF(
            IDENTITY, np.zeros(3), np.eye(6), 1e-5, estimate_external_torque=True
        )
    asym = np.eye(6)
    asym[0, 1] = 0.2
    with pytest.raises(ValueError):
        adcs_api.AugmentedAttitudeMEKF(IDENTITY, np.zeros(3), asym, 1e-5)

    est = adcs_api.AugmentedAttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6), 1e-5)
    aug_state, aug_psd, aug_meta, _, nom_inertia = est.build_augmented_config()
    q, w, p, accel_psd = est.prepare()
    with pytest.raises(ValueError):
        mod.predict_augmented(
            q, w, aug_state, p, accel_psd, aug_psd, aug_meta, nom_inertia,
            np.zeros(3), np.zeros(3), np.full(3, np.nan), -0.1,
        )


@pytest.mark.parametrize(
    "estimator_name",
    ["AugmentedAttitudeMEKF", "AugmentedAttitudeUKF", "AugmentedAttitudeSRUKF"],
)
def test_augmented_estimators_reject_star_tracker_bias(adcs_api: Any, estimator_name: str) -> None:
    """A star tracker has no bias states, so estimate_bias=True on it is an error, not a no-op."""
    if _backend_name(adcs_api) == "cpp":
        tracker = import_module(
            "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator._attitude_estimator"
        ).Sensor()
        tracker.code = 2
        tracker.estimate_bias = True
    else:
        tracker = AutonomousStarTracker(
            np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True
        )
    est = getattr(adcs_api, estimator_name)(IDENTITY, np.zeros(3), np.eye(6) * 0.1, 1e-5)
    with pytest.raises(ValueError, match="AutonomousStarTracker has no bias states"):
        est.build_augmented_config(sensors=[tracker])


_direct_filters = pytest.mark.parametrize(
    ("suffix", "model"),
    [
        ("", "AugmentedAttitudeMEKF"),
        ("_ukf", "AugmentedAttitudeUKF"),
        ("_srukf", "AugmentedAttitudeSRUKF"),
    ],
)


@_direct_filters
def test_direct_augmented_input_dimensions(adcs_api: Any, suffix: str, model: str) -> None:
    module = _estimator_module(adcs_api)
    sensors, config = _build_sensors(adcs_api)
    estimator = getattr(adcs_api, model)(
        IDENTITY,
        np.zeros(3),
        np.eye(12) * 0.05,
        1e-5,
        sensor_bias_psd=1e-7,
        estimate_external_torque=True,
        external_torque_psd=1e-9,
        inertia=np.diag([0.2, 0.15, 0.1]),
    )
    aug, psd, meta, bias, inertia = estimator.build_augmented_config(sensors)
    q, w, p, acc = estimator.prepare()
    state = [q, w, aug, p, acc, psd, meta]
    control = [inertia, np.zeros(3), np.zeros(3)]
    obs = [0.1, np.array([0.1, -0.05, 0.02, 1.0, 0.0, 0.0, 0.0]), config]
    step = getattr(module, "step_augmented" + suffix)
    predict = getattr(module, "predict_augmented" + suffix)
    for index, invalid in (
        (2, aug[:1]),
        (3, p[:5, :5]),
        (5, psd[:1]),
        # Each interval fits on its own. It must not overlap another state.
        (6, np.array([3, 0, 3, 0, 3, 1, 0, 6])),  # torque aliases gyro bias
        (6, np.array([3, 0, 3, 0, 3, 1, 2, 6])),  # one shared bias component
        (6, np.array([3, 0, 3, 1, 3, 1, 3, 6])),  # dipole and torque coincide
        (6, np.array([3, 0, 3, 0, 3, 1, 6, 6])),
        (6, np.array([3, 0, 3, 0, 3, 1, np.iinfo(np.int64).max, 6])),
    ):
        args = state.copy()
        args[index] = invalid
        with pytest.raises(ValueError, match="augmented|aug_meta|covariance|aug_psd|aug_state"):
            predict(*args, *control, np.zeros(3), 0.1)
        with pytest.raises(ValueError, match="augmented|aug_meta|covariance|aug_psd|aug_state"):
            step(*args, bias, *control, *obs)
    # A missing trailing row and the explicit no-bias sentinel are equivalent.
    full = step(*state, bias, *control, *obs)
    partial = step(*state, bias[:1], *control, *obs)
    for actual, expected in zip(partial, full, strict=True):
        np.testing.assert_array_equal(actual, expected)
    for invalid_map in (
        bias[:, :1],
        np.vstack((bias, [-1, -1])),
        np.array([[100, 3], [-1, -1]]),
        np.array([[3, 3], [-1, -1]]),  # torque states cannot be gyro biases
        np.array([[0, 1], [-1, -1]]),  # a gyro needs three bias states
    ):
        with pytest.raises(ValueError, match="sensor_bias_map"):
            step(*state, invalid_map, *control, *obs)


@_direct_filters
def test_direct_augmented_bias_rows(adcs_api: Any, suffix: str, model: str) -> None:
    gyros = [_build_sensors(adcs_api)[0][0] for _ in range(2)]
    if _backend_name(adcs_api) == "cpp":
        gyros[1].offset = 3
        config = gyros
    else:
        config = prepare_sensors(gyros, Environment(ephemeris=cast(EphemerisModel, object())))

    estimator = getattr(adcs_api, model)(
        IDENTITY, np.zeros(3), np.eye(12) * 0.05, 1e-5, sensor_bias_psd=1e-7
    )
    aug, psd, meta, bias, inertia = estimator.build_augmented_config(gyros)
    q, w, p, acc = estimator.prepare()
    step = getattr(_estimator_module(adcs_api), "step_augmented" + suffix)
    readings = np.array([0.1, 0.0, 0.0, -0.1, 0.0, 0.0])

    def update(rows: np.ndarray) -> np.ndarray:
        return step(
            q.copy(), w.copy(), aug.copy(), p.copy(), acc, psd, meta, rows,
            inertia, np.zeros(3), np.zeros(3), 0.1, readings, config,
        )[2]

    # Opposite gyro readings cancel in the common rate. Each bias follows its own reading.
    np.testing.assert_allclose(update(bias), readings, atol=5e-6)
    np.testing.assert_allclose(update(bias[::-1].copy()), -readings, atol=5e-6)
    for invalid in (
        [[0, 3], [0, 3]],
        [[0, 3], [2, 3]],
        [[2, 3], [0, 3]],
        [[0, 3], [np.iinfo(np.int64).max, 3]],
    ):
        with pytest.raises(ValueError, match="sensor_bias_map"):
            update(np.array(invalid))
