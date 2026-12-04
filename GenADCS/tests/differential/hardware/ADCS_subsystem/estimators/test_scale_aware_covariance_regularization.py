"""Differential tests for scale-aware covariance regularization in UKF and SRUKF."""

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Magnetometer,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    conjugate,
    multiply,
    normalize_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    rotate_inertial_to_sensor,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.interpolation import (
    rotation_vector_to_quaternion,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])

AUGMENTED_SPECS = [
    ("AugmentedAttitudeUKF", "predict_augmented_ukf", "step_augmented_ukf", True),
    ("AugmentedAttitudeSRUKF", "predict_augmented_srukf", "step_augmented_srukf", False),
]


def _estimator_modules(adcs_backends: dict[str, Any]) -> dict[str, Any]:
    return {
        name: import_module(f"{api.__name__}.estimator.attitude_estimator")
        for name, api in adcs_backends.items()
    }


def _propagate_truth(
    q: np.ndarray,
    w: np.ndarray,
    inertia: np.ndarray,
    torque: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    inv_inertia = np.linalg.inv(inertia)

    def rhs(state_q: np.ndarray, state_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        omega_quat = np.array([0.0, state_w[0], state_w[1], state_w[2]])
        dq = -0.5 * multiply(omega_quat, state_q)
        dw = inv_inertia @ (torque - np.cross(state_w, inertia @ state_w))
        return dq, dw

    dq1, dw1 = rhs(q, w)
    dq2, dw2 = rhs(normalize_quaternion(q + 0.5 * dt * dq1), w + 0.5 * dt * dw1)
    dq3, dw3 = rhs(normalize_quaternion(q + 0.5 * dt * dq2), w + 0.5 * dt * dw2)
    dq4, dw4 = rhs(normalize_quaternion(q + dt * dq3), w + dt * dw3)

    q_next = normalize_quaternion(q + (dt / 6.0) * (dq1 + 2.0 * dq2 + 2.0 * dq3 + dq4))
    w_next = w + (dt / 6.0) * (dw1 + 2.0 * dw2 + 2.0 * dw3 + dw4)
    return q_next, w_next


def _build_small_state_sensors(
    cpp_mod: Any,
    mag_chol: np.ndarray,
    gyro_chol: np.ndarray,
    tracker_chol: np.ndarray,
) -> tuple[list[Sensor], Any, list[Any]]:
    mag = Magnetometer(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        10.0,
        mag_chol @ mag_chol.T,
        np.zeros(3),
        estimate_bias=True,
    )
    gyro = Gyroscope(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        10.0,
        gyro_chol @ gyro_chol.T,
        np.zeros(3),
        estimate_bias=False,
    )
    tracker = AutonomousStarTracker(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        10.0,
        tracker_chol @ tracker_chol.T,
        np.zeros(3),
    )
    py_sensors = cast(list[Sensor], [mag, gyro, tracker])
    py_cfg = prepare_sensors(
        py_sensors,
        Environment(
            magnetic_field=cast(Any, object()),
            ephemeris=cast(EphemerisModel, object()),
        ),
    )

    cpp_mag = cpp_mod.Sensor()
    cpp_mag.code = 1
    cpp_mag.orientation = IDENTITY
    cpp_mag.misalignment = IDENTITY
    cpp_mag.noise_cholesky = mag_chol
    cpp_mag.saturation = 10.0
    cpp_mag.offset = int(py_cfg[9][0])
    cpp_mag.estimate_bias = True

    cpp_gyro = cpp_mod.Sensor()
    cpp_gyro.code = 0
    cpp_gyro.orientation = IDENTITY
    cpp_gyro.misalignment = IDENTITY
    cpp_gyro.noise_cholesky = gyro_chol
    cpp_gyro.saturation = 10.0
    cpp_gyro.offset = int(py_cfg[9][1])
    cpp_gyro.estimate_bias = False

    cpp_tracker = cpp_mod.Sensor()
    cpp_tracker.code = 2
    cpp_tracker.orientation = IDENTITY
    cpp_tracker.misalignment = IDENTITY
    cpp_tracker.noise_cholesky = tracker_chol
    cpp_tracker.saturation = 10.0
    cpp_tracker.offset = int(py_cfg[9][2])
    cpp_tracker.estimate_bias = False

    return py_sensors, py_cfg, [cpp_mag, cpp_gyro, cpp_tracker]


@pytest.mark.parametrize(
    ("class_name", "predict_name", "step_name", "is_ukf"),
    AUGMENTED_SPECS,
    ids=[spec[0] for spec in AUGMENTED_SPECS],
)
def test_augmented_ukf_srukf_converge_small_mag_bias_and_torque(
    adcs_backends: dict[str, Any],
    class_name: str,
    predict_name: str,
    step_name: str,
    is_ukf: bool,
) -> None:
    """Verify convergence on ~1e-8 T mag bias and ~1e-7 N m torque across backends."""
    del predict_name
    mods = _estimator_modules(adcs_backends)

    mag_chol = np.eye(3) * 5.0e-9
    gyro_chol = np.eye(3) * 1.0e-5
    tracker_chol = np.eye(3) * 1.0e-4
    py_sensors, py_cfg, cpp_sensors = _build_small_state_sensors(
        mods["cpp"], mag_chol, gyro_chol, tracker_chol
    )

    sat_inertia = np.diag([0.05, 0.06, 0.07])
    true_mag_bias = np.array([2.0e-8, -1.5e-8, 3.0e-8])
    true_torque = np.array([1.5e-7, -2.0e-7, 1.0e-7])

    q_true = normalize_quaternion(np.array([0.9, 0.2, -0.3, 0.25]))
    w_true = np.array([0.05, -0.04, 0.06])

    q0 = q_true.copy()
    w0 = w_true.copy()
    p0 = np.diag(
        np.concatenate(
            [
                np.full(3, 1.0e-6),
                np.full(3, 1.0e-8),
                np.full(3, (5.0e-8) ** 2),
                np.full(3, (3.0e-7) ** 2),
            ]
        )
    )
    accel_psd = np.eye(3) * 1.0e-12

    kwargs: dict[str, Any] = {
        "sensor_bias_psd": 0.0,
        "initial_sensor_bias": np.zeros(3),
        "estimate_inertia": False,
        "estimate_residual_dipole": False,
        "estimate_external_torque": True,
        "initial_external_torque": np.zeros(3),
        "external_torque_psd": 0.0,
    }
    if is_ukf:
        kwargs.update({"alpha": 0.5, "beta": 2.0, "kappa": 0.0})

    estimators = {
        name: getattr(api, class_name)(q0, w0, p0, accel_psd, **kwargs)
        for name, api in adcs_backends.items()
    }
    prepared = {name: est.prepare() for name, est in estimators.items()}
    configs = {
        name: est.build_augmented_config(
            cpp_sensors if name == "cpp" else py_sensors,
            sat_inertia,
        )
        for name, est in estimators.items()
    }
    aug_state0, aug_psd, aug_meta, sensor_bias_map, nom_inertia = configs["python"]

    states = {
        name: (prepared[name][0], prepared[name][1], aug_state0.copy(), prepared[name][2])
        for name in mods
    }
    ref_a = prepared["python"][3]

    dt = 0.2
    applied_torque = np.zeros(3)
    wheel_momentum = np.zeros(3)
    ukf_args = (0.5, 2.0, 0.0) if is_ukf else ()

    for step_idx in range(60):
        t = step_idx * dt
        mag_field_i = np.array(
            [
                2.5e-5 * np.cos(0.15 * t),
                2.0e-5 * np.sin(0.15 * t),
                3.0e-5 * np.cos(0.1 * t + 0.4),
            ]
        )
        q_true, w_true = _propagate_truth(q_true, w_true, sat_inertia, true_torque, dt)
        mag_meas = (
            rotate_inertial_to_sensor(mag_field_i, q_true, IDENTITY, IDENTITY)
            + true_mag_bias
        )
        readings = np.empty(10, dtype=np.float64)
        readings[int(py_cfg[9][0]) : int(py_cfg[9][0]) + 3] = mag_meas
        readings[int(py_cfg[9][1]) : int(py_cfg[9][1]) + 3] = w_true
        readings[int(py_cfg[9][2]) : int(py_cfg[9][2]) + 4] = q_true
        cpp_sensors[0].reference = mag_field_i
        refs = np.array([mag_field_i, np.zeros(3), np.zeros(3)])

        for name, mod in mods.items():
            q, w, a_state, p = states[name]
            step_fn = getattr(mod, step_name)
            if name == "cpp":
                states[name] = step_fn(
                    q,
                    w,
                    a_state,
                    p,
                    ref_a,
                    aug_psd,
                    aug_meta,
                    sensor_bias_map,
                    nom_inertia,
                    applied_torque,
                    wheel_momentum,
                    dt,
                    readings,
                    cpp_sensors,
                    mag_field_i,
                    *ukf_args,
                )
            else:
                states[name] = step_fn(
                    q,
                    w,
                    a_state,
                    p,
                    ref_a,
                    aug_psd,
                    aug_meta,
                    sensor_bias_map,
                    nom_inertia,
                    applied_torque,
                    wheel_momentum,
                    dt,
                    readings,
                    py_cfg,
                    refs,
                    *ukf_args,
                )

    for name in ("python", "cpp", "rust"):
        _, _, aug_est, p_est = states[name]
        mag_bias_est = aug_est[:3]
        torque_est = aug_est[3:6]

        np.testing.assert_allclose(
            mag_bias_est,
            true_mag_bias,
            atol=5.0e-9,
            err_msg=f"{name} mag bias failed to converge",
        )
        np.testing.assert_allclose(
            torque_est,
            true_torque,
            atol=4.0e-8,
            err_msg=f"{name} external torque failed to converge",
        )
        # Ensure covariance diagonal on mag bias was NOT inflated by an absolute 1e-14 floor.
        mag_var = np.diag(p_est)[6:9]
        assert np.all(mag_var < 1.0e-15), f"{name} mag bias variance inflated: {mag_var}"

    for name in ("cpp", "rust"):
        for idx in range(4):
            np.testing.assert_allclose(
                states[name][idx],
                states["python"][idx],
                atol=1.0e-12,
                rtol=1.0e-6,
                err_msg=f"{name} vs python mismatch on output[{idx}]",
            )


@pytest.mark.parametrize(
    ("class_name", "py_submod", "cpp_predict_name", "has_ukf_params"),
    [
        ("AttitudeSequentialUKF", "attitude_sequential_ukf", "ukf_predict", True),
        ("AttitudeBatchedUKF", "attitude_batched_ukf", "batched_ukf_predict", True),
        ("AttitudeSequentialSRUKF", "attitude_sequential_srukf", "srukf_predict", False),
    ],
)
def test_6state_ukf_srukf_preserve_small_covariance_scale(
    adcs_backends: dict[str, Any],
    class_name: str,
    py_submod: str,
    cpp_predict_name: str,
    has_ukf_params: bool,
) -> None:
    """Verify 6-state UKF/SRUKF predict preserves 1e-16 covariance entries without 1e-14 inflation."""
    mods = _estimator_modules(adcs_backends)
    py_kernel_mod = import_module(
        f"GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.{py_submod}"
    )
    q0 = rotation_vector_to_quaternion(np.array([0.05, -0.02, 0.03]))
    w0 = np.array([1.0e-8, -2.0e-8, 1.5e-8])
    p0 = np.diag([1.0e-3, 1.0e-3, 1.0e-3, 1.0e-16, 1.0e-16, 1.0e-16])
    accel_psd = np.zeros((3, 3))
    ukf_args = (0.5, 2.0, 0.0) if has_ukf_params else ()

    preds = {}
    for name, api in adcs_backends.items():
        est = getattr(api, class_name)(q0, w0, p0, accel_psd)
        q, w, p, a = est.prepare()
        if name == "python":
            preds[name] = py_kernel_mod.predict(q, w, p, a, 0.0, *ukf_args)
        else:
            preds[name] = getattr(mods[name], cpp_predict_name)(q, w, p, a, 0.0, *ukf_args)

    for name in ("python", "cpp", "rust"):
        p_pred = preds[name][2]
        assert np.all(np.diag(p_pred)[3:6] < 1.0e-15), (
            f"{name} small rate variance inflated: {np.diag(p_pred)[3:6]}"
        )
        np.testing.assert_allclose(np.diag(p_pred)[3:6], 1.0e-16, rtol=1.0e-5)
        if name != "python":
            for idx in range(3):
                np.testing.assert_allclose(
                    preds[name][idx],
                    preds["python"][idx],
                    atol=1.0e-12,
                    rtol=1.0e-7,
                    err_msg=f"{name} vs python mismatch on [{idx}]",
                )
