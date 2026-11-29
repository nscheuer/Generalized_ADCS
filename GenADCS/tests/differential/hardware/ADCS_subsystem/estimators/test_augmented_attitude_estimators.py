"""Fast differential tests for AugmentedAttitudeMEKF, AugmentedAttitudeUKF, and AugmentedAttitudeSRUKF."""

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

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])

ESTIMATOR_SPECS = [
    ("AugmentedAttitudeMEKF", "predict_augmented", "step_augmented", False),
    ("AugmentedAttitudeUKF", "predict_augmented_ukf", "step_augmented_ukf", True),
    ("AugmentedAttitudeSRUKF", "predict_augmented_srukf", "step_augmented_srukf", True),
]


def _estimator_modules(adcs_backends: dict[str, Any]) -> dict[str, Any]:
    return {
        name: import_module(f"{api.__name__}.estimator.attitude_estimator")
        for name, api in adcs_backends.items()
    }


def _build_sensors(cpp_mod: Any) -> tuple[list[Sensor], Any, list[Any]]:
    chol_m = np.eye(3) * 1e-3
    mag = Magnetometer(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        10.0,
        chol_m @ chol_m.T,
        np.zeros(3),
    )
    ori_g = np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0])
    chol_g = np.diag([1e-3, 1.5e-3, 2e-3])
    gyro = Gyroscope(
        np.zeros(3),
        ori_g,
        IDENTITY,
        10.0,
        chol_g @ chol_g.T,
        np.zeros(3),
        estimate_bias=True,
    )
    chol_t = np.diag([2e-3, 2e-3, 3e-3])
    tracker = AutonomousStarTracker(
        np.zeros(3),
        IDENTITY,
        IDENTITY,
        10.0,
        chol_t @ chol_t.T,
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
    cpp_mag.noise_cholesky = chol_m
    cpp_mag.offset = int(py_cfg[9][0])
    cpp_mag.estimate_bias = False

    cpp_gyro = cpp_mod.Sensor()
    cpp_gyro.code = 0
    cpp_gyro.orientation = ori_g
    cpp_gyro.misalignment = IDENTITY
    cpp_gyro.noise_cholesky = chol_g
    cpp_gyro.offset = int(py_cfg[9][1])
    cpp_gyro.estimate_bias = True

    cpp_tracker = cpp_mod.Sensor()
    cpp_tracker.code = 2
    cpp_tracker.orientation = IDENTITY
    cpp_tracker.misalignment = IDENTITY
    cpp_tracker.noise_cholesky = chol_t
    cpp_tracker.offset = int(py_cfg[9][2])
    cpp_tracker.estimate_bias = False

    return py_sensors, py_cfg, [cpp_mag, cpp_gyro, cpp_tracker]


def _make_estimator(api: Any, class_name: str, is_ukf: bool) -> Any:
    q0 = np.array([1.2, 0.05, -0.03, 0.02])
    w0 = np.array([0.08, -0.05, 0.12])
    p0 = np.diag(np.concatenate([np.full(6, 0.1), np.full(15, 1e-3)]))
    psd = np.diag([1e-5, 2e-5, 1.5e-5])
    kwargs: dict[str, Any] = {
        "sensor_bias_psd": 1e-8,
        "initial_sensor_bias": np.array([0.002, -0.001, 0.003]),
        "estimate_inertia": True,
        "initial_inertia": np.array([1.2, 1.5, 1.8, 0.02, -0.01, 0.03]),
        "inertia_psd": 1e-9,
        "estimate_residual_dipole": True,
        "initial_residual_dipole": np.array([0.01, -0.02, 0.005]),
        "residual_dipole_psd": 1e-8,
        "estimate_external_torque": True,
        "initial_external_torque": np.array([1e-5, -2e-5, 1.5e-5]),
        "external_torque_psd": 1e-10,
    }
    if is_ukf:
        kwargs.update({"alpha": 0.5, "beta": 2.0, "kappa": 0.0})
    return getattr(api, class_name)(q0, w0, p0, psd, **kwargs)


@pytest.mark.parametrize(
    ("class_name", "predict_name", "step_name", "is_ukf"),
    ESTIMATOR_SPECS,
    ids=[spec[0] for spec in ESTIMATOR_SPECS],
)
def test_augmented_prepare_predict_and_step_match(
    adcs_backends: dict[str, Any],
    class_name: str,
    predict_name: str,
    step_name: str,
    is_ukf: bool,
) -> None:
    mods = _estimator_modules(adcs_backends)
    py_sensors, py_cfg, cpp_sensors = _build_sensors(mods["cpp"])
    sat_inertia = np.diag([1.2, 1.5, 1.8])

    estimators = {
        name: _make_estimator(api, class_name, is_ukf)
        for name, api in adcs_backends.items()
    }
    prepared = {name: est.prepare() for name, est in estimators.items()}
    ref_q, ref_w, ref_p, ref_a = prepared["python"]
    for name in ("cpp", "rust"):
        q, w, p, a = prepared[name]
        np.testing.assert_allclose(q, ref_q, atol=1e-13, err_msg=name)
        np.testing.assert_allclose(w, ref_w, atol=1e-13, err_msg=name)
        np.testing.assert_allclose(p, ref_p, atol=1e-13, err_msg=name)
        np.testing.assert_allclose(a, ref_a, atol=1e-13, err_msg=name)

    configs = {
        name: est.build_augmented_config(
            cpp_sensors if name == "cpp" else py_sensors,
            sat_inertia,
        )
        for name, est in estimators.items()
    }
    aug_state, aug_psd, aug_meta, sensor_bias_map, nom_inertia = configs["python"]
    for name in ("cpp", "rust"):
        for idx in range(5):
            np.testing.assert_allclose(
                configs[name][idx], configs["python"][idx], atol=1e-14, err_msg=f"{name}[{idx}]"
            )

    applied_torque = np.array([2e-4, -1e-4, 5e-5])
    wheel_momentum = np.array([0.01, -0.005, 0.008])
    mag_field_i = np.array([2.5e-5, -1.0e-5, 3.5e-5])
    ukf_args = (0.5, 2.0, 0.0) if is_ukf else ()

    pred = {
        name: getattr(mod, predict_name)(
            ref_q,
            ref_w,
            aug_state,
            ref_p,
            ref_a,
            aug_psd,
            aug_meta,
            nom_inertia,
            applied_torque,
            wheel_momentum,
            mag_field_i,
            0.1,
            *ukf_args,
        )
        for name, mod in mods.items()
    }
    for name in ("cpp", "rust"):
        for idx in range(4):
            np.testing.assert_allclose(
                pred[name][idx], pred["python"][idx], atol=1e-10, rtol=1e-7, err_msg=f"{name} predict[{idx}]"
            )

    cpp_sensors[0].reference = mag_field_i
    refs = np.array([mag_field_i, np.zeros(3), np.zeros(3)])
    ticks = [
        np.array([0.08, -0.05, 0.12, np.nan, np.nan, np.nan, 0.999, 0.02, -0.01, 0.01]),
        np.array([0.075, -0.048, 0.118, 2.4e-5, -1.1e-5, 3.4e-5, np.nan, np.nan, np.nan, np.nan]),
    ]
    states = {
        name: (ref_q.copy(), ref_w.copy(), aug_state.copy(), ref_p.copy())
        for name in mods
    }
    for tick, readings in enumerate(ticks):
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
                    0.1,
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
                    0.1,
                    readings,
                    py_cfg,
                    refs,
                    *ukf_args,
                )
        for name in ("cpp", "rust"):
            for idx in range(4):
                np.testing.assert_allclose(
                    states[name][idx],
                    states["python"][idx],
                    atol=1e-8,
                    rtol=1e-6,
                    err_msg=f"{name} tick {tick} [{idx}]",
                )
