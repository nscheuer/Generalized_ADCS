"""Python-facing binding tests for C++ and Rust AugmentedAttitudeMEKF."""

from importlib import import_module
from typing import Any

import numpy as np
import pytest

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _estimator_module(backend_name: str) -> Any:
    return import_module(
        f"GenADCS.backends.{backend_name}.hardware.ADCS_subsystem.estimator.attitude_estimator"
    )


def _single_gyro_arg(mod: Any, backend_name: str) -> Any:
    if backend_name == "cpp":
        sensor = mod.Sensor()
        sensor.code = 0
        sensor.noise_cholesky = np.eye(3) * 1e-3
        return [sensor]
    return (
        np.array([0], dtype=np.int64),
        np.array([[1.0, 0.0, 0.0, 0.0]]),
        np.array([[1.0, 0.0, 0.0, 0.0]]),
        np.zeros((1, 6)),
        np.eye(6)[None, :, :] * 1e-3,
        np.array([[0.0, 0.0, 1.0]]),
        np.zeros((1, 2)),
        np.zeros((1, 3)),
        np.array([True]),
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int64),
        np.array([0], dtype=np.int64),
    )


def test_augmented_mekf_numpy_roundtrip_and_state_access(
    subsystem_backend: Any, subsystem_backend_name: str
) -> None:
    record_arg: Any = (
        {"estimated_attitude", "estimated_external_torque"}
        if subsystem_backend_name == "cpp"
        else ("estimated_attitude", "estimated_external_torque")
    )
    inertia = np.diag([1.0, 2.0, 3.0])
    est = subsystem_backend.AugmentedAttitudeMEKF(
        [2.0, 0.0, 0.0, 0.0],
        np.array([0.1, -0.2, 0.3], dtype=np.float32),
        np.eye(9) * 0.25,
        1e-4,
        estimate_external_torque=True,
        initial_external_torque=[0.01, -0.02, 0.03],
        external_torque_psd=1e-6,
        inertia=inertia,
        record=record_arg,
    )

    assert est.quaternion.shape == (4,)
    assert est.rate.shape == (3,)
    assert est.covariance.shape == (9, 9)
    assert est.acceleration_psd.shape == (3, 3)
    np.testing.assert_allclose(est.quaternion, IDENTITY, atol=1e-14)
    np.testing.assert_allclose(est.rate, [0.1, -0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(est.acceleration_psd, np.eye(3) * 1e-4, atol=1e-14)
    assert est.estimate_external_torque is True
    np.testing.assert_allclose(est.initial_external_torque, [0.01, -0.02, 0.03], atol=1e-14)
    np.testing.assert_allclose(est.external_torque_psd, [1e-6, 1e-6, 1e-6], atol=1e-14)
    np.testing.assert_allclose(est.inertia, inertia, atol=1e-14)
    assert est.record == frozenset({"estimated_attitude", "estimated_external_torque"})

    q, w, p, a = est.prepare()
    assert (q.shape, w.shape, p.shape, a.shape) == ((4,), (3,), (9, 9), (3, 3))
    q[0] = 42.0
    p[0, 0] = 42.0
    np.testing.assert_allclose(est.quaternion, IDENTITY, atol=1e-14)
    np.testing.assert_allclose(est.covariance, np.eye(9) * 0.25, atol=1e-14)

    aug_state, aug_psd, aug_meta, sbm, nom_j = est.build_augmented_config([])
    assert aug_state.shape == (3,)
    assert aug_psd.shape == (3,)
    assert aug_meta.shape == (8,)
    assert sbm.shape == (0, 2)
    np.testing.assert_allclose(nom_j, inertia, atol=1e-14)


def test_augmented_mekf_kernel_bindings_roundtrip(
    subsystem_backend: Any, subsystem_backend_name: str
) -> None:
    mod = _estimator_module(subsystem_backend_name)
    est = subsystem_backend.AugmentedAttitudeMEKF(
        IDENTITY,
        [0.4, -0.2, 0.1],
        np.eye(9) * 0.1,
        1e-5,
        estimate_external_torque=True,
        external_torque_psd=1e-6,
        inertia=np.diag([1.0, 1.5, 2.0]),
    )
    aug_state, aug_psd, aug_meta, sbm, nom_j = est.build_augmented_config([])

    q1, w1, a1, p1 = mod.predict_augmented(
        est.quaternion,
        est.rate,
        aug_state,
        est.covariance,
        est.acceleration_psd,
        aug_psd,
        aug_meta,
        nom_j,
        np.zeros(3),
        np.zeros(3),
        np.zeros(3),
        0.2,
    )
    assert (q1.shape, w1.shape, a1.shape, p1.shape) == ((4,), (3,), (3,), (9, 9))
    np.testing.assert_allclose(np.linalg.norm(q1), 1.0, atol=1e-14)

    h = np.zeros((3, 9))
    h[:, 3:6] = np.eye(3)
    q2, w2, a2, p2 = mod.correct_augmented(
        q1, w1, a1, p1, -w1, h, np.eye(3) * 1e-4
    )
    assert (q2.shape, w2.shape, a2.shape, p2.shape) == ((4,), (3,), (3,), (9, 9))
    assert np.linalg.norm(w2) < 0.05

    q3, w3, a3, p3 = mod.step_augmented(
        est.quaternion,
        est.rate,
        aug_state,
        est.covariance,
        est.acceleration_psd,
        aug_psd,
        aug_meta,
        sbm,
        nom_j,
        np.zeros(3),
        np.zeros(3),
        0.1,
        np.zeros(3),
        _single_gyro_arg(mod, subsystem_backend_name),
    )
    assert (q3.shape, w3.shape, a3.shape, p3.shape) == ((4,), (3,), (3,), (9, 9))
    assert np.linalg.norm(w3) < 0.05


def test_augmented_mekf_error_mapping_to_python_exceptions(
    subsystem_backend: Any,
) -> None:
    w = np.zeros(3)
    p = np.eye(6) * 0.1

    with pytest.raises(ValueError):
        subsystem_backend.AugmentedAttitudeMEKF(np.zeros(4), w, p, 1e-4)
    with pytest.raises(ValueError):
        subsystem_backend.AugmentedAttitudeMEKF(
            IDENTITY, w, np.eye(12) * 0.1, 1e-4, estimate_inertia=True
        )
    with pytest.raises(ValueError):
        subsystem_backend.AugmentedAttitudeMEKF(
            IDENTITY,
            w,
            np.eye(9) * 0.1,
            1e-4,
            estimate_external_torque=True,
            external_torque_psd=-1.0,
        )
