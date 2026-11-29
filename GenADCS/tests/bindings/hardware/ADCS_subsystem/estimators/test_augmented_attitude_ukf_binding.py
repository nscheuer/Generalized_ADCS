"""Python-facing binding tests for C++ and Rust AugmentedAttitudeUKF."""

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


def test_augmented_ukf_numpy_roundtrip_and_hyperparameters(
    subsystem_backend: Any, subsystem_backend_name: str
) -> None:
    record_arg: Any = (
        {"estimated_rate", "estimated_external_torque"}
        if subsystem_backend_name == "cpp"
        else ("estimated_rate", "estimated_external_torque")
    )
    inertia = np.diag([1.0, 2.0, 3.0])
    ukf = subsystem_backend.AugmentedAttitudeUKF(
        [2.0, 0.0, 0.0, 0.0],
        (0.1, -0.2, 0.3),
        np.eye(9) * 0.25,
        1e-5,
        estimate_external_torque=True,
        initial_external_torque=[0.01, -0.02, 0.03],
        external_torque_psd=1e-6,
        inertia=inertia,
        alpha=0.5,
        beta=2.0,
        kappa=0.0,
        record=record_arg,
    )

    assert ukf.alpha == pytest.approx(0.5)
    assert ukf.beta == pytest.approx(2.0)
    assert ukf.kappa == pytest.approx(0.0)
    np.testing.assert_allclose(ukf.ukf_params, [0.5, 2.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(ukf.quaternion, IDENTITY, atol=1e-15)
    np.testing.assert_allclose(ukf.rate, [0.1, -0.2, 0.3], atol=1e-15)
    np.testing.assert_allclose(ukf.covariance, np.eye(9) * 0.25, atol=1e-15)
    np.testing.assert_allclose(ukf.acceleration_psd, np.eye(3) * 1e-5, atol=1e-15)
    assert ukf.estimate_external_torque is True
    np.testing.assert_allclose(ukf.inertia, inertia, atol=1e-15)
    assert ukf.record == frozenset({"estimated_rate", "estimated_external_torque"})

    q, w, p, a = ukf.prepare()
    assert (q.shape, w.shape, p.shape, a.shape) == ((4,), (3,), (9, 9), (3, 3))
    q[0] = 99.0
    p[0, 0] = 99.0
    np.testing.assert_allclose(ukf.quaternion, IDENTITY, atol=1e-15)
    np.testing.assert_allclose(ukf.covariance, np.eye(9) * 0.25, atol=1e-15)

    aug_state, aug_psd, aug_meta, sbm, nom_j = ukf.build_augmented_config([])
    assert aug_state.shape == (3,)
    assert aug_psd.shape == (3,)
    assert aug_meta.shape == (8,)
    assert sbm.shape == (0, 2)
    np.testing.assert_allclose(nom_j, inertia, atol=1e-15)


def test_augmented_ukf_kernel_bindings_roundtrip(
    subsystem_backend: Any, subsystem_backend_name: str
) -> None:
    mod = _estimator_module(subsystem_backend_name)
    ukf = subsystem_backend.AugmentedAttitudeUKF(
        IDENTITY,
        [0.4, -0.2, 0.1],
        np.eye(9) * 0.1,
        1e-5,
        estimate_external_torque=True,
        external_torque_psd=1e-6,
        inertia=np.diag([1.0, 1.5, 2.0]),
        alpha=0.5,
        beta=2.0,
        kappa=0.0,
    )
    aug_state, aug_psd, aug_meta, sbm, nom_j = ukf.build_augmented_config([])

    q1, w1, a1, p1 = mod.predict_augmented_ukf(
        ukf.quaternion,
        ukf.rate,
        aug_state,
        ukf.covariance,
        ukf.acceleration_psd,
        aug_psd,
        aug_meta,
        nom_j,
        np.zeros(3),
        np.zeros(3),
        np.zeros(3),
        0.2,
        0.5,
        2.0,
        0.0,
    )
    assert (q1.shape, w1.shape, a1.shape, p1.shape) == ((4,), (3,), (3,), (9, 9))
    np.testing.assert_allclose(np.linalg.norm(q1), 1.0, atol=1e-14)
    assert np.linalg.eigvalsh(p1).min() >= -1e-12

    q2, w2, a2, p2 = mod.step_augmented_ukf(
        ukf.quaternion,
        ukf.rate,
        aug_state,
        ukf.covariance,
        ukf.acceleration_psd,
        aug_psd,
        aug_meta,
        sbm,
        nom_j,
        np.zeros(3),
        np.zeros(3),
        0.1,
        np.zeros(3),
        _single_gyro_arg(mod, subsystem_backend_name),
        alpha=0.5,
        beta=2.0,
        kappa=0.0,
    )
    assert (q2.shape, w2.shape, a2.shape, p2.shape) == ((4,), (3,), (3,), (9, 9))
    assert np.linalg.norm(w2) < 0.05


def test_augmented_ukf_error_mapping_to_python_exceptions(
    subsystem_backend: Any,
) -> None:
    w = np.zeros(3)
    p = np.eye(6) * 0.1

    with pytest.raises(ValueError):
        subsystem_backend.AugmentedAttitudeUKF(np.zeros(4), w, p, 1e-5)
    with pytest.raises(ValueError):
        subsystem_backend.AugmentedAttitudeUKF(
            IDENTITY, w, np.eye(12) * 0.1, 1e-5, estimate_inertia=True
        )
    with pytest.raises(ValueError):
        subsystem_backend.AugmentedAttitudeUKF(IDENTITY, w, p, 1e-5, alpha=0.0)
    with pytest.raises(ValueError):
        subsystem_backend.AugmentedAttitudeUKF(IDENTITY, w, p, 1e-5, kappa=-6.0)
