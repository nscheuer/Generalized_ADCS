"""Estimate handoff between attitude estimators, against independent references."""

from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSSubsystem,
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeEstimate,
    AttitudeMEKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    estimate_layout,
    export_estimate_arrays,
    import_estimate_arrays,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.runtime import (
    prepare_augmented_estimator,
    prepare_estimator,
    prepare_ukf_params,
    update_augmented_estimator,
    update_estimator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    FineSunSensor,
    Gyroscope,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
PSD = 1e-6


# Independent quaternion helpers (Hamilton, scalar first).
def _multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.concatenate(
        ([a[0] * b[0] - a[1:] @ b[1:]], a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:]))
    )


def _exp(v: np.ndarray) -> np.ndarray:
    angle = np.linalg.norm(v)
    if angle == 0.0:
        return IDENTITY.copy()
    return np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * v / angle))


def _log(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q)
    q = -q if q[0] < 0 else q
    s = np.linalg.norm(q[1:])
    return np.zeros(3) if s == 0.0 else q[1:] * (2.0 * np.arctan2(s, q[0]) / s)


def _spd(n: int, seed: int, scale: float) -> np.ndarray:
    a = np.random.default_rng(seed).normal(size=(n, n))
    return scale * (a @ a.T / n + 0.1 * np.eye(n))


Q_HAT = _exp(np.array([0.3, -0.7, 1.1]))
W_HAT = np.array([0.01, -0.02, 0.03])


def _sensors() -> list[Any]:
    gyro = Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True)
    tracker = AutonomousStarTracker(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3))
    sun = FineSunSensor(
        np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * 1e-6, np.zeros(2), np.array([1.0, 1.0]), estimate_bias=True
    )
    return [gyro, tracker, sun]


AUG_NAMES = ("sensor_bias:0", "sensor_bias:2", "inertia", "residual_dipole", "external_torque")


def _augmented(cls: Any, p: np.ndarray, q: np.ndarray = Q_HAT, w: np.ndarray = W_HAT, **extra: Any) -> Any:
    return cls(
        q,
        w,
        p,
        PSD,
        sensor_bias_psd=1e-9,
        initial_sensor_bias=np.array([1e-3, -2e-3, 3e-3, 4e-3, -5e-3]),
        estimate_inertia=True,
        initial_inertia=np.array([0.2, 0.3, 0.4, 0.01, 0.0, -0.01]),
        inertia_psd=1e-8,
        estimate_residual_dipole=True,
        initial_residual_dipole=np.array([0.01, 0.02, 0.03]),
        residual_dipole_psd=1e-7,
        estimate_external_torque=True,
        initial_external_torque=np.array([1e-6, 2e-6, 3e-6]),
        external_torque_psd=1e-12,
        **extra,
    )


PLAIN = [
    (AttitudeMEKF, {}),
    (AttitudeSequentialUKF, {"alpha": 0.3, "kappa": 1.0}),
    (AttitudeBatchedUKF, {"alpha": 0.5}),
    (AttitudeSequentialSRUKF, {"beta": 1.0}),
]
AUGMENTED = [
    (AugmentedAttitudeMEKF, {}),
    (AugmentedAttitudeUKF, {"alpha": 0.5}),
    (AugmentedAttitudeSRUKF, {"alpha": 0.5}),
]


@pytest.mark.parametrize(("cls", "kwargs"), PLAIN, ids=lambda v: getattr(v, "__name__", ""))
def test_plain_round_trip_is_identity(cls: Any, kwargs: dict[str, float]) -> None:
    p = _spd(6, 7, 1e-4)
    source = cls(Q_HAT, W_HAT, p, PSD, **kwargs)
    estimate = source.export_estimate()
    assert estimate.names == ("attitude", "rate")
    np.testing.assert_array_equal(estimate.covariance, p)
    np.testing.assert_array_equal(estimate.mean, np.concatenate((np.zeros(3), W_HAT)))
    blank = cls(IDENTITY, np.zeros(3), np.eye(6), PSD, **kwargs)
    result, report = blank.import_estimate(estimate)
    assert type(result) is cls
    assert report.copied == ("attitude", "rate") and report.kept == () and report.dropped == ()
    for name, value in kwargs.items():
        assert getattr(result, name) == value
    np.testing.assert_array_equal(result.covariance, p)
    np.testing.assert_array_equal(result.rate, W_HAT)
    np.testing.assert_allclose(result.quaternion, Q_HAT, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(result.export_estimate().covariance, p)


def test_ekf_round_trip_on_a_tangent_covariance() -> None:
    # Every EKF step projects P with (I - q q^T); start from such a P.
    p6 = _spd(6, 3, 1e-4)
    ekf, _ = AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7), PSD).import_estimate(
        AttitudeMEKF(Q_HAT, W_HAT, p6, PSD).export_estimate()
    )
    again, _ = AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7), PSD).import_estimate(ekf.export_estimate())
    np.testing.assert_allclose(again.covariance, ekf.covariance, rtol=0, atol=1e-18)
    np.testing.assert_allclose(ekf.export_estimate().covariance, p6, rtol=0, atol=1e-18)


def test_ekf_raw_prior_loses_its_radial_component() -> None:
    p7 = np.eye(7) * 1e-3
    back, _ = AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7), PSD).import_estimate(
        AttitudeEKF(Q_HAT, W_HAT, p7, PSD).export_estimate()
    )
    projector = np.eye(7)
    projector[:4, :4] -= np.outer(Q_HAT, Q_HAT)
    np.testing.assert_allclose(back.covariance, projector @ p7 @ projector, rtol=0, atol=1e-18)


def test_ekf_mapping_at_identity_is_analytic() -> None:
    # G(identity) = 1/2 [0; I]: the vector-part block is P/4, the
    # vector-rate cross term P/2 and the scalar row zero.
    p6 = np.diag([4e-4, 8e-4, 1.2e-3, 1e-6, 2e-6, 3e-6])
    p6[0, 3] = p6[3, 0] = 2e-6
    estimate = AttitudeEstimate(IDENTITY, (("attitude", 3), ("rate", 3)), np.zeros(6), p6)
    ekf, _ = AttitudeEKF(Q_HAT, W_HAT, np.eye(7), PSD).import_estimate(estimate)
    expected = np.zeros((7, 7))
    expected[1:4, 1:4] = np.diag([1e-4, 2e-4, 3e-4])
    expected[4:, 4:] = np.diag([1e-6, 2e-6, 3e-6])
    expected[1, 4] = expected[4, 1] = 1e-6
    np.testing.assert_allclose(ekf.covariance, expected, rtol=0, atol=1e-20)


def test_ekf_mapping_matches_monte_carlo() -> None:
    n = 200_000
    p6 = _spd(6, 11, 1e-6)
    rng = np.random.default_rng(42)
    ekf, _ = AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7), PSD).import_estimate(
        AttitudeEstimate(Q_HAT, (("attitude", 3), ("rate", 3)), np.concatenate((np.zeros(3), W_HAT)), p6)
    )

    def check(samples: np.ndarray, expected: np.ndarray) -> None:
        sample_cov = samples.T @ samples / samples.shape[0]
        d = np.diag(expected)
        tolerance = 6.0 * np.sqrt((np.outer(d, d) + expected**2) / samples.shape[0]) + 1e-15
        assert np.all(np.abs(sample_cov - expected) <= tolerance)

    # Import: dtheta ~ N(0, P6), q = Exp(dtheta) q_hat.
    d = rng.multivariate_normal(np.zeros(6), p6, size=n)
    x = np.empty((n, 7))
    for k in range(n):
        x[k, :4] = _multiply(_exp(d[k, :3]), Q_HAT) - Q_HAT
    x[:, 4:] = d[:, 3:]
    check(x, ekf.covariance)

    # Export: [dq, dw] ~ N(0, P7), rotation-vector error of the normalized q.
    d7 = rng.multivariate_normal(np.zeros(7), ekf.covariance, size=n, method="eigh")
    conj = ekf.quaternion * np.array([1.0, -1.0, -1.0, -1.0])
    e = np.empty((n, 6))
    for k in range(n):
        e[k, :3] = _log(_multiply(ekf.quaternion + d7[k, :4], conj))
    e[:, 3:] = d7[:, 4:]
    exported = ekf.export_estimate()
    check(e, exported.covariance)
    np.testing.assert_allclose(exported.covariance, p6, rtol=0, atol=1e-20)


def test_hand_built_case_copies_keeps_and_drops() -> None:
    # Source blocks [rate, attitude, inertia, residual_dipole]; the target
    # estimates dipole and torque.
    cov = np.diag([4e-6] * 3 + [1e-4] * 3 + [1e-3] * 6 + [1e-2] * 3)
    for i, j, v in ((0, 3, 1e-6), (3, 12, 2e-4), (6, 12, 1e-4)):
        cov[i, j] = cov[j, i] = v
    mean = np.zeros(15)
    mean[:3] = [0.1, -0.2, 0.3]
    mean[6:9] = [0.1, 0.2, 0.3]
    mean[12:] = [0.01, 0.02, 0.03]
    source = AttitudeEstimate(
        Q_HAT, (("rate", 3), ("attitude", 3), ("inertia", 6), ("residual_dipole", 3)), mean, cov
    )
    target = AugmentedAttitudeMEKF(
        IDENTITY, np.zeros(3), np.eye(12) * 0.5, PSD,
        estimate_residual_dipole=True, initial_residual_dipole=[9.0, 9.0, 9.0],
        estimate_external_torque=True, initial_external_torque=[1e-5, 2e-5, 3e-5],
    )
    result, report = target.import_estimate(source)
    assert report.copied == ("attitude", "rate", "residual_dipole")
    assert report.kept == ("external_torque",)
    assert report.dropped == ("inertia",)
    np.testing.assert_allclose(result.quaternion, Q_HAT, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(result.rate, [0.1, -0.2, 0.3])
    np.testing.assert_array_equal(result.initial_residual_dipole, [0.01, 0.02, 0.03])
    np.testing.assert_array_equal(result.initial_external_torque, [1e-5, 2e-5, 3e-5])
    expected = np.diag([1e-4] * 3 + [4e-6] * 3 + [1e-2] * 3 + [0.5] * 3)
    expected[0, 3] = expected[3, 0] = 1e-6
    expected[0, 6] = expected[6, 0] = 2e-4
    np.testing.assert_array_equal(result.covariance, expected)


@pytest.mark.parametrize(("cls", "kwargs"), AUGMENTED, ids=lambda v: getattr(v, "__name__", ""))
def test_augmented_round_trip_drop_and_keep(cls: Any, kwargs: dict[str, float]) -> None:
    sensors = _sensors()
    p = _spd(23, 3, 1e-3)
    source = _augmented(cls, p, **kwargs)
    estimate = source.export_estimate(sensors)
    assert estimate.names == ("attitude", "rate", *AUG_NAMES)
    np.testing.assert_array_equal(estimate.covariance, p)
    _, block_cov = estimate.block("sensor_bias:2")
    np.testing.assert_array_equal(block_cov, p[9:11, 9:11])

    blank = _augmented(cls, np.eye(23), q=IDENTITY, w=np.zeros(3), **kwargs)
    result, report = blank.import_estimate(estimate, sensors=ADCSSubsystem(sensors=sensors))
    assert report.kept == () and report.dropped == ()
    back = result.export_estimate(sensors)
    np.testing.assert_array_equal(back.covariance, p)
    np.testing.assert_array_equal(back.mean, estimate.mean)

    # Augmented -> plain drops the augmented blocks.
    plain, report = AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6), PSD).import_estimate(estimate)
    assert report.dropped == AUG_NAMES
    np.testing.assert_array_equal(plain.covariance, p[:6, :6])

    # Plain -> augmented keeps the target prior with zero cross terms.
    kept, report = source.import_estimate(plain.export_estimate(), sensors)
    assert report.kept == AUG_NAMES
    np.testing.assert_array_equal(kept.covariance[:6, 6:], 0.0)
    np.testing.assert_array_equal(kept.covariance[6:, 6:], p[6:, 6:])
    np.testing.assert_array_equal(kept.covariance[:6, :6], p[:6, :6])


def test_sensor_bias_width_mismatch_and_missing_sensors_raise() -> None:
    sensors = _sensors()
    source = _augmented(AugmentedAttitudeMEKF, _spd(23, 3, 1e-3))
    estimate = source.export_estimate(sensors)
    blocks = list(estimate.blocks)
    blocks[2], blocks[3] = ("sensor_bias:0", 2), ("sensor_bias:2", 3)
    wrong = AttitudeEstimate(estimate.quaternion, tuple(blocks), estimate.mean, estimate.covariance)
    with pytest.raises(ValueError, match="size"):
        source.import_estimate(wrong, sensors)
    with pytest.raises(ValueError, match="sensors="):
        source.export_estimate()


@pytest.mark.parametrize(
    ("blocks", "mean0", "match"),
    [
        ((("attitude", 3), ("attitude", 3)), 0.0, "unique"),
        ((("attitude", 3), ("residual_dipole", 3)), 0.0, "rate"),
        ((("attitude", 3), ("rate", 2)), 0.0, "size"),
        ((("attitude", 3), ("wheel_momentum", 3)), 0.0, "unknown"),
        ((("attitude", 3), ("rate", 3)), 1e-3, "attitude block mean"),
    ],
)
def test_estimate_validation(blocks: tuple[tuple[str, int], ...], mean0: float, match: str) -> None:
    n = sum(size for _, size in blocks)
    mean = np.zeros(n)
    mean[0] = mean0
    with pytest.raises(ValueError, match=match):
        AttitudeEstimate(IDENTITY, blocks, mean, np.eye(n))
    with pytest.raises(ValueError, match="semidefinite"):
        AttitudeEstimate(IDENTITY, (("attitude", 3), ("rate", 3)), np.zeros(6), -np.eye(6))


def _run(estimator: Any, sensors: list[Any], ticks: int = 5) -> list[np.ndarray]:
    """Run the compiled estimator update for a few ticks on fixed readings."""
    config = prepare_sensors(cast(list[Sensor], sensors), Environment(ephemeris=cast(EphemerisModel, object())))
    readings = np.concatenate(([0.011, -0.019, 0.031], _exp(np.array([0.3, -0.69, 1.1])), [np.nan, np.nan]))
    kind, q, w, p, a = prepare_estimator(estimator)
    aug, aug_psd, meta, bias_map, inertia = prepare_augmented_estimator(estimator, sensors)
    params = prepare_ukf_params(estimator)
    references = np.eye(3)  # inertial magnetic field, Sun and Earth directions
    for _ in range(ticks):
        if kind >= 6:
            update_augmented_estimator(
                q, w, aug, p, a, aug_psd, meta, bias_map, inertia, np.zeros(3), np.zeros(3),
                0.1, readings, config, references=references, estimator_kind=kind, ukf_params=params,
            )
        else:
            update_estimator(kind, q, w, p, a, 0.1, readings, config, references=references, ukf_params=params)
    return [q, w, aug, p]


@pytest.mark.parametrize(
    ("cls", "kwargs"), PLAIN + [(AttitudeEKF, {})] + AUGMENTED, ids=lambda v: getattr(v, "__name__", "")
)
def test_imported_filter_runs_like_a_directly_constructed_one(cls: Any, kwargs: dict[str, float]) -> None:
    sensors = _sensors()
    augmented = cls in (AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF)
    p6 = _spd(6, 5, 1e-4)
    estimate = AttitudeMEKF(Q_HAT, W_HAT, p6, PSD).export_estimate()
    if augmented:
        prior = _spd(23, 9, 1e-3)
        imported, _ = _augmented(cls, prior, q=IDENTITY, w=np.zeros(3), **kwargs).import_estimate(estimate, sensors)
        direct_p = prior.copy()
        direct_p[:6, :] = 0.0
        direct_p[:, :6] = 0.0
        direct_p[:6, :6] = p6
        direct = _augmented(cls, direct_p, q=imported.quaternion, **kwargs)
    elif cls is AttitudeEKF:
        imported, _ = AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7), PSD).import_estimate(estimate)
        # Independent lift G(q) = 1/2 [-q_v^T; q0 I - [q_v]x].
        q = imported.quaternion
        lift = np.zeros((7, 6))
        lift[0, :3] = -0.5 * q[1:]
        lift[1:4, :3] = 0.5 * (q[0] * np.eye(3) - np.array([[0, -q[3], q[2]], [q[3], 0, -q[1]], [-q[2], q[1], 0]]))
        lift[4:, 3:] = np.eye(3)
        np.testing.assert_allclose(imported.covariance, lift @ p6 @ lift.T, rtol=0, atol=1e-19)
        direct = AttitudeEKF(q, W_HAT, imported.covariance, PSD)
    else:
        imported, _ = cls(IDENTITY, np.zeros(3), np.eye(6), PSD, **kwargs).import_estimate(estimate)
        direct = cls(imported.quaternion, W_HAT, p6, PSD, **kwargs)
    np.testing.assert_allclose(imported.quaternion, Q_HAT, rtol=0, atol=1e-15)
    for a, b in zip(_run(imported, sensors), _run(direct, sensors)):
        np.testing.assert_array_equal(a, b)


def test_kernels_match_the_object_path() -> None:
    sensors = _sensors()
    source = _augmented(AugmentedAttitudeUKF, _spd(23, 3, 1e-3))
    q, w, p, _ = source.prepare()
    aug, _, meta, bias_map, _ = source.build_augmented_config(sensors)
    kinds, ids, sizes, offsets = estimate_layout(meta, bias_map)
    np.testing.assert_array_equal(kinds, [0, 1, 2, 2, 3, 4, 5])
    np.testing.assert_array_equal(ids, [-1, -1, 0, 2, -1, -1, -1])
    np.testing.assert_array_equal(sizes, [3, 3, 3, 2, 6, 3, 3])
    np.testing.assert_array_equal(offsets, [0, 3, 6, 9, 11, 17, 20])
    arrays = export_estimate_arrays(False, q, w, aug, p, meta, bias_map)
    estimate = source.export_estimate(sensors)
    for got, want in zip(arrays, (estimate.quaternion, estimate.kinds, estimate.ids, estimate.sizes, estimate.mean, estimate.covariance)):
        np.testing.assert_array_equal(got, want)
    blank_q, blank_w = IDENTITY.copy(), np.zeros(3)
    blank_aug, blank_p = np.zeros_like(aug), np.eye(23)
    status, dropped = import_estimate_arrays(False, blank_q, blank_w, blank_aug, blank_p, meta, bias_map, *arrays)
    np.testing.assert_array_equal(status, 0)
    assert not dropped.any()
    np.testing.assert_array_equal(blank_p, p)
    np.testing.assert_array_equal(blank_aug, aug)
