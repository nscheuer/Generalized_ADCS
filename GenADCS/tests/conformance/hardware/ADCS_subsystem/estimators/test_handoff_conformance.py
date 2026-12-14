"""Estimate handoff conformance: every backend against shared literal expectations."""

from typing import Any

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem import AttitudeEstimate as PythonEstimate
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    FineSunSensor,
    Gyroscope,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
# Unit quaternion of the rotation vector [0.3, -0.7, 1.1] (|v| = 1.33790881...).
Q_HAT = np.array([0.7844705352732175, 0.1390601697187141, -0.32447372934366625, 0.5098872889686185])
W_HAT = np.array([0.01, -0.02, 0.03])
P6 = np.array([
    [4e-4, 1e-5, 0.0, 2e-6, 0.0, 0.0],
    [1e-5, 8e-4, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.2e-3, 0.0, 0.0, 1e-6],
    [2e-6, 0.0, 0.0, 1e-6, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 2e-6, 0.0],
    [0.0, 0.0, 1e-6, 0.0, 0.0, 3e-6],
])
AUG_NAMES = ("sensor_bias:0", "sensor_bias:2", "inertia", "residual_dipole", "external_torque")


def _record(adcs_api: Any) -> Any:
    return set() if adcs_api.__name__.split(".")[2] == "cpp" else ()


def _sensors() -> list[Any]:
    return [
        Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3), estimate_bias=True),
        AutonomousStarTracker(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-6, np.zeros(3)),
        FineSunSensor(
            np.zeros(3), IDENTITY, IDENTITY, np.eye(2) * 1e-6, np.zeros(2), np.ones(2), estimate_bias=True
        ),
    ]


def _augmented(cls: Any, p: np.ndarray, q: np.ndarray = Q_HAT) -> Any:
    return cls(
        q, W_HAT, p, 1e-6,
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
    )


@pytest.mark.parametrize("name", ("AttitudeQUEST", "AttitudeTRIAD"))
def test_determination_has_no_manual_filter_prior(adcs_api: Any, name: str) -> None:
    determination = getattr(adcs_api, name)()
    assert not hasattr(determination, "export_estimate")
    assert not hasattr(determination, "import_estimate")


@pytest.mark.parametrize("name", ("AttitudeSequentialUKF", "AttitudeSequentialSRUKF"))
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("no_reading", [True, False])
def test_import_keeps_target_fine_sensor_options(
    adcs_api: Any, name: str, enabled: bool, no_reading: bool
) -> None:
    source = adcs_api.AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6), 1e-6)
    target = getattr(adcs_api, name)(
        IDENTITY, np.zeros(3), np.eye(6), 1e-6,
        fine_sensor_underweighting=enabled, fine_sensor_no_reading_update=no_reading,
    )
    updated, _ = target.import_estimate(source.export_estimate())
    assert updated.fine_sensor_underweighting == enabled
    assert updated.fine_sensor_no_reading_update == no_reading


def test_quaternion_constant_is_the_rotation_vector() -> None:
    v = np.array([0.3, -0.7, 1.1])
    angle = np.linalg.norm(v)
    np.testing.assert_allclose(Q_HAT, np.r_[np.cos(angle / 2), np.sin(angle / 2) * v / angle], atol=1e-15)


@pytest.mark.parametrize(
    "name", ["AttitudeMEKF", "AttitudeSequentialUKF", "AttitudeBatchedUKF", "AttitudeSequentialSRUKF"]
)
def test_plain_round_trip(adcs_api: Any, name: str) -> None:
    cls = getattr(adcs_api, name)
    estimate = cls(Q_HAT, W_HAT, P6, 1e-6).export_estimate()
    assert tuple(estimate.names) == ("attitude", "rate")
    np.testing.assert_array_equal(estimate.covariance, P6)
    np.testing.assert_array_equal(estimate.mean, np.r_[0.0, 0.0, 0.0, W_HAT])
    result, report = cls(IDENTITY, np.zeros(3), np.eye(6), 1e-6).import_estimate(estimate)
    assert type(result) is cls
    assert (tuple(report.copied), tuple(report.kept), tuple(report.dropped)) == (("attitude", "rate"), (), ())
    np.testing.assert_array_equal(result.covariance, P6)
    np.testing.assert_array_equal(result.rate, W_HAT)
    np.testing.assert_allclose(result.quaternion, Q_HAT, rtol=0, atol=1e-15)


def test_ekf_analytic_lift(adcs_api: Any) -> None:
    # At q = identity G = 1/2[0; I]; at Q_HAT compare with G written out.
    ekf, _ = adcs_api.AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7), 1e-6).import_estimate(
        adcs_api.AttitudeEstimate(IDENTITY, (("attitude", 3), ("rate", 3)), np.zeros(6), P6)
    )
    expected = np.zeros((7, 7))
    expected[1:4, 1:4] = P6[:3, :3] / 4
    expected[1:4, 4:] = P6[:3, 3:] / 2
    expected[4:, 1:4] = P6[3:, :3] / 2
    expected[4:, 4:] = P6[3:, 3:]
    np.testing.assert_allclose(ekf.covariance, expected, rtol=0, atol=1e-19)

    q0, (q1, q2, q3) = Q_HAT[0], Q_HAT[1:]
    lift = np.zeros((7, 6))
    lift[0, :3] = [-q1 / 2, -q2 / 2, -q3 / 2]
    lift[1:4, :3] = 0.5 * np.array([[q0, q3, -q2], [-q3, q0, q1], [q2, -q1, q0]])
    lift[4:, 3:] = np.eye(3)
    ekf, _ = adcs_api.AttitudeEKF(IDENTITY, np.zeros(3), np.eye(7), 1e-6).import_estimate(
        adcs_api.AttitudeEstimate(Q_HAT, (("attitude", 3), ("rate", 3)), np.r_[0.0, 0.0, 0.0, W_HAT], P6)
    )
    np.testing.assert_allclose(ekf.covariance, lift @ P6 @ lift.T, rtol=0, atol=1e-19)
    np.testing.assert_allclose(ekf.export_estimate().covariance, P6, rtol=0, atol=1e-18)


def test_hand_built_case(adcs_api: Any) -> None:
    cov = np.diag([4e-6] * 3 + [1e-4] * 3 + [1e-3] * 6 + [1e-2] * 3)
    for i, j, v in ((0, 3, 1e-6), (3, 12, 2e-4), (6, 12, 1e-4)):
        cov[i, j] = cov[j, i] = v
    mean = np.zeros(15)
    mean[:3] = [0.1, -0.2, 0.3]
    mean[6:9] = [0.1, 0.2, 0.3]
    mean[12:] = [0.01, 0.02, 0.03]
    source = adcs_api.AttitudeEstimate(
        Q_HAT, (("rate", 3), ("attitude", 3), ("inertia", 6), ("residual_dipole", 3)), mean, cov
    )
    target = adcs_api.AugmentedAttitudeMEKF(
        IDENTITY, np.zeros(3), np.eye(12) * 0.5, 1e-6,
        estimate_residual_dipole=True, initial_residual_dipole=np.array([9.0, 9.0, 9.0]),
        estimate_external_torque=True, initial_external_torque=np.array([1e-5, 2e-5, 3e-5]),
        record=_record(adcs_api),
    )
    result, report = target.import_estimate(source)
    assert tuple(report.copied) == ("attitude", "rate", "residual_dipole")
    assert tuple(report.kept) == ("external_torque",)
    assert tuple(report.dropped) == ("inertia",)
    np.testing.assert_array_equal(result.rate, [0.1, -0.2, 0.3])
    np.testing.assert_array_equal(result.initial_residual_dipole, [0.01, 0.02, 0.03])
    np.testing.assert_array_equal(result.initial_external_torque, [1e-5, 2e-5, 3e-5])
    expected = np.diag([1e-4] * 3 + [4e-6] * 3 + [1e-2] * 3 + [0.5] * 3)
    expected[0, 3] = expected[3, 0] = 1e-6
    expected[0, 6] = expected[6, 0] = 2e-4
    np.testing.assert_array_equal(result.covariance, expected)


@pytest.mark.parametrize("name", ["AugmentedAttitudeMEKF", "AugmentedAttitudeUKF", "AugmentedAttitudeSRUKF"])
def test_augmented_round_trip_drop_and_keep(adcs_api: Any, name: str) -> None:
    cls = getattr(adcs_api, name)
    sensors = _sensors()
    rng = np.random.default_rng(3)
    a = rng.normal(size=(23, 23))
    p = 1e-3 * (a @ a.T / 23 + 0.1 * np.eye(23))
    estimate = _augmented(cls, p).export_estimate(sensors)
    assert tuple(estimate.names) == ("attitude", "rate", *AUG_NAMES)
    np.testing.assert_array_equal(estimate.covariance, p)
    np.testing.assert_array_equal(estimate.mean[6:11], [1e-3, -2e-3, 3e-3, 4e-3, -5e-3])

    result, report = _augmented(cls, np.eye(23), q=IDENTITY).import_estimate(estimate, sensors)
    assert tuple(report.kept) == () and tuple(report.dropped) == ()
    np.testing.assert_array_equal(result.export_estimate(sensors).covariance, p)

    plain, report = adcs_api.AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6), 1e-6).import_estimate(estimate)
    assert tuple(report.dropped) == AUG_NAMES
    np.testing.assert_array_equal(plain.covariance, p[:6, :6])

    kept, report = _augmented(cls, p).import_estimate(plain.export_estimate(), sensors)
    assert tuple(report.kept) == AUG_NAMES
    np.testing.assert_array_equal(kept.covariance[:6, 6:], 0.0)
    np.testing.assert_array_equal(kept.covariance[6:, 6:], p[6:, 6:])


def test_accepts_an_estimate_from_the_python_backend(adcs_api: Any) -> None:
    estimate = PythonEstimate(Q_HAT, (("attitude", 3), ("rate", 3)), np.r_[0.0, 0.0, 0.0, W_HAT], P6)
    result, _ = adcs_api.AttitudeSequentialUKF(IDENTITY, np.zeros(3), np.eye(6), 1e-6).import_estimate(estimate)
    np.testing.assert_array_equal(result.covariance, P6)


def test_invalid_estimates_raise(adcs_api: Any) -> None:
    with pytest.raises(ValueError):
        adcs_api.AttitudeEstimate(IDENTITY, (("attitude", 3), ("attitude", 3)), np.zeros(6), np.eye(6))
    with pytest.raises(ValueError):
        adcs_api.AttitudeEstimate(IDENTITY, (("attitude", 3), ("inertia", 6)), np.zeros(9), np.eye(9))
    with pytest.raises(ValueError):
        adcs_api.AttitudeEstimate(IDENTITY, (("attitude", 3), ("rate", 3)), np.zeros(6), -np.eye(6))
    with pytest.raises(ValueError):
        adcs_api.AttitudeEstimate(IDENTITY, (("attitude", 3), ("rate", 3)), np.r_[1e-3, np.zeros(5)], np.eye(6))


def test_symmetry_check_is_relative(adcs_api: Any) -> None:
    # ||P - P^T||_F <= 1e-8 ||P||_F in every backend: a small covariance with a
    # relatively large asymmetry is rejected, rounding-level asymmetry at a
    # large scale is accepted.
    small = np.eye(6) * 1e-12
    small[0, 1] = 5e-9
    with pytest.raises(ValueError):
        adcs_api.AttitudeEstimate(IDENTITY, (("attitude", 3), ("rate", 3)), np.zeros(6), small)
    large = np.eye(6) * 1e6
    large[0, 1] = 1e-4
    adcs_api.AttitudeEstimate(IDENTITY, (("attitude", 3), ("rate", 3)), np.zeros(6), large)


def test_missing_sensors_error_says_what_to_pass(adcs_api: Any) -> None:
    biased = _augmented(adcs_api.AugmentedAttitudeUKF, np.eye(23))
    with pytest.raises(ValueError, match="pass sensors="):
        biased.export_estimate()
    with pytest.raises(ValueError, match="pass sensors="):
        biased.import_estimate(biased.export_estimate(_sensors()))


# State an import replaces; every other public attribute is a setting.
STATE_ATTRIBUTES = {
    "quaternion",
    "rate",
    "covariance",
    "initial_sensor_bias",
    "initial_inertia",
    "initial_residual_dipole",
    "initial_external_torque",
}


def _settings(estimator: Any) -> dict[str, Any]:
    out = {}
    for name in dir(estimator):
        if name.startswith("_") or name in STATE_ATTRIBUTES:
            continue
        value = getattr(estimator, name)
        if not callable(value):
            out[name] = value
    return out


def _non_default(adcs_api: Any, name: str) -> Any:
    cls = getattr(adcs_api, name)
    record = {"kalman_gain", "measurement_residual"}
    record = record if adcs_api.__name__.split(".")[2] == "cpp" else tuple(sorted(record))
    psd = np.diag([1e-7, 2e-7, 3e-7])
    ukf = {"alpha": 0.3, "beta": 1.5, "kappa": 0.5} if "UKF" in name else {}
    if name.startswith("Augmented"):
        return cls(
            IDENTITY, np.zeros(3), np.eye(23), psd,
            sensor_bias_psd=np.array([1e-9, 2e-9, 3e-9, 4e-9, 5e-9]),
            initial_sensor_bias=np.zeros(5),
            estimate_inertia=True,
            initial_inertia=np.array([0.2, 0.3, 0.4, 0.01, 0.0, -0.01]),
            inertia_psd=np.arange(1.0, 7.0) * 1e-8,
            estimate_residual_dipole=True,
            residual_dipole_psd=np.array([1e-7, 2e-7, 3e-7]),
            estimate_external_torque=True,
            external_torque_psd=np.array([1e-12, 2e-12, 3e-12]),
            inertia=np.diag([0.2, 0.3, 0.4]),
            record=record,
            **ukf,
        )
    size = 7 if name == "AttitudeEKF" else 6
    return cls(IDENTITY, np.zeros(3), np.eye(size), psd, record=record, **ukf)


@pytest.mark.parametrize(
    "name",
    [
        "AttitudeMEKF",
        "AttitudeEKF",
        "AttitudeSequentialUKF",
        "AttitudeBatchedUKF",
        "AttitudeSequentialSRUKF",
        "AugmentedAttitudeMEKF",
        "AugmentedAttitudeUKF",
        "AugmentedAttitudeSRUKF",
    ],
)
def test_import_keeps_every_setting(adcs_api: Any, name: str) -> None:
    # Every public non-state attribute of the target survives an import, so a
    # setting added later that the import does not forward fails here.
    source = _non_default(adcs_api, name)
    estimate = adcs_api.AttitudeMEKF(Q_HAT, W_HAT, P6, 1e-6).export_estimate()
    result, _ = source.import_estimate(estimate, _sensors())
    before, after = _settings(source), _settings(result)
    assert {"acceleration_psd", "record"} <= set(before)
    if "UKF" in name:
        assert {"alpha", "beta", "kappa"} <= set(before)
    assert set(after) == set(before)
    for key, value in before.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(after[key], value, err_msg=key)
        else:
            assert after[key] == value, key
