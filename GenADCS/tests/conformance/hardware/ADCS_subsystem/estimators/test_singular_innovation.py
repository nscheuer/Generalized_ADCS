"""Conformance: one relative singular-innovation rule for every attitude filter and backend.

Each filter is built from the public Python API and run through
``simulate(backend=...)``. Expected values are closed-form Kalman algebra on
the inputs and on the recorded sensor readings, not any backend's output.
Row 0 of every recorded field is the estimate after the t=0 correction, which
has no prediction (dt=0), so the prior there is exactly the input.

* Precise sensors update. The singular test is relative (equilibrated
  Cholesky pivot <= 1e-12), so a gyro with variance 1e-22 (rad/s)^2 is used
  on every backend. The old absolute thresholds (C++ pivot < 1e-15 / 1e-20,
  Rust det < 1e-30, Rust partial pivot < 1e-18) skipped it.
* A genuinely singular innovation covariance (zero gyro noise and zero rate
  covariance) is skipped on every backend with the same warning text.
* A magnetometer with negligible noise cannot see a rotation about the
  field. With fixed bias the EKF family conditions transverse errors on
  measured radial noise. With an estimated bias all three axes matter.
* The batched UKF drops only the sensor block that makes S singular.
"""

from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from GenADCS import (
    DE421,
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeMEKF,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    conjugate,
    multiply,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.interpolation import (
    quaternion_to_rotation_vector,
    rotation_vector_to_quaternion,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
BACKENDS = ("Python", "C", "Rust")
BACKEND_IDS = ("python", "cpp", "rust")
ALL_FILTERS = (
    AttitudeMEKF,
    AttitudeEKF,
    AttitudeSequentialUKF,
    AttitudeSequentialSRUKF,
    AttitudeBatchedUKF,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeUKF,
    AugmentedAttitudeSRUKF,
)
MAGNETIC_FILTERS = (AttitudeMEKF, AttitudeEKF, AugmentedAttitudeMEKF)
SKIP_WARNING = "measurement update of sensor 0 skipped at t = 0 s"


def _estimator(cls: Any, p_att: float, p_rate: float) -> Any:
    if cls is AttitudeEKF:
        # Quaternion-tangent covariance at the identity: the vector part of
        # q = [1, theta/2] has variance p_att / 4; the scalar part none.
        covariance = np.diag([0.0] + [p_att / 4.0] * 3 + [p_rate] * 3)
    else:
        covariance = np.diag([p_att] * 3 + [p_rate] * 3)
    return cls(IDENTITY, np.zeros(3), covariance, 0.0)


def _run(cls: Any, backend: str, sensors: list[Any], truth_q: np.ndarray,
         truth_w: np.ndarray, p_att: float, p_rate: float, tf: float = 1.0,
         *, diagnostics: bool = False) -> dict[str, Any]:
    estimator = _estimator(cls, p_att, p_rate)
    return _simulate(estimator, backend, sensors, truth_q, truth_w, tf, diagnostics=diagnostics)


def _simulate(
    estimator: Any, backend: str, sensors: list[Any], truth_q: np.ndarray, truth_w: np.ndarray,
    tf: float = 1.0, *, estimate_bias: bool = False, diagnostics: bool = False,
) -> dict[str, Any]:
    satellite = Satellite(
        SatelliteGeometry(10.0, np.diag([0.1, 0.1, 0.1]), []),
        ADCSSubsystem(sensors=sensors, estimator=estimator, N=1),
    )
    state = State(
        AttitudeState(truth_q, truth_w),
        OrbitalState.from_cartesian((6_878_137.0, 0.0, 0.0), (0.0, 4_563.0, 6_084.0), 2_461_000.5),
    )
    result = simulate(
        satellite,
        Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=tf, progress=False),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        backend=backend,
        resultsformat=ResultsFormat(
            N=1,
            estimated_attitude=True,
            estimated_rate=True,
            gyroscope_reading=True,
            magnetometer_reading=True,
            estimated_sensor_biases=estimate_bias,
            estimated_covariance=estimate_bias,
            normalized_innovation_squared=diagnostics,
            skipped_measurements=True,
        ),
        seed=7,
        model_satellite=satellite,  # the filters know each fixed bias
    )
    return next(iter(result.satellites.values())).fields


def _gyro(variance: float) -> Gyroscope:
    return Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, np.eye(3) * variance, np.zeros(3))


def _singular_gyro(variance: float = 1e-6) -> Gyroscope:
    # Two axes of the noise are correlated to 1 - 1e-14: positive definite
    # (so the sensor accepts it) but singular to 14 digits after scaling.
    c = 1.0 - 1e-14
    noise = variance * np.array([[1.0, c, 0.0], [c, 1.0, 0.0], [0.0, 0.0, 1.0]])
    return Gyroscope(np.zeros(3), IDENTITY, IDENTITY, 10.0, noise, np.zeros(3))


def _magnetometer(variance: float) -> Magnetometer:
    return Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, np.eye(3) * variance, np.zeros(3))


@pytest.mark.parametrize("cls", ALL_FILTERS, ids=[c.__name__ for c in ALL_FILTERS])
@pytest.mark.parametrize("backend", BACKENDS, ids=BACKEND_IDS)
def test_precise_gyro_updates_on_every_backend(backend: str, cls: Any, recwarn: Any) -> None:
    # Variance 1e-22 on the reading and on the prior rate: S = 2e-22 I is
    # perfectly conditioned. The gyro sees only the rate (identity mount), so
    # every filter gives w = P_w / (P_w + R) * z exactly (the UKF is exact for
    # a linear measurement).
    variance = 1e-22
    truth_w = np.array([1e-9, -2e-9, 3e-9])
    fields = _run(cls, backend, [_gyro(variance)], IDENTITY, truth_w, 1e-4, variance)
    z0 = fields["gyroscope_reading"][0]
    np.testing.assert_allclose(fields["estimated_rate"][0], 0.5 * z0, rtol=1e-6, atol=0)
    assert not [w for w in recwarn if "skipped" in str(w.message)]


@pytest.mark.parametrize("cls", ALL_FILTERS, ids=[c.__name__ for c in ALL_FILTERS])
@pytest.mark.parametrize("backend", BACKENDS, ids=BACKEND_IDS)
def test_singular_innovation_is_skipped_with_one_warning(
    backend: str, cls: Any, recwarn: Any
) -> None:
    # Zero rate covariance, so S is the gyro noise, whose scaled Cholesky
    # pivot is 2e-14. Every backend skips the update (the rate estimate stays
    # at its input, zero), counts all three and warns once.
    truth_w = np.array([0.01, -0.02, 0.03])
    fields = _run(cls, backend, [_singular_gyro()], IDENTITY, truth_w, 1e-4, 0.0, tf=2.0)
    np.testing.assert_array_equal(fields["estimated_rate"], 0.0)
    np.testing.assert_array_equal(fields["skipped_measurements"], [[1.0], [2.0], [3.0]])
    messages = [str(w.message) for w in recwarn if "skipped" in str(w.message)]
    assert len(messages) == 1, messages
    assert messages[0].startswith(SKIP_WARNING), messages


@pytest.mark.parametrize("cls", [AttitudeSequentialSRUKF, AugmentedAttitudeSRUKF])
@pytest.mark.parametrize("backend", BACKENDS, ids=BACKEND_IDS)
def test_srukf_fallback_preserves_relative_singularity_rule(
    backend: str,
    cls: Any,
) -> None:
    # Both measurements have a Cholesky diagonal below 1e-15, forcing
    # refactorization. Test the unmodified covariance before any repair.
    w = np.array([1e-12, -2e-12, 3e-12])
    fields = _run(cls, backend, [_singular_gyro(1e-20)], IDENTITY, w, 1e-4, 0.0, tf=0.0)
    np.testing.assert_array_equal(fields["skipped_measurements"], [[1.0]])

    # A smaller but well-conditioned innovation must still give gain 1/2.
    fields = _run(cls, backend, [_gyro(1e-32)], IDENTITY, w, 1e-4, 1e-32, tf=0.0)
    np.testing.assert_array_equal(fields["skipped_measurements"], [[0.0]])
    np.testing.assert_allclose(
        fields["estimated_rate"][0], 0.5 * fields["gyroscope_reading"][0], rtol=1e-6, atol=0,
    )


def _left_error(q_after: np.ndarray, q_before: np.ndarray) -> np.ndarray:
    return quaternion_to_rotation_vector(multiply(q_after, conjugate(q_before)))


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


@pytest.mark.parametrize("backend", BACKENDS, ids=BACKEND_IDS)
@pytest.mark.parametrize("cls", MAGNETIC_FILTERS, ids=[c.__name__ for c in MAGNETIC_FILTERS])
@pytest.mark.parametrize("correlated", (False, True), ids=("unequal", "correlated"))
def test_fixed_bias_magnetometer_matches_full_gain(
    backend: str, cls: Any, correlated: bool
) -> None:
    # A known additive offset is not part of the axis left invariant by rotation.
    bias = np.array([2e-6, -4e-6, 1e-6])
    noise = 4e-14 * np.diag([0.1, 1.0, 1.9])
    if correlated:
        noise[0, 2] = noise[2, 0] = 1.2e-14
    sensor = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1.0, noise, bias)
    diagnostics = cls is not AugmentedAttitudeMEKF
    truth = rotation_vector_to_quaternion(np.array([0.03, 0.01, -0.02]))
    fields = _run(cls, backend, [sensor], truth, np.zeros(3), 1e-4, 1e-6, diagnostics=diagnostics)
    field = IGRF14().field(np.array([6_878_137.0, 0.0, 0.0]), 2_461_000.5)
    residual = fields["magnetometer_reading"][0] - field - bias
    h = -_skew(field)
    s = 1e-4 * h @ h.T + noise
    weighted = np.linalg.solve(s, residual)
    expected = 1e-4 * h.T @ weighted
    if cls is AttitudeEKF:
        # Normalizing q + dq maps the tangent vector through 2 atan(|dtheta|/2).
        angle = np.linalg.norm(expected)
        expected *= 2.0 * np.arctan(angle / 2.0) / angle
    actual = _left_error(fields["estimated_attitude"][0], IDENTITY)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-10)
    if diagnostics:
        np.testing.assert_allclose(
            fields["normalized_innovation_squared"][0], residual @ weighted, rtol=1e-8
        )


@pytest.mark.parametrize("backend", BACKENDS, ids=BACKEND_IDS)
def test_fitted_magnetometer_bias_keeps_radial_information(backend: str) -> None:
    field = IGRF14().field(np.array([6_878_137.0, 0.0, 0.0]), 2_461_000.5)
    u = field / np.linalg.norm(field)
    sensor = Magnetometer(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, 4e-14 * np.eye(3), 2e-6 * u, estimate_bias=True
    )
    prior = np.diag([1e-4] * 3 + [1e-6] * 3 + [4e-14] * 3)
    estimator = AugmentedAttitudeMEKF(IDENTITY, np.zeros(3), prior, 0.0, initial_sensor_bias=np.zeros(3))
    fields = _simulate(estimator, backend, [sensor], IDENTITY, np.zeros(3), estimate_bias=True)
    # Radial attitude sensitivity vanishes. The bias prior and sensor have
    # identical isotropic variance, so the radial scalar gain must be 1/2.
    residual = fields["magnetometer_reading"][0] - field
    estimate = fields["estimated_sensor_biases"][0]
    assert abs(u @ residual) > 1e-7
    np.testing.assert_allclose(u @ estimate, 0.5 * (u @ residual), rtol=1e-8)


@pytest.mark.parametrize("backend", BACKENDS, ids=BACKEND_IDS)
@pytest.mark.parametrize(
    "cls", (AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF),
    ids=("mekf", "ukf", "srukf"),
)
def test_magnetic_bias_uncertainty_enters_the_joint_update(backend: str, cls: Any) -> None:
    """Condition all nine states once, including the prior attitude and rate correlations with bias."""
    std = np.array([0.018, 0.013, 0.012, 0.002, 0.001, 0.001, 7e-7, 9e-7, 1e-6])
    corr = np.eye(9)
    corr[0, 7] = corr[7, 0] = 0.35
    corr[4, 7] = corr[7, 4] = -0.24
    corr[1, 6] = corr[6, 1] = -0.4
    corr[2, 8] = corr[8, 2] = 0.3
    prior = corr * np.outer(std, std)
    noise = 4e-14 * np.array([[0.7, 0.2, 0.0], [0.2, 1.0, -0.4], [0.0, -0.4, 1.9]])
    bias = 1e-6 * np.array([0.25, -0.75, 0.5])
    sensor = Magnetometer(
        np.zeros(3), IDENTITY, IDENTITY, 1.0, noise,
        1e-6 * np.array([1.0, -2.0, 1.0]), estimate_bias=True,
    )
    linear = cls is AugmentedAttitudeMEKF
    tuning = {} if linear else {"kappa": 0.0}
    estimator = cls(IDENTITY, np.zeros(3), prior.copy(), 0.0, initial_sensor_bias=bias, **tuning)
    fields = _simulate(estimator, backend, [sensor], IDENTITY, np.zeros(3), estimate_bias=True)
    field = IGRF14().field(np.array([6_878_137.0, 0.0, 0.0]), 2_461_000.5)
    if linear:
        h = np.hstack((-_skew(field), np.zeros((3, 3)), np.eye(3)))
        mean = field + bias
        cross = prior @ h.T
        innovation = h @ cross + noise
    else:
        # n=9, alpha=1, beta=2, kappa=0. The centre has mean weight 0 and covariance weight 2.
        offsets = 3.0 * np.linalg.cholesky(prior).T
        dx = np.vstack((offsets, -offsets))
        predicted = Rotation.from_rotvec(dx[:, :3]).apply(field) + bias + dx[:, 6:]
        mean = predicted.mean(axis=0)
        dz = predicted - mean
        centre = field + bias - mean
        cross = dx.T @ dz / 18.0
        innovation = dz.T @ dz / 18.0 + 2.0 * np.outer(centre, centre) + noise

    gain = np.linalg.solve(innovation, cross.T).T
    expected = gain @ (fields["magnetometer_reading"][0] - mean)
    actual = np.concatenate((
        Rotation.from_quat(np.roll(fields["estimated_attitude"][0], -1)).as_rotvec(),
        fields["estimated_rate"][0], fields["estimated_sensor_biases"][0] - bias,
    ))
    np.testing.assert_allclose(actual / std, expected / std, rtol=0.0, atol=1e-8)
    # The attitude reset preserves the rotation component along the
    # correction and its correlations with rate and bias.
    posterior = prior - gain @ cross.T
    recorded = fields["estimated_covariance"][0].reshape(9, 9)
    keep = np.zeros((7, 9))
    keep[0, :3] = expected[:3] / np.linalg.norm(expected[:3])
    keep[1:, 3:] = np.eye(6)
    scale = np.sqrt(np.diag(keep @ prior @ keep.T))
    error = keep @ (recorded - posterior) @ keep.T
    np.testing.assert_allclose(error / np.outer(scale, scale), 0.0, rtol=0.0, atol=1e-8)


@pytest.mark.parametrize(
    "cls", (AttitudeMEKF, AugmentedAttitudeMEKF), ids=("AttitudeMEKF", "AugmentedAttitudeMEKF")
)
@pytest.mark.parametrize("backend", BACKENDS, ids=BACKEND_IDS)
def test_precise_magnetometer_gain_equals_reduced_two_axis_gain(backend: str, cls: Any) -> None:
    # 30 deg error about a non-field axis, magnetometer variance 1e-30 T^2.
    p_att = 1e-4
    truth_q = rotation_vector_to_quaternion(np.radians(30.0) * np.array([0.6, 0.0, 0.8]))
    fields = _run(cls, backend, [_magnetometer(1e-30)], truth_q, np.zeros(3), p_att, 1e-6)
    measured = fields["magnetometer_reading"][0]
    inertial = quaternion_to_dcm(truth_q).T @ measured
    predicted = quaternion_to_dcm(IDENTITY) @ inertial
    # Body-frame Jacobian of the predicted field for q = exp(theta) * q_prior:
    # +-[z x]; pick the sign that matches a finite difference.
    step = 1e-6
    fd = np.column_stack([
        (quaternion_to_dcm(multiply(rotation_vector_to_quaternion(step * e), IDENTITY)) @ inertial
         - quaternion_to_dcm(multiply(rotation_vector_to_quaternion(-step * e), IDENTITY)) @ inertial)
        / (2 * step)
        for e in np.eye(3)
    ])
    h = _skew(predicted)
    if np.linalg.norm(fd + h) < np.linalg.norm(fd - h):
        h = -h
    # Exact reduced gain: project onto the two directions orthogonal to the
    # field, where S is well conditioned, and ignore the null direction.
    unit = predicted / np.linalg.norm(predicted)
    basis = np.linalg.svd(np.eye(3) - np.outer(unit, unit))[0][:, :2]
    h2 = basis.T @ h
    s2 = h2 @ (p_att * np.eye(3)) @ h2.T + 1e-30 * np.eye(2)
    expected = p_att * h2.T @ np.linalg.solve(s2, basis.T @ (measured - predicted))
    assert np.linalg.norm(expected) > 0.1  # a real correction, not a skip
    delta = _left_error(fields["estimated_attitude"][0], IDENTITY)
    np.testing.assert_allclose(delta, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("cls", MAGNETIC_FILTERS, ids=[c.__name__ for c in MAGNETIC_FILTERS])
@pytest.mark.parametrize("backend", BACKENDS, ids=BACKEND_IDS)
def test_precise_magnetometer_keeps_field_error_and_removes_the_rest(
    backend: str, cls: Any
) -> None:
    # 0.2 deg error; magnetometer variance 1e-24 T^2 (1 pT), so S has a scaled
    # pivot of about 1e-11 along the field. Each update cannot see the error
    # about the field and removes the rest up to second order in the error.
    # Before the fix: C++ skipped every magnetometer update (pivot < 1e-20);
    # Python and Rust solved with the ill-conditioned S.
    # (With variance 1e-30 the first update still matches the reduced gain,
    # see above, but after it P spans more than 1/eps and later updates are
    # rounding-limited on every backend.)
    error0 = np.radians(0.2) * np.array([0.6, 0.0, 0.8])
    truth_q = rotation_vector_to_quaternion(error0)
    fields = _run(cls, backend, [_gyro(1e-12), _magnetometer(1e-24)], truth_q, np.zeros(3),
                  1e-4, 1e-4, tf=30.0)
    q_est = fields["estimated_attitude"]
    measured = fields["magnetometer_reading"]
    assert np.all(np.isfinite(q_est))
    total, observable = [], []
    for q, z in zip(q_est, measured):
        total.append(np.linalg.norm(_left_error(truth_q, q)))
        estimated_field = quaternion_to_dcm(q) @ quaternion_to_dcm(truth_q).T @ z
        cosine = estimated_field @ z / (np.linalg.norm(estimated_field) * np.linalg.norm(z))
        observable.append(np.arccos(np.clip(cosine, -1.0, 1.0)))
    # The component of the error along the field is the same in both frames
    # (a rotation leaves its own axis fixed), so it is error0 . z / |z|.
    about0 = abs(error0 @ measured[0]) / np.linalg.norm(measured[0])
    second_order = np.linalg.norm(error0) ** 2
    assert observable[0] < second_order
    assert abs(np.sqrt(total[0] ** 2 - observable[0] ** 2) - about0) < second_order
    assert max(observable) < second_order


@pytest.mark.parametrize("backend", BACKENDS, ids=BACKEND_IDS)
def test_batched_ukf_drops_only_the_singular_sensor(backend: str) -> None:
    # Sensor 0: a magnetometer with ordinary noise. Sensor 1: a gyro whose
    # block is singular (correlated noise, zero rate covariance). The batched
    # update keeps the magnetometer, so it equals a run without the gyro.
    truth_q = rotation_vector_to_quaternion(np.radians(10.0) * np.array([0.0, 0.6, 0.8]))
    both = _run(AttitudeBatchedUKF, backend, [_magnetometer(1e-14), _singular_gyro()], truth_q,
                np.zeros(3), 1e-4, 0.0, tf=3.0)
    alone = _run(AttitudeBatchedUKF, backend, [_magnetometer(1e-14)], truth_q,
                 np.zeros(3), 1e-4, 0.0, tf=3.0)
    np.testing.assert_allclose(both["magnetometer_reading"], alone["magnetometer_reading"],
                               rtol=0, atol=0)
    assert _left_error(both["estimated_attitude"][0], IDENTITY) @ np.ones(3) != 0.0
    for q_both, q_alone in zip(both["estimated_attitude"], alone["estimated_attitude"]):
        assert np.linalg.norm(_left_error(q_both, q_alone)) < 1e-12
    np.testing.assert_array_equal(
        both["skipped_measurements"], [[0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 4.0]]
    )
