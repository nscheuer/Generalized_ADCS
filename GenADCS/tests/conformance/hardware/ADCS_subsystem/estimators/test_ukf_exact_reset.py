"""Covariance reset of the unscented filters after a large attitude update.

``AttitudeSequentialUKF``, ``AttitudeSequentialSRUKF``, ``AttitudeBatchedUKF``,
``AugmentedAttitudeUKF`` and ``AugmentedAttitudeSRUKF`` on Python, C++ and Rust.

The attitude error of these filters is a body-frame rotation vector applied
on the left, ``q_true = Exp(e) q_est``. An update moves the estimate by
``Exp(delta)``, so the error about the new estimate is
``e' = Log(Exp(e) Exp(-delta))``. With ``e ~ N(delta, P_raw)`` before the
reset, ``e' = J_l(delta) (e - delta)`` to first order in ``e - delta`` and for
any size of ``delta``, where ``J_l`` is the left Jacobian of SO(3). The reset
is therefore ``P = J_l(delta) P_raw J_l(delta)^T`` on the attitude block.

Expected values do not come from any GenADCS backend:

* one star tracker with an identity mount (and unequal noise on its three
  axes, so that left and right Jacobians give different answers) is linear in
  the error chart (every sigma point is measured as itself), so the update
  before the reset is the linear Kalman update with ``H = [I 0]``, written out in numpy here;
* the reset is checked twice: against ``J_l(delta) P_raw J_l(delta)^T`` with
  ``J_l`` written out here, and against the covariance of 400 000 samples of
  ``e`` pushed through ``Log(Exp(e) Exp(-delta))``.

The update is 0.5 rad. There the first-order reset ``I + [delta x] / 2``
used before overstates the attitude variances by 5 to 7%, which the last test
shows on the numpy model alone.
"""

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.ephemeris import EphemerisModel
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Sensor,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
FILTERS = ("ukf", "srukf", "batched_ukf", "augmented_ukf", "augmented_srukf")
PSD = np.eye(3) * 1e-8
TRACKER_SIGMAS = np.array([0.03, 0.01, 0.02])  # rad, body x, y, z

# --------------------------------------------------------------------------
# Independent numpy model. q is Hamilton, scalar first.
# --------------------------------------------------------------------------


def _cross_matrix(v: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def _exp(v: np.ndarray) -> np.ndarray:
    """Rotation vector(s) to quaternion(s); works on an (..., 3) array."""
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    safe = np.where(angle < 1e-12, 1.0, angle)
    scale = np.where(angle < 1e-12, 0.5, np.sin(0.5 * angle) / safe)
    return np.concatenate((np.cos(0.5 * angle), scale * v), axis=-1)


def _log(q: np.ndarray) -> np.ndarray:
    """Quaternion(s) to rotation vector(s), shortest rotation."""
    q = q * np.where(q[..., :1] < 0.0, -1.0, 1.0)
    norm = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    safe = np.where(norm < 1e-12, 1.0, norm)
    scale = np.where(norm < 1e-12, 2.0, 2.0 * np.arctan2(norm, q[..., :1]) / safe)
    return scale * q[..., 1:]


def _mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    scalar = a[..., :1] * b[..., :1] - np.sum(a[..., 1:] * b[..., 1:], axis=-1, keepdims=True)
    vector = (
        a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + np.cross(a[..., 1:], b[..., 1:])
    )
    return np.concatenate((scalar, vector), axis=-1)


def _left_jacobian(v: np.ndarray) -> np.ndarray:
    """J_l(v) = I + (1 - cos t)/t^2 [v x] + (t - sin t)/t^3 [v x]^2, t = |v|."""
    t = float(np.linalg.norm(v))
    k = _cross_matrix(v)
    return np.eye(3) + (1.0 - np.cos(t)) / t**2 * k + (t - np.sin(t)) / t**3 * k @ k


# --------------------------------------------------------------------------
# Scene: a 0.3 rad prior with correlated attitude and rate errors, and a star
# tracker reading 0.52 rad away from the prior estimate.
# --------------------------------------------------------------------------

PRIOR_Q = np.array([0.82, 0.31, -0.42, 0.23]) / np.linalg.norm([0.82, 0.31, -0.42, 0.23])
PRIOR_RATE = np.array([0.004, -0.002, 0.003])
_MIX = np.array(
    [
        [0.30, 0.00, 0.00, 0.000, 0.000, 0.000],
        [0.06, 0.26, 0.00, 0.000, 0.000, 0.000],
        [-0.05, 0.04, 0.22, 0.000, 0.000, 0.000],
        [0.004, -0.002, 0.001, 0.010, 0.000, 0.000],
        [0.001, 0.003, -0.002, 0.002, 0.009, 0.000],
        [-0.002, 0.001, 0.004, -0.001, 0.002, 0.008],
    ]
)
PRIOR_P = _MIX @ _MIX.T
READING_OFFSET = np.array([0.33, -0.31, 0.25])  # rotation vector, 0.52 rad
READING = _mul(_exp(READING_OFFSET), PRIOR_Q)
TRACKER_NOISE = np.diag(TRACKER_SIGMAS**2)


def _linear_update() -> tuple[np.ndarray, np.ndarray]:
    """(delta, P_raw) of the Kalman update with H = [I 0], before the reset."""
    h = np.hstack((np.eye(3), np.zeros((3, 3))))
    s = h @ PRIOR_P @ h.T + TRACKER_NOISE
    gain = PRIOR_P @ h.T @ np.linalg.inv(s)
    return gain @ READING_OFFSET, PRIOR_P - gain @ s @ gain.T


def _sampled_covariance(delta: np.ndarray, p_raw: np.ndarray) -> np.ndarray:
    """Covariance of the error about the new estimate, from 400 000 samples."""
    rng = np.random.default_rng(20261212)
    e = delta + rng.multivariate_normal(np.zeros(6), p_raw, size=400_000)
    moved = np.empty_like(e)
    moved[:, :3] = _log(_mul(_exp(e[:, :3]), _exp(-delta[:3])[None, :]))
    moved[:, 3:] = e[:, 3:] - delta[3:]
    return np.cov(moved.T)


def _relative_difference(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


# --------------------------------------------------------------------------
# Backend plumbing.
# --------------------------------------------------------------------------


def _backend_name(adcs_api: Any) -> str:
    return adcs_api.__name__.split(".")[2]


def _make_step(adcs_api: Any, filter_name: str) -> Any:
    """``step(q, w, p, dt, readings) -> (q, w, p)`` for one filter on one backend."""
    name = _backend_name(adcs_api)
    tracker = AutonomousStarTracker(
        np.zeros(3), IDENTITY, IDENTITY, 10.0, TRACKER_NOISE, np.zeros(3)
    )
    if name == "cpp":
        native = import_module(
            "GenADCS.backends.cpp.hardware.ADCS_subsystem.estimator.attitude_estimator._attitude_estimator"
        )
        sensor = native.Sensor()
        sensor.code = 2
        sensor.offset = 0
        sensor.noise_cholesky = np.diag(TRACKER_SIGMAS)
        step_sensors: Any = [sensor]
        config_sensors: Any = step_sensors
        kwargs: dict[str, Any] = {}
    else:
        config_sensors = [tracker]
        step_sensors = prepare_sensors(
            cast(list[Sensor], config_sensors),
            Environment(ephemeris=cast(EphemerisModel, object())),
        )
        # No sensor here uses a reference direction; the kernels still take the array.
        kwargs = {"references": np.zeros((3, 3))}

    if filter_name in ("ukf", "srukf", "batched_ukf"):
        if name == "python":
            module_name = {
                "ukf": "attitude_sequential_ukf",
                "srukf": "attitude_sequential_srukf",
                "batched_ukf": "attitude_batched_ukf",
            }[filter_name]
            kernel = import_module(
                "GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator."
                + module_name
            ).step
        elif name == "cpp":
            kernel = getattr(native, filter_name + "_step")
        else:
            kernel = getattr(
                import_module(
                    "GenADCS.backends.rust.hardware.ADCS_subsystem.estimator.attitude_estimator"
                ),
                filter_name + "_step",
            )

        def step(q: Any, w: Any, p: Any, dt: float, readings: Any) -> Any:
            return kernel(q, w, p, PSD, dt, readings, step_sensors, **kwargs)

        return step

    module = import_module(f"{adcs_api.__name__}.estimator.attitude_estimator")
    if filter_name == "augmented_ukf":
        estimator_cls, kernel = adcs_api.AugmentedAttitudeUKF, module.step_augmented_ukf
    else:
        estimator_cls, kernel = adcs_api.AugmentedAttitudeSRUKF, module.step_augmented_srukf
    # No augmented blocks: the state is the six attitude and rate errors.
    estimator = estimator_cls(PRIOR_Q, PRIOR_RATE, PRIOR_P, 1e-8)
    aug_state, aug_psd, aug_meta, bias_map, inertia = estimator.build_augmented_config(
        sensors=config_sensors
    )
    assert aug_state.size == 0

    def step_augmented(q: Any, w: Any, p: Any, dt: float, readings: Any) -> Any:
        q1, w1, _, p1 = kernel(
            q, w, aug_state, p, PSD, aug_psd, aug_meta, bias_map, inertia,
            np.zeros(3), np.zeros(3), dt, readings, step_sensors, **kwargs,
        )
        return q1, w1, p1

    return step_augmented


# --------------------------------------------------------------------------
# Tests.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("filter_name", FILTERS)
def test_covariance_after_a_half_radian_update(adcs_api: Any, filter_name: str) -> None:
    step = _make_step(adcs_api, filter_name)
    q1, w1, p1 = (np.asarray(x) for x in step(PRIOR_Q, PRIOR_RATE, PRIOR_P, 0.0, READING))

    delta, p_raw = _linear_update()
    assert 0.49 < np.linalg.norm(delta[:3]) < 0.53

    # State: the linear update applied on the left.
    q_ref = _mul(_exp(delta[:3]), PRIOR_Q)
    assert np.linalg.norm(_log(_mul(q1, q_ref * np.array([1.0, -1.0, -1.0, -1.0])))) < 1e-9
    np.testing.assert_allclose(w1, PRIOR_RATE + delta[3:], atol=1e-10)

    # Covariance: exact reset, J_l(delta) on the attitude block.
    reset = np.eye(6)
    reset[:3, :3] = _left_jacobian(delta[:3])
    np.testing.assert_allclose(p1, reset @ p_raw @ reset.T, atol=1e-10, rtol=1e-7)

    # Covariance: against samples of the error about the new estimate. The
    # sampling error of 400 000 draws is about 0.3%.
    sampled = _sampled_covariance(delta, p_raw)
    assert _relative_difference(p1[:3, :3], sampled[:3, :3]) < 0.01
    assert _relative_difference(p1, sampled) < 0.01


def test_sampled_covariance_tells_the_resets_apart() -> None:
    """On the numpy model alone: J_l matches the samples, I + [delta x]/2 does not."""
    delta, p_raw = _linear_update()
    sampled = _sampled_covariance(delta, p_raw)[:3, :3]
    exact = _left_jacobian(delta[:3])
    first_order = np.eye(3) + 0.5 * _cross_matrix(delta[:3])
    right = _left_jacobian(-delta[:3])
    raw = p_raw[:3, :3]
    assert _relative_difference(exact @ raw @ exact.T, sampled) < 0.005
    assert _relative_difference(first_order @ raw @ first_order.T, sampled) > 0.04
    assert _relative_difference(right @ raw @ right.T, sampled) > 0.2
    # The first-order form can only add variance: its trace is 6% high.
    assert np.trace(first_order @ raw @ first_order.T) > 1.05 * np.trace(sampled)


@pytest.mark.parametrize("filter_name", FILTERS)
def test_large_reset_transports_attitude_rate_correlations(
    adcs_api: Any, filter_name: str
) -> None:
    """Differentiate the rotation composition directly, without a Jacobian formula.

    At zero elapsed time the tracker measures the prior error coordinates.
    No separate attitude initialization or direction sensor is involved.
    """
    step = _make_step(adcs_api, filter_name)
    observed = np.array([1.4, -1.0, 0.8])
    reading = _mul(_exp(observed), PRIOR_Q)
    _, _, result = step(PRIOR_Q, PRIOR_RATE, PRIOR_P, 0.0, reading)

    s = PRIOR_P[:3, :3] + TRACKER_NOISE
    gain = np.linalg.solve(s, PRIOR_P[:3, :]).T
    raw = PRIOR_P - gain @ s @ gain.T
    correction = (gain @ observed)[:3]
    assert np.linalg.norm(correction) > 1.5
    eps = 1e-6
    offsets = eps * np.eye(3)
    inverse = _exp(-correction)
    plus = _log(_mul(_exp(correction + offsets), inverse))
    minus = _log(_mul(_exp(correction - offsets), inverse))
    transport = np.eye(6)
    transport[:3, :3] = (plus - minus).T / (2.0 * eps)
    expected = transport @ raw @ transport.T
    assert np.linalg.norm(expected[:3, 3:] - raw[:3, 3:]) > 1e-6
    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-6, atol=1e-10)
