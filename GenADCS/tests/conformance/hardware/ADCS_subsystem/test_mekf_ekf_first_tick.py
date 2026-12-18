"""One-tick MEKF and EKF on every backend against an independent numpy filter.

The reference below is written from the textbook equations, not from GenADCS:

- scalar-first Hamilton quaternion ``q``; body components ``b = R(q) B``, with
  ``R`` the active rotation matrix of ``q``;
- constant-rate propagation ``q+ = exp(-w dt) (x) q``;
- MEKF error ``q_true = exp(e) (x) q_est``; Jacobians derived analytically;
- continuous white angular-acceleration noise with PSD ``A``;
- one Joseph-form update per sensor, in sensor-list order, with the MEKF reset
  ``I + [d x]/2`` and the EKF unit-norm tangent projection.

Sensor-list order is the contract shared by the C++, Rust and Python MEKF/EKF
and by every UKF variant. With a 0.1 rad prior, applying the magnetometer
before a star tracker listed ahead of it moves the one-tick estimate by about
1.3e-3 rad, far above the tolerances used here.
"""

from importlib import import_module
from typing import Any, cast

import numpy as np
import pytest

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
    prepare_sensors,
)


# ----------------------------------------------------------------- reference
def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def qmul(a, b):
    a0, av = a[0], a[1:]
    b0, bv = b[0], b[1:]
    return np.concatenate([[a0 * b0 - av @ bv], a0 * bv + b0 * av + np.cross(av, bv)])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def rot(q):
    """Active rotation: rot(q) @ v == vec(q (x) [0, v] (x) q*)."""
    q = q / np.linalg.norm(q)
    s, v = q[0], q[1:]
    return (s * s - v @ v) * np.eye(3) + 2.0 * np.outer(v, v) + 2.0 * s * skew(v)


def qexp(u):
    t = np.linalg.norm(u)
    if t < 1e-14:
        return np.array([1.0, *(0.5 * u)]) / np.linalg.norm([1.0, *(0.5 * u)])
    return np.concatenate([[np.cos(t / 2)], np.sin(t / 2) * u / t])


def qlog(q):
    q = q / np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    n = np.linalg.norm(q[1:])
    if n < 1e-14:
        return 2.0 * q[1:]
    return 2.0 * np.arctan2(n, q[0]) * q[1:] / n


def left_jacobian(u):
    t = np.linalg.norm(u)
    k = skew(u)
    if t < 1e-8:
        return np.eye(3) + 0.5 * k + k @ k / 6.0
    return np.eye(3) + (1 - np.cos(t)) / t**2 * k + (t - np.sin(t)) / t**3 * k @ k


def process_noise(a, dt):
    q6 = np.zeros((6, 6))
    q6[:3, :3] = a * dt**3 / 3.0
    q6[:3, 3:] = -a * dt**2 / 2.0
    q6[3:, :3] = -a * dt**2 / 2.0
    q6[3:, 3:] = a * dt
    return q6


# ----------------------------------------------------------------- MEKF
def mekf_predict(q, w, p, a, dt):
    u = -w * dt
    inc = qexp(u)
    phi = np.eye(6)
    phi[:3, :3] = rot(inc)  # exp(u) exp(e) exp(-u) = exp(R(inc) e)
    phi[:3, 3:] = -left_jacobian(u) * dt  # exp(u + d) ~ exp(J_l(u) d) exp(u), d = -dw dt
    pn = phi @ p @ phi.T + process_noise(a, dt)
    qn = qmul(inc, q)
    return qn / np.linalg.norm(qn), w.copy(), 0.5 * (pn + pn.T)


def mekf_correct(q, w, p, residual, h, r):
    s = h @ p @ h.T + r
    k = p @ h.T @ np.linalg.inv(s)
    d = k @ residual
    a = np.eye(6) - k @ h
    pn = a @ p @ a.T + k @ r @ k.T
    # remaining error e' = log(exp(e) exp(-d)) ~ (I + [d x]/2)(e - d)
    g = np.eye(6)
    g[:3, :3] += 0.5 * skew(d[:3])
    pn = g @ pn @ g.T
    qn = qmul(qexp(d[:3]), q)
    return qn / np.linalg.norm(qn), w + d[3:], 0.5 * (pn + pn.T)


def mekf_gyro(q, w, p, z, mount, bias, r):
    h = np.zeros((3, 6))
    h[:, 3:] = mount
    return mekf_correct(q, w, p, z - bias - mount @ w, h, r)


def mekf_mag(q, w, p, z, mount, b_inertial, bias, r):
    b = rot(q) @ b_inertial
    h = np.zeros((3, 6))
    h[:, :3] = -mount @ skew(b)  # R(exp e) b ~ b + e x b = b - [b x] e
    return mekf_correct(q, w, p, z - (mount @ b + bias), h, r)


def mekf_tracker(
    q: np.ndarray, w: np.ndarray, p: np.ndarray, z: np.ndarray, mount_q: np.ndarray, r: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    residual = cast(np.ndarray, qlog(qmul(z, qconj(qmul(mount_q, q)))))
    # M (x) exp(e) (x) q = exp(R(M) e) (x) M (x) q, so the residual is
    # log(exp(residual) (x) exp(-R(M) e)): -d/de = J_r(residual)^-1 R(M), with
    # J_r(v) = J_l(-v).
    h = np.zeros((3, 6))
    h[:, :3] = np.linalg.inv(cast(np.ndarray, left_jacobian(-residual))) @ rot(mount_q)
    return cast(tuple[np.ndarray, np.ndarray, np.ndarray], mekf_correct(q, w, p, residual, h, r))


# ----------------------------------------------------------------- EKF
def _right_matrix(q):
    """e (x) q == _right_matrix(q) @ e."""
    s, v = q[0], q[1:]
    m = np.empty((4, 4))
    m[0, 0], m[0, 1:] = s, -v
    m[1:, 0], m[1:, 1:] = v, s * np.eye(3) - skew(v)
    return m


def _left_matrix(e):
    """e (x) q == _left_matrix(e) @ q."""
    s, v = e[0], e[1:]
    m = np.empty((4, 4))
    m[0, 0], m[0, 1:] = s, -v
    m[1:, 0], m[1:, 1:] = v, s * np.eye(3) + skew(v)
    return m


def _exp_jacobian(u):
    t = np.linalg.norm(u)
    f = np.sin(t / 2) / t
    df = (0.5 * np.cos(t / 2) * t - np.sin(t / 2)) / t**2
    j = np.empty((4, 3))
    j[0] = -0.5 * np.sin(t / 2) * u / t
    j[1:] = f * np.eye(3) + df * np.outer(u, u) / t
    return j


def _tangent(q, p):
    g = np.eye(7)
    g[:4, :4] -= np.outer(q, q)
    pn = g @ p @ g.T
    return 0.5 * (pn + pn.T)


def ekf_predict(q, w, p, a, dt):
    u = -w * dt
    inc = qexp(u)
    raw = qmul(inc, q)
    qn = raw / np.linalg.norm(raw)
    norm_j = (np.eye(4) - np.outer(qn, qn)) / np.linalg.norm(raw)
    f = np.eye(7)
    f[:4, :4] = norm_j @ _left_matrix(inc)
    f[:4, 4:] = norm_j @ _right_matrix(q) @ _exp_jacobian(u) * (-dt)
    lift = np.zeros((7, 6))  # d q / d e for q_true = exp(e) (x) q at e = 0
    lift[0, :3] = -0.5 * qn[1:]
    lift[1:4, :3] = 0.5 * (qn[0] * np.eye(3) - skew(qn[1:]))
    lift[4:, 3:] = np.eye(3)
    pn = f @ p @ f.T + lift @ process_noise(a, dt) @ lift.T
    return qn, w.copy(), _tangent(qn, pn)


def ekf_correct(q, w, p, residual, h, r):
    s = h @ p @ h.T + r
    k = p @ h.T @ np.linalg.inv(s)
    d = k @ residual
    a = np.eye(7) - k @ h
    pn = a @ p @ a.T + k @ r @ k.T
    qn = (q + d[:4]) / np.linalg.norm(q + d[:4])
    return qn, w + d[4:], _tangent(qn, pn)


def ekf_gyro(q, w, p, z, mount, bias, r):
    h = np.zeros((3, 7))
    h[:, 4:] = mount
    return ekf_correct(q, w, p, z - bias - mount @ w, h, r)


def ekf_mag(q, w, p, z, mount, b_inertial, bias, r):
    s, v = q[0], q[1:]
    B = b_inertial
    dq = np.empty((3, 4))  # d(R(q) B)/dq for unit q
    dq[:, 0] = 2 * s * B + 2 * np.cross(v, B)
    dq[:, 1:] = -2 * np.outer(B, v) + 2 * (v @ B) * np.eye(3) + 2 * np.outer(v, B) - 2 * s * skew(B)
    h = np.zeros((3, 7))
    h[:, :4] = mount @ dq @ (np.eye(4) - np.outer(q, q))  # through q / |q|
    return ekf_correct(q, w, p, z - (mount @ rot(q) @ B + bias), h, r)


def _log_jacobian(rho):
    """d log(rho) / d rho for a unit quaternion with rho[0] >= 0."""
    s, v = rho[0], rho[1:]
    n = np.linalg.norm(v)
    d = n * n + s * s
    theta = 2 * np.arctan2(n, s)
    j = np.empty((3, 4))
    j[:, 0] = -2 * v / d
    df_dn = (2 * s / d * n - theta) / n**2
    j[:, 1:] = theta / n * np.eye(3) + df_dn * np.outer(v, v) / n
    return j


def ekf_tracker(q, w, p, z, mount_q, r):
    pred = qmul(mount_q, q)
    if z @ pred < 0:
        z = -z
    rho = qmul(z, qconj(pred))
    sign = 1.0
    if rho[0] < 0:
        rho, sign = -rho, -1.0
    conj = np.diag([1.0, -1.0, -1.0, -1.0])
    # rho = z (x) conj(q) (x) conj(M)
    drho = sign * _left_matrix(z) @ _right_matrix(qconj(mount_q)) @ conj @ (np.eye(4) - np.outer(q, q))
    h = np.zeros((3, 7))
    h[:, :4] = -_log_jacobian(rho) @ drho
    return ekf_correct(q, w, p, qlog(rho), h, r)


# ----------------------------------------------------------------- tick
def tick(kind, q, w, p, a, dt, sensors):
    """sensors: list of ("gyro"|"mag", z, mount, bias, r[, b_inertial]) in processing order."""
    predict, gyro, mag = (
        (mekf_predict, mekf_gyro, mekf_mag) if kind == "mekf" else (ekf_predict, ekf_gyro, ekf_mag)
    )
    q, w, p = predict(q, w, p, a, dt)
    for sensor in sensors:
        if sensor[0] == "gyro":
            q, w, p = gyro(q, w, p, *sensor[1:])
        elif sensor[0] == "tracker":
            tracker = mekf_tracker if kind == "mekf" else ekf_tracker
            q, w, p = tracker(q, w, p, *sensor[1:])
        else:
            z, mount, bias, r, b_inertial = sensor[1:]
            q, w, p = mag(q, w, p, z, mount, b_inertial, bias, r)
    return q, w, p


# ----------------------------------------------------------------- scenario
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
GYRO = (qexp(np.array([0.1, 0.0, 0.0])), np.diag([1e-3, 1.5e-3, 2e-3]), np.array([0.001, -0.002, 0.0005]))
MAG = (qexp(np.array([0.0, 0.0, 0.3])), np.eye(3) * 1e-3)
TRACKER = (qexp(np.array([0.0, 0.2, 0.0])), np.diag([2e-3, 2e-3, 3e-3]))
FIELD = np.array([0.6, -0.3, 0.74])
Q_TRUE = qexp(np.array([0.3, -0.2, 0.5]))
W_TRUE = np.array([0.02, -0.03, 0.05])
DT = 0.1
PSD = np.eye(3) * 1e-6
WIDTHS = {"gyro": 3, "mag": 3, "tracker": 4}
ORDERS = (("gyro", "tracker", "mag"), ("gyro", "mag"), ("mag", "gyro", "tracker"), ("tracker", "mag"))


def _measurements() -> dict[str, np.ndarray]:
    q_next = qmul(qexp(-W_TRUE * DT), Q_TRUE)
    return {
        "gyro": rot(GYRO[0]) @ W_TRUE + GYRO[2],
        "mag": rot(MAG[0]) @ rot(q_next) @ FIELD,
        "tracker": qmul(TRACKER[0], q_next),
    }


def _layout(order: tuple[str, ...]) -> tuple[dict[str, int], np.ndarray]:
    """Readings are packed by sensor kind (gyro, magnetometer, tracker), not list order."""
    measured = _measurements()
    offsets: dict[str, int] = {}
    parts = []
    for name in ("gyro", "mag", "tracker"):
        if name in order:
            offsets[name] = sum(WIDTHS[n] for n in offsets)
            parts.append(measured[name])
    return offsets, np.concatenate(parts)


def _prior(filt: str, sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    error = np.array([1.0, -0.5, 0.7])
    q0 = qmul(qexp(error / np.linalg.norm(error) * sigma), Q_TRUE)
    w0 = W_TRUE + 0.002
    if filt == "mekf":
        return q0, w0, np.diag([sigma**2] * 3 + [1e-4] * 3)
    return q0, w0, np.diag([sigma**2 / 4] * 4 + [1e-4] * 3)


def _reference(filt: str, order: tuple[str, ...], q0, w0, p0):
    z = _measurements()
    sensors = {
        "gyro": ("gyro", z["gyro"], rot(GYRO[0]), GYRO[2], GYRO[1] @ GYRO[1].T),
        "mag": ("mag", z["mag"], rot(MAG[0]), np.zeros(3), MAG[1] @ MAG[1].T, FIELD),
        "tracker": ("tracker", z["tracker"], TRACKER[0], TRACKER[1] @ TRACKER[1].T),
    }
    return tick(filt, q0, w0, p0, PSD, DT, [sensors[name] for name in order])


def _backend_step(adcs_api: Any, filt: str, order: tuple[str, ...], q0, w0, p0):
    mod = import_module(f"{adcs_api.__name__}.estimator.attitude_estimator")
    offsets, readings = _layout(order)
    if ".cpp." in adcs_api.__name__:
        sensors = []
        for name in order:
            sensor = mod.Sensor()
            sensor.offset = offsets[name]
            if name == "gyro":
                sensor.code, sensor.orientation, sensor.noise_cholesky, sensor.bias = 0, GYRO[0], GYRO[1], GYRO[2]
            elif name == "mag":
                sensor.code, sensor.orientation, sensor.noise_cholesky = 1, MAG[0], MAG[1]
                sensor.reference, sensor.saturation = FIELD, 10.0
            else:
                sensor.code, sensor.orientation, sensor.noise_cholesky = 2, TRACKER[0], TRACKER[1]
            sensors.append(sensor)
        if filt == "mekf":
            return mod.step(q0, w0, p0, PSD, DT, readings, sensors)
        return mod._attitude_estimator.ekf_step(q0, w0, p0, PSD, DT, readings, sensors)
    build = {
        "gyro": lambda: Gyroscope(np.zeros(3), GYRO[0], IDENTITY, 10.0, GYRO[1] @ GYRO[1].T, GYRO[2]),
        "mag": lambda: Magnetometer(np.zeros(3), MAG[0], IDENTITY, 10.0, MAG[1] @ MAG[1].T, np.zeros(3)),
        "tracker": lambda: AutonomousStarTracker(
            np.zeros(3), TRACKER[0], IDENTITY, 10.0, TRACKER[1] @ TRACKER[1].T, np.zeros(3)
        ),
    }
    config = prepare_sensors(
        cast(Any, [build[name]() for name in order]),
        Environment(magnetic_field=cast(Any, object()), ephemeris=cast(Any, object())),
    )
    np.testing.assert_array_equal(config[9], [offsets[name] for name in order])
    references = np.array([FIELD, np.zeros(3), np.zeros(3)])
    if filt == "mekf":
        return mod.step(q0, w0, p0, PSD, DT, readings, config, references=references)
    if ".rust." in adcs_api.__name__:
        return mod.ekf_step(q0, w0, p0, PSD, DT, readings, config, references=references)
    ekf = import_module(f"{mod.__name__}.attitude_ekf")
    return ekf.step(q0, w0, p0, PSD, DT, readings, config, references=references)


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(qlog(qmul(a, qconj(b)))))


@pytest.mark.parametrize("filt", ("mekf", "ekf"))
@pytest.mark.parametrize("order", ORDERS, ids=lambda order: "-".join(order))
@pytest.mark.parametrize("sigma", (0.01, 0.1))
def test_first_tick_matches_independent_reference(
    adcs_api: Any, filt: str, order: tuple[str, ...], sigma: float
) -> None:
    q0, w0, p0 = _prior(filt, sigma)
    ref_q, ref_w, ref_p = _reference(filt, order, q0, w0, p0)
    q, w, p = _backend_step(adcs_api, filt, order, q0, w0, p0)
    # The measurement Jacobians are analytic on both sides (issue #882): the
    # MEKF agrees to rounding (3e-15 rad, covariance 7e-13 relative). The EKF
    # still differences its state transition with a 1e-7 step: 2e-11 rad,
    # covariance 4e-7 relative.
    ref_q, ref_w, ref_p = cast(tuple[np.ndarray, np.ndarray, np.ndarray], (ref_q, ref_w, ref_p))
    if filt == "mekf":
        assert _angle(q, ref_q) < 1e-13
        np.testing.assert_allclose(w, ref_w, atol=1e-15)
        np.testing.assert_allclose(p, ref_p, rtol=1e-10, atol=1e-20)
        return
    assert _angle(q, ref_q) < 1e-9
    np.testing.assert_allclose(w, ref_w, atol=1e-10)
    np.testing.assert_allclose(p, ref_p, rtol=1e-5, atol=1e-11)


def test_reference_separates_the_two_update_orders() -> None:
    """Guard the test's power: the old directions-first order is far outside tolerance."""
    for filt in ("mekf", "ekf"):
        q0, w0, p0 = _prior(filt, 0.1)
        listed = _reference(filt, ("gyro", "tracker", "mag"), q0, w0, p0)[0]
        directions_first = _reference(filt, ("mag", "gyro", "tracker"), q0, w0, p0)[0]
        assert _angle(listed, directions_first) > 1e-3
