"""Shared contract and compiled kernels for orbit estimators.

An orbit estimator holds an inertial (GCRF) position and velocity estimate,
``x = [r, v]`` in metres and metres per second, with its 6x6 covariance. It
consumes the readings of the satellite's GNSS receivers. The Python object
validates its configuration once; simulation loops use only the numeric
arrays returned by :meth:`OrbitEstimator.prepare` and the compiled
:func:`orbit_update` kernel.

References: Montenbruck & Gill, *Satellite Orbits* (2000), chs. 3, 7, 8;
Tapley, Schutz & Born, *Statistical Orbit Determination* (2004), ch. 4.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

from GenADCS.backends.python.environment.gravity.j_gravity_model import (
    EARTH_MU_M3_S2 as EARTH_MU,
)
from GenADCS.backends.python.environment.gravity.j_gravity_model import (
    EARTH_REFERENCE_RADIUS_M as EARTH_RADIUS,
)
from GenADCS.backends.python.environment.gravity.j_gravity_model import (
    EARTH_ZONAL_COEFFICIENTS,
)
from GenADCS.backends.python.helpers.math.frames.conversions import (
    ecef_to_gcrf_matrix,
)

#: Earth J2 of the GenADCS J-gravity model, used by the orbit EKF dynamics.
EARTH_J2 = float(EARTH_ZONAL_COEFFICIENTS[0])

ORBIT_DIAGNOSTIC_FIELDS = frozenset(
    ("estimated_position", "estimated_velocity", "estimated_orbit_covariance")
)
#: Width of one recorded orbit-estimate row: position, velocity, covariance.
ORBIT_RECORD_WIDTH = 42
#: Estimator kinds used by the compiled loops.
ORBIT_NONE = 0
ORBIT_GNSS = 1
ORBIT_EKF = 2
MEASUREMENT_NOISE_FRAMES = ("sensor", "ecef")


@dataclass(slots=True, eq=False)
class OrbitEstimate:
    """Run-time orbit estimate: GCRF position (m), velocity (m/s), 6x6 covariance.

    ``valid`` is false before the first estimate exists (a GNSS pass-through
    before its first reading). ``predicted`` records whether the estimate has
    been used once, after which an update first predicts over ``dt``.
    """

    position: np.ndarray
    velocity: np.ndarray
    covariance: np.ndarray
    julian_date: float = float("nan")
    valid: bool = True
    predicted: bool = False

    def __eq__(self, other: object) -> bool:
        # See AttitudeState: array fields need np.array_equal for a bool result.
        if not isinstance(other, OrbitEstimate):
            return NotImplemented
        return (
            np.array_equal(np.asarray(self.position), np.asarray(other.position))
            and np.array_equal(np.asarray(self.velocity), np.asarray(other.velocity))
            and np.array_equal(np.asarray(self.covariance), np.asarray(other.covariance))
            and self.julian_date == other.julian_date
            and self.valid == other.valid
            and self.predicted == other.predicted
        )

    __hash__ = None  # type: ignore[assignment]

    def to_dict(self) -> dict[str, object]:
        """The ``orbit`` block of an estimate hand-off: plain arrays and the epoch."""
        return {
            "position": self.position.copy(),
            "velocity": self.velocity.copy(),
            "covariance": self.covariance.copy(),
            "julian_date": float(self.julian_date),
        }


class OrbitEstimator:
    """Validated configuration shared by the GNSS pass-through and the orbit EKF.

    ``measurement_noise_frame`` selects how a GNSS sensor's noise is read:
    ``"sensor"`` (default) uses the sensor's own 6x6 inertial covariance,
    cross terms included. ``"ecef"`` reads the diagonal of each 3x3 block as
    per-axis variances in Earth-fixed axes and rotates each block into GCRF at
    the measurement epoch, as GenADCS 0.2.2 did for its Earth-fixed receiver.
    """

    KIND = ORBIT_NONE
    DIAGNOSTIC_FIELDS = ORBIT_DIAGNOSTIC_FIELDS

    def __init__(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        covariance: np.ndarray,
        process_noise: np.ndarray,
        *,
        gravity_degree: int = 2,
        measurement_noise_frame: str = "sensor",
        record: tuple[str, ...] = (),
        require_finite: bool = True,
    ) -> None:
        r = np.asarray(position, dtype=np.float64)
        v = np.asarray(velocity, dtype=np.float64)
        p = np.asarray(covariance, dtype=np.float64)
        q = np.asarray(process_noise, dtype=np.float64)
        if r.shape != (3,) or v.shape != (3,):
            raise ValueError("position and velocity must be 3-vectors")
        if require_finite and not (np.all(np.isfinite(r)) and np.all(np.isfinite(v))):
            raise ValueError("position and velocity must be finite")
        if require_finite and np.linalg.norm(r) == 0.0:
            raise ValueError("position must be nonzero")
        for name, value, check in (
            ("covariance", p, require_finite),
            ("process_noise", q, True),
        ):
            if value.shape != (6, 6):
                raise ValueError(f"{name} must be 6x6, got {value.shape}")
            if check:
                if not np.all(np.isfinite(value)) or not np.allclose(value, value.T):
                    raise ValueError(f"{name} must be a finite symmetric 6x6 matrix")
                if np.linalg.eigvalsh(0.5 * (value + value.T)).min() < -1e-12 * max(
                    1.0, float(np.abs(value).max())
                ):
                    raise ValueError(f"{name} must be positive semidefinite")
        if isinstance(gravity_degree, bool) or gravity_degree not in (0, 2):
            raise ValueError("gravity_degree must be 0 (point mass) or 2 (with J2)")
        if measurement_noise_frame not in MEASUREMENT_NOISE_FRAMES:
            raise ValueError("measurement_noise_frame must be 'sensor' or 'ecef'")
        self.position = np.ascontiguousarray(r)
        self.velocity = np.ascontiguousarray(v)
        self.covariance = np.ascontiguousarray(p)
        self.process_noise = np.ascontiguousarray(q)
        self.gravity_degree = int(gravity_degree)
        self.measurement_noise_frame = measurement_noise_frame
        self.record = frozenset(record)
        unknown = self.record - self.DIAGNOSTIC_FIELDS
        if unknown:
            raise ValueError(f"unknown orbit estimator diagnostic fields: {sorted(unknown)}")

    def prepare(self) -> OrbitEstimate:
        """Return an independent run-time estimate for one simulation run."""
        valid = bool(np.all(np.isfinite(self.position)) and np.all(np.isfinite(self.velocity)))
        return OrbitEstimate(
            self.position.copy(),
            self.velocity.copy(),
            self.covariance.copy(),
            valid=valid,
        )

    def update(
        self,
        estimate: OrbitEstimate,
        measurements,
        measurement_noises,
        dt: float,
        julian_date: float,
    ) -> OrbitEstimate:
        """Advance ``estimate`` over ``dt`` seconds and consume GNSS readings.

        ``measurements`` are GCRF ``[r, v]`` 6-vectors; a reading with any NaN
        is skipped. ``measurement_noises`` are the matching 6x6 covariances in
        the sensor frame selected by ``measurement_noise_frame``.
        """
        z = np.asarray(measurements, dtype=np.float64).reshape(-1, 6)
        noises = np.asarray(measurement_noises, dtype=np.float64).reshape(-1, 6, 6)
        if z.shape[0] != noises.shape[0]:
            raise ValueError("measurements and measurement_noises must have the same length")
        dt = float(dt)
        if not np.isfinite(dt) or dt < 0.0:
            raise ValueError("dt must be finite and nonnegative seconds")
        x = np.concatenate((estimate.position, estimate.velocity)).astype(np.float64)
        p = np.array(estimate.covariance, dtype=np.float64)
        status = np.array([int(estimate.valid), int(estimate.predicted)], dtype=np.int64)
        orbit_update(
            self.KIND,
            x,
            p,
            self.process_noise,
            status,
            self.gravity_degree,
            self.measurement_noise_frame == "ecef",
            dt,
            np.ascontiguousarray(z),
            np.ascontiguousarray(noises),
            float(julian_date),
        )
        return OrbitEstimate(
            x[:3].copy(),
            x[3:].copy(),
            p,
            float(julian_date),
            bool(status[0]),
            bool(status[1]),
        )


@njit(cache=True, nogil=True)
def measurement_covariance(
    noise: np.ndarray, ecef_axes: bool, julian_date: float
) -> np.ndarray:
    """GCRF measurement covariance of one GNSS reading.

    With ``ecef_axes`` the diagonals of the position and velocity blocks are
    per-axis Earth-fixed variances ``D``; each block becomes ``C D C^T`` with
    ``C`` the ECEF-to-GCRF rotation at ``julian_date``. Otherwise the sensor
    noise is already inertial and is returned unchanged.
    """
    if not ecef_axes:
        return noise.copy()
    c = ecef_to_gcrf_matrix(julian_date, julian_date)
    result = np.zeros((6, 6))
    for start in (0, 3):
        block = np.zeros((3, 3))
        for i in range(3):
            block[i, i] = noise[start + i, start + i]
        rotated = c @ block @ c.T
        result[start : start + 3, start : start + 3] = 0.5 * (rotated + rotated.T)
    return result


@njit(cache=True, nogil=True)
def two_body_derivative(x: np.ndarray, gravity_degree: int) -> np.ndarray:
    """Time derivative of ``[r, v]`` for point-mass gravity plus optional J2.

    J2 acceleration (the n = 2 zonal term of Montenbruck & Gill 2000, ch. 3):
    ``a = k / r^5 [x (5 z^2/r^2 - 1), y (5 z^2/r^2 - 1), z (5 z^2/r^2 - 3)]``
    with ``k = 1.5 J2 mu Re^2``, the GenADCS Earth constants.
    """
    out = np.empty(6)
    out[:3] = x[3:]
    rx, ry, rz = x[0], x[1], x[2]
    r2 = rx * rx + ry * ry + rz * rz
    r = np.sqrt(r2)
    mu_r3 = EARTH_MU / (r2 * r)
    out[3] = -mu_r3 * rx
    out[4] = -mu_r3 * ry
    out[5] = -mu_r3 * rz
    if gravity_degree >= 2:
        k = 1.5 * EARTH_J2 * EARTH_MU * EARTH_RADIUS * EARTH_RADIUS / (r2 * r2 * r)
        u = 5.0 * rz * rz / r2
        out[3] += k * rx * (u - 1.0)
        out[4] += k * ry * (u - 1.0)
        out[5] += k * rz * (u - 3.0)
    return out


@njit(cache=True, nogil=True)
def two_body_gradient(position: np.ndarray, gravity_degree: int) -> np.ndarray:
    """Gravity gradient ``G = da/dr`` of :func:`two_body_derivative`.

    Point mass: ``G = mu / r^3 (3 r_hat r_hat^T - I)``. The J2 term follows
    from differentiating the acceleration above, as in the variational
    equations of Montenbruck & Gill (2000), ch. 7:
    ``G_J2 = k/r^5 [diag(u - c) - (5/r^2) diag(u - c) r r^T
    + (10 z / r^2) r e_z^T - (10 z^2 / r^4) r r^T]``, ``c = (1, 1, 3)``.
    """
    rx, ry, rz = position[0], position[1], position[2]
    r2 = rx * rx + ry * ry + rz * rz
    r = np.sqrt(r2)
    g = np.zeros((3, 3))
    mu_r3 = EARTH_MU / (r2 * r)
    for i in range(3):
        for j in range(3):
            g[i, j] = 3.0 * mu_r3 * position[i] * position[j] / r2
        g[i, i] -= mu_r3
    if gravity_degree >= 2:
        k = 1.5 * EARTH_J2 * EARTH_MU * EARTH_RADIUS * EARTH_RADIUS / (r2 * r2 * r)
        u = 5.0 * rz * rz / r2
        c = np.array([1.0, 1.0, 3.0])
        for i in range(3):
            for j in range(3):
                value = -5.0 / r2 * (u - c[i]) * position[i] * position[j]
                value -= 10.0 * rz * rz / (r2 * r2) * position[i] * position[j]
                if j == 2:
                    value += 10.0 * rz / r2 * position[i]
                if i == j:
                    value += u - c[i]
                g[i, j] += k * value
    return g


@njit(cache=True, nogil=True)
def _dynamics_jacobian(x: np.ndarray, gravity_degree: int) -> np.ndarray:
    a = np.zeros((6, 6))
    for i in range(3):
        a[i, i + 3] = 1.0
    a[3:, :3] = two_body_gradient(x[:3], gravity_degree)
    return a


@njit(cache=True, nogil=True)
def rk4_state_and_stm(
    x: np.ndarray, dt: float, gravity_degree: int
) -> tuple[np.ndarray, np.ndarray]:
    """One RK4 step of :func:`two_body_derivative` and its exact 6x6 Jacobian.

    The state transition matrix is the derivative of the RK4 map itself,
    chained through the stage Jacobians ``A_i = df/dx(x_i)``:
    ``D1 = A1``, ``D2 = A2 (I + h/2 D1)``, ``D3 = A3 (I + h/2 D2)``,
    ``D4 = A4 (I + h D3)``, ``Phi = I + h/6 (D1 + 2 D2 + 2 D3 + D4)``.
    """
    eye = np.eye(6)
    k1 = two_body_derivative(x, gravity_degree)
    x2 = x + 0.5 * dt * k1
    k2 = two_body_derivative(x2, gravity_degree)
    x3 = x + 0.5 * dt * k2
    k3 = two_body_derivative(x3, gravity_degree)
    x4 = x + dt * k3
    k4 = two_body_derivative(x4, gravity_degree)
    d1 = _dynamics_jacobian(x, gravity_degree)
    d2 = _dynamics_jacobian(x2, gravity_degree) @ (eye + 0.5 * dt * d1)
    d3 = _dynamics_jacobian(x3, gravity_degree) @ (eye + 0.5 * dt * d2)
    d4 = _dynamics_jacobian(x4, gravity_degree) @ (eye + dt * d3)
    x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    phi = eye + (dt / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
    return x_next, phi


@njit(cache=True, nogil=True)
def orbit_update(
    kind: int,
    x: np.ndarray,
    p: np.ndarray,
    q: np.ndarray,
    status: np.ndarray,
    gravity_degree: int,
    ecef_axes: bool,
    dt: float,
    measurements: np.ndarray,
    noises: np.ndarray,
    julian_date: float,
) -> None:
    """Advance one orbit estimate in place at a GNSS tick.

    ``status`` is ``[valid, predicted]``. Kind 1 (pass-through) copies the
    first finite reading and its covariance, and otherwise keeps the last
    estimate. Kind 2 (EKF) predicts with one RK4 step over ``dt`` unless this
    is its first use, adds the discrete ``Q`` once, then applies every finite
    reading in turn with a Joseph-form update. Sequential updates with
    independent receivers equal the stacked update in exact arithmetic.
    """
    if kind == ORBIT_GNSS:
        for i in range(measurements.shape[0]):
            if np.all(np.isfinite(measurements[i])):
                x[:] = measurements[i]
                p[:, :] = measurement_covariance(noises[i], ecef_axes, julian_date)
                status[0] = 1
                break
        status[1] = 1
        return
    if kind != ORBIT_EKF:
        return
    if status[1] and dt > 0.0:
        x_next, phi = rk4_state_and_stm(x, dt, gravity_degree)
        x[:] = x_next
        predicted = phi @ p @ phi.T + q
        p[:, :] = 0.5 * (predicted + predicted.T)
    status[1] = 1
    eye = np.eye(6)
    for i in range(measurements.shape[0]):
        if not np.all(np.isfinite(measurements[i])):
            continue
        r = measurement_covariance(noises[i], ecef_axes, julian_date)
        s = p + r
        gain = np.linalg.solve(s, p).T  # K = P S^-1 with S, P symmetric
        x[:] = x + gain @ (measurements[i] - x)
        joseph = eye - gain
        updated = joseph @ p @ joseph.T + gain @ r @ gain.T
        p[:, :] = 0.5 * (updated + updated.T)
