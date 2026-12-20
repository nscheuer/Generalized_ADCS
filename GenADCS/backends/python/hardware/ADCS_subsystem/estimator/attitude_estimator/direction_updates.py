"""Shared magnetic and optical attitude corrections for EKF and MEKF."""

import numpy as np
from GenADCS.backends.shared._runtime_spec import (
    SENSOR_WIDTHS,
    SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR,
    SENSOR_FINE_SUN_SENSOR,
    SENSOR_MAGNETOMETER,
)
from numba import njit
from numpy.typing import NDArray
from ...sensors.sensor_config import SensorConfig
from ...sensors.kernels import (
    vector_measurement,
    scalar_sun_measurement,
    fine_direction_measurement,
    fine_direction_available,
)
from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    fine_sun_direction_jacobian,
    mounting_dcm,
    quaternion_error_jacobian,
    rotate_inertial_to_sensor,
    sun_in_body,
    outside_coarse_cone,
)
from GenADCS.backends.python.helpers.math.vector import skew
from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    multiply,
    normalize_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.interpolation import (
    rotation_vector_to_quaternion,
)
from .saturated_updates import linear_observation, mask_discarded, saturated, use_latent_field
from .innovation import innovation_nis, innovation_solve, magnetic_projection, report_skipped_update

from .censored_measurement import censored_measurement_update, non_detection_moments
from GenADCS.backends.shared.simulationresult import estimator_log as log_fields


@njit(cache=True, nogil=True)
def latent_field(
    q: np.ndarray, i: int, config: tuple[np.ndarray, ...], references: np.ndarray, bias: np.ndarray
) -> np.ndarray:
    """Magnetometer signal before clipping in instrument coordinates."""
    return rotate_inertial_to_sensor(references[0], q, config[1][i], config[2][i]) + bias


@njit(cache=True, nogil=True)
def measurement(q, i, config, references):
    (
        code,
        ori,
        mis,
        bias,
        chol,
        normal,
        fov,
        scalars,
        enabled,
        offsets,
        counts,
        starts,
    ) = config
    kind = code[i]
    if kind == SENSOR_MAGNETOMETER:
        return vector_measurement(
            references[0],
            q,
            ori[i],
            mis[i],
            bias[i, :3],
            chol[i, :3, :3],
            scalars[i, 0],
            True,
            False,
        )
    if kind == SENSOR_COARSE_SUN_SENSOR:
        return np.array(
            [
                scalar_sun_measurement(
                    references[1],
                    q,
                    ori[i],
                    mis[i],
                    normal[i],
                    scalars[i, 1],
                    bias[i, 0],
                    scalars[i, 2],
                    scalars[i, 0],
                    True,
                    False,
                    half_angle=fov[i, 0],  # pyright: ignore[reportUnknownArgumentType] -- untyped kernel inputs
                )
            ]
        )
    direction = references[1] if kind == SENSOR_FINE_SUN_SENSOR else references[2]  # pyright: ignore[reportUnknownVariableType] -- untyped kernel inputs
    if not fine_direction_available(direction, q, ori[i], mis[i], fov[i], True, True):
        return np.full(2, np.nan)
    return fine_direction_measurement(
        direction, q, ori[i], mis[i], bias[i, :2], chol[i, :2, :2], True, False
    )


@njit(cache=True, nogil=True)
def coarse_sun_latent(
    q: np.ndarray, i: int, config: tuple[np.ndarray, ...], references: np.ndarray
):
    """Coarse Sun sensor ``i`` before the cosine cut-off and the output clip.

    ``sensitivity * cos(incidence) + bias``: negative when the Sun is behind
    the sensor. Equal to ``measurement`` wherever that is not clipped.
    """
    sun = references[1]
    sun_norm = np.sqrt(np.dot(sun, sun))
    if sun_norm <= 0.0:
        return config[3][i, 0]
    normal_body = mounting_dcm(config[1][i], config[2][i]).T @ config[5][i]
    cosine = np.dot(normal_body, sun_in_body(sun, q)) / sun_norm
    # Keep the signed latent cosine for a full hemisphere. A narrower
    # optical stop blocks the signal before electronics and output clipping.
    if outside_coarse_cone(cosine, config[6][i, 0]):
        return config[3][i, 0]
    return config[7][i, 1] * cosine + config[3][i, 0]


@njit(cache=True, nogil=True)
def coarse_sun_censoring(mean, variance, reading, i, config):
    """Clipped-reading terms ``(expected, slope, noise)`` for coarse Sun sensor ``i``.

    ``mean`` and ``variance`` describe ``coarse_sun_latent`` under the state
    uncertainty. The sensor holds the bias below the cosine cut-off, adds its
    noise, and clips the result to ``[0, saturation]``.

    The unclipped value lies within ``bias +/- sensitivity``; the update uses
    that range to stay stable when the prior is wide (about 1 rad).
    """
    bias = config[3][i, 0]
    reach = abs(config[7][i, 1])
    return censored_measurement_update(
        reading,
        mean,
        variance,
        config[7][i, 2] ** 2,
        bias,
        0.0,
        config[7][i, 0],
        bias - reach,
        bias + reach,
    )


@njit(cache=True, nogil=True)
def latent_measurement(
    q: np.ndarray, i: int, config: tuple[np.ndarray, ...], references: np.ndarray
) -> np.ndarray:
    """``measurement`` with the coarse Sun sensor left unclipped."""
    if config[0][i] == 3:
        return np.array([coarse_sun_latent(q, i, config, references)])
    return measurement(q, i, config, references)


@njit(cache=True, nogil=True)
def attitude_jacobian(
    q: np.ndarray,
    i: int,
    config: tuple[np.ndarray, ...],
    references: np.ndarray,
    expected: np.ndarray,
    clipped: bool,
    latent_magnetic: bool = False,
) -> np.ndarray:
    """Jacobian of the prediction of direction sensor ``i`` in the left attitude error.

    The derivative of ``latent_measurement`` (``clipped`` false) or
    ``measurement`` (``clipped`` true) at ``Exp(e) * q`` with respect to
    ``e`` at zero, one row per reading. ``expected`` is that prediction at
    ``q``: a row that a saturation or clip holds constant is zero.

    The reference turns into the sensor frame as ``M R(q) v``, which moves by
    ``-M [R(q) v x] e``. The magnetometer reads it directly; the coarse Sun
    sensor reads ``sensitivity * normal . M R(q) v / |v|`` (the cosine law,
    held at zero behind the sensor when clipped); the fine sensors read the
    two ``atan2`` angles, chained through ``fine_sun_direction_jacobian``.
    """
    kind = config[0][i]
    if kind == SENSOR_MAGNETOMETER:
        reference = references[0]
    elif kind == SENSOR_FINE_EARTH_SENSOR:
        reference = references[2]
    else:
        reference = references[1]
    mount = mounting_dcm(config[1][i], config[2][i])
    body = sun_in_body(reference, q)
    rotated = -mount @ skew(body)
    if kind == SENSOR_MAGNETOMETER:
        if latent_magnetic:
            return rotated
        for row in range(3):
            if not abs(expected[row]) < config[7][i, 0]:
                rotated[row, :] = 0.0
        return rotated
    if kind == SENSOR_COARSE_SUN_SENSOR:
        h = np.zeros((1, 3))
        norm = np.sqrt(np.dot(reference, reference))
        if norm <= 0.0:
            return h
        normal = config[5][i]
        cosine = np.dot(normal, mount @ body) / norm
        if outside_coarse_cone(cosine, config[6][i, 0]):
            return h
        if clipped:
            lit = cosine > 0.0
            if not (lit and 0.0 < expected[0] < config[7][i, 0]):
                return h
        h[0] = config[7][i, 1] * (normal @ rotated) / norm
        return h
    return fine_sun_direction_jacobian(mount @ body) @ rotated


@njit(cache=True, nogil=True)
def bias_jacobian(i: int, config: tuple[np.ndarray, ...], expected: np.ndarray) -> np.ndarray:
    """Derivative of the clipped prediction of direction sensor ``i`` in its bias.

    The diagonal: reading ``k`` depends only on bias ``k``. ``expected`` is
    the clipped prediction (``measurement``, with the bias estimate). The bias
    adds before the clamp, so the derivative is one inside the limits and
    zero where the clamp holds the reading: a magnetometer axis with
    ``|expected| >= saturation``, a coarse Sun reading at zero or at
    saturation. Behind the coarse Sun sensor the cosine is cut to zero, but
    the bias still adds: the reading is the bias, clamped. The fine sensors
    add their bias to the angles without a clamp.
    """
    kind = config[0][i]
    saturation = config[7][i, 0]
    if kind == SENSOR_MAGNETOMETER:
        h = np.ones(3)
        for row in range(3):
            if not abs(expected[row]) < saturation:
                h[row] = 0.0
        return h
    if kind == SENSOR_COARSE_SUN_SENSOR:
        return np.array([1.0 if 0.0 < expected[0] < saturation else 0.0])
    return np.ones(2)


# Radius, in the unit sphere, of the disc around each projection pole of a
# fine Sun or Earth angle inside which a sigma point's angle is treated as
# undefined. See ``fine_pole_weights`` and the estimator guide.
FINE_POLE_RADIUS = 0.1


@njit(cache=True, nogil=True)
def fine_pole_weights(
    q: np.ndarray, i: int, config: tuple[np.ndarray, ...], references: np.ndarray
) -> np.ndarray:
    """Weight of each fine-sensor angle of a sigma point near a projection pole.

    ``atan2(x, z)`` is undefined where x and z both vanish, at the target
    direction (0, +-1, 0) in sensor axes, and ``atan2(y, z)`` at (+-1, 0, 0).
    Near such a pole an arbitrarily small rotation moves the angle by up to
    half a turn. With ``r`` the distance of the unit target direction from the
    pole's axis (``hypot(x, z)`` or ``hypot(y, z)``) the weight is the
    smoothstep ``t^2 (3 - 2 t)`` of ``t = min(1, r / FINE_POLE_RADIUS)``: zero at the
    pole, one (no change) outside the disc, continuous with its derivative.
    """
    direction = references[1] if config[0][i] == SENSOR_FINE_SUN_SENSOR else references[2]
    s = rotate_inertial_to_sensor(direction, q, config[1][i], config[2][i])
    norm = np.sqrt(np.dot(s, s))
    result = np.ones(2)
    if not norm > 0.0:
        return result
    s = s / norm
    for a in range(2):
        t = min(1.0, np.hypot(s[a], s[2]) / FINE_POLE_RADIUS)
        result[a] = t * t * (3.0 - 2.0 * t)
    return result


@njit(cache=True, nogil=True)
def outside_fov_angle(q, i, config, references):
    """Angle by which the target of fine sensor ``i`` is outside its field of view.

    A fine Sun or fine Earth sensor reads while ``|atan2(x, z)|`` and
    ``|atan2(y, z)|`` of the target direction in the sensor frame are within
    its two half-angles: a rectangular pyramid bounded by four planes through
    the sensor. This is the largest of the angles from those planes to the
    target, positive outside: the sensor reads exactly while it is not
    positive. It changes one for one with a rotation towards the nearest side
    and, unlike the two ``atan2`` angles, has no jump behind the sensor.
    """
    direction = references[1] if config[0][i] == 4 else references[2]
    s = rotate_inertial_to_sensor(direction, q, config[1][i], config[2][i])
    s = s / np.sqrt(np.dot(s, s))
    half_x = config[6][i, 0]
    half_y = config[6][i, 1]
    side_x = abs(s[0]) * np.cos(half_x) - s[2] * np.sin(half_x)
    side_y = abs(s[1]) * np.cos(half_y) - s[2] * np.sin(half_y)
    return np.arcsin(min(max(max(side_x, side_y), -1.0), 1.0))


@njit(cache=True, nogil=True)
def non_detection_valid(i, config, references, sun_lit):
    """Whether a missing reading from sensor ``i`` can only mean "target out of view".

    True for an enabled fine Sun or fine Earth sensor with a finite, non-zero
    target reference and both half-angles in (0, 90) degrees. The Sun sensor
    also needs ``sun_lit``: the caller states that the Sun is not eclipsed,
    the condition under which the Sun sensors are sampled. The Earth sensor
    has no such condition: it is silent only when the Earth is out of view.
    """
    kind = config[0][i]
    if (kind != SENSOR_FINE_SUN_SENSOR and kind != SENSOR_FINE_EARTH_SENSOR) or not config[8][i]:
        return False
    if kind == SENSOR_FINE_SUN_SENSOR and not sun_lit:
        return False
    direction = references[1] if kind == SENSOR_FINE_SUN_SENSOR else references[2]  # pyright: ignore[reportUnknownVariableType] -- untyped kernel inputs
    if not np.all(np.isfinite(direction)) or not np.dot(direction, direction) > 0.0:
        return False
    for axis in range(2):
        if not (config[6][i, axis] > 0.0 and config[6][i, axis] < 0.5 * np.pi):
            return False
    return True


@njit(cache=True, nogil=True)
def non_detection_sigma_terms(
    q_pts: np.ndarray,
    w_m: np.ndarray,
    w_c: np.ndarray,
    i: int,
    config: tuple[np.ndarray, ...],
    references: np.ndarray,
    sun_lit: bool,
) -> tuple[np.ndarray, float, float]:
    """Unscented terms ``(dz_pts, shift, spread)`` for a silent fine sensor ``i``.

    A negative-information (non-detection) update: ``outside_fov_angle`` is
    treated as a scalar measurement known only to be positive. ``dz_pts`` are
    its sigma-point deviations, with variance ``v = sum(w_c * dz_pts**2)``.
    ``non_detection_moments`` gives its mean and variance after the silence
    (the moments of the truncated normal distribution: the fully censored case
    of the Tobit Kalman filter, Allik et al., IEEE Trans. Control Systems
    Technology 24(1), 2016). ``shift`` is the change of the mean and
    ``spread`` the change of the variance, each divided by ``v``: with
    ``p_xz`` the cross-covariance with the state, the state moves by
    ``p_xz * shift`` and its covariance changes by
    ``outer(p_xz, p_xz) * spread``.

    Both are zero when there is nothing to use: ``non_detection_valid`` is
    false, or the filter already has the target out of view.
    """
    count = q_pts.shape[0]
    dz_pts = np.zeros(count)
    if not non_detection_valid(i, config, references, sun_lit):
        return dz_pts, 0.0, 0.0
    mean = 0.0
    for k in range(count):
        dz_pts[k] = outside_fov_angle(q_pts[k], i, config, references)
        mean += w_m[k] * dz_pts[k]
    variance = 0.0
    for k in range(count):
        dz_pts[k] -= mean
        variance += w_c[k] * dz_pts[k] * dz_pts[k]
    if not variance > 0.0:
        return dz_pts, 0.0, 0.0
    expected, remaining = non_detection_moments(mean, variance, 0.0)
    return dz_pts, (expected - mean) / variance, (remaining - variance) / (variance * variance)


@njit(cache=True, nogil=True)
def ungated_measurement(q, i, config, references):
    """Like ``measurement``, but fine Sun/Earth angles carry no field-of-view test.

    The sequential UKF and SRUKF use this for sigma points: a sigma point is a
    hypothesis about the attitude, not a statement that the sensor saw the
    target. They gate on the reading instead.
    """
    kind = config[0][i]
    if kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR:
        direction = references[1] if kind == SENSOR_FINE_SUN_SENSOR else references[2]  # pyright: ignore[reportUnknownVariableType] -- untyped kernel inputs
        return fine_direction_measurement(
            direction,
            q,
            config[1][i],
            config[2][i],
            config[3][i, :2],
            config[4][i, :2, :2],
            True,
            False,
        )
    return measurement(q, i, config, references)


@njit(cache=True, nogil=True)
def ungated_latent_measurement(
    q: np.ndarray, i: int, config: tuple[np.ndarray, ...], references: np.ndarray
) -> np.ndarray:
    """``ungated_measurement`` with the coarse Sun sensor left unclipped.

    The sequential UKF and SRUKF use this for sigma points: fine Sun/Earth
    angles carry no field-of-view test, and the coarse Sun sensor is left
    before its cosine cut-off and output clip (see ``coarse_sun_censoring``).
    """
    if config[0][i] == 3:
        return np.array([coarse_sun_latent(q, i, config, references)])
    return ungated_measurement(q, i, config, references)


@njit(cache=True, nogil=True)
def _direction_factor(covariance: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pivoted square root for nearly exact scalar directions, including zero pivots."""
    p = covariance.copy()
    factor = np.zeros_like(p)
    tol = 64 * np.finfo(np.float64).eps * np.max(np.abs(np.diag(p)))
    for k in range(p.shape[0]):
        pivot = np.argmax(np.diag(p))
        d = p[pivot, pivot]
        if d <= 0.0:
            if np.max(np.abs(p)) > tol:
                raise ValueError("direction covariance is indefinite")
            break
        factor[:, k] = p[:, pivot] / np.sqrt(d)
        p -= np.outer(factor[:, k], factor[:, k])
        p[pivot, :] = 0.0
        p[:, pivot] = 0.0
    return factor


@njit(cache=True, nogil=True)
def update(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    readings: np.ndarray,
    config: tuple[np.ndarray, ...],
    references: np.ndarray | None,
    full: bool,
    flags: int = 0,
    diagnostics: np.ndarray | None = None,
    skipped: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    for i in range(config[0].size):
        kind = config[0][i]
        if not config[8][i] or kind not in (
            SENSOR_MAGNETOMETER,
            SENSOR_COARSE_SUN_SENSOR,
            SENSOR_FINE_SUN_SENSOR,
            SENSOR_FINE_EARTH_SENSOR,
        ):
            continue
        width = SENSOR_WIDTHS[kind]
        observed = readings[config[9][i] : config[9][i] + width]
        if not np.all(np.isfinite(observed)):
            continue
        if references is None:
            raise ValueError(
                "magnetic and optical corrections require inertial references"
            )
        on_rail = saturated(kind, observed, config[7][i])
        latent_magnetic = use_latent_field(kind, config[7][i])
        if latent_magnetic:
            expected = latent_field(q, i, config, references, config[3][i, :3])
        else:
            expected = latent_measurement(q, i, config, references)
        if not np.all(np.isfinite(expected)):
            # The enabled sensor supplied a finite reading, even if the
            # estimated direction places its target outside the field of view.
            if skipped is not None:
                skipped[i] += 1.0
            else:
                report_skipped_update(i)
            continue
        h = np.zeros((width, p.shape[0]))
        attitude = attitude_jacobian(q, i, config, references, expected, False, latent_magnetic)
        if full:
            # Raw quaternion components, through the normalisation.
            h[:, :4] = attitude @ quaternion_error_jacobian(q)
        else:
            h[:, :3] = attitude
        if not np.all(np.isfinite(h)):
            continue
        noise_factor = np.ascontiguousarray(config[4][i, :width, :width])
        r = noise_factor @ np.ascontiguousarray(noise_factor.T)
        if kind == SENSOR_COARSE_SUN_SENSOR:
            # A clipped reading is not a point on the cosine law: use the
            # moments of the clipped reading. Far from the limits this
            # returns (expected, 1, noise variance) and changes nothing.
            expected[0], slope, r[0, 0] = coarse_sun_censoring(
                expected[0], (h @ p @ h.T)[0, 0], observed[0], i, config
            )
            h *= slope
        residual = observed - expected
        if kind == SENSOR_FINE_SUN_SENSOR or kind == SENSOR_FINE_EARTH_SENSOR:
            residual = (residual + np.pi) % (2 * np.pi) - np.pi
        keep = None
        if on_rail:
            residual, r, keep = linear_observation(observed, config[7][i], residual, r, h, p)
            if not np.any(keep):
                continue
        hp = h @ p
        innovation = hp @ h.T + r
        projection = None
        if kind == SENSOR_MAGNETOMETER and not on_rail:
            projection = magnetic_projection(
                expected, observed, config[3][i, :3], config[7][i, 0], config[4][i, :3, :3]
            )
        nis = np.nan
        if projection is None:
            solved, ok = innovation_solve(innovation, hp)
            if diagnostics is not None and flags & log_fields.LOG_NIS:
                nis = innovation_nis(innovation, residual)
        else:
            basis, transform, noise, u, variance = projection
            h2 = basis @ h
            h2p = h2 @ p
            s2 = h2p @ h2.T + noise
            x2, ok = innovation_solve(s2, h2p)
            # Return the gain in sensor coordinates for diagnostics and Joseph.
            solved = transform.T @ x2
            if diagnostics is not None and flags & log_fields.LOG_NIS and variance > 0.0:
                nis = innovation_nis(s2, transform @ residual) + np.dot(u, residual) ** 2 / variance
        if not ok:
            if skipped is not None:
                skipped[i] += 1.0
            else:
                report_skipped_update(i)
            continue
        gain = solved.T
        delta = gain @ residual
        if diagnostics is not None:
            reported_gain = gain
            if full:
                transform = np.zeros((6, 7))
                transform[:3, 0] = -2 * q[1:]
                v = q[1:]
                cross = np.array(
                    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
                )
                transform[:3, 1:4] = 2 * (q[0] * np.eye(3) + cross)
                transform[3:, 4:] = np.eye(3)
                reported_gain = transform @ gain
            if flags & log_fields.LOG_INNOVATION:
                diagnostics[log_fields.INNOVATION] = np.nan
                diagnostics[log_fields.INNOVATION.start : log_fields.INNOVATION.start + width] = (
                    residual
                )
            if flags & log_fields.LOG_INNOVATION_COV:
                block = np.full((3, 3), np.nan)
                block[:width, :width] = innovation
                diagnostics[log_fields.INNOVATION_COV] = block.ravel()
            if flags & log_fields.LOG_NIS:
                diagnostics[log_fields.NIS] = nis
            if flags & log_fields.LOG_RESIDUAL:
                diagnostics[log_fields.RESIDUAL] = np.nan
                diagnostics[log_fields.RESIDUAL.start : log_fields.RESIDUAL.start + width] = (
                    residual - h @ delta
                )
            if flags & log_fields.LOG_GAIN:
                block = np.full((6, 3), np.nan)
                block[:, :width] = reported_gain
                diagnostics[log_fields.GAIN] = block.ravel()
            mask_discarded(diagnostics, flags, keep)
        a = np.eye(p.shape[0]) - gain @ h
        # Avoid amplifying cancellation in A P A.T when R is smaller than
        # sqrt(eps) times the projected variance scale (half the digits lost).
        cols = 4 if full else 3
        if kind == SENSOR_COARSE_SUN_SENSOR and r[0, 0] < (
            np.sqrt(np.finfo(np.float64).eps) * np.sum(h * h) * np.max(np.diag(p)[:cols])
        ):
            al = a @ _direction_factor(p)
            p = al @ al.T + gain @ r @ gain.T
        else:
            p = a @ p @ a.T + gain @ r @ gain.T
        if full:
            q = normalize_quaternion(q + delta[:4])
            w = w + delta[4:]
            reset = np.eye(7)
            reset[:4, :4] -= np.outer(q, q)
        else:
            q = normalize_quaternion(
                multiply(rotation_vector_to_quaternion(delta[:3]), q)
            )
            w = w + delta[3:]
            d = delta[:3]
            reset = np.eye(6)
            reset[:3, :3] += 0.5 * np.array(
                [[0.0, -d[2], d[1]], [d[2], 0.0, -d[0]], [-d[1], d[0], 0.0]]
            )
        p = reset @ p @ reset.T
        p = 0.5 * (p + p.T)
    return q, w, p


@njit(cache=True, nogil=True)
def update_one(
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    readings: np.ndarray,
    config: tuple[np.ndarray, ...],
    references: np.ndarray | None,
    full: bool,
    index: int,
    flags: int = 0,
    diagnostics: np.ndarray | None = None,
    skipped: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply direction sensor ``index`` alone (if enabled, finite and a direction sensor).

    The MEKF and EKF call this from their single sensor loop, so magnetometer,
    Sun and Earth updates interleave with gyro and tracker updates in
    sensor-list order, as on C++ and Rust.
    """
    enabled = np.zeros_like(config[8])
    enabled[index] = config[8][index]
    single = (
        config[0], config[1], config[2], config[3], config[4], config[5],
        config[6], config[7], enabled, config[9], config[10], config[11],
    )
    return update(q, w, p, readings, single, references, full, flags, diagnostics, skipped)
