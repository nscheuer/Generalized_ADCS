"""Shared magnetic and optical attitude corrections for EKF and MEKF."""

import numpy as np
from numba import njit
from ...sensors.kernels import (
    vector_measurement,
    scalar_sun_measurement,
    fine_direction_measurement,
    fine_direction_available,
    sun_pair_scalar_measurement,
)
from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    mounting_dcm,
    rotate_inertial_to_sensor,
    sun_in_body,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    multiply,
    normalize_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.interpolation import (
    rotation_vector_to_quaternion,
)

from .censored_measurement import censored_measurement_update, non_detection_moments


@njit(cache=True)
def is_scalar_sun(kind):
    """Coarse Sun sensor (3) or coarse Sun sensor pair (8): one scalar reading."""
    return kind == 3 or kind == 8


@njit(cache=True)
def sun_pair_slope(q, i, config, references):
    """Left attitude-error derivative with the gain fixed at the prior.

    Differencing the piecewise reading across the hemisphere boundary would
    mix the gains. Select the side from the projection before adding bias.
    """
    sun = references[1]
    norm = np.sqrt(np.dot(sun, sun))
    if norm == 0.0:
        return np.zeros(3)
    body = sun_in_body(sun, q)
    axis = mounting_dcm(config[1][i], config[2][i]).T @ config[5][i]
    projection = np.dot(axis, body) / norm
    gain = config[7][i, 1] if projection > 0.0 else config[7][i, 0]
    return gain * np.cross(body / norm, axis)


@njit(cache=True)
def scalar_sun_prediction(q, i, config, references, bias):
    """Predicted reading of scalar Sun sensor ``i`` with the given bias.

    A coarse Sun sensor is clipped to ``[0, saturation]``; a pair is the signed
    cosine with the lit hemisphere's gain and is never clipped.
    """
    ori, mis, normal, scalars = config[1], config[2], config[5], config[7]
    if config[0][i] == 8:
        return sun_pair_scalar_measurement(
            references[1], q, ori[i], mis[i], normal[i], scalars[i, 1],
            scalars[i, 0], bias, scalars[i, 2], True, False,
        )
    return scalar_sun_measurement(
        references[1], q, ori[i], mis[i], normal[i], scalars[i, 1], bias,
        scalars[i, 2], scalars[i, 0], True, False,
    )


@njit(cache=True)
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
    if kind == 1:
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
    if is_scalar_sun(kind):
        return np.array([scalar_sun_prediction(q, i, config, references, bias[i, 0])])
    direction = references[1] if kind == 4 else references[2]
    if not fine_direction_available(direction, q, ori[i], mis[i], fov[i], True, True):
        return np.full(2, np.nan)
    return fine_direction_measurement(
        direction, q, ori[i], mis[i], bias[i, :2], chol[i, :2, :2], True, False
    )


@njit(cache=True)
def coarse_sun_latent(q, i, config, references):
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
    return config[7][i, 1] * cosine + config[3][i, 0]


@njit(cache=True)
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


@njit(cache=True)
def latent_measurement(q, i, config, references):
    """``measurement`` with the coarse Sun sensor left unclipped."""
    if config[0][i] == 3:
        return np.array([coarse_sun_latent(q, i, config, references)])
    return measurement(q, i, config, references)


@njit(cache=True)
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


@njit(cache=True)
def non_detection_valid(i, config, references, sun_lit):
    """Whether a missing reading from sensor ``i`` can only mean "target out of view".

    True for an enabled fine Sun or fine Earth sensor with a finite, non-zero
    target reference and both half-angles in (0, 90) degrees. The Sun sensor
    also needs ``sun_lit``: the caller states that the Sun is not eclipsed,
    the condition under which the Sun sensors are sampled. The Earth sensor
    has no such condition: it is silent only when the Earth is out of view.
    """
    kind = config[0][i]
    if (kind != 4 and kind != 5) or not config[8][i]:
        return False
    if kind == 4 and not sun_lit:
        return False
    direction = references[1] if kind == 4 else references[2]
    if not np.all(np.isfinite(direction)) or not np.dot(direction, direction) > 0.0:
        return False
    for axis in range(2):
        if not (config[6][i, axis] > 0.0 and config[6][i, axis] < 0.5 * np.pi):
            return False
    return True


@njit(cache=True)
def non_detection_sigma_terms(q_pts, w_m, w_c, i, config, references, sun_lit):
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


@njit(cache=True)
def ungated_measurement(q, i, config, references):
    """Like ``measurement``, but fine Sun/Earth angles carry no field-of-view test.

    The sequential UKF and SRUKF use this for sigma points: a sigma point is a
    hypothesis about the attitude, not a statement that the sensor saw the
    target. They gate on the reading instead.
    """
    kind = config[0][i]
    if kind == 4 or kind == 5:
        direction = references[1] if kind == 4 else references[2]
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


@njit(cache=True)
def ungated_latent_measurement(q, i, config, references):
    """``ungated_measurement`` with the coarse Sun sensor left unclipped.

    The sequential UKF and SRUKF use this for sigma points: fine Sun/Earth
    angles carry no field-of-view test, and the coarse Sun sensor is left
    before its cosine cut-off and output clip (see ``coarse_sun_censoring``).
    """
    if config[0][i] == 3:
        return np.array([coarse_sun_latent(q, i, config, references)])
    return ungated_measurement(q, i, config, references)


@njit(cache=True)
def update(q, w, p, readings, config, references, full, flags=0, diagnostics=None):
    for i in range(config[0].size):
        kind = config[0][i]
        if not config[8][i] or kind not in (1, 3, 4, 5, 8):
            continue
        width = 3 if kind == 1 else (1 if is_scalar_sun(kind) else 2)
        observed = readings[config[9][i] : config[9][i] + width]
        if not np.all(np.isfinite(observed)):
            continue
        if references is None:
            raise ValueError(
                "magnetic and optical corrections require inertial references"
            )
        expected = latent_measurement(q, i, config, references)
        if not np.all(np.isfinite(expected)):
            continue
        h = np.zeros((width, p.shape[0]))
        if kind == 8:
            slope = sun_pair_slope(q, i, config, references)
            if full:
                # dtheta = 2 vec(dq * conj(q)) for a unit quaternion.
                h[0, :4] = 2.0 * multiply(np.array([0.0, slope[0], slope[1], slope[2]]), q)
            else:
                h[0, :3] = slope
        else:
            eps = 1e-7
            for j in range(4 if full else 3):
                if full:
                    qp, qm = q.copy(), q.copy()
                    qp[j] += eps
                    qm[j] -= eps
                    qp, qm = normalize_quaternion(qp), normalize_quaternion(qm)
                else:
                    d = np.zeros(3)
                    d[j] = eps
                    qp = multiply(rotation_vector_to_quaternion(d), q)
                    qm = multiply(rotation_vector_to_quaternion(-d), q)
                h[:, j] = (
                    latent_measurement(qp, i, config, references)
                    - latent_measurement(qm, i, config, references)
                ) / (2 * eps)
        if not np.all(np.isfinite(h)):
            continue
        r = config[4][i, :width, :width] @ config[4][i, :width, :width].T
        if kind == 8:
            # A pair reading is never clipped: plain noise variance.
            r[0, 0] = config[7][i, 2] ** 2
        if kind == 3:
            # A clipped reading is not a point on the cosine law: use the
            # moments of the clipped reading. Far from the limits this
            # returns (expected, 1, noise variance) and changes nothing.
            expected[0], slope, r[0, 0] = coarse_sun_censoring(
                expected[0], (h @ p @ h.T)[0, 0], observed[0], i, config
            )
            h *= slope
        residual = observed - expected
        if kind == 4 or kind == 5:
            residual = (residual + np.pi) % (2 * np.pi) - np.pi
        innovation = h @ p @ h.T + r
        if not np.all(np.isfinite(innovation)):
            print("WARNING: non-finite direction innovation matrix; skipping measurement")
            continue
        try:
            gain = np.linalg.solve(innovation, h @ p).T
        except Exception:
            print("WARNING: singular direction innovation matrix; skipping measurement")
            continue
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
            if flags & 16:
                diagnostics[:3] = np.nan
                diagnostics[:width] = residual
            if flags & 32:
                block = np.full((3, 3), np.nan)
                block[:width, :width] = innovation
                diagnostics[3:12] = block.ravel()
            if flags & 64:
                try:
                    diagnostics[12] = residual @ np.linalg.solve(innovation, residual)
                except Exception:
                    diagnostics[12] = np.nan
            if flags & 256:
                diagnostics[14:17] = np.nan
                diagnostics[14 : 14 + width] = residual - h @ delta
            if flags & 512:
                block = np.full((6, 3), np.nan)
                block[:, :width] = reported_gain
                diagnostics[17:35] = block.ravel()
        a = np.eye(p.shape[0]) - gain @ h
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


@njit(cache=True)
def update_one(q, w, p, readings, config, references, full, index, flags=0, diagnostics=None):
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
    return update(q, w, p, readings, single, references, full, flags, diagnostics)
