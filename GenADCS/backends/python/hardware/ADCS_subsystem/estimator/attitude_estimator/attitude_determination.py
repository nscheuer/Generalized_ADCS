"""Attitude determination from vector observations: QUEST, TRIAD and REQUEST.

QUEST and TRIAD resolve attitude from a single frame of vector observations.
They keep no state to propagate between measurements, so they are cheap
enough for compute-constrained operation such as safe mode. REQUEST
(:class:`AttitudeREQUEST`, estimator kind 11) is QUEST with a memory: it
accumulates the directions of successive ticks, turned with the gyroscope
rate. QUEST and TRIAD serve two roles:

* attached to an :class:`~GenADCS.backends.python.hardware.ADCS_subsystem.ADCSSubsystem`
  (or selected per ADCS state machine mode) they run inside the simulation
  loop as estimator kinds 9 and 10, resolving attitude at every sensor tick
  from the enabled magnetometer, coarse Sun, fine Sun and fine Earth
  readings; a mounted gyroscope feeds the rate estimate directly;
* used offline through :meth:`AttitudeQUEST.resolve` or
  :meth:`AttitudeTRIAD.resolve`, they warm-start a recursive filter such as
  ``AttitudeMEKF``.

In the loop every direction carries an angular standard deviation ``sigma``
taken from its sensor's noise model (see :func:`determination_observations`).
QUEST weights each direction by ``1 / sigma^2`` and records the Shuster-Oh
covariance ``P = [sum_i sigma_i^-2 (I - b_i b_i^T)]^-1`` of the body-frame
rotation-vector error, the error ``AttitudeMEKF`` uses
(``q_true = dq (x) q``). TRIAD takes the most precise direction as its
primary and records the Shuster-Oh TRIAD covariance. A tick without a
solution holds the attitude and records a NaN attitude covariance.

All numeric work stays in Numba kernels.

References
----------
G. Wahba, "A Least Squares Estimate of Satellite Attitude," SIAM Review
7(3), 1965, doi:10.1137/1007077.

H. D. Black, "A Passive System for Determining the Attitude of a Satellite,"
AIAA Journal 2(7), 1964, doi:10.2514/3.2555 (the TRIAD algorithm).

M. D. Shuster and S. D. Oh, "Three-Axis Attitude Determination from Vector
Observations," Journal of Guidance and Control 4(1), 1981, pp. 70-77,
doi:10.2514/3.19717 (QUEST, and the QUEST and TRIAD covariances).

I. Y. Bar-Itzhack, "REQUEST: A Recursive QUEST Algorithm for Sequential
Attitude Determination," Journal of Guidance, Control, and Dynamics 19(5),
1996, pp. 1034-1038, doi:10.2514/3.21742.
"""

import numpy as np
from GenADCS.backends.shared._runtime_spec import (
    SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR,
    SENSOR_FINE_SUN_SENSOR,
    SENSOR_GYROSCOPE,
    SENSOR_MAGNETOMETER,
    EST_QUEST,
)
from numba import njit
from numpy.typing import NDArray

from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    conjugate,
    multiply,
    normalize_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    dcm_to_quaternion,
    rotate_vector,
)

from ...sensors.sensor_config import SensorConfig
from .base import AttitudeEstimator

# Two directions count as parallel when the sine of the angle between them is
# below this, in either frame. The rotation about a common direction is then
# unobservable, and closer to it the eigenvector solve loses accuracy
# (1e-7 rad apart gave a 0.29 rad error on exact data). The sensor noise
# enters through the covariance, which grows as sigma / sin(angle).
PARALLEL_SINE = 1e-3
# Smallest angular standard deviation of one direction, in rad, so a
# noise-free sensor keeps a finite weight.
SIGMA_FLOOR = 1e-6
# A coarse Sun sensor counts as lit when its reading minus bias exceeds this
# many noise standard deviations (any positive signal when the noise is zero).
CSS_LIT_SIGMAS = 3.0
# Relative ridge on the coarse Sun least squares: with fewer than three lit,
# non-coplanar normals the Sun component along the unseen axes is set to zero
# (the minimum-norm solution) rather than left undefined.
CSS_RIDGE = 1e-8
# The fused Sun direction counts only when the lit sensors see at least this
# much of the unit Sun vector (beyond noise): with less, the unseen part is the
# larger one and the direction is unknown (for example one panel lit by noise).
CSS_MIN_SEEN = 0.7071067811865476


@njit(cache=True, nogil=True)
def _inverse3(a):
    """Inverse of a 3x3 matrix by its adjugate, and whether it exists.

    Written out (rather than ``np.linalg.inv``) so all three backends evaluate
    the same expression.
    """
    adj = np.empty((3, 3))
    adj[0, 0] = a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1]
    adj[0, 1] = a[0, 2] * a[2, 1] - a[0, 1] * a[2, 2]
    adj[0, 2] = a[0, 1] * a[1, 2] - a[0, 2] * a[1, 1]
    adj[1, 0] = a[1, 2] * a[2, 0] - a[1, 0] * a[2, 2]
    adj[1, 1] = a[0, 0] * a[2, 2] - a[0, 2] * a[2, 0]
    adj[1, 2] = a[0, 2] * a[1, 0] - a[0, 0] * a[1, 2]
    adj[2, 0] = a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0]
    adj[2, 1] = a[0, 1] * a[2, 0] - a[0, 0] * a[2, 1]
    adj[2, 2] = a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
    det = a[0, 0] * adj[0, 0] + a[0, 1] * adj[1, 0] + a[0, 2] * adj[2, 0]
    if not np.isfinite(det) or det == 0.0:
        return np.zeros((3, 3)), False
    return adj / det, True


@njit(cache=True, nogil=True)
def _sine(a, b):
    """``|a x b| / (|a| |b|)``: the sine of the angle between two directions."""
    c = np.cross(a, b)
    return np.sqrt(np.dot(c, c) / (np.dot(a, a) * np.dot(b, b)))


@njit(cache=True, nogil=True)
def _spans(b1, b2, r1, r2):
    """Whether two pairs fix a frame: non-parallel in both frames."""
    return _sine(b1, b2) >= PARALLEL_SINE and _sine(r1, r2) >= PARALLEL_SINE

@njit(cache=True, nogil=True)
def _davenport_quaternion(B, z):
    """Attitude quaternion of the profile matrix ``B = sum w_i b_i r_i^T``.

    ``z = sum w_i b_i x r_i`` is the antisymmetric part of ``B``. Returns the
    unit eigenvector of the largest eigenvalue of Davenport's 4x4 matrix
    (Jacobi eigenvalue algorithm), as the scalar-first quaternion ``q`` with
    ``body = quaternion_to_dcm(q) @ reference``; see :func:`quest`.
    """
    S = B + B.T
    sigma = np.trace(B)
    A = np.empty((4, 4))
    A[0, 0] = sigma
    A[0, 1:] = z
    A[1:, 0] = z
    A[1:, 1:] = S - sigma * np.eye(3)
    V = np.eye(4)
    for _ in range(100):
        off = 0.0
        scale = 0.0
        for p in range(4):
            for q in range(4):
                scale = max(scale, abs(A[p, q]))
            for q in range(p + 1, 4):
                off = max(off, abs(A[p, q]))
        if off <= 1e-15 * max(1.0, scale):
            break
        # Largest off-diagonal entry first; the ascending scan makes the
        # choice deterministic under ties.
        i, j = 0, 1
        best = abs(A[0, 1])
        for p in range(4):
            for q in range(p + 1, 4):
                if abs(A[p, q]) > best:
                    best = abs(A[p, q])
                    i, j = p, q
        if A[i, i] == A[j, j]:
            theta = np.pi / 4 if A[i, j] > 0 else -np.pi / 4
        else:
            theta = 0.5 * np.arctan2(2.0 * A[i, j], A[i, i] - A[j, j])
        c = np.cos(theta)
        s = np.sin(theta)
        a_ii, a_jj, a_ij = A[i, i], A[j, j], A[i, j]
        new_ii = c * c * a_ii + s * s * a_jj + 2.0 * c * s * a_ij
        new_jj = s * s * a_ii + c * c * a_jj - 2.0 * c * s * a_ij
        for k in range(4):
            if k != i and k != j:
                a_ki, a_kj = A[k, i], A[k, j]
                A[i, k] = A[k, i] = c * a_ki + s * a_kj
                A[j, k] = A[k, j] = -s * a_ki + c * a_kj
        A[i, i] = new_ii
        A[j, j] = new_jj
        A[i, j] = 0.0
        A[j, i] = 0.0
        for k in range(4):
            v_ki, v_kj = V[k, i], V[k, j]
            V[k, i] = c * v_ki + s * v_kj
            V[k, j] = -s * v_ki + c * v_kj
    best = 0
    for k in range(1, 4):
        if A[k, k] > A[best, best]:
            best = k
    v = np.ascontiguousarray(V[:, best])
    norm = np.sqrt(np.dot(v, v))
    if norm == 0.0 or not np.all(np.isfinite(v)):
        raise ValueError("quest found no attitude; observations are degenerate")
    # The Davenport eigenvector is Shuster's attitude quaternion in the
    # (scalar, vector) frame that ``quaternion_to_dcm`` conjugates, so return
    # the conjugate to match ``body = quaternion_to_dcm(q) @ reference``.
    return np.array(
        [v[0] / norm, -v[1] / norm, -v[2] / norm, -v[3] / norm]
    )


@njit(cache=True, nogil=True)
def quest(bodies, references, weights):
    """QUEST (Shuster-Oh 1981): the maximum-likelihood attitude from vector pairs.

    ``bodies`` and ``references`` hold (n, 3) direction measurements in the
    body frame and the reference frame, ``weights`` holds (n,) positive
    weights that enter the weighted Wahba loss
    ``sum w_i |b_i - A(q) r_i|^2`` directly (the loss, and thus the attitude,
    is invariant to a common scale). Returns the scalar-first Hamilton
    quaternion ``q`` with ``body = quaternion_to_dcm(q) @ reference``.

    The attitude is the unit eigenvector of the largest eigenvalue of the
    4x4 Davenport matrix ``K = [[sigma, z^T], [z, S - sigma I]]`` with
    ``B = sum w_i b_i r_i^T``, ``S = B + B^T``, ``z = sum w_i b_i x r_i``
    and ``sigma = tr B``. The eigenvector is computed with the Jacobi
    eigenvalue algorithm, which stays accurate at 180 degrees from the
    reference and for extreme weight ratios, where the classical
    quartic-Newton root with closed-form eigenvector loses precision.
    Directions are normalized per pair, so the input need not be unit
    length. Raises ``ValueError`` when no two pairs are non-parallel in both
    frames (sine of their angle at least ``PARALLEL_SINE``), where the
    rotation about their common direction is unobservable.
    """
    n = bodies.shape[0]
    B = np.zeros((3, 3))
    z = np.zeros(3)
    total = 0.0
    for i in range(n):
        b = bodies[i]
        r = references[i]
        b = b / np.sqrt(np.dot(b, b))
        r = r / np.sqrt(np.dot(r, r))
        w = weights[i]
        B += w * np.outer(b, r)
        z += w * np.cross(b, r)
        total += w
    if total <= 0.0:
        raise ValueError("quest weights must sum to a positive value")
    # Some pair must span a frame: not parallel in either frame (see
    # ``PARALLEL_SINE``); a common direction leaves the roll about it
    # unobservable.
    spans = False
    for i in range(n):
        for j in range(i + 1, n):
            if _spans(bodies[i], bodies[j], references[i], references[j]):
                spans = True
    if not spans:
        raise ValueError("quest found no attitude; observations are degenerate")
    return _davenport_quaternion(B, z)


@njit(cache=True, nogil=True)
def triad(b1, b2, r1, r2):
    """TRIAD (Black 1964): the rotation matrix ``A`` with ``b = A r``.

    Builds orthonormal frames from the two direction pairs — first direction,
    then the normalized cross product, then their cross product — and maps one
    onto the other. ``b1`` and ``r1`` are reproduced exactly; the second pair
    is matched only when it is consistent with a single rotation.

    Raises ``ValueError`` when either pair of directions is parallel to within
    ``PARALLEL_SINE``, where the frame is undefined.
    """
    b1 = b1 / np.sqrt(np.dot(b1, b1))
    r1 = r1 / np.sqrt(np.dot(r1, r1))
    b_cross = np.cross(b1, b2)
    r_cross = np.cross(r1, r2)
    b_norm = np.sqrt(np.dot(b_cross, b_cross))
    r_norm = np.sqrt(np.dot(r_cross, r_cross))
    if _sine(b1, b2) < PARALLEL_SINE or _sine(r1, r2) < PARALLEL_SINE:
        raise ValueError("triad needs two non-parallel directions in each frame")
    b_second = b_cross / b_norm
    r_second = r_cross / r_norm
    body_frame = np.column_stack(
        (b1, b_second, np.cross(b1, b_second))
    )
    reference_frame = np.column_stack(
        (r1, r_second, np.cross(r1, r_second))
    )
    return body_frame @ reference_frame.T


@njit(cache=True, nogil=True)
def _sensor_weight(weights, i):
    """Weight of sensor ``i`` (1.0 when ``weights`` does not cover it)."""
    if i < weights.size:
        return weights[i]
    return 1.0


@njit(cache=True, nogil=True)
def _angular_sigma(vector, covariance):
    """Per-axis angular standard deviation of the direction of ``vector``.

    ``sqrt(0.5 tr(T C T)) / |v|`` with ``T = I - u u^T``, ``u = v / |v|``:
    the noise of ``v`` perpendicular to it, averaged over the two
    perpendicular axes. Rotation invariant, so ``vector`` and ``covariance``
    may be in any one frame.
    """
    length2 = np.dot(vector, vector)
    unit = vector / np.sqrt(length2)
    tangent = np.eye(3) - np.outer(unit, unit)
    variance = 0.5 * np.trace(tangent @ covariance @ tangent) / length2
    return np.sqrt(max(variance, 0.0))


@njit(cache=True, nogil=True)
def _css_solve(
    axes: NDArray[np.float64],
    cosines: NDArray[np.float64],
    infos: NDArray[np.float64],
    gates: NDArray[np.float64],
    use: NDArray[np.bool_],
    count: int,
) -> tuple[bool, NDArray[np.float64], NDArray[np.float64], float, NDArray[np.float64]]:
    """Ridge least-squares Sun direction over the rows marked in ``use``.

    Returns ``(found, sun, unit direction, angular sigma, clean noise covariance)``; see
    :func:`coarse_sun_direction`.
    """
    information = np.zeros((3, 3))
    right = np.zeros(3)
    gate = 0.0
    for k in range(count):
        if use[k]:
            information += infos[k] * np.outer(axes[k], axes[k])
            right += infos[k] * cosines[k] * axes[k]
            gate = max(gate, gates[k])
    ridge = CSS_RIDGE * np.trace(information)
    if not np.isfinite(ridge) or ridge <= 0.0:
        return False, np.zeros(3), np.zeros(3), 0.0, np.zeros((3, 3))
    # Solve for the direction and the noise response to each independent
    # face together. Forming M N M loses precision for a tilted rank-one N.
    system: np.ndarray[tuple[int, int], np.dtype[np.float64]] = information + ridge * np.eye(3)
    rhs: np.ndarray[tuple[int, int], np.dtype[np.float64]] = np.zeros((3, 4 + count))
    rhs[:, 0] = right
    rhs[:, 1:4] = ridge * np.eye(3)
    for k in range(count):
        if use[k]:
            rhs[:, 4 + k] = np.sqrt(infos[k]) * axes[k]
    solved = np.linalg.solve(system, rhs)
    sun = solved[:, 0].copy()
    length = np.sqrt(np.dot(sun, sun))
    if not np.isfinite(length) or length <= 0.0:
        return False, np.zeros(3), np.zeros(3), 0.0, np.zeros((3, 3))
    response = np.ascontiguousarray(solved[:, 4:])
    noise_covariance = response @ response.T
    unit = sun / length
    length_variance = float(unit @ noise_covariance @ unit)
    length_sigma = np.sqrt(max(length_variance, 0.0))
    shortfall = max(0.0, 1.0 - length - CSS_LIT_SIGMAS * length_sigma)
    if 1.0 - shortfall < CSS_MIN_SEEN:
        # Most of the Sun vector is unseen: no usable direction.
        return False, np.zeros(3), np.zeros(3), 0.0, np.zeros((3, 3))
    unseen = gate * gate + shortfall * (2.0 - shortfall)
    covariance = noise_covariance + unseen * solved[:, 1:4]
    sigma = max(_angular_sigma(sun, covariance), SIGMA_FLOOR)
    return True, sun, unit, sigma, noise_covariance


@njit(cache=True, nogil=True)
def _css_check_bounds(
    axes: NDArray[np.float64],
    use: NDArray[np.bool_],
    bounds: NDArray[np.float64],
    sun: NDArray[np.float64],
    unit: NDArray[np.float64],
    sigma: float,
    noise: NDArray[np.float64],
) -> tuple[bool, NDArray[np.float64], float]:
    """Use the unit sphere to recover a missing sign only if the rails resolve it.

    The clipped faces carry no equality weight. Propagate clean face
    noise through the selected branch of the unit sphere.
    """
    first = -1
    perpendicular = np.zeros(3)
    span = 0.0
    for i in range(use.size):
        if use[i]:
            if first < 0:
                first = i
            else:
                cross = np.cross(axes[first], axes[i])
                length = np.linalg.norm(cross)
                if length > span:
                    span = length
                    perpendicular = cross / length
    # With a full span the clean fit already selects the direction. A
    # single independent axis leaves a circle, except at normal incidence.
    planar = span >= PARALLEL_SINE
    for i in range(use.size):
        if use[i] and abs(np.dot(axes[i], perpendicular)) > PARALLEL_SINE:
            planar = False
    if planar:
        in_plane = sun - np.dot(sun, perpendicular) * perpendicular
        missing2 = 1.0 - np.dot(in_plane, in_plane)
        # Enclose the clean three-sigma ellipse in a disk. At the rim
        # the two signs meet and the sphere derivative is singular.
        planar_trace = max(0.0, np.trace(noise) - perpendicular @ noise @ perpendicular)
        radius = CSS_LIT_SIGMAS * np.sqrt(planar_trace)
        outer = np.sqrt(np.dot(in_plane, in_plane)) + radius
        if outer >= 1.0 or missing2 <= CSS_LIT_SIGMAS * CSS_RIDGE:
            return False, np.zeros(3), 0.0
        h = np.sqrt(missing2)
        plus = in_plane + h * perpendicular
        minus = in_plane - h * perpendicular
        # Height drops fastest as the radius increases. Its change at
        # the outer edge bounds |dh| over the disk. A unit face normal
        # sees at most the total displacement in its cosine reading.
        margin = np.hypot(radius, h - np.sqrt(1.0 - outer * outer))
        plus_slack = np.inf
        minus_slack = np.inf
        for i in range(use.size):
            if bounds[i] > 0.0:
                plus_slack = min(plus_slack, np.dot(axes[i], plus) - bounds[i])
                minus_slack = min(minus_slack, np.dot(axes[i], minus) - bounds[i])
        if plus_slack >= 0.0 and minus_slack < -margin:
            direction = plus
        elif minus_slack >= 0.0 and plus_slack < -margin:
            direction = minus
        else:
            return False, np.zeros(3), 0.0
        # For h = +/-sqrt(1 - p.p), dh = -p.dp/h.
        trace = planar_trace + (in_plane @ noise @ in_plane) / missing2
        angular = np.sqrt(0.5 * max(0.0, trace))
        return True, direction, max(SIGMA_FLOOR, angular)
    elif span < PARALLEL_SINE and np.dot(sun, sun) < 1.0 - CSS_LIT_SIGMAS * CSS_RIDGE:
        return False, np.zeros(3), 0.0
    for i in range(use.size):
        if bounds[i] > 0.0 and np.dot(axes[i], unit) < bounds[i]:
            return False, np.zeros(3), 0.0
    return True, unit, sigma


@njit(cache=True, nogil=True)
def coarse_sun_direction(
    readings: NDArray[np.float64], config: SensorConfig, weights: NDArray[np.float64]
) -> tuple[bool, NDArray[np.float64], float]:
    """One body-frame Sun direction from all lit coarse Sun sensors.

    Each unsaturated lit sensor ``i`` (finite reading whose value minus bias exceeds
    ``CSS_LIT_SIGMAS`` noise standard deviations, or is positive when the
    noise is zero) gives one row of the cosine model ``a_i . s = c_i`` with
    ``a_i`` its unit normal in the body frame, ``c_i = (y_i - bias_i) /
    (k_i |n_i|)`` and standard deviation ``sigma_i = noise_i / (k_i |n_i|)``.
    Weighted least squares with information ``N = sum w_i a_i a_i^T /
    sigma_i^2`` (``w_i`` the sensor's weight) and a ridge ``d = CSS_RIDGE tr
    N`` gives ``s = M sum w_i c_i a_i / sigma_i^2`` with ``M = (N + d I)^-1``.
    Its covariance is ``M N M`` from the noise, plus ``v d M`` along the axes
    no lit normal sees (``d M`` projects onto them), where ``v`` is the
    variance of the unseen Sun component: the squared lit gate, plus the
    shortfall of ``|s|`` below one beyond ``CSS_LIT_SIGMAS`` noise
    deviations (the Sun is a unit vector, so a short ``s`` means a Sun
    component the lit panels cannot see). When the seen part is below
    ``CSS_MIN_SEEN`` there is no direction.

    A sensor whose normal points away from that solution cannot be lit (its
    reading is noise above the gate), so such sensors are dropped and the
    least squares solved once more.

    Upper-rail readings give lower bounds after allowing three noise
    standard deviations on each clipped face. For a planar fit a sign
    must satisfy all bounds and the opposite sign must remain excluded
    even allowing three standard deviations of clean measurement noise.
    Withhold a contradictory or ambiguous Sun vector without dropping
    observations from other sensors.

    Returns ``(found, unit direction, angular sigma)``.
    """
    (
        code,
        ori,
        mis,
        bias,
        _chol,
        normal,
        _fov,
        scalars,
        enabled,
        offsets,
        _counts,
        _starts,
    ) = config
    n = code.size
    axes = np.zeros((n, 3))
    cosines = np.zeros(n)
    infos = np.zeros(n)
    gates = np.zeros(n)
    bounds = np.zeros(n)
    clean = np.zeros(n, dtype=np.bool_)
    clipped = False
    count = 0
    for i in range(n):
        if not enabled[i] or code[i] != SENSOR_COARSE_SUN_SENSOR:
            continue
        sensitivity = scalars[i, 1]
        noise = scalars[i, 2]
        value = readings[offsets[i]]
        if not np.isfinite(value) or sensitivity <= 0.0:
            continue
        back = conjugate(normalize_quaternion(multiply(mis[i], ori[i])))
        panel = rotate_vector(back, normal[i])
        panel_norm = np.sqrt(np.dot(panel, panel))
        if panel_norm <= 0.0:
            continue
        signal = value - bias[i, 0]
        if not signal > CSS_LIT_SIGMAS * noise:
            continue
        scale = sensitivity * panel_norm
        sigma = max(noise / scale, SIGMA_FLOOR)
        axes[count] = panel / panel_norm
        ceiling = scalars[i, 0]
        if ceiling > 0.0 and value >= ceiling:
            bounds[count] = (ceiling - bias[i, 0] - CSS_LIT_SIGMAS * noise) / scale
            clipped = True
        else:
            clean[count] = True
        cosines[count] = min(signal / scale, 1.0)
        infos[count] = _sensor_weight(weights, i) / (sigma * sigma)
        gates[count] = CSS_LIT_SIGMAS * noise / scale
        count += 1
    if count == 0:
        return False, np.zeros(3), 0.0
    use = clean[:count]
    found, sun, unit, sigma, noise_covariance = _css_solve(axes, cosines, infos, gates, use, count)
    if not found:
        return False, np.zeros(3), 0.0
    dropped = False
    for k in range(count):
        if use[k] and np.dot(axes[k], sun) <= 0.0:
            use[k] = False
            dropped = True
    if dropped:
        found, sun, unit, sigma, noise_covariance = _css_solve(
            axes, cosines, infos, gates, use, count
        )
        if not found:
            return False, np.zeros(3), 0.0
    if clipped:
        return _css_check_bounds(axes, use, bounds, sun, unit, sigma, noise_covariance)
    return True, unit, sigma


@njit(cache=True, nogil=True)
def determination_gyro(readings: np.ndarray, config: SensorConfig) -> int:
    """Last complete gyro. Detect clipping in sensor axes before removing bias."""
    for i in range(config.code.size - 1, -1, -1):
        if config.code[i] != SENSOR_GYROSCOPE or not config.enabled[i]:
            continue
        off = config.offsets[i]
        limit = config.scalars[i, 0]
        for k in range(3):
            value = readings[off + k]
            if not np.isfinite(value - config.bias[i, k]) or (limit > 0 and abs(value) >= limit):
                break
        else:
            return i
    return -1


@njit(cache=True, nogil=True)
def determination_rate(readings: np.ndarray, config: SensorConfig) -> tuple[bool, np.ndarray]:
    """Body rate from the last usable gyro, even before attitude acquisition."""
    i = determination_gyro(readings, config)
    if i < 0:
        return False, np.zeros(3)
    off = config.offsets[i]
    value = readings[off : off + 3] - config.bias[i, :3]
    mount = multiply(config.misalignment[i], config.orientation[i])
    back = conjugate(normalize_quaternion(mount))
    return True, rotate_vector(back, value)


@njit(cache=True, nogil=True)
def determination_observations(
    readings: np.ndarray, config: SensorConfig, references: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, bool, np.ndarray]:
    """Body directions, reference directions and angular sigmas of one tick.

    * each magnetometer gives its field direction, with sigma
      ``sqrt(0.5 tr(T C T)) / |m|`` from its noise covariance ``C``; a
      reading with any axis at or beyond the sensor's saturation limit is
      skipped, since a clipped reading is not parallel to the field;
    * each fine Sun or fine Earth sensor gives ``unit([tan a0, tan a1, 1])``
      of its two angles, with the angle noise mapped through that function;
    * the lit coarse Sun sensors give one fused direction
      (:func:`coarse_sun_direction`).

    ``weights`` holds one weight per sensor in the ADCS sensor list (entries
    beyond it count as 1.0); a weight multiplies that sensor's information,
    so each sigma is divided by the square root of its weight. Sigmas are at
    least ``SIGMA_FLOOR``. Also returns the body rate of the last enabled
    gyroscope with a complete, unsaturated reading.
    """
    (
        code,
        ori,
        mis,
        bias,
        chol,
        _normal,
        _fov,
        scalars,
        enabled,
        offsets,
        _counts,
        _starts,
    ) = config
    n = code.size
    bodies = np.zeros((n + 1, 3))
    refs = np.zeros((n + 1, 3))
    sigmas = np.zeros(n + 1)
    count = 0
    has_rate, rate = determination_rate(readings, config)
    for i in range(n):
        if not enabled[i]:
            continue
        kind_i = code[i]
        # Rotate only sensors used here. GNSS has no mounting quaternion.
        if kind_i not in (
            SENSOR_MAGNETOMETER,
            SENSOR_FINE_SUN_SENSOR,
            SENSOR_FINE_EARTH_SENSOR,
        ):
            continue
        back = conjugate(normalize_quaternion(multiply(mis[i], ori[i])))
        if kind_i == SENSOR_MAGNETOMETER:
            raw = readings[offsets[i] : offsets[i] + 3]
            # A clipped axis is no longer parallel to the field; like the
            # gyro, test the raw reading before removing the bias.
            limit = scalars[i, 0]
            if limit > 0 and np.max(np.abs(raw)) >= limit:
                continue
            value = raw - bias[i, :3]
            if not np.all(np.isfinite(value)):
                continue
            length = np.sqrt(np.dot(value, value))
            reference = references[0]
            ref_length = np.sqrt(np.dot(reference, reference))
            if length <= 0.0 or not ref_length > 0.0:
                continue
            factor = np.ascontiguousarray(chol[i, :3, :3])
            sigma = max(_angular_sigma(value, factor @ factor.T), SIGMA_FLOOR)
            bodies[count] = rotate_vector(back, value / length)
            refs[count] = reference / ref_length
            sigmas[count] = sigma / np.sqrt(_sensor_weight(weights, i))
            count += 1
        else:
            angles = readings[offsets[i] : offsets[i] + 2] - bias[i, :2]
            if not np.all(np.isfinite(angles)):
                continue
            if abs(angles[0]) >= 0.5 * np.pi or abs(angles[1]) >= 0.5 * np.pi:
                continue
            reference = (  # pyright: ignore[reportUnknownVariableType] -- untyped kernel inputs
                references[1] if kind_i == SENSOR_FINE_SUN_SENSOR else references[2]
            )
            ref_length = np.sqrt(np.dot(reference, reference))
            if not ref_length > 0.0:
                continue
            tangents = np.array([np.tan(angles[0]), np.tan(angles[1]), 1.0])
            length = np.sqrt(np.dot(tangents, tangents))
            direction = tangents / length
            # d direction / d angles = (I - d d^T) diag(sec^2 a0, sec^2 a1) / |u|
            slope = np.zeros((3, 2))
            slope[0, 0] = 1.0 / np.cos(angles[0]) ** 2
            slope[1, 1] = 1.0 / np.cos(angles[1]) ** 2
            jacobian = (np.eye(3) - np.outer(direction, direction)) @ slope / length
            factor = np.ascontiguousarray(chol[i, :2, :2])
            spread = jacobian @ (factor @ factor.T) @ np.ascontiguousarray(jacobian.T)
            sigma = max(np.sqrt(max(0.5 * np.trace(spread), 0.0)), SIGMA_FLOOR)
            bodies[count] = rotate_vector(back, direction)
            refs[count] = reference / ref_length
            sigmas[count] = sigma / np.sqrt(_sensor_weight(weights, i))
            count += 1
    reference = references[1]
    ref_length = np.sqrt(np.dot(reference, reference))
    if ref_length > 0.0:
        found, sun, sigma = coarse_sun_direction(readings, config, weights)
        if found:
            bodies[count] = sun
            refs[count] = reference / ref_length
            sigmas[count] = sigma
            count += 1
    return bodies, refs, sigmas, count, has_rate, rate


@njit(cache=True, nogil=True)
def wahba_covariance_kernel(bodies, sigmas, n):
    """``[sum_i sigma_i^-2 (I - b_i b_i^T)]^-1`` over the first ``n`` rows.

    Shuster and Oh's covariance of the optimal (QUEST) attitude, as the
    body-frame rotation-vector error; ``bodies`` rows are unit body-frame
    directions. Returns the symmetric covariance and whether the information
    matrix is invertible.
    """
    information = np.zeros((3, 3))
    for i in range(n):
        b = bodies[i]
        information += (np.eye(3) - np.outer(b, b)) / (sigmas[i] * sigmas[i])
    covariance, ok = _inverse3(information)
    return 0.5 * (covariance + covariance.T), ok


@njit(cache=True, nogil=True)
def triad_covariance_kernel(b1, b2, sigma1, sigma2):
    """Shuster and Oh's TRIAD covariance for unit body directions ``b1``, ``b2``.

    ``sigma1^2 I + |b1 x b2|^-2 [(sigma2^2 - sigma1^2) b1 b1^T
    + sigma1^2 (b1 . b2)(b1 b2^T + b2 b1^T)]``: the primary ``b1`` fixes the
    two axes perpendicular to it and ``b2`` the rotation about it.
    """
    cross = np.cross(b1, b2)
    s2 = np.dot(cross, cross)
    c = np.dot(b1, b2)
    v1 = sigma1 * sigma1
    v2 = sigma2 * sigma2
    covariance = v1 * np.eye(3) + (
        (v2 - v1) * np.outer(b1, b1) + v1 * c * (np.outer(b1, b2) + np.outer(b2, b1))
    ) / s2
    return 0.5 * (covariance + covariance.T)


@njit(cache=True, nogil=True)
def step_determination(kind, q, w, covariance, readings, config, references, weights):
    """Resolve attitude and its covariance from one tick of sensor readings.

    ``kind`` selects QUEST (``EST_QUEST``) or TRIAD (``EST_TRIAD``); ``weights`` holds one weight per
    sensor of the ADCS subsystem (see :func:`determination_observations`).
    A gyroscope reading sets the rate. The attitude needs two directions that
    are not parallel in either frame (sine of their angle at least
    ``PARALLEL_SINE``):

    * QUEST weights every direction by ``1 / sigma^2`` and writes the
      Shuster-Oh covariance ``[sum_i sigma_i^-2 (I - b_i b_i^T)]^-1`` of the
      body-frame error into the attitude block of ``covariance``;
    * TRIAD takes the most precise direction as its primary and the most
      precise direction that spans a frame with it as its secondary, and
      writes the Shuster-Oh TRIAD covariance.

    Without a solution the attitude is held and the attitude block is NaN, so
    covariance conditions cannot fire on it. The other blocks are untouched.
    Returns ``(q, w, covariance)``; ``covariance`` is updated in place.
    """
    bodies, refs, sigmas, n, has_rate, rate = determination_observations(
        readings, config, references, weights
    )
    if has_rate:
        w = rate
    covariance[0:3, 0:3] = np.nan
    spans = False
    for a in range(n - 1):
        for b in range(a + 1, n):
            if _spans(bodies[a], bodies[b], refs[a], refs[b]):
                spans = True
    if not spans:
        return q, w, covariance
    if kind == EST_QUEST:
        p_att, ok = wahba_covariance_kernel(bodies, sigmas, n)
        if not ok:
            return q, w, covariance
        smallest = sigmas[0]
        for k in range(1, n):
            smallest = min(smallest, sigmas[k])
        pair_weights = np.empty(n)
        for k in range(n):
            pair_weights[k] = (smallest / sigmas[k]) ** 2
        try:
            q_new = quest(bodies[:n], refs[:n], pair_weights)
        except Exception:  # noqa: BLE001 - Numba allows only Exception; keep the prior
            return q, w, covariance
    else:
        first = 0
        for k in range(1, n):
            if sigmas[k] < sigmas[first]:
                first = k
        second = -1
        for k in range(n):
            if k == first or not _spans(bodies[first], bodies[k], refs[first], refs[k]):
                continue
            if second < 0 or sigmas[k] < sigmas[second]:
                second = k
        if second < 0:
            return q, w, covariance
        try:
            q_new = dcm_to_quaternion(
                triad(bodies[first], bodies[second], refs[first], refs[second])
            )
        except Exception:  # noqa: BLE001 - Numba allows only Exception; keep the prior
            return q, w, covariance
        p_att = triad_covariance_kernel(
            bodies[first], bodies[second], sigmas[first], sigmas[second]
        )
    if not np.all(np.isfinite(q_new)) or not np.all(np.isfinite(p_att)):
        return q, w, covariance
    covariance[0:3, 0:3] = p_att
    return q_new, w, covariance


# ---------------------------------------------------------------------------
# REQUEST: recursive QUEST (Bar-Itzhack 1996)
# ---------------------------------------------------------------------------

# REQUEST memory: ``[m, n, B (9), F (9), U (9), G (9), N (9), X (9)]``, matrices
# row-major. ``F`` is the body-frame information, ``G`` the inertial-frame
# information of the same references (never turned by the gyro), ``N`` the
# noise covariance of the held rate, and ``X`` the cross covariance of
# the weighted attitude error with that rate error.
REQUEST_MEMORY_SIZE = 56
# A REQUEST attitude counts as resolved when ``tr(I^-1) n <= 1 /
# REQUEST_MIN_INFORMATION`` for both the body information ``I = F`` and the
# inertial information ``I = G`` (see :func:`_request_inverse`): noise
# alone scatters ``n`` measurements of one direction enough to give
# ``tr(I^-1) n`` of about 1/2, so the information on the weakest axis must be
# well above what noise produces.
REQUEST_MIN_INFORMATION = 25.0


@njit(cache=True, nogil=True)
def _body_turn(rotation):
    """Rotation matrix ``exp([rotation]x)`` by Rodrigues' formula."""
    angle2 = np.dot(rotation, rotation)
    k = np.zeros((3, 3))
    k[0, 1] = -rotation[2]
    k[0, 2] = rotation[1]
    k[1, 0] = rotation[2]
    k[1, 2] = -rotation[0]
    k[2, 0] = -rotation[1]
    k[2, 1] = rotation[0]
    if angle2 < 1e-16:
        return np.eye(3) + k + 0.5 * (k @ k)
    angle = np.sqrt(angle2)
    return np.eye(3) + (np.sin(angle) / angle) * k + ((1.0 - np.cos(angle)) / angle2) * (k @ k)


@njit(cache=True, nogil=True)
def _gyro_noise(readings: np.ndarray, config: SensorConfig) -> np.ndarray:
    """Body-frame noise covariance of the gyroscope that sets the rate.

    Use the same sensor as determination_rate, including the backup gyro.
    """
    i = determination_gyro(readings, config)
    if i < 0:
        return np.zeros((3, 3))
    mount = multiply(config.misalignment[i], config.orientation[i])
    back = conjugate(normalize_quaternion(mount))
    factor = np.zeros((3, 3))
    for k in range(3):
        factor[:, k] = rotate_vector(back, np.ascontiguousarray(config.chol[i, :3, k]))
    covariance = factor @ factor.T
    return covariance


@njit(cache=True, nogil=True)
def _request_inverse(information, weight, count):
    """Return the inverse and whether the geometry and precision suffice.

    Each unit-vector projector has trace two. Normalize by the total weight
    so a large weight cannot turn roundoff into a measured direction.
    The reciprocal inverse trace bounds the weakest eigenvalue from below.
    Allow eight machine epsilons per faded observation for roundoff.
    """
    inverse, ok = _inverse3(information / weight)
    if not ok or not (inverse[0, 0] > 0.0 and inverse[1, 1] > 0.0 and inverse[2, 2] > 0.0):
        return inverse, False
    scatter = (inverse[0, 0] + inverse[1, 1] + inverse[2, 2]) * count
    full_rank = scatter * (8.0 * np.finfo(np.float64).eps) < 1.0
    return inverse / weight, full_rank and scatter * REQUEST_MIN_INFORMATION <= weight


@njit(cache=True, nogil=True)
def step_request(q, w, covariance, memory, rho, dt, readings, config, references, weights):
    """One REQUEST tick: turn the memory, add this tick's directions, solve.

    ``memory`` is ``[m, n, B, F, U, G, N, X]`` (see ``REQUEST_MEMORY_SIZE``) and
    is updated in place; all zeros is an empty memory. ``w`` is the rate of the
    previous tick, which turns the memory over ``dt``, and ``N`` is the noise
    of that same rate: the interval is propagated with the rate and the noise
    of the tick that began it, never with the sample arriving at its end. A
    missing gyro reading keeps the previous rate and noise (zero before
    the first reading). ``X`` tracks the correlation with that same sample
    until a fresh reading replaces it, even across direction updates.

    Observability. The body vectors are only as good as the gyro that turned
    them, so they can look independent when the references are not: a gyro
    error rotates one copy of a fixed direction away from the other, and
    ``F = sum w (I - b b^T)`` gains a rank it does not have. The inertial
    references are never turned. For the true attitude ``A`` and consistent
    vectors ``b = A r``, ``F = A G A^T`` with ``G = sum w (I - r r^T)``, so
    ``G`` has the spectrum of ``F`` but no gyro in it: it is rank 3 exactly
    when the references span two independent directions. The attitude counts
    as resolved only when ``G`` (faded like ``F``) and ``F`` both pass the
    covariance test of :func:`_request_inverse`; in a consistent history
    the two spectra agree, so the extra test removes false solutions only.
    Returns
    ``(q, w, covariance)`` like :func:`step_determination`: the attitude
    block of ``covariance`` is ``F^-1 U F^-1`` or, without a solution, NaN
    with the attitude held; the other blocks are untouched.
    """
    bodies, refs, sigmas, n, has_rate, rate = determination_observations(
        readings, config, references, weights
    )
    profile = np.ascontiguousarray(memory[2:11]).reshape(3, 3)
    information = np.ascontiguousarray(memory[11:20]).reshape(3, 3)
    spread = np.ascontiguousarray(memory[20:29]).reshape(3, 3)
    inertial = np.ascontiguousarray(memory[29:38]).reshape(3, 3)
    rate_noise = np.ascontiguousarray(memory[38:47]).reshape(3, 3)
    cross = np.ascontiguousarray(memory[47:56]).reshape(3, 3)
    if memory[0] > 0.0 and dt > 0.0:
        # The profile maps inertial to body, so a body rate w turns it by -w * dt.
        turn = _body_turn(-w * dt)
        back = np.ascontiguousarray(turn.T)
        profile = turn @ profile
        information = turn @ information @ back
        # Weighted error propagates as turn @ error + gain @ gyro_error.
        # A held gyro sample is correlated with every earlier use of it.
        gain = (information @ turn) * dt
        moved = turn @ cross
        added = gain @ rate_noise
        mixed = moved @ gain.T
        spread = turn @ spread @ back + added @ gain.T + mixed + mixed.T
        cross = moved + added
    if has_rate:
        w = rate
        rate_noise = _gyro_noise(readings, config)
        cross = np.zeros((3, 3))
    if n > 0:
        added_weight = 0.0
        added_profile = np.zeros((3, 3))
        added_information = np.zeros((3, 3))
        added_inertial = np.zeros((3, 3))
        for k in range(n):
            weight = 1.0 / (sigmas[k] * sigmas[k])
            added_weight += weight
            added_profile += weight * np.outer(bodies[k], refs[k])
            added_information += weight * (np.eye(3) - np.outer(bodies[k], bodies[k]))
            added_inertial += weight * (np.eye(3) - np.outer(refs[k], refs[k]))
        faded = rho * memory[0]
        total = faded + added_weight
        profile = (faded * profile + added_profile) / total
        information = rho * information + added_information
        spread = rho * rho * spread + added_information
        cross = rho * cross
        inertial = rho * inertial + added_inertial
        memory[0] = total
        memory[1] = rho * memory[1] + n
    information = 0.5 * (information + information.T)
    spread = 0.5 * (spread + spread.T)
    memory[2:11] = profile.ravel()
    memory[11:20] = information.ravel()
    memory[20:29] = spread.ravel()
    inertial = 0.5 * (inertial + inertial.T)
    memory[29:38] = inertial.ravel()
    memory[38:47] = rate_noise.ravel()
    memory[47:56] = cross.ravel()
    covariance[0:3, 0:3] = np.nan
    if not memory[0] > 0.0:
        return q, w, covariance
    inverse, ok = _request_inverse(information, memory[0], memory[1])
    if not ok:
        return q, w, covariance
    _, ok = _request_inverse(inertial, memory[0], memory[1])
    if not ok:
        return q, w, covariance
    p_att = inverse @ spread @ inverse
    p_att = 0.5 * (p_att + p_att.T)
    z = np.array(
        [
            profile[1, 2] - profile[2, 1],
            profile[2, 0] - profile[0, 2],
            profile[0, 1] - profile[1, 0],
        ]
    )
    try:
        q_new = _davenport_quaternion(profile, z)
    except Exception:  # noqa: BLE001 - Numba allows only Exception; keep the prior
        return q, w, covariance
    if not np.all(np.isfinite(q_new)) or not np.all(np.isfinite(p_att)):
        return q, w, covariance
    covariance[0:3, 0:3] = p_att
    return q_new, w, covariance


def _validated_weights(weights: np.ndarray | None) -> np.ndarray | None:
    """Return ``weights`` as a contiguous 1-D array of positive values."""
    if weights is None:
        return None
    w = np.asarray(weights, dtype=np.float64)
    if (
        w.ndim != 1
        or w.size < 2
        or not np.all(np.isfinite(w))
        or np.any(w <= 0.0)
    ):
        raise ValueError(
            "weights must be a finite 1-D array of at least 2 positive values"
        )
    return np.ascontiguousarray(w)


class AttitudeQUEST(AttitudeEstimator):
    """Non-recursive QUEST attitude determination (Shuster-Oh 1981).

    Resolves attitude from pairs of body-frame and reference-frame directions
    with optional positive weights. The weights enter the Wahba loss
    directly; the resolved attitude is invariant to a common scale. There is
    no state propagation: attached to an ADCS subsystem it re-resolves
    attitude at every sensor tick, and offline :meth:`resolve` hands a
    quaternion to a recursive estimator to warm-start it. The initial
    quaternion and rate only seed the loop before the first tick.

    In the loop each direction is weighted by ``1 / sigma^2`` from its
    sensor's noise, and the Shuster-Oh covariance of the body-frame error
    replaces the attitude block of the recorded covariance each tick (NaN on
    ticks without a solution; the rate block stays zero). ``weights`` means
    one weight per direction pair in :meth:`resolve`, but one weight per
    sensor of the ADCS subsystem, in sensor-list order, in a simulation:
    each multiplies that sensor's information ``1 / sigma^2`` (gyroscope
    entries are unused), so the recorded covariance uses ``sigma /
    sqrt(weight)``.
    """

    COVARIANCE_SIZE = 6

    def __init__(
        self, weights: np.ndarray | None = None, *, record: tuple[str, ...] = ()
    ) -> None:
        super().__init__(
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.zeros(3),
            np.zeros((6, 6)),
            0.0,
            record=record,
        )
        self.weights: np.ndarray | None = _validated_weights(weights)

    def resolve(
        self, bodies: np.ndarray, references: np.ndarray
    ) -> np.ndarray:
        """Return the scalar-first quaternion mapping references onto bodies.

        ``bodies`` and ``references`` are (n, 3) arrays with n >= 2; each row
        is a direction and must be finite and nonzero. Rows need not be unit
        length. The returned quaternion has unit norm.
        """
        b = np.asarray(bodies, dtype=np.float64)
        r = np.asarray(references, dtype=np.float64)
        if b.shape != r.shape or b.ndim != 2 or b.shape[1] != 3 or b.shape[0] < 2:
            raise ValueError(
                "bodies and references must be matching (n, 3) arrays with n >= 2"
            )
        if not np.all(np.isfinite(b)) or not np.all(np.isfinite(r)):
            raise ValueError("directions must be finite")
        if np.any(np.linalg.norm(b, axis=1) == 0.0) or np.any(
            np.linalg.norm(r, axis=1) == 0.0
        ):
            raise ValueError("directions must be nonzero")
        weights = np.ones(b.shape[0]) if self.weights is None else self.weights
        if weights.shape[0] != b.shape[0]:
            raise ValueError("weights must have one entry per direction pair")
        return quest(b, r, weights)


class AttitudeTRIAD(AttitudeEstimator):
    """Non-recursive TRIAD attitude determination from two direction pairs.

    Simpler and cheaper than QUEST and exact for consistent pairs, but it
    weights the measurements very unequally: the primary pair is trusted
    exactly and the secondary only fixes the rotation about it. Like
    ``AttitudeQUEST`` it can run at every sensor tick of an ADCS subsystem or
    warm-start a recursive filter through :meth:`resolve`. In the loop the
    most precise direction (smallest noise sigma) is the primary, and the
    Shuster-Oh TRIAD covariance is recorded in the attitude block.
    """

    COVARIANCE_SIZE = 6

    def __init__(self, *, record: tuple[str, ...] = ()) -> None:
        super().__init__(
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.zeros(3),
            np.zeros((6, 6)),
            0.0,
            record=record,
        )

    def resolve(
        self, b1: np.ndarray, b2: np.ndarray, r1: np.ndarray, r2: np.ndarray
    ) -> np.ndarray:
        """Return the scalar-first quaternion mapping references onto bodies.

        Each argument is a finite nonzero 3-vector; the pairs (b1, b2) and
        (r1, r2) must not be parallel. Raises ``ValueError`` otherwise.
        """
        vectors = [np.asarray(v, dtype=np.float64) for v in (b1, b2, r1, r2)]
        for v in vectors:
            if v.shape != (3,):
                raise ValueError("TRIAD directions must be 3-vectors")
            if not np.all(np.isfinite(v)):
                raise ValueError("TRIAD directions must be finite")
            if np.dot(v, v) == 0.0:
                raise ValueError("TRIAD directions must be nonzero")
        return dcm_to_quaternion(triad(*vectors))



class AttitudeREQUEST(AttitudeEstimator):
    """Recursive QUEST (REQUEST, Bar-Itzhack 1996): QUEST with a memory.

    QUEST solves Wahba's problem for the directions of one tick. REQUEST
    keeps the attitude profile matrix ``B = sum a_i b_i r_i^T`` (Davenport's
    ``K`` matrix in another form) from tick to tick: it turns ``B`` with the
    body rotation the gyroscope measured, fades it by ``rho`` and adds the
    new directions, each with ``a_i = 1 / sigma_i^2`` as in
    :class:`AttitudeQUEST`. The attitude is the QUEST solution of the
    accumulated ``B``, so directions measured at different ticks add up: a
    magnetometer whose field direction turns along the orbit gives the full
    attitude, and the error falls as more ticks come in. A direction fixed
    in inertial space never fixes the rotation about itself.

    Memory starts empty on first use, on reset and on a switch to a
    different estimator instance. It holds the faded weight sum ``m``,
    faded direction count ``n``, normalized profile ``B``, body and inertial
    information matrices ``F`` and ``G``, and the covariance ``U`` of the
    weighted attitude error. It also holds the rate noise covariance ``N``
    and cross covariance ``X`` between that weighted error and the rate error.

    1. Use the previous rate ``w`` to turn the profile and body information
       with ``Phi = exp(-[w x] dt)``. Set ``B <- Phi B`` and ``F <- Phi F Phi^T``.
       With ``L = dt F Phi`` and ``Y = Phi X``, propagate
       ``U <- Phi U Phi^T + L N L^T + Y L^T + L Y^T`` and ``X <- Y + L N``.
    2. A fresh gyroscope reading sets ``w`` and ``N`` and clears ``X``.
       If no reading arrives, reuse the same sample and its error. At rest,
       holding a sample for ``T`` seconds without a new direction adds
       ``T^2 N`` to the attitude covariance when the sample starts independent.
    3. With new directions, fade the existing weights by ``rho`` and add
       the new terms to ``m``, ``n``, ``m B``, ``F`` and ``G``. Each pair adds
       ``a_i (I - b_i b_i^T)`` to ``F`` and ``a_i (I - r_i r_i^T)`` to ``G``.
       For the sum ``H`` of the new body terms, set ``U <- rho^2 U + H``
       and ``X <- rho X``. Ticks without new directions skip this step.
    4. For each of ``M = F`` and ``M = G``, require positive variances,
       ``n tr(M^-1) <= 1/25`` and numerical full rank. The rank test uses
       ``8 eps n tr((M/m)^-1) < 1`` with double-precision machine epsilon,
       independent of the overall weight scale. The QUEST solution of ``B``
       then has body-frame attitude covariance ``F^-1 U F^-1``. Otherwise
       the attitude is held and its covariance block is NaN. The rate block
       stays zero.

    With ``rho = 1`` and a noise-free gyroscope, ``U = F`` and the covariance
    is Shuster and Oh's ``[sum_i sigma_i^-2 (I - b_i b_i^T)]^-1`` over every
    direction received so far, turned into today's body frame. The test in
    step 4 guards against false confidence: noise alone scatters ``n``
    measurements of one direction enough to make ``F`` invertible, with
    ``tr(F^-1) n`` about 1/2, so the weakest axis must hold much more
    information than that. An unestimated gyroscope bias is not modeled;
    choose ``rho < 1`` then (``rho = exp(-T / tau)`` keeps about ``tau``
    seconds of memory for ticks ``T`` apart). Optimal-REQUEST (Choukroun et
    al. 2004), which chooses the fading optimally, is not implemented.

    Differs from the paper: the weight sum is faded too,
    ``m <- rho m + dm``. The paper's update divides by ``rho m + dm`` but its
    summary stores ``m <- m + dm``, so the fading weakens as ``m`` grows.
    Here a direction received ``j`` updates ago weighs exactly
    ``a_i rho^j`` in ``B``, as in ``F``. The two agree for ``rho = 1``.

    ``weights`` holds one weight per sensor of the ADCS subsystem, as for
    :class:`AttitudeQUEST` in a simulation.

    References
    ----------
    I. Y. Bar-Itzhack, "REQUEST: A Recursive QUEST Algorithm for Sequential
    Attitude Determination," Journal of Guidance, Control, and Dynamics
    19(5), 1996, pp. 1034-1038, doi:10.2514/3.21742.

    D. Choukroun, I. Y. Bar-Itzhack and Y. Oshman, "Optimal-REQUEST
    Algorithm for Attitude Determination," Journal of Guidance, Control, and
    Dynamics 27(3), 2004, pp. 418-425, doi:10.2514/1.10337.
    """

    COVARIANCE_SIZE = 6

    def __init__(
        self,
        rho: float = 1.0,
        weights: np.ndarray | None = None,
        *,
        record: tuple[str, ...] = (),
    ) -> None:
        super().__init__(
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.zeros(3),
            np.zeros((6, 6)),
            0.0,
            record=record,
        )
        fading = float(rho)
        if not np.isfinite(fading) or fading <= 0.0 or fading > 1.0:
            raise ValueError("rho must be in (0, 1]")
        self.rho = fading
        self.weights: np.ndarray | None = _validated_weights(weights)


def determination_sensor_weights(
    estimator: AttitudeEstimator | None, sensor_count: int
) -> np.ndarray:
    """Per-sensor weights the simulation loop hands to ``step_determination``.

    All ones, except for an :class:`AttitudeQUEST` or
    :class:`AttitudeREQUEST` built with ``weights``, which must then hold one
    weight per ADCS sensor.
    """
    weights = getattr(estimator, "weights", None)
    if not isinstance(estimator, (AttitudeQUEST, AttitudeREQUEST)) or weights is None:
        return np.ones(sensor_count)
    if weights.shape[0] != sensor_count:
        raise ValueError(
            f"{type(estimator).__name__} weights in a simulation need one weight "
            f"per ADCS sensor ({sensor_count}), got {weights.shape[0]}"
        )
    return np.ascontiguousarray(weights, dtype=np.float64)
