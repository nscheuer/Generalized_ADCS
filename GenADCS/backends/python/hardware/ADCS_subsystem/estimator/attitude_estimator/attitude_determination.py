"""Non-recursive attitude determination: QUEST and TRIAD.

Both estimators resolve attitude from a single frame of vector observations.
They keep no state to propagate between measurements, so they are cheap
enough for compute-constrained operation such as safe mode. They serve two
roles:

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
"""

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    conjugate,
    multiply,
    normalize_quaternion,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    dcm_to_quaternion,
    rotate_vector,
)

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


@njit(cache=True)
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


@njit(cache=True)
def _sine(a, b):
    """``|a x b| / (|a| |b|)``: the sine of the angle between two directions."""
    c = np.cross(a, b)
    return np.sqrt(np.dot(c, c) / (np.dot(a, a) * np.dot(b, b)))


@njit(cache=True)
def _spans(b1, b2, r1, r2):
    """Whether two pairs fix a frame: non-parallel in both frames."""
    return _sine(b1, b2) >= PARALLEL_SINE and _sine(r1, r2) >= PARALLEL_SINE

@njit(cache=True)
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
    v = V[:, best]
    norm = np.sqrt(np.dot(v, v))
    if norm == 0.0 or not np.all(np.isfinite(v)):
        raise ValueError("quest found no attitude; observations are degenerate")
    # The Davenport eigenvector is Shuster's attitude quaternion in the
    # (scalar, vector) frame that ``quaternion_to_dcm`` conjugates, so return
    # the conjugate to match ``body = quaternion_to_dcm(q) @ reference``.
    return np.array(
        [v[0] / norm, -v[1] / norm, -v[2] / norm, -v[3] / norm]
    )


@njit(cache=True)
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


@njit(cache=True)
def _sensor_weight(weights, i):
    """Weight of sensor ``i`` (1.0 when ``weights`` does not cover it)."""
    if i < weights.size:
        return weights[i]
    return 1.0


@njit(cache=True)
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


@njit(cache=True)
def _css_solve(axes, cosines, infos, gates, use, count):
    """Ridge least-squares Sun direction over the rows marked in ``use``.

    Returns ``(found, sun, unit direction, angular sigma)``; see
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
    inverse, ok = _inverse3(information + ridge * np.eye(3))
    if not ok:
        return False, np.zeros(3), np.zeros(3), 0.0
    sun = inverse @ right
    length = np.sqrt(np.dot(sun, sun))
    if not np.isfinite(length) or length <= 0.0:
        return False, np.zeros(3), np.zeros(3), 0.0
    noise_covariance = inverse @ information @ inverse
    unit = sun / length
    length_sigma = np.sqrt(max(unit @ noise_covariance @ unit, 0.0))
    shortfall = max(0.0, 1.0 - length - CSS_LIT_SIGMAS * length_sigma)
    if 1.0 - shortfall < CSS_MIN_SEEN:
        # Most of the Sun vector is unseen: no usable direction.
        return False, np.zeros(3), np.zeros(3), 0.0
    unseen = gate * gate + shortfall * (2.0 - shortfall)
    covariance = noise_covariance + unseen * ridge * inverse
    sigma = max(_angular_sigma(sun, covariance), SIGMA_FLOOR)
    return True, sun, unit, sigma


@njit(cache=True)
def coarse_sun_direction(readings, config, weights):
    """One body-frame Sun direction from all lit coarse Sun sensors.

    Each lit sensor ``i`` (finite reading whose value minus bias exceeds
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
    count = 0
    for i in range(n):
        if not enabled[i] or code[i] != 3:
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
        cosines[count] = min(signal / scale, 1.0)
        infos[count] = _sensor_weight(weights, i) / (sigma * sigma)
        gates[count] = CSS_LIT_SIGMAS * noise / scale
        count += 1
    if count == 0:
        return False, np.zeros(3), 0.0
    use = np.ones(count, dtype=np.bool_)
    found, sun, unit, sigma = _css_solve(axes, cosines, infos, gates, use, count)
    if not found:
        return False, np.zeros(3), 0.0
    dropped = False
    for k in range(count):
        if np.dot(axes[k], sun) <= 0.0:
            use[k] = False
            dropped = True
    if dropped:
        found, sun, unit, sigma = _css_solve(axes, cosines, infos, gates, use, count)
        if not found:
            return False, np.zeros(3), 0.0
    return True, unit, sigma


@njit(cache=True)
def determination_observations(readings, config, references, weights):
    """Body directions, reference directions and angular sigmas of one tick.

    * each magnetometer gives its field direction, with sigma
      ``sqrt(0.5 tr(T C T)) / |m|`` from its noise covariance ``C``;
    * each fine Sun or fine Earth sensor gives ``unit([tan a0, tan a1, 1])``
      of its two angles, with the angle noise mapped through that function;
    * the lit coarse Sun sensors give one fused direction
      (:func:`coarse_sun_direction`).

    ``weights`` holds one weight per sensor in the ADCS sensor list (entries
    beyond it count as 1.0); a weight multiplies that sensor's information,
    so each sigma is divided by the square root of its weight. Sigmas are at
    least ``SIGMA_FLOOR``. Also returns the body rate of the last enabled
    gyroscope with a finite reading.
    """
    (
        code,
        ori,
        mis,
        bias,
        chol,
        _normal,
        _fov,
        _scalars,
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
    has_rate = False
    rate = np.zeros(3)
    for i in range(n):
        if not enabled[i]:
            continue
        kind_i = code[i]
        back = conjugate(normalize_quaternion(multiply(mis[i], ori[i])))
        if kind_i == 0:
            value = readings[offsets[i] : offsets[i] + 3] - bias[i, :3]
            if np.all(np.isfinite(value)):
                rate = rotate_vector(back, value)
                has_rate = True
        elif kind_i == 1:
            value = readings[offsets[i] : offsets[i] + 3] - bias[i, :3]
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
        elif kind_i == 4 or kind_i == 5:
            angles = readings[offsets[i] : offsets[i] + 2] - bias[i, :2]
            if not np.all(np.isfinite(angles)):
                continue
            if abs(angles[0]) >= 0.5 * np.pi or abs(angles[1]) >= 0.5 * np.pi:
                continue
            reference = references[1] if kind_i == 4 else references[2]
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


@njit(cache=True)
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


@njit(cache=True)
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


@njit(cache=True)
def step_determination(kind, q, w, covariance, readings, config, references, weights):
    """Resolve attitude and its covariance from one tick of sensor readings.

    ``kind`` selects QUEST (9) or TRIAD (10); ``weights`` holds one weight per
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
    if kind == 9:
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
        except Exception:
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
        except Exception:
            return q, w, covariance
        p_att = triad_covariance_kernel(
            bodies[first], bodies[second], sigmas[first], sigmas[second]
        )
    if not np.all(np.isfinite(q_new)) or not np.all(np.isfinite(p_att)):
        return q, w, covariance
    covariance[0:3, 0:3] = p_att
    return q_new, w, covariance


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
        if weights is None:
            self.weights: np.ndarray | None = None
        else:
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
            self.weights = np.ascontiguousarray(w)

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



def determination_sensor_weights(
    estimator: AttitudeEstimator | None, sensor_count: int
) -> np.ndarray:
    """Per-sensor weights the simulation loop hands to ``step_determination``.

    All ones, except for an :class:`AttitudeQUEST` built with ``weights``,
    which must then hold one weight per ADCS sensor.
    """
    weights = getattr(estimator, "weights", None)
    if not isinstance(estimator, AttitudeQUEST) or weights is None:
        return np.ones(sensor_count)
    if weights.shape[0] != sensor_count:
        raise ValueError(
            "AttitudeQUEST weights in a simulation need one weight per ADCS "
            f"sensor ({sensor_count}), got {weights.shape[0]}"
        )
    return np.ascontiguousarray(weights, dtype=np.float64)
