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

All numeric work stays in Numba kernels.

References
----------
G. Wahba, "A Least Squares Estimate of Satellite Attitude," SIAM Review
7(3), 1965, doi:10.1137/1007077.

H. D. Black, "A Passive System for Determining the Attitude of a Satellite,"
AIAA Journal 2(7), 1964, doi:10.2514/3.2555 (the TRIAD algorithm).

M. D. Shuster and S. D. Oh, "Three-Axis Attitude Determination from Vector
Observations," Journal of Guidance and Control 4(1), 1981,
doi:10.2514/3.19717 (QUEST).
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

_DEGENERATE = 1e-12
_MAX_PAIRS = 8
_SUN_FACING_FRACTION = 0.5
# Tikhonov floor for the two small linear solves below (Sun-direction fit and
# Wahba covariance), so a rank-deficient stack still yields a deterministic
# minimum-norm answer instead of failing.
_SOLVE_EPSILON = 1e-10


@njit(cache=True)
def _solve3(a, b):
    """Solve the 3x3 system ``a x = b`` by cofactors (Cramer's rule)."""
    det = (
        a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
        - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0])
        + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0])
    )
    if det == 0.0:
        return np.zeros(3)
    return np.array(
        [
            (
                (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1]) * b[0]
                + (a[0, 2] * a[2, 1] - a[0, 1] * a[2, 2]) * b[1]
                + (a[0, 1] * a[1, 2] - a[0, 2] * a[1, 1]) * b[2]
            )
            / det,
            (
                (a[1, 2] * a[2, 0] - a[1, 0] * a[2, 2]) * b[0]
                + (a[0, 0] * a[2, 2] - a[0, 2] * a[2, 0]) * b[1]
                + (a[0, 2] * a[1, 0] - a[0, 0] * a[1, 2]) * b[2]
            )
            / det,
            (
                (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0]) * b[0]
                + (a[0, 1] * a[2, 0] - a[0, 0] * a[2, 1]) * b[1]
                + (a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]) * b[2]
            )
            / det,
        ]
    )


@njit(cache=True)
def _inverse3(a):
    """Invert the 3x3 matrix ``a`` by cofactors; zeros when singular."""
    det = (
        a[0, 0] * (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1])
        - a[0, 1] * (a[1, 0] * a[2, 2] - a[1, 2] * a[2, 0])
        + a[0, 2] * (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0])
    )
    if det == 0.0:
        return np.zeros((3, 3))
    return np.array(
        [
            [
                (a[1, 1] * a[2, 2] - a[1, 2] * a[2, 1]) / det,
                (a[0, 2] * a[2, 1] - a[0, 1] * a[2, 2]) / det,
                (a[0, 1] * a[1, 2] - a[0, 2] * a[1, 1]) / det,
            ],
            [
                (a[1, 2] * a[2, 0] - a[1, 0] * a[2, 2]) / det,
                (a[0, 0] * a[2, 2] - a[0, 2] * a[2, 0]) / det,
                (a[0, 2] * a[1, 0] - a[0, 0] * a[1, 2]) / det,
            ],
            [
                (a[1, 0] * a[2, 1] - a[1, 1] * a[2, 0]) / det,
                (a[0, 1] * a[2, 0] - a[0, 0] * a[2, 1]) / det,
                (a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]) / det,
            ],
        ]
    )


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
    length. Raises ``ValueError`` when the references do not span at least
    a plane, where the rotation about their common direction is unobservable.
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
    # The references must span at least a plane; a common direction leaves
    # the roll about it unobservable.
    span = 0.0
    for i in range(n):
        r_i = references[i]
        r_i = r_i / np.sqrt(np.dot(r_i, r_i))
        for j in range(i + 1, n):
            r_j = references[j]
            r_j = r_j / np.sqrt(np.dot(r_j, r_j))
            cross = np.cross(r_i, r_j)
            span = max(span, np.sqrt(np.dot(cross, cross)))
    if span < _DEGENERATE:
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

    Raises ``ValueError`` when either pair of directions is (nearly) parallel,
    where the frame is undefined.
    """
    b1 = b1 / np.sqrt(np.dot(b1, b1))
    r1 = r1 / np.sqrt(np.dot(r1, r1))
    b_cross = np.cross(b1, b2)
    r_cross = np.cross(r1, r2)
    b_norm = np.sqrt(np.dot(b_cross, b_cross))
    r_norm = np.sqrt(np.dot(r_cross, r_cross))
    if b_norm < _DEGENERATE or r_norm < _DEGENERATE:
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
def step_determination(kind, q, w, covariance, readings, config, references, weights):
    """Resolve attitude from one tick of sensor readings, in compiled code.

    ``kind`` selects QUEST (9) or TRIAD (10). Enabled magnetometer, coarse
    Sun, fine Sun and fine Earth sensors contribute (body, reference)
    direction pairs; an enabled gyroscope sets the rate estimate directly.
    ``weights`` holds one positive weight per collected pair (padded to
    ``_MAX_PAIRS`` with 1.0 for pairs the estimator did not weight). The
    magnetometer and fine sensors contribute one pair each in sensor-list
    order; the coarse Sun panels are instead fused by least squares into a
    single body-frame Sun direction, appended as one pair after them: every
    lit panel constrains ``n_i . s = (reading_i - bias_i) / (sensitivity_i *
    |n_i|)``, and the stack is solved with a small Tikhonov floor, so panels
    away from the boresight no longer masquerade as boresight pointing.

    The attitude is replaced only when the determination succeeds; otherwise
    the previous estimate is held. ``readings`` entries that are not finite
    (for example a coarse Sun sensor in eclipse) are skipped. On success the
    weighted least-squares (Wahba) attitude covariance
    ``(sum w_i (I - r_i r_i^T) + eps I)^-1`` over all collected pairs is
    written into the top-left 3x3 block of ``covariance`` (the body-frame
    error-rotation covariance); the rate block is untouched and stays zero.
    """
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
    bodies = np.empty((_MAX_PAIRS, 3))
    references_out = np.empty((_MAX_PAIRS, 3))
    pair_weights = np.zeros(_MAX_PAIRS)
    css_normals = np.empty((_MAX_PAIRS, 3))
    css_cosines = np.empty(_MAX_PAIRS)
    n_css = 0
    n = 0
    for i in range(code.size):
        if not enabled[i]:
            continue
        kind_i = code[i]
        back = conjugate(normalize_quaternion(multiply(mis[i], ori[i])))
        if kind_i == 0:
            value = readings[offsets[i] : offsets[i] + 3]
            if np.all(np.isfinite(value)):
                w = rotate_vector(back, value - bias[i, :3])
            continue
        if kind_i == 1:
            if n >= _MAX_PAIRS:
                continue
            value = readings[offsets[i] : offsets[i] + 3] - bias[i, :3]
            if not np.all(np.isfinite(value)):
                continue
            norm = np.sqrt(np.dot(value, value))
            reference = references[0]
            if norm <= 0.0 or np.dot(reference, reference) <= 0.0:
                continue
            bodies[n] = rotate_vector(back, value / norm)
            references_out[n] = reference
            pair_weights[n] = weights[n]
            n += 1
        elif kind_i == 3:
            if n_css >= _MAX_PAIRS:
                continue
            value = readings[offsets[i]] - bias[i, 0]
            sensitivity = scalars[i, 1]
            if not np.isfinite(value) or sensitivity <= 0.0:
                continue
            panel = rotate_vector(back, normal[i])
            panel_norm = np.sqrt(np.dot(panel, panel))
            if panel_norm <= 0.0:
                continue
            cosine = value / (sensitivity * panel_norm)
            if cosine <= _SUN_FACING_FRACTION:
                continue
            css_normals[n_css] = panel / panel_norm
            css_cosines[n_css] = min(cosine, 1.0)
            n_css += 1
        elif kind_i == 4 or kind_i == 5:
            if n >= _MAX_PAIRS:
                continue
            value = readings[offsets[i] : offsets[i] + 2]
            if not np.all(np.isfinite(value)):
                continue
            sensor_frame = np.array(
                [
                    np.tan(value[0] - bias[i, 0]),
                    np.tan(value[1] - bias[i, 1]),
                    1.0,
                ]
            )
            if not np.all(np.isfinite(sensor_frame)):
                continue
            reference = references[1] if kind_i == 4 else references[2]
            if np.dot(reference, reference) <= 0.0:
                continue
            bodies[n] = rotate_vector(back, sensor_frame)
            references_out[n] = reference
            pair_weights[n] = weights[n]
            n += 1
    if n_css > 0 and n < _MAX_PAIRS and np.dot(references[1], references[1]) > 0.0:
        # Least squares Sun direction from all lit coarse Sun panels.
        gram = np.eye(3) * _SOLVE_EPSILON
        rhs = np.zeros(3)
        for i in range(n_css):
            panel = css_normals[i]
            gram += np.outer(panel, panel)
            rhs += css_cosines[i] * panel
        sun_body = _solve3(gram, rhs)
        norm = np.sqrt(np.dot(sun_body, sun_body))
        if norm > 0.0:
            bodies[n] = sun_body / norm
            references_out[n] = references[1]
            pair_weights[n] = weights[n]
            n += 1
    if n < 2:
        return q, w, covariance
    if kind == 9:
        try:
            q_new = quest(bodies[:n], references_out[:n], pair_weights[:n])
        except Exception:
            return q, w, covariance
        if np.all(np.isfinite(q_new)):
            q = q_new
    else:
        # TRIAD: the most precise pair (largest weight, earliest on ties) is
        # the primary; the first remaining pair that spans a frame in both
        # coordinate systems completes it.
        primary = 0
        for i in range(1, n):
            if pair_weights[i] > pair_weights[primary]:
                primary = i
        for b in range(n):
            if b == primary:
                continue
            body_cross = np.cross(bodies[primary], bodies[b])
            reference_cross = np.cross(references_out[primary], references_out[b])
            if (
                np.dot(body_cross, body_cross) < 1e-16
                or np.dot(reference_cross, reference_cross) < 1e-16
            ):
                continue
            try:
                q_new = dcm_to_quaternion(
                    triad(
                        bodies[primary], bodies[b], references_out[primary], references_out[b]
                    )
                )
            except Exception:
                continue
            if np.all(np.isfinite(q_new)):
                q = q_new
            break
    # Weighted least-squares (Wahba) attitude covariance from the collected
    # pairs; the rate block keeps its previous (zero) value.
    information = np.eye(3) * _SOLVE_EPSILON
    for i in range(n):
        r_i = references_out[i]
        r_i = r_i / np.sqrt(np.dot(r_i, r_i))
        information += pair_weights[i] * (np.eye(3) - np.outer(r_i, r_i))
    p_att = _inverse3(information)
    if np.all(np.isfinite(p_att)):
        covariance[0:3, 0:3] = p_att
    return q, w, covariance


class AttitudeQUEST(AttitudeEstimator):
    """Non-recursive QUEST attitude determination (Shuster-Oh 1981).

    Resolves attitude from pairs of body-frame and reference-frame directions
    with optional positive weights (for example inverse squared direction
    noise). The weights enter the Wahba loss directly; the resolved attitude
    is invariant to a common scale. There is no state propagation: attached
    to an ADCS subsystem it re-resolves attitude at every sensor tick, and
    offline :meth:`resolve` hands a quaternion to a recursive estimator to
    warm-start it. In the loop the weighted least-squares attitude covariance
    replaces the attitude block of the recorded covariance each tick (the
    rate block stays zero); the initial quaternion, rate and covariance only
    seed the loop before the first tick.

    When switched through an ADCS state machine, ``weights`` indexes the
    collected direction pairs in sensor-list order (magnetometer and fine
    sensors first, then the single fused coarse Sun pair): it is padded with
    1.0 to eight entries or truncated to eight, and pairs beyond the given
    weights use 1.0.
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
    exactly and the secondary only partially. Like ``AttitudeQUEST`` it can
    run at every sensor tick of an ADCS subsystem or warm-start a recursive
    filter through :meth:`resolve`. In the loop it resolves from the
    highest-weight pair available and records the same weighted
    least-squares attitude covariance as ``AttitudeQUEST``.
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
