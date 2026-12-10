"""Non-recursive attitude determination: QUEST and TRIAD.

Both estimators resolve attitude from a single frame of vector observations.
They keep no covariance and do not propagate between measurements, so they
are cheap enough for compute-constrained operation such as safe mode. They
serve two roles:

* attached to an :class:`~GenADCS.backends.python.hardware.ADCS_subsystem.ADCSSubsystem`
  (or selected per ADCS state machine mode) they run inside the simulation
  loop as estimator kinds 9 and 10, resolving attitude at every sensor tick
  from the enabled magnetometer, coarse Sun, fine Sun and fine Earth
  readings; a mounted gyroscope feeds the rate estimate directly;
* used offline through :meth:`AttitudeQUEST.resolve` or
  :meth:`AttitudeTRIAD.resolve`, they warm-start a recursive filter such as
  ``AttitudeMEKF``.

All numeric work stays in Numba kernels.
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

_QUEST_ITERATIONS = 30
_DEGENERATE = 1e-12
_MAX_PAIRS = 8
_SUN_FACING_FRACTION = 0.5


@njit(cache=True)
def quest(bodies, references, weights):
    """QUEST (Shuster-Oh): the maximum-likelihood attitude from vector pairs.

    ``bodies`` and ``references`` hold (n, 3) direction measurements in the
    body frame and the reference frame, ``weights`` holds (n,) positive
    weights that are normalized internally. Returns the scalar-first Hamilton
    quaternion ``q`` with ``body = quaternion_to_dcm(q) @ reference``: the
    quaternion minimizing the weighted Wahba loss
    ``sum w_i |b_i - A(q) r_i|^2`` over unit directions.

    The largest root of the QUEST characteristic equation is found with
    Newton's method from the sum of the weights; the eigenvector is then
    assembled in closed form. Directions are normalized per pair, so the
    input need not be unit length.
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
    S = B + B.T
    sigma = np.trace(B)
    # Trace of the adjugate, written with principal minors so a singular S
    # (for example one dominant pair) cannot make it fail.
    kappa = (
        (S[0, 0] * S[1, 1] - S[0, 1] * S[0, 1])
        + (S[0, 0] * S[2, 2] - S[0, 2] * S[0, 2])
        + (S[1, 1] * S[2, 2] - S[1, 2] * S[1, 2])
    )
    delta = np.linalg.det(S)
    a, b = sigma**2 - kappa, sigma**2 + np.dot(z, z)
    c, d = delta + z @ S @ z, z @ S @ S @ z
    lam = total
    for _ in range(_QUEST_ITERATIONS):
        f = lam**4 - (a + b) * lam**2 - c * lam + (a * b + c * sigma - d)
        df = 4.0 * lam**3 - 2.0 * (a + b) * lam - c
        if df == 0.0:
            break
        step = f / df
        lam -= step
        if abs(step) <= 1e-14 * max(1.0, abs(lam)):
            break
    alpha = lam**2 - sigma**2 + kappa
    gamma = (lam + sigma) * alpha - delta
    x = (alpha * np.eye(3) + (lam - sigma) * S + S @ S) @ z
    norm = np.hypot(gamma, np.linalg.norm(x))
    if norm == 0.0:
        raise ValueError("quest found no attitude; observations are degenerate")
    q_vec, q_s = x / norm, gamma / norm
    # Shuster's attitude matrix for the (vector, scalar) quaternion, converted
    # to GenADCS's scalar-first convention.
    matrix = (
        (q_s**2 - q_vec @ q_vec) * np.eye(3)
        + 2.0 * np.outer(q_vec, q_vec)
        - 2.0
        * q_s
        * np.array(
            [
                [0.0, -q_vec[2], q_vec[1]],
                [q_vec[2], 0.0, -q_vec[0]],
                [-q_vec[1], q_vec[0], 0.0],
            ]
        )
    )
    return dcm_to_quaternion(matrix)


@njit(cache=True)
def triad(b1, b2, r1, r2):
    """TRIAD: the rotation matrix ``A`` with ``b = A r``, trusting the first pair.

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
def step_determination(kind, q, w, readings, config, references):
    """Resolve attitude from one tick of sensor readings, in compiled code.

    ``kind`` selects QUEST (9) or TRIAD (10). Enabled magnetometer, coarse
    Sun, fine Sun and fine Earth sensors contribute (body, reference)
    direction pairs; an enabled gyroscope sets the rate estimate directly.
    Pairs are collected in sensor-list order with equal weights, and the
    attitude is replaced only when the determination succeeds; otherwise the
    previous estimate is held. ``readings`` entries that are not finite (for
    example a coarse Sun sensor in eclipse) are skipped.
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
    weights = np.zeros(_MAX_PAIRS)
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
        if n >= _MAX_PAIRS:
            continue
        if kind_i == 1:
            value = readings[offsets[i] : offsets[i] + 3] - bias[i, :3]
            if not np.all(np.isfinite(value)):
                continue
            norm = np.sqrt(np.dot(value, value))
            reference = references[0]
            if norm <= 0.0 or np.dot(reference, reference) <= 0.0:
                continue
            bodies[n] = rotate_vector(back, value / norm)
            references_out[n] = reference
            weights[n] = 1.0
            n += 1
        elif kind_i == 3:
            value = readings[offsets[i]] - bias[i, 0]
            if not np.isfinite(value):
                continue
            if value <= _SUN_FACING_FRACTION * scalars[i, 1] or scalars[i, 1] <= 0.0:
                continue
            reference = references[1]
            if np.dot(reference, reference) <= 0.0:
                continue
            bodies[n] = rotate_vector(back, normal[i])
            references_out[n] = reference
            weights[n] = 1.0
            n += 1
        elif kind_i == 4 or kind_i == 5:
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
            weights[n] = 1.0
            n += 1
    if n < 2:
        return q, w
    if kind == 9:
        try:
            q_new = quest(bodies[:n], references_out[:n], weights[:n])
        except Exception:
            return q, w
        if np.all(np.isfinite(q_new)):
            q = q_new
        return q, w
    # TRIAD: the first two pairs that span a frame in both coordinate systems.
    for a in range(n - 1):
        for b in range(a + 1, n):
            body_cross = np.cross(bodies[a], bodies[b])
            reference_cross = np.cross(references_out[a], references_out[b])
            if (
                np.dot(body_cross, body_cross) < 1e-16
                or np.dot(reference_cross, reference_cross) < 1e-16
            ):
                continue
            try:
                q_new = dcm_to_quaternion(
                    triad(bodies[a], bodies[b], references_out[a], references_out[b])
                )
            except Exception:
                continue
            if np.all(np.isfinite(q_new)):
                q = q_new
            return q, w
    return q, w


class AttitudeQUEST(AttitudeEstimator):
    """Non-recursive QUEST attitude determination (Shuster-Oh 1981).

    Resolves attitude from pairs of body-frame and reference-frame directions
    with optional positive weights (for example inverse squared direction
    noise). There is no state propagation and no covariance: attached to an
    ADCS subsystem it re-resolves attitude at every sensor tick, and offline
    :meth:`resolve` hands a quaternion to a recursive estimator to warm-start
    it. The initial quaternion, rate and covariance only seed the loop before
    the first tick; the recorded covariance stays zero.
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
    weights the measurements very unequally: the first pair is trusted
    exactly and the second only partially. Like ``AttitudeQUEST`` it can run
    at every sensor tick of an ADCS subsystem or warm-start a recursive
    filter through :meth:`resolve`; it records no covariance.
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