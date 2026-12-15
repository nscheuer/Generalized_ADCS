"""Hand an attitude estimate from one estimator to another.

``AttitudeEstimate`` is the exchange format every attitude estimator exports
to and imports from. It holds a quaternion and an ordered list of named
blocks with their means and one joint covariance over all blocks, including
the cross terms.

Block names and sizes:

* ``attitude`` (3): attitude error, mean always zero.
* ``rate`` (3): body rate [rad/s].
* ``sensor_bias:<i>`` (sensor bias width): bias of sensor ``i``, where ``i``
  is the sensor's position in ``ADCSSubsystem.sensors``.
* ``inertia`` (6): ``[Jxx, Jyy, Jzz, Jxy, Jxz, Jyz]`` [kg m^2].
* ``residual_dipole`` (3): body residual dipole [A m^2].
* ``external_torque`` (3): body external torque [N m].

Attitude error convention. The quaternion is scalar-first Hamilton, inertial
to body (the 3.0 convention). The attitude error ``dtheta`` is the left
(body-frame) rotation vector of the multiplicative EKF (Markley 2003)::

    q_true = Exp(dtheta) ⊗ q_hat,  Exp(v) = [cos(|v|/2), sin(|v|/2) v/|v|]

The MEKF, UKF and SRUKF filters already use this error. ``AttitudeEKF`` keeps
the full quaternion with a 7x7 covariance. It converts at the mean with
``J(q) = 2[-q_v, q0 I + [q_v]x]`` on export and ``G(q) = 1/2[-q_v^T;
q0 I - [q_v]x]`` on import (``J G = I``).

Import rules on the target estimator:

* blocks in both are copied, with their cross-covariance;
* blocks only the target has keep the target's mean and covariance, with zero
  cross-covariance to the copied blocks;
* blocks only the estimate has are dropped.

The kernels below work on plain arrays so that compiled loops can switch
estimators without Python. The object-level ``export_estimate`` and
``import_estimate`` methods on ``AttitudeFilter`` wrap them.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.rotations.quaternion.algebra import (
    normalize_quaternion,
)

from .attitude_ekf import _skew, _state_error_jacobian
from .base import AttitudeEstimator, AttitudeFilter

ATTITUDE = 0
RATE = 1
SENSOR_BIAS = 2
INERTIA = 3
RESIDUAL_DIPOLE = 4
EXTERNAL_TORQUE = 5
# Codes 6 and above are reserved for future blocks (wheel momentum, orbit).

_KIND_NAMES = {
    ATTITUDE: "attitude",
    RATE: "rate",
    SENSOR_BIAS: "sensor_bias",
    INERTIA: "inertia",
    RESIDUAL_DIPOLE: "residual_dipole",
    EXTERNAL_TORQUE: "external_torque",
}
_NAME_KINDS = {name: kind for kind, name in _KIND_NAMES.items()}
_FIXED_SIZES = {ATTITUDE: 3, RATE: 3, INERTIA: 6, RESIDUAL_DIPOLE: 3, EXTERNAL_TORQUE: 3}


def block_name(kind: int, ident: int = -1) -> str:
    """Return the block name for a kind code and sensor index."""
    if kind == SENSOR_BIAS:
        return f"sensor_bias:{int(ident)}"
    return _KIND_NAMES[int(kind)]


def parse_block_name(name: str) -> tuple[int, int]:
    """Return ``(kind, sensor index or -1)`` for a block name."""
    if not isinstance(name, str):
        raise ValueError("block names must be strings")
    if name.startswith("sensor_bias:"):
        index = name[len("sensor_bias:"):]
        if not index.isdigit():
            raise ValueError(f"invalid sensor bias block name {name!r}")
        return SENSOR_BIAS, int(index)
    if name not in _NAME_KINDS or name == "sensor_bias":
        raise ValueError(f"unknown estimate block {name!r}")
    return _NAME_KINDS[name], -1


@dataclass(frozen=True, eq=False)
class EstimateHandoffReport:
    """Block names copied from the estimate, kept from the target, and dropped."""

    copied: tuple[str, ...]
    kept: tuple[str, ...]
    dropped: tuple[str, ...]


@dataclass(frozen=True, eq=False)
class AttitudeEstimate:
    """Quaternion, named blocks, block means and one joint covariance.

    ``blocks`` is a sequence of ``(name, size)`` pairs in state order. The
    ``attitude`` and ``rate`` blocks are required. The ``attitude`` mean must
    be zero, because ``quaternion`` carries the attitude mean. Arrays are
    stored read-only.
    """

    quaternion: np.ndarray
    blocks: tuple[tuple[str, int], ...]
    mean: np.ndarray
    covariance: np.ndarray

    def __post_init__(self) -> None:
        q = np.array(self.quaternion, dtype=np.float64)
        if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) == 0.0:
            raise ValueError("quaternion must be a finite nonzero Hamilton 4-vector")
        q = q / np.linalg.norm(q)
        blocks = []
        kinds, ids, sizes = [], [], []
        for item in self.blocks:
            try:
                name, size = item
            except (TypeError, ValueError):
                raise ValueError("blocks must be (name, size) pairs") from None
            kind, ident = parse_block_name(name)
            size = int(size)
            expected = _FIXED_SIZES.get(kind)
            if (expected is not None and size != expected) or size <= 0:
                raise ValueError(f"block {name!r} has size {size}, expected {expected}")
            blocks.append((block_name(kind, ident), size))
            kinds.append(kind)
            ids.append(ident)
            sizes.append(size)
        names = [name for name, _ in blocks]
        if len(set(names)) != len(names):
            raise ValueError("block names must be unique")
        if "attitude" not in names or "rate" not in names:
            raise ValueError("an estimate needs an attitude and a rate block")
        n = int(sum(sizes))
        mean = np.array(self.mean, dtype=np.float64)
        cov = np.array(self.covariance, dtype=np.float64)
        if mean.shape != (n,) or not np.all(np.isfinite(mean)):
            raise ValueError(f"mean must be a finite {n}-vector")
        # Relative symmetry, ||P - P^T||_F <= 1e-8 ||P||_F, as in the C++ and
        # Rust backends.
        if (
            cov.shape != (n, n)
            or not np.all(np.isfinite(cov))
            or np.linalg.norm(cov - cov.T) > 1e-8 * np.linalg.norm(cov)
        ):
            raise ValueError(f"covariance must be a finite symmetric {n}x{n} matrix")
        if np.linalg.eigvalsh(cov).min() < -1e-12:
            raise ValueError("covariance must be positive semidefinite")
        offsets = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int64)
        attitude = offsets[names.index("attitude")]
        if np.any(mean[attitude:attitude + 3] != 0.0):
            raise ValueError("attitude block mean must be zero; the quaternion carries the attitude")
        for name, value in (("quaternion", q), ("mean", mean), ("covariance", cov)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        object.__setattr__(self, "blocks", tuple(blocks))
        for name, value in (("kinds", kinds), ("ids", ids), ("sizes", sizes)):
            array = np.array(value, dtype=np.int64)
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        offsets.setflags(write=False)
        object.__setattr__(self, "offsets", offsets)

    @property
    def names(self) -> tuple[str, ...]:
        """Block names in state order."""
        return tuple(name for name, _ in self.blocks)

    @property
    def dimension(self) -> int:
        """Length of ``mean``."""
        return int(self.mean.shape[0])

    def slice(self, name: str) -> slice:
        """Index range of block ``name`` in ``mean`` and ``covariance``."""
        index = self.names.index(name)
        start = int(self.offsets[index])
        return slice(start, start + int(self.sizes[index]))

    def block(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Mean and covariance of block ``name``."""
        s = self.slice(name)
        return self.mean[s].copy(), self.covariance[s, s].copy()

    @classmethod
    def from_arrays(
        cls,
        quaternion: np.ndarray,
        kinds: np.ndarray,
        ids: np.ndarray,
        sizes: np.ndarray,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> AttitudeEstimate:
        """Build an estimate from the arrays of the compiled kernels."""
        blocks = tuple(
            (block_name(int(k), int(i)), int(s)) for k, i, s in zip(kinds, ids, sizes)
        )
        return cls(quaternion, blocks, mean, covariance)

    def __repr__(self) -> str:
        return f"AttitudeEstimate(blocks={self.names}, quaternion={self.quaternion.tolist()})"


@njit(cache=True, nogil=True)
def estimate_layout(
    aug_meta: np.ndarray, sensor_bias_map: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return block kinds, sensor ids, sizes and state offsets of a filter.

    The filter state is ``[attitude error, rate, augmented state]``. A plain
    filter passes ``aug_meta`` of zeros and no estimated sensor biases.
    """
    count = 2
    for i in range(sensor_bias_map.shape[0]):
        if sensor_bias_map[i, 0] >= 0:
            count += 1
    for flag in (aug_meta[1], aug_meta[3], aug_meta[5]):
        if flag != 0:
            count += 1
    kinds = np.empty(count, dtype=np.int64)
    ids = np.full(count, -1, dtype=np.int64)
    sizes = np.empty(count, dtype=np.int64)
    offsets = np.empty(count, dtype=np.int64)
    kinds[0], sizes[0], offsets[0] = ATTITUDE, 3, 0
    kinds[1], sizes[1], offsets[1] = RATE, 3, 3
    b = 2
    for i in range(sensor_bias_map.shape[0]):
        if sensor_bias_map[i, 0] >= 0:
            kinds[b], ids[b] = SENSOR_BIAS, i
            sizes[b], offsets[b] = sensor_bias_map[i, 1], 6 + sensor_bias_map[i, 0]
            b += 1
    if aug_meta[1] != 0:
        kinds[b], sizes[b], offsets[b] = INERTIA, 6, 6 + aug_meta[2]
        b += 1
    if aug_meta[3] != 0:
        kinds[b], sizes[b], offsets[b] = RESIDUAL_DIPOLE, 3, 6 + aug_meta[4]
        b += 1
    if aug_meta[5] != 0:
        kinds[b], sizes[b], offsets[b] = EXTERNAL_TORQUE, 3, 6 + aug_meta[6]
    return kinds, ids, sizes, offsets


@njit(cache=True, nogil=True)
def _quaternion_lift(q: np.ndarray) -> np.ndarray:
    """7x6 map from ``[attitude error, rate]`` to ``[quaternion, rate]`` at ``q``."""
    lift = np.zeros((7, 6))
    lift[0, :3] = -0.5 * q[1:4]
    lift[1:4, :3] = 0.5 * (q[0] * np.eye(3) - _skew(q[1:4]))
    lift[4:, 3:] = np.eye(3)
    return lift


@njit(cache=True, nogil=True)
def recenter_ekf_covariance(p: np.ndarray, prior_q: np.ndarray, held_q: np.ndarray) -> None:
    """Keep the body-frame prior and rate cross terms at a new quaternion."""
    jacobian = _state_error_jacobian(prior_q)
    tangent = jacobian @ p @ jacobian.T
    lift = _quaternion_lift(held_q)
    lifted = lift @ tangent @ lift.T
    p[:, :] = 0.5 * (lifted + lifted.T)


@njit(cache=True, nogil=True)
def _tangent_state(
    full_quaternion: bool, q: np.ndarray, w: np.ndarray, aug_state: np.ndarray, p: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n = 6 + aug_state.shape[0]
    mean = np.zeros(n)
    mean[3:6] = w
    mean[6:] = aug_state
    if full_quaternion:
        jacobian = _state_error_jacobian(q)
        cov = jacobian @ p @ jacobian.T
        cov = 0.5 * (cov + cov.T)
    else:
        if p.shape[0] != n:
            raise ValueError("covariance size does not match the filter state")
        cov = p.copy()
    return mean, cov


@njit(cache=True, nogil=True)
def export_estimate_arrays(
    full_quaternion: bool,
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    p: np.ndarray,
    aug_meta: np.ndarray,
    sensor_bias_map: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(quaternion, kinds, ids, sizes, mean, covariance)`` of a filter state.

    ``full_quaternion`` is true for ``AttitudeEKF`` (7x7 covariance).
    """
    kinds, ids, sizes, offsets = estimate_layout(aug_meta, sensor_bias_map)
    mean, cov = _tangent_state(full_quaternion, q, w, aug_state, p)
    n = mean.shape[0]
    index = np.empty(n, dtype=np.int64)
    k = 0
    for b in range(kinds.shape[0]):
        for j in range(sizes[b]):
            index[k] = offsets[b] + j
            k += 1
    out_mean = np.empty(n)
    out_cov = np.empty((n, n))
    for i in range(n):
        out_mean[i] = mean[index[i]]
        for j in range(n):
            out_cov[i, j] = cov[index[i], index[j]]
    return normalize_quaternion(q), kinds, ids, sizes, out_mean, out_cov


@njit(cache=True, nogil=True)
def _import_blocks(
    full_quaternion: bool,
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    p: np.ndarray,
    aug_meta: np.ndarray,
    sensor_bias_map: np.ndarray,
    est_q: np.ndarray,
    est_kinds: np.ndarray,
    est_ids: np.ndarray,
    est_sizes: np.ndarray,
    est_mean: np.ndarray,
    est_cov: np.ndarray,
    est_cov_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Import kernel shared by :func:`import_estimate_arrays` and the switch.

    ``est_cov_valid[j]`` false means the covariance of estimate block ``j``
    is not carried: the target keeps its own covariance for that block (and
    its cross terms with the other kept blocks), while the block mean is still
    copied. Such a block counts as kept in ``status``.
    """
    kinds, ids, sizes, offsets = estimate_layout(aug_meta, sensor_bias_map)
    mean, cov = _tangent_state(full_quaternion, q, w, aug_state, p)
    n = mean.shape[0]
    est_offsets = np.empty(est_kinds.shape[0], dtype=np.int64)
    total = 0
    for j in range(est_kinds.shape[0]):
        est_offsets[j] = total
        total += est_sizes[j]
    if est_mean.shape[0] != total or est_cov.shape[0] != total or est_cov.shape[1] != total:
        raise ValueError("estimate mean and covariance do not match its blocks")
    source = np.full(n, -1, dtype=np.int64)
    carried = np.zeros(n, dtype=np.bool_)
    status = np.ones(kinds.shape[0], dtype=np.int64)
    dropped = np.ones(est_kinds.shape[0], dtype=np.bool_)
    for b in range(kinds.shape[0]):
        for j in range(est_kinds.shape[0]):
            if est_kinds[j] == kinds[b] and est_ids[j] == ids[b]:
                if est_sizes[j] != sizes[b]:
                    raise ValueError("estimate block size differs from the target block size")
                for k in range(sizes[b]):
                    source[offsets[b] + k] = est_offsets[j] + k
                    carried[offsets[b] + k] = est_cov_valid[j]
                if est_cov_valid[j]:
                    status[b] = 0
                dropped[j] = False
                break
    if source[0] < 0 or source[3] < 0:
        raise ValueError("an estimate needs an attitude and a rate block")
    new_mean = np.empty(n)
    new_cov = np.zeros((n, n))
    for i in range(n):
        new_mean[i] = est_mean[source[i]] if source[i] >= 0 else mean[i]
        for j in range(n):
            if carried[i] and carried[j]:
                new_cov[i, j] = est_cov[source[i], source[j]]
            elif not carried[i] and not carried[j]:
                new_cov[i, j] = cov[i, j]
    q[:] = normalize_quaternion(est_q)
    w[:] = new_mean[3:6]
    aug_state[:] = new_mean[6:]
    if full_quaternion:
        lift = _quaternion_lift(q)
        lifted = lift @ new_cov @ lift.T
        p[:, :] = 0.5 * (lifted + lifted.T)
    else:
        p[:, :] = new_cov
    return status, dropped


@njit(cache=True, nogil=True)
def import_estimate_arrays(
    full_quaternion: bool,
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    p: np.ndarray,
    aug_meta: np.ndarray,
    sensor_bias_map: np.ndarray,
    est_q: np.ndarray,
    est_kinds: np.ndarray,
    est_ids: np.ndarray,
    est_sizes: np.ndarray,
    est_mean: np.ndarray,
    est_cov: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Write an estimate into a filter state in place.

    Returns ``status`` per target block (0 copied, 1 kept) and ``dropped``
    per estimate block (true when the target has no such block).
    """
    return _import_blocks(
        full_quaternion, q, w, aug_state, p, aug_meta, sensor_bias_map,
        est_q, est_kinds, est_ids, est_sizes, est_mean, est_cov,
        np.ones(est_kinds.shape[0], dtype=np.bool_),
    )


@njit(cache=True, nogil=True)
def carry_estimate_arrays(
    src_full: bool,
    src_q: np.ndarray,
    src_w: np.ndarray,
    src_aug: np.ndarray,
    src_p: np.ndarray,
    src_meta: np.ndarray,
    src_map: np.ndarray,
    dst_full: bool,
    dst_q: np.ndarray,
    dst_w: np.ndarray,
    dst_aug: np.ndarray,
    dst_p: np.ndarray,
    dst_meta: np.ndarray,
    dst_map: np.ndarray,
) -> None:
    """Carry a live filter state into another filter's prior, in place.

    This is the estimator switch: export the source, then import into the
    target (which holds its prior) with the rules above. A source block whose
    covariance block has a non-finite entry (a QUEST or TRIAD attitude without
    a solution, or their rate block, which the switch marks as unknown) does
    not carry its covariance: the target keeps its prior there. The quaternion and rate means always carry.
    """
    eq, ek, ei, es, em, ec = export_estimate_arrays(
        src_full, src_q, src_w, src_aug, src_p, src_meta, src_map
    )
    valid = np.ones(ek.shape[0], dtype=np.bool_)
    start = 0
    for j in range(ek.shape[0]):
        stop = start + es[j]
        for a in range(start, stop):
            for b in range(start, stop):
                if not np.isfinite(ec[a, b]):
                    valid[j] = False
        start = stop
    # Cross terms of a valid block with an invalid one are not carried either.
    for a in range(ec.shape[0]):
        for b in range(ec.shape[1]):
            if not np.isfinite(ec[a, b]):
                ec[a, b] = 0.0
    _import_blocks(
        dst_full, dst_q, dst_w, dst_aug, dst_p, dst_meta, dst_map,
        eq, ek, ei, es, em, ec, valid,
    )


def _sensor_list(sensors: Any) -> list[Any] | None:
    if sensors is None:
        return None
    if hasattr(sensors, "sensors"):
        return list(sensors.sensors)
    return list(sensors)


def _numeric_state(estimator: Any, sensors: Any) -> tuple[np.ndarray, ...]:
    if not isinstance(estimator, AttitudeFilter):
        raise TypeError("Manual estimate handoff requires a recursive attitude filter")
    q, w, p, _ = estimator.prepare()
    if hasattr(estimator, "build_augmented_config"):
        sensor_list = _sensor_list(sensors)
        try:
            aug_state, _, aug_meta, bias_map, _ = estimator.build_augmented_config(sensor_list)
        except ValueError as exc:
            if sensor_list is None:
                raise ValueError(
                    f"{exc}; pass sensors= to name the estimated sensor bias blocks"
                ) from None
            raise
    else:
        aug_state = np.zeros(0, dtype=np.float64)
        aug_meta = np.zeros(8, dtype=np.int64)
        bias_map = np.full((0, 2), -1, dtype=np.int64)
    return q, w, aug_state, p, aug_meta, bias_map


def export_estimate(estimator: Any, sensors: Any = None) -> AttitudeEstimate:
    """Export the configured initial estimate of ``estimator``."""
    q, w, aug_state, p, aug_meta, bias_map = _numeric_state(estimator, sensors)
    return AttitudeEstimate.from_arrays(
        *export_estimate_arrays(
            estimator.COVARIANCE_SIZE == 7, q, w, aug_state, p, aug_meta, bias_map
        )
    )


def import_estimate(
    estimator: Any, estimate: AttitudeEstimate, sensors: Any = None
) -> tuple[Any, EstimateHandoffReport]:
    """Return a copy of ``estimator`` started from ``estimate`` and a report."""
    if not isinstance(estimate, AttitudeEstimate):
        estimate = AttitudeEstimate(
            estimate.quaternion, tuple(estimate.blocks), estimate.mean, estimate.covariance
        )
    q, w, aug_state, p, aug_meta, bias_map = _numeric_state(estimator, sensors)
    status, dropped = import_estimate_arrays(
        estimator.COVARIANCE_SIZE == 7,
        q,
        w,
        aug_state,
        p,
        aug_meta,
        bias_map,
        np.ascontiguousarray(estimate.quaternion),
        np.ascontiguousarray(estimate.kinds),
        np.ascontiguousarray(estimate.ids),
        np.ascontiguousarray(estimate.sizes),
        np.ascontiguousarray(estimate.mean),
        np.ascontiguousarray(estimate.covariance),
    )
    result = copy.copy(estimator)
    options = {
        name: getattr(estimator, name)
        for name in ("propagation", "inertia", "disturbance_torques", "control_noise")
    }
    # Re-run the shared validation on the new initial state.
    AttitudeEstimator.__init__(
        result, q, w, p, estimator.acceleration_psd, record=tuple(estimator.record)
    )
    # The copy keeps the process model options of the source.
    for name, value in options.items():
        setattr(result, name, value)
    if hasattr(estimator, "build_augmented_config"):
        n_bias = int(aug_meta[0])
        if n_bias > 0:
            result.initial_sensor_bias = aug_state[:n_bias].copy()
        if aug_meta[1]:
            result.initial_inertia = aug_state[aug_meta[2]:aug_meta[2] + 6].copy()
        if aug_meta[3]:
            result.initial_residual_dipole = aug_state[aug_meta[4]:aug_meta[4] + 3].copy()
        if aug_meta[5]:
            result.initial_external_torque = aug_state[aug_meta[6]:aug_meta[6] + 3].copy()
    kinds, ids, _, _ = estimate_layout(aug_meta, bias_map)
    target = [block_name(int(k), int(i)) for k, i in zip(kinds, ids)]
    report = EstimateHandoffReport(
        copied=tuple(name for name, s in zip(target, status) if s == 0),
        kept=tuple(name for name, s in zip(target, status) if s == 1),
        dropped=tuple(name for name, d in zip(estimate.names, dropped) if d),
    )
    return result, report
