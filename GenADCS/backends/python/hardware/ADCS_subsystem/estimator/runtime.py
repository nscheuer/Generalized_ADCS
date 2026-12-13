"""Small numeric dispatch boundary shared by the compiled propagators."""

from typing import NamedTuple

import numpy as np
from numba import njit

from .attitude_estimator import (
    AttitudeBatchedUKF,
    AttitudeEKF,
    AttitudeEstimator,
    AttitudeMEKF,
    AttitudeQUEST,
    AttitudeSequentialSRUKF,
    AttitudeSequentialUKF,
    AttitudeTRIAD,
    AugmentedAttitudeMEKF,
    AugmentedAttitudeSRUKF,
    AugmentedAttitudeUKF,
)
from .attitude_estimator.attitude_batched_ukf import step as batched_ukf_step
from .attitude_estimator.attitude_determination import (
    determination_sensor_weights,
    step_determination,
)
from .attitude_estimator.attitude_ekf import step as ekf_step
from .attitude_estimator.attitude_mekf import step as mekf_step
from .attitude_estimator.attitude_mekf import step_with_diagnostics
from .attitude_estimator.attitude_sequential_srukf import step as srukf_step
from .attitude_estimator.attitude_sequential_ukf import step as ukf_step
from .attitude_estimator.augmented_attitude_mekf import step_augmented
from .attitude_estimator.augmented_attitude_srukf import step_augmented_srukf
from .attitude_estimator.augmented_attitude_ukf import step_augmented_ukf

# Compiled estimator kind opcodes, mirroring the controller kind constants.
EST_NONE = 0
EST_MEKF = 1
EST_EKF = 2
EST_UKF = 3
EST_SRUKF = 4
EST_BATCHED_UKF = 5
EST_AUGMENTED_MEKF = 6
EST_AUGMENTED_UKF = 7
EST_AUGMENTED_SRUKF = 8
EST_QUEST = 9
EST_TRIAD = 10


def prepare_estimator(
    estimator: AttitudeEstimator | None,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if estimator is None:
        return (
            EST_NONE,
            np.array([1.0, 0.0, 0.0, 0.0]),
            np.zeros(3),
            np.zeros((6, 6)),
            np.zeros((3, 3)),
        )
    if isinstance(estimator, AttitudeMEKF):
        return (1, *estimator.prepare())
    if isinstance(estimator, AttitudeEKF):
        return (2, *estimator.prepare())
    if isinstance(estimator, AttitudeSequentialUKF):
        return (3, *estimator.prepare())
    if isinstance(estimator, AttitudeSequentialSRUKF):
        return (4, *estimator.prepare())
    if isinstance(estimator, AttitudeBatchedUKF):
        return (5, *estimator.prepare())
    if isinstance(estimator, AugmentedAttitudeMEKF):
        return (6, *estimator.prepare())
    if isinstance(estimator, AugmentedAttitudeUKF):
        return (7, *estimator.prepare())
    if isinstance(estimator, AugmentedAttitudeSRUKF):
        return (8, *estimator.prepare())
    if isinstance(estimator, AttitudeQUEST):
        return (EST_QUEST, *estimator.prepare())
    if isinstance(estimator, AttitudeTRIAD):
        return (EST_TRIAD, *estimator.prepare())
    raise TypeError(f"unsupported estimator: {type(estimator).__name__}")


class EstimatorRuntime(NamedTuple):
    """Flat numeric representation of the estimators switchable at runtime."""

    kinds: np.ndarray
    quaternions: np.ndarray
    rates: np.ndarray
    covariances: np.ndarray
    psds: np.ndarray
    ukf_params: np.ndarray
    weights: np.ndarray


def _entry_ukf_params(estimator: AttitudeEstimator | None) -> np.ndarray:
    """``[alpha, beta, kappa, underweighting, no_reading]`` for one entry."""
    if isinstance(estimator, (AttitudeSequentialUKF, AttitudeSequentialSRUKF)):
        return np.append(
            estimator.ukf_params,
            [
                1.0 if estimator.fine_sensor_underweighting else 0.0,
                1.0 if estimator.fine_sensor_no_reading_update else 0.0,
            ],
        )
    if isinstance(
        estimator,
        (AttitudeBatchedUKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF),
    ):
        return np.append(estimator.ukf_params, [0.0, 0.0])
    return np.array([1.0, 2.0, 0.0, 0.0, 0.0], dtype=np.float64)


def _entry_determination_weights(
    estimator: AttitudeEstimator | None, sensor_count: int
) -> np.ndarray:
    """Per-sensor determination weights for one table entry.

    One weight per ADCS sensor, in sensor-list order: an ``AttitudeQUEST``
    built with ``weights`` must give exactly one per sensor; every other
    entry uses 1.0.
    """
    return determination_sensor_weights(estimator, sensor_count)


class EstimatorTable:
    """Registry that flattens ``AttitudeEstimator`` objects into Numba tables.

    Every entry must carry the same covariance size, fixed by the table: the
    subsystem estimator's own size when it exists (6x6 for a six-state filter,
    7x7 for the EKF, larger for augmented states) and 6x6 otherwise. A running
    simulation hot-switches estimators by copying a table row into the live
    state when the ADCS state machine changes mode, so the live buffers and
    the table rows must line up exactly. ``sensor_count`` is the number of
    ADCS sensors: each entry stores one determination weight per sensor.
    """

    def __init__(self, covariance_size: int = 6, sensor_count: int = 0) -> None:
        self.sensor_count: int = sensor_count
        self.kinds: list[int] = [EST_NONE]
        self.quaternions: list[np.ndarray] = [np.array([1.0, 0.0, 0.0, 0.0])]
        self.rates: list[np.ndarray] = [np.zeros(3)]
        self.covariances: list[np.ndarray] = [np.zeros((covariance_size, covariance_size))]
        self.psds: list[np.ndarray] = [np.zeros((3, 3))]
        self.ukf_params: list[np.ndarray] = [
            np.array([1.0, 2.0, 0.0, 0.0, 0.0])
        ]
        self.weights: list[np.ndarray] = [
            _entry_determination_weights(None, sensor_count)
        ]
        self.objects: list[AttitudeEstimator | None] = [None]
        self.covariance_size: int = covariance_size

    def register(self, estimator: AttitudeEstimator | None) -> int:
        if estimator is None:
            return 0
        if not isinstance(estimator, AttitudeEstimator):
            raise TypeError(f"unsupported estimator: {type(estimator).__name__}")
        kind, q, w, p, psd = prepare_estimator(estimator)
        weights = _entry_determination_weights(estimator, self.sensor_count)
        size = p.shape[0]
        if size != self.covariance_size:
            raise ValueError(
                f"{type(estimator).__name__} carries a {size}x{size} covariance; "
                "estimators switched at runtime must all share one covariance size "
                f"({self.covariance_size}x{self.covariance_size})"
            )
        idx = len(self.kinds)
        self.kinds.append(kind)
        self.quaternions.append(np.ascontiguousarray(q))
        self.rates.append(np.ascontiguousarray(w))
        self.covariances.append(np.ascontiguousarray(p))
        self.psds.append(np.ascontiguousarray(psd))
        self.ukf_params.append(_entry_ukf_params(estimator))
        self.weights.append(weights)
        self.objects.append(estimator)
        return idx

    def to_runtime(self) -> EstimatorRuntime:
        return EstimatorRuntime(
            kinds=np.asarray(self.kinds, dtype=np.int64),
            quaternions=np.ascontiguousarray(np.vstack(self.quaternions)),
            rates=np.ascontiguousarray(np.vstack(self.rates)),
            covariances=np.ascontiguousarray(np.stack(self.covariances)),
            psds=np.ascontiguousarray(np.stack(self.psds)),
            ukf_params=np.ascontiguousarray(np.vstack(self.ukf_params)),
            weights=np.ascontiguousarray(np.vstack(self.weights)),
        )


@njit(cache=True)
def switch_estimator(
    est_idx: int,
    est_work: np.ndarray,
    est_rt: EstimatorRuntime,
    q: np.ndarray,
    w: np.ndarray,
    p: np.ndarray,
    psd: np.ndarray,
    reset: bool = False,
) -> int:
    """Load table entry ``est_idx`` into the live state when it changed.

    ``est_work`` remembers the loaded entry between calls, so repeated ticks
    with the same entry copy nothing. On the initial load (``est_work[0] < 0``)
    or when ``reset`` is true, the entry's initial quaternion and rate are
    copied; otherwise the live ``q`` and ``w`` are preserved to warm-start the
    new estimator while resetting ``p`` and ``psd``. Returns the entry's kind.
    """
    if est_idx != est_work[0]:
        if reset or est_work[0] < 0:
            q[:] = est_rt.quaternions[est_idx]
            w[:] = est_rt.rates[est_idx]
        p[:, :] = est_rt.covariances[est_idx]
        psd[:] = est_rt.psds[est_idx]
        est_work[0] = est_idx
    return est_rt.kinds[est_idx]


def prepare_augmented_estimator(
    estimator: AttitudeEstimator | None,
    sensors: tuple[object, ...] | list[object] | None = None,
    satellite_inertia: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(
        estimator,
        (AugmentedAttitudeMEKF, AugmentedAttitudeUKF, AugmentedAttitudeSRUKF),
    ):
        return estimator.build_augmented_config(sensors, satellite_inertia)
    return (
        np.zeros(0, dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        np.zeros(8, dtype=np.int64),
        np.full((len(sensors) if sensors is not None else 0, 2), -1, dtype=np.int64),
        np.eye(3, dtype=np.float64),
    )


def prepare_ukf_params(estimator: AttitudeEstimator | None) -> np.ndarray:
    """Return ``[alpha, beta, kappa]`` for the compiled loops.

    The sequential UKF and SRUKF append a fourth entry, 1.0 when
    ``fine_sensor_underweighting`` is on and 0.0 when it is off, and a fifth,
    1.0 when ``fine_sensor_no_reading_update`` is on and 0.0 when it is off.
    """
    if isinstance(estimator, (AttitudeSequentialUKF, AttitudeSequentialSRUKF)):
        return np.append(
            estimator.ukf_params,
            [
                1.0 if estimator.fine_sensor_underweighting else 0.0,
                1.0 if estimator.fine_sensor_no_reading_update else 0.0,
            ],
        )
    if isinstance(
        estimator,
        (
            AttitudeBatchedUKF,
            AugmentedAttitudeUKF,
            AugmentedAttitudeSRUKF,
        ),
    ):
        return estimator.ukf_params.copy()
    return np.array([1.0, 2.0, 0.0], dtype=np.float64)


def prepare_determination_weights(
    estimator: AttitudeEstimator | None, sensor_count: int
) -> np.ndarray:
    """Return the per-sensor weight row for one attached estimator.

    Mirrors the row an ``EstimatorTable`` entry stores, for the
    attached-estimator path that has no table (see
    ``_entry_determination_weights``).
    """
    return _entry_determination_weights(estimator, sensor_count)


@njit(cache=True)
def update_estimator(
    kind: int,
    q: np.ndarray,
    w: np.ndarray,
    covariance: np.ndarray,
    acceleration_psd: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    flags: int = 0,
    truth_q: np.ndarray | None = None,
    truth_w: np.ndarray | None = None,
    diagnostics: np.ndarray | None = None,
    references=None,
    ukf_params: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> None:
    if kind == 1:
        if flags & 1020:
            if truth_q is None or truth_w is None or diagnostics is None:
                raise ValueError("diagnostic updates require truth state and storage")
            q_new, w_new, p_new = step_with_diagnostics(
                q,
                w,
                covariance,
                acceleration_psd,
                dt,
                readings,
                sensor_config,
                flags,
                truth_q,
                truth_w,
                diagnostics, references,
            )
        else:
            q_new, w_new, p_new = mekf_step(
                q, w, covariance, acceleration_psd, dt, readings, sensor_config, references=references
            )
        q[:] = q_new
        w[:] = w_new
        covariance[:, :] = p_new
    elif kind == 2:
        if flags & 1020:
            if truth_q is None or truth_w is None or diagnostics is None:
                raise ValueError("diagnostic updates require truth state and storage")
            q_new, w_new, p_new = ekf_step(
                q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                flags, truth_q, truth_w, diagnostics, references,
            )
        else:
            q_new, w_new, p_new = ekf_step(
                q, w, covariance, acceleration_psd, dt, readings, sensor_config, references=references
            )
        q[:] = q_new
        w[:] = w_new
        covariance[:, :] = p_new
    elif kind == 3:
        alpha = ukf_params[0] if ukf_params is not None else 1.0
        beta = ukf_params[1] if ukf_params is not None else 2.0
        kappa = ukf_params[2] if ukf_params is not None else 0.0
        underweighting = False
        if ukf_params is not None:
            if ukf_params.size > 3:
                underweighting = ukf_params[3] != 0.0
        # The no-reading update needs the estimator switch and a lit Sun
        # (row 3 of the references from attitude_references()).
        no_reading = (
            ukf_params is not None and ukf_params.size > 4 and ukf_params[4] != 0.0
        )
        sun_lit = (
            references is not None
            and references.shape[0] > 3
            and references[3, 0] > 0.0
        )
        if flags & 1020:
            if truth_q is None or truth_w is None or diagnostics is None:
                raise ValueError("diagnostic updates require truth state and storage")
            q_new, w_new, p_new = ukf_step(
                q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                flags, truth_q, truth_w, diagnostics, references, alpha, beta, kappa,
                underweighting, no_reading, sun_lit,
            )
        else:
            q_new, w_new, p_new = ukf_step(
                q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                references=references, alpha=alpha, beta=beta, kappa=kappa,
                fine_sensor_underweighting=underweighting,
                no_reading_update=no_reading, sun_lit=sun_lit,
            )
        q[:] = q_new
        w[:] = w_new
        covariance[:, :] = p_new
    elif kind == 4:
        alpha = ukf_params[0] if ukf_params is not None else 1.0
        beta = ukf_params[1] if ukf_params is not None else 2.0
        kappa = ukf_params[2] if ukf_params is not None else 0.0
        underweighting = False
        if ukf_params is not None:
            if ukf_params.size > 3:
                underweighting = ukf_params[3] != 0.0
        # The no-reading update needs the estimator switch and a lit Sun
        # (row 3 of the references from attitude_references()).
        no_reading = (
            ukf_params is not None and ukf_params.size > 4 and ukf_params[4] != 0.0
        )
        sun_lit = (
            references is not None
            and references.shape[0] > 3
            and references[3, 0] > 0.0
        )
        if flags & 1020:
            if truth_q is None or truth_w is None or diagnostics is None:
                raise ValueError("diagnostic updates require truth state and storage")
            q_new, w_new, p_new = srukf_step(
                q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                flags, truth_q, truth_w, diagnostics, references, alpha, beta, kappa,
                underweighting, no_reading, sun_lit,
            )
        else:
            q_new, w_new, p_new = srukf_step(
                q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                references=references, alpha=alpha, beta=beta, kappa=kappa,
                fine_sensor_underweighting=underweighting,
                no_reading_update=no_reading, sun_lit=sun_lit,
            )
        q[:] = q_new
        w[:] = w_new
        covariance[:, :] = p_new
    elif kind == 5:
        alpha = ukf_params[0] if ukf_params is not None else 1.0
        beta = ukf_params[1] if ukf_params is not None else 2.0
        kappa = ukf_params[2] if ukf_params is not None else 0.0
        if flags & 1020:
            if truth_q is None or truth_w is None or diagnostics is None:
                raise ValueError("diagnostic updates require truth state and storage")
            q_new, w_new, p_new = batched_ukf_step(
                q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                flags, truth_q, truth_w, diagnostics, references, alpha, beta, kappa,
            )
        else:
            q_new, w_new, p_new = batched_ukf_step(
                q, w, covariance, acceleration_psd, dt, readings, sensor_config,
                references=references, alpha=alpha, beta=beta, kappa=kappa,
            )
        q[:] = q_new
        w[:] = w_new
        covariance[:, :] = p_new
    elif kind == EST_QUEST or kind == EST_TRIAD:
        # Non-recursive: re-resolve attitude from this tick's directions and
        # hold the previous estimate when a determination is not available.
        # The step also writes the attitude covariance (NaN without a
        # solution) into the top-left block of ``covariance``.
        if references is None:
            return
        if weights is None:
            weights = np.ones(0)
        q_new, w_new, _ = step_determination(
            kind, q, w, covariance, readings, sensor_config, references, weights
        )
        q[:] = q_new
        w[:] = w_new
        if diagnostics is not None:
            # The attitude and rate blocks, as the filters record them.
            if flags & 4:
                diagnostics[35:44] = covariance[:3, :3].ravel()
            if flags & 8:
                diagnostics[44:53] = covariance[3:6, 3:6].ravel()
    else:
        raise ValueError("unsupported estimator kind")


@njit(cache=True)
def update_augmented_estimator(
    q: np.ndarray,
    w: np.ndarray,
    aug_state: np.ndarray,
    covariance: np.ndarray,
    acceleration_psd: np.ndarray,
    aug_psd: np.ndarray,
    aug_meta: np.ndarray,
    sensor_bias_map: np.ndarray,
    nominal_inertia: np.ndarray,
    applied_torque: np.ndarray,
    wheel_momentum: np.ndarray,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    references=None,
    estimator_kind: int = 6,
    ukf_params: np.ndarray | None = None,
) -> None:
    if estimator_kind == 7:
        alpha = ukf_params[0] if ukf_params is not None else 1.0
        beta = ukf_params[1] if ukf_params is not None else 2.0
        kappa = ukf_params[2] if ukf_params is not None else 0.0
        q_new, w_new, aug_new, p_new = step_augmented_ukf(
            q,
            w,
            aug_state,
            covariance,
            acceleration_psd,
            aug_psd,
            aug_meta,
            sensor_bias_map,
            nominal_inertia,
            applied_torque,
            wheel_momentum,
            dt,
            readings,
            sensor_config,
            references=references,
            alpha=alpha,
            beta=beta,
            kappa=kappa,
        )
    elif estimator_kind == 8:
        alpha = ukf_params[0] if ukf_params is not None else 1.0
        beta = ukf_params[1] if ukf_params is not None else 2.0
        kappa = ukf_params[2] if ukf_params is not None else 0.0
        q_new, w_new, aug_new, p_new = step_augmented_srukf(
            q,
            w,
            aug_state,
            covariance,
            acceleration_psd,
            aug_psd,
            aug_meta,
            sensor_bias_map,
            nominal_inertia,
            applied_torque,
            wheel_momentum,
            dt,
            readings,
            sensor_config,
            references=references,
            alpha=alpha,
            beta=beta,
            kappa=kappa,
        )
    else:
        q_new, w_new, aug_new, p_new = step_augmented(
            q,
            w,
            aug_state,
            covariance,
            acceleration_psd,
            aug_psd,
            aug_meta,
            sensor_bias_map,
            nominal_inertia,
            applied_torque,
            wheel_momentum,
            dt,
            readings,
            sensor_config,
            references=references,
        )
    q[:] = q_new
    w[:] = w_new
    aug_state[:] = aug_new
    covariance[:, :] = p_new
