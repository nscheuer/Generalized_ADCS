"""User-supplied attitude estimators for the Python simulation backend."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
from numba import config, njit, objmode, typed, types
from numba.extending import is_jitted

from GenADCS.backends.shared._runtime_spec import EST_CUSTOM

from .base import AttitudeEstimator
from GenADCS.backends.shared.simulationresult import estimator_log as log_fields

# Keep callbacks outside the sequential range used by built-in estimators.
CUSTOM_ESTIMATOR = EST_CUSTOM
_SYMMETRY_RTOL = 1e-10
_SYMMETRY_ATOL = 1e-12


class EstimatorInput(NamedTuple):
    """Snapshot of a sensor tick, excluding true attitude, rate and clean readings."""

    time_s: float
    dt: float
    readings: np.ndarray
    sensor_offsets: np.ndarray
    sensor_enabled: np.ndarray
    sensor_orientations: np.ndarray
    references: np.ndarray
    params: np.ndarray


EstimatorLaw = Callable[
    [EstimatorInput, np.ndarray, np.ndarray, np.ndarray, np.ndarray], None
]
_vector = types.float64[::1]
_matrix = types.float64[:, ::1]
_inputs = types.NamedTuple(
    (
        types.float64,
        types.float64,
        _vector,
        types.int64[::1],
        types.boolean[::1],
        _matrix,
        _matrix,
        _vector,
    ),
    EstimatorInput,
)
_signature = types.void(_inputs, _vector, _vector, _vector, _matrix)


class CustomEstimator(AttitudeEstimator):
    """Run a Numba-compatible estimator at each ADCS sensor tick.

    Define ``kernel(inputs, state, attitude, rate, covariance)`` to update the
    previous estimate in place and return None. The quaternion is scalar first,
    angular rates are in rad/s, and the 6x6 error covariance orders rotation
    before rate. Use ``from_python`` for an ordinary Python callable.

    Set ``validate_covariance=False`` only for a trusted filter. It skips
    symmetry and positive semidefiniteness checks after each update.
    Initial covariance and per-update finiteness checks always run.
    """

    DIAGNOSTIC_FIELDS = frozenset(
        (
            "estimated_attitude",
            "estimated_rate",
            "estimated_covariance",
            "estimated_attitude_covariance",
            "estimated_rate_covariance",
            "expected_reading_missing",
        )
    )

    @staticmethod
    @njit
    def _detached_kernel(inputs, state, attitude, rate, covariance):
        raise ValueError("Reattach the original CustomEstimator before replay")

    def __init__(
        self,
        kernel: EstimatorLaw,
        quaternion: np.ndarray,
        rate: np.ndarray,
        covariance: np.ndarray,
        *,
        params: Sequence[float] | np.ndarray = (),
        state_size: int = 0,
        validate_covariance: bool = True,
        record: tuple[str, ...] = (),
    ) -> None:
        # The user law owns the process model. No built-in process noise is applied.
        super().__init__(quaternion, rate, covariance, 0.0, record=record)
        # Also apply the posterior symmetry tolerance in the supplied units.
        if not np.allclose(
            self.covariance, self.covariance.T, rtol=_SYMMETRY_RTOL, atol=_SYMMETRY_ATOL
        ):
            raise ValueError("CustomEstimator covariance must be symmetric")
        if not isinstance(validate_covariance, (bool, np.bool_)):
            raise TypeError("validate_covariance must be a boolean")
        self.validate_covariance = bool(validate_covariance)
        if not callable(kernel):
            raise TypeError("CustomEstimator requires a callable kernel")
        if (
            isinstance(state_size, bool)
            or not isinstance(state_size, (int, np.integer))
            or state_size < 0
        ):
            raise ValueError("state_size must be a non-negative integer")
        self.state_size = int(state_size)
        self.params = np.array(params, dtype=np.float64, copy=True)
        if self.params.ndim != 1 or not np.all(np.isfinite(self.params)):
            raise ValueError("params must be a finite one-dimensional vector")
        self.kernel = kernel if is_jitted(kernel) else njit(boundscheck=True)(kernel)

    @classmethod
    def from_python(
        cls,
        callback: EstimatorLaw,
        quaternion: np.ndarray,
        rate: np.ndarray,
        covariance: np.ndarray,
        *,
        params: Sequence[float] | np.ndarray = (),
        state_size: int = 0,
        validate_covariance: bool = True,
        record: tuple[str, ...] = (),
    ) -> CustomEstimator:
        """Call regular Python only for the estimate update, keeping propagation compiled.

        Use the supplied state vector for memory that resets between runs.
        Python object attributes and closures retain their own lifetimes.
        The same ``validate_covariance`` option applies to both callback paths.
        """
        if not callable(callback):
            raise TypeError("CustomEstimator.from_python requires a callable")

        def invoke(inputs, state, attitude, rate, covariance):
            if callback(inputs, state, attitude, rate, covariance) is not None:
                raise TypeError(
                    "CustomEstimator callbacks must update in place and return None"
                )

        # Capture this callback only. A cached wrapper could retain another law.
        @njit
        def bridge(inputs, state, attitude, rate, covariance):
            with objmode():
                invoke(inputs, state, attitude, rate, covariance)

        return cls(
            bridge,
            quaternion,
            rate,
            covariance,
            params=params,
            state_size=state_size,
            validate_covariance=validate_covariance,
            record=record,
        )


class CustomEstimatorRuntime(NamedTuple):
    kernels: typed.List
    state: np.ndarray
    params: np.ndarray
    validate_covariance: bool


def prepare_custom_estimator(estimator: object) -> CustomEstimatorRuntime:
    """Keep one solver signature across user laws and built-ins, with fresh memory."""
    kernels = typed.List.empty_list(types.FunctionType(_signature))
    if not isinstance(estimator, CustomEstimator):
        return CustomEstimatorRuntime(kernels, np.empty(0), np.empty(0), True)
    kernel = estimator.kernel
    if kernel is CustomEstimator._detached_kernel:
        raise ValueError("Reattach the original CustomEstimator before replay")
    if not config.DISABLE_JIT:
        if _signature.args not in kernel.signatures:
            kernel.compile(_signature.args)
        if _signature not in kernel.nopython_signatures:
            raise TypeError(
                "CustomEstimator kernels must update in place and return None"
            )
        # The typed list stores a borrowed pointer. Its Python wrapper must
        # keep the dispatcher alive even if the estimator is released.
        kernels._kernel_owner = kernel
    kernels.append(kernel)
    return CustomEstimatorRuntime(
        kernels,
        np.zeros(estimator.state_size),
        estimator.params.copy(),
        estimator.validate_covariance,
    )


@njit(cache=True)
def step_custom_estimator(
    runtime: CustomEstimatorRuntime,
    time_s: float,
    dt: float,
    readings: np.ndarray,
    sensor_config: tuple[np.ndarray, ...],
    references: np.ndarray,
    q: np.ndarray,
    w: np.ndarray,
    covariance: np.ndarray,
    flags: int,
    diagnostics: np.ndarray,
    recover_invalid: bool = False,
) -> None:
    """Expose copies of measurement data and validate the posterior before feedback."""
    offsets = sensor_config[9]
    inputs = EstimatorInput(
        float(time_s),
        float(dt),
        readings.copy() if offsets.size else readings[:0].copy(),
        offsets.copy(),
        sensor_config[8].copy(),
        sensor_config[1].copy(),
        references.copy(),
        runtime.params.copy(),
    )
    result = runtime.kernels[0](inputs, runtime.state, q, w, covariance)
    if result is not None:
        raise TypeError("CustomEstimator kernels must update in place and return None")
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm == 0.0:
        if recover_invalid:
            q[:] = np.nan
            return
        raise ValueError("CustomEstimator quaternion must be finite and nonzero")
    q[:] /= norm
    if not np.all(np.isfinite(w)):
        if recover_invalid:
            q[:] = np.nan
            return
        raise ValueError("CustomEstimator rate must be finite")
    if covariance.shape != (6, 6) or not np.all(np.isfinite(covariance)):
        if recover_invalid:
            q[:] = np.nan
            return
        raise ValueError("CustomEstimator covariance must be a finite 6x6 matrix")
    if runtime.validate_covariance:
        if not np.allclose(
            covariance, covariance.T, rtol=_SYMMETRY_RTOL, atol=_SYMMETRY_ATOL
        ):
            if recover_invalid:
                q[:] = np.nan
                return
            raise ValueError("CustomEstimator covariance must be symmetric")
        if np.linalg.eigvalsh(covariance)[0] < -1e-12:
            if recover_invalid:
                q[:] = np.nan
                return
            raise ValueError("CustomEstimator covariance must be positive semidefinite")
    if flags & log_fields.LOG_ATTITUDE_COV:
        diagnostics[log_fields.DIAG_ATTITUDE_COV] = covariance[:3, :3].ravel()
    if flags & log_fields.LOG_RATE_COV:
        diagnostics[log_fields.DIAG_RATE_COV] = covariance[3:, 3:].ravel()
