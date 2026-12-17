"""User-supplied control laws for the compiled Python simulation loop."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, ClassVar, NamedTuple

import numpy as np
from numba import config, njit, objmode, typed, types
from numba.extending import is_jitted

from .controller import CTRL_CUSTOM, Controller


class ControllerInput(NamedTuple):
    """Snapshot at an ADCS tick, in SI units. Sensor offsets follow the sensor list."""

    time_s: float
    dt: float
    attitude: np.ndarray
    rate: np.ndarray
    goal_attitude: np.ndarray
    goal_rate: np.ndarray
    wheel_momenta: np.ndarray
    readings: np.ndarray
    sensor_offsets: np.ndarray
    wheel_axes: np.ndarray
    mtq_axes: np.ndarray
    wheel_max_torque: np.ndarray
    mtq_max_dipole: np.ndarray
    params: np.ndarray


# A common signature lets different user laws share the same compiled integrator,
# including when a mode switch selects another law during a simulation.
_vector = types.float64[::1]
_axes = types.float64[:, ::1]
_inputs = types.NamedTuple(
    (
        types.float64,
        types.float64,
        _vector,
        _vector,
        _vector,
        _vector,
        _vector,
        _vector,
        types.int64[::1],
        _axes,
        _axes,
        _vector,
        _vector,
        _vector,
    ),
    ControllerInput,
)
_signature = types.void(_inputs, _vector, _vector, _vector)


class CustomController(Controller):
    """Run a user-supplied control law at each active ADCS tick.

    Use ``CustomController(kernel)`` to compile the law with Numba, or
    ``CustomController.from_python(callback)`` to call ordinary Python while
    the surrounding simulation stays compiled.

    Define ``kernel(inputs, state, wheel_torque, magnetic_dipole)`` to fill the two
    zeroed command vectors in actuator order and return None. The state vector
    starts at zero on each run and each controller change. Inputs include the
    estimated attitude and rate when an estimator is configured, otherwise truth.
    Missing goals are NaNs. Commands are clipped to the enabled actuator limits.
    """

    kind: ClassVar[int] = CTRL_CUSTOM

    @staticmethod
    @njit
    def _detached_kernel(inputs, state, wheel_torque, magnetic_dipole):
        raise ValueError("Reattach the original CustomController before replay")

    def __init__(
        self,
        kernel: Callable[[ControllerInput, np.ndarray, np.ndarray, np.ndarray], None],
        params: Sequence[float] | np.ndarray = (),
        state_size: int = 0,
    ):
        if not callable(kernel):
            raise TypeError("CustomController requires a callable kernel")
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
        callback: Callable[[ControllerInput, np.ndarray, np.ndarray, np.ndarray], None],
        params: Sequence[float] | np.ndarray = (),
        state_size: int = 0,
    ) -> CustomController:
        """Call a regular Python function, bound method or callable object.

        Only ticks where this controller is active enter the interpreter.
        The simulator waits for the callback and propagates its exceptions.
        Keep per-run memory in ``state``. The callback object itself is reused.
        """
        if not callable(callback):
            raise TypeError("CustomController.from_python requires a callable")

        def invoke(inputs, state, wheel_torque, magnetic_dipole):
            if callback(inputs, state, wheel_torque, magnetic_dipole) is not None:
                raise TypeError(
                    "CustomController callbacks must write commands in place and return None"
                )

        # Each wrapper captures one callable. Do not cache or share it across laws.
        # The compiled dispatcher and built-ins never enter this block themselves.
        @njit
        def bridge(inputs, state, wheel_torque, magnetic_dipole):
            with objmode():
                invoke(inputs, state, wheel_torque, magnetic_dipole)

        return cls(bridge, params=params, state_size=state_size)

    def validate_sensors(self, sensors: Sequence[object]) -> None:
        """Override to enforce sensor requirements before propagation."""

    def to_params(self) -> np.ndarray:
        return self.params


class CustomRuntime(NamedTuple):
    kernels: typed.List
    indices: np.ndarray
    param_sizes: np.ndarray
    state_sizes: np.ndarray


def prepare_custom(controllers: Sequence[Controller]) -> CustomRuntime:
    """Compile once per law, retaining a numeric lookup from controller index."""
    kernels = typed.List.empty_list(types.FunctionType(_signature))
    owners: list[Any] = []
    indices = np.full(len(controllers), -1, dtype=np.int64)
    param_sizes = np.zeros(len(controllers), dtype=np.int64)
    state_sizes = np.zeros(len(controllers), dtype=np.int64)
    for i, controller in enumerate(controllers):
        if isinstance(controller, CustomController):
            kernel = controller.kernel
            if kernel is CustomController._detached_kernel:
                raise ValueError("Reattach the original CustomController before replay")
            if not config.DISABLE_JIT:
                if _signature.args not in kernel.signatures:
                    kernel.compile(_signature.args)
                if _signature not in kernel.nopython_signatures:
                    raise TypeError(
                        "CustomController kernels must write commands in place and return None"
                    )
                owners.append(kernel)
            indices[i] = len(kernels)
            kernels.append(kernel)
            param_sizes[i] = controller.params.size
            state_sizes[i] = controller.state_size
    # Numba stores borrowed function pointers. Keep the dispatchers on the
    # Python wrapper for the run, outside the compiled runtime signature.
    if owners:
        kernels._kernel_owners = owners
    return CustomRuntime(kernels, indices, param_sizes, state_sizes)


@njit(cache=True)
def _limit_commands(commands: np.ndarray, limits: np.ndarray) -> None:
    for i in range(commands.size):
        if not np.isfinite(commands[i]):
            raise ValueError("CustomController commands must be finite")
        commands[i] = min(limits[i], max(-limits[i], commands[i]))


@njit(cache=True)
def step_custom(
    idx,
    time_s,
    dt,
    q,
    omega,
    q_goal,
    w_goal,
    wheel_momenta,
    readings,
    sensor_offsets,
    runtime,
    work,
    wheel_commands,
    dipole_commands,
):
    """Keep user writes isolated from the plant, sensor logs and hardware limits."""
    custom = runtime.custom
    inputs = ControllerInput(
        float(time_s),
        float(dt),
        q.copy(),
        omega.copy(),
        q_goal.copy(),
        w_goal.copy(),
        wheel_momenta.copy(),
        readings.copy() if sensor_offsets.size else readings[:0].copy(),
        sensor_offsets.copy(),
        runtime.wheel_axes.copy(),
        runtime.mtq_axes.copy(),
        runtime.wheel_max_torque.copy(),
        runtime.mtq_max_dipole.copy(),
        runtime.params[idx, : custom.param_sizes[idx]].copy(),
    )
    wheel_commands[:] = 0.0
    dipole_commands[:] = 0.0
    state = work[: custom.state_sizes[idx]]
    result = custom.kernels[custom.indices[idx]](
        inputs, state, wheel_commands, dipole_commands
    )
    if result is not None:  # Also enforce the signature with NUMBA_DISABLE_JIT=1.
        raise TypeError(
            "CustomController kernels must write commands in place and return None"
        )
    _limit_commands(wheel_commands, runtime.wheel_max_torque)
    _limit_commands(dipole_commands, runtime.mtq_max_dipole)
