"""User-supplied control laws for the compiled Python simulation loop."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from enum import IntEnum
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
from numba import config, njit, objmode, typed, types
from numba.extending import is_jitted

from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)

from .controller import CTRL_CUSTOM, Controller

if TYPE_CHECKING:
    from .runtime import ControllerRuntime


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


class PointingKind(IntEnum):
    """The primary constraint specified by a goal."""

    NONE = 0
    ATTITUDE = 1
    DIRECTION = 2


class PointingReference(NamedTuple):
    """Goal at one ADCS tick. A direction goal also supplies an attitude.

    The quaternion maps inertial axes to goal axes. Rates are in rad/s in
    the goal frame. Missing quantities are NaN. Treat all arrays as read-only.
    """

    kind: PointingKind
    goal_attitude: np.ndarray
    goal_rate: np.ndarray
    target_i: np.ndarray
    derivative_i: np.ndarray
    boresight_b: np.ndarray
    constrain_roll: bool


@njit(cache=True, nogil=True)
def pointing_reference(
    q_goal: np.ndarray, w_goal: np.ndarray, goal_axis: tuple[float, float, float], roll: int
) -> PointingReference:
    """Attach a sightline only when the goal specifies a primary body axis."""
    has_attitude = np.all(np.isfinite(q_goal))
    if roll < 0 or not has_attitude:
        return PointingReference(
            PointingKind.ATTITUDE if has_attitude else PointingKind.NONE,
            q_goal,
            w_goal,
            np.full(3, np.nan),
            np.full(3, np.nan),
            np.full(3, np.nan),
            False,
        )
    axis = np.asarray(goal_axis)
    to_inertial = quaternion_to_dcm(q_goal).T
    derivative = np.full(3, np.nan)
    if np.all(np.isfinite(w_goal)):
        derivative = to_inertial @ np.cross(w_goal, axis)
    return PointingReference(
        PointingKind.DIRECTION, q_goal, w_goal, to_inertial @ axis, derivative, axis, roll == 1
    )


_ControllerLaw = Callable[[ControllerInput, np.ndarray, np.ndarray, np.ndarray], None]
_PointingLaw = Callable[
    [ControllerInput, np.ndarray, np.ndarray, np.ndarray, PointingReference], None
]


# A signature per callback form lets different laws share the compiled integrator,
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
_reference = types.NamedTuple(
    (
        types.IntEnumMember(PointingKind, types.int64),
        _vector,
        _vector,
        _vector,
        _vector,
        _vector,
        types.boolean,
    ),
    PointingReference,
)
_pointing_signature = types.void(_inputs, _vector, _vector, _vector, _reference)


class CustomController(Controller):
    """Run a user-supplied control law at each active ADCS tick.

    Use ``CustomController(kernel)`` to compile the law with Numba, or
    ``CustomController.from_python(callback)`` to call ordinary Python while
    the surrounding simulation stays compiled.

    Define ``kernel(inputs, state, wheel_torque, magnetic_dipole)`` to fill the two
    zeroed command vectors in actuator order and return None. The state vector
    starts at zero on each run and each controller change. Attitude and rate
    use their selected onboard sources. Both default to estimates. To supply
    the simulated value for either one, explicitly select its ideal input.
    Missing goals are NaNs. Commands are clipped to the enabled actuator limits.
    Set ``with_pointing=True`` to receive a fifth argument, a ``PointingReference``
    with the active attitude, rate and any primary direction.
    """

    kind: ClassVar[int] = CTRL_CUSTOM

    @staticmethod
    @njit(cache=True, nogil=True)
    def _detached_kernel(inputs, state, wheel_torque, magnetic_dipole):
        raise ValueError("Reattach the original CustomController before replay")

    def __init__(
        self,
        kernel: _ControllerLaw | _PointingLaw,
        params: Sequence[float] | np.ndarray = (),
        state_size: int = 0,
        *,
        with_pointing: bool = False,
    ):
        if not callable(kernel):
            raise TypeError("CustomController requires a callable kernel")
        if (
            isinstance(state_size, bool)
            or not isinstance(state_size, (int, np.integer))
            or state_size < 0
        ):
            raise ValueError("state_size must be a non-negative integer")
        if type(with_pointing) is not bool:
            raise TypeError("with_pointing must be a bool")
        self.with_pointing = with_pointing
        self.state_size = int(state_size)
        self.params = np.array(params, dtype=np.float64, copy=True)
        if self.params.ndim != 1 or not np.all(np.isfinite(self.params)):
            raise ValueError("params must be a finite one-dimensional vector")
        self.kernel = kernel if is_jitted(kernel) else njit(boundscheck=True)(kernel)

    @classmethod
    def from_python(
        cls,
        callback: _ControllerLaw | _PointingLaw,
        params: Sequence[float] | np.ndarray = (),
        state_size: int = 0,
        *,
        with_pointing: bool = False,
    ) -> CustomController:
        """Call a regular Python function, bound method or callable object.

        Only ticks where this controller is active enter the interpreter.
        The simulator waits for the callback and propagates its exceptions.
        Keep per-run memory in ``state``. The callback object itself is reused.
        """
        if not callable(callback):
            raise TypeError("CustomController.from_python requires a callable")

        def invoke(*args: Any) -> None:
            if callback(*args) is not None:
                raise TypeError(
                    "CustomController callbacks must write commands in place and return None"
                )

        # Each wrapper captures one callable. Do not cache or share it across laws.
        # The compiled dispatcher and built-ins never enter this block themselves.
        @njit
        def bridge(
            inputs: ControllerInput,
            state: np.ndarray,
            wheel_torque: np.ndarray,
            magnetic_dipole: np.ndarray,
        ) -> None:
            with objmode():
                invoke(inputs, state, wheel_torque, magnetic_dipole)

        @njit
        def pointing_bridge(
            inputs: ControllerInput,
            state: np.ndarray,
            wheel_torque: np.ndarray,
            magnetic_dipole: np.ndarray,
            reference: PointingReference,
        ) -> None:
            with objmode():
                invoke(inputs, state, wheel_torque, magnetic_dipole, reference)

        return cls(
            pointing_bridge if with_pointing else bridge,
            params=params,
            state_size=state_size,
            with_pointing=with_pointing,
        )

    def validate_sensors(self, sensors: Sequence[object]) -> None:
        """Override to enforce sensor requirements before propagation."""

    def to_params(self) -> np.ndarray:
        return self.params


class CustomRuntime(NamedTuple):
    kernels: list[_ControllerLaw]
    pointing_kernels: list[_PointingLaw]
    with_pointing: np.ndarray
    indices: np.ndarray
    param_sizes: np.ndarray
    state_sizes: np.ndarray


def prepare_custom(controllers: Sequence[Controller]) -> CustomRuntime:
    """Compile once per law, retaining a numeric lookup from controller index."""
    kernels = typed.List.empty_list(types.FunctionType(_signature))
    pointing_kernels = typed.List.empty_list(types.FunctionType(_pointing_signature))
    owners: list[Any] = []
    pointing_owners: list[Any] = []
    with_pointing = np.zeros(len(controllers), dtype=np.bool_)
    indices = np.full(len(controllers), -1, dtype=np.int64)
    param_sizes = np.zeros(len(controllers), dtype=np.int64)
    state_sizes = np.zeros(len(controllers), dtype=np.int64)
    for i, controller in enumerate(controllers):
        if isinstance(controller, CustomController):
            kernel: Any = controller.kernel
            if kernel is CustomController._detached_kernel:
                raise ValueError("Reattach the original CustomController before replay")
            with_pointing[i] = controller.with_pointing
            laws = pointing_kernels if controller.with_pointing else kernels
            signature: Any = _pointing_signature if controller.with_pointing else _signature
            if not config.DISABLE_JIT:
                if signature.args not in kernel.signatures:
                    kernel.compile(signature.args)
                if signature not in kernel.nopython_signatures:
                    raise TypeError(
                        "CustomController kernels must write commands in place and return None"
                    )
                (pointing_owners if controller.with_pointing else owners).append(kernel)
            indices[i] = len(laws)
            laws.append(kernel)
            param_sizes[i] = controller.params.size
            state_sizes[i] = controller.state_size
    # Keep the dispatchers alive as long as their borrowed callback pointers.
    if owners:
        kernels._kernel_owners = owners
    if pointing_owners:
        pointing_kernels._kernel_owners = pointing_owners
    return CustomRuntime(
        kernels, pointing_kernels, with_pointing, indices, param_sizes, state_sizes
    )


@njit(cache=True, nogil=True)
def _limit_commands(commands: np.ndarray, limits: np.ndarray) -> None:
    for i in range(commands.size):
        if not np.isfinite(commands[i]):
            raise ValueError("CustomController commands must be finite")
        commands[i] = min(limits[i], max(-limits[i], commands[i]))


@njit(cache=True, nogil=True)
def step_custom(
    idx: int,
    time_s,
    dt,
    q,
    omega,
    q_goal: np.ndarray,
    w_goal: np.ndarray,
    wheel_momenta,
    readings,
    sensor_offsets,
    runtime: ControllerRuntime,
    work: np.ndarray,
    wheel_commands: np.ndarray,
    dipole_commands: np.ndarray,
    goal_axis: tuple[float, float, float],
    roll: int,
):
    """Keep user writes isolated from the plant, sensor logs and hardware limits."""
    custom: CustomRuntime = runtime.custom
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
    law = int(custom.indices[idx])
    if custom.with_pointing[idx]:
        # Reuse the detached inputs so a callback never receives the live goal arrays.
        reference = pointing_reference(inputs.goal_attitude, inputs.goal_rate, goal_axis, roll)
        result = custom.pointing_kernels[law](
            inputs, state, wheel_commands, dipole_commands, reference
        )
    else:
        result = custom.kernels[law](inputs, state, wheel_commands, dipole_commands)
    if result is not None:  # Also enforce the signature with NUMBA_DISABLE_JIT=1.
        raise TypeError(
            "CustomController kernels must write commands in place and return None"
        )
    _limit_commands(wheel_commands, runtime.wheel_max_torque)
    _limit_commands(dipole_commands, runtime.mtq_max_dipole)
