"""Thin numeric dispatch boundary for compiled ADCS controllers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numba import njit

from .attitude_controller import AttitudeController
from .attitude_controller import step as attitude_step
from .bcross import step as bcross_step
from .bdot import step as bdot_step
from .controller import (
    CTRL_ATTITUDE,
    CTRL_BCROSS,
    CTRL_BDOT,
    CTRL_LOVERA,
    CTRL_NONE,
    CTRL_SUNMAGSPIN,
    CTRL_WISNIEWSKI,
    Controller,
    NoController,
)
from .lovera import Lovera
from .lovera import step as lovera_step
from .sunmagspin import SunMagSpin
from .sunmagspin import step as sunmagspin_step
from .wisniewski import Wisniewski
from .wisniewski import step as wisniewski_step

if TYPE_CHECKING:
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
        SensorConfig,
    )

_CTRL_PARAM_WIDTH = 8


class ControllerTable:
    """Registry that flattens ``Controller`` objects into Numba-ready tables."""

    def __init__(self) -> None:
        self.kinds: list[int] = [CTRL_NONE]
        self.params: list[np.ndarray] = [np.zeros(_CTRL_PARAM_WIDTH, dtype=np.float64)]
        self.kp: list[np.ndarray] = [np.zeros((3, 3), dtype=np.float64)]
        self.kd: list[np.ndarray] = [np.zeros((3, 3), dtype=np.float64)]
        self.objects: list[Controller] = [NoController()]

    def register(self, controller: Controller | None) -> int:
        if controller is None or isinstance(controller, NoController):
            return 0
        if not isinstance(controller, Controller):
            raise TypeError(f"unsupported controller: {type(controller).__name__}")
        p = np.zeros(_CTRL_PARAM_WIDTH, dtype=np.float64)
        raw = controller.to_params()
        p[: raw.size] = raw
        if isinstance(controller, AttitudeController):
            kp_mat, kd_mat = controller.feedback.to_matrices()
        elif isinstance(controller, (Lovera, Wisniewski)):
            kp_mat = controller._kp_mat.copy()
            kd_mat = controller._kd_mat.copy()
        else:
            kp_mat = np.zeros((3, 3), dtype=np.float64)
            kd_mat = np.zeros((3, 3), dtype=np.float64)
        idx = len(self.kinds)
        self.kinds.append(int(controller.kind))
        self.params.append(p)
        self.kp.append(kp_mat)
        self.kd.append(kd_mat)
        self.objects.append(controller)
        return idx


class ControllerRuntime(NamedTuple):
    """Flat numeric representation of registered controllers and actuators."""

    enabled: bool
    kinds: np.ndarray
    params: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    mtq_axes: np.ndarray
    mtq_max_dipole: np.ndarray
    wheel_axes: np.ndarray
    wheel_max_torque: np.ndarray
    a_pinv: np.ndarray
    null_basis: np.ndarray
    null_proj: np.ndarray
    total_inertia: np.ndarray
    bus_inertia: np.ndarray


def prepare_controllers(
    controllers: Sequence[Controller | None],
    sensors: Sequence[object],
    mtq_axes: np.ndarray,
    mtq_max_dipole: np.ndarray,
    table: ControllerTable | None = None,
    wheel_axes: np.ndarray | None = None,
    wheel_max_torque: np.ndarray | None = None,
    total_inertia: np.ndarray | None = None,
    bus_inertia: np.ndarray | None = None,
) -> ControllerRuntime:
    """Validate sensor requirements, precompute allocation matrices, and compile tables."""
    if table is None:
        table = ControllerTable()
    for ctrl in controllers:
        table.register(ctrl)
    for ctrl in table.objects:
        ctrl.validate_sensors(sensors)
    enabled = any(k != CTRL_NONE for k in table.kinds)

    w_axes = (
        np.ascontiguousarray(wheel_axes, dtype=np.float64)
        if wheel_axes is not None
        else np.zeros((0, 3), dtype=np.float64)
    )
    w_max_t = (
        np.ascontiguousarray(wheel_max_torque, dtype=np.float64)
        if wheel_max_torque is not None
        else np.zeros(0, dtype=np.float64)
    )
    n_w = w_axes.shape[0]
    if n_w > 0:
        a_mat = w_axes.T  # (3, n_w)
        a_pinv = np.ascontiguousarray(np.linalg.pinv(a_mat), dtype=np.float64)
        null_proj = np.ascontiguousarray(np.eye(n_w) - a_pinv @ a_mat, dtype=np.float64)
        _, s, vh = np.linalg.svd(a_mat, full_matrices=True)
        rank = int(np.sum(s > 1e-12))
        null_basis = np.ascontiguousarray(vh[rank:].T, dtype=np.float64)
    else:
        a_pinv = np.zeros((0, 3), dtype=np.float64)
        null_proj = np.zeros((0, 0), dtype=np.float64)
        null_basis = np.zeros((0, 0), dtype=np.float64)

    t_iner = (
        np.ascontiguousarray(total_inertia, dtype=np.float64)
        if total_inertia is not None
        else np.eye(3, dtype=np.float64)
    )
    b_iner = (
        np.ascontiguousarray(bus_inertia, dtype=np.float64)
        if bus_inertia is not None
        else t_iner
    )

    return ControllerRuntime(
        enabled=enabled,
        kinds=np.asarray(table.kinds, dtype=np.int64),
        params=np.vstack(table.params),
        kp=np.stack(table.kp),
        kd=np.stack(table.kd),
        mtq_axes=np.ascontiguousarray(mtq_axes, dtype=np.float64),
        mtq_max_dipole=np.ascontiguousarray(mtq_max_dipole, dtype=np.float64),
        wheel_axes=w_axes,
        wheel_max_torque=w_max_t,
        a_pinv=a_pinv,
        null_basis=null_basis,
        null_proj=null_proj,
        total_inertia=t_iner,
        bus_inertia=b_iner,
    )


def init_controller_work() -> np.ndarray:
    """Allocate mutable controller state ``[prev_b(3), has_prev_b]``."""
    return np.zeros(4, dtype=np.float64)


@njit(cache=True)
def sync_actuator_enable(
    rw_enabled: np.ndarray,
    mtq_enabled: np.ndarray,
    base_wheel_max: np.ndarray,
    base_mtq_max: np.ndarray,
    ctrl_rt: ControllerRuntime,
    wheel_commands: np.ndarray,
    dipole_commands: np.ndarray,
) -> None:
    """Update effective actuator limits, wheel allocation matrices, and zero disabled commands."""
    for i in range(mtq_enabled.size):
        if mtq_enabled[i]:
            ctrl_rt.mtq_max_dipole[i] = base_mtq_max[i]
        else:
            ctrl_rt.mtq_max_dipole[i] = 0.0
            dipole_commands[i] = 0.0

    n_w = rw_enabled.size
    if n_w == 0:
        return
    active_wheels = 0
    for i in range(n_w):
        if rw_enabled[i]:
            ctrl_rt.wheel_max_torque[i] = base_wheel_max[i]
            active_wheels += 1
        else:
            ctrl_rt.wheel_max_torque[i] = 0.0
            wheel_commands[i] = 0.0

    if active_wheels == 0:
        ctrl_rt.a_pinv[:] = 0.0
        ctrl_rt.null_proj[:] = 0.0
        if ctrl_rt.null_basis.size > 0:
            ctrl_rt.null_basis[:] = 0.0
        return

    a_mat = np.zeros((3, n_w), dtype=np.float64)
    for i in range(n_w):
        if rw_enabled[i]:
            a_mat[:, i] = ctrl_rt.wheel_axes[i]
    a_pinv = np.linalg.pinv(a_mat)
    ctrl_rt.a_pinv[:] = a_pinv
    ctrl_rt.null_proj[:] = np.eye(n_w) - a_pinv @ a_mat
    if ctrl_rt.null_basis.shape[1] > 0:
        ctrl_rt.null_basis[:] = 0.0
        _, s, vh = np.linalg.svd(a_mat, full_matrices=True)
        rank = 0
        for i in range(s.size):
            if s[i] > 1e-12:
                rank += 1
        cols = ctrl_rt.null_basis.shape[1]
        avail = n_w - rank
        take = cols if avail > cols else avail
        for c in range(take):
            for r in range(n_w):
                if rw_enabled[r]:
                    ctrl_rt.null_basis[r, c] = vh[rank + c, r]


@njit(cache=True)
def step_controller(
    ctrl_idx: int,
    dt_ctrl: float,
    q: np.ndarray,
    omega: np.ndarray,
    q_goal: np.ndarray,
    w_goal: np.ndarray,
    wheel_momenta: np.ndarray,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    ctrl_rt: ControllerRuntime,
    ctrl_work: np.ndarray,
    wheel_commands: np.ndarray,
    dipole_commands: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dispatch to the compiled control law for ``ctrl_idx``."""
    kind = ctrl_rt.kinds[ctrl_idx]
    nan_q = np.full(4, np.nan, dtype=np.float64)
    nan_3 = np.full(3, np.nan, dtype=np.float64)

    if kind == CTRL_NONE:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        return nan_3, nan_q, nan_3, nan_3

    if kind == CTRL_BDOT:
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        if dipole_commands.size > 0:
            bdot_step(
                ctrl_rt.params[ctrl_idx, 0],
                dt_ctrl,
                readings,
                sensor_config,
                ctrl_rt.mtq_axes,
                ctrl_rt.mtq_max_dipole,
                ctrl_work,
                dipole_commands,
            )
        return nan_3, nan_q, nan_3, nan_3

    if kind == CTRL_BCROSS:
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        if dipole_commands.size > 0:
            bcross_step(
                ctrl_rt.params[ctrl_idx, 0],
                readings,
                sensor_config,
                ctrl_rt.mtq_axes,
                ctrl_rt.mtq_max_dipole,
                dipole_commands,
            )
        return nan_3, nan_q, nan_3, nan_3

    if kind == CTRL_LOVERA:
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        if dipole_commands.size > 0:
            tau_des = lovera_step(
                q,
                omega,
                q_goal,
                w_goal,
                ctrl_rt.kp[ctrl_idx],
                ctrl_rt.kd[ctrl_idx],
                ctrl_rt.params[ctrl_idx, 0],
                readings,
                sensor_config,
                ctrl_rt.mtq_axes,
                ctrl_rt.mtq_max_dipole,
                dipole_commands,
            )
            return nan_3, q_goal, w_goal, tau_des
        return nan_3, q_goal, w_goal, nan_3

    if kind == CTRL_WISNIEWSKI:
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        if dipole_commands.size > 0:
            tau_des = wisniewski_step(
                q,
                omega,
                q_goal,
                w_goal,
                ctrl_rt.kp[ctrl_idx],
                ctrl_rt.kd[ctrl_idx],
                readings,
                sensor_config,
                ctrl_rt.mtq_axes,
                ctrl_rt.mtq_max_dipole,
                dipole_commands,
            )
            return nan_3, q_goal, w_goal, tau_des
        return nan_3, q_goal, w_goal, nan_3

    if kind == CTRL_SUNMAGSPIN:
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        if dipole_commands.size > 0:
            tau_des = sunmagspin_step(
                q,
                omega,
                q_goal,
                ctrl_rt.total_inertia,
                ctrl_rt.params[ctrl_idx, :3],
                ctrl_rt.params[ctrl_idx, 3],
                ctrl_rt.params[ctrl_idx, 4],
                ctrl_rt.params[ctrl_idx, 5],
                ctrl_rt.params[ctrl_idx, 6],
                ctrl_rt.params[ctrl_idx, 7],
                readings,
                sensor_config,
                ctrl_rt.mtq_axes,
                ctrl_rt.mtq_max_dipole,
                dipole_commands,
            )
            return nan_3, q_goal, w_goal, tau_des
        return nan_3, q_goal, w_goal, nan_3

    if kind == CTRL_ATTITUDE:
        return attitude_step(
            q,
            omega,
            q_goal,
            w_goal,
            wheel_momenta,
            ctrl_rt.total_inertia,
            ctrl_rt.bus_inertia,
            ctrl_rt.wheel_axes,
            ctrl_rt.wheel_max_torque,
            ctrl_rt.a_pinv,
            ctrl_rt.null_basis,
            ctrl_rt.null_proj,
            int(ctrl_rt.params[ctrl_idx, 0]),
            int(ctrl_rt.params[ctrl_idx, 1]),
            int(ctrl_rt.params[ctrl_idx, 2]),
            int(ctrl_rt.params[ctrl_idx, 3]),
            ctrl_rt.kp[ctrl_idx],
            ctrl_rt.kd[ctrl_idx],
            ctrl_rt.params[ctrl_idx, 4],
            ctrl_rt.params[ctrl_idx, 5],
            ctrl_rt.params[ctrl_idx, 6],
            readings,
            sensor_config,
            ctrl_rt.mtq_axes,
            ctrl_rt.mtq_max_dipole,
            wheel_commands,
            dipole_commands,
        )

    return nan_3, nan_q, nan_3, nan_3
