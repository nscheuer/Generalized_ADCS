"""Thin numeric dispatch boundary for compiled ADCS controllers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numba import njit

from GenADCS.backends.shared._runtime_spec import CTRL_PARAM_WIDTH
from GenADCS.backends.shared.controller_records import snapshot_controller

from ..sensors.sensor_config import SensorConfig
from .allocator import ALLOC_LP, ALLOC_QP
from .attitude_controller import AttitudeController
from .attitude_controller import step as attitude_step
from .attitude_controller import step_py as attitude_step_py
from .bcross import step as bcross_step
from .bdot import WORK_SIZE as BDOT_WORK_SIZE
from .bdot import step as bdot_step
from .controller import (
    CTRL_ATTITUDE,
    CTRL_BCROSS,
    CTRL_BDOT,
    CTRL_CUSTOM,
    CTRL_LOVERA,
    CTRL_MAGSPIN,
    CTRL_NONE,
    CTRL_WISNIEWSKI,
    CTRL_WISNIEWSKI_PD,
    Controller,
    ControllerOutput,
    NoController,
)
from .custom import CustomController, CustomRuntime, prepare_custom, step_custom
from .desaturation import DESAT_HOGAN_SCHAUB
from .lovera import Lovera
from .lovera import step as lovera_step
from .magspin import step as magspin_step
from .wisniewski import Wisniewski
from .wisniewski import step as wisniewski_step
from .wisniewski_pd import WisniewskiPD
from .wisniewski_pd import step as wisniewski_pd_step


class ControllerTable:
    """Registry that flattens ``Controller`` objects into Numba-ready tables."""

    def __init__(self) -> None:
        self.kinds: list[int] = [CTRL_NONE]
        self.params: list[np.ndarray] = [np.zeros(CTRL_PARAM_WIDTH, dtype=np.float64)]
        self.kp: list[np.ndarray] = [np.zeros((3, 3), dtype=np.float64)]
        self.kd: list[np.ndarray] = [np.zeros((3, 3), dtype=np.float64)]
        self.objects: list[Controller] = [NoController()]

    def register(self, controller: Controller | None) -> int:
        if controller is None:
            return 0
        if not isinstance(controller, Controller):
            raise TypeError(f"unsupported controller: {type(controller).__name__}")
        if isinstance(controller, CustomController):
            if controller.kind != CTRL_CUSTOM:
                raise TypeError("CustomController subclasses must keep the custom controller kind")
        else:
            controller = snapshot_controller(controller, "Python")
            if isinstance(controller, NoController):
                return 0
        p = controller.to_params()
        if isinstance(controller, AttitudeController):
            kp_mat, kd_mat = controller.feedback.to_matrices()
        elif isinstance(controller, (Lovera, Wisniewski, WisniewskiPD)):
            kp_mat, kd_mat = controller.to_matrices()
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


def require_magnetometer_for_magnetorquers(
    kinds: Sequence[int], params: Sequence[np.ndarray], sensor_types: Sequence[str], n_mtq: int
) -> None:
    """Reject an AttitudeController that commands magnetorquers without a magnetometer.

    The LP and QP allocators and a HoganSchaub magnetic dump (``mtq_gain > 0``)
    need the measured field. Without it they would silently command no dipole.
    """
    if n_mtq == 0 or "Magnetometer" in sensor_types:
        return
    for kind, p in zip(kinds, params, strict=True):
        if kind != CTRL_ATTITUDE:
            continue
        uses_allocator = int(p[2]) in (ALLOC_LP, ALLOC_QP)
        uses_dump = int(p[3]) == DESAT_HOGAN_SCHAUB and p[6] > 0.0
        if uses_allocator or uses_dump:
            raise ValueError(
                "AttitudeController commands the magnetorquers (LP or QP allocator, or "
                "HoganSchaubDesaturation with mtq_gain > 0) and requires a Magnetometer "
                "onboard the satellite"
            )


class ControllerRuntime(NamedTuple):
    """Flat numeric representation of registered controllers and actuators."""

    enabled: bool
    kinds: np.ndarray
    params: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    mtq_axes: np.ndarray
    mtq_max_dipole: np.ndarray
    mtq_pinv: np.ndarray
    wheel_axes: np.ndarray
    wheel_max_torque: np.ndarray
    a_pinv: np.ndarray
    null_basis: np.ndarray
    null_dim: np.ndarray
    null_proj: np.ndarray
    total_inertia: np.ndarray
    bus_inertia: np.ndarray
    desat_targets: np.ndarray
    custom: CustomRuntime
    sensor_orientation: np.ndarray


@njit(cache=True, nogil=True)
def _compute_pinv_3xm(mat: np.ndarray) -> np.ndarray:
    """Compute Moore-Penrose pseudoinverse of a (3, m) matrix via SVD."""
    m = mat.shape[1]
    if m == 0:
        return np.zeros((0, 3), dtype=np.float64)
    u, s, vh = np.linalg.svd(mat, full_matrices=True)
    tol = 1e-15 * float(max(3, m)) * s[0] if s.size > 0 else 0.0
    s_pinv = np.zeros((m, 3), dtype=np.float64)
    for i in range(s.size):
        if s[i] > tol:
            s_pinv[i, i] = 1.0 / s[i]
    return np.ascontiguousarray(vh.T @ s_pinv @ u.T)


@njit(cache=True, nogil=True)
def _compute_rw_allocation(
    a_active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute (a_pinv, null_proj, null_basis, null_dim) for active (3, k) wheel axes."""
    k = a_active.shape[1]
    if k == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 0), dtype=np.float64),
            np.zeros((0, 0), dtype=np.float64),
            0,
        )
    u, s, vh = np.linalg.svd(a_active, full_matrices=True)
    tol_pinv = 1e-15 * float(max(3, k)) * s[0] if s.size > 0 else 0.0
    s_pinv = np.zeros((k, 3), dtype=np.float64)
    rank = 0
    for i in range(s.size):
        if s[i] > tol_pinv:
            s_pinv[i, i] = 1.0 / s[i]
        if s[i] > 1e-12:
            rank += 1
    a_pinv = np.ascontiguousarray(vh.T @ s_pinv @ u.T)
    null_proj = np.ascontiguousarray(np.eye(k) - a_pinv @ a_active)
    null_dim = k - rank
    null_basis = np.ascontiguousarray(vh[rank:].T)
    return a_pinv, null_proj, null_basis, null_dim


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
    sensor_orientation: np.ndarray | None = None,
) -> ControllerRuntime:
    """Validate sensor requirements, precompute allocation matrices, and compile tables."""
    if table is None:
        table = ControllerTable()
    for ctrl in controllers:
        table.register(ctrl)
    for ctrl in table.objects:
        ctrl.validate_sensors(sensors)
    require_magnetometer_for_magnetorquers(
        table.kinds,
        table.params,
        [type(s).__name__ for s in sensors],
        int(np.asarray(mtq_axes).size // 3),
    )
    enabled = any(k != CTRL_NONE for k in table.kinds)

    m_axes = (
        np.ascontiguousarray(mtq_axes, dtype=np.float64)
        if mtq_axes.size > 0
        else np.zeros((0, 3), dtype=np.float64)
    )
    m_max = np.ascontiguousarray(mtq_max_dipole, dtype=np.float64)
    mtq_pinv = (
        _compute_pinv_3xm(m_axes.T) if m_axes.shape[0] > 0 else np.zeros((0, 3), dtype=np.float64)
    )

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
    null_basis = np.zeros((n_w, n_w), dtype=np.float64)
    null_dim_arr = np.zeros(1, dtype=np.int64)
    if n_w > 0:
        a_pinv, null_proj, active_nb, null_dim_val = _compute_rw_allocation(w_axes.T)
        null_dim_arr[0] = null_dim_val
        if null_dim_val > 0:
            null_basis[:, :null_dim_val] = active_nb
    else:
        a_pinv = np.zeros((0, 3), dtype=np.float64)
        null_proj = np.zeros((0, 0), dtype=np.float64)

    t_iner = (
        np.ascontiguousarray(total_inertia, dtype=np.float64)
        if total_inertia is not None
        else np.eye(3, dtype=np.float64)
    )
    b_iner = (
        np.ascontiguousarray(bus_inertia, dtype=np.float64) if bus_inertia is not None else t_iner
    )

    width = max(p.size for p in table.params)
    params = np.zeros((len(table.params), width), dtype=np.float64)
    for i, values in enumerate(table.params):
        params[i, : values.size] = values

    desat_targets = np.zeros((len(table.objects), n_w), dtype=np.float64)
    for i, ctrl in enumerate(table.objects):
        if isinstance(ctrl, AttitudeController):
            desat_targets[i] = ctrl.desaturation.target_vector(n_w)

    return ControllerRuntime(
        enabled=enabled,
        kinds=np.asarray(table.kinds, dtype=np.int64),
        params=params,
        kp=np.stack(table.kp),
        kd=np.stack(table.kd),
        mtq_axes=m_axes,
        mtq_max_dipole=m_max,
        mtq_pinv=mtq_pinv,
        wheel_axes=w_axes,
        wheel_max_torque=w_max_t,
        a_pinv=a_pinv,
        null_basis=null_basis,
        null_dim=null_dim_arr,
        null_proj=null_proj,
        total_inertia=t_iner,
        bus_inertia=b_iner,
        desat_targets=desat_targets,
        custom=prepare_custom(table.objects),
        sensor_orientation=(np.empty((0, 4)) if sensor_orientation is None else sensor_orientation),
    )


def validate_desaturation_targets(
    ctrl_rt: ControllerRuntime, wheel_max_momentum: np.ndarray
) -> None:
    """Raise ``ValueError`` if a desaturation target exceeds a wheel's momentum limit.

    Every row of ``ctrl_rt.desat_targets`` must satisfy ``|h*_i| <= max_momentum_i``.
    """
    h_max = np.asarray(wheel_max_momentum, dtype=np.float64)
    targets = ctrl_rt.desat_targets
    if targets.shape[1] != h_max.size:
        raise ValueError(
            f"desaturation targets have {targets.shape[1]} entries but "
            f"{h_max.size} wheel momentum limits were given"
        )
    for i in range(targets.shape[0]):
        for w in range(h_max.size):
            if abs(targets[i, w]) > h_max[w]:
                raise ValueError(
                    f"desaturation target {targets[i, w]} for wheel {w} exceeds its "
                    f"max_momentum {h_max[w]}"
                )


def init_controller_work(runtime: ControllerRuntime | None = None) -> np.ndarray:
    """Reserve B-dot's four entries or enough space for the largest custom law."""
    size = BDOT_WORK_SIZE
    if runtime is not None:
        size = max(size, int(runtime.custom.state_sizes.max()))
    return np.zeros(size, dtype=np.float64)


@njit(cache=True, nogil=True)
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
    n_m = mtq_enabled.size
    if n_m > 0:
        active_mtqs = 0
        for i in range(n_m):
            if mtq_enabled[i]:
                ctrl_rt.mtq_max_dipole[i] = base_mtq_max[i]
                active_mtqs += 1
            else:
                ctrl_rt.mtq_max_dipole[i] = 0.0
                dipole_commands[i] = 0.0
        ctrl_rt.mtq_pinv[:] = 0.0
        if active_mtqs > 0:
            m_active = np.zeros((3, active_mtqs), dtype=np.float64)
            active_m_idx = np.zeros(active_mtqs, dtype=np.int64)
            col = 0
            for i in range(n_m):
                if mtq_enabled[i]:
                    m_active[:, col] = ctrl_rt.mtq_axes[i]
                    active_m_idx[col] = i
                    col += 1
            m_pinv_active = _compute_pinv_3xm(m_active)
            for c in range(active_mtqs):
                ctrl_rt.mtq_pinv[active_m_idx[c], :] = m_pinv_active[c, :]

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

    ctrl_rt.a_pinv[:] = 0.0
    ctrl_rt.null_proj[:] = 0.0
    ctrl_rt.null_basis[:] = 0.0
    if active_wheels == 0:
        ctrl_rt.null_dim[0] = 0
        return

    a_active = np.zeros((3, active_wheels), dtype=np.float64)
    active_w_idx = np.zeros(active_wheels, dtype=np.int64)
    col = 0
    for i in range(n_w):
        if rw_enabled[i]:
            a_active[:, col] = ctrl_rt.wheel_axes[i]
            active_w_idx[col] = i
            col += 1
    a_pinv_act, null_proj_act, null_basis_act, null_dim_val = _compute_rw_allocation(a_active)
    ctrl_rt.null_dim[0] = null_dim_val
    for j in range(active_wheels):
        r = active_w_idx[j]
        ctrl_rt.a_pinv[r, :] = a_pinv_act[j, :]
        for j2 in range(active_wheels):
            ctrl_rt.null_proj[r, active_w_idx[j2]] = null_proj_act[j, j2]
        for c in range(null_dim_val):
            ctrl_rt.null_basis[r, c] = null_basis_act[j, c]


@njit(cache=True, nogil=True)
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
    time_s: float = 0.0,
    goal_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    roll: int = -1,
) -> ControllerOutput:
    """Dispatch to the compiled control law for ``ctrl_idx``."""
    kind = ctrl_rt.kinds[ctrl_idx]
    nan_q = np.full(4, np.nan, dtype=np.float64)
    nan_3 = np.full(3, np.nan, dtype=np.float64)

    if kind == CTRL_CUSTOM:
        step_custom(
            ctrl_idx,
            time_s,
            dt_ctrl,
            q,
            omega,
            q_goal,
            w_goal,
            wheel_momenta,
            readings,
            sensor_config.offsets,
            ctrl_rt,
            ctrl_work,
            wheel_commands,
            dipole_commands,
            goal_axis,
            roll,
        )
        return ControllerOutput(nan_3, nan_q, nan_3, nan_3)

    if kind == CTRL_NONE:
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        return ControllerOutput(nan_3, nan_q, nan_3, nan_3)

    # Only the mounting changes for the raw gyro and magnetometer reads.
    # Keep the plant's offsets, readings and live hardware mask.
    if ctrl_rt.sensor_orientation.size:
        sensor_config = SensorConfig(
            sensor_config.code,
            ctrl_rt.sensor_orientation,
            sensor_config.misalignment,
            sensor_config.bias,
            sensor_config.chol,
            sensor_config.normal,
            sensor_config.fov,
            sensor_config.scalars,
            sensor_config.enabled,
            sensor_config.offsets,
            sensor_config.counts,
            sensor_config.starts,
        )

    if kind == CTRL_BDOT:
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        if dipole_commands.size > 0:
            bdot_step(
                ctrl_rt.params[ctrl_idx, 0],
                dt_ctrl,
                readings,
                sensor_config,
                ctrl_rt.mtq_pinv,
                ctrl_rt.mtq_max_dipole,
                ctrl_work,
                dipole_commands,
            )
        return ControllerOutput(nan_3, nan_q, nan_3, nan_3)

    if kind == CTRL_BCROSS:
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        if dipole_commands.size > 0:
            bcross_step(
                ctrl_rt.params[ctrl_idx, 0],
                readings,
                sensor_config,
                ctrl_rt.mtq_pinv,
                ctrl_rt.mtq_max_dipole,
                dipole_commands,
            )
        return ControllerOutput(nan_3, nan_q, nan_3, nan_3)

    gyro_torque = None
    if (
        kind in (CTRL_LOVERA, CTRL_WISNIEWSKI, CTRL_WISNIEWSKI_PD)
        and ctrl_rt.params[ctrl_idx, 1] != 0.0
    ):
        momentum = ctrl_rt.total_inertia @ omega
        for w in range(ctrl_rt.wheel_axes.shape[0]):
            momentum += ctrl_rt.wheel_axes[w] * wheel_momenta[w]
        gyro_torque = np.cross(omega, momentum)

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
                ctrl_rt.mtq_pinv,
                ctrl_rt.mtq_max_dipole,
                dipole_commands,
                gyro_torque,
            )
            return ControllerOutput(nan_3, q_goal, w_goal, tau_des)
        return ControllerOutput(nan_3, q_goal, w_goal, nan_3)

    if kind == CTRL_WISNIEWSKI:
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        if dipole_commands.size > 0:
            # The table keeps lambda_s in the kp slot and lambda_q in the kd slot.
            tau_des = wisniewski_step(
                q,
                omega,
                q_goal,
                w_goal,
                ctrl_rt.kp[ctrl_idx],
                ctrl_rt.kd[ctrl_idx],
                ctrl_rt.total_inertia,
                readings,
                sensor_config,
                ctrl_rt.mtq_pinv,
                ctrl_rt.mtq_max_dipole,
                dipole_commands,
                gyro_torque,
            )
            return ControllerOutput(nan_3, q_goal, w_goal, tau_des)
        return ControllerOutput(nan_3, q_goal, w_goal, nan_3)

    if kind == CTRL_WISNIEWSKI_PD:
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        if dipole_commands.size > 0:
            tau_des = wisniewski_pd_step(
                q,
                omega,
                q_goal,
                w_goal,
                ctrl_rt.kp[ctrl_idx],
                ctrl_rt.kd[ctrl_idx],
                readings,
                sensor_config,
                ctrl_rt.mtq_pinv,
                ctrl_rt.mtq_max_dipole,
                dipole_commands,
                gyro_torque,
            )
            return ControllerOutput(nan_3, q_goal, w_goal, tau_des)
        return ControllerOutput(nan_3, q_goal, w_goal, nan_3)

    if kind == CTRL_MAGSPIN:
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        if dipole_commands.size > 0:
            tau_des = magspin_step(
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
                ctrl_rt.mtq_pinv,
                ctrl_rt.mtq_max_dipole,
                dipole_commands,
                goal_axis,
            )
            return ControllerOutput(nan_3, q_goal, w_goal, tau_des)
        return ControllerOutput(nan_3, q_goal, w_goal, nan_3)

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
            ctrl_rt.null_basis[:, : int(ctrl_rt.null_dim[0])],
            ctrl_rt.null_proj,
            int(ctrl_rt.params[ctrl_idx, 0]),
            int(ctrl_rt.params[ctrl_idx, 1]),
            int(ctrl_rt.params[ctrl_idx, 2]),
            int(ctrl_rt.params[ctrl_idx, 3]),
            ctrl_rt.kp[ctrl_idx],
            ctrl_rt.kd[ctrl_idx],
            ctrl_rt.params[ctrl_idx, 4],
            ctrl_rt.desat_targets[ctrl_idx],
            ctrl_rt.params[ctrl_idx, 6],
            readings,
            sensor_config,
            ctrl_rt.mtq_axes,
            ctrl_rt.mtq_pinv,
            ctrl_rt.mtq_max_dipole,
            wheel_commands,
            dipole_commands,
        )

    raise ValueError("unknown controller code")


# ---------------------------------------------------------------------------
# Per-controller leaf kernels & Python dispatcher (compile only active law)
# ---------------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _step_bdot_law(
    ctrl_idx: int,
    dt_ctrl: float,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    ctrl_rt: ControllerRuntime,
    ctrl_work: np.ndarray,
    wheel_commands: np.ndarray,
    dipole_commands: np.ndarray,
) -> None:
    for i in range(wheel_commands.size):
        wheel_commands[i] = 0.0
    if dipole_commands.size > 0:
        bdot_step(
            ctrl_rt.params[ctrl_idx, 0],
            dt_ctrl,
            readings,
            sensor_config,
            ctrl_rt.mtq_pinv,
            ctrl_rt.mtq_max_dipole,
            ctrl_work,
            dipole_commands,
        )


@njit(cache=True, nogil=True)
def _step_bcross_law(
    ctrl_idx: int,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    ctrl_rt: ControllerRuntime,
    wheel_commands: np.ndarray,
    dipole_commands: np.ndarray,
) -> None:
    for i in range(wheel_commands.size):
        wheel_commands[i] = 0.0
    if dipole_commands.size > 0:
        bcross_step(
            ctrl_rt.params[ctrl_idx, 0],
            readings,
            sensor_config,
            ctrl_rt.mtq_pinv,
            ctrl_rt.mtq_max_dipole,
            dipole_commands,
        )


@njit(cache=True, nogil=True)
def _gyro_torque_if_enabled(
    ctrl_idx: int, omega: np.ndarray, wheel_momenta: np.ndarray, ctrl_rt: ControllerRuntime
) -> np.ndarray | None:
    if ctrl_rt.params[ctrl_idx, 1] == 0.0:
        return None
    momentum = ctrl_rt.total_inertia @ omega
    for w in range(ctrl_rt.wheel_axes.shape[0]):
        momentum += ctrl_rt.wheel_axes[w] * wheel_momenta[w]
    return np.cross(omega, momentum)


@njit(cache=True, nogil=True)
def _step_lovera_law(
    ctrl_idx: int,
    q: np.ndarray,
    omega: np.ndarray,
    q_goal: np.ndarray,
    w_goal: np.ndarray,
    wheel_momenta: np.ndarray,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    ctrl_rt: ControllerRuntime,
    wheel_commands: np.ndarray,
    dipole_commands: np.ndarray,
) -> ControllerOutput:
    nan_3 = np.full(3, np.nan, dtype=np.float64)
    for i in range(wheel_commands.size):
        wheel_commands[i] = 0.0
    if dipole_commands.size > 0:
        gyro_torque = _gyro_torque_if_enabled(ctrl_idx, omega, wheel_momenta, ctrl_rt)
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
            ctrl_rt.mtq_pinv,
            ctrl_rt.mtq_max_dipole,
            dipole_commands,
            gyro_torque,
        )
        return ControllerOutput(nan_3, q_goal, w_goal, tau_des)
    return ControllerOutput(nan_3, q_goal, w_goal, nan_3)


@njit(cache=True, nogil=True)
def _step_wisniewski_law(
    ctrl_idx: int,
    q: np.ndarray,
    omega: np.ndarray,
    q_goal: np.ndarray,
    w_goal: np.ndarray,
    wheel_momenta: np.ndarray,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    ctrl_rt: ControllerRuntime,
    wheel_commands: np.ndarray,
    dipole_commands: np.ndarray,
) -> ControllerOutput:
    nan_3 = np.full(3, np.nan, dtype=np.float64)
    for i in range(wheel_commands.size):
        wheel_commands[i] = 0.0
    if dipole_commands.size > 0:
        gyro_torque = _gyro_torque_if_enabled(ctrl_idx, omega, wheel_momenta, ctrl_rt)
        tau_des = wisniewski_step(
            q,
            omega,
            q_goal,
            w_goal,
            ctrl_rt.kp[ctrl_idx],
            ctrl_rt.kd[ctrl_idx],
            ctrl_rt.total_inertia,
            readings,
            sensor_config,
            ctrl_rt.mtq_pinv,
            ctrl_rt.mtq_max_dipole,
            dipole_commands,
            gyro_torque,
        )
        return ControllerOutput(nan_3, q_goal, w_goal, tau_des)
    return ControllerOutput(nan_3, q_goal, w_goal, nan_3)


@njit(cache=True, nogil=True)
def _step_wisniewski_pd_law(
    ctrl_idx: int,
    q: np.ndarray,
    omega: np.ndarray,
    q_goal: np.ndarray,
    w_goal: np.ndarray,
    wheel_momenta: np.ndarray,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    ctrl_rt: ControllerRuntime,
    wheel_commands: np.ndarray,
    dipole_commands: np.ndarray,
) -> ControllerOutput:
    nan_3 = np.full(3, np.nan, dtype=np.float64)
    for i in range(wheel_commands.size):
        wheel_commands[i] = 0.0
    if dipole_commands.size > 0:
        gyro_torque = _gyro_torque_if_enabled(ctrl_idx, omega, wheel_momenta, ctrl_rt)
        tau_des = wisniewski_pd_step(
            q,
            omega,
            q_goal,
            w_goal,
            ctrl_rt.kp[ctrl_idx],
            ctrl_rt.kd[ctrl_idx],
            readings,
            sensor_config,
            ctrl_rt.mtq_pinv,
            ctrl_rt.mtq_max_dipole,
            dipole_commands,
            gyro_torque,
        )
        return ControllerOutput(nan_3, q_goal, w_goal, tau_des)
    return ControllerOutput(nan_3, q_goal, w_goal, nan_3)


@njit(cache=True, nogil=True)
def _step_magspin_law(
    ctrl_idx: int,
    q: np.ndarray,
    omega: np.ndarray,
    q_goal: np.ndarray,
    w_goal: np.ndarray,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    ctrl_rt: ControllerRuntime,
    wheel_commands: np.ndarray,
    dipole_commands: np.ndarray,
    goal_axis: tuple[float, float, float],
) -> ControllerOutput:
    nan_3 = np.full(3, np.nan, dtype=np.float64)
    for i in range(wheel_commands.size):
        wheel_commands[i] = 0.0
    if dipole_commands.size > 0:
        tau_des = magspin_step(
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
            ctrl_rt.mtq_pinv,
            ctrl_rt.mtq_max_dipole,
            dipole_commands,
            goal_axis,
        )
        return ControllerOutput(nan_3, q_goal, w_goal, tau_des)
    return ControllerOutput(nan_3, q_goal, w_goal, nan_3)


_NAN_3 = np.full(3, np.nan, dtype=np.float64)
_NAN_4 = np.full(4, np.nan, dtype=np.float64)
_NO_CTRL_OUTPUT = ControllerOutput(_NAN_3, _NAN_4, _NAN_3, _NAN_3)


def step_controller_py(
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
    time_s: float = 0.0,
    goal_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    roll: int = -1,
) -> ControllerOutput:
    """Python dispatcher that compiles only the selected controller law."""
    kind = int(ctrl_rt.kinds[ctrl_idx])
    if kind == CTRL_CUSTOM:
        step_custom(
            ctrl_idx,
            time_s,
            dt_ctrl,
            q,
            omega,
            q_goal,
            w_goal,
            wheel_momenta,
            readings,
            sensor_config.offsets,
            ctrl_rt,
            ctrl_work,
            wheel_commands,
            dipole_commands,
            goal_axis,
            roll,
        )
        return _NO_CTRL_OUTPUT
    if kind == CTRL_NONE:
        dipole_commands[:] = 0.0
        wheel_commands[:] = 0.0
        return _NO_CTRL_OUTPUT
    if ctrl_rt.sensor_orientation.size:
        sensor_config = SensorConfig(
            sensor_config.code,
            ctrl_rt.sensor_orientation,
            sensor_config.misalignment,
            sensor_config.bias,
            sensor_config.chol,
            sensor_config.normal,
            sensor_config.fov,
            sensor_config.scalars,
            sensor_config.enabled,
            sensor_config.offsets,
            sensor_config.counts,
            sensor_config.starts,
        )
    if kind == CTRL_ATTITUDE:
        return attitude_step_py(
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
            ctrl_rt.null_basis[:, : int(ctrl_rt.null_dim[0])],
            ctrl_rt.null_proj,
            int(ctrl_rt.params[ctrl_idx, 0]),
            int(ctrl_rt.params[ctrl_idx, 1]),
            int(ctrl_rt.params[ctrl_idx, 2]),
            int(ctrl_rt.params[ctrl_idx, 3]),
            ctrl_rt.kp[ctrl_idx],
            ctrl_rt.kd[ctrl_idx],
            ctrl_rt.params[ctrl_idx, 4],
            ctrl_rt.desat_targets[ctrl_idx],
            ctrl_rt.params[ctrl_idx, 6],
            readings,
            sensor_config,
            ctrl_rt.mtq_axes,
            ctrl_rt.mtq_pinv,
            ctrl_rt.mtq_max_dipole,
            wheel_commands,
            dipole_commands,
        )
    if kind == CTRL_BDOT:
        _step_bdot_law(
            ctrl_idx,
            dt_ctrl,
            readings,
            sensor_config,
            ctrl_rt,
            ctrl_work,
            wheel_commands,
            dipole_commands,
        )
        return _NO_CTRL_OUTPUT
    if kind == CTRL_BCROSS:
        _step_bcross_law(
            ctrl_idx, readings, sensor_config, ctrl_rt, wheel_commands, dipole_commands
        )
        return _NO_CTRL_OUTPUT
    if kind == CTRL_LOVERA:
        return _step_lovera_law(
            ctrl_idx,
            q,
            omega,
            q_goal,
            w_goal,
            wheel_momenta,
            readings,
            sensor_config,
            ctrl_rt,
            wheel_commands,
            dipole_commands,
        )
    if kind == CTRL_WISNIEWSKI:
        return _step_wisniewski_law(
            ctrl_idx,
            q,
            omega,
            q_goal,
            w_goal,
            wheel_momenta,
            readings,
            sensor_config,
            ctrl_rt,
            wheel_commands,
            dipole_commands,
        )
    if kind == CTRL_WISNIEWSKI_PD:
        return _step_wisniewski_pd_law(
            ctrl_idx,
            q,
            omega,
            q_goal,
            w_goal,
            wheel_momenta,
            readings,
            sensor_config,
            ctrl_rt,
            wheel_commands,
            dipole_commands,
        )
    if kind == CTRL_MAGSPIN:
        return _step_magspin_law(
            ctrl_idx,
            q,
            omega,
            q_goal,
            w_goal,
            readings,
            sensor_config,
            ctrl_rt,
            wheel_commands,
            dipole_commands,
            goal_axis,
        )
    raise ValueError("unknown controller code")
