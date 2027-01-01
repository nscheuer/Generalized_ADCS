"""Four-stage AttitudeController (feedforward, feedback, allocator, desaturation)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from numba import njit

from .allocator import (
    ALLOC_L2,
    ALLOC_LP,
    ALLOC_QP,
    Allocator,
    L2Allocator,
    allocate_l2,
    allocate_linfinity,
    allocate_lp,
    allocate_qp,
    desaturate_nullspace,
)
from .controller import CTRL_ATTITUDE, Controller, ControllerOutput, read_first_sensor_body
from .desaturation import (
    DESAT_HOGAN_SCHAUB,
    Desaturation,
    NoDesaturation,
    add_leftover_mtq_dump,
    hogan_schaub_mtq_dump,
    hogan_schaub_u0,
)
from .feedback import (
    FB_MRP_FEEDBACK_LINEARIZED,
    FB_QUATERNION_PD,
    Feedback,
    mrp_feedback_linearized_step,
    quaternion_pd_step,
)
from .feedforward import FF_PASSTHROUGH, Feedforward, Passthrough, passthrough_step

if TYPE_CHECKING:
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
        SensorConfig,
    )


@njit(cache=True, nogil=True)
def step(
    q: np.ndarray,
    omega: np.ndarray,
    q_goal: np.ndarray,
    w_goal: np.ndarray,
    wheel_momenta: np.ndarray,
    total_inertia: np.ndarray,
    bus_inertia: np.ndarray,
    wheel_axes: np.ndarray,
    wheel_max_torque: np.ndarray,
    a_pinv: np.ndarray,
    null_basis: np.ndarray,
    null_proj: np.ndarray,
    ff_kind: int,
    fb_kind: int,
    alloc_kind: int,
    desat_kind: int,
    kp: np.ndarray,
    kd: np.ndarray,
    desat_gain: float,
    desat_target: np.ndarray,
    desat_mtq_gain: float,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    mtq_axes: np.ndarray,
    mtq_pinv: np.ndarray,
    mtq_max_dipole: np.ndarray,
    wheel_commands: np.ndarray,
    dipole_commands: np.ndarray,
) -> ControllerOutput:
    """Execute the 4-stage AttitudeController in nopython mode.

    ``desat_target`` holds one desaturation momentum target per wheel.
    Returns ``(ff_torque, q_d, w_d, tau_c)`` for optional logging.
    """
    # 1. Feedforward
    if ff_kind == FF_PASSTHROUGH:
        q_d, w_d, w_d_dot, ff_torque = passthrough_step(q_goal, w_goal, q)
    else:
        q_d = q.copy()
        w_d = np.zeros(3, dtype=np.float64)
        w_d_dot = np.zeros(3, dtype=np.float64)
        ff_torque = np.zeros(3, dtype=np.float64)

    # 2. Feedback
    if fb_kind == FB_MRP_FEEDBACK_LINEARIZED:
        if np.isnan(q_goal[0]):
            # A rate target supplies no MRP trajectory. In particular, do
            # not differentiate a desired attitude copied from the estimate.
            q_d[:] = np.nan
            angular_momentum = total_inertia @ omega
            for i in range(wheel_axes.shape[0]):
                angular_momentum += wheel_axes[i] * wheel_momenta[i]
            acceleration = w_d_dot + kd @ (w_d - omega)
            tau_c = np.cross(omega, angular_momentum) + bus_inertia @ acceleration + ff_torque
        else:
            tau_c = mrp_feedback_linearized_step(
                q,
                omega,
                q_d,
                w_d,
                w_d_dot,
                ff_torque,
                wheel_momenta,
                total_inertia,
                bus_inertia,
                wheel_axes,
                kp,
                kd,
            )
    elif fb_kind == FB_QUATERNION_PD:
        tau_c = quaternion_pd_step(
            q,
            omega,
            q_d,
            w_d,
            ff_torque,
            wheel_momenta,
            total_inertia,
            wheel_axes,
            kp,
            kd,
        )
    else:
        tau_c = ff_torque.copy()

    if (
        alloc_kind != ALLOC_LP
        and alloc_kind != ALLOC_QP
        and (wheel_commands.size == 0 or not np.any(wheel_max_torque > 0.0))
    ):
        for i in range(wheel_commands.size):
            wheel_commands[i] = 0.0
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0
        return ControllerOutput(ff_torque, q_d, w_d, tau_c)

    # 3. Desaturation nullspace vector u_0 + optional magnetorquer momentum dump
    if desat_kind == DESAT_HOGAN_SCHAUB:
        u_0 = hogan_schaub_u0(wheel_momenta, desat_gain, desat_target)
        # LP and QP point with the magnetorquers first and dump afterwards.
        pointing_first = alloc_kind == ALLOC_LP or alloc_kind == ALLOC_QP
        hogan_schaub_mtq_dump(
            wheel_momenta,
            wheel_axes,
            0.0 if pointing_first else desat_mtq_gain,
            desat_target,
            readings,
            sensor_config,
            mtq_pinv,
            mtq_max_dipole,
            dipole_commands,
        )
    else:
        u_0 = np.zeros(wheel_commands.size, dtype=np.float64)
        for i in range(dipole_commands.size):
            dipole_commands[i] = 0.0

    # 4. Compensate for known magnetic dumping torque, then allocate
    mtq_dump_active = (
        desat_kind == DESAT_HOGAN_SCHAUB and desat_mtq_gain > 0.0 and dipole_commands.size > 0
    )
    if alloc_kind == ALLOC_LP or alloc_kind == ALLOC_QP or mtq_dump_active:
        ok_mag, b_body = read_first_sensor_body(1, readings, sensor_config)
        if not ok_mag:
            b_body = np.zeros(3, dtype=np.float64)
    else:
        ok_mag = False
        b_body = np.zeros(3, dtype=np.float64)

    if mtq_dump_active and ok_mag:
        m_cmd_body = np.zeros(3, dtype=np.float64)
        for i in range(dipole_commands.size):
            m_cmd_body[0] += mtq_axes[i, 0] * dipole_commands[i]
            m_cmd_body[1] += mtq_axes[i, 1] * dipole_commands[i]
            m_cmd_body[2] += mtq_axes[i, 2] * dipole_commands[i]
        tau_rw_req = tau_c - np.cross(m_cmd_body, b_body)
    else:
        tau_rw_req = tau_c

    if alloc_kind == ALLOC_LP or alloc_kind == ALLOC_QP:
        if alloc_kind == ALLOC_LP:
            u_rw, u_mtq = allocate_lp(
                tau_rw_req,
                wheel_axes.T,
                mtq_axes.T,
                b_body,
                wheel_max_torque,
                mtq_max_dipole,
            )
        else:
            u_rw, u_mtq = allocate_qp(
                tau_rw_req,
                wheel_axes.T,
                mtq_axes.T,
                b_body,
                wheel_max_torque,
                mtq_max_dipole,
            )
        if desat_kind == DESAT_HOGAN_SCHAUB:
            add_leftover_mtq_dump(
                u_rw,
                u_mtq,
                wheel_momenta,
                wheel_axes,
                a_pinv,
                desat_mtq_gain,
                desat_target,
                b_body,
                mtq_axes,
                wheel_max_torque,
                mtq_max_dipole,
            )
            u_rw = desaturate_nullspace(u_rw, null_basis, null_proj, u_0, wheel_max_torque)
        for i in range(wheel_commands.size):
            wheel_commands[i] = u_rw[i]
        for i in range(dipole_commands.size):
            dipole_commands[i] = u_mtq[i]
    elif alloc_kind == ALLOC_L2:
        u_rw = allocate_l2(tau_rw_req, a_pinv, null_proj, u_0, wheel_max_torque)
        for i in range(wheel_commands.size):
            wheel_commands[i] = u_rw[i]
    else:
        u_rw = allocate_linfinity(tau_rw_req, a_pinv, null_basis, null_proj, u_0, wheel_max_torque)
        for i in range(wheel_commands.size):
            wheel_commands[i] = u_rw[i]

    return ControllerOutput(ff_torque, q_d, w_d, tau_c)


def step_py(
    q: np.ndarray,
    omega: np.ndarray,
    q_goal: np.ndarray,
    w_goal: np.ndarray,
    wheel_momenta: np.ndarray,
    total_inertia: np.ndarray,
    bus_inertia: np.ndarray,
    wheel_axes: np.ndarray,
    wheel_max_torque: np.ndarray,
    a_pinv: np.ndarray,
    null_basis: np.ndarray,
    null_proj: np.ndarray,
    ff_kind: int,
    fb_kind: int,
    alloc_kind: int,
    desat_kind: int,
    kp: np.ndarray,
    kd: np.ndarray,
    desat_gain: float,
    desat_target: np.ndarray,
    desat_mtq_gain: float,
    readings: np.ndarray,
    sensor_config: SensorConfig,
    mtq_axes: np.ndarray,
    mtq_pinv: np.ndarray,
    mtq_max_dipole: np.ndarray,
    wheel_commands: np.ndarray,
    dipole_commands: np.ndarray,
) -> ControllerOutput:
    """Python dispatcher that compiles only the active FF/FB/allocator/desat kernels."""
    # 1. Feedforward
    if ff_kind == FF_PASSTHROUGH:
        q_d, w_d, w_d_dot, ff_torque = passthrough_step(q_goal, w_goal, q)
    else:
        q_d = q.copy()
        w_d = np.zeros(3, dtype=np.float64)
        w_d_dot = np.zeros(3, dtype=np.float64)
        ff_torque = np.zeros(3, dtype=np.float64)

    # 2. Feedback
    if fb_kind == FB_MRP_FEEDBACK_LINEARIZED:
        if np.isnan(q_goal[0]):
            q_d[:] = np.nan
            angular_momentum = total_inertia @ omega
            for i in range(wheel_axes.shape[0]):
                angular_momentum += wheel_axes[i] * wheel_momenta[i]
            acceleration = w_d_dot + kd @ (w_d - omega)
            tau_c = np.cross(omega, angular_momentum) + bus_inertia @ acceleration + ff_torque
        else:
            tau_c = mrp_feedback_linearized_step(
                q,
                omega,
                q_d,
                w_d,
                w_d_dot,
                ff_torque,
                wheel_momenta,
                total_inertia,
                bus_inertia,
                wheel_axes,
                kp,
                kd,
            )
    elif fb_kind == FB_QUATERNION_PD:
        tau_c = quaternion_pd_step(
            q, omega, q_d, w_d, ff_torque, wheel_momenta, total_inertia, wheel_axes, kp, kd
        )
    else:
        tau_c = ff_torque.copy()

    if (
        alloc_kind != ALLOC_LP
        and alloc_kind != ALLOC_QP
        and (wheel_commands.size == 0 or not np.any(wheel_max_torque > 0.0))
    ):
        wheel_commands[:] = 0.0
        dipole_commands[:] = 0.0
        return ControllerOutput(ff_torque, q_d, w_d, tau_c)

    # 3. Desaturation nullspace vector u_0 + optional magnetorquer momentum dump
    if desat_kind == DESAT_HOGAN_SCHAUB:
        u_0 = hogan_schaub_u0(wheel_momenta, desat_gain, desat_target)
        pointing_first = alloc_kind == ALLOC_LP or alloc_kind == ALLOC_QP
        hogan_schaub_mtq_dump(
            wheel_momenta,
            wheel_axes,
            0.0 if pointing_first else desat_mtq_gain,
            desat_target,
            readings,
            sensor_config,
            mtq_pinv,
            mtq_max_dipole,
            dipole_commands,
        )
    else:
        u_0 = np.zeros(wheel_commands.size, dtype=np.float64)
        dipole_commands[:] = 0.0

    # 4. Compensate for known magnetic dumping torque, then allocate
    mtq_dump_active = (
        desat_kind == DESAT_HOGAN_SCHAUB and desat_mtq_gain > 0.0 and dipole_commands.size > 0
    )
    if alloc_kind == ALLOC_LP or alloc_kind == ALLOC_QP or mtq_dump_active:
        ok_mag, b_body = read_first_sensor_body(1, readings, sensor_config)
        if not ok_mag:
            b_body = np.zeros(3, dtype=np.float64)
    else:
        ok_mag = False
        b_body = np.zeros(3, dtype=np.float64)

    if mtq_dump_active and ok_mag:
        m_cmd_body = np.zeros(3, dtype=np.float64)
        for i in range(dipole_commands.size):
            m_cmd_body += mtq_axes[i] * dipole_commands[i]
        tau_rw_req = tau_c - np.cross(m_cmd_body, b_body)
    else:
        tau_rw_req = tau_c

    if alloc_kind == ALLOC_LP or alloc_kind == ALLOC_QP:
        if alloc_kind == ALLOC_LP:
            u_rw, u_mtq = allocate_lp(
                tau_rw_req, wheel_axes.T, mtq_axes.T, b_body, wheel_max_torque, mtq_max_dipole
            )
        else:
            u_rw, u_mtq = allocate_qp(
                tau_rw_req, wheel_axes.T, mtq_axes.T, b_body, wheel_max_torque, mtq_max_dipole
            )
        if desat_kind == DESAT_HOGAN_SCHAUB:
            add_leftover_mtq_dump(
                u_rw,
                u_mtq,
                wheel_momenta,
                wheel_axes,
                a_pinv,
                desat_mtq_gain,
                desat_target,
                b_body,
                mtq_axes,
                wheel_max_torque,
                mtq_max_dipole,
            )
            u_rw = desaturate_nullspace(u_rw, null_basis, null_proj, u_0, wheel_max_torque)
        wheel_commands[:] = u_rw
        dipole_commands[:] = u_mtq
    elif alloc_kind == ALLOC_L2:
        wheel_commands[:] = allocate_l2(tau_rw_req, a_pinv, null_proj, u_0, wheel_max_torque)
    else:
        wheel_commands[:] = allocate_linfinity(
            tau_rw_req, a_pinv, null_basis, null_proj, u_0, wheel_max_torque
        )

    return ControllerOutput(ff_torque, q_d, w_d, tau_c)


@dataclass(slots=True)
class AttitudeController(Controller):
    """Four-stage reaction-wheel attitude controller.

    Combines ``feedforward``, ``feedback``, ``allocator``, and ``desaturation``.
    """

    feedback: Feedback
    feedforward: Feedforward = field(default_factory=Passthrough)
    allocator: Allocator = field(default_factory=L2Allocator)
    desaturation: Desaturation = field(default_factory=NoDesaturation)
    kind: ClassVar[int] = CTRL_ATTITUDE
    kernel = staticmethod(step)

    def __post_init__(self) -> None:
        if not isinstance(self.feedback, Feedback):
            raise TypeError("feedback must be a Feedback instance")
        if not isinstance(self.feedforward, Feedforward):
            raise TypeError("feedforward must be a Feedforward instance")
        if not isinstance(self.allocator, Allocator):
            raise TypeError("allocator must be an Allocator instance")
        if not isinstance(self.desaturation, Desaturation):
            raise TypeError("desaturation must be a Desaturation instance")

    def validate_sensors(self, sensors: Sequence[object]) -> None:
        return None

    def to_params(self) -> np.ndarray:
        desat_p = self.desaturation.to_params()
        return np.array(
            [
                float(self.feedforward.kind),
                float(self.feedback.kind),
                float(self.allocator.kind),
                float(self.desaturation.kind),
                desat_p[0],
                desat_p[1],
                desat_p[2],
            ],
            dtype=np.float64,
        )
