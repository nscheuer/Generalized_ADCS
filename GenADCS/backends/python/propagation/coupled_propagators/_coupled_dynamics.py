"""Prepared numerical model and compiled coupled equations of motion."""

from collections import namedtuple
from collections.abc import Callable
from dataclasses import replace
from operator import attrgetter
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np
from numba import njit
from numba.extending import register_jitable

from GenADCS.backends.python.config.dynamics_config import DynamicsConfig
from GenADCS.backends.python.dynamics.drag_model.projected_area import (
    projected_area_drag_force,
    projected_area_drag_torque,
    projected_area_drag_with_rot,
)
from GenADCS.backends.python.dynamics.drag_model.sentman import (
    sentman_drag_force,
    sentman_drag_torque,
    sentman_drag_with_rot,
)
from GenADCS.backends.python.dynamics.gravity_gradient_model.static import (
    static_gravity_gradient_torque,
    static_gravity_gradient_torque_with_rot,
)
from GenADCS.backends.python.dynamics.residual_dipole_model.static import (
    static_residual_dipole_torque,
)
from GenADCS.backends.python.dynamics.srp_model.projected_area import (
    projected_area_srp_force,
    projected_area_srp_torque,
    projected_area_srp_with_rot,
)
from GenADCS.backends.python.dynamics.third_body_model.lunisolar import (
    MOON_MU_M3_S2,
    SUN_MU_M3_S2,
    lunisolar_acceleration,
)
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.environment.atmosphere.atmospheric_model import (
    co_rotating_atmosphere_velocity,
)
from GenADCS.backends.python.environment.atmosphere.NRMLSISE00.nrlmsise00 import (
    nrlmsise00_density,
)
from GenADCS.backends.python.environment.atmosphere.SMAD.smad import smad_density
from GenADCS.backends.python.environment.atmosphere.space_weather import (
    space_weather_indices,
)
from GenADCS.backends.python.environment.ephemeris import (
    BODY_MOON,
    BODY_SUN,
    SUN_RADIUS_M,
    eclipse_state,
    ephemeris_position,
)
from GenADCS.backends.python.environment.ephemeris.de421 import DE421
from GenADCS.backends.python.environment.gravity.j_gravity_model import (
    gravity_acceleration_inertial_m_s2,
)
from GenADCS.backends.python.environment.magnetic_field_model.chaos8.chaos8 import (
    CHAOS8,
    chaos8_field_inertial_tesla,
)
from GenADCS.backends.python.environment.magnetic_field_model.igrf14.igrf14 import (
    IGRF14,
    igrf14_field_inertial_tesla,
)
from GenADCS.backends.python.environment.magnetic_field_model.wmm.wmm import (
    WMM,
    wmm_field_inertial_tesla,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators.thruster import (
    thruster_body_torque,
    thruster_inertial_force,
)
from GenADCS.backends.python.hardware.satellite import Satellite
from GenADCS.backends.python.helpers.math.derivatives import quaternion_derivative
from GenADCS.backends.python.helpers.math.frames.frames import (
    body_to_inertial,
    quaternion_to_dcm,
)
from GenADCS.backends.python.dynamics._body_disturbances import disturbance_draw
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd
from GenADCS.backends.shared import _runtime_spec as layout
from GenADCS.backends.shared._runtime_spec import (
    ATMOSPHERE_NONE,
    ATMOSPHERE_NRLMSISE00,
    ATMOSPHERE_SMAD,
    MAGNETIC_CHAOS8,
    MAGNETIC_IGRF14,
    MAGNETIC_NONE,
    MAGNETIC_WMM,
)
from GenADCS.backends.shared.actuator_records import prepare_actuators
from GenADCS.backends.shared.validation import symmetric_geometry_inertia
from GenADCS.backends.shared.wheel_stops import resolve_wheel_stops

register_jitable(resolve_wheel_stops)

if TYPE_CHECKING:
    from GenADCS.backends.python.dynamics import (
        LunisolarForceModel,
        ProjectedAreaDragForceModel,
        ProjectedAreaDragTorqueModel,
        ProjectedAreaSRPForceModel,
        ProjectedAreaSRPTorqueModel,
        SentmanDragForceModel,
        SentmanDragTorqueModel,
        StaticGravityGradientModel,
        StaticResidualDipoleModel,
        ZonalForceModel,
    )

SECONDS_PER_DAY = 86400.0


def _prepared_array(model: object, attribute: str) -> np.ndarray:
    """Read a prepared numerical array from a model with a dynamic interface."""
    return cast(np.ndarray, getattr(model, attribute))


class _Runtime(NamedTuple):
    mu: float
    radius: float
    mass: float
    inverse_inertia: np.ndarray
    inertia: np.ndarray
    zonals: np.ndarray
    drag_force: bool
    drag_torque: bool
    # Which drag model drag_force/drag_torque use: Sentman when set, else
    # projected-area. Parameters: gas and wall temperature [K], energy
    # accommodation, molecular mass [amu].
    sentman_force: bool
    sentman_torque: bool
    sentman_parameters: np.ndarray
    srp_force: bool
    srp_torque: bool
    gravity_gradient: bool
    residual_dipole: bool
    third_body: bool
    normals: np.ndarray
    arms: np.ndarray
    areas: np.ndarray
    drag_coefficients: np.ndarray
    optical_coefficients: np.ndarray
    dipole: np.ndarray
    sw_start_jd: float
    sw_f107: np.ndarray
    sw_f107a: np.ndarray
    sw_ap: np.ndarray
    sw_pinned: np.ndarray
    sw_fallback: np.ndarray
    atmosphere_kind: int
    atmosphere_altitude_km: np.ndarray
    atmosphere_log_density: np.ndarray
    ephemeris_segments: np.ndarray
    ephemeris_times: np.ndarray
    ephemeris_data: np.ndarray
    magnetic_kind: int
    magnetic_times: np.ndarray
    magnetic_g: np.ndarray
    magnetic_h: np.ndarray
    magnetic_static_g: np.ndarray
    magnetic_static_h: np.ndarray
    magnetic_include_static: bool
    wheel_axes: np.ndarray
    wheel_inertias: np.ndarray
    inverse_bus_inertia: np.ndarray
    # The derivative consumes the commands delivered by the hardware.
    # Requests alias those arrays unless the controller can exceed a limit.
    wheel_commands: np.ndarray
    requested_wheel: np.ndarray
    requested_dipole: np.ndarray
    wheel_max_torque: np.ndarray
    limit_commands: bool
    wheel_max_momentum: np.ndarray
    mtq_axes: np.ndarray
    mtq_max_dipole: np.ndarray
    dipole_commands: np.ndarray
    thruster_axes: np.ndarray
    thruster_arms: np.ndarray
    thruster_thrust: np.ndarray
    thruster_enabled: np.ndarray
    # Constant torques and body-fixed forces: noise-free sums, one noise row
    # per noisy model, and the values held over the current plant step.
    disturbance_torque_nominal: np.ndarray
    disturbance_force_nominal: np.ndarray
    disturbance_factors: np.ndarray
    disturbance_profiles: np.ndarray
    disturbance_arms: np.ndarray
    disturbance_is_force: np.ndarray
    disturbance_streams: np.ndarray
    disturbance_torque_b: np.ndarray
    disturbance_force_b: np.ndarray
    body_fixed_force: bool


def dynamics_only(satellite: Satellite) -> Satellite:
    """The same bodies and actuators without sensors, estimators, controllers or modes."""
    system = satellite.adcs
    obc = satellite.obc
    if (
        system.sensors
        or system.controller is not None
        or system.estimator is not None
        or system.orbit_estimator is not None
        or system.state_machine is not None
        or (
            obc is not None
            and (obc.state_machine is not None or obc.fdir is not None or obc.timeline)
        )
    ):
        import warnings

        warnings.warn(
            "Direct coupled integration runs dynamics only. Use simulate() for sensors, "
            "estimators, controllers and mode changes.",
            FutureWarning,
            stacklevel=3,
        )
    adcs = replace(
        satellite.adcs,
        sensors=[],
        estimator=None,
        state_machine=None,
        controller=None,
        orbit_estimator=None,
    )
    return replace(satellite, adcs=adcs, obc=None)


@njit(cache=True, nogil=True)
def refresh_body_disturbances(p: _Runtime, seed: int, tick: int) -> None:
    """Draw the constant-torque and body-fixed force noise for plant step ``tick``.

    The held body torque and body force stay fixed until the next call, so
    every Runge-Kutta stage of the step sees the same draw. Without noisy
    models the held values are the noise-free sums and nothing is drawn.
    """
    if p.disturbance_factors.shape[0] == 0:
        return
    torque = p.disturbance_torque_nominal.copy()
    force = p.disturbance_force_nominal.copy()
    for k in range(p.disturbance_factors.shape[0]):
        profile = p.disturbance_profiles[k] if p.disturbance_profiles.shape[0] else None
        draw = disturbance_draw(
            p.disturbance_factors[k], seed, tick, p.disturbance_streams[k], profile
        )
        if p.disturbance_is_force[k]:
            force += draw
            torque += np.cross(p.disturbance_arms[k], draw)
        else:
            torque += draw
    p.disturbance_torque_b[:] = torque
    p.disturbance_force_b[:] = force


@register_jitable(inline="always")
def environment_requirements(p: _Runtime) -> tuple[bool, bool, bool, bool]:
    """Lookups shared by Python stage selection and compiled dynamics.

    Register new consumers here. An installed magnetorquer can receive a
    command on any later tick, even if its initial command is zero.
    """
    return (
        p.drag_force or p.drag_torque,
        p.srp_force or p.srp_torque,
        p.third_body,
        p.residual_dipole or p.dipole_commands.size > 0,
    )


# Numba passes each member of a namedtuple by value, including the array
# descriptors. Keep noise generation and controller limits out of the four
# derivative calls. The held values and commands still share their arrays
# with the full runtime, so each update is visible to the next stage.
_STEP_ONLY = {
    "disturbance_torque_nominal",
    "disturbance_force_nominal",
    "disturbance_factors",
    "disturbance_profiles",
    "disturbance_arms",
    "disturbance_is_force",
    "disturbance_streams",
    "mtq_max_dipole",
    "requested_wheel",
    "requested_dipole",
    "wheel_max_torque",
    "limit_commands",
}
_StageRuntime = namedtuple(
    "_StageRuntime", [name for name in _Runtime._fields if name not in _STEP_ONLY]
)
_stage_values = attrgetter(*_StageRuntime._fields)


# Only _environment_conditions reads these fields at a derivative stage.
# A magnetic torque needs the field tables but no drag or ephemeris data.
_AIR_AND_EPHEMERIS_TABLES = {
    "sw_start_jd",
    "sw_f107",
    "sw_f107a",
    "sw_ap",
    "sw_pinned",
    "sw_fallback",
    "atmosphere_kind",
    "atmosphere_altitude_km",
    "atmosphere_log_density",
    "ephemeris_segments",
    "ephemeris_times",
    "ephemeris_data",
}
_ENVIRONMENT_TABLES = _AIR_AND_EPHEMERIS_TABLES | {
    "magnetic_kind",
    "magnetic_times",
    "magnetic_g",
    "magnetic_h",
    "magnetic_static_g",
    "magnetic_static_h",
    "magnetic_include_static",
}
# Derive the fields at runtime, like the other compact Numba stage records.
_MAGNETIC_STAGE_FIELDS: list[str] = [
    name for name in _StageRuntime._fields if name not in _AIR_AND_EPHEMERIS_TABLES
]
_MagneticStageRuntime = namedtuple(  # pyright: ignore[reportUntypedNamedTuple]
    "_MagneticStageRuntime", _MAGNETIC_STAGE_FIELDS
)
_magnetic_stage_values = attrgetter(*_MagneticStageRuntime._fields)
_LocalStageRuntime = namedtuple(
    "_LocalStageRuntime",
    [name for name in _StageRuntime._fields if name not in _ENVIRONMENT_TABLES],
)
_local_stage_values = attrgetter(*_LocalStageRuntime._fields)


def _stage_runtime(runtime: _Runtime):
    """Select once per integration. Sensors and control keep the full runtime."""
    air, illumination, moon, field = environment_requirements(runtime)
    if air or illumination or moon:
        return _StageRuntime._make(_stage_values(runtime))
    if field:
        return _MagneticStageRuntime._make(_magnetic_stage_values(runtime))
    return _LocalStageRuntime._make(_local_stage_values(runtime))


# The derivative-chain helpers below are standalone ``@njit`` functions, not
# ``inline="always"``: inlining them (and ``rk4_with_wheel_events``) into
# every caller duplicated ``_derivative`` four times per RK4 step, each copy
# re-typing the environment/force/torque chain, and blew up compile time
# and RSS.  A compiled call per stage is negligible next to the numpy work.
@njit(cache=True, nogil=True)
def _environment_conditions(
    position: np.ndarray, velocity: np.ndarray, epoch_jd: float, p: _Runtime
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Evaluate only the environmental quantities requested by active models.

    Drag force and torque share density/flow; SRP force and torque share the
    Sun and eclipse evaluation. This function runs once per derivative stage.
    """
    density = 0.0
    # Unused contexts alias existing vectors; no placeholder arrays are
    # allocated on every RK stage. Their consumers are guarded by model flags.
    relative_velocity = velocity
    sun = position
    moon = position
    illumination = 0.0
    field = position
    # Numba resolves these attributes at compile time. Reject an incomplete
    # stage before a newly enabled consumer can read placeholder values.
    need_air, need_illumination, need_moon, need_field = environment_requirements(p)
    if not hasattr(p, "magnetic_kind"):
        if need_air or need_illumination or need_moon or need_field:
            raise ValueError("RK4 stage is missing required environment tables")
        return density, relative_velocity, sun, moon, illumination, field
    if not hasattr(p, "atmosphere_kind"):
        if need_air or need_illumination or need_moon:
            raise ValueError("RK4 stage is missing required environment tables")
    else:
        if need_air:
            if p.atmosphere_kind == ATMOSPHERE_SMAD:
                density = smad_density(
                    position,
                    epoch_jd,
                    p.atmosphere_altitude_km,
                    p.atmosphere_log_density,
                )
            else:
                f107, f107a, ap = space_weather_indices(
                    epoch_jd,
                    p.sw_start_jd,
                    p.sw_f107,
                    p.sw_f107a,
                    p.sw_ap,
                    p.sw_pinned,
                    p.sw_fallback,
                )
                density = nrlmsise00_density(position, epoch_jd, f107, f107a, ap)
            relative_velocity = velocity - co_rotating_atmosphere_velocity(position, epoch_jd)
        if need_illumination or need_moon:
            tdb_jd = utc_jd_to_tdb_jd(epoch_jd)
            sun = 1000.0 * ephemeris_position(
                BODY_SUN, tdb_jd, p.ephemeris_segments, p.ephemeris_times, p.ephemeris_data
            )
            if need_moon:
                moon = 1000.0 * ephemeris_position(
                    BODY_MOON,
                    tdb_jd,
                    p.ephemeris_segments,
                    p.ephemeris_times,
                    p.ephemeris_data,
                )
            if need_illumination:
                illumination, _, _ = eclipse_state(position, sun, p.radius, SUN_RADIUS_M)
    if need_field:
        if p.magnetic_kind == MAGNETIC_IGRF14:
            field = igrf14_field_inertial_tesla(
                position, epoch_jd, p.magnetic_times, p.magnetic_g, p.magnetic_h
            )
        elif p.magnetic_kind == MAGNETIC_WMM:
            field = wmm_field_inertial_tesla(
                position, epoch_jd, p.magnetic_times[0], p.magnetic_g, p.magnetic_h
            )
        elif p.magnetic_kind == MAGNETIC_CHAOS8:
            field = chaos8_field_inertial_tesla(
                position,
                epoch_jd,
                p.magnetic_times,
                p.magnetic_g,
                p.magnetic_h,
                p.magnetic_static_g,
                p.magnetic_static_h,
                p.magnetic_include_static,
            )
        else:
            raise ValueError("magnetic torque requires environment.magnetic_field")
    return density, relative_velocity, sun, moon, illumination, field


@njit(cache=True, nogil=True)
def _force_acceleration(
    position: np.ndarray,
    q: np.ndarray,
    epoch_jd: float,
    p: _Runtime,
    conditions: tuple[float, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray],
) -> np.ndarray:
    """Sum all inertial forces, then divide by spacecraft mass."""
    density, relative_velocity, sun, moon, illumination, _ = conditions
    acceleration = gravity_acceleration_inertial_m_s2(position, epoch_jd, p.mu, p.radius, p.zonals)
    force = np.zeros(3)
    if p.drag_force and p.sentman_force:
        force += sentman_drag_force(
            relative_velocity,
            q,
            density,
            p.normals,
            p.areas,
            p.sentman_parameters[0],
            p.sentman_parameters[1],
            p.sentman_parameters[2],
            p.sentman_parameters[3],
        )
    elif p.drag_force:
        force += projected_area_drag_force(
            relative_velocity, q, density, p.normals, p.areas, p.drag_coefficients
        )
    if p.srp_force:
        force += projected_area_srp_force(
            position, sun, q, p.normals, p.areas, p.optical_coefficients, illumination
        )
    if p.third_body:
        acceleration += lunisolar_acceleration(position, sun, moon, SUN_MU_M3_S2, MOON_MU_M3_S2)
    if p.thruster_axes.shape[0] > 0:
        force += thruster_inertial_force(q, p.thruster_axes, p.thruster_thrust, p.thruster_enabled)
    if p.body_fixed_force:
        force += body_to_inertial(p.disturbance_force_b, q)
    return acceleration + force / p.mass


@njit(cache=True, nogil=True)
def _body_torque(
    position: np.ndarray,
    q: np.ndarray,
    p: _Runtime,
    conditions: tuple[float, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray],
) -> np.ndarray:
    """Sum environmental and actuator torques in body coordinates."""
    density, relative_velocity, sun, _, illumination, field = conditions
    torque = np.zeros(3)
    if p.drag_torque and p.sentman_torque:
        torque += sentman_drag_torque(
            relative_velocity,
            q,
            density,
            p.normals,
            p.arms,
            p.areas,
            p.sentman_parameters[0],
            p.sentman_parameters[1],
            p.sentman_parameters[2],
            p.sentman_parameters[3],
        )
    elif p.drag_torque:
        torque += projected_area_drag_torque(
            relative_velocity,
            q,
            density,
            p.normals,
            p.arms,
            p.areas,
            p.drag_coefficients,
        )
    if p.srp_torque:
        torque += projected_area_srp_torque(
            position,
            sun,
            q,
            p.normals,
            p.arms,
            p.areas,
            p.optical_coefficients,
            illumination,
        )
    if p.gravity_gradient:
        torque += static_gravity_gradient_torque(position, q, p.inertia, p.mu)
    if p.thruster_axes.shape[0] > 0:
        torque += thruster_body_torque(
            p.thruster_axes, p.thruster_arms, p.thruster_thrust, p.thruster_enabled
        )
    applied_wheel = p.wheel_commands
    applied_dipole = p.dipole_commands
    if p.residual_dipole or applied_dipole.size > 0:
        if p.residual_dipole:
            torque += static_residual_dipole_torque(p.dipole, field, q)
        if applied_dipole.size > 0:
            mtq_dipole_body = np.zeros(3)
            for mtq in range(applied_dipole.size):
                mtq_dipole_body += p.mtq_axes[mtq] * applied_dipole[mtq]
            torque += static_residual_dipole_torque(mtq_dipole_body, field, q)
    for wheel in range(applied_wheel.size):
        torque += p.wheel_axes[wheel] * applied_wheel[wheel]
    torque += p.disturbance_torque_b
    return torque


@njit(cache=True, nogil=True)
def _internal_derivative(
    dy: np.ndarray,
    y: np.ndarray,
    q: np.ndarray,
    omega: np.ndarray,
    position: np.ndarray,
    velocity: np.ndarray,
    epoch_jd: float,
    conditions: tuple[float, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray],
    omega_dot: np.ndarray,
    p: _Runtime,
) -> None:
    """Sum internal providers with access to the full stage and environment.

    ADCS wheel convention: storage torque opposes body torque. Additional
    internal-state providers can fill later slices of this derivative.
    """
    applied_wheel = p.wheel_commands
    for wheel in range(applied_wheel.size):
        dy[layout.BASE_SIZE + wheel] = -applied_wheel[wheel] - p.wheel_inertias[wheel] * np.dot(
            p.wheel_axes[wheel], omega_dot
        )


@njit(cache=True, nogil=True)
def _project_wheel_momentum(y: np.ndarray, p: _Runtime) -> None:
    """Keep wheel momentum states within their ADCS-defined limits.

    Momentum clipped from a wheel goes to the body rate, so ``J w + sum a h``
    is unchanged.
    """
    clipped = np.zeros(3)
    for wheel in range(p.wheel_commands.size):
        limit = p.wheel_max_momentum[wheel]
        momentum = y[layout.BASE_SIZE + wheel]
        if momentum > limit:
            y[layout.BASE_SIZE + wheel] = limit
        elif momentum < -limit:
            y[layout.BASE_SIZE + wheel] = -limit
        clipped += p.wheel_axes[wheel] * (momentum - y[layout.BASE_SIZE + wheel])
    y[layout.RATES] += p.inverse_inertia @ clipped


@njit(cache=True, nogil=True)
def _wheel_derivative(
    dy: np.ndarray,
    y: np.ndarray,
    q: np.ndarray,
    omega: np.ndarray,
    position: np.ndarray,
    velocity: np.ndarray,
    epoch_jd: float,
    conditions: tuple[float, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray],
    torque: np.ndarray,
    angular_momentum: np.ndarray,
    angular_acceleration: np.ndarray,
    p: _Runtime,
    step_start: np.ndarray,
) -> None:
    """Fill the wheel momentum rates, holding wheels at their momentum limit.

    A wheel at its limit that would be pushed further out is held
    (``hdot = 0``) and none of its command reaches the body, which also
    replaces the angular acceleration in ``dy[layout.RATES]``. Shared by the coupled
    and the attitude-only derivatives. During RK4, a stage estimate can
    reach a new stop before the accepted state does. Only hold wheels
    already at that stop when the substep began. The angular momentum
    in the gyroscopic term always uses the actual stage state.
    """
    applied_wheel = p.wheel_commands
    n_wheels = applied_wheel.size
    any_at_limit = False
    for wheel in range(n_wheels):
        if abs(step_start[layout.BASE_SIZE + wheel]) >= p.wheel_max_momentum[wheel]:
            any_at_limit = True
            break
    if any_at_limit:
        angular_acceleration, active = resolve_wheel_stops(
            p.wheel_axes,
            p.wheel_inertias,
            p.wheel_max_momentum,
            applied_wheel,
            y[layout.WHEEL_MOMENTUM],
            step_start[layout.WHEEL_MOMENTUM],
            p.inertia,
            torque,
            np.cross(omega, angular_momentum),
            angular_acceleration,
        )
        dy[layout.RATES] = angular_acceleration
        for wheel in range(n_wheels):
            dy[layout.BASE_SIZE + wheel] = (
                -applied_wheel[wheel]
                - p.wheel_inertias[wheel] * np.dot(p.wheel_axes[wheel], angular_acceleration)
                if active[wheel]
                else 0.0
            )
    else:
        _internal_derivative(
            dy,
            y,
            q,
            omega,
            position,
            velocity,
            epoch_jd,
            conditions,
            angular_acceleration,
            p,
        )


@njit(cache=True, nogil=True)
def _force_and_torque(
    position: np.ndarray,
    rot: np.ndarray,
    epoch_jd: float,
    p: _Runtime,
    conditions: tuple[float, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray],
    ignore_thruster_force: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Sum inertial acceleration and body torque in one pass using a precomputed DCM."""
    density, relative_velocity, sun, moon, illumination, field = conditions
    acceleration = gravity_acceleration_inertial_m_s2(position, epoch_jd, p.mu, p.radius, p.zonals)
    force = np.zeros(3)
    torque = np.zeros(3)
    sentman_f = p.drag_force and p.sentman_force
    sentman_t = p.drag_torque and p.sentman_torque
    if sentman_f or sentman_t:
        df, dt = sentman_drag_with_rot(
            relative_velocity,
            rot,
            density,
            p.normals,
            p.arms,
            p.areas,
            p.sentman_parameters[0],
            p.sentman_parameters[1],
            p.sentman_parameters[2],
            p.sentman_parameters[3],
            sentman_f,
            sentman_t,
        )
        force += df
        torque += dt
    proj_f = p.drag_force and not p.sentman_force
    proj_t = p.drag_torque and not p.sentman_torque
    if proj_f or proj_t:
        df, dt = projected_area_drag_with_rot(
            relative_velocity,
            rot,
            density,
            p.normals,
            p.arms,
            p.areas,
            p.drag_coefficients,
            proj_f,
            proj_t,
        )
        force += df
        torque += dt
    if p.srp_force or p.srp_torque:
        sf, st = projected_area_srp_with_rot(
            position,
            sun,
            rot,
            p.normals,
            p.arms,
            p.areas,
            p.optical_coefficients,
            illumination,
            p.srp_force,
            p.srp_torque,
        )
        force += sf
        torque += st
    if p.third_body:
        acceleration += lunisolar_acceleration(position, sun, moon, SUN_MU_M3_S2, MOON_MU_M3_S2)
    if p.gravity_gradient:
        torque += static_gravity_gradient_torque_with_rot(position, rot, p.inertia, p.mu)
    if p.thruster_axes.shape[0] > 0:
        force_body = np.zeros(3)
        for i in range(p.thruster_axes.shape[0]):
            if p.thruster_enabled[i]:
                mag = p.thruster_thrust[i]
                if mag > 0.0:
                    f_i = mag * p.thruster_axes[i]
                    force_body += f_i
                    torque += np.cross(p.thruster_arms[i], f_i)
        if not ignore_thruster_force:
            force += rot.T @ force_body
    if p.body_fixed_force:
        force += rot.T @ p.disturbance_force_b
    applied_wheel = p.wheel_commands
    applied_dipole = p.dipole_commands
    if p.residual_dipole or applied_dipole.size > 0:
        total_dipole = p.dipole.copy() if p.residual_dipole else np.zeros(3)
        for mtq in range(applied_dipole.size):
            total_dipole += p.mtq_axes[mtq] * applied_dipole[mtq]
        torque += np.cross(total_dipole, rot @ field)
    for wheel in range(applied_wheel.size):
        torque += p.wheel_axes[wheel] * applied_wheel[wheel]
    torque += p.disturbance_torque_b
    return acceleration + force / p.mass, torque


@njit(cache=True, nogil=True)
def _derivative(
    y: np.ndarray,
    epoch_jd: float,
    plant: _Runtime,
    step_start: np.ndarray | None = None,
    ignore_thruster_force: bool = False,
) -> np.ndarray:
    q = y[layout.QUATERNION].copy()
    q /= np.sqrt(np.dot(q, q))
    omega = y[layout.RATES]
    position = y[layout.POSITION]
    velocity = y[layout.VELOCITY]
    conditions = _environment_conditions(position, velocity, epoch_jd, plant)
    rot = quaternion_to_dcm(q)
    acceleration, torque = _force_and_torque(
        position, rot, epoch_jd, plant, conditions, ignore_thruster_force
    )

    # ADCS/Satellite uses total inertia in H and inertia excluding rotor spin
    # axes in the angular-acceleration solve.
    angular_momentum = plant.inertia @ omega
    if plant.wheel_axes.shape[0] == 0:
        angular_acceleration = plant.inverse_inertia @ (torque - np.cross(omega, angular_momentum))
    else:
        for wheel in range(plant.wheel_axes.shape[0]):
            angular_momentum += plant.wheel_axes[wheel] * y[layout.BASE_SIZE + wheel]
        angular_acceleration = plant.inverse_bus_inertia @ (
            torque - np.cross(omega, angular_momentum)
        )
    dy = np.empty(y.size)
    dy[layout.QUATERNION] = quaternion_derivative(q, omega)
    dy[layout.RATES] = angular_acceleration
    dy[layout.POSITION] = velocity
    dy[layout.VELOCITY] = acceleration
    if plant.wheel_axes.shape[0] != 0:
        _wheel_derivative(
            dy,
            y,
            q,
            omega,
            position,
            velocity,
            epoch_jd,
            conditions,
            torque,
            angular_momentum,
            angular_acceleration,
            plant,
            y if step_start is None else step_start,
        )
    return dy


@njit(cache=True, nogil=True)
def _wheel_step_fraction(start: np.ndarray, trial: np.ndarray, p: _Runtime) -> float:
    """Estimate the earliest crossing, transferring roundoff at a stop to the body."""
    fraction = 1.0
    correction = np.zeros(3)
    for i in range(p.wheel_commands.size):
        before, after = start[layout.BASE_SIZE + i], trial[layout.BASE_SIZE + i]
        if not np.isfinite(after):
            raise ValueError("RK4 produced non-finite wheel momentum")
        limit = p.wheel_max_momentum[i]
        if not np.isfinite(limit):
            continue
        tol = 32.0 * np.finfo(np.float64).eps * max(limit, abs(after))
        stop = np.copysign(limit, after)
        excess = abs(after) - limit
        crossing = before < stop if stop > 0.0 else before > stop
        approaching = after > before if stop > 0.0 else after < before
        if excess > tol and crossing:
            fraction = min(fraction, (stop - before) / (after - before))
        elif excess > 0.0 or (excess >= -tol and approaching):
            correction += p.wheel_axes[i] * (after - stop)
            trial[layout.BASE_SIZE + i] = stop
    if correction[0] != 0.0 or correction[1] != 0.0 or correction[2] != 0.0:
        trial[layout.RATES] += p.inverse_inertia @ correction
    return fraction


# Inline only this wrapper: it binds the ``rates`` callback, so a standalone
# entry cannot be cached (Numba treats the dispatcher as a dynamic global),
# while inlining into ``_rk4_step`` keeps that entry cacheable.  The heavy
# helpers it calls stay standalone, so the four stages do not duplicate them.
@njit(cache=True, nogil=True, inline="always")
def rk4_with_wheel_events(
    y: np.ndarray,
    epoch_jd: float,
    dt: float,
    p: _Runtime,
    rates: Callable[[np.ndarray, float, _Runtime, np.ndarray], np.ndarray],
    orbit_after: Callable[..., tuple[np.ndarray, np.ndarray]] | None = None,
    orbit_data: tuple[float, np.ndarray, float, float] | None = None,
) -> np.ndarray:
    """Resolve wheel stops within one command interval.

    The coupled and frozen-orbit kernels supply their own derivatives. The
    split solver also samples its independent orbit at offsets from the
    original step, including on retries. All callbacks compile with Numba.
    """
    start = y
    elapsed = 0.0
    h = dt
    for _ in range(64 * (1 + p.wheel_commands.size)):
        end = dt if h == dt - elapsed else elapsed + h
        if not np.isfinite(end) or end <= elapsed:
            raise ValueError("RK4 wheel saturation event made no progress")
        epoch = epoch_jd + elapsed / SECONDS_PER_DAY
        mid_jd = epoch + 0.5 * h / SECONDS_PER_DAY
        midpoint = endpoint = None
        if orbit_after is not None and orbit_data is not None:
            mu, record, initial_jd, orbit_elapsed = orbit_data
            midpoint = orbit_after(y, mu, record, initial_jd, orbit_elapsed, elapsed + 0.5 * h)
            endpoint = orbit_after(y, mu, record, initial_jd, orbit_elapsed, end)

        k1 = rates(start, epoch, p, start)
        stage = start + 0.5 * h * k1
        if midpoint is not None:
            stage[layout.POSITION], stage[layout.VELOCITY] = midpoint
        k2 = rates(stage, mid_jd, p, start)
        stage = start + 0.5 * h * k2
        if midpoint is not None:
            stage[layout.POSITION], stage[layout.VELOCITY] = midpoint
        k3 = rates(stage, mid_jd, p, start)
        stage = start + h * k3
        if endpoint is not None:
            stage[layout.POSITION], stage[layout.VELOCITY] = endpoint
        k4 = rates(stage, epoch + h / SECONDS_PER_DAY, p, start)
        trial = start + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if endpoint is not None:
            trial[layout.POSITION], trial[layout.VELOCITY] = endpoint

        # Retry from the same accepted state. Nonconstant wheel rates
        # can take more than one trial to locate the first stop.
        if p.wheel_commands.size:
            fraction = _wheel_step_fraction(start, trial, p)
            if fraction < 1.0:
                shorter = h * fraction
                if shorter <= 0.0 or shorter >= h or elapsed + shorter == elapsed:
                    raise ValueError("RK4 wheel saturation event made no progress")
                h = shorter
                continue
        trial[layout.QUATERNION] /= np.sqrt(
            np.dot(trial[layout.QUATERNION], trial[layout.QUATERNION])
        )
        if end == dt:
            return trial
        start = trial
        elapsed = end
        h = dt - elapsed
    raise ValueError("RK4 wheel saturation events did not converge within one step")


class _SelectedModels(NamedTuple):
    """The one instance of each built-in model type that the kernels apply."""

    drag_force: "ProjectedAreaDragForceModel | SentmanDragForceModel | None"
    drag_torque: "ProjectedAreaDragTorqueModel | SentmanDragTorqueModel | None"
    srp_force: "ProjectedAreaSRPForceModel | None"
    srp_torque: "ProjectedAreaSRPTorqueModel | None"
    gravity_gradient: "StaticGravityGradientModel | None"
    residual_dipole: "StaticResidualDipoleModel | None"
    third_body: "LunisolarForceModel | None"
    zonal: "ZonalForceModel | None"


def _check_model_counts(force_models: list[object], torque_models: list[object]) -> None:
    """Reject a second instance of a model type the kernels apply once."""
    from GenADCS.backends.python.dynamics import (
        LunisolarForceModel,
        ProjectedAreaDragForceModel,
        ProjectedAreaDragTorqueModel,
        ProjectedAreaSRPForceModel,
        ProjectedAreaSRPTorqueModel,
        SentmanDragForceModel,
        SentmanDragTorqueModel,
        StaticGravityGradientModel,
        StaticResidualDipoleModel,
        ZonalForceModel,
    )

    drag_force_types = (ProjectedAreaDragForceModel, SentmanDragForceModel)
    drag_torque_types = (ProjectedAreaDragTorqueModel, SentmanDragTorqueModel)
    if sum(isinstance(m, drag_force_types) for m in force_models) > 1:
        raise ValueError("dynamics.forces may contain at most one drag force model")
    if sum(isinstance(m, drag_torque_types) for m in torque_models) > 1:
        raise ValueError("dynamics.torques may contain at most one drag torque model")
    # The kernels apply one instance of each model type, so a second one
    # would be dropped. Constant torques and body-fixed forces are summed.
    for label, models, single_types in (
        (
            "forces",
            force_models,
            (ZonalForceModel, LunisolarForceModel, ProjectedAreaSRPForceModel),
        ),
        (
            "torques",
            torque_models,
            (
                StaticGravityGradientModel,
                StaticResidualDipoleModel,
                ProjectedAreaSRPTorqueModel,
            ),
        ),
    ):
        for single_type in single_types:
            if sum(isinstance(m, single_type) for m in models) > 1:
                raise ValueError(f"dynamics.{label} may contain at most one {single_type.__name__}")


def _select_models(force_models: list[object], torque_models: list[object]) -> _SelectedModels:
    """Pick each built-in model the kernels evaluate, or ``None``."""
    from GenADCS.backends.python.dynamics import (
        LunisolarForceModel,
        ProjectedAreaDragForceModel,
        ProjectedAreaDragTorqueModel,
        ProjectedAreaSRPForceModel,
        ProjectedAreaSRPTorqueModel,
        SentmanDragForceModel,
        SentmanDragTorqueModel,
        StaticGravityGradientModel,
        StaticResidualDipoleModel,
        ZonalForceModel,
    )

    drag_force_types = (ProjectedAreaDragForceModel, SentmanDragForceModel)
    drag_torque_types = (ProjectedAreaDragTorqueModel, SentmanDragTorqueModel)
    return _SelectedModels(
        drag_force=next((m for m in force_models if isinstance(m, drag_force_types)), None),
        drag_torque=next((m for m in torque_models if isinstance(m, drag_torque_types)), None),
        srp_force=next(
            (m for m in force_models if isinstance(m, ProjectedAreaSRPForceModel)), None
        ),
        srp_torque=next(
            (m for m in torque_models if isinstance(m, ProjectedAreaSRPTorqueModel)), None
        ),
        gravity_gradient=next(
            (m for m in torque_models if isinstance(m, StaticGravityGradientModel)), None
        ),
        residual_dipole=next(
            (m for m in torque_models if isinstance(m, StaticResidualDipoleModel)), None
        ),
        third_body=next((m for m in force_models if isinstance(m, LunisolarForceModel)), None),
        zonal=next((m for m in force_models if isinstance(m, ZonalForceModel)), None),
    )


def _sentman_parameters(models: _SelectedModels) -> np.ndarray:
    """Gas-surface parameters shared by the Sentman drag models (zeros without one)."""
    from GenADCS.backends.python.dynamics import SentmanDragForceModel, SentmanDragTorqueModel

    sentman_models = [
        m
        for m in (models.drag_force, models.drag_torque)
        if isinstance(m, (SentmanDragForceModel, SentmanDragTorqueModel))
    ]
    sentman_parameters = np.zeros(4)
    for model in sentman_models:
        values = np.array(
            [
                model.gas_temperature,
                model.wall_temperature,
                model.accommodation,
                model.molecular_mass_amu,
            ],
            dtype=np.float64,
        )
        if model is sentman_models[0]:
            sentman_parameters = values
        elif not np.array_equal(values, sentman_parameters):
            raise ValueError(
                "Sentman drag force and torque models must share gas-surface parameters"
            )
    return sentman_parameters


def _check_model_types(force_models: list[object], torque_models: list[object]) -> None:
    """Accept only the exact built-in model types, each in its own list."""
    from GenADCS.backends.python.dynamics import (
        BodyFixedForceModel,
        ConstantTorqueModel,
        LunisolarForceModel,
        ProjectedAreaDragForceModel,
        ProjectedAreaDragTorqueModel,
        ProjectedAreaSRPForceModel,
        ProjectedAreaSRPTorqueModel,
        SentmanDragForceModel,
        SentmanDragTorqueModel,
        StaticGravityGradientModel,
        StaticResidualDipoleModel,
        ZonalForceModel,
    )

    supported = (
        ProjectedAreaDragForceModel,
        ProjectedAreaDragTorqueModel,
        ProjectedAreaSRPForceModel,
        ProjectedAreaSRPTorqueModel,
        SentmanDragForceModel,
        SentmanDragTorqueModel,
        StaticGravityGradientModel,
        StaticResidualDipoleModel,
        LunisolarForceModel,
        ZonalForceModel,
        ConstantTorqueModel,
        BodyFixedForceModel,
    )
    # Exact types only: the compiled kernels evaluate the built-in physics,
    # so a subclass with its own evaluate() would be ignored without a word.
    if any(type(model) not in supported for model in force_models + torque_models):
        raise TypeError(
            "dynamics lists contain an unsupported force or torque model "
            "(subclasses of the built-in models are not supported)"
        )
    if any(
        isinstance(
            model,
            (
                ProjectedAreaDragForceModel,
                SentmanDragForceModel,
                ProjectedAreaSRPForceModel,
                LunisolarForceModel,
                ZonalForceModel,
                BodyFixedForceModel,
            ),
        )
        for model in torque_models
    ):
        raise TypeError("force models must be placed in dynamics.forces")
    if any(
        isinstance(
            model,
            (
                ProjectedAreaDragTorqueModel,
                SentmanDragTorqueModel,
                ProjectedAreaSRPTorqueModel,
                StaticGravityGradientModel,
                StaticResidualDipoleModel,
                ConstantTorqueModel,
            ),
        )
        for model in force_models
    ):
        raise TypeError("torque models must be placed in dynamics.torques")


def _compiled_environment(
    environment: Environment, models: _SelectedModels, mass: float
) -> tuple[object, bool, bool]:
    """Check the environment models the kernels need; returns the ephemeris and atmosphere kind."""
    from GenADCS.backends.shared.ephemeris import ephemeris_path
    from GenADCS.backends.shared.validation import is_builtin_environment_model

    has_drag = models.drag_force is not None or models.drag_torque is not None
    has_srp = models.srp_force is not None or models.srp_torque is not None
    atmosphere = environment.atmosphere
    # Both native SMAD bindings expose the same altitude and log-density arrays.
    # Identify them even when only an estimator uses drag, otherwise it would
    # silently select the fallback NRLMSISE-00 predictor.
    uses_smad = is_builtin_environment_model(atmosphere, ("SMADAtmosphere",))
    uses_nrl = is_builtin_environment_model(atmosphere, ("NRLMSISE00",))
    if has_drag and not (uses_smad or uses_nrl):
        raise ValueError(
            "compiled drag requires environment.atmosphere=NRLMSISE00() or SMADAtmosphere()"
        )
    ephemeris = environment.ephemeris
    if not isinstance(ephemeris, DE421) and is_builtin_environment_model(ephemeris, ("DE421",)):
        # Use the configured native file, including when only the predictor
        # needs the Sun. The C++ model does not expose the SPK arrays.
        ephemeris = DE421(ephemeris_path(ephemeris, models.third_body, mass))
    if (has_srp or models.third_body is not None) and type(ephemeris) is not DE421:
        raise ValueError("compiled SRP and third-body forces require environment.ephemeris=DE421()")
    if models.residual_dipole is not None and not isinstance(
        environment.magnetic_field, (IGRF14, CHAOS8, WMM)
    ):
        raise ValueError("compiled residual dipole requires IGRF14, CHAOS8 or WMM")
    return ephemeris, uses_smad, uses_nrl


def _check_model_geometry(
    models: _SelectedModels,
    panels: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    inertia: np.ndarray,
    ephemeris: object,
    mass: float,
) -> None:
    """Require the prepared models to match the satellite and the ephemeris."""
    from GenADCS.backends.python.dynamics import SentmanDragForceModel, SentmanDragTorqueModel

    normals, arms, areas, coefficients = panels
    for flag, model in (
        ("drag_force", models.drag_force),
        ("drag_torque", models.drag_torque),
        ("srp_force", models.srp_force),
        ("srp_torque", models.srp_torque),
    ):
        if model is not None:
            if isinstance(model, (SentmanDragForceModel, SentmanDragTorqueModel)):
                # Sentman computes its coefficients; only the panels must match.
                if (
                    not np.array_equal(_prepared_array(model, "normals_b"), normals)
                    or not np.array_equal(_prepared_array(model, "arms_b"), arms)
                    or not np.array_equal(_prepared_array(model, "areas"), areas)
                ):
                    raise ValueError(f"{flag}_model geometry differs from satellite.geometry")
                continue
            expected = coefficients[:, 0] if flag.startswith("drag") else coefficients[:, 1:4]
            actual = (
                _prepared_array(model, "drag_coefficients")
                if flag.startswith("drag")
                else _prepared_array(model, "optical_coefficients")
            )
            if (
                not np.array_equal(_prepared_array(model, "normals_b"), normals)
                or not np.array_equal(_prepared_array(model, "arms_b"), arms)
                or not np.array_equal(_prepared_array(model, "areas"), areas)
                or not np.array_equal(actual, expected)
            ):
                raise ValueError(f"{flag}_model geometry differs from satellite.geometry")
    if models.gravity_gradient is not None and not np.array_equal(
        _prepared_array(models.gravity_gradient, "inertia_b"), inertia
    ):
        raise ValueError("gravity_gradient_model inertia differs from satellite.geometry")
    if models.third_body is not None and isinstance(ephemeris, DE421):
        model = models.third_body
        if (
            model.mass != mass
            or type(model.ephemeris) is not DE421
            or model.segments is not _prepared_array(ephemeris, "_segments")
        ):
            raise ValueError(
                "third_body_model mass or ephemeris differs from the simulation configuration"
            )


def _atmosphere_tables(
    atmosphere: object, uses_smad: bool, uses_nrl: bool
) -> tuple[int, np.ndarray, np.ndarray]:
    """Compiled atmosphere kind and the SMAD altitude and log-density tables."""
    atmosphere_kind = ATMOSPHERE_NONE
    atmosphere_altitude_km = np.empty(0)
    atmosphere_log_density = np.empty(0)
    if uses_nrl:
        atmosphere_kind = ATMOSPHERE_NRLMSISE00
    elif uses_smad:
        atmosphere_kind = ATMOSPHERE_SMAD
        atmosphere_altitude_km = np.ascontiguousarray(
            _prepared_array(atmosphere, "altitude_range"), dtype=np.float64
        )
        atmosphere_log_density = np.ascontiguousarray(
            _prepared_array(atmosphere, "log_density"), dtype=np.float64
        )
    return atmosphere_kind, atmosphere_altitude_km, atmosphere_log_density


def _ephemeris_tables(ephemeris: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """DE421 segment, time and coefficient tables (empty without an ephemeris)."""
    ephemeris_segments = (
        _prepared_array(ephemeris, "_segments")
        if ephemeris is not None
        else np.empty((0, 5), dtype=np.int64)
    )
    ephemeris_times = (
        _prepared_array(ephemeris, "_times") if ephemeris is not None else np.empty((0, 2))
    )
    ephemeris_data = _prepared_array(ephemeris, "_data") if ephemeris is not None else np.empty(0)
    return ephemeris_segments, ephemeris_times, ephemeris_data


def _magnetic_tables(
    magnetic: object,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Compiled field kind with its epochs and Gauss coefficient tables."""
    magnetic_kind = (
        MAGNETIC_IGRF14
        if isinstance(magnetic, IGRF14)
        else MAGNETIC_CHAOS8
        if isinstance(magnetic, CHAOS8)
        else MAGNETIC_WMM
        if isinstance(magnetic, WMM)
        else MAGNETIC_NONE
    )
    magnetic_times = np.empty(0)
    magnetic_g = np.empty((0, 0, 0))
    magnetic_h = np.empty((0, 0, 0))
    magnetic_static_g = np.empty((0, 0))
    magnetic_static_h = np.empty((0, 0))
    magnetic_include_static = False
    if isinstance(magnetic, IGRF14):
        magnetic_times = _prepared_array(magnetic, "_epochs")
        magnetic_g = _prepared_array(magnetic, "_g")
        magnetic_h = _prepared_array(magnetic, "_h")
    elif isinstance(magnetic, CHAOS8):
        magnetic_times = _prepared_array(magnetic, "_times")
        magnetic_g = _prepared_array(magnetic, "_g")
        magnetic_h = _prepared_array(magnetic, "_h")
        magnetic_static_g = _prepared_array(magnetic, "_static_g")
        magnetic_static_h = _prepared_array(magnetic, "_static_h")
        magnetic_include_static = magnetic.include_static
    elif isinstance(magnetic, WMM):
        magnetic_times = _prepared_array(magnetic, "_epochs")
        magnetic_g = _prepared_array(magnetic, "_g")
        magnetic_h = _prepared_array(magnetic, "_h")
    return (
        magnetic_kind,
        magnetic_times,
        magnetic_g,
        magnetic_h,
        magnetic_static_g,
        magnetic_static_h,
        magnetic_include_static,
    )


def _prepare(  # pyright: ignore[reportUnusedFunction] -- imported by the coupled propagators.
    satellite: Satellite,
    environment: Environment,
    dynamics: DynamicsConfig,
    *,
    is_model: bool = False,
) -> _Runtime:
    from GenADCS.backends.python.dynamics import (
        SentmanDragForceModel,
        SentmanDragTorqueModel,
    )
    from GenADCS.backends.python.dynamics._body_disturbances import (
        prepare_body_disturbances,
    )
    from GenADCS.backends.python.dynamics._geometry import prepare_panels
    from GenADCS.backends.shared.magnetic_setup import check_magnetic_model
    from GenADCS.backends.shared.space_weather import estimator_needs_drag, space_weather_runtime

    check_magnetic_model(satellite.adcs, environment.magnetic_field, native=False)
    force_models = dynamics.forces
    torque_models = dynamics.torques
    _check_model_counts(force_models, torque_models)
    models = _select_models(force_models, torque_models)
    sentman_force = isinstance(models.drag_force, SentmanDragForceModel)
    sentman_torque = isinstance(models.drag_torque, SentmanDragTorqueModel)
    sentman_parameters = _sentman_parameters(models)
    drag_force, drag_torque = (
        models.drag_force is not None,
        models.drag_torque is not None,
    )
    srp_force, srp_torque = models.srp_force is not None, models.srp_torque is not None
    gravity_gradient = models.gravity_gradient is not None
    residual_dipole = models.residual_dipole is not None
    third_body = models.third_body is not None

    geometry = satellite.geometry
    mass = float(geometry.mass)
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("geometry.mass must be finite and positive")
    inertia = symmetric_geometry_inertia(geometry.inertia)
    if np.linalg.eigvalsh(inertia).min() <= 0:
        raise ValueError("geometry.inertia must be positive definite")
    com = np.asarray(getattr(geometry, "center_of_mass", np.zeros(3)), dtype=np.float64)
    actuators = prepare_actuators(satellite.adcs, inertia, com, is_model=is_model)
    body = environment.planetary_body
    mu, radius = float(body.gravitational_parameter), float(body.reference_radius)
    if not np.isfinite(mu) or not np.isfinite(radius) or mu <= 0 or radius <= 0:
        raise ValueError("planetary body requires positive finite mu and radius")

    _check_model_types(force_models, torque_models)
    has_drag = drag_force or drag_torque
    ephemeris, uses_smad, uses_nrl = _compiled_environment(environment, models, mass)
    panels = prepare_panels(geometry)
    normals, arms, areas, coefficients = panels
    _check_model_geometry(models, panels, inertia, ephemeris, mass)
    atmosphere_kind, atmosphere_altitude_km, atmosphere_log_density = _atmosphere_tables(
        environment.atmosphere, uses_smad, uses_nrl
    )
    zonals = np.zeros(5)
    zonal_model = models.zonal
    if zonal_model is not None:
        # Written for the runtime's one radius (the body's); see the model.
        zonals[:] = zonal_model.coefficients_for_radius(radius)
    dipole = models.residual_dipole.dipole_b if models.residual_dipole is not None else np.zeros(3)
    ephemeris_segments, ephemeris_times, ephemeris_data = _ephemeris_tables(ephemeris)
    space_weather = space_weather_runtime(
        environment.atmosphere,
        include_record=has_drag or estimator_needs_drag(satellite.adcs),
    )
    (
        magnetic_kind,
        magnetic_times,
        magnetic_g,
        magnetic_h,
        magnetic_static_g,
        magnetic_static_h,
        magnetic_include_static,
    ) = _magnetic_tables(environment.magnetic_field)
    disturbances = prepare_body_disturbances(force_models, torque_models, com)
    return _Runtime(
        mu,
        radius,
        mass,
        np.ascontiguousarray(np.linalg.inv(inertia)),
        inertia,
        np.ascontiguousarray(zonals),
        drag_force,
        drag_torque,
        sentman_force,
        sentman_torque,
        np.ascontiguousarray(sentman_parameters),
        srp_force,
        srp_torque,
        gravity_gradient,
        residual_dipole,
        third_body,
        normals,
        arms,
        areas,
        np.ascontiguousarray(coefficients[:, 0]),
        np.ascontiguousarray(coefficients[:, 1:4]),
        np.ascontiguousarray(dipole),
        space_weather["sw_start_jd"],
        space_weather["sw_f107"],
        space_weather["sw_f107a"],
        space_weather["sw_ap"],
        space_weather["sw_pinned"],
        space_weather["sw_fallback"],
        atmosphere_kind,
        atmosphere_altitude_km,
        atmosphere_log_density,
        ephemeris_segments,
        ephemeris_times,
        ephemeris_data,
        magnetic_kind,
        magnetic_times,
        magnetic_g,
        magnetic_h,
        magnetic_static_g,
        magnetic_static_h,
        magnetic_include_static,
        actuators.wheel_axes,
        actuators.wheel_inertias,
        actuators.inverse_bus_inertia,
        actuators.wheel_commands,
        actuators.wheel_commands,
        actuators.dipole_commands,
        actuators.wheel_max_torque,
        False,
        actuators.wheel_max_momentum,
        actuators.mtq_axes,
        actuators.mtq_max_dipole,
        actuators.dipole_commands,
        actuators.thruster_axes,
        actuators.thruster_arms,
        actuators.thruster_thrust,
        actuators.thruster_enabled,
        disturbances["disturbance_torque_nominal"],
        disturbances["disturbance_force_nominal"],
        disturbances["disturbance_factors"],
        disturbances["disturbance_profiles"],
        disturbances["disturbance_arms"],
        disturbances["disturbance_is_force"],
        disturbances["disturbance_streams"],
        disturbances["disturbance_torque_nominal"].copy(),
        disturbances["disturbance_force_nominal"].copy(),
        bool(disturbances["body_fixed_force"]),
    )


#: Fixed steps (or accepted adaptive steps) a compiled loop runs before control
#: returns to Python, so Ctrl-C raises ``KeyboardInterrupt`` promptly.
SIGNAL_CHUNK_STEPS = 2000


@njit(cache=True, nogil=True)
def check_integration_state(y: np.ndarray, radius: float) -> None:
    """Raise unless ``y`` is finite and its position is outside the body.

    The coupled layout holds the inertial position at ``y[layout.POSITION]``. Both
    failures stop the run instead of returning a meaningless trajectory.
    """
    for k in range(y.size):
        if not np.isfinite(y[k]):
            raise ValueError(
                "non-finite state: the integration diverged (a state component is NaN or infinite)"
            )
    r = y[layout.POSITION]
    if r[0] * r[0] + r[1] * r[1] + r[2] * r[2] < radius * radius:
        raise ValueError(
            "orbit is inside the central body: the position magnitude is below the body radius"
        )


# Public exports used by the coupled propagators.
RuntimeParameters = _Runtime
derivative = _derivative
prepare_runtime = _prepare
project_wheel_momentum = _project_wheel_momentum
