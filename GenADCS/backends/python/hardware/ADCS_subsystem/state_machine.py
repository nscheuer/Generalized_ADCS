"""Subsystem-level ADCS state machine and compiled Goal table."""

from __future__ import annotations
from GenADCS.backends.shared._runtime_spec import (
    MAGNETIC_CHAOS8,
    MAGNETIC_IGRF14,
    MAGNETIC_WMM,
)

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import NamedTuple

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.time._time_grid import time_reached
from GenADCS.backends.shared import goal_records as records
from GenADCS.backends.shared.device_masks import resolve_actuator_masks, resolve_sensor_mask
# Re-export the existing goal constants for callers of the state-machine module.
from GenADCS.backends.shared.goal_records import (
    GOAL_ALONG_TRACK as GOAL_ALONG_TRACK,
    GOAL_ANGULAR_RATE,
    GOAL_ANTI_BFIELD as GOAL_ANTI_BFIELD,
    GOAL_BFIELD,
    GOAL_COORDINATE,
    GOAL_COORDINATE_FMC,
    GOAL_CROSS_TRACK as GOAL_CROSS_TRACK,
    GOAL_NADIR,
    GOAL_NONE,
    GOAL_PERP_BFIELD,
    GOAL_QUATERNION,
    GOAL_SUN,
    GOAL_TWO_VECTOR,
    GOAL_VECTOR,
    GOAL_VELOCITY as GOAL_VELOCITY,
    GOAL_ZENITH as GOAL_ZENITH,
)
from GenADCS.backends.shared.mission import adcs_timeline, freeze_mapping

from .controllers import Controller, NoController
from .controllers.runtime import ControllerTable
from .estimator.attitude_estimator.base import AttitudeEstimator
from .goals import CoordinateGoal, Goal, NoGoal
from .goals._bfield_kernels import _bfield_goal
from .goals._orbital_kernels import _reference as _orbital_goal_ref
from .goals.coordinate_goal import _coordinate_fmc_rate, _coordinate_reference
from .goals.vector_goal import (
    _vector_boresight_reference,  # pyright: ignore[reportPrivateUsage] -- compiled goal dispatch
    fixed_attitude,
)

# Re-export the existing goal constants for callers of the state-machine module.
GOAL_NONE = records.GOAL_NONE
GOAL_NADIR = records.GOAL_NADIR
GOAL_ZENITH = records.GOAL_ZENITH
GOAL_ALONG_TRACK = records.GOAL_ALONG_TRACK
GOAL_CROSS_TRACK = records.GOAL_CROSS_TRACK
GOAL_VELOCITY = records.GOAL_VELOCITY
GOAL_SUN = records.GOAL_SUN
GOAL_COORDINATE = records.GOAL_COORDINATE
GOAL_COORDINATE_FMC = records.GOAL_COORDINATE_FMC
GOAL_QUATERNION = records.GOAL_QUATERNION
GOAL_ANGULAR_RATE = records.GOAL_ANGULAR_RATE
GOAL_VECTOR = records.GOAL_VECTOR
GOAL_TWO_VECTOR = records.GOAL_TWO_VECTOR
GOAL_BFIELD = records.GOAL_BFIELD
GOAL_ANTI_BFIELD = records.GOAL_ANTI_BFIELD
GOAL_PERP_BFIELD = records.GOAL_PERP_BFIELD

# Keep the pointing axis even when the compiled goal is only a fixed quaternion.
_GOAL_AXIS = 7
_GOAL_PARAM_WIDTH = _GOAL_AXIS + 3


class GoalTable:
    """Registry that flattens heterogeneous ``Goal`` objects into numeric arrays."""

    def __init__(self) -> None:
        self.kinds: list[int] = [GOAL_NONE]
        self.params: list[np.ndarray] = [np.zeros(_GOAL_PARAM_WIDTH, dtype=np.float64)]
        self.names: list[str] = ["NoGoal"]

    def register(self, goal: Goal | None) -> int:
        config = records.lower_goal(goal)
        if isinstance(config, records.Inactive):
            return 0
        p = np.zeros(_GOAL_PARAM_WIDTH, dtype=np.float64)
        kind = config.kind
        label = records.SPECS[kind].name
        if isinstance(config, (records.Pointing, records.Sun)):
            p[:3] = config.boresight
            p[3] = float(config.constrain_roll)
            if isinstance(config, records.Sun):
                p[4] = float(config.roll_reference == "orbit_normal")
        elif isinstance(config, records.ForwardMotion):
            p[:3] = CoordinateGoal.geodetic_to_ecef(config.lat_deg, config.lon_deg, 0.0)
            p[3] = config.fmc_level
            p[4] = math.radians(config.max_off_nadir_deg)
            p[5] = config.alt_km * 1000.0
            p[6] = float(config.constrain_roll)
            label = f"{label}({config.lat_deg:.2f}, {config.lon_deg:.2f}, fmc={config.fmc_level:g})"
        elif isinstance(config, records.Coordinate):
            p[:3] = CoordinateGoal.geodetic_to_ecef(config.lat_deg, config.lon_deg, config.alt_km)
            p[3:6] = config.boresight
            p[6] = float(config.constrain_roll)
            label = f"{label}({config.lat_deg:.2f}, {config.lon_deg:.2f})"
        elif isinstance(config, records.Attitude):
            p[:4] = config.quaternion
            p[4:7] = config.rate
        elif isinstance(config, records.Rate):
            p[:3] = config.rate
        elif isinstance(config, records.Axis):
            if config.constrain_roll:
                p[:4] = fixed_attitude(
                    np.asarray(config.inertial_vector),
                    np.asarray(config.body_axis),
                    np.asarray(config.inertial_roll),
                    np.asarray(config.body_roll),
                )
                p[6] = 1.0
            else:
                p[:3] = config.inertial_vector
                p[3:6] = config.body_axis
        else:  # Triad
            p[:4] = fixed_attitude(
                np.asarray(config.inertial_first),
                np.asarray(config.body_first),
                np.asarray(config.inertial_second),
                np.asarray(config.body_second),
            )
        if isinstance(config, (records.Pointing, records.Sun, records.Coordinate)):
            p[_GOAL_AXIS:] = config.boresight
        elif isinstance(config, records.Axis):
            p[_GOAL_AXIS:] = config.body_axis
        elif isinstance(config, records.Triad):
            p[_GOAL_AXIS:] = config.body_first
        else:
            p[_GOAL_AXIS + 2] = 1.0
        idx = len(self.kinds)
        self.kinds.append(kind)
        self.params.append(p)
        self.names.append(label)
        return idx

    def to_arrays(self) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
        return (
            np.asarray(self.kinds, dtype=np.int64),
            np.vstack(self.params),
            tuple(self.names),
        )


def compile_sensor_mask(
    spec: Mapping[object, bool] | None,
    sensors: Sequence[object],
) -> np.ndarray:
    """Compile a sensor enable/disable dict into an ``int8`` mask (``-1`` = unchanged).

    The keys are resolved by ``GenADCS.backends.shared.device_masks``, which
    every backend uses.
    """
    return np.array(resolve_sensor_mask(spec, sensors), dtype=np.int8)


def compile_actuator_masks(
    spec: Mapping[object, bool] | None,
    reaction_wheels: Sequence[object],
    magnetorquers: Sequence[object],
    thrusters: Sequence[object] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Compile an actuator enable/disable dict into ``(rw_mask, mtq_mask)``."""
    rw_mask, mtq_mask, _ = resolve_actuator_masks(spec, reaction_wheels, magnetorquers, thrusters)
    return np.array(rw_mask, dtype=np.int8), np.array(mtq_mask, dtype=np.int8)


def compile_thruster_mask(
    spec: Mapping[object, bool] | None,
    thrusters: Sequence[object],
) -> np.ndarray:
    """Compile a thruster enable/disable dict into an int8 mask."""
    return np.array(resolve_actuator_masks(spec, (), (), thrusters, strict=False)[2], dtype=np.int8)


@njit(cache=True, nogil=True, inline="always")
def apply_hw_mask(mask: np.ndarray, enabled: np.ndarray) -> None:
    """Apply an ``int8`` tri-state mask (``-1`` unchanged, ``0`` off, ``1`` on) in-place."""
    for i in range(enabled.size):
        m = mask[i]
        if m == 0:
            enabled[i] = False
        elif m == 1:
            enabled[i] = True


@njit(cache=True, nogil=True, inline="always")
def enabled_bitmask(enabled: np.ndarray) -> int:
    """Pack up to 62 enable flags into an integer, bit ``i`` for item ``i``."""
    mask = 0
    for i in range(min(enabled.size, 62)):
        if enabled[i]:
            mask |= 1 << i
    return mask


@dataclass(frozen=True, slots=True)
class ADCSMode:
    """One ADCS operating mode (e.g. ``detumble``, ``nominal``, ``safe``)."""

    name: str
    goal: Goal = field(default_factory=NoGoal)
    controller: Controller | str = field(default_factory=NoController)
    estimator: object = field(default=None)
    reset_estimator: bool = False
    sensors: Mapping[object, bool] = field(default_factory=dict)
    actuators: Mapping[object, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sensors", freeze_mapping(self.sensors))
        object.__setattr__(self, "actuators", freeze_mapping(self.actuators))
        if not self.name:
            raise ValueError("ADCSMode name must be nonempty")
        if (
            type(self.controller).__name__ == "MagSpin"
            and records.goal_kind(self.goal) == GOAL_QUATERNION
        ):
            raise ValueError(
                "MagSpin is a vector-pointing controller and cannot be used with QuaternionGoal"
            )


@dataclass(frozen=True, slots=True)
class ADCSStateMachine:
    """Subsystem-level ADCS state machine (standalone or OBC-commanded)."""

    initial: str
    modes: Sequence[ADCSMode]
    timeline: Sequence[tuple[float, str | Goal]] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "modes", tuple(self.modes))
        object.__setattr__(self, "timeline", adcs_timeline(self.timeline))
        if not self.modes:
            raise ValueError("ADCSStateMachine requires at least one ADCSMode")
        names = [m.name for m in self.modes]
        if len(set(names)) != len(names):
            raise ValueError("duplicate ADCSMode names")
        if self.initial not in names:
            raise ValueError(f"initial ADCS mode {self.initial!r} not found")
        for t, item in self.timeline:
            if not math.isfinite(t) or t < 0.0:
                raise ValueError("ADCS timeline times must be finite and nonnegative")
            if isinstance(item, str) and item not in names:
                raise ValueError(f"unknown ADCS mode in timeline: {item!r}")


class ADCSSMRuntime(NamedTuple):
    """Compiled Numba tables for the ADCS subsystem state machine."""

    enabled: bool
    initial_mode: int
    mode_default_goal: np.ndarray
    mode_default_controller: np.ndarray
    mode_default_estimator: np.ndarray
    mode_reset_estimator: np.ndarray
    mode_sensor_mask: np.ndarray
    mode_rw_mask: np.ndarray
    mode_mtq_mask: np.ndarray
    mode_thruster_mask: np.ndarray
    # Standalone timeline (terminated by inf / -1):
    tl_times: np.ndarray
    tl_modes: np.ndarray
    tl_goals: np.ndarray
    # Unified Goal table:
    goal_kinds: np.ndarray
    goal_params: np.ndarray
    # Python-side metadata:
    mode_names: tuple[str, ...]
    goal_names: tuple[str, ...]


def prepare_adcs_sm(
    adcs_sm: ADCSStateMachine | None,
    goal_table: GoalTable | None = None,
    controller_table: ControllerTable | None = None,
    sensors: Sequence[object] = (),
    reaction_wheels: Sequence[object] = (),
    magnetorquers: Sequence[object] = (),
    thrusters: Sequence[object] = (),
    estimator_table: object | None = None,
    estimator_inherit: int = 0,
) -> ADCSSMRuntime:
    """Flatten ``ADCSStateMachine`` into Numba arrays."""
    if goal_table is None:
        goal_table = GoalTable()
    if controller_table is None:
        controller_table = ControllerTable()
    n_sensors = len(sensors)
    n_rw = len(reaction_wheels)
    n_mtq = len(magnetorquers)
    n_thr = len(thrusters)
    if adcs_sm is None:
        g_kinds, g_params, g_names = goal_table.to_arrays()
        return ADCSSMRuntime(
            enabled=False,
            initial_mode=0,
            mode_default_goal=np.zeros(1, dtype=np.int64),
            mode_default_controller=np.zeros(1, dtype=np.int64),
            mode_default_estimator=np.zeros(1, dtype=np.int64),
            mode_reset_estimator=np.zeros(1, dtype=np.bool_),
            mode_sensor_mask=np.full((1, n_sensors), -1, dtype=np.int8),
            mode_rw_mask=np.full((1, n_rw), -1, dtype=np.int8),
            mode_mtq_mask=np.full((1, n_mtq), -1, dtype=np.int8),
            mode_thruster_mask=np.full((1, n_thr), -1, dtype=np.int8),
            tl_times=np.array([np.inf], dtype=np.float64),
            tl_modes=np.array([-1], dtype=np.int64),
            tl_goals=np.array([-1], dtype=np.int64),
            goal_kinds=g_kinds,
            goal_params=g_params,
            mode_names=("default",),
            goal_names=g_names,
        )

    mode_to_id = {m.name: idx for idx, m in enumerate(adcs_sm.modes)}
    mode_names = tuple(m.name for m in adcs_sm.modes)
    n_modes = len(adcs_sm.modes)
    mode_default_goal = np.empty(n_modes, dtype=np.int64)
    mode_default_controller = np.zeros(n_modes, dtype=np.int64)
    mode_default_estimator = np.full(n_modes, estimator_inherit, dtype=np.int64)
    mode_reset_estimator = np.zeros(n_modes, dtype=np.bool_)
    mode_sensor_mask = np.full((n_modes, n_sensors), -1, dtype=np.int8)
    mode_rw_mask = np.full((n_modes, n_rw), -1, dtype=np.int8)
    mode_mtq_mask = np.full((n_modes, n_mtq), -1, dtype=np.int8)
    mode_thruster_mask = np.full((n_modes, n_thr), -1, dtype=np.int8)
    for idx, m in enumerate(adcs_sm.modes):
        mode_default_goal[idx] = goal_table.register(m.goal)
        if isinstance(m.controller, Controller):
            mode_default_controller[idx] = controller_table.register(m.controller)
        elif m.controller is not None:
            raise TypeError(
                f"ADCSMode {m.name!r} controller must be a Controller instance, "
                f"got {type(m.controller).__name__}"
            )
        if m.estimator is not None:
            if estimator_table is None:
                raise ValueError(
                    f"ADCSMode {m.name!r} selects an estimator but no estimator "
                    "table was provided"
                )
            if not isinstance(m.estimator, AttitudeEstimator):
                raise TypeError(
                    f"ADCSMode {m.name!r} estimator must be an AttitudeEstimator "
                    f"instance, got {type(m.estimator).__name__}"
                )
            mode_default_estimator[idx] = estimator_table.register(m.estimator)
        mode_reset_estimator[idx] = bool(m.reset_estimator)
        if m.sensors:
            mode_sensor_mask[idx] = compile_sensor_mask(m.sensors, sensors)
        if m.actuators:
            rw_m, mtq_m = compile_actuator_masks(
                m.actuators, reaction_wheels, magnetorquers, thrusters
            )
            mode_rw_mask[idx] = rw_m
            mode_mtq_mask[idx] = mtq_m
            mode_thruster_mask[idx] = compile_thruster_mask(m.actuators, thrusters)

    sorted_tl = sorted(adcs_sm.timeline, key=lambda item: item[0])
    tl_times = np.empty(len(sorted_tl) + 1, dtype=np.float64)
    tl_modes = np.empty(len(sorted_tl) + 1, dtype=np.int64)
    tl_goals = np.empty(len(sorted_tl) + 1, dtype=np.int64)
    for i, (t, item) in enumerate(sorted_tl):
        tl_times[i] = float(t)
        if isinstance(item, str):
            tl_modes[i] = mode_to_id[item]
            tl_goals[i] = mode_default_goal[tl_modes[i]]
        else:
            tl_modes[i] = -1
            tl_goals[i] = goal_table.register(item)
    tl_times[-1] = np.inf
    tl_modes[-1] = -1
    tl_goals[-1] = -1

    g_kinds, g_params, g_names = goal_table.to_arrays()
    return ADCSSMRuntime(
        enabled=True,
        initial_mode=mode_to_id[adcs_sm.initial],
        mode_default_goal=mode_default_goal,
        mode_default_controller=mode_default_controller,
        mode_default_estimator=mode_default_estimator,
        mode_reset_estimator=mode_reset_estimator,
        mode_sensor_mask=mode_sensor_mask,
        mode_rw_mask=mode_rw_mask,
        mode_mtq_mask=mode_mtq_mask,
        mode_thruster_mask=mode_thruster_mask,
        tl_times=tl_times,
        tl_modes=tl_modes,
        tl_goals=tl_goals,
        goal_kinds=g_kinds,
        goal_params=g_params,
        mode_names=mode_names,
        goal_names=g_names,
    )


def init_adcs_work(runtime: ADCSSMRuntime) -> np.ndarray:
    """Allocate mutable ADCS SM state ``[active_mode, active_goal, tl_idx]``."""
    work = np.empty(3, dtype=np.int64)
    work[0] = runtime.initial_mode
    work[1] = runtime.mode_default_goal[runtime.initial_mode]
    work[2] = 0
    return work


@njit(cache=True, nogil=True)
def step_adcs_sm(
    elapsed_s: float,
    adcs_sm: ADCSSMRuntime,
    work: np.ndarray,
    cmd_mode: int,
    cmd_goal: int,
) -> tuple[int, int]:
    """Update ADCS mode and active goal from OBC command or standalone timeline."""
    mode = work[0]
    goal = work[1]

    # 1. Apply OBC-commanded mode/goal if provided. A command is sent when an
    # OBC mode is entered, so it also drops an override goal when it names the
    # mode the ADCS is already in; the OBC's own goal binding comes after.
    if cmd_mode >= 0:
        mode = cmd_mode
        goal = adcs_sm.mode_default_goal[mode]
    if cmd_goal >= 0:
        goal = cmd_goal

    # 2. Apply standalone ADCS timeline events if due.
    tl_idx = work[2]
    while time_reached(elapsed_s, adcs_sm.tl_times[tl_idx]):
        next_m = adcs_sm.tl_modes[tl_idx]
        next_g = adcs_sm.tl_goals[tl_idx]
        if next_m >= 0:
            mode = next_m
        if next_g >= 0:
            goal = next_g
        tl_idx += 1
    work[2] = tl_idx
    work[0] = mode
    work[1] = goal
    return mode, goal


@njit(cache=True, nogil=True)
def goal_pointing_axis(index: int, params: np.ndarray) -> tuple[float, float, float]:
    """Body direction aligned to the primary target by the active goal."""
    if index <= 0 or index >= params.shape[0]:
        return (0.0, 0.0, 1.0)
    return (
        params[index, _GOAL_AXIS],
        params[index, _GOAL_AXIS + 1],
        params[index, _GOAL_AXIS + 2],
    )


@njit(cache=True, nogil=True)
def pointing_roll(index: int, kinds: np.ndarray, params: np.ndarray) -> int:
    """Return -1 for a goal without a sightline, 0 for free roll or 1 for fixed roll."""
    if index <= 0 or index >= kinds.size:
        return -1
    kind = kinds[index]
    if kind == GOAL_TWO_VECTOR:
        return 1
    if kind in (GOAL_VECTOR, GOAL_COORDINATE, GOAL_COORDINATE_FMC):
        return int(params[index, 6])
    if GOAL_NADIR <= kind <= GOAL_SUN or GOAL_BFIELD <= kind <= GOAL_PERP_BFIELD:
        return int(params[index, 3])
    return -1


@njit(cache=True, nogil=True)
def evaluate_goal(
    goal_idx: int,
    goal_kinds: np.ndarray,
    goal_params: np.ndarray,
    state: np.ndarray,
    epoch_jd: float,
    runtime,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate active goal index into ``(q_goal(4), w_goal(3))`` (NaN when unset)."""
    nan_q = np.full(4, np.nan, dtype=np.float64)
    nan_w = np.full(3, np.nan, dtype=np.float64)
    if goal_idx < 0 or goal_idx >= goal_kinds.size:
        return nan_q, nan_w
    kind = goal_kinds[goal_idx]
    if kind == GOAL_NONE:
        return nan_q, nan_w
    if kind >= GOAL_NADIR and kind <= GOAL_SUN:
        return _orbital_goal_ref(
            state,
            epoch_jd,
            runtime,
            kind - 1,
            goal_params[goal_idx, :3],
            goal_params[goal_idx, 3] != 0.0,
            goal_params[goal_idx, 4] != 0.0,
        )
    if kind == GOAL_COORDINATE:
        return _coordinate_reference(
            state,
            epoch_jd,
            goal_params[goal_idx, :3],
            runtime.mu,
            goal_params[goal_idx, 3:6],
            goal_params[goal_idx, 6] != 0.0,
        )
    if kind == GOAL_COORDINATE_FMC:
        return _coordinate_fmc_rate(
            state,
            epoch_jd,
            goal_params[goal_idx, :3],
            runtime.mu,
            goal_params[goal_idx, 3],
            goal_params[goal_idx, 4],
            goal_params[goal_idx, 5],
            goal_params[goal_idx, 6] != 0.0,
        )
    if kind == GOAL_QUATERNION:
        return goal_params[goal_idx, :4].copy(), goal_params[goal_idx, 4:7].copy()
    if kind == GOAL_ANGULAR_RATE:
        return nan_q, goal_params[goal_idx, :3].copy()
    if kind == GOAL_VECTOR:
        if goal_params[goal_idx, 6] != 0.0:
            return goal_params[goal_idx, :4].copy(), np.zeros(3, dtype=np.float64)
        return _vector_boresight_reference(
            state,
            goal_params[goal_idx, :3],
            goal_params[goal_idx, 3:6],
        )
    if kind == GOAL_TWO_VECTOR:
        return goal_params[goal_idx, :4].copy(), np.zeros(3, dtype=np.float64)
    if kind >= GOAL_BFIELD and kind <= GOAL_PERP_BFIELD:
        return _bfield_goal(
            state,
            epoch_jd,
            runtime,
            kind - GOAL_BFIELD,
            goal_params[goal_idx, :3],
            goal_params[goal_idx, 3] != 0.0,
        )
    raise ValueError("unknown goal code")


def require_goal_field_model(goal_kinds: np.ndarray, magnetic_kind: int) -> None:
    """Raise when a magnetic-field goal is compiled without a field model."""
    kinds = np.asarray(goal_kinds)
    if magnetic_kind not in (MAGNETIC_IGRF14, MAGNETIC_CHAOS8, MAGNETIC_WMM) and np.any(
        (kinds >= GOAL_BFIELD) & (kinds <= GOAL_PERP_BFIELD)
    ):
        raise ValueError(
            "BFieldGoal, AntiBFieldGoal and PerpBFieldGoal require "
            "environment.magnetic_field (IGRF14, CHAOS8 or WMM)"
        )
