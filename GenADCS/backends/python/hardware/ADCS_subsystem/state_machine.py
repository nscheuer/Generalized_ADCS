"""Subsystem-level ADCS state machine and compiled Goal table."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import NamedTuple, cast

import numpy as np
from numba import njit

from GenADCS.backends.python.helpers.math.time._time_grid import time_reached

from .controllers import Controller, NoController
from .controllers.runtime import ControllerTable
from .estimator.attitude_estimator.base import AttitudeEstimator
from .goals._bfield_kernels import _bfield_goal
from .goals._orbital_kernels import _reference as _orbital_goal_ref
from .goals.coordinate_goal import _coordinate_fmc_rate, _coordinate_reference
from .goals.vector_goal import _vector_boresight_reference
from .goals import (
    AlongTrackGoal,
    AngularRateGoal,
    AntiBFieldGoal,
    BFieldGoal,
    CoordinateFMCGoal,
    CoordinateGoal,
    CrossTrackGoal,
    Goal,
    NadirGoal,
    NoGoal,
    PerpBFieldGoal,
    QuaternionGoal,
    SunGoal,
    TwoVectorGoal,
    VectorGoal,
    VelocityGoal,
    ZenithGoal,
)

# Compiled Goal kind opcodes.
GOAL_NONE = 0
GOAL_NADIR = 1
GOAL_ZENITH = 2
GOAL_ALONG_TRACK = 3
GOAL_CROSS_TRACK = 4
GOAL_VELOCITY = 5
GOAL_SUN = 6
GOAL_COORDINATE = 7
GOAL_COORDINATE_FMC = 8
GOAL_QUATERNION = 9
GOAL_ANGULAR_RATE = 10
GOAL_VECTOR = 11
GOAL_TWO_VECTOR = 12
GOAL_BFIELD = 13
GOAL_ANTI_BFIELD = 14
GOAL_PERP_BFIELD = 15

_GOAL_PARAM_WIDTH = 7
_DUMMY_GOAL_STATE = np.array(
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 7e6, 0.0, 0.0, 0.0, 7500.0, 0.0],
    dtype=np.float64,
)


class GoalTable:
    """Registry that flattens heterogeneous ``Goal`` objects into numeric arrays."""

    def __init__(self) -> None:
        self.kinds: list[int] = [GOAL_NONE]
        self.params: list[np.ndarray] = [np.zeros(_GOAL_PARAM_WIDTH, dtype=np.float64)]
        self.names: list[str] = ["NoGoal"]

    def register(self, goal: Goal | None) -> int:
        if goal is None or isinstance(goal, NoGoal):
            return 0
        p = np.zeros(_GOAL_PARAM_WIDTH, dtype=np.float64)
        if isinstance(goal, NadirGoal):
            kind = GOAL_NADIR
            p[0:3] = goal._boresight
            p[3] = 1.0 if goal.constrain_roll else 0.0
            label = "NadirGoal"
        elif isinstance(goal, ZenithGoal):
            kind = GOAL_ZENITH
            p[0:3] = goal._boresight
            p[3] = 1.0 if goal.constrain_roll else 0.0
            label = "ZenithGoal"
        elif isinstance(goal, AlongTrackGoal):
            kind = GOAL_ALONG_TRACK
            p[0:3] = goal._boresight
            p[3] = 1.0 if goal.constrain_roll else 0.0
            label = "AlongTrackGoal"
        elif isinstance(goal, CrossTrackGoal):
            kind = GOAL_CROSS_TRACK
            p[0:3] = goal._boresight
            p[3] = 1.0 if goal.constrain_roll else 0.0
            label = "CrossTrackGoal"
        elif isinstance(goal, VelocityGoal):
            kind = GOAL_VELOCITY
            p[0:3] = goal._boresight
            p[3] = 1.0 if goal.constrain_roll else 0.0
            label = "VelocityGoal"
        elif isinstance(goal, SunGoal):
            kind = GOAL_SUN
            p[0:3] = goal._boresight
            p[3] = 1.0 if goal.constrain_roll else 0.0
            label = "SunGoal"
        elif isinstance(goal, BFieldGoal):
            kind = GOAL_BFIELD
            p[0:3] = goal._boresight
            p[3] = 1.0 if goal.constrain_roll else 0.0
            label = "BFieldGoal"
        elif isinstance(goal, AntiBFieldGoal):
            kind = GOAL_ANTI_BFIELD
            p[0:3] = goal._boresight
            p[3] = 1.0 if goal.constrain_roll else 0.0
            label = "AntiBFieldGoal"
        elif isinstance(goal, PerpBFieldGoal):
            kind = GOAL_PERP_BFIELD
            p[0:3] = goal._boresight
            p[3] = 1.0 if goal.constrain_roll else 0.0
            label = "PerpBFieldGoal"
        elif isinstance(goal, CoordinateFMCGoal):
            kind = GOAL_COORDINATE_FMC
            p[0:3] = goal._geodetic_to_ecef(goal.lat_deg, goal.lon_deg, 0.0)
            p[3] = float(goal.fmc_level)
            p[4] = math.radians(goal.max_off_nadir_deg)
            p[5] = goal.alt_km * 1000.0
            label = f"CoordinateFMCGoal({goal.lat_deg:.2f}, {goal.lon_deg:.2f}, fmc={goal.fmc_level:g})"
        elif isinstance(goal, CoordinateGoal):
            kind = GOAL_COORDINATE
            p[0:3] = goal.target_ecef_m
            p[3:6] = goal._boresight
            label = f"CoordinateGoal({goal.lat_deg:.2f}, {goal.lon_deg:.2f})"
        elif isinstance(goal, QuaternionGoal):
            kind = GOAL_QUATERNION
            p[0:4] = goal.quaternion
            p[4:7] = goal.rate
            label = "QuaternionGoal"
        elif isinstance(goal, AngularRateGoal):
            kind = GOAL_ANGULAR_RATE
            p[0:3] = goal.rate
            label = "AngularRateGoal"
        elif isinstance(goal, VectorGoal):
            kind = GOAL_VECTOR
            if goal.constrain_roll:
                q, _ = goal.reference(_DUMMY_GOAL_STATE, 0.0, None)
                p[0:4] = q
                p[6] = 1.0
            else:
                p[0:3] = goal.inertial_vector
                p[3:6] = goal.body_axis
                p[6] = 0.0
            label = "VectorGoal"
        elif isinstance(goal, TwoVectorGoal):
            kind = GOAL_TWO_VECTOR
            q, _ = goal.reference(_DUMMY_GOAL_STATE, 0.0, None)
            p[0:4] = q
            label = "TwoVectorGoal"
        else:
            raise TypeError(f"unsupported Goal in state machine: {type(goal).__name__}")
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


def _matches_device(key: object, idx: int, device: object, group_aliases: tuple[str, ...]) -> bool:
    if key is device:
        return True
    if isinstance(key, type) and isinstance(device, key):
        return True
    if isinstance(key, int) and not isinstance(key, bool):
        return key == idx
    if isinstance(key, str):
        if key in group_aliases or key == type(device).__name__:
            return True
        dev_name = getattr(device, "name", None)
        return dev_name is not None and key == dev_name
    return False


def compile_sensor_mask(
    spec: Mapping[object, bool] | None,
    sensors: Sequence[object],
) -> np.ndarray:
    """Compile a sensor enable/disable dict into an ``int8`` mask (``-1`` = unchanged)."""
    mask = np.full(len(sensors), -1, dtype=np.int8)
    if not spec or not sensors:
        return mask
    for key, val in spec.items():
        matched = False
        code = np.int8(1 if val else 0)
        for i, sensor in enumerate(sensors):
            if _matches_device(key, i, sensor, ("*", "all", "sensors")):
                mask[i] = code
                matched = True
        if not matched:
            raise ValueError(f"unknown sensor reference in state machine: {key!r}")
    return mask


def compile_actuator_masks(
    spec: Mapping[object, bool] | None,
    reaction_wheels: Sequence[object],
    magnetorquers: Sequence[object],
    thrusters: Sequence[object] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Compile an actuator enable/disable dict into ``(rw_mask, mtq_mask)``."""
    rw_mask = np.full(len(reaction_wheels), -1, dtype=np.int8)
    mtq_mask = np.full(len(magnetorquers), -1, dtype=np.int8)
    if not spec or (not reaction_wheels and not magnetorquers and not thrusters):
        return rw_mask, mtq_mask
    for key, val in spec.items():
        matched = False
        code = np.int8(1 if val else 0)
        for i, rw in enumerate(reaction_wheels):
            is_indexed = isinstance(key, tuple) and key == ("reaction_wheel", i)
            if is_indexed or (
                not isinstance(key, int)
                and _matches_device(
                    key, i, rw, ("*", "all", "actuators", "reaction_wheels", "ReactionWheel")
                )
            ):
                rw_mask[i] = code
                matched = True
        for i, mtq in enumerate(magnetorquers):
            is_indexed = isinstance(key, tuple) and key == ("magnetorquer", i)
            if is_indexed or (
                not isinstance(key, int)
                and _matches_device(
                    key, i, mtq, ("*", "all", "actuators", "magnetorquers", "Magnetorquer")
                )
            ):
                mtq_mask[i] = code
                matched = True
        for i, thr in enumerate(thrusters):
            is_indexed = isinstance(key, tuple) and key == ("thruster", i)
            if is_indexed or (
                not isinstance(key, int)
                and _matches_device(
                    key, i, thr, ("*", "all", "actuators", "thrusters", "Thruster")
                )
            ):
                matched = True
        if not matched:
            raise ValueError(f"unknown actuator reference in state machine: {key!r}")
    return rw_mask, mtq_mask


def compile_thruster_mask(
    spec: Mapping[object, bool] | None,
    thrusters: Sequence[object],
) -> np.ndarray:
    """Compile a thruster enable/disable dict into an int8 mask."""
    mask = np.full(len(thrusters), -1, dtype=np.int8)
    if not spec or not thrusters:
        return mask
    for key, val in spec.items():
        code = np.int8(1 if val else 0)
        for i, thr in enumerate(thrusters):
            is_indexed = isinstance(key, tuple) and key == ("thruster", i)
            if is_indexed or (
                not isinstance(key, int)
                and _matches_device(
                    key, i, thr, ("*", "all", "actuators", "thrusters", "Thruster")
                )
            ):
                mask[i] = code
    return mask


@njit(cache=True, nogil=True, inline="always")
def apply_hw_mask(mask: np.ndarray, enabled: np.ndarray) -> None:
    """Apply an ``int8`` tri-state mask (``-1`` unchanged, ``0`` off, ``1`` on) in-place."""
    for i in range(enabled.size):
        m = mask[i]
        if m == 0:
            enabled[i] = False
        elif m == 1:
            enabled[i] = True


@njit(cache=True, inline="always")
def enabled_bitmask(enabled: np.ndarray) -> int:
    """Pack up to 62 enable flags into an integer, bit ``i`` for item ``i``."""
    mask = 0
    for i in range(min(enabled.size, 62)):
        if enabled[i]:
            mask |= 1 << i
    return mask


@dataclass(slots=True)
class ADCSMode:
    """One ADCS operating mode (e.g. ``detumble``, ``nominal``, ``safe``)."""

    name: str
    goal: Goal = field(default_factory=NoGoal)
    controller: Controller | str = field(default_factory=NoController)
    estimator: object = field(default=None)
    reset_estimator: bool = False
    sensors: dict[object, bool] = field(default_factory=dict)
    actuators: dict[object, bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ADCSMode name must be nonempty")
        if (
            type(self.controller).__name__ == "MagSpin"
            and type(self.goal).__name__ == "QuaternionGoal"
        ):
            raise ValueError(
                "MagSpin is a vector-pointing controller and cannot be used with QuaternionGoal"
            )


@dataclass(slots=True)
class ADCSStateMachine:
    """Subsystem-level ADCS state machine (standalone or OBC-commanded)."""

    initial: str
    modes: list[ADCSMode]
    timeline: list[tuple[float, str | Goal]] = field(
        default_factory=lambda: cast(list[tuple[float, str | Goal]], [])
    )

    def __post_init__(self) -> None:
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
        )
    if kind == GOAL_COORDINATE:
        return _coordinate_reference(
            state,
            epoch_jd,
            goal_params[goal_idx, :3],
            runtime.mu,
            goal_params[goal_idx, 3:6],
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
    return nan_q, nan_w


def require_goal_field_model(goal_kinds: np.ndarray, magnetic_kind: int) -> None:
    """Raise when a magnetic-field goal is compiled without a field model."""
    kinds = np.asarray(goal_kinds)
    if magnetic_kind not in (1, 2, 3) and np.any(
        (kinds >= GOAL_BFIELD) & (kinds <= GOAL_PERP_BFIELD)
    ):
        raise ValueError(
            "BFieldGoal, AntiBFieldGoal and PerpBFieldGoal require "
            "environment.magnetic_field (IGRF14, CHAOS8 or WMM)"
        )
