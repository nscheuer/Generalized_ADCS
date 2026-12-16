"""Compiled Numba runtime for the OBC state machine, FDIR, and swath triggers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import NamedTuple, cast

import numpy as np
from numba import njit, objmode

from GenADCS.backends.shared.session import _active_session

from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CoordinateGoal, Goal
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSSMRuntime,
    GoalTable,
    compile_actuator_masks,
    compile_sensor_mask,
    compile_thruster_mask,
)
from GenADCS.backends.python.helpers.math.frames.conversions import (
    EARTH_ROTATION_RATE_RAD_S,
    ecef_to_gcrf_matrix,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.helpers.math.time._time_grid import time_reached

from .fdir import (
    ACEMonitor,
    AngularRateMonitor,
    CovarianceMonitor,
    WheelSaturationMonitor,
)
from .obc_subsystem import OBCSubsystem
from .state_machine import (
    ACEAbove,
    ACEBelow,
    After,
    AltitudeAbove,
    AltitudeBelow,
    And,
    Completion,
    CovarianceAbove,
    CovarianceBelow,
    EstimatorValid,
    FDIRTriggered,
    GroundStationElevationAbove,
    HoldFor,
    InEclipse,
    InFOV,
    MissionTimeAfter,
    Mode,
    Not,
    Or,
    RateAbove,
    RateBelow,
    RateErrorAbove,
    RateErrorBelow,
    SunAngleAbove,
    SunAngleBelow,
    Telecommand,
    WheelAbove,
    WheelBelow,
    WheelSaturationAbove,
    WheelSaturationBelow,
)

# FDIR monitor kinds.
_FDIR_ANGULAR_RATE = 1
_FDIR_WHEEL_SAT = 2
_FDIR_ACE = 3
_FDIR_COV = 4

# Condition RPN opcodes.
_COND_AND = 1
_COND_OR = 2
_COND_NOT = 3
_COND_RATE_BELOW = 4
_COND_RATE_ABOVE = 5
_COND_ACE_BELOW = 6
_COND_ACE_ABOVE = 7
_COND_WHEEL_ABOVE = 8
_COND_WHEEL_BELOW = 9
_COND_COV_ABOVE = 10
_COND_COV_BELOW = 11
_COND_IN_ECLIPSE = 12
_COND_IN_FOV = 13
_COND_AFTER = 14
_COND_HOLD_FOR = 15
_COND_MISSION_TIME_AFTER = 16
_COND_GS_ELEV_ABOVE = 17
_COND_SUN_ANGLE_BELOW = 18
_COND_SUN_ANGLE_ABOVE = 19
_COND_ALT_BELOW = 20
_COND_ALT_ABOVE = 21
_COND_WHEEL_SAT_BELOW = 22
_COND_WHEEL_SAT_ABOVE = 23
_COND_RATE_ERR_BELOW = 24
_COND_RATE_ERR_ABOVE = 25
_COND_EST_VALID = 26

_OBC_WORK_BASE = 6
_R_EARTH_M = 6378137.0

# Earth rotation rate (rad/s) for conservative swath wake-up skipping.
_OMEGA_EARTH = EARTH_ROTATION_RATE_RAD_S


class OBCRuntime(NamedTuple):
    """Flat numeric representation of OBC state machine, FDIR, and triggers."""

    enabled: bool
    initial_state: int
    n_states: int
    # CSR-indexed telecommand transitions per state:
    tc_trans_start: np.ndarray
    tc_trans_end: np.ndarray
    tc_trans_code: np.ndarray
    tc_trans_target: np.ndarray
    tc_trans_goal: np.ndarray
    # CSR-indexed orbital/nadir swath (InFOV) transitions per state:
    fov_trans_start: np.ndarray
    fov_trans_end: np.ndarray
    fov_ecef: np.ndarray
    fov_cos_limit: np.ndarray
    fov_negate: np.ndarray
    fov_target: np.ndarray
    fov_goal: np.ndarray
    # Timed transitions, one clock each: a top-level After, a Completion, a
    # Mode.duration with auto_target, or an After inside a condition (target -1,
    # only its clock is used). after_src_mask[i, s] is True when timer i belongs
    # to a transition (or mode) whose source set contains leaf state s. A clock
    # starts when its source set is entered and keeps running while the old and
    # the new state are both in the set (a parent-level timer across a submode
    # switch), the rule of the HoldFor timers below:
    n_after_timers: int
    after_src_mask: np.ndarray
    after_duration: np.ndarray
    after_target: np.ndarray
    after_priority: np.ndarray
    # ADCS bindings per OBC state (-1 means no override):
    state_adcs_mode: np.ndarray
    state_adcs_goal: np.ndarray
    # Hardware enable/disable masks per OBC state (-1 unchanged, 0 off, 1 on):
    state_sensor_mask: np.ndarray
    state_rw_mask: np.ndarray
    state_mtq_mask: np.ndarray
    state_thruster_mask: np.ndarray
    # Top-level mode index per OBC state; an ACE debounce timer resets when the
    # top-level mode changes:
    state_root: np.ndarray
    tc_trans_sensor_mask: np.ndarray
    tc_trans_rw_mask: np.ndarray
    tc_trans_mtq_mask: np.ndarray
    tc_trans_thruster_mask: np.ndarray
    # Sorted telecommand timeline (terminated by inf / -1):
    tc_times: np.ndarray
    tc_codes: np.ndarray
    tc_goals: np.ndarray
    # FDIR configuration:
    fdir_enabled: bool
    fdir_safe_state: int
    fdir_monitor_kinds: np.ndarray
    fdir_monitor_thresholds: np.ndarray
    fdir_monitor_targets: np.ndarray
    # Per-monitor ACE debounce (seconds, 0 = trip immediately) and the work slot
    # holding "above threshold since" (-1 when no debounce timer is needed):
    fdir_monitor_durations: np.ndarray
    fdir_monitor_ace_slot: np.ndarray
    # Per (monitor, state) scope: True while the monitor is evaluated in that state:
    fdir_monitor_scope: np.ndarray
    # CSR-indexed FDIRTriggered transitions per state:
    fdir_trans_start: np.ndarray
    fdir_trans_end: np.ndarray
    fdir_trans_monitor: np.ndarray
    fdir_trans_target: np.ndarray
    # CSR-indexed boolean condition transitions (RPN bytecode) per state:
    cond_trans_start: np.ndarray
    cond_trans_end: np.ndarray
    cond_trans_op_start: np.ndarray
    cond_trans_op_end: np.ndarray
    cond_trans_target: np.ndarray
    cond_op_kind: np.ndarray
    cond_op_param: np.ndarray
    cond_op_fov_idx: np.ndarray
    cond_fov_ecef: np.ndarray
    cond_fov_cos: np.ndarray
    cond_fov_negate: np.ndarray
    cond_sun_boresights: np.ndarray
    cond_sun_cos: np.ndarray
    rw_max_momentum: np.ndarray
    n_hold_timers: int
    # hold_src_mask[i, s] is True when HoldFor timer i belongs to a transition
    # whose source set contains leaf state s. Entering a state restarts every
    # timer except those whose transition is active in both the old and the new
    # state (a parent-level HoldFor across a submode switch):
    hold_src_mask: np.ndarray
    has_ace_cond: bool
    has_eclipse_cond: bool
    has_sun_cond: bool
    has_rate_err_cond: bool
    # Human-readable state names (Python-side metadata):
    mode_names: tuple[str, ...]
    # [next pause, next live arrival] in an interactive session. An empty
    # array keeps the same Numba signature for ordinary and interactive runs.
    session_times: np.ndarray


def _resolve_target(name: str, modes_by_name: dict[str, Mode], leaf_ids: dict[str, int]) -> int:
    if name in leaf_ids:
        return leaf_ids[name]
    if name in modes_by_name and modes_by_name[name].submodes:
        sub = modes_by_name[name].initial_submode
        assert sub is not None
        return leaf_ids[f"{name}.{sub}"]
    raise ValueError(f"unknown target mode {name!r}")


def _resolve_sources(
    pattern: str,
    modes_by_name: dict[str, Mode],
    leaf_names: list[str],
    leaf_ids: dict[str, int],
) -> list[int]:
    if pattern == "*":
        return list(range(len(leaf_names)))
    if pattern.endswith(".*"):
        prefix = pattern[:-1]
        matched = [leaf_ids[n] for n in leaf_names if n.startswith(prefix)]
        if not matched:
            raise ValueError(f"transition source {pattern!r} matched no modes")
        return matched
    if pattern in leaf_ids:
        return [leaf_ids[pattern]]
    if pattern in modes_by_name and modes_by_name[pattern].submodes:
        prefix = f"{pattern}."
        return [leaf_ids[n] for n in leaf_names if n.startswith(prefix)]
    raise ValueError(f"unknown transition source {pattern!r}")


def _completion_error(source: str, target: str, leaf: str) -> str:
    where = f"mode {leaf!r}" if leaf == source else f"mode {leaf!r} (matched by source {source!r})"
    return (
        f"Completion transition {source!r} -> {target!r}: {where} has no duration. "
        "Completion fires when the Mode.duration of its source mode has elapsed: "
        "set Mode(duration=...) on that mode, or use After(seconds) instead."
    )


def _disabled_runtime() -> OBCRuntime:
    empty_i = np.zeros(0, dtype=np.int64)
    empty_f = np.zeros(0, dtype=np.float64)
    empty_m = np.zeros((0, 0), dtype=np.int8)
    return OBCRuntime(
        enabled=False,
        initial_state=0,
        n_states=0,
        tc_trans_start=empty_i,
        tc_trans_end=empty_i,
        tc_trans_code=empty_i,
        tc_trans_target=empty_i,
        tc_trans_goal=empty_i,
        fov_trans_start=empty_i,
        fov_trans_end=empty_i,
        fov_ecef=np.zeros((0, 3), dtype=np.float64),
        fov_cos_limit=empty_f,
        fov_negate=np.zeros(0, dtype=np.bool_),
        fov_target=empty_i,
        fov_goal=empty_i,
        n_after_timers=0,
        after_src_mask=np.zeros((0, 0), dtype=np.bool_),
        after_duration=empty_f,
        after_target=empty_i,
        after_priority=empty_i,
        state_adcs_mode=empty_i,
        state_adcs_goal=empty_i,
        state_sensor_mask=empty_m,
        state_rw_mask=empty_m,
        state_mtq_mask=empty_m,
        state_thruster_mask=empty_m,
        state_root=empty_i,
        tc_trans_sensor_mask=empty_m,
        tc_trans_rw_mask=empty_m,
        tc_trans_mtq_mask=empty_m,
        tc_trans_thruster_mask=empty_m,
        tc_times=np.array([np.inf], dtype=np.float64),
        tc_codes=np.array([-1], dtype=np.int64),
        tc_goals=np.array([-1], dtype=np.int64),
        fdir_enabled=False,
        fdir_safe_state=0,
        fdir_monitor_kinds=empty_i,
        fdir_monitor_thresholds=empty_f,
        fdir_monitor_targets=empty_i,
        fdir_monitor_durations=empty_f,
        fdir_monitor_ace_slot=empty_i,
        fdir_monitor_scope=np.zeros((0, 0), dtype=np.bool_),
        fdir_trans_start=empty_i,
        fdir_trans_end=empty_i,
        fdir_trans_monitor=empty_i,
        fdir_trans_target=empty_i,
        cond_trans_start=empty_i,
        cond_trans_end=empty_i,
        cond_trans_op_start=empty_i,
        cond_trans_op_end=empty_i,
        cond_trans_target=empty_i,
        cond_op_kind=empty_i,
        cond_op_param=empty_f,
        cond_op_fov_idx=empty_i,
        cond_fov_ecef=np.zeros((0, 3), dtype=np.float64),
        cond_fov_cos=empty_f,
        cond_fov_negate=np.zeros(0, dtype=np.bool_),
        cond_sun_boresights=np.zeros((0, 3), dtype=np.float64),
        cond_sun_cos=empty_f,
        rw_max_momentum=empty_f,
        n_hold_timers=0,
        hold_src_mask=np.zeros((0, 0), dtype=np.bool_),
        has_ace_cond=False,
        has_eclipse_cond=False,
        has_sun_cond=False,
        has_rate_err_cond=False,
        mode_names=(),
        session_times=empty_f,
    )


def prepare_obc(
    obc: OBCSubsystem | None,
    adcs_sm_runtime: ADCSSMRuntime | None = None,
    goal_table: GoalTable | None = None,
    sensors: Sequence[object] = (),
    reaction_wheels: Sequence[object] = (),
    magnetorquers: Sequence[object] = (),
    thrusters: Sequence[object] = (),
) -> OBCRuntime:
    """Flatten OBC state machine, FDIR monitors, swath triggers, and timeline."""
    if obc is None or obc.state_machine is None:
        return _disabled_runtime()

    if goal_table is None:
        goal_table = GoalTable()
    n_sensors = len(sensors)
    n_rw = len(reaction_wheels)
    n_mtq = len(magnetorquers)
    n_thr = len(thrusters)
    adcs_mode_to_id = (
        {name: idx for idx, name in enumerate(adcs_sm_runtime.mode_names)}
        if adcs_sm_runtime is not None and adcs_sm_runtime.enabled
        else {}
    )

    sm = obc.state_machine
    modes_by_name = {mode.name: mode for mode in sm.modes}
    leaf_names: list[str] = []
    leaf_modes: list[Mode] = []
    leaf_parents: list[Mode | None] = []
    leaf_roots: list[int] = []
    for root_idx, mode in enumerate(sm.modes):
        if mode.submodes:
            for sub in mode.submodes:
                leaf_names.append(f"{mode.name}.{sub.name}")
                leaf_modes.append(sub)
                leaf_parents.append(mode)
                leaf_roots.append(root_idx)
        else:
            leaf_names.append(mode.name)
            leaf_modes.append(mode)
            leaf_parents.append(None)
            leaf_roots.append(root_idx)

    leaf_ids = {name: idx for idx, name in enumerate(leaf_names)}
    n_states = len(leaf_names)
    initial_state = _resolve_target(sm.initial, modes_by_name, leaf_ids)

    cmd_to_code: dict[str, int] = {}

    def get_cmd_code(cmd: str) -> int:
        code = cmd_to_code.get(cmd)
        if code is None:
            code = len(cmd_to_code)
            cmd_to_code[cmd] = code
        return code

    # Timed transitions as (duration, target, priority, source leaves); the
    # index is the work slot of the clock. Mode.duration timers go last, so a
    # Completion on the same mode wins a tie against that mode's auto_target.
    after_timers: list[tuple[float, int, int, list[int]]] = []
    mode_auto_timers: list[tuple[float, int, int, list[int]]] = []
    for mode in sm.modes:
        if mode.submodes and mode.duration is not None and mode.auto_target is not None:
            prefix = f"{mode.name}."
            mode_auto_timers.append(
                (
                    float(mode.duration),
                    _resolve_target(mode.auto_target, modes_by_name, leaf_ids),
                    0,
                    [leaf_ids[n] for n in leaf_names if n.startswith(prefix)],
                )
            )
    state_adcs_mode = np.full(n_states, -1, dtype=np.int64)
    state_adcs_goal = np.full(n_states, -1, dtype=np.int64)
    state_sensor_mask = np.full((n_states, n_sensors), -1, dtype=np.int8)
    state_rw_mask = np.full((n_states, n_rw), -1, dtype=np.int8)
    state_mtq_mask = np.full((n_states, n_mtq), -1, dtype=np.int8)
    state_thruster_mask = np.full((n_states, n_thr), -1, dtype=np.int8)

    # A parent's device masks are checked even when every submode overrides
    # them, as on the compiled backends, which resolve each mode they read.
    for mode in sm.modes:
        if mode.submodes:
            if mode.bindings.get("sensors") is not None:
                compile_sensor_mask(cast(Mapping[object, bool], mode.bindings["sensors"]), sensors)
            if mode.bindings.get("actuators") is not None:
                compile_actuator_masks(
                    cast(Mapping[object, bool], mode.bindings["actuators"]),
                    reaction_wheels,
                    magnetorquers,
                    thrusters,
                )

    for idx, (leaf, parent) in enumerate(zip(leaf_modes, leaf_parents)):
        if leaf.duration is not None and leaf.auto_target is not None:
            target_name = leaf.auto_target
            if parent is not None and "." not in target_name and f"{parent.name}.{target_name}" in leaf_ids:
                target_name = f"{parent.name}.{target_name}"
            mode_auto_timers.append(
                (
                    float(leaf.duration),
                    _resolve_target(target_name, modes_by_name, leaf_ids),
                    0,
                    [idx],
                )
            )

        binding = leaf.bindings.get("adcs")
        if binding is None and parent is not None:
            binding = parent.bindings.get("adcs")
        if isinstance(binding, str):
            if binding not in adcs_mode_to_id:
                raise ValueError(f"OBC binding references unknown ADCS mode {binding!r}")
            state_adcs_mode[idx] = adcs_mode_to_id[binding]
        elif isinstance(binding, Goal):
            state_adcs_goal[idx] = goal_table.register(binding)
        elif isinstance(binding, tuple) and len(binding) == 2:
            m_name, g_obj = binding
            if m_name not in adcs_mode_to_id:
                raise ValueError(f"OBC binding references unknown ADCS mode {m_name!r}")
            state_adcs_mode[idx] = adcs_mode_to_id[m_name]
            state_adcs_goal[idx] = goal_table.register(g_obj)

        sensor_binding = leaf.bindings.get("sensors")
        if sensor_binding is None and parent is not None:
            sensor_binding = parent.bindings.get("sensors")
        if sensor_binding is not None:
            state_sensor_mask[idx] = compile_sensor_mask(
                cast(Mapping[object, bool], sensor_binding), sensors
            )

        actuator_binding = leaf.bindings.get("actuators")
        if actuator_binding is None and parent is not None:
            actuator_binding = parent.bindings.get("actuators")
        if actuator_binding is not None:
            rw_m, mtq_m = compile_actuator_masks(
                cast(Mapping[object, bool], actuator_binding),
                reaction_wheels,
                magnetorquers,
                thrusters,
            )
            state_rw_mask[idx] = rw_m
            state_mtq_mask[idx] = mtq_m
            state_thruster_mask[idx] = compile_thruster_mask(
                cast(Mapping[object, bool], actuator_binding), thrusters
            )

    # Collect per-state telecommand, InFOV, and FDIRTriggered transitions.
    fdir = obc.fdir
    monitor_to_id = (
        {mon.name: idx for idx, mon in enumerate(fdir.monitors)}
        if fdir is not None and fdir.monitors
        else {}
    )
    per_state_tc: list[
        list[tuple[int, int, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    ] = [[] for _ in range(n_states)]
    per_state_fov: list[list[tuple[int, np.ndarray, float, bool, int, int]]] = [[] for _ in range(n_states)]
    per_state_fdir: list[list[tuple[int, int, int]]] = [[] for _ in range(n_states)]
    per_state_cond: list[list[tuple[int, int, int, int]]] = [[] for _ in range(n_states)]
    flat_cond_op_kind: list[int] = []
    flat_cond_op_param: list[float] = []
    flat_cond_op_fov_idx: list[int] = []
    flat_cond_fov_ecef: list[np.ndarray] = []
    flat_cond_fov_cos: list[float] = []
    flat_cond_fov_neg: list[bool] = []
    flat_cond_sun_boresights: list[np.ndarray] = []
    flat_cond_sun_cos: list[float] = []
    n_hold_timers = 0
    hold_sources: list[list[int]] = []
    cond_sources: list[int] = []
    has_ace_cond = False
    has_eclipse_cond = False
    has_sun_cond = False
    has_rate_err_cond = False

    def _compile_cond(trig: object) -> None:
        nonlocal has_ace_cond, has_eclipse_cond, has_sun_cond, has_rate_err_cond, n_hold_timers
        if isinstance(trig, And):
            _compile_cond(trig.triggers[0])
            for sub in trig.triggers[1:]:
                _compile_cond(sub)
                flat_cond_op_kind.append(_COND_AND)
                flat_cond_op_param.append(0.0)
                flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, Or):
            _compile_cond(trig.triggers[0])
            for sub in trig.triggers[1:]:
                _compile_cond(sub)
                flat_cond_op_kind.append(_COND_OR)
                flat_cond_op_param.append(0.0)
                flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, Not):
            _compile_cond(trig.trigger)
            flat_cond_op_kind.append(_COND_NOT)
            flat_cond_op_param.append(0.0)
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, RateBelow):
            flat_cond_op_kind.append(_COND_RATE_BELOW)
            flat_cond_op_param.append(float(trig.threshold))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, RateAbove):
            flat_cond_op_kind.append(_COND_RATE_ABOVE)
            flat_cond_op_param.append(float(trig.threshold))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, ACEBelow):
            has_ace_cond = True
            flat_cond_op_kind.append(_COND_ACE_BELOW)
            flat_cond_op_param.append(float(trig.threshold))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, ACEAbove):
            has_ace_cond = True
            flat_cond_op_kind.append(_COND_ACE_ABOVE)
            flat_cond_op_param.append(float(trig.threshold))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, WheelAbove):
            flat_cond_op_kind.append(_COND_WHEEL_ABOVE)
            flat_cond_op_param.append(float(trig.threshold))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, WheelBelow):
            flat_cond_op_kind.append(_COND_WHEEL_BELOW)
            flat_cond_op_param.append(float(trig.threshold))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, CovarianceAbove):
            flat_cond_op_kind.append(_COND_COV_ABOVE)
            flat_cond_op_param.append(float(trig.threshold))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, CovarianceBelow):
            flat_cond_op_kind.append(_COND_COV_BELOW)
            flat_cond_op_param.append(float(trig.threshold))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, InEclipse):
            has_eclipse_cond = True
            flat_cond_op_kind.append(_COND_IN_ECLIPSE)
            flat_cond_op_param.append(0.0)
            flat_cond_op_fov_idx.append(-1)
            if trig.negate:
                flat_cond_op_kind.append(_COND_NOT)
                flat_cond_op_param.append(0.0)
                flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, After):
            flat_cond_op_kind.append(_COND_AFTER)
            flat_cond_op_param.append(float(trig.duration))
            flat_cond_op_fov_idx.append(len(after_timers))
            after_timers.append((float(trig.duration), -1, 0, list(cond_sources)))
        elif isinstance(trig, HoldFor):
            _compile_cond(trig.trigger)
            hold_idx = n_hold_timers
            n_hold_timers += 1
            flat_cond_op_kind.append(_COND_HOLD_FOR)
            flat_cond_op_param.append(float(trig.duration))
            flat_cond_op_fov_idx.append(hold_idx)
        elif isinstance(trig, MissionTimeAfter):
            flat_cond_op_kind.append(_COND_MISSION_TIME_AFTER)
            flat_cond_op_param.append(float(trig.time_s))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, InFOV):
            coord = CoordinateGoal(trig.lat, trig.lon, trig.alt)
            fov_idx = len(flat_cond_fov_ecef)
            flat_cond_fov_ecef.append(coord.target_ecef_m)
            flat_cond_fov_cos.append(math.cos(math.radians(trig.max_off_nadir_deg)))
            flat_cond_fov_neg.append(bool(trig.negate))
            flat_cond_op_kind.append(_COND_IN_FOV)
            flat_cond_op_param.append(0.0)
            flat_cond_op_fov_idx.append(fov_idx)
        elif isinstance(trig, GroundStationElevationAbove):
            coord = CoordinateGoal(trig.lat, trig.lon, trig.alt)
            gs_idx = len(flat_cond_fov_ecef)
            flat_cond_fov_ecef.append(coord.target_ecef_m)
            flat_cond_fov_cos.append(math.sin(math.radians(trig.min_el_deg)))
            flat_cond_fov_neg.append(bool(trig.negate))
            flat_cond_op_kind.append(_COND_GS_ELEV_ABOVE)
            flat_cond_op_param.append(0.0)
            flat_cond_op_fov_idx.append(gs_idx)
        elif isinstance(trig, (SunAngleBelow, SunAngleAbove)):
            has_sun_cond = True
            b = np.asarray(trig.boresight, dtype=np.float64)
            b = b / np.linalg.norm(b)
            s_idx = len(flat_cond_sun_boresights)
            flat_cond_sun_boresights.append(b)
            deg = trig.max_deg if isinstance(trig, SunAngleBelow) else trig.min_deg
            flat_cond_sun_cos.append(math.cos(math.radians(deg)))
            flat_cond_op_kind.append(
                _COND_SUN_ANGLE_BELOW if isinstance(trig, SunAngleBelow) else _COND_SUN_ANGLE_ABOVE
            )
            flat_cond_op_param.append(0.0)
            flat_cond_op_fov_idx.append(s_idx)
        elif isinstance(trig, AltitudeBelow):
            flat_cond_op_kind.append(_COND_ALT_BELOW)
            flat_cond_op_param.append(float(trig.alt_m))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, AltitudeAbove):
            flat_cond_op_kind.append(_COND_ALT_ABOVE)
            flat_cond_op_param.append(float(trig.alt_m))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, WheelSaturationBelow):
            flat_cond_op_kind.append(_COND_WHEEL_SAT_BELOW)
            flat_cond_op_param.append(float(trig.fraction))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, WheelSaturationAbove):
            flat_cond_op_kind.append(_COND_WHEEL_SAT_ABOVE)
            flat_cond_op_param.append(float(trig.fraction))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, RateErrorBelow):
            has_rate_err_cond = True
            flat_cond_op_kind.append(_COND_RATE_ERR_BELOW)
            flat_cond_op_param.append(float(trig.threshold))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, RateErrorAbove):
            has_rate_err_cond = True
            flat_cond_op_kind.append(_COND_RATE_ERR_ABOVE)
            flat_cond_op_param.append(float(trig.threshold))
            flat_cond_op_fov_idx.append(-1)
        elif isinstance(trig, EstimatorValid):
            flat_cond_op_kind.append(_COND_EST_VALID)
            flat_cond_op_param.append(0.0)
            flat_cond_op_fov_idx.append(-1)
            if trig.negate:
                flat_cond_op_kind.append(_COND_NOT)
                flat_cond_op_param.append(0.0)
                flat_cond_op_fov_idx.append(-1)
        else:
            raise TypeError(f"unsupported condition trigger: {type(trig).__name__}")

    for tr in sm.transitions:
        sources = _resolve_sources(tr.source, modes_by_name, leaf_names, leaf_ids)
        target_id = _resolve_target(tr.target, modes_by_name, leaf_ids)
        if isinstance(tr.trigger, Telecommand):
            code = get_cmd_code(tr.trigger.command)
            g_idx = goal_table.register(tr.trigger.goal) if tr.trigger.goal is not None else -1
            tc_s_mask = compile_sensor_mask(tr.trigger.sensors, sensors)
            tc_rw_mask, tc_mtq_mask = compile_actuator_masks(
                tr.trigger.actuators, reaction_wheels, magnetorquers, thrusters
            )
            tc_thr_mask = compile_thruster_mask(tr.trigger.actuators, thrusters)
            for src in sources:
                per_state_tc[src].append(
                    (
                        tr.priority,
                        code,
                        target_id,
                        g_idx,
                        tc_s_mask,
                        tc_rw_mask,
                        tc_mtq_mask,
                        tc_thr_mask,
                    )
                )
        elif isinstance(tr.trigger, InFOV):
            coord = CoordinateGoal(tr.trigger.lat, tr.trigger.lon, tr.trigger.alt)
            cos_limit = math.cos(math.radians(tr.trigger.max_off_nadir_deg))
            if tr.trigger.goal is not None:
                g_idx = goal_table.register(tr.trigger.goal)
            elif not tr.trigger.negate:
                g_idx = goal_table.register(coord)
            else:
                g_idx = -1
            for src in sources:
                per_state_fov[src].append(
                    (tr.priority, coord.target_ecef_m, cos_limit, tr.trigger.negate, target_id, g_idx)
                )
        elif isinstance(tr.trigger, After):
            after_timers.append(
                (float(tr.trigger.duration), target_id, int(tr.priority), list(sources))
            )
        elif isinstance(tr.trigger, Completion):
            named = modes_by_name.get(tr.source)
            if named is not None and named.submodes and named.duration is not None:
                # The parent's own duration, counted from the entry of the parent.
                after_timers.append(
                    (float(named.duration), target_id, int(tr.priority), list(sources))
                )
            else:
                # One clock per source leaf, each with that leaf's duration.
                for src in sources:
                    leaf_duration = leaf_modes[src].duration
                    if leaf_duration is None:
                        raise ValueError(_completion_error(tr.source, tr.target, leaf_names[src]))
                    after_timers.append(
                        (float(leaf_duration), target_id, int(tr.priority), [src])
                    )
        elif isinstance(tr.trigger, FDIRTriggered):
            if tr.trigger.monitor is None:
                mon_idx = -1
            elif tr.trigger.monitor in monitor_to_id:
                mon_idx = monitor_to_id[tr.trigger.monitor]
            else:
                raise ValueError(
                    f"FDIRTriggered references unknown monitor {tr.trigger.monitor!r}"
                )
            for src in sources:
                per_state_fdir[src].append((tr.priority, mon_idx, target_id))
        else:
            op_start = len(flat_cond_op_kind)
            hold_start = n_hold_timers
            cond_sources = list(sources)
            _compile_cond(tr.trigger)
            op_end = len(flat_cond_op_kind)
            hold_sources.extend([list(sources)] * (n_hold_timers - hold_start))
            for src in sources:
                per_state_cond[src].append((tr.priority, op_start, op_end, target_id))

    tc_trans_start = np.empty(n_states, dtype=np.int64)
    tc_trans_end = np.empty(n_states, dtype=np.int64)
    flat_codes: list[int] = []
    flat_targets: list[int] = []
    flat_tc_goals: list[int] = []
    flat_tc_s: list[np.ndarray] = []
    flat_tc_rw: list[np.ndarray] = []
    flat_tc_mtq: list[np.ndarray] = []
    flat_tc_thr: list[np.ndarray] = []
    cursor = 0
    for s in range(n_states):
        tc_trans_start[s] = cursor
        for _, code, target_id, g_idx, tc_s_m, tc_rw_m, tc_mtq_m, tc_thr_m in sorted(
            per_state_tc[s], key=lambda item: -item[0]
        ):
            flat_codes.append(code)
            flat_targets.append(target_id)
            flat_tc_goals.append(g_idx)
            flat_tc_s.append(tc_s_m)
            flat_tc_rw.append(tc_rw_m)
            flat_tc_mtq.append(tc_mtq_m)
            flat_tc_thr.append(tc_thr_m)
            cursor += 1
        tc_trans_end[s] = cursor

    tc_trans_sensor_mask = (
        np.vstack(flat_tc_s) if flat_tc_s else np.zeros((0, n_sensors), dtype=np.int8)
    )
    tc_trans_rw_mask = (
        np.vstack(flat_tc_rw) if flat_tc_rw else np.zeros((0, n_rw), dtype=np.int8)
    )
    tc_trans_mtq_mask = (
        np.vstack(flat_tc_mtq) if flat_tc_mtq else np.zeros((0, n_mtq), dtype=np.int8)
    )
    tc_trans_thruster_mask = (
        np.vstack(flat_tc_thr) if flat_tc_thr else np.zeros((0, n_thr), dtype=np.int8)
    )

    fov_trans_start = np.empty(n_states, dtype=np.int64)
    fov_trans_end = np.empty(n_states, dtype=np.int64)
    flat_ecef: list[np.ndarray] = []
    flat_cos: list[float] = []
    flat_neg: list[bool] = []
    flat_fov_targets: list[int] = []
    flat_fov_goals: list[int] = []
    cursor = 0
    for s in range(n_states):
        fov_trans_start[s] = cursor
        for _, ecef, cos_lim, neg, target_id, g_idx in sorted(per_state_fov[s], key=lambda item: -item[0]):
            flat_ecef.append(ecef)
            flat_cos.append(cos_lim)
            flat_neg.append(neg)
            flat_fov_targets.append(target_id)
            flat_fov_goals.append(g_idx)
            cursor += 1
        fov_trans_end[s] = cursor

    fov_ecef_arr = np.vstack(flat_ecef) if flat_ecef else np.zeros((0, 3), dtype=np.float64)

    fdir_trans_start = np.empty(n_states, dtype=np.int64)
    fdir_trans_end = np.empty(n_states, dtype=np.int64)
    flat_fdir_mon: list[int] = []
    flat_fdir_targets: list[int] = []
    cursor = 0
    for s in range(n_states):
        fdir_trans_start[s] = cursor
        for _, mon_idx, target_id in sorted(per_state_fdir[s], key=lambda item: -item[0]):
            flat_fdir_mon.append(mon_idx)
            flat_fdir_targets.append(target_id)
            cursor += 1
        fdir_trans_end[s] = cursor

    cond_trans_start = np.empty(n_states, dtype=np.int64)
    cond_trans_end = np.empty(n_states, dtype=np.int64)
    flat_cond_op_start: list[int] = []
    flat_cond_op_end: list[int] = []
    flat_cond_targets: list[int] = []
    cursor = 0
    for s in range(n_states):
        cond_trans_start[s] = cursor
        for _, os_i, oe_i, tgt in sorted(per_state_cond[s], key=lambda item: -item[0]):
            flat_cond_op_start.append(os_i)
            flat_cond_op_end.append(oe_i)
            flat_cond_targets.append(tgt)
            cursor += 1
        cond_trans_end[s] = cursor
    cond_fov_ecef_arr = (
        np.vstack(flat_cond_fov_ecef)
        if flat_cond_fov_ecef
        else np.zeros((0, 3), dtype=np.float64)
    )
    cond_sun_boresights_arr = (
        np.vstack(flat_cond_sun_boresights)
        if flat_cond_sun_boresights
        else np.zeros((0, 3), dtype=np.float64)
    )
    rw_max_momentum_arr = np.asarray(
        [float(getattr(rw, "max_momentum", 0.0)) for rw in reaction_wheels],
        dtype=np.float64,
    )

    # Merge timelines from OBCSubsystem and StateMachine, sorted by time.
    combined_timeline = list(sm.timeline) + list(obc.timeline)
    combined_timeline.sort(key=lambda item: item[0])
    tc_times = np.empty(len(combined_timeline) + 1, dtype=np.float64)
    tc_codes = np.empty(len(combined_timeline) + 1, dtype=np.int64)
    tc_goals = np.empty(len(combined_timeline) + 1, dtype=np.int64)
    for i, entry in enumerate(combined_timeline):
        tc_times[i] = float(entry[0])
        tc_codes[i] = get_cmd_code(entry[1])
        tc_goals[i] = goal_table.register(entry[2]) if len(entry) == 3 and entry[2] is not None else -1
    tc_times[-1] = np.inf
    tc_codes[-1] = -1
    tc_goals[-1] = -1

    if fdir is not None and fdir.monitors:
        fdir_enabled = True
        fdir_safe_state = _resolve_target(fdir.safe_mode, modes_by_name, leaf_ids)
        n_mon = len(fdir.monitors)
        kinds = np.empty(n_mon, dtype=np.int64)
        thresholds = np.empty(n_mon, dtype=np.float64)
        targets = np.empty(n_mon, dtype=np.int64)
        durations = np.zeros(n_mon, dtype=np.float64)
        ace_slot = np.full(n_mon, -1, dtype=np.int64)
        scope = np.ones((n_mon, n_states), dtype=np.bool_)
        ace_timer_base = _OBC_WORK_BASE + n_hold_timers + len(after_timers) + len(mode_auto_timers)
        n_ace_timers = 0
        for i, mon in enumerate(fdir.monitors):
            if isinstance(mon, AngularRateMonitor):
                kinds[i] = _FDIR_ANGULAR_RATE
                thresholds[i] = float(mon.max_rate)
            elif isinstance(mon, WheelSaturationMonitor):
                kinds[i] = _FDIR_WHEEL_SAT
                thresholds[i] = float(mon.max_fraction)
            elif isinstance(mon, ACEMonitor):
                has_ace_cond = True
                kinds[i] = _FDIR_ACE
                thresholds[i] = float(mon.max_ace)
                durations[i] = float(mon.duration)
                if mon.duration > 0.0:
                    ace_slot[i] = ace_timer_base + n_ace_timers
                    n_ace_timers += 1
                if mon.modes is not None:
                    allowed = set(mon.modes)
                    for idx in range(n_states):
                        root_name = sm.modes[leaf_roots[idx]].name
                        scope[i, idx] = bool(
                            {leaf_names[idx], leaf_modes[idx].name, root_name} & allowed
                        )
            elif isinstance(mon, CovarianceMonitor):
                kinds[i] = _FDIR_COV
                thresholds[i] = float(mon.max_trace)
            else:
                raise TypeError(f"unsupported FDIR monitor: {type(mon).__name__}")
            targets[i] = (
                _resolve_target(mon.target_mode, modes_by_name, leaf_ids)
                if mon.target_mode is not None
                else fdir_safe_state
            )
    else:
        fdir_enabled = False
        fdir_safe_state = 0
        kinds = np.zeros(0, dtype=np.int64)
        thresholds = np.zeros(0, dtype=np.float64)
        targets = np.zeros(0, dtype=np.int64)
        durations = np.zeros(0, dtype=np.float64)
        ace_slot = np.zeros(0, dtype=np.int64)
        scope = np.zeros((0, 0), dtype=np.bool_)

    hold_src_mask = np.zeros((n_hold_timers, n_states), dtype=np.bool_)
    for i, srcs in enumerate(hold_sources):
        hold_src_mask[i, srcs] = True

    after_timers.extend(mode_auto_timers)
    n_after_timers = len(after_timers)
    after_src_mask = np.zeros((n_after_timers, n_states), dtype=np.bool_)
    after_duration = np.empty(n_after_timers, dtype=np.float64)
    after_target = np.empty(n_after_timers, dtype=np.int64)
    after_priority = np.empty(n_after_timers, dtype=np.int64)
    for i, (dur, tgt, prio, srcs) in enumerate(after_timers):
        after_src_mask[i, srcs] = True
        after_duration[i] = dur
        after_target[i] = tgt
        after_priority[i] = prio

    return OBCRuntime(
        enabled=True,
        initial_state=initial_state,
        n_states=n_states,
        tc_trans_start=tc_trans_start,
        tc_trans_end=tc_trans_end,
        tc_trans_code=np.asarray(flat_codes, dtype=np.int64),
        tc_trans_target=np.asarray(flat_targets, dtype=np.int64),
        tc_trans_goal=np.asarray(flat_tc_goals, dtype=np.int64),
        fov_trans_start=fov_trans_start,
        fov_trans_end=fov_trans_end,
        fov_ecef=fov_ecef_arr,
        fov_cos_limit=np.asarray(flat_cos, dtype=np.float64),
        fov_negate=np.asarray(flat_neg, dtype=np.bool_),
        fov_target=np.asarray(flat_fov_targets, dtype=np.int64),
        fov_goal=np.asarray(flat_fov_goals, dtype=np.int64),
        n_after_timers=n_after_timers,
        after_src_mask=after_src_mask,
        after_duration=after_duration,
        after_target=after_target,
        after_priority=after_priority,
        state_adcs_mode=state_adcs_mode,
        state_adcs_goal=state_adcs_goal,
        state_sensor_mask=state_sensor_mask,
        state_rw_mask=state_rw_mask,
        state_mtq_mask=state_mtq_mask,
        state_thruster_mask=state_thruster_mask,
        state_root=np.asarray(leaf_roots, dtype=np.int64),
        tc_trans_sensor_mask=tc_trans_sensor_mask,
        tc_trans_rw_mask=tc_trans_rw_mask,
        tc_trans_mtq_mask=tc_trans_mtq_mask,
        tc_trans_thruster_mask=tc_trans_thruster_mask,
        tc_times=tc_times,
        tc_codes=tc_codes,
        tc_goals=tc_goals,
        fdir_enabled=fdir_enabled,
        fdir_safe_state=fdir_safe_state,
        fdir_monitor_kinds=kinds,
        fdir_monitor_thresholds=thresholds,
        fdir_monitor_targets=targets,
        fdir_monitor_durations=durations,
        fdir_monitor_ace_slot=ace_slot,
        fdir_monitor_scope=scope,
        fdir_trans_start=fdir_trans_start,
        fdir_trans_end=fdir_trans_end,
        fdir_trans_monitor=np.asarray(flat_fdir_mon, dtype=np.int64),
        fdir_trans_target=np.asarray(flat_fdir_targets, dtype=np.int64),
        cond_trans_start=cond_trans_start,
        cond_trans_end=cond_trans_end,
        cond_trans_op_start=np.asarray(flat_cond_op_start, dtype=np.int64),
        cond_trans_op_end=np.asarray(flat_cond_op_end, dtype=np.int64),
        cond_trans_target=np.asarray(flat_cond_targets, dtype=np.int64),
        cond_op_kind=np.asarray(flat_cond_op_kind, dtype=np.int64),
        cond_op_param=np.asarray(flat_cond_op_param, dtype=np.float64),
        cond_op_fov_idx=np.asarray(flat_cond_op_fov_idx, dtype=np.int64),
        cond_fov_ecef=cond_fov_ecef_arr,
        cond_fov_cos=np.asarray(flat_cond_fov_cos, dtype=np.float64),
        cond_fov_negate=np.asarray(flat_cond_fov_neg, dtype=np.bool_),
        cond_sun_boresights=cond_sun_boresights_arr,
        cond_sun_cos=np.asarray(flat_cond_sun_cos, dtype=np.float64),
        rw_max_momentum=rw_max_momentum_arr,
        n_hold_timers=n_hold_timers,
        hold_src_mask=hold_src_mask,
        has_ace_cond=has_ace_cond,
        has_eclipse_cond=has_eclipse_cond,
        has_sun_cond=has_sun_cond,
        has_rate_err_cond=has_rate_err_cond,
        mode_names=tuple(leaf_names),
        session_times=np.empty(0, dtype=np.float64),
    )


def init_obc_work(runtime: OBCRuntime) -> np.ndarray:
    """Allocate mutable scalar state.

    Layout: ``[state, tc_idx, next_timed_t, fdir_latched, next_fov_t, enter_t,
    *hold_t, *after_t, *ace_t]``. ``after_t[i]`` is the start time of timed
    transition ``i`` (-1 while its source set is not occupied) and
    ``next_timed_t`` the earliest deadline among the ones that can fire in the
    current state.
    """
    n_ace = int(np.count_nonzero(runtime.fdir_monitor_ace_slot >= 0))
    after_base = _OBC_WORK_BASE + runtime.n_hold_timers
    work = np.empty(after_base + runtime.n_after_timers + n_ace, dtype=np.float64)
    work[0] = float(runtime.initial_state)
    work[1] = 0.0
    work[2] = np.inf
    work[3] = 0.0
    work[4] = 0.0
    work[5] = 0.0
    for i in range(_OBC_WORK_BASE, work.size):
        work[i] = -1.0
    for i in range(runtime.n_after_timers):
        if runtime.after_src_mask[i, runtime.initial_state]:
            work[after_base + i] = 0.0
            if runtime.after_target[i] >= 0:
                work[2] = min(work[2], runtime.after_duration[i])
    return work


@njit(cache=True, nogil=True, inline="always")
def _refresh_next_timed(state: int, obc: OBCRuntime, work: np.ndarray) -> None:
    """Store the earliest deadline of the timed transitions of ``state``."""
    after_base = _OBC_WORK_BASE + obc.n_hold_timers
    next_t = np.inf
    for i in range(obc.n_after_timers):
        if obc.after_target[i] >= 0 and obc.after_src_mask[i, state]:
            deadline = work[after_base + i] + obc.after_duration[i]
            if deadline < next_t:
                next_t = deadline
    work[2] = next_t


@njit(cache=True, nogil=True, inline="always")
def _enter_state(
    target: int,
    elapsed_s: float,
    obc: OBCRuntime,
    work: np.ndarray,
    goal_override: int,
) -> tuple[int, int, int]:
    prev = int(work[0])
    work[0] = float(target)
    work[4] = elapsed_s  # Allow immediate FOV evaluation in newly entered state.
    work[5] = elapsed_s
    # Entering a state restarts the HoldFor timers of its transitions. A timer
    # whose transition is active in both the old and the new state (a
    # parent-level HoldFor across a submode switch) keeps running.
    for i in range(obc.n_hold_timers):
        keep = prev != target and obc.hold_src_mask[i, prev] and obc.hold_src_mask[i, target]
        if not keep:
            work[_OBC_WORK_BASE + i] = -1.0
    # The clocks of the timed transitions follow the same rule: one starts when
    # its source set is entered and stops when the set is left.
    after_base = _OBC_WORK_BASE + obc.n_hold_timers
    for i in range(obc.n_after_timers):
        if obc.after_src_mask[i, target]:
            keep = prev != target and obc.after_src_mask[i, prev]
            if not keep:
                work[after_base + i] = elapsed_s
        else:
            work[after_base + i] = -1.0
    _refresh_next_timed(target, obc, work)
    # ACE debounce timers restart when the top-level mode changes.
    if obc.state_root[prev] != obc.state_root[target]:
        for i in range(after_base + obc.n_after_timers, work.size):
            work[i] = -1.0
    adcs_m = obc.state_adcs_mode[target]
    adcs_g = goal_override if goal_override >= 0 else obc.state_adcs_goal[target]
    return target, adcs_m, adcs_g


@njit(cache=True, nogil=True, inline="always")
def _restart_fired_timers(
    op_start: int,
    op_end: int,
    state: int,
    elapsed_s: float,
    obc: OBCRuntime,
    work: np.ndarray,
) -> None:
    """Restart the After and HoldFor timers of a condition transition that fired.

    Taking a transition leaves its source, so its timers start again even when
    the target lies inside its own source set (a parent-level or ``*``
    transition into one of its own leaves).
    """
    after_base = _OBC_WORK_BASE + obc.n_hold_timers
    for op_i in range(op_start, op_end):
        kind = obc.cond_op_kind[op_i]
        if kind == _COND_AFTER:
            idx = obc.cond_op_fov_idx[op_i]
            if obc.after_src_mask[idx, state]:
                work[after_base + idx] = elapsed_s
        elif kind == _COND_HOLD_FOR:
            work[_OBC_WORK_BASE + obc.cond_op_fov_idx[op_i]] = -1.0


@njit(cache=True, nogil=True, inline="always")
def _eval_cond_rpn(
    op_start: int,
    op_end: int,
    y: np.ndarray,
    elapsed_s: float,
    epoch_jd: float,
    obc: OBCRuntime,
    work: np.ndarray,
    ace_rad: float,
    cov_trace: float,
    in_eclipse: bool,
    rate_err: float,
    sun_x: float,
    sun_y: float,
    sun_z: float,
    est_valid: bool,
) -> bool:
    stack = np.zeros(32, dtype=np.bool_)
    sp = 0
    rate_norm = np.sqrt(y[4] * y[4] + y[5] * y[5] + y[6] * y[6])
    w_sq = 0.0
    for j in range(13, y.size):
        w_sq += y[j] * y[j]
    wheel_norm = np.sqrt(w_sq)
    max_sat = 0.0
    has_sat = (y.size > 13) and (obc.rw_max_momentum.size > 0)
    if has_sat:
        n_rw_check = min(y.size - 13, obc.rw_max_momentum.size)
        for j in range(n_rw_check):
            h_max = obc.rw_max_momentum[j]
            if h_max > 0.0:
                sat = abs(y[13 + j]) / h_max
                if sat > max_sat:
                    max_sat = sat
            else:
                has_sat = False
                break
    r_sat = y[7:10]
    r_norm = np.sqrt(r_sat[0] * r_sat[0] + r_sat[1] * r_sat[1] + r_sat[2] * r_sat[2])
    alt_m = r_norm - _R_EARTH_M
    for op_i in range(op_start, op_end):
        kind = obc.cond_op_kind[op_i]
        param = obc.cond_op_param[op_i]
        if kind == _COND_AND:
            sp -= 1
            stack[sp - 1] = stack[sp - 1] and stack[sp]
        elif kind == _COND_OR:
            sp -= 1
            stack[sp - 1] = stack[sp - 1] or stack[sp]
        elif kind == _COND_NOT:
            stack[sp - 1] = not stack[sp - 1]
        elif kind == _COND_RATE_BELOW:
            stack[sp] = rate_norm < param
            sp += 1
        elif kind == _COND_RATE_ABOVE:
            stack[sp] = rate_norm > param
            sp += 1
        elif kind == _COND_ACE_BELOW:
            stack[sp] = (not np.isnan(ace_rad)) and (ace_rad < param)
            sp += 1
        elif kind == _COND_ACE_ABOVE:
            stack[sp] = (not np.isnan(ace_rad)) and (ace_rad > param)
            sp += 1
        elif kind == _COND_WHEEL_ABOVE:
            stack[sp] = (y.size > 13) and (wheel_norm > param)
            sp += 1
        elif kind == _COND_WHEEL_BELOW:
            stack[sp] = (y.size > 13) and (wheel_norm < param)
            sp += 1
        elif kind == _COND_COV_ABOVE:
            stack[sp] = (not np.isnan(cov_trace)) and (cov_trace > param)
            sp += 1
        elif kind == _COND_COV_BELOW:
            stack[sp] = (not np.isnan(cov_trace)) and (cov_trace < param)
            sp += 1
        elif kind == _COND_IN_ECLIPSE:
            stack[sp] = in_eclipse
            sp += 1
        elif kind == _COND_AFTER:
            # The clock of this transition, started when its source set was entered.
            start_t = work[_OBC_WORK_BASE + obc.n_hold_timers + obc.cond_op_fov_idx[op_i]]
            stack[sp] = start_t >= 0.0 and time_reached(elapsed_s, start_t + param)
            sp += 1
        elif kind == _COND_HOLD_FOR:
            slot = _OBC_WORK_BASE + obc.cond_op_fov_idx[op_i]
            if stack[sp - 1]:
                if work[slot] < 0.0:
                    work[slot] = elapsed_s
                stack[sp - 1] = time_reached(elapsed_s, work[slot] + param)
            else:
                work[slot] = -1.0
                stack[sp - 1] = False
        elif kind == _COND_MISSION_TIME_AFTER:
            stack[sp] = time_reached(elapsed_s, param)
            sp += 1
        elif kind == _COND_IN_FOV:
            fidx = obc.cond_op_fov_idx[op_i]
            t_ecef = obc.cond_fov_ecef[fidx]
            rot = ecef_to_gcrf_matrix(epoch_jd, epoch_jd)
            t_eci = rot @ t_ecef
            dx = t_eci[0] - r_sat[0]
            dy = t_eci[1] - r_sat[1]
            dz = t_eci[2] - r_sat[2]
            dist = np.sqrt(dx * dx + dy * dy + dz * dz)
            rt_sq = t_ecef[0] * t_ecef[0] + t_ecef[1] * t_ecef[1] + t_ecef[2] * t_ecef[2]
            r_horizon = np.sqrt(max(0.0, r_norm * r_norm - rt_sq))
            if dist > r_horizon:
                in_cone = False
            else:
                cos_off = -(dx * r_sat[0] + dy * r_sat[1] + dz * r_sat[2]) / (dist * r_norm)
                in_cone = cos_off >= obc.cond_fov_cos[fidx]
            stack[sp] = (not in_cone) if obc.cond_fov_negate[fidx] else in_cone
            sp += 1
        elif kind == _COND_GS_ELEV_ABOVE:
            gs_idx = obc.cond_op_fov_idx[op_i]
            gs_ecef = obc.cond_fov_ecef[gs_idx]
            rot = ecef_to_gcrf_matrix(epoch_jd, epoch_jd)
            gs_eci = rot @ gs_ecef
            rx = r_sat[0] - gs_eci[0]
            ry = r_sat[1] - gs_eci[1]
            rz = r_sat[2] - gs_eci[2]
            dist = np.sqrt(rx * rx + ry * ry + rz * rz)
            gs_norm = np.sqrt(
                gs_eci[0] * gs_eci[0] + gs_eci[1] * gs_eci[1] + gs_eci[2] * gs_eci[2]
            )
            if dist > 0.0 and gs_norm > 0.0:
                sin_el = (
                    rx * gs_eci[0] + ry * gs_eci[1] + rz * gs_eci[2]
                ) / (dist * gs_norm)
                in_el = sin_el >= obc.cond_fov_cos[gs_idx]
            else:
                in_el = False
            stack[sp] = (not in_el) if obc.cond_fov_negate[gs_idx] else in_el
            sp += 1
        elif kind == _COND_SUN_ANGLE_BELOW or kind == _COND_SUN_ANGLE_ABOVE:
            ok = False
            if not np.isnan(sun_x) and not np.isnan(sun_y) and not np.isnan(sun_z):
                sx = sun_x - r_sat[0]
                sy = sun_y - r_sat[1]
                sz = sun_z - r_sat[2]
                s_norm = np.sqrt(sx * sx + sy * sy + sz * sz)
                if s_norm > 0.0:
                    u_sun_eci = np.array(
                        [sx / s_norm, sy / s_norm, sz / s_norm], dtype=np.float64
                    )
                    dcm_b_from_i = quaternion_to_dcm(y[0:4])
                    u_sun_body = dcm_b_from_i @ u_sun_eci
                    s_idx = obc.cond_op_fov_idx[op_i]
                    b = obc.cond_sun_boresights[s_idx]
                    cos_ang = (
                        b[0] * u_sun_body[0]
                        + b[1] * u_sun_body[1]
                        + b[2] * u_sun_body[2]
                    )
                    if kind == _COND_SUN_ANGLE_BELOW:
                        ok = cos_ang > obc.cond_sun_cos[s_idx]
                    else:
                        ok = cos_ang < obc.cond_sun_cos[s_idx]
            stack[sp] = ok
            sp += 1
        elif kind == _COND_ALT_BELOW:
            stack[sp] = alt_m < param
            sp += 1
        elif kind == _COND_ALT_ABOVE:
            stack[sp] = alt_m > param
            sp += 1
        elif kind == _COND_WHEEL_SAT_BELOW:
            stack[sp] = has_sat and (max_sat < param)
            sp += 1
        elif kind == _COND_WHEEL_SAT_ABOVE:
            stack[sp] = has_sat and (max_sat > param)
            sp += 1
        elif kind == _COND_RATE_ERR_BELOW:
            stack[sp] = (not np.isnan(rate_err)) and (rate_err < param)
            sp += 1
        elif kind == _COND_RATE_ERR_ABOVE:
            stack[sp] = (not np.isnan(rate_err)) and (rate_err > param)
            sp += 1
        elif kind == _COND_EST_VALID:
            stack[sp] = est_valid
            sp += 1
    return stack[0] if sp > 0 else False


@njit(cache=True, nogil=True)
def _eval_entry_conditions(
    state: int,
    y: np.ndarray,
    elapsed_s: float,
    epoch_jd: float,
    obc: OBCRuntime,
    work: np.ndarray,
    ace_rad: float,
    cov_trace: float,
    in_eclipse: bool,
    rate_err: float,
    sun_x: float,
    sun_y: float,
    sun_z: float,
    est_valid: bool,
) -> None:
    """Evaluate a just-entered state's condition transitions without firing them.

    Only the side effect matters: a HoldFor whose condition holds at the entry
    tick starts its timer there, as After counts from the entry. Entries
    through a telecommand or a timed transition get this from step 4; FDIR,
    InFOV and condition entries return early and call this instead.
    """
    for k in range(obc.cond_trans_start[state], obc.cond_trans_end[state]):
        _eval_cond_rpn(
            obc.cond_trans_op_start[k],
            obc.cond_trans_op_end[k],
            y,
            elapsed_s,
            epoch_jd,
            obc,
            work,
            ace_rad,
            cov_trace,
            in_eclipse,
            rate_err,
            sun_x,
            sun_y,
            sun_z,
            est_valid,
        )


@njit(cache=True, nogil=True, inline="always")
def _merge_adcs_command(
    pending_mode: int, pending_goal: int, mode: int, goal: int
) -> tuple[int, int]:
    """A new mode replaces the whole command, including any earlier goal.

    A goal alone overrides the goal without dropping a pending mode. This
    applies both within an OBC tick and between successive ADCS ticks.
    """
    if mode >= 0:
        return mode, goal
    return pending_mode, goal if goal >= 0 else pending_goal


@njit(cache=True)
def _pause_session(y, elapsed_s, state, times):
    with objmode():
        _active_session()._python_pause(elapsed_s, y, state, times)


@njit(cache=True)
def _next_arrival(times):
    with objmode(code="int64", sequence="int64"):
        code, sequence = _active_session()._python_pop(times)
    return code, sequence


@njit(cache=True)
def _report_arrival(sequence, elapsed_s, matched):
    with objmode():
        _active_session()._handled(sequence, elapsed_s, matched)


@njit(cache=True, nogil=True)
def _step_obc_core(
    y: np.ndarray,
    elapsed_s: float,
    epoch_jd: float,
    dt_obc: float,
    obc: OBCRuntime,
    work: np.ndarray,
    ace_rad: float = -1.0,
    cov_trace: float = -1.0,
    in_eclipse: bool = False,
    rate_err: float = -1.0,
    sun_x: float = np.nan,
    sun_y: float = np.nan,
    sun_z: float = np.nan,
    est_valid: bool = True,
) -> tuple[int, int, int, int, int]:
    """Advance OBC FDIR, telecommands, auto-completion, and orbital swath triggers."""
    if ace_rad < 0.0:
        ace_rad = np.nan
    if cov_trace < 0.0:
        cov_trace = np.nan
    if rate_err < 0.0:
        rate_err = np.nan
    state = int(work[0])
    cmd_mode = -1
    cmd_goal = -1
    entered_state = -1
    fired_tc_idx = -1

    live = obc.session_times
    if live.size and time_reached(elapsed_s, live[0]):
        _pause_session(y, elapsed_s, state, live)

    # 1. Fast FDIR check.
    if obc.fdir_enabled and work[3] == 0.0:
        for i in range(obc.fdir_monitor_kinds.size):
            mkind = obc.fdir_monitor_kinds[i]
            limit = obc.fdir_monitor_thresholds[i]
            tripped = False
            if mkind == _FDIR_ANGULAR_RATE:
                wx, wy, wz = y[4], y[5], y[6]
                tripped = wx * wx + wy * wy + wz * wz > limit * limit
            elif mkind == _FDIR_WHEEL_SAT:
                if y.size > 13 and obc.rw_max_momentum.size > 0:
                    n_rw_check = min(y.size - 13, obc.rw_max_momentum.size)
                    for j in range(n_rw_check):
                        h_max = obc.rw_max_momentum[j]
                        if h_max > 0.0 and abs(y[13 + j]) / h_max > limit:
                            tripped = True
                            break
            elif mkind == _FDIR_ACE:
                ace_slot = obc.fdir_monitor_ace_slot[i]
                if not obc.fdir_monitor_scope[i, state]:
                    if ace_slot >= 0:
                        work[ace_slot] = -1.0
                else:
                    above = (not np.isnan(ace_rad)) and (ace_rad > limit)
                    if ace_slot >= 0:
                        # Debounce: the error must stay above the limit for the
                        # monitor duration before commanding the target mode.
                        if above:
                            if work[ace_slot] < 0.0:
                                work[ace_slot] = elapsed_s
                            tripped = time_reached(
                                elapsed_s, work[ace_slot] + obc.fdir_monitor_durations[i]
                            )
                        else:
                            work[ace_slot] = -1.0
                    else:
                        tripped = above
            elif mkind == _FDIR_COV:
                tripped = (not np.isnan(cov_trace)) and (cov_trace > limit)
            if tripped:
                    work[3] = 1.0
                    fdir_target = obc.fdir_monitor_targets[i]
                    f_start = obc.fdir_trans_start[state]
                    f_end = obc.fdir_trans_end[state]
                    for k in range(f_start, f_end):
                        mon_filter = obc.fdir_trans_monitor[k]
                        if mon_filter < 0 or mon_filter == i:
                            fdir_target = obc.fdir_trans_target[k]
                            break
                    st, cm, cg = _enter_state(fdir_target, elapsed_s, obc, work, -1)
                    _eval_entry_conditions(
                        st, y, elapsed_s, epoch_jd, obc, work, ace_rad, cov_trace,
                        in_eclipse, rate_err, sun_x, sun_y, sun_z, est_valid,
                    )
                    return st, cm, cg, st, -1

    # 2. Telecommand & auto-completion wake-up check.
    tc_idx = int(work[1])
    live_time = live[1] if live.size else np.inf
    next_tc_t = min(obc.tc_times[tc_idx], live_time)
    auto_t = work[2]
    if time_reached(elapsed_s, next_tc_t) or time_reached(elapsed_s, auto_t):
        while time_reached(elapsed_s, min(obc.tc_times[tc_idx], live_time)):
            # The preloaded timelines win exact ties. Both sources use the
            # same transition, goal override and fault handling below.
            sequence = -1
            matched = False
            if live.size and live_time < obc.tc_times[tc_idx]:
                cmd, sequence = _next_arrival(live)
                live_time = live[1]
                tl_goal = -1
            else:
                cmd = obc.tc_codes[tc_idx]
                tl_goal = obc.tc_goals[tc_idx]
                tc_idx += 1
                work[1] = float(tc_idx)
            start = obc.tc_trans_start[state]
            end = obc.tc_trans_end[state]
            for k in range(start, end):
                if obc.tc_trans_code[k] == cmd:
                    target = obc.tc_trans_target[k]
                    if target != state:
                        work[3] = 0.0
                    tr_goal = obc.tc_trans_goal[k]
                    override = tl_goal if tl_goal >= 0 else tr_goal
                    state, cm, cg = _enter_state(target, elapsed_s, obc, work, override)
                    entered_state = state
                    fired_tc_idx = k
                    matched = True
                    cmd_mode, cmd_goal = _merge_adcs_command(cmd_mode, cmd_goal, cm, cg)
                    break

            if live.size and sequence >= 0:
                _report_arrival(sequence, elapsed_s, matched)

        # Timed transitions (After, Completion, Mode.duration), one clock each.
        # Among the ones that are due the highest priority fires; ties go to the
        # earlier deadline, then to the clock that started first (the outer
        # mode), then to declaration order. None fires on a tick a telecommand
        # already switched the state.
        if entered_state < 0 and time_reached(elapsed_s, work[2]):
            after_base = _OBC_WORK_BASE + obc.n_hold_timers
            best = -1
            best_prio = 0
            best_deadline = 0.0
            best_start = 0.0
            for i in range(obc.n_after_timers):
                if obc.after_target[i] < 0 or not obc.after_src_mask[i, state]:
                    continue
                start_t = work[after_base + i]
                deadline = start_t + obc.after_duration[i]
                if start_t < 0.0 or not time_reached(elapsed_s, deadline):
                    continue
                prio = obc.after_priority[i]
                if (
                    best < 0
                    or prio > best_prio
                    or (
                        prio == best_prio
                        and (
                            # Treat roundoff in the sum as a tie, e.g. 0.3 + 0.6 vs 0.9.
                            not time_reached(deadline, best_deadline)
                            or (time_reached(best_deadline, deadline) and start_t < best_start)
                        )
                    )
                ):
                    best = i
                    best_prio = prio
                    best_deadline = deadline
                    best_start = start_t
            if best >= 0:
                auto_target = obc.after_target[best]
                if auto_target != state:
                    work[3] = 0.0
                state, cm, cg = _enter_state(auto_target, elapsed_s, obc, work, -1)
                # The transition that fired starts again even when its target
                # lies inside its own source set.
                if obc.after_src_mask[best, state]:
                    work[after_base + best] = elapsed_s
                    _refresh_next_timed(state, obc, work)
                entered_state = state
                cmd_mode, cmd_goal = _merge_adcs_command(cmd_mode, cmd_goal, cm, cg)

    # 3. Active-state orbital/nadir swath (InFOV) check with spatial skip timer.
    fov_start = obc.fov_trans_start[state]
    fov_end = obc.fov_trans_end[state]
    if fov_start < fov_end and time_reached(elapsed_s, work[4]):
        r_sat = y[7:10]
        v_sat = y[10:13]
        r_norm = np.sqrt(r_sat[0] * r_sat[0] + r_sat[1] * r_sat[1] + r_sat[2] * r_sat[2])
        v_norm = np.sqrt(v_sat[0] * v_sat[0] + v_sat[1] * v_sat[1] + v_sat[2] * v_sat[2])
        rot = ecef_to_gcrf_matrix(epoch_jd, epoch_jd)
        min_skip = np.inf

        for k in range(fov_start, fov_end):
            t_ecef = obc.fov_ecef[k]
            t_eci = rot @ t_ecef
            dx = t_eci[0] - r_sat[0]
            dy = t_eci[1] - r_sat[1]
            dz = t_eci[2] - r_sat[2]
            dist = np.sqrt(dx * dx + dy * dy + dz * dz)
            rt_sq = t_ecef[0] * t_ecef[0] + t_ecef[1] * t_ecef[1] + t_ecef[2] * t_ecef[2]
            r_horizon = np.sqrt(max(0.0, r_norm * r_norm - rt_sq))

            if dist > r_horizon:
                in_cone = False
                v_max = v_norm + _OMEGA_EARTH * np.sqrt(rt_sq)
                dt_skip = (dist - r_horizon) / max(1.0, v_max)
                if 0.9 * dt_skip < min_skip:
                    min_skip = 0.9 * dt_skip
            else:
                # Off-nadir cosine: dot(rel / dist, -r_sat / r_norm)
                cos_off_nadir = -(dx * r_sat[0] + dy * r_sat[1] + dz * r_sat[2]) / (dist * r_norm)
                in_cone = cos_off_nadir >= obc.fov_cos_limit[k]
                min_skip = 0.0

            triggered = (not in_cone) if obc.fov_negate[k] else in_cone
            if triggered:
                fov_target = obc.fov_target[k]
                if fov_target != state:
                    work[3] = 0.0
                state, cm, cg = _enter_state(
                    fov_target, elapsed_s, obc, work, obc.fov_goal[k]
                )
                entered_state = state
                cmd_mode, cmd_goal = _merge_adcs_command(cmd_mode, cmd_goal, cm, cg)
                _eval_entry_conditions(
                    state, y, elapsed_s, epoch_jd, obc, work, ace_rad, cov_trace,
                    in_eclipse, rate_err, sun_x, sun_y, sun_z, est_valid,
                )
                return state, cmd_mode, cmd_goal, entered_state, fired_tc_idx

        if min_skip > dt_obc and not np.isinf(min_skip):
            work[4] = elapsed_s + min_skip
        else:
            work[4] = elapsed_s + dt_obc

    # 4. General boolean/threshold condition transitions. These are evaluated
    # even on the tick a state was entered so a HoldFor timer starts at entry;
    # the transition itself only fires when the state was not entered this tick.
    # A state entered here gets the same entry-tick evaluation.
    c_start = obc.cond_trans_start[state]
    c_end = obc.cond_trans_end[state]
    for k in range(c_start, c_end):
        if _eval_cond_rpn(
            obc.cond_trans_op_start[k],
            obc.cond_trans_op_end[k],
            y,
            elapsed_s,
            epoch_jd,
            obc,
            work,
            ace_rad,
            cov_trace,
            in_eclipse,
            rate_err,
            sun_x,
            sun_y,
            sun_z,
            est_valid,
        ):
            if entered_state < 0:
                c_target = obc.cond_trans_target[k]
                if c_target != state:
                    work[3] = 0.0
                state, cm, cg = _enter_state(c_target, elapsed_s, obc, work, -1)
                _restart_fired_timers(
                    obc.cond_trans_op_start[k], obc.cond_trans_op_end[k],
                    state, elapsed_s, obc, work,
                )
                entered_state = state
                cmd_mode, cmd_goal = _merge_adcs_command(cmd_mode, cmd_goal, cm, cg)
                _eval_entry_conditions(
                    state, y, elapsed_s, epoch_jd, obc, work, ace_rad, cov_trace,
                    in_eclipse, rate_err, sun_x, sun_y, sun_z, est_valid,
                )
                return state, cmd_mode, cmd_goal, entered_state, fired_tc_idx

    return state, cmd_mode, cmd_goal, entered_state, fired_tc_idx


@njit(cache=True, nogil=True)
def step_obc(
    y: np.ndarray,
    elapsed_s: float,
    epoch_jd: float,
    dt_obc: float,
    obc: OBCRuntime,
    work: np.ndarray,
) -> tuple[int, int, int]:
    """Advance OBC FDIR, telecommands, auto-completion, and orbital swath triggers."""
    state, cmd_mode, cmd_goal, _, _ = _step_obc_core(
        y, elapsed_s, epoch_jd, dt_obc, obc, work
    )
    return state, cmd_mode, cmd_goal
