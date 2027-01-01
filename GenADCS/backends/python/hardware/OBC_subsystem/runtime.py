"""Compiled Numba runtime for the OBC state machine, FDIR, and swath triggers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any, NamedTuple, cast

import numpy as np
from numba import njit, objmode

from GenADCS.backends.shared import _runtime_spec as layout
from GenADCS.backends.shared.session import _active_session

from GenADCS.backends.shared.earth_constants import EARTH_EQUATORIAL_RADIUS_M as _R_EARTH_M
from GenADCS.backends.shared._runtime_spec import (
    CONDITION_CODE_MIN,
    CONDITION_CODE_MAX,
    ESTIMATOR_FAILED_SLOT,
    OBC_WORK_BASE,
    UNAVAILABLE_SLOT,
    FDIR_ANGULAR_RATE as _FDIR_ANGULAR_RATE,
    FDIR_WHEEL_SAT as _FDIR_WHEEL_SAT,
    FDIR_ACE as _FDIR_ACE,
    FDIR_COV as _FDIR_COV,
    COND_AND as _COND_AND,
    COND_OR as _COND_OR,
    COND_NOT as _COND_NOT,
    COND_UNAVAILABLE as _COND_UNAVAILABLE,
    COND_RATE_BELOW as _COND_RATE_BELOW,
    COND_RATE_ABOVE as _COND_RATE_ABOVE,
    COND_ACE_BELOW as _COND_ACE_BELOW,
    COND_ACE_ABOVE as _COND_ACE_ABOVE,
    COND_WHEEL_ABOVE as _COND_WHEEL_ABOVE,
    COND_WHEEL_BELOW as _COND_WHEEL_BELOW,
    COND_COV_ABOVE as _COND_COV_ABOVE,
    COND_COV_BELOW as _COND_COV_BELOW,
    COND_IN_ECLIPSE as _COND_IN_ECLIPSE,
    COND_IN_FOV as _COND_IN_FOV,
    COND_AFTER as _COND_AFTER,
    COND_HOLD_FOR as _COND_HOLD_FOR,
    COND_MISSION_TIME_AFTER as _COND_MISSION_TIME_AFTER,
    COND_GS_ELEV_ABOVE as _COND_GS_ELEV_ABOVE,
    COND_SUN_ANGLE_BELOW as _COND_SUN_ANGLE_BELOW,
    COND_SUN_ANGLE_ABOVE as _COND_SUN_ANGLE_ABOVE,
    COND_ALT_BELOW as _COND_ALT_BELOW,
    COND_ALT_ABOVE as _COND_ALT_ABOVE,
    COND_WHEEL_SAT_BELOW as _COND_WHEEL_SAT_BELOW,
    COND_WHEEL_SAT_ABOVE as _COND_WHEEL_SAT_ABOVE,
    COND_RATE_ERR_BELOW as _COND_RATE_ERR_BELOW,
    COND_RATE_ERR_ABOVE as _COND_RATE_ERR_ABOVE,
    COND_EST_VALID as _COND_EST_VALID,
    COND_EST_FAILED as _COND_EST_FAILED,
)

from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CoordinateGoal, Goal
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSSMRuntime,
    GoalTable,
    apply_hw_mask,
    compile_actuator_masks,
    compile_sensor_mask,
    compile_thruster_mask,
)
from GenADCS.backends.python.helpers.math.frames.conversions import (
    ecef_to_gcrf_matrix,
)
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.helpers.math.time._time_grid import time_reached

from .fdir import (
    FDIR,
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
    EstimatorFailed,
    EstimatorValid,
    FDIRTriggered,
    GroundStationElevationAbove,
    HoldFor,
    InEclipse,
    InFOV,
    MissionTimeAfter,
    Mode,
    Not,
    Unavailable,
    Or,
    RateAbove,
    RateBelow,
    RateErrorAbove,
    RateErrorBelow,
    StateMachine,
    SunAngleAbove,
    SunAngleBelow,
    Telecommand,
    Transition,
    WheelAbove,
    WheelBelow,
    WheelSaturationAbove,
    WheelSaturationBelow,
)

_CONDITION_STACK_SIZE = 32

# work[UNAVAILABLE_SLOT] holds the signed, one-based index of the first
# unresolved decision on this tick. Monitors are negative. Conditions then
# direct InFOV transitions are positive.

# A timed transition: duration (s), target state, priority, source states.
_Timer = tuple[float, int, int, list[int]]


class PendingReadings(NamedTuple):
    """Direct measurements whose first sampling opportunity follows this OBC tick."""

    wheels: bool = False
    gyro: bool = False
    rate_error: bool = False  # Gyro pending, but the reference rate is available.


_NO_PENDING_READINGS = PendingReadings()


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
    fov_ecef: np.ndarray  # Each site has two rows: position in metres and unit up.
    fov_limit_rad: np.ndarray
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
    # Top-level mode index per OBC state.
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
    inhibit_adcs_timeline: bool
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
    cond_fov_ecef: np.ndarray  # Each site has two rows: position in metres and unit up.
    cond_fov_limit_rad: np.ndarray
    cond_fov_negate: np.ndarray
    cond_sun_boresights: np.ndarray
    cond_sun_cos: np.ndarray
    reference_radius_m: float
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
        fov_ecef=np.zeros((0, 2, 3), dtype=np.float64),
        fov_limit_rad=empty_f,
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
        inhibit_adcs_timeline=False,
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
        cond_fov_ecef=np.zeros((0, 2, 3), dtype=np.float64),
        cond_fov_limit_rad=empty_f,
        cond_fov_negate=np.zeros(0, dtype=np.bool_),
        cond_sun_boresights=np.zeros((0, 3), dtype=np.float64),
        cond_sun_cos=empty_f,
        reference_radius_m=_R_EARTH_M,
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


def _check_condition_stack(ops: Sequence[int], start: int, end: int) -> None:
    """Count live operands in evaluation order, including each immediate reduction."""
    depth = 0
    for index in range(start, end):
        kind = ops[index]
        if not CONDITION_CODE_MIN <= kind <= CONDITION_CODE_MAX:
            raise ValueError("unknown OBC condition opcode")
        if kind in (_COND_AND, _COND_OR):
            depth -= 1
        elif kind not in (_COND_NOT, _COND_UNAVAILABLE, _COND_HOLD_FOR):
            depth += 1
            if depth > _CONDITION_STACK_SIZE:
                raise ValueError(
                    f"OBC condition exceeds the limit of {_CONDITION_STACK_SIZE} simultaneous operands"
                )


def _place_ecef(coord: CoordinateGoal) -> np.ndarray:
    """Store the site and its geodetic vertical together before entering Numba."""
    lat, lon = math.radians(coord.lat_deg), math.radians(coord.lon_deg)
    up = np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    return np.stack((coord.target_ecef_m, up))


class _ConditionCompiler:
    """Build the postfix condition program before entering Numba.

    Each operation has a kind, numeric argument and optional table index.
    Composite conditions emit their children first. A clock belongs to the
    transition that created it, even when several source modes share it.
    """

    def __init__(self, after_timers: list[_Timer]) -> None:
        self.after_timers = after_timers
        self.op_kind: list[int] = []
        self.op_param: list[float] = []
        self.op_fov_idx: list[int] = []
        self.fov_ecef: list[np.ndarray] = []
        self.fov_limit_rad: list[float] = []
        self.fov_neg: list[bool] = []
        self.sun_boresights: list[np.ndarray] = []
        self.sun_cos: list[float] = []
        self.hold_sources: list[list[int]] = []
        self.has_ace_cond = False
        self.has_eclipse_cond = False
        self.has_sun_cond = False
        self.has_rate_err_cond = False

    def _emit(self, kind: int, parameter: float = 0.0, index: int = -1) -> None:
        self.op_kind.append(kind)
        self.op_param.append(parameter)
        self.op_fov_idx.append(index)

    def compile(self, trigger: object, sources: list[int]) -> tuple[int, int]:
        """Return the half-open range of instructions for one transition."""
        start = len(self.op_kind)
        self._visit(trigger, sources)
        end = len(self.op_kind)
        _check_condition_stack(self.op_kind, start, end)
        return start, end

    def _emit_place(self, kind: int, coord: CoordinateGoal, limit: float, negate: bool) -> None:
        self._emit(kind, index=len(self.fov_ecef))
        self.fov_ecef.append(_place_ecef(coord))
        self.fov_limit_rad.append(limit)
        self.fov_neg.append(bool(negate))

    def _visit(self, trig: object, sources: list[int]) -> None:
        if isinstance(trig, (And, Or)):
            operator = _COND_AND if isinstance(trig, And) else _COND_OR
            self._visit(trig.triggers[0], sources)
            for sub in trig.triggers[1:]:
                self._visit(sub, sources)
                self._emit(operator)
        elif isinstance(trig, (Not, Unavailable)):
            self._visit(trig.trigger, sources)
            self._emit(_COND_NOT if isinstance(trig, Not) else _COND_UNAVAILABLE)
        elif isinstance(trig, RateBelow):
            self._emit(_COND_RATE_BELOW, float(trig.threshold))
        elif isinstance(trig, RateAbove):
            self._emit(_COND_RATE_ABOVE, float(trig.threshold))
        elif isinstance(trig, ACEBelow):
            self.has_ace_cond = True
            self._emit(_COND_ACE_BELOW, float(trig.threshold))
        elif isinstance(trig, ACEAbove):
            self.has_ace_cond = True
            self._emit(_COND_ACE_ABOVE, float(trig.threshold))
        elif isinstance(trig, WheelAbove):
            self._emit(_COND_WHEEL_ABOVE, float(trig.threshold))
        elif isinstance(trig, WheelBelow):
            self._emit(_COND_WHEEL_BELOW, float(trig.threshold))
        elif isinstance(trig, CovarianceAbove):
            self._emit(_COND_COV_ABOVE, float(trig.threshold))
        elif isinstance(trig, CovarianceBelow):
            self._emit(_COND_COV_BELOW, float(trig.threshold))
        elif isinstance(trig, InEclipse):
            self.has_eclipse_cond = True
            self._emit(_COND_IN_ECLIPSE)
            if trig.negate:
                self._emit(_COND_NOT)
        elif isinstance(trig, After):
            self._emit(_COND_AFTER, float(trig.duration), index=len(self.after_timers))
            self.after_timers.append((float(trig.duration), -1, 0, sources))
        elif isinstance(trig, HoldFor):
            self._visit(trig.trigger, sources)
            hold_idx = len(self.hold_sources)
            self.hold_sources.append(sources)
            self._emit(_COND_HOLD_FOR, float(trig.duration), index=hold_idx)
        elif isinstance(trig, MissionTimeAfter):
            self._emit(_COND_MISSION_TIME_AFTER, float(trig.time_s))
        elif isinstance(trig, InFOV):
            coord = CoordinateGoal(trig.lat, trig.lon, trig.alt_km)
            self._emit_place(_COND_IN_FOV, coord, math.radians(trig.max_off_nadir_deg), trig.negate)
        elif isinstance(trig, GroundStationElevationAbove):
            coord = CoordinateGoal(trig.lat, trig.lon, trig.alt_km)
            self._emit_place(_COND_GS_ELEV_ABOVE, coord, math.radians(trig.min_el_deg), trig.negate)
        elif isinstance(trig, (SunAngleBelow, SunAngleAbove)):
            self.has_sun_cond = True
            b = np.asarray(trig.boresight, dtype=np.float64)
            b = b / np.linalg.norm(b)
            s_idx = len(self.sun_boresights)
            self.sun_boresights.append(b)
            deg = trig.max_deg if isinstance(trig, SunAngleBelow) else trig.min_deg
            self.sun_cos.append(math.cos(math.radians(deg)))
            kind = _COND_SUN_ANGLE_BELOW if isinstance(trig, SunAngleBelow) else _COND_SUN_ANGLE_ABOVE
            self._emit(kind, index=s_idx)
        elif isinstance(trig, AltitudeBelow):
            self._emit(_COND_ALT_BELOW, float(trig.alt_m))
        elif isinstance(trig, AltitudeAbove):
            self._emit(_COND_ALT_ABOVE, float(trig.alt_m))
        elif isinstance(trig, WheelSaturationBelow):
            self._emit(_COND_WHEEL_SAT_BELOW, float(trig.fraction))
        elif isinstance(trig, WheelSaturationAbove):
            self._emit(_COND_WHEEL_SAT_ABOVE, float(trig.fraction))
        elif isinstance(trig, RateErrorBelow):
            self.has_rate_err_cond = True
            self._emit(_COND_RATE_ERR_BELOW, float(trig.threshold))
        elif isinstance(trig, RateErrorAbove):
            self.has_rate_err_cond = True
            self._emit(_COND_RATE_ERR_ABOVE, float(trig.threshold))
        elif isinstance(trig, (EstimatorValid, EstimatorFailed)):
            self._emit(_COND_EST_FAILED if isinstance(trig, EstimatorFailed) else _COND_EST_VALID)
            if trig.negate:
                self._emit(_COND_NOT)
        else:
            raise TypeError(f"unsupported condition trigger: {type(trig).__name__}")


class _ModeTree:
    """Leaf modes of a state machine; the index of a leaf is its OBC state."""

    def __init__(self, modes: Sequence[Mode]) -> None:
        self.by_name = {mode.name: mode for mode in modes}
        self.names: list[str] = []
        self.modes: list[Mode] = []
        self.parents: list[Mode | None] = []
        self.roots: list[int] = []
        for root, mode in enumerate(modes):
            for leaf in mode.submodes or (mode,):
                if leaf.submodes:
                    raise ValueError(
                        "OBC supports at most two mode levels. Flatten "
                        f"{mode.name}.{leaf.name}.{leaf.submodes[0].name} before simulation."
                    )
                self.names.append(f"{mode.name}.{leaf.name}" if mode.submodes else mode.name)
                self.modes.append(leaf)
                self.parents.append(mode if mode.submodes else None)
                self.roots.append(root)
        self.ids = {name: idx for idx, name in enumerate(self.names)}

    def target(self, name: str) -> int:
        return _resolve_target(name, self.by_name, self.ids)

    def sources(self, pattern: str) -> list[int]:
        return _resolve_sources(pattern, self.by_name, self.names, self.ids)

    def binding(self, idx: int, key: str) -> object:
        """Return the binding of a leaf, or that of its parent if it has none."""
        binding = self.modes[idx].bindings.get(key)
        parent = self.parents[idx]
        if binding is None and parent is not None:
            binding = parent.bindings.get(key)
        return binding


class _Devices(NamedTuple):
    """Devices that modes and telecommands switch on and off."""

    sensors: Sequence[object]
    reaction_wheels: Sequence[object]
    magnetorquers: Sequence[object]
    thrusters: Sequence[object]

    def sensor_mask(self, spec: object) -> np.ndarray:
        return compile_sensor_mask(cast("Mapping[object, bool] | None", spec), self.sensors)

    def actuator_masks(self, spec: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the wheel, magnetorquer and thruster masks."""
        switches = cast("Mapping[object, bool] | None", spec)
        rw, mtq = compile_actuator_masks(
            switches, self.reaction_wheels, self.magnetorquers, self.thrusters
        )
        return rw, mtq, compile_thruster_mask(switches, self.thrusters)


class _Transitions:
    """Transitions per OBC state. The first entry of each row is its priority."""

    def __init__(self, n_states: int) -> None:
        self.telecommand: list[list[tuple[Any, ...]]] = [[] for _ in range(n_states)]
        self.fov: list[list[tuple[Any, ...]]] = [[] for _ in range(n_states)]
        self.fdir: list[list[tuple[Any, ...]]] = [[] for _ in range(n_states)]
        self.condition: list[list[tuple[Any, ...]]] = [[] for _ in range(n_states)]


def _duration_timers(sm: StateMachine, tree: _ModeTree) -> list[_Timer]:
    """Build one timer for each mode that has a duration and an auto_target."""
    timers: list[_Timer] = []
    for mode in sm.modes:
        if mode.submodes and mode.duration is not None and mode.auto_target is not None:
            timers.append(
                (
                    float(mode.duration),
                    tree.target(mode.auto_target),
                    0,
                    tree.sources(f"{mode.name}.*"),
                )
            )
    for idx, (leaf, parent) in enumerate(zip(tree.modes, tree.parents)):
        if leaf.duration is not None and leaf.auto_target is not None:
            target = leaf.auto_target
            # A plain name means a sibling submode before a top-level mode.
            if parent is not None and "." not in target and f"{parent.name}.{target}" in tree.ids:
                target = f"{parent.name}.{target}"
            timers.append((float(leaf.duration), tree.target(target), 0, [idx]))
    return timers


def _state_bindings(
    sm: StateMachine,
    tree: _ModeTree,
    adcs_mode_to_id: Mapping[str, int],
    goal_table: GoalTable,
    devices: _Devices,
) -> dict[str, Any]:
    """Build the ADCS mode, goal and device masks that each state applies."""
    # A parent's device masks are checked even when every submode overrides
    # them, as on the compiled backends, which resolve each mode they read.
    for mode in sm.modes:
        if mode.submodes:
            if mode.bindings.get("sensors") is not None:
                devices.sensor_mask(mode.bindings["sensors"])
            if mode.bindings.get("actuators") is not None:
                devices.actuator_masks(mode.bindings["actuators"])

    def adcs_mode(name: str) -> int:
        if name not in adcs_mode_to_id:
            raise ValueError(f"OBC binding references unknown ADCS mode {name!r}")
        return adcs_mode_to_id[name]

    n_states = len(tree.names)
    modes = np.full(n_states, -1, dtype=np.int64)
    goals = np.full(n_states, -1, dtype=np.int64)
    sensors, wheels, magnetorquers, thrusters = (
        np.full((n_states, len(group)), -1, dtype=np.int8) for group in devices
    )
    for idx in range(n_states):
        binding = tree.binding(idx, "adcs")
        if isinstance(binding, str):
            modes[idx] = adcs_mode(binding)
        elif isinstance(binding, Goal):
            goals[idx] = goal_table.register(binding)
        elif isinstance(binding, tuple) and len(binding) == 2:
            modes[idx] = adcs_mode(binding[0])
            goals[idx] = goal_table.register(binding[1])

        spec = tree.binding(idx, "sensors")
        if spec is not None:
            sensors[idx] = devices.sensor_mask(spec)
        spec = tree.binding(idx, "actuators")
        if spec is not None:
            wheels[idx], magnetorquers[idx], thrusters[idx] = devices.actuator_masks(spec)

    return {
        "state_adcs_mode": modes,
        "state_adcs_goal": goals,
        "state_sensor_mask": sensors,
        "state_rw_mask": wheels,
        "state_mtq_mask": magnetorquers,
        "state_thruster_mask": thrusters,
        "state_root": np.asarray(tree.roots, dtype=np.int64),
    }


def _completion_timers(tr: Transition, tree: _ModeTree) -> list[_Timer]:
    target = tree.target(tr.target)
    sources = tree.sources(tr.source)
    named = tree.by_name.get(tr.source)
    if named is not None and named.submodes and named.duration is not None:
        # The parent's own duration, counted from the entry of the parent.
        return [(float(named.duration), target, int(tr.priority), sources)]
    # One clock per source leaf, each with that leaf's duration.
    timers: list[_Timer] = []
    for src in sources:
        duration = tree.modes[src].duration
        if duration is None:
            raise ValueError(_completion_error(tr.source, tr.target, tree.names[src]))
        timers.append((float(duration), target, int(tr.priority), [src]))
    return timers


def _collect_transitions(
    obc: OBCSubsystem,
    tree: _ModeTree,
    command_codes: dict[str, int],
    goal_table: GoalTable,
    devices: _Devices,
    conditions: _ConditionCompiler,
) -> _Transitions:
    """Sort the transitions by trigger kind and source state.

    Timed transitions go to ``conditions.after_timers``: they share one list
    of clocks with the ``After`` triggers inside conditions.
    """
    assert obc.state_machine is not None
    monitors = obc.fdir.monitors if obc.fdir is not None else ()
    monitor_to_id = {monitor.name: idx for idx, monitor in enumerate(monitors)}
    table = _Transitions(len(tree.names))
    row: tuple[Any, ...]
    for tr in obc.state_machine.transitions:
        sources = tree.sources(tr.source)
        target = tree.target(tr.target)
        trigger = tr.trigger
        if isinstance(trigger, After):
            conditions.after_timers.append(
                (float(trigger.duration), target, int(tr.priority), sources)
            )
            continue
        if isinstance(trigger, Completion):
            conditions.after_timers.extend(_completion_timers(tr, tree))
            continue

        if isinstance(trigger, Telecommand):
            per_state = table.telecommand
            code = command_codes.setdefault(trigger.command, len(command_codes))
            goal = goal_table.register(trigger.goal) if trigger.goal is not None else -1
            masks = (
                devices.sensor_mask(trigger.sensors),
                *devices.actuator_masks(trigger.actuators),
            )
            row = (tr.priority, code, target, goal, *masks)
        elif isinstance(trigger, InFOV):
            per_state = table.fov
            place = CoordinateGoal(trigger.lat, trigger.lon, trigger.alt_km)
            limit_rad = math.radians(trigger.max_off_nadir_deg)
            if trigger.goal is not None:
                goal = goal_table.register(trigger.goal)
            else:
                goal = -1 if trigger.negate else goal_table.register(place)
            row = (tr.priority, _place_ecef(place), limit_rad, trigger.negate, target, goal)
        elif isinstance(trigger, FDIRTriggered):
            per_state = table.fdir
            if trigger.monitor is not None and trigger.monitor not in monitor_to_id:
                raise ValueError(f"FDIRTriggered references unknown monitor {trigger.monitor!r}")
            monitor = -1 if trigger.monitor is None else monitor_to_id[trigger.monitor]
            row = (tr.priority, monitor, target)
        else:
            per_state = table.condition
            row = (tr.priority, *conditions.compile(trigger, sources), target)
        for src in sources:
            per_state[src].append(row)
    return table


def _flatten(
    per_state: list[list[tuple[Any, ...]]], n_columns: int
) -> tuple[np.ndarray, np.ndarray, list[list[Any]]]:
    """Return the start and end row of each state, and the columns.

    The rows of a state go from high to low priority. Equal priorities keep
    the order of the transitions in the state machine. The priority itself is
    not returned.
    """
    ends = np.cumsum([len(rows) for rows in per_state], dtype=np.int64)
    starts = ends - np.asarray([len(rows) for rows in per_state], dtype=np.int64)
    columns: list[list[Any]] = [[] for _ in range(n_columns)]
    for rows in per_state:
        for row in sorted(rows, key=lambda item: -item[0]):
            for column, value in zip(columns, row[1:], strict=True):
                column.append(value)
    return starts, ends, columns


def _rows(rows: Sequence[np.ndarray], width: int, dtype: type) -> np.ndarray:
    """Stack equal-length rows; without rows the width is kept."""
    return np.vstack(rows) if rows else np.zeros((0, width), dtype=dtype)


def _transition_arrays(table: _Transitions, devices: _Devices) -> dict[str, np.ndarray]:
    tc_start, tc_end, (codes, tc_targets, tc_goals, *masks) = _flatten(table.telecommand, 7)
    sensor_mask, rw_mask, mtq_mask, thruster_mask = (
        _rows(rows, len(group), np.int8) for rows, group in zip(masks, devices)
    )
    fov_start, fov_end, (places, limit_rads, negates, fov_targets, fov_goals) = _flatten(
        table.fov, 5
    )
    fdir_start, fdir_end, (monitors, fdir_targets) = _flatten(table.fdir, 2)
    cond_start, cond_end, (op_starts, op_ends, cond_targets) = _flatten(table.condition, 3)
    return {
        "tc_trans_start": tc_start,
        "tc_trans_end": tc_end,
        "tc_trans_code": np.asarray(codes, dtype=np.int64),
        "tc_trans_target": np.asarray(tc_targets, dtype=np.int64),
        "tc_trans_goal": np.asarray(tc_goals, dtype=np.int64),
        "tc_trans_sensor_mask": sensor_mask,
        "tc_trans_rw_mask": rw_mask,
        "tc_trans_mtq_mask": mtq_mask,
        "tc_trans_thruster_mask": thruster_mask,
        "fov_trans_start": fov_start,
        "fov_trans_end": fov_end,
        "fov_ecef": np.asarray(places, dtype=np.float64).reshape(-1, 2, 3),
        "fov_limit_rad": np.asarray(limit_rads, dtype=np.float64),
        "fov_negate": np.asarray(negates, dtype=np.bool_),
        "fov_target": np.asarray(fov_targets, dtype=np.int64),
        "fov_goal": np.asarray(fov_goals, dtype=np.int64),
        "fdir_trans_start": fdir_start,
        "fdir_trans_end": fdir_end,
        "fdir_trans_monitor": np.asarray(monitors, dtype=np.int64),
        "fdir_trans_target": np.asarray(fdir_targets, dtype=np.int64),
        "cond_trans_start": cond_start,
        "cond_trans_end": cond_end,
        "cond_trans_op_start": np.asarray(op_starts, dtype=np.int64),
        "cond_trans_op_end": np.asarray(op_ends, dtype=np.int64),
        "cond_trans_target": np.asarray(cond_targets, dtype=np.int64),
    }


def _condition_arrays(conditions: _ConditionCompiler) -> dict[str, np.ndarray]:
    return {
        "cond_op_kind": np.asarray(conditions.op_kind, dtype=np.int64),
        "cond_op_param": np.asarray(conditions.op_param, dtype=np.float64),
        "cond_op_fov_idx": np.asarray(conditions.op_fov_idx, dtype=np.int64),
        "cond_fov_ecef": np.asarray(conditions.fov_ecef, dtype=np.float64).reshape(-1, 2, 3),
        "cond_fov_limit_rad": np.asarray(conditions.fov_limit_rad, dtype=np.float64),
        "cond_fov_negate": np.asarray(conditions.fov_neg, dtype=np.bool_),
        "cond_sun_boresights": _rows(conditions.sun_boresights, 3, np.float64),
        "cond_sun_cos": np.asarray(conditions.sun_cos, dtype=np.float64),
    }


def _command_timeline(
    obc: OBCSubsystem, command_codes: dict[str, int], goal_table: GoalTable
) -> dict[str, np.ndarray]:
    """Merge the timelines of the OBC and its state machine, sorted by time."""
    assert obc.state_machine is not None
    entries = sorted([*obc.state_machine.timeline, *obc.timeline], key=lambda item: item[0])
    codes = [command_codes.setdefault(entry[1], len(command_codes)) for entry in entries]
    goals = [
        goal_table.register(entry[2]) if len(entry) == 3 and entry[2] is not None else -1
        for entry in entries
    ]
    return {
        "tc_times": np.asarray([*(float(entry[0]) for entry in entries), np.inf]),
        "tc_codes": np.asarray([*codes, -1], dtype=np.int64),
        "tc_goals": np.asarray([*goals, -1], dtype=np.int64),
    }


def _fdir_arrays(fdir: FDIR | None, tree: _ModeTree, ace_timer_base: int) -> dict[str, Any]:
    """Build the monitor table; ACE clocks start at work slot ``ace_timer_base``."""
    monitors = fdir.monitors if fdir is not None else ()
    n_states = len(tree.names)
    n_monitors = len(monitors)
    safe_state = tree.target(fdir.safe_mode) if fdir is not None and monitors else 0
    kinds = np.empty(n_monitors, dtype=np.int64)
    thresholds = np.empty(n_monitors, dtype=np.float64)
    targets = np.empty(n_monitors, dtype=np.int64)
    durations = np.zeros(n_monitors, dtype=np.float64)
    ace_slot = np.full(n_monitors, -1, dtype=np.int64)
    scope = np.ones((n_monitors, n_states if monitors else 0), dtype=np.bool_)
    n_ace_timers = 0
    for i, monitor in enumerate(monitors):
        if isinstance(monitor, AngularRateMonitor):
            kinds[i], thresholds[i] = _FDIR_ANGULAR_RATE, float(monitor.max_rate)
        elif isinstance(monitor, WheelSaturationMonitor):
            kinds[i], thresholds[i] = _FDIR_WHEEL_SAT, float(monitor.max_fraction)
        elif isinstance(monitor, ACEMonitor):
            kinds[i], thresholds[i] = _FDIR_ACE, float(monitor.max_ace)
            durations[i] = float(monitor.duration)
            if monitor.duration > 0.0:
                ace_slot[i] = ace_timer_base + n_ace_timers
                n_ace_timers += 1
            if monitor.modes is not None:
                scope[i] = _states_named(monitor.modes, tree)
        elif isinstance(monitor, CovarianceMonitor):
            kinds[i], thresholds[i] = _FDIR_COV, float(monitor.max_trace)
        else:
            raise TypeError(f"unsupported FDIR monitor: {type(monitor).__name__}")
        targets[i] = (
            tree.target(monitor.target_mode) if monitor.target_mode is not None else safe_state
        )
    return {
        "fdir_enabled": bool(monitors),
        "inhibit_adcs_timeline": fdir is not None and fdir.inhibit_adcs_timeline,
        "fdir_safe_state": safe_state,
        "fdir_monitor_kinds": kinds,
        "fdir_monitor_thresholds": thresholds,
        "fdir_monitor_targets": targets,
        "fdir_monitor_durations": durations,
        "fdir_monitor_ace_slot": ace_slot,
        "fdir_monitor_scope": scope,
    }


def _states_named(names: Sequence[str], tree: _ModeTree) -> list[bool]:
    """Mark states whose full name, own name or top-level mode is in ``names``."""
    marked = [False] * len(tree.names)
    for name in names:
        found = False
        for i, (full, leaf, parent) in enumerate(zip(tree.names, tree.modes, tree.parents)):
            if name == full or name == leaf.name or (parent is not None and name == parent.name):
                marked[i] = True
                found = True
        if not found:
            raise ValueError(f"ACEMonitor.modes contains unknown mode '{name}'")
    return marked


def _timer_arrays(
    timers: list[_Timer], hold_sources: list[list[int]], n_states: int
) -> dict[str, Any]:
    after_mask = np.zeros((len(timers), n_states), dtype=np.bool_)
    for i, (_, _, _, sources) in enumerate(timers):
        after_mask[i, sources] = True
    hold_mask = np.zeros((len(hold_sources), n_states), dtype=np.bool_)
    for i, sources in enumerate(hold_sources):
        hold_mask[i, sources] = True
    return {
        "n_after_timers": len(timers),
        "after_src_mask": after_mask,
        "after_duration": np.asarray([timer[0] for timer in timers], dtype=np.float64),
        "after_target": np.asarray([timer[1] for timer in timers], dtype=np.int64),
        "after_priority": np.asarray([timer[2] for timer in timers], dtype=np.int64),
        "n_hold_timers": len(hold_sources),
        "hold_src_mask": hold_mask,
    }


def prepare_obc(
    obc: OBCSubsystem | None,
    adcs_sm_runtime: ADCSSMRuntime | None = None,
    goal_table: GoalTable | None = None,
    sensors: Sequence[object] = (),
    reaction_wheels: Sequence[object] = (),
    magnetorquers: Sequence[object] = (),
    thrusters: Sequence[object] = (),
) -> OBCRuntime:
    """Flatten OBC state machine, FDIR monitors, swath triggers, and timeline.

    The C++ and Rust versions have the same steps under the same names. Goals
    and command codes are numbered in the order of these steps.
    """
    if obc is None or obc.state_machine is None:
        return _disabled_runtime()

    sm = obc.state_machine
    if goal_table is None:
        goal_table = GoalTable()
    adcs_mode_to_id = (
        {name: idx for idx, name in enumerate(adcs_sm_runtime.mode_names)}
        if adcs_sm_runtime is not None and adcs_sm_runtime.enabled
        else {}
    )
    devices = _Devices(sensors, reaction_wheels, magnetorquers, thrusters)
    tree = _ModeTree(sm.modes)
    initial_state = tree.target(sm.initial)

    duration_timers = _duration_timers(sm, tree)
    bindings = _state_bindings(sm, tree, adcs_mode_to_id, goal_table, devices)
    command_codes: dict[str, int] = {}
    conditions = _ConditionCompiler([])
    transitions = _collect_transitions(
        obc, tree, command_codes, goal_table, devices, conditions
    )
    timeline = _command_timeline(obc, command_codes, goal_table)
    # The index of a timer is the work slot of its clock. Mode.duration timers
    # go last, so a Completion on the same mode wins a tie against that mode's
    # auto_target.
    timers = conditions.after_timers + duration_timers
    n_hold_timers = len(conditions.hold_sources)
    fdir = _fdir_arrays(obc.fdir, tree, OBC_WORK_BASE + n_hold_timers + len(timers))

    return OBCRuntime(
        enabled=True,
        initial_state=initial_state,
        n_states=len(tree.names),
        reference_radius_m=_R_EARTH_M,
        rw_max_momentum=np.asarray(
            [float(getattr(rw, "max_momentum", 0.0)) for rw in reaction_wheels], dtype=np.float64
        ),
        has_ace_cond=conditions.has_ace_cond or _FDIR_ACE in fdir["fdir_monitor_kinds"],
        has_eclipse_cond=conditions.has_eclipse_cond,
        has_sun_cond=conditions.has_sun_cond,
        has_rate_err_cond=conditions.has_rate_err_cond,
        mode_names=tuple(tree.names),
        session_times=np.empty(0, dtype=np.float64),
        **bindings,
        **_transition_arrays(transitions, devices),
        **_condition_arrays(conditions),
        **timeline,
        **fdir,
        **_timer_arrays(timers, conditions.hold_sources, len(tree.names)),
    )


def init_obc_work(runtime: OBCRuntime) -> np.ndarray:
    """Allocate mutable scalar state.

    Layout: ``[state, tc_idx, next_timed_t, fdir_latched, unavailable, est_failed,
    *hold_t, *after_t, *ace_t]``. ``after_t[i]`` is the start time of timed
    transition ``i`` (-1 while its source set is not occupied) and
    ``next_timed_t`` the earliest deadline among the ones that can fire in the
    current state. ``unavailable`` is zero when no decision lacks an input.
    """
    n_ace = int(np.count_nonzero(runtime.fdir_monitor_ace_slot >= 0))
    after_base = OBC_WORK_BASE + runtime.n_hold_timers
    work = np.empty(after_base + runtime.n_after_timers + n_ace, dtype=np.float64)
    work[0] = float(runtime.initial_state)
    work[1] = 0.0
    work[2] = np.inf
    work[3] = 0.0
    work[UNAVAILABLE_SLOT] = 0.0
    work[ESTIMATOR_FAILED_SLOT] = 0.0
    for i in range(OBC_WORK_BASE, work.size):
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
    after_base = OBC_WORK_BASE + obc.n_hold_timers
    next_t = np.inf
    for i in range(obc.n_after_timers):
        if obc.after_target[i] >= 0 and obc.after_src_mask[i, state]:
            deadline = work[after_base + i] + obc.after_duration[i]
            if deadline < next_t:
                next_t = deadline
    work[2] = next_t


@njit(cache=True, nogil=True)
def _apply_entry_masks(
    obc: OBCRuntime,
    target: int,
    command: int,
    enabled: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    """Apply each entry in order, with its command overriding the mode."""
    sensors, wheels, rods, thrusters = enabled
    apply_hw_mask(obc.state_sensor_mask[target], sensors)
    apply_hw_mask(obc.state_rw_mask[target], wheels)
    apply_hw_mask(obc.state_mtq_mask[target], rods)
    apply_hw_mask(obc.state_thruster_mask[target], thrusters)
    if command >= 0:
        apply_hw_mask(obc.tc_trans_sensor_mask[command], sensors)
        apply_hw_mask(obc.tc_trans_rw_mask[command], wheels)
        apply_hw_mask(obc.tc_trans_mtq_mask[command], rods)
        apply_hw_mask(obc.tc_trans_thruster_mask[command], thrusters)


@njit(cache=True, nogil=True, inline="always")
def _enter_state(
    target: int,
    elapsed_s: float,
    obc: OBCRuntime,
    work: np.ndarray,
    goal_override: int,
    enabled: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    command: int = -1,
) -> tuple[int, int, int]:
    # More than one command can match at this poll. Apply switches now,
    # then let the caller synchronize the actuators after the ADCS masks.
    if enabled is not None:
        _apply_entry_masks(obc, target, command, enabled)
    prev = int(work[0])
    work[0] = float(target)
    # Entering a state restarts the HoldFor timers of its transitions. A timer
    # whose transition is active in both the old and the new state (a
    # parent-level HoldFor across a submode switch) keeps running.
    for i in range(obc.n_hold_timers):
        keep = prev != target and obc.hold_src_mask[i, prev] and obc.hold_src_mask[i, target]
        if not keep:
            work[OBC_WORK_BASE + i] = -1.0
    # The clocks of the timed transitions follow the same rule: one starts when
    # its source set is entered and stops when the set is left.
    after_base = OBC_WORK_BASE + obc.n_hold_timers
    for i in range(obc.n_after_timers):
        if obc.after_src_mask[i, target]:
            keep = prev != target and obc.after_src_mask[i, prev]
            if not keep:
                work[after_base + i] = elapsed_s
        else:
            work[after_base + i] = -1.0
    _refresh_next_timed(target, obc, work)
    # Each ACE timer follows its monitor's scope. A latched fault suspends all monitors.
    for i in range(obc.fdir_monitor_ace_slot.size):
        slot = obc.fdir_monitor_ace_slot[i]
        if slot >= 0 and (
            work[3] != 0.0
            or not obc.fdir_monitor_scope[i, prev]
            or not obc.fdir_monitor_scope[i, target]
        ):
            work[slot] = -1.0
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
    after_base = OBC_WORK_BASE + obc.n_hold_timers
    for op_i in range(op_start, op_end):
        kind = obc.cond_op_kind[op_i]
        if kind == _COND_AFTER:
            idx = obc.cond_op_fov_idx[op_i]
            if obc.after_src_mask[idx, state]:
                work[after_base + idx] = elapsed_s
        elif kind == _COND_HOLD_FOR:
            work[OBC_WORK_BASE + obc.cond_op_fov_idx[op_i]] = -1.0


@njit(cache=True, nogil=True)
def unavailable_signal(obc: OBCRuntime, slot: int) -> str:
    """Name the dependencies of the first unresolved monitor or transition."""
    index = abs(slot) - 1
    if slot < 0:
        kind = obc.fdir_monitor_kinds[index]
        if kind == _FDIR_ANGULAR_RATE:
            return "angular_rate"
        if kind == _FDIR_COV:
            return "covariance"
        if kind == _FDIR_WHEEL_SAT:
            return "wheel_momentum"
        return "attitude or orbit reference"
    if index >= obc.cond_trans_target.size:
        return "orbit"
    signal = ""
    for op in range(obc.cond_trans_op_start[index], obc.cond_trans_op_end[index]):
        kind = obc.cond_op_kind[op]
        if kind in (_COND_RATE_ABOVE, _COND_RATE_BELOW):
            needed = "angular_rate"
        elif kind in (_COND_ACE_ABOVE, _COND_ACE_BELOW):
            needed = "attitude or orbit reference"
        elif kind in (_COND_RATE_ERR_ABOVE, _COND_RATE_ERR_BELOW):
            needed = "angular_rate or attitude/orbit reference"
        elif kind in (
            _COND_ALT_ABOVE,
            _COND_ALT_BELOW,
            _COND_IN_FOV,
            _COND_IN_ECLIPSE,
            _COND_GS_ELEV_ABOVE,
        ):
            needed = "orbit"
        elif kind in (_COND_SUN_ANGLE_ABOVE, _COND_SUN_ANGLE_BELOW):
            needed = "attitude or orbit"
        elif kind in (_COND_COV_ABOVE, _COND_COV_BELOW):
            needed = "covariance"
        elif kind in (
            _COND_WHEEL_ABOVE,
            _COND_WHEEL_BELOW,
            _COND_WHEEL_SAT_ABOVE,
            _COND_WHEEL_SAT_BELOW,
        ):
            needed = "wheel_momentum"
        else:
            continue
        if len(signal) and signal != needed:
            return "compound condition input (attitude, angular_rate, orbit, wheel_momentum or covariance)"
        signal = needed
    return signal if len(signal) else "condition input"


@njit(cache=True, nogil=True, inline="always")
def _rate_norm(x: float, y: float, z: float) -> float:
    """Avoid overflow and underflow from squaring the components before comparison."""
    return math.hypot(math.hypot(x, y), z)


@njit(cache=True, nogil=True)
def _visible(sat: np.ndarray, place: np.ndarray, limit: float, in_fov: bool) -> bool:
    """Test the station elevation mask or the local horizon plus off-nadir cone."""
    rel = sat - place[0]
    distance = np.sqrt(rel @ rel)
    radius = np.sqrt(sat @ sat)
    tol = 32.0 * np.finfo(np.float64).eps
    if distance <= tol * radius or radius == 0.0:
        return False
    # atan2 retains angular resolution near zenith and in very narrow cones.
    vertical = rel @ place[1]
    if in_fov and vertical < -tol * distance:
        return False
    axis = sat if in_fov else place[1]
    x = rel[1] * axis[2] - rel[2] * axis[1]
    y = rel[2] * axis[0] - rel[0] * axis[2]
    z = rel[0] * axis[1] - rel[1] * axis[0]
    cross_norm = np.sqrt(x * x + y * y + z * z)
    if in_fov:
        return math.atan2(cross_norm, rel @ sat) <= limit + tol
    return math.atan2(vertical, cross_norm) + tol >= limit


# False < unavailable < true. AND takes the minimum, OR the maximum,
# and NOT changes the sign. A decisive operand can still resolve a condition.
_FALSE = -1
_UNKNOWN = 0
_TRUE = 1


@njit(cache=True, inline="always")
def _condition(holds: bool, available: bool = True) -> int:
    if not available:
        return _UNKNOWN
    return _TRUE if holds else _FALSE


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
    body_rate: float,
    pending: PendingReadings,
) -> tuple[int, bool]:
    stack = np.empty(_CONDITION_STACK_SIZE, dtype=np.int8)
    # Keep the reason for an unknown separate from its three-valued result.
    # A decisive subexpression discards its missing inputs. NOT and HoldFor
    # preserve an unknown, including the reason it is unknown.
    missing = np.empty(_CONDITION_STACK_SIZE, dtype=np.bool_)
    sp = 0
    w_sq = 0.0
    for j in range(layout.BASE_SIZE, y.size):
        w_sq += y[j] * y[j]
    wheel_norm = np.sqrt(w_sq)
    max_sat = 0.0
    has_sat = (
        y.size > layout.BASE_SIZE
        and obc.rw_max_momentum.size == y.size - layout.BASE_SIZE
        and not np.isnan(wheel_norm)
    )
    if has_sat:
        n_rw_check = min(y.size - layout.BASE_SIZE, obc.rw_max_momentum.size)
        for j in range(n_rw_check):
            h_max = obc.rw_max_momentum[j]
            if h_max > 0.0:
                sat = abs(y[layout.BASE_SIZE + j]) / h_max
                if sat > max_sat:
                    max_sat = sat
            else:
                has_sat = False
                break
    r_sat = y[layout.POSITION]
    r_norm = np.sqrt(r_sat[0] * r_sat[0] + r_sat[1] * r_sat[1] + r_sat[2] * r_sat[2])
    alt_m = r_norm - obc.reference_radius_m
    # Reuse the position within this expression only. The initial view avoids
    # a temporary allocation on guards that never need an Earth-fixed frame.
    sat_ecef = r_sat
    sat_ecef_ready = False
    for op_i in range(op_start, op_end):
        kind = obc.cond_op_kind[op_i]
        param = obc.cond_op_param[op_i]
        previous = sp
        if kind == _COND_AND or kind == _COND_OR:
            missing[sp - 2] = (stack[sp - 2] == _UNKNOWN and missing[sp - 2]) or (
                stack[sp - 1] == _UNKNOWN and missing[sp - 1]
            )
        if kind == _COND_AND:
            sp -= 1
            stack[sp - 1] = min(stack[sp - 1], stack[sp])
        elif kind == _COND_OR:
            sp -= 1
            stack[sp - 1] = max(stack[sp - 1], stack[sp])
        elif kind == _COND_NOT:
            stack[sp - 1] = -stack[sp - 1]
        elif kind == _COND_UNAVAILABLE:
            stack[sp - 1] = _condition(stack[sp - 1] == _UNKNOWN)
        elif kind == _COND_RATE_BELOW:
            stack[sp] = _condition(body_rate < param, not np.isnan(body_rate))
            sp += 1
        elif kind == _COND_RATE_ABOVE:
            stack[sp] = _condition(body_rate > param, not np.isnan(body_rate))
            sp += 1
        elif kind == _COND_ACE_BELOW:
            stack[sp] = _condition(ace_rad < param, np.isfinite(ace_rad))
            sp += 1
        elif kind == _COND_ACE_ABOVE:
            stack[sp] = _condition(ace_rad > param, np.isfinite(ace_rad))
            sp += 1
        elif kind == _COND_WHEEL_ABOVE:
            stack[sp] = _condition(
                wheel_norm > param, y.size > layout.BASE_SIZE and not np.isnan(wheel_norm)
            )
            sp += 1
        elif kind == _COND_WHEEL_BELOW:
            stack[sp] = _condition(
                wheel_norm < param, y.size > layout.BASE_SIZE and not np.isnan(wheel_norm)
            )
            sp += 1
        # NaN means unavailable. A positive overflow exceeds every finite threshold.
        elif kind == _COND_COV_ABOVE:
            stack[sp] = _condition(cov_trace > param, not np.isnan(cov_trace))
            sp += 1
        elif kind == _COND_COV_BELOW:
            stack[sp] = _condition(cov_trace < param, not np.isnan(cov_trace))
            sp += 1
        elif kind == _COND_IN_ECLIPSE:
            stack[sp] = _condition(in_eclipse, np.isfinite(r_norm))
            sp += 1
        elif kind == _COND_AFTER:
            # The clock of this transition, started when its source set was entered.
            start_t = work[OBC_WORK_BASE + obc.n_hold_timers + obc.cond_op_fov_idx[op_i]]
            stack[sp] = _condition(
                bool(start_t >= 0.0) and time_reached(elapsed_s, start_t + param)
            )
            sp += 1
        elif kind == _COND_HOLD_FOR:
            slot = OBC_WORK_BASE + obc.cond_op_fov_idx[op_i]
            if stack[sp - 1] == _TRUE:
                if work[slot] < 0.0:
                    work[slot] = elapsed_s
                stack[sp - 1] = _condition(time_reached(elapsed_s, work[slot] + param))
            else:
                work[slot] = -1.0
        elif kind == _COND_MISSION_TIME_AFTER:
            stack[sp] = _condition(time_reached(elapsed_s, param))
            sp += 1
        elif kind == _COND_IN_FOV or kind == _COND_GS_ELEV_ABOVE:
            idx = int(obc.cond_op_fov_idx[op_i])
            if not np.isfinite(r_norm):
                stack[sp] = _UNKNOWN
                missing[sp] = True
                sp += 1
                continue
            if not sat_ecef_ready:
                sat_ecef = ecef_to_gcrf_matrix(epoch_jd, epoch_jd).T @ r_sat
                sat_ecef_ready = True
            visible = _visible(
                sat_ecef, obc.cond_fov_ecef[idx], obc.cond_fov_limit_rad[idx], kind == _COND_IN_FOV
            )
            stack[sp] = _condition(visible != obc.cond_fov_negate[idx])
            sp += 1
        elif kind == _COND_SUN_ANGLE_BELOW or kind == _COND_SUN_ANGLE_ABOVE:
            result = _UNKNOWN
            if not np.isnan(sun_x) and not np.isnan(sun_y) and not np.isnan(sun_z):
                sx = sun_x - r_sat[0]
                sy = sun_y - r_sat[1]
                sz = sun_z - r_sat[2]
                s_norm = np.sqrt(sx * sx + sy * sy + sz * sz)
                if s_norm > 0.0 and np.isfinite(s_norm):
                    u_sun_eci = np.array(
                        [sx / s_norm, sy / s_norm, sz / s_norm], dtype=np.float64
                    )
                    dcm_b_from_i = quaternion_to_dcm(y[layout.QUATERNION])
                    u_sun_body = dcm_b_from_i @ u_sun_eci
                    s_idx = obc.cond_op_fov_idx[op_i]
                    b = obc.cond_sun_boresights[s_idx]
                    cos_ang = (
                        b[0] * u_sun_body[0]
                        + b[1] * u_sun_body[1]
                        + b[2] * u_sun_body[2]
                    )
                    if np.isfinite(cos_ang):
                        if kind == _COND_SUN_ANGLE_BELOW:
                            result = _condition(cos_ang > obc.cond_sun_cos[s_idx])
                        else:
                            result = _condition(cos_ang < obc.cond_sun_cos[s_idx])
            stack[sp] = result
            sp += 1
        elif kind == _COND_ALT_BELOW:
            stack[sp] = _condition(alt_m < param, np.isfinite(alt_m))
            sp += 1
        elif kind == _COND_ALT_ABOVE:
            stack[sp] = _condition(alt_m > param, np.isfinite(alt_m))
            sp += 1
        elif kind == _COND_WHEEL_SAT_BELOW:
            stack[sp] = _condition(max_sat < param, has_sat)
            sp += 1
        elif kind == _COND_WHEEL_SAT_ABOVE:
            stack[sp] = _condition(max_sat > param, has_sat)
            sp += 1
        elif kind == _COND_RATE_ERR_BELOW:
            stack[sp] = _condition(rate_err < param, not np.isnan(rate_err))
            sp += 1
        elif kind == _COND_RATE_ERR_ABOVE:
            stack[sp] = _condition(rate_err > param, not np.isnan(rate_err))
            sp += 1
        elif kind == _COND_EST_FAILED:
            stack[sp] = _condition(work[ESTIMATOR_FAILED_SLOT] != 0.0)
            sp += 1
        elif kind == _COND_EST_VALID:
            stack[sp] = _condition(est_valid)
            sp += 1
        else:
            raise ValueError("unknown OBC condition opcode")
        if sp > previous and stack[previous] == _UNKNOWN:
            if kind in (
                _COND_WHEEL_ABOVE,
                _COND_WHEEL_BELOW,
                _COND_WHEEL_SAT_ABOVE,
                _COND_WHEEL_SAT_BELOW,
            ):
                missing[previous] = not pending.wheels
            elif kind in (_COND_RATE_ABOVE, _COND_RATE_BELOW):
                missing[previous] = not pending.gyro
            elif kind in (_COND_RATE_ERR_ABOVE, _COND_RATE_ERR_BELOW):
                missing[previous] = not pending.rate_error
            else:
                missing[previous] = True
    if sp == 0:
        return _FALSE, False
    return int(stack[0]), stack[0] == _UNKNOWN and missing[0]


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
    body_rate: float,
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
            body_rate,
            _NO_PENDING_READINGS,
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
    body_rate: float = -1.0,
    onboard_y: np.ndarray | None = None,
    pending: PendingReadings = _NO_PENDING_READINGS,
    enabled: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[int, int, int, int, int]:
    """Advance OBC FDIR, telecommands, auto-completion, and orbital swath triggers."""
    if ace_rad < 0.0:
        ace_rad = np.nan
    if cov_trace < 0.0:
        cov_trace = np.nan
    if rate_err < 0.0:
        rate_err = np.nan
    work[UNAVAILABLE_SLOT] = 0.0
    state = int(work[0])
    cmd_mode = -1
    cmd_goal = -1
    entered_state = -1
    fired_tc_idx = -1

    live = obc.session_times
    if live.size and time_reached(elapsed_s, live[0]):
        _pause_session(y, elapsed_s, state, live)

    # The interactive observer sees the plant. Only the selected onboard
    # signals may drive the monitors and transitions below.
    if onboard_y is not None:
        y = onboard_y
    if body_rate < 0.0:
        # Only standalone callers omit the speed. NaN means unavailable.
        rates = y[layout.RATES]
        body_rate = _rate_norm(rates[0], rates[1], rates[2])

    # 1. Fast FDIR check.
    if obc.fdir_enabled and work[3] == 0.0:
        for i in range(obc.fdir_monitor_kinds.size):
            mkind = obc.fdir_monitor_kinds[i]
            limit = obc.fdir_monitor_thresholds[i]
            tripped = False
            missing = False
            if mkind == _FDIR_ANGULAR_RATE:
                missing = np.isnan(body_rate) and not pending.gyro
                tripped = body_rate > limit
            elif mkind == _FDIR_WHEEL_SAT:
                missing = (
                    y.size <= layout.BASE_SIZE
                    or obc.rw_max_momentum.size != y.size - layout.BASE_SIZE
                )
                if y.size > layout.BASE_SIZE and obc.rw_max_momentum.size > 0:
                    n_rw_check = min(y.size - layout.BASE_SIZE, obc.rw_max_momentum.size)
                    for j in range(n_rw_check):
                        h_max = obc.rw_max_momentum[j]
                        if h_max <= 0.0 or (
                            np.isnan(y[layout.BASE_SIZE + j]) and not pending.wheels
                        ):
                            missing = True
                        elif abs(y[layout.BASE_SIZE + j]) / h_max > limit:
                            tripped = True
                            break
            elif mkind == _FDIR_ACE:
                ace_slot = obc.fdir_monitor_ace_slot[i]
                if not obc.fdir_monitor_scope[i, state]:
                    if ace_slot >= 0:
                        work[ace_slot] = -1.0
                else:
                    missing = not np.isfinite(ace_rad)
                    above = not missing and ace_rad > limit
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
                missing = np.isnan(cov_trace)
                tripped = cov_trace > limit
            if missing and not tripped and work[UNAVAILABLE_SLOT] == 0.0:
                work[UNAVAILABLE_SLOT] = -(i + 1)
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
                st, cm, cg = _enter_state(fdir_target, elapsed_s, obc, work, -1, enabled)
                _eval_entry_conditions(
                    st,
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
                    body_rate,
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
                    state, cm, cg = _enter_state(target, elapsed_s, obc, work, override, enabled, k)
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
            after_base = OBC_WORK_BASE + obc.n_hold_timers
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
                state, cm, cg = _enter_state(auto_target, elapsed_s, obc, work, -1, enabled)
                # The transition that fired starts again even when its target
                # lies inside its own source set.
                if obc.after_src_mask[best, state]:
                    work[after_base + best] = elapsed_s
                    _refresh_next_timed(state, obc, work)
                entered_state = state
                cmd_mode, cmd_goal = _merge_adcs_command(cmd_mode, cmd_goal, cm, cg)

    # 3. A newly entered mode cannot exit on a visibility condition until
    # the next poll. Still run step 4 to seed its HoldFor clocks at entry.
    fov_start = obc.fov_trans_start[state]
    fov_end = obc.fov_trans_end[state] if entered_state < 0 else fov_start
    if fov_start < fov_end and not np.all(np.isfinite(y[layout.POSITION])):
        if work[UNAVAILABLE_SLOT] == 0.0:
            work[UNAVAILABLE_SLOT] = obc.cond_trans_target.size + fov_start + 1
    elif fov_start < fov_end:
        sat_ecef = ecef_to_gcrf_matrix(epoch_jd, epoch_jd).T @ y[layout.POSITION]
        for k in range(fov_start, fov_end):
            in_cone = _visible(sat_ecef, obc.fov_ecef[k], obc.fov_limit_rad[k], True)
            triggered = (not in_cone) if obc.fov_negate[k] else in_cone
            if triggered:
                fov_target = obc.fov_target[k]
                if fov_target != state:
                    work[3] = 0.0
                state, cm, cg = _enter_state(
                    fov_target, elapsed_s, obc, work, obc.fov_goal[k], enabled
                )
                entered_state = state
                cmd_mode, cmd_goal = _merge_adcs_command(cmd_mode, cmd_goal, cm, cg)
                _eval_entry_conditions(
                    state,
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
                    body_rate,
                )
                return state, cmd_mode, cmd_goal, entered_state, fired_tc_idx

    # 4. General boolean/threshold condition transitions. These are evaluated
    # even on the tick a state was entered so a HoldFor timer starts at entry;
    # the transition itself only fires when the state was not entered this tick.
    # A state entered here gets the same entry-tick evaluation.
    c_start = obc.cond_trans_start[state]
    c_end = obc.cond_trans_end[state]
    for k in range(c_start, c_end):
        decision, missing = _eval_cond_rpn(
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
            body_rate,
            pending,
        )
        if missing and entered_state < 0 and work[UNAVAILABLE_SLOT] == 0.0:
            work[UNAVAILABLE_SLOT] = k + 1
        if decision == _TRUE and entered_state < 0:
            c_target = obc.cond_trans_target[k]
            if c_target != state:
                work[3] = 0.0
            state, cm, cg = _enter_state(c_target, elapsed_s, obc, work, -1, enabled)
            _restart_fired_timers(
                obc.cond_trans_op_start[k],
                obc.cond_trans_op_end[k],
                state,
                elapsed_s,
                obc,
                work,
            )
            entered_state = state
            cmd_mode, cmd_goal = _merge_adcs_command(cmd_mode, cmd_goal, cm, cg)
            _eval_entry_conditions(
                state,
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
                body_rate,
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
