"""Absolute-time goal schedule compiled to an ADCS state machine.

``GoalList`` holds pointing goals keyed by the time they become active and
turns them into an ``ADCSStateMachine`` timeline that every backend already
runs natively. This module only converts times; each backend subclasses
:class:`GoalList` in ``hardware/ADCS_subsystem/goal_list.py`` and supplies its
own ``ADCSMode``, ``ADCSStateMachine`` and ``NoGoal`` classes and its own
``tt_jd_to_utc_jd`` time-scale conversion.

Time keys
---------
``time_units`` sets how plain numbers are read:

- ``"seconds"`` (default): seconds after ``start_julian_date`` when one is
  given, otherwise seconds after the start of the run.
- ``"julian_date"``: absolute UTC Julian date, the scale of
  ``OrbitalState.julian_date``.
- ``"centuries"``: Julian centuries since J2000 on the TT scale (the 0.2.2
  unit, as 0.2.2's ``OrbitalState.J2000``), ``jd_tt = 2451545.0 + 36525 T``.
  It is converted to UTC with the backend's leap-second table
  (TT - UTC = 32.184 s + TAI - UTC, 69.184 s since 2017), so it is only
  defined from 1972 on.

A ``datetime`` key is always absolute. A naive ``datetime`` is read as UTC.
Apart from the TT to UTC step above, all conversions use uniform 86400 s days,
the same convention the simulation loop uses for
``epoch = jd0 + elapsed / 86400``.

The active goal at time ``t`` is the goal with the latest activation time
``t_i <= t``. Before the first activation time the first goal is active, and
an empty list means no goal.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import math
from typing import Any, ClassVar, Literal

__all__ = ["GoalList"]

TimeUnits = Literal["seconds", "julian_date", "centuries"]

_TIME_UNITS = ("seconds", "julian_date", "centuries")
_J2000_JD = 2451545.0
_SECONDS_PER_DAY = 86400.0
_DAYS_PER_CENTURY = 36525.0
_J2000_DATETIME = datetime(2000, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
# add_goal replaces an entry closer than 1e-12 Julian centuries (0.2.2 rule).
_REPLACE_TOLERANCE_S = 1e-12 * _DAYS_PER_CENTURY * _SECONDS_PER_DAY
# Elapsed times built from absolute epochs are rounded to this step. A Julian
# date near 2.46e6 resolves only about 40 microseconds.
_EPOCH_ROUNDING_DECIMALS = 3


def _normalize_units(time_units: object) -> TimeUnits:
    units = str(time_units).strip().lower()
    if units not in _TIME_UNITS:
        raise ValueError("time_units must be one of: 'seconds', 'julian_date', 'centuries'")
    return units  # type: ignore[return-value]


def _datetime_to_j2000_seconds(value: datetime) -> float:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return (value - _J2000_DATETIME).total_seconds()


def _jd_to_j2000_seconds(jd: float) -> float:
    return (jd - _J2000_JD) * _SECONDS_PER_DAY


class GoalList:
    """Piecewise-constant goal schedule over mission time.

    :param goal_timeline: Mapping (or sequence of pairs) from activation time
        to ``Goal``. Keys are read with ``time_units``; ``datetime`` keys are
        absolute UTC epochs.
    :param time_units: ``"seconds"``, ``"julian_date"`` or ``"centuries"``.
    :param start_julian_date: Optional UTC Julian date that ``"seconds"`` keys
        count from. Without it, ``"seconds"`` keys count from the run start
        and absolute keys are not allowed.
    :raises TypeError: if a key is not a number or ``datetime``.
    :raises ValueError: for a ``None`` goal, a non-finite key, an unknown
        unit, mixed relative and absolute keys, or two keys at the same time.
    """

    _ADCSMode: ClassVar[Any] = None
    _ADCSStateMachine: ClassVar[Any] = None
    _NoGoal: ClassVar[Any] = None
    # Backend TT -> UTC Julian date conversion, wrapped in staticmethod.
    _tt_jd_to_utc_jd: ClassVar[Any] = None

    def __init__(
        self,
        goal_timeline: Mapping[Any, Any] | Sequence[tuple[Any, Any]] | None = None,
        *,
        time_units: TimeUnits = "seconds",
        start_julian_date: float | None = None,
    ) -> None:
        self.time_units: TimeUnits = _normalize_units(time_units)
        if start_julian_date is not None:
            start_julian_date = float(start_julian_date)
            if not math.isfinite(start_julian_date):
                raise ValueError("start_julian_date must be finite")
        self.start_julian_date: float | None = start_julian_date
        # Relative lists count seconds from the run start; absolute lists count
        # seconds from J2000 (2000-01-01 12:00 UTC).
        self.relative: bool = self.time_units == "seconds" and start_julian_date is None
        self.times: list[float] = []
        self.goals: list[Any] = []

        if not goal_timeline:
            return
        items = list(goal_timeline.items() if isinstance(goal_timeline, Mapping) else goal_timeline)
        converted = []
        for key, goal in items:
            if goal is None:
                raise ValueError(f"Goal timeline contains None goal at time {key!r}.")
            converted.append((self._to_storage(key, None), goal))
        converted.sort(key=lambda item: item[0])
        self.times = [t for t, _ in converted]
        self.goals = [g for _, g in converted]
        self._assert_strictly_increasing(self.times)

    # ---------------- Public API ----------------

    def __len__(self) -> int:
        return len(self.goals)

    def add_goal(self, time: Any, goal: Any, *, time_units: TimeUnits | None = None) -> None:
        """Insert ``goal`` at ``time``, replacing an entry closer than 1e-12 centuries."""
        if goal is None:
            raise ValueError("goal must not be None")
        t = self._to_storage(time, time_units)
        idx = bisect.bisect_left(self.times, t)
        for j in (idx - 1, idx):
            if 0 <= j < len(self.times) and abs(self.times[j] - t) < _REPLACE_TOLERANCE_S:
                self.goals[j] = goal
                return
        self.times.insert(idx, t)
        self.goals.insert(idx, goal)

    def get_active_goal(self, t: Any, *, time_units: TimeUnits | None = None) -> Any:
        """Return the goal with the latest activation time ``<= t``.

        Before the first activation time the first goal is returned; an empty
        list returns the backend's ``NoGoal``.
        """
        if not self.goals:
            return self._backend("_NoGoal")()
        idx = bisect.bisect_right(self.times, self._to_storage(t, time_units)) - 1
        return self.goals[max(idx, 0)]

    def timeline(self, start_julian_date: float | None = None) -> list[tuple[float, Any]]:
        """Return ``[(elapsed_s, goal), ...]`` measured from the run start.

        The first entry is at ``0.0`` and holds the goal active at the start
        (the latest goal at or before it, else the first goal). Later entries
        are strictly after the start. The list can be appended to an existing
        ``ADCSStateMachine`` timeline.

        :param start_julian_date: UTC Julian date of the run start, normally
            ``state.orbit.julian_date``. Required for absolute schedules; it
            defaults to the constructor's ``start_julian_date``.
        """
        if not self.goals:
            return []
        offset = 0.0
        if not self.relative:
            jd0 = self.start_julian_date if start_julian_date is None else float(start_julian_date)
            if jd0 is None or not math.isfinite(jd0):
                raise ValueError(
                    "an absolute goal schedule needs the run start epoch: pass "
                    "start_julian_date=state.orbit.julian_date"
                )
            offset = _jd_to_j2000_seconds(jd0)
        elapsed = [t - offset for t in self.times]
        if not self.relative:
            elapsed = [round(e, _EPOCH_ROUNDING_DECIMALS) + 0.0 for e in elapsed]
        # The goal active at the start: the latest one at or before it, else
        # the first goal (0.2.2 returns goals[0] before the first time), whose
        # own later entry would then only repeat it.
        n_due = sum(1 for e in elapsed if e <= 0.0)
        first_later = max(n_due, 1)
        out: list[tuple[float, Any]] = [(0.0, self.goals[first_later - 1])]
        out.extend(zip(elapsed[first_later:], self.goals[first_later:]))
        return out

    def adcs_state_machine(
        self,
        controller: Any = None,
        start_julian_date: float | None = None,
        *,
        mode_name: str = "goal_list",
        sensors: Mapping[object, bool] | None = None,
        actuators: Mapping[object, bool] | None = None,
    ) -> Any:
        """Build an ``ADCSStateMachine`` that runs this schedule.

        The machine has one ``ADCSMode`` whose default goal is the goal active
        at the start, and a Goal-only timeline with the later switches.

        :param controller: Controller for the mode (backend default if ``None``).
        :param start_julian_date: Run start epoch; see :meth:`timeline`.
        :param mode_name: Name of the single mode.
        :param sensors: Optional sensor enable mask for the mode.
        :param actuators: Optional actuator enable mask for the mode.
        """
        mode_cls = self._backend("_ADCSMode")
        sm_cls = self._backend("_ADCSStateMachine")
        entries = self.timeline(start_julian_date)
        first = entries[0][1] if entries else self._backend("_NoGoal")()
        kwargs: dict[str, Any] = {"name": mode_name, "goal": first}
        if controller is not None:
            kwargs["controller"] = controller
        if sensors is not None:
            kwargs["sensors"] = dict(sensors)
        if actuators is not None:
            kwargs["actuators"] = dict(actuators)
        mode = mode_cls(**kwargs)
        return sm_cls(initial=mode_name, modes=[mode], timeline=list(entries[1:]))

    # ---------------- Internals ----------------

    def _backend(self, name: str) -> Any:
        value = getattr(type(self), name)
        if value is None:
            raise TypeError(
                "use a backend GoalList (for example "
                "GenADCS.backends.python.hardware.GoalList)"
            )
        return value

    def _to_storage(self, key: Any, time_units: TimeUnits | None) -> float:
        """Convert a key to seconds after the run start (relative) or J2000 (absolute)."""
        units = self.time_units if time_units is None else _normalize_units(time_units)
        if isinstance(key, datetime):
            if self.relative:
                raise ValueError(self._mix_message(key))
            return _datetime_to_j2000_seconds(key)
        try:
            value = float(key)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"Goal timeline time key {key!r} is not a float-like value.") from exc
        if not math.isfinite(value):
            raise ValueError(f"Goal timeline time key {key!r} must be finite.")
        if units == "seconds":
            if self.relative:
                return value
            if self.start_julian_date is None:
                raise ValueError(
                    "start_julian_date must be provided to use time_units='seconds' "
                    "in an absolute goal schedule."
                )
            return _jd_to_j2000_seconds(self.start_julian_date) + value
        if self.relative:
            raise ValueError(self._mix_message(key))
        if units == "julian_date":
            return _jd_to_j2000_seconds(value)
        return self._tt_centuries_to_j2000_seconds(value)

    def _tt_centuries_to_j2000_seconds(self, centuries: float) -> float:
        """Convert J2000 centuries on TT (0.2.2's unit) to UTC seconds after J2000."""
        tt_jd = _J2000_JD + _DAYS_PER_CENTURY * centuries
        utc_jd = float(self._backend("_tt_jd_to_utc_jd")(tt_jd))
        # TT - UTC is 32.184 s plus whole leap seconds; rounding to 1 ms drops
        # the ~40 us round-off of a Julian date double.
        tt_minus_utc = round((tt_jd - utc_jd) * _SECONDS_PER_DAY, 3)
        return centuries * _DAYS_PER_CENTURY * _SECONDS_PER_DAY - tt_minus_utc

    @staticmethod
    def _mix_message(key: Any) -> str:
        return (
            f"absolute time {key!r} in a goal schedule of seconds after the run start; "
            "give start_julian_date or use absolute time_units"
        )

    @staticmethod
    def _assert_strictly_increasing(times: list[float]) -> None:
        for i in range(1, len(times)):
            if not times[i] > times[i - 1]:
                raise ValueError(
                    "Goal activation times must be strictly increasing after conversion "
                    f"(found times[{i - 1}]={times[i - 1]!r}, times[{i}]={times[i]!r})."
                )
