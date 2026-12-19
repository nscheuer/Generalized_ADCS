"""Plan simultaneous, full-thrust pulses for a fixed group before simulation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine, Thruster
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators.thruster import (
    thruster_direction_with_misalignment,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import Goal

Vector = tuple[float, float, float]


@dataclass(frozen=True)
class Pulse:
    """Decision for one interval. The residual includes any incoming retry."""

    requested_s: float
    carried_in_s: float
    fired_s: float
    carried_out_s: float
    residual_Nms: Vector
    discarded_Nms: Vector


@dataclass(frozen=True)
class PulsePlan:
    """A standalone ADCS schedule and the predicted, body-frame impulse shortfalls."""

    pulses: tuple[Pulse, ...]
    state_machine: ADCSStateMachine


def _seconds(value: float) -> Fraction:
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or value < 0:
        raise ValueError("pulse times must be finite and nonnegative")
    return Fraction(str(value))


def plan_thruster_pulses(
    thrusters: Sequence[Thruster],
    requested_s: Sequence[float],
    *,
    minimum_on_time_s: Sequence[float],
    interval_s: float,
    adcs_period_s: float,
    center_of_mass: Vector = (0.0, 0.0, 0.0),
    retry_once: bool = False,
    allow_side_force: bool = False,
) -> PulsePlan:
    """Schedule one group over consecutive intervals in a single operating mode.

    All jets in the subsystem fire together. Use the same hardware, centre of
    mass and ADCS update period in simulate(). Each request is a duration for
    the whole group. A missed pulse can be added to the very next request once.
    A combined request that remains too small or exceeds the interval is
    discarded in full. There is no carry out of the plan. Durations are
    interpreted as decimal seconds. Firing edges must land on ADCS ticks.
    """
    if type(retry_once) is not bool or type(allow_side_force) is not bool:
        raise ValueError("retry_once and allow_side_force must be booleans")
    interval, period = _seconds(interval_s), _seconds(adcs_period_s)
    if not period or not interval or interval % period:
        raise ValueError("interval_s must be a positive multiple of a positive adcs_period_s")
    if len(requested_s) * interval / period >= 2**49:
        raise ValueError("too many ADCS ticks to distinguish adjacent firing times")
    if len(thrusters) == 0 or len(minimum_on_time_s) != len(thrusters):
        raise ValueError("provide one minimum on-time per thruster in a nonempty group")
    minimum = max(_seconds(t) for t in minimum_on_time_s)
    if len(requested_s) == 0:
        raise ValueError("provide at least one pulse request")
    origin = np.asarray(center_of_mass, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("center_of_mass must be a finite three-vector")
    force = np.zeros(3)
    torque = np.zeros(3)
    total = 0.0
    for jet in thrusters:
        magnitude = jet.thrust + jet.bias
        if not jet.enabled or jet.noise or magnitude <= 0:
            raise ValueError("use enabled, deterministic jets with positive effective thrust")
        if np.shape(jet.position) != (3,) or np.shape(jet.misalignment) != (3,):
            raise ValueError("thruster position and misalignment must be three-vectors")
        arm = np.asarray(jet.position, dtype=float) - origin
        axis = thruster_direction_with_misalignment(jet.orientation, jet.misalignment)
        if axis.shape != (3,):
            raise ValueError("thruster orientation must be a three-vector")
        force += magnitude * axis
        torque += np.cross(arm, magnitude * axis)
        total += magnitude
    if not math.isfinite(total) or not np.isfinite([force, torque]).all():
        raise ValueError("thruster forces and moments must be finite")
    if not allow_side_force and math.hypot(*force) > 32 * np.finfo(float).eps * total:
        raise ValueError("unbalanced group requires allow_side_force=True")

    def impulse(duration: Fraction) -> Vector:
        x, y, z = torque * float(duration)
        if not np.isfinite([x, y, z]).all():
            raise ValueError("angular impulse must be finite")
        return float(x), float(y), float(z)

    pulses: list[Pulse] = []
    timeline: list[tuple[float, str | Goal]] = []
    initial = active = "coast"
    carry = Fraction(0)
    for i, value in enumerate(requested_s):
        request = _seconds(value)
        if request > interval:
            raise ValueError("each requested duration must fit inside one interval")
        due = request + carry
        fired = due if minimum <= due <= interval else Fraction(0)
        if fired % period:
            raise ValueError("firing cutoff must land on an ADCS tick")
        missed = due - fired
        retry = retry_once and not carry and 0 < missed < minimum and i + 1 < len(requested_s)
        pending = missed if retry else Fraction(0)
        pulses.append(
            Pulse(
                float(request),
                float(carry),
                float(fired),
                float(pending),
                impulse(missed),
                impulse(missed - pending),
            )
        )
        carry = pending
        start = i * interval
        mode = "burn" if fired else "coast"
        if i == 0:
            initial = mode
        elif active != mode:
            timeline.append((float(start), mode))
        active = mode
        if 0 < fired < interval:
            timeline.append((float(start + fired), "coast"))
            active = "coast"
    if active == "burn":
        timeline.append((float(len(requested_s) * interval), "coast"))
    machine = ADCSStateMachine(
        initial=initial,
        modes=[
            ADCSMode("burn", actuators={("thruster", i): True for i in range(len(thrusters))}),
            ADCSMode("coast", actuators={("thruster", i): False for i in range(len(thrusters))}),
        ],
        timeline=timeline,
    )
    return PulsePlan(tuple(pulses), machine)
