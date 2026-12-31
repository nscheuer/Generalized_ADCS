"""Interactive OBC inputs for a single continuous simulation."""

from __future__ import annotations

import heapq
import math
import threading
import weakref
from dataclasses import dataclass
from queue import SimpleQueue

import numpy as np

from .backend_names import normalize_backend


@dataclass(frozen=True, slots=True, eq=False)
class Telemetry:
    """Truth just before the OBC tick. SI units, inertial orbit, scalar-first attitude."""

    time_s: float
    obc_mode: str
    attitude: np.ndarray
    rate: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    wheel_momenta: np.ndarray

    def __eq__(self, other: object) -> bool:
        # See AttitudeState: array fields need np.array_equal for a bool result.
        if not isinstance(other, Telemetry):
            return NotImplemented
        return (
            self.time_s == other.time_s
            and self.obc_mode == other.obc_mode
            and all(
                np.array_equal(np.asarray(getattr(self, name)), np.asarray(getattr(other, name)))
                for name in ("attitude", "rate", "position", "velocity", "wheel_momenta")
            )
        )

    __hash__ = None  # type: ignore[assignment]


# One worker owns one solver invocation. The compiled loop returns here only
# at requested OBC boundaries and to acknowledge commands. No global runtime
# cache, shared mission mutation, or reconstruction of solver/estimator state.
_worker = threading.local()


def _active_session():
    return getattr(_worker, "session", None)


class _Cancelled(Exception):
    pass


def _claim_session(member=0):
    """Attach only to the selected member, once, during solver preparation."""
    session = _active_session()
    if session is None or member != session.member or session.claimed:
        return None
    session.claimed = True
    return session


def _reached(now, deadline):
    from GenADCS.backends.python.helpers.math.time._time_grid import GRID_RTOL

    return now >= deadline or deadline - now <= GRID_RTOL * abs(now)


class _Exchange:
    """Two-way handoff between the user thread and the solver's OBC."""

    def __init__(self):
        self.member = 0
        self.claimed = False
        self.pending = []
        self.requests = SimpleQueue()
        self.responses = SimpleQueue()
        self.log = []
        self.deadline = math.inf
        self.arrivals = []
        self.started = False

    def run(self, arguments):
        _worker.session = self
        try:
            from GenADCS.backends.python import simulate, simulate_constellation

            run = simulate_constellation if "satellites" in arguments else simulate
            result = run(**arguments)
            if not self.started:
                raise RuntimeError("the solver did not reach the interactive OBC")
            if self.log:
                self._record(result)
            self.responses.put(result)
        except BaseException as exc:
            # Never leave the caller waiting when validation or integration fails.
            self.responses.put(exc)
        finally:
            del _worker.session

    def _record(self, result):
        # Save the merged arrivals in the ordinary replay timeline as well as
        # the separate event log. Older readers then replay every command.
        config = result.configuration
        config["live_commands"] = self.log
        satellite = result.satellites[self.recipient].satellite_config
        if not satellite or not satellite.get("obc"):
            config["rerunnable"] = False
            config["reason"] = "the interactive OBC could not be recorded"
            return
        # Broadcasting a satellite shares its original block by design. Once
        # one member receives commands its replay needs a separate timeline.
        if config["constellation"]:
            config["one_satellite"] = False
        entry = satellite["obc"]
        obc = dict(entry["config"])
        satellite["obc"] = dict(entry, config=obc)
        original = obc.get("timeline") or []
        config["pre_run_command_count"] = len(original)
        obc["timeline"] = original + [
            {"tuple": [event["time_s"], event["command"]]} for event in self.log
        ]

    @property
    def recipient(self):
        return f"sat_{self.member:03d}"

    def _pause(self, time_s, state, mode):
        # The initial tick also installs any commands submitted before start.
        if not self.started:
            self.started = True
            request = self.requests.get()
            if request is None:
                raise _Cancelled()
            self.deadline, self.arrivals = request
        if _reached(time_s, self.deadline):
            self.responses.put((float(time_s), np.array(state, dtype=float, copy=True), mode))
            request = self.requests.get()
            if request is None:
                raise _Cancelled()
            self.deadline, extra = request
            self.arrivals.extend(extra)
        batch, self.arrivals = self.arrivals, []
        return self.deadline, batch

    def _handled(self, sequence, time_s, matched):
        self.log[sequence].update(handled_s=float(time_s), status="applied" if matched else "ignored")

    def _python_pause(self, time_s, state, mode, times):
        times[0], batch = self._pause(time_s, state, mode)
        for when, code, sequence in batch:
            heapq.heappush(self.pending, (when, sequence, code))
        times[1] = self.pending[0][0] if self.pending else math.inf

    def _python_pop(self, times):
        _, sequence, code = heapq.heappop(self.pending)
        times[1] = self.pending[0][0] if self.pending else math.inf
        return code, sequence


class SimulationSession:
    """Pause one run immediately before selected OBC ticks.

    Accepts the same inputs as simulate(). Use as a context manager so that
    exiting early also releases a paused solver. The caller owns the session
    and must leave the original inputs unchanged until it is closed.
    """

    def __init__(
        self,
        satellite,
        environment,
        dynamics,
        state,
        solver,
        backend="Python",
        resultsformat=None,
        seed=0,
        model_satellite=None,
        estimator_models=None,
        *,
        onboard_inputs=None,
    ):
        obc = getattr(satellite, "obc", None)
        if obc is None or obc.state_machine is None:
            raise ValueError("a session requires an OBC state machine")
        machine = obc.state_machine
        self._modes = []
        for mode in machine.modes:
            if mode.submodes:
                self._modes.extend(f"{mode.name}.{sub.name}" for sub in mode.submodes)
            else:
                self._modes.append(mode.name)
        # All three preparers assign codes to distinct telecommand triggers
        # in declaration order before processing the two input timelines.
        self._codes = {}
        for tr in machine.transitions:
            if hasattr(tr.trigger, "command"):
                command = tr.trigger.command
                self._codes.setdefault(command, len(self._codes))
        active = getattr(solver, "coupled", None) or solver
        self._tf = float(active.tf)
        self._obc = obc
        dt = active.propagator.dt if hasattr(active, "propagator") else active.orbital.dt
        interval = float(dt) * obc.N
        if not math.isfinite(interval) or interval <= 0 or not math.isfinite(self._tf) or self._tf < 0:
            raise ValueError("a session requires a positive OBC period and a finite duration")
        ticks = math.floor(self._tf / interval)
        if _reached(self._tf, (ticks + 1) * interval):
            ticks += 1
        self._last_tick = ticks * interval
        self._args = {
            "satellite": satellite,
            "environment": environment,
            "dynamics": dynamics,
            "state": state,
            "solver": solver,
            "backend": normalize_backend(backend),
            "resultsformat": resultsformat,
            "seed": seed,
            "model_satellite": model_satellite,
            "estimator_models": estimator_models,
            "onboard_inputs": onboard_inputs,
        }
        self._exchange = _Exchange()
        self._thread = None
        self._closed = False
        self._owner = threading.get_ident()
        # An abandoned, paused session must not retain a waiting solver.
        self._cancel = weakref.finalize(self, self._exchange.requests.put, None)
        self._busy = False
        self._batch = []
        self._telemetry = None
        self._timestamps = []
        self._send_now = 0.0

    @classmethod
    def for_constellation(
        cls,
        satellites,
        environment,
        dynamics,
        states,
        solver,
        *,
        recipient: str,
        backend="Python",
        resultsformat=None,
        seed=0,
        model_satellites=None,
        onboard_inputs=None,
    ):
        """Inspect and command one member of a coupled RK4 constellation."""
        active = getattr(solver, "coupled", None) or solver
        if type(getattr(active, "propagator", None)).__name__ != "CoupledRK4Propagator":
            raise ValueError("interactive constellations require coupled RK4")
        states = list(states)
        index = next((i for i in range(len(states)) if f"sat_{i:03d}" == recipient), None)
        if index is None:
            raise ValueError(f"unknown constellation recipient {recipient!r}")
        if isinstance(satellites, (tuple, list)):
            if len(satellites) != len(states):
                raise ValueError("satellites and states must have the same length")
            satellite = satellites[index]
        else:
            satellite = satellites
        session = cls(
            satellite, environment, dynamics, states[index], solver, backend, resultsformat, seed
        )
        session._exchange.member = index
        session._args = {
            "satellites": satellites,
            "environment": environment,
            "dynamics": dynamics,
            "states": states,
            "solver": solver,
            "backend": normalize_backend(backend),
            "resultsformat": resultsformat,
            "seed": seed,
            "model_satellites": model_satellites,
            "onboard_inputs": onboard_inputs,
        }
        return session

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *exc):
        self.close()

    def _check_open(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("use the simulation session from its creating thread")
        if self._closed or self._busy:
            raise RuntimeError("simulation session is closed or already advancing")

    @property
    def telemetry(self) -> Telemetry:
        """The most recent pause, with copies independent of the solver."""
        if self._telemetry is None:
            raise RuntimeError("call advance_to() before inspecting telemetry")
        return self._telemetry

    def _validate_time(self, value):
        t = float(value)
        now = self.telemetry.time_s if self._telemetry else 0.0
        if not math.isfinite(t) or t < 0 or not _reached(t, now) or not _reached(self._tf, t):
            raise ValueError("time must be finite, at or after the current tick and within the run")
        return max(now, t)

    def send_command(self, command: str, *, time_s: float | None = None) -> int:
        """Queue a declared command at the current pause or a future simulation time."""
        self._check_open()
        if isinstance(command, str):
            # str(Enum.member) may print its qualified name, not its value.
            command = str.__str__(command)
        if not isinstance(command, str) or command not in self._codes:
            raise ValueError(f"unknown telecommand {command!r}")
        now = self.telemetry.time_s if self._telemetry else 0.0
        when = now if time_s is None else self._validate_time(time_s)
        # The clock can be just below a decimal deadline (3 * 0.3 vs
        # 0.9). Preserve preloaded and earlier submissions at the same tick
        # by recording the latest due timestamp for a command sent now.
        if _reached(now, when):
            when = max(when, self._send_now)
            self._send_now = when
        else:
            heapq.heappush(self._timestamps, when)
        seq = len(self._exchange.log)
        self._exchange.log.append(dict(satellite=self._exchange.recipient, sequence=seq, command=command,
                                       submitted_s=now, time_s=when, handled_s=None, status="pending"))
        self._batch.append((when, self._codes[command], seq))
        return seq

    def _advance(self, deadline):
        self._check_open()
        self._busy = True
        try:
            self._exchange.requests.put((deadline, self._batch))
            self._batch = []
            if self._thread is None:
                for schedule in (self._obc.state_machine.timeline, self._obc.timeline):
                    self._timestamps.extend(item[0] for item in schedule)
                heapq.heapify(self._timestamps)
                self._thread = threading.Thread(
                    target=self._exchange.run, args=(self._args,), name="GenADCS session", daemon=True
                )
                self._thread.start()
            reply = self._exchange.responses.get()
            if not isinstance(reply, tuple):
                self._closed = True
                self._cancel.detach()
                self._thread.join()
                if isinstance(reply, BaseException):
                    raise reply
            return reply
        except BaseException:
            # A KeyboardInterrupt can arrive while waiting for a boundary.
            # Do not allow a stale response to satisfy a later request.
            self._closed = True
            self._cancel()
            raise
        finally:
            self._busy = False

    def advance_to(self, time_s: float) -> Telemetry:
        """Pause before the first unprocessed OBC tick at or after time_s."""
        self._check_open()
        target = self._validate_time(time_s)
        if not _reached(self._last_tick, target):
            raise ValueError("there is no OBC tick before the end of the run at this time")
        if self._telemetry and _reached(self.telemetry.time_s, target):
            return self.telemetry
        reply = self._advance(target)
        if not isinstance(reply, tuple):
            raise RuntimeError("the solver finished before the requested OBC tick")
        when, state, mode = reply
        self._send_now = when
        while self._timestamps and _reached(when, self._timestamps[0]):
            self._send_now = max(self._send_now, heapq.heappop(self._timestamps))
        state.flags.writeable = False
        from GenADCS.backends.python.propagation.coupled_propagators import _state_layout as layout

        self._telemetry = Telemetry(
            when, self._modes[mode], state[layout.QUATERNION], state[layout.RATES],
            state[layout.POSITION], state[layout.VELOCITY], state[layout.WHEEL_MOMENTUM],
        )
        return self.telemetry

    def finish(self):
        """Resume through the end and return the usual SimulationResult."""
        return self._advance(math.inf)

    def close(self):
        """Discard an unfinished run and release the worker."""
        if not self._closed:
            self._check_open()
            self._closed = True
            self._cancel()
            if self._thread is not None:
                self._thread.join()
