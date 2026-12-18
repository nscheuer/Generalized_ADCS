"""Progress text goes to Python's ``sys.stderr`` on every backend."""

import io
import signal
import sys
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.propagation import ReferenceAttitudePropagator

KINDS = ["rk4", "dop853", "split", "reference", "constellation"]


def _run(backend: str, kind: str, progress: bool = True) -> np.ndarray:
    satellite = g.Satellite(geometry=g.SatelliteGeometry(mass=10.0, inertia=np.eye(3)))
    state = g.State(
        attitude=g.AttitudeState(orientation=np.array([1.0, 0.0, 0.0, 0.0]), rates=np.zeros(3)),
        orbit=g.OrbitalState.from_cartesian(
            np.array([7e6, 0.0, 0.0]), np.array([0.0, 7546.0, 0.0]), julian_date=2460000.5
        ),
    )
    options: dict[str, Any] = {"tf": 5.0, "progress": progress, "progress_chunk_steps": 4}
    if kind in ("split", "reference"):
        attitude = (
            g.RK4AttitudePropagator(0.5)
            if kind == "split"
            else ReferenceAttitudePropagator(0.5, mode="nadir")
        )
        solver: Any = g.Solver(
            orbital=g.OrbitalSolver(g.KeplerianOrbitalPropagator(0.5)),
            attitude=g.AttitudeSolver(attitude),
            **options,
        )
    else:
        propagator = g.CoupledDOP853Propagator if kind == "dop853" else g.CoupledRK4Propagator
        solver = g.CoupledSolver(propagator(0.5), **options)
    environment, dynamics = g.Environment(), g.DynamicsConfig()
    outputs: dict[str, Any] = {
        "backend": backend,
        "resultsformat": g.ResultsFormat(satellite_position=True),
    }
    if kind == "constellation":
        result = g.simulate_constellation(
            [satellite] * 2, environment, dynamics, [state] * 2, solver, **outputs
        )
    else:
        result = g.simulate(satellite, environment, dynamics, state, solver, **outputs)
    return result.satellites["sat_000"].fields["satellite_position"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_progress_goes_to_sys_stderr(
    backend: str,
    kind: str,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stream)
    _run(backend, kind)
    assert "10/10" in stream.getvalue() or "5.0/5.0 sim s" in stream.getvalue()
    assert stream.getvalue().endswith("\n")
    assert capfd.readouterr().err == ""


class _Broken(io.StringIO):
    def write(self, text: str, /) -> int:
        raise OSError("stream is gone")


@pytest.mark.parametrize("stream", [None, _Broken()], ids=["none", "broken"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", ["C", "Rust"])
def test_a_failed_write_does_not_stop_the_run(
    backend: str, kind: str, stream: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = _run(backend, kind, progress=False)
    monkeypatch.setattr(sys, "stderr", stream)
    np.testing.assert_array_equal(_run(backend, kind), expected)


@pytest.fixture
def ctrl_c_raises() -> Iterator[None]:
    """Python ignores Ctrl-C when it is started in the background, as some test runners do."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


class _Interrupting(io.StringIO):
    interrupted = False

    def write(self, text: str, /) -> int:
        if not self.interrupted:
            self.interrupted = True
            raise KeyboardInterrupt
        return super().write(text)


@pytest.mark.usefixtures("ctrl_c_raises")
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("backend", ["C", "Rust"])
def test_an_interrupt_during_the_write_is_kept(
    backend: str, kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "stderr", _Interrupting())
    with pytest.raises(KeyboardInterrupt):
        _run(backend, kind)
        # The run may end before its next check; Python then raises it here.
        sum(range(1000))
