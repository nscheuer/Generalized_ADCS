"""Only an exported estimator class selects a built-in compiled estimator.

A subclass would run the built-in kernel and skip its overrides, also when it
reuses the built-in name, so every backend rejects it before the run.
"""

from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import ADCSMode, ADCSStateMachine
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF, OrbitEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import GNSS
from GenADCS.backends.shared.estimator_records import estimator_kind, orbit_estimator_kind
from GenADCS.backends.shared.validation import validate_simulation_config

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
PRIOR = 0.01 * np.eye(6)
R0 = np.array([6_878_137.0, 0.0, 0.0])
V0 = np.array([0.0, 7_612.6, 0.0])
BACKENDS = ("Python", "C", "Rust")
MESSAGE = "Use a built-in estimator class.*Subclass overrides do not run"


def _mekf(cls: type = AttitudeMEKF) -> Any:
    return cls(IDENTITY, np.zeros(3), PRIOR.copy(), 0.0)


def _tuned(name: str, base: type = AttitudeMEKF) -> type:
    """A user subclass that overrides a method the compiled run never calls."""

    def prepare(self: object) -> None:  # pragma: no cover - never reached
        raise AssertionError("the override must not be bypassed silently")

    return type(name, (base,), {"prepare": prepare})


def _simulate(estimator: Any, backend: str) -> g.SimulationResult:
    satellite = g.Satellite(
        g.SatelliteGeometry(5.0, 0.05 * np.eye(3), []),
        g.ADCSSubsystem(N=1, estimator=estimator),
    )
    state = g.State(
        g.AttitudeState(IDENTITY, np.zeros(3)),
        g.OrbitalState.from_cartesian(tuple(R0), tuple(V0), 2_461_000.5),
    )
    return g.simulate(
        satellite,
        g.Environment(),
        g.DynamicsConfig(forces=[], torques=[]),
        state,
        g.CoupledSolver(g.CoupledRK4Propagator(0.5), tf=0.5, progress=False),
        backend=backend,
        resultsformat=g.ResultsFormat(N=1, estimated_attitude=True),
    )


def test_builtin_estimator_still_runs(adcs_api: ModuleType) -> None:
    backend = {"python": "Python", "cpp": "C", "rust": "Rust"}[adcs_api.__name__.split(".")[2]]
    estimator = _mekf(adcs_api.AttitudeMEKF)
    assert estimator_kind(estimator) == "AttitudeMEKF"
    result = _simulate(estimator, backend)
    assert result.satellites["sat_000"].fields["estimated_attitude"].shape == (2, 4)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", ("AttitudeMEKF", "TunedMEKF"))
def test_python_subclass_is_rejected(backend: str, name: str) -> None:
    with pytest.raises(NotImplementedError, match=f"Estimator '{name}'.*{MESSAGE}"):
        _simulate(_mekf(_tuned(name)), backend)


@pytest.mark.parametrize(
    ("package", "backend", "base"),
    (
        ("cpp", "C", "AttitudeMEKF"),
        # The Rust filter classes cannot be subclassed; the determinations can.
        ("rust", "Rust", "AttitudeQUEST"),
    ),
)
def test_native_subclass_is_rejected(package: str, backend: str, base: str) -> None:
    api = import_module(f"GenADCS.backends.{package}.hardware.ADCS_subsystem")
    cls = _tuned(base, getattr(api, base))
    estimator = _mekf(cls) if base == "AttitudeMEKF" else cls()
    with pytest.raises(NotImplementedError, match=f"Estimator '{base}'.*{MESSAGE}"):
        _simulate(estimator, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_mode_estimator_subclass_is_rejected(backend: str) -> None:
    mode = ADCSMode("fine", estimator=_mekf(_tuned("AttitudeMEKF")))
    satellite = g.Satellite(
        g.SatelliteGeometry(5.0, 0.05 * np.eye(3), []),
        g.ADCSSubsystem(N=1, estimator=_mekf(), state_machine=ADCSStateMachine("fine", [mode])),
    )
    with pytest.raises(NotImplementedError, match=MESSAGE):
        validate_simulation_config(satellite, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_orbit_estimator_subclass_is_rejected(backend: str) -> None:
    def satellite(cls: type) -> g.Satellite:
        return g.Satellite(
            g.SatelliteGeometry(5.0, 0.05 * np.eye(3), []),
            g.ADCSSubsystem(
                N=1,
                sensors=[GNSS(np.eye(6), np.zeros(6))],
                orbit_estimator=cls(R0, V0, np.eye(6), np.zeros((6, 6))),
            ),
        )

    validate_simulation_config(satellite(OrbitEKF), backend)
    with pytest.raises(
        NotImplementedError,
        match="Orbit estimator 'OrbitEKF'.*Subclass overrides do not run",
    ):
        validate_simulation_config(satellite(_tuned("OrbitEKF", OrbitEKF)), backend)


@pytest.mark.parametrize("package", ("python", "cpp", "rust"))
def test_builtin_orbit_estimators_keep_their_identity(package: str) -> None:
    api = import_module(f"GenADCS.backends.{package}.hardware.ADCS_subsystem.estimator")
    orbit = getattr(api, "orbit_estimator", api)
    assert orbit_estimator_kind(orbit.OrbitGNSS()) == "OrbitGNSS"
