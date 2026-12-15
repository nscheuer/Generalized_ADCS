"""Requested mode traces need a state machine on each constellation member."""

from __future__ import annotations

import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    Mode,
    OBCStateMachine,
    OBCSubsystem,
)


def _state() -> g.State:
    return g.State(
        g.AttitudeState(np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3)),
        g.OrbitalState.from_cartesian((6_778_137, 0, 0), (0, 0, 7600), 2460442.75),
    )


def _satellite(machine: str) -> g.Satellite:
    geometry = g.SatelliteGeometry(4.0, np.eye(3))
    if machine == "obc":
        obc = OBCStateMachine(initial="idle", modes=[Mode("idle")])
        return g.Satellite(geometry, obc=OBCSubsystem(state_machine=obc))
    if machine == "adcs":
        adcs = ADCSStateMachine(initial="idle", modes=[ADCSMode("idle")])
        return g.Satellite(geometry, g.ADCSSubsystem(state_machine=adcs))
    return g.Satellite(geometry)


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
@pytest.mark.parametrize("field", ("obc_mode", "adcs_mode", "adcs_goal"))
@pytest.mark.parametrize("first", ("none", "available"))
def test_constellation_checks_every_members_mode_source(
    backend: str, field: str, first: str
) -> None:
    machine = "obc" if field == "obc_mode" else "adcs"
    active = _satellite(machine if first == "available" else "none")
    second = _satellite("adcs" if field == "obc_mode" else "none")
    with pytest.raises(ValueError, match=f"{field} requires"):
        g.simulate_constellation(
            [active, second],
            g.Environment(),
            g.DynamicsConfig(),
            [_state(), _state()],
            g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=0.5, progress=False),
            backend=backend,
            resultsformat=g.ResultsFormat(**{field: True}),
        )


@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_member_with_only_obc_can_also_report_adcs_indices(backend: str) -> None:
    result = g.simulate_constellation(
        [_satellite("adcs"), _satellite("obc")],
        g.Environment(),
        g.DynamicsConfig(),
        [_state(), _state()],
        g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=0.5, progress=False),
        backend=backend,
        resultsformat=g.ResultsFormat(adcs_mode=True, adcs_goal=True),
    )
    for member in result.satellites.values():
        for name in ("adcs_mode", "adcs_goal"):
            np.testing.assert_array_equal(member.fields[name], np.zeros((3, 1)))
