"""Differential tests for QPWAllocator and QPGAllocator across Python, C++ and Rust.

Commands are compared across backends only where the weighted optimum is unique. On
redundant actuator sets the backends' shared QP solver may pick different optimal
commands, so there only the weighted achieved torque is compared.
"""

from __future__ import annotations

from importlib import import_module
import math
from typing import Any

import numpy as np
import pytest

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    Magnetorquer,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.environment import IGRF14
from GenADCS.backends.python.hardware import (
    AttitudeController,
    MRPFeedbackLinearized,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import (
    QPAllocator,
    QPGAllocator,
    QPWAllocator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.state import WheelMomentumState

BACKENDS = ("Python", "C", "Rust")
_B = np.array([2.1e-5, -1.3e-5, 3.4e-5])
_RW_MAX_TORQUE = 2.5e-4


def _pyramid() -> np.ndarray:
    beta = math.radians(54.735610317245346)
    s, c = math.sin(beta), math.cos(beta)
    return np.array([[s, 0.0, -s, 0.0], [0.0, s, 0.0, -s], [c, c, c, c]])


def _alloc_modules(adcs_backends: dict[str, Any]) -> dict[str, Any]:
    return {
        name: import_module(f"{api.__name__}.controllers.allocator")
        for name, api in adcs_backends.items()
    }


def _call(mod: Any, fn: str, tau, a_rw, a_mtq, rw_max, mtq_max):
    if fn == "allocate_qpw":
        return mod.allocate_qpw(tau, a_rw, a_mtq, _B, rw_max, mtq_max, 1.0, 100.0)
    return mod.allocate_qpg(
        tau, a_rw, a_mtq, _B, rw_max, mtq_max, np.array([0.03, -0.02, 0.04]), 0.5
    )


_TAUS = [
    np.array([0.008, -0.006, 0.010]),
    np.array([0.08, -0.05, 0.12]),
    np.array([0.03, 0.001, -0.002]),
]


@pytest.mark.parametrize("fn", ["allocate_qpw", "allocate_qpg"])
def test_weighted_allocators_match_across_backends_on_unique_optima(
    adcs_backends: dict[str, Any], fn: str
) -> None:
    """Three orthogonal wheels: the weighted optimum is unique, so commands must match."""
    mods = _alloc_modules(adcs_backends)
    a_rw = np.eye(3)
    a_mtq = np.zeros((3, 0))
    rw_max = np.array([0.02, 0.015, 0.01])
    for tau in _TAUS:
        out = {n: _call(m, fn, tau, a_rw, a_mtq, rw_max, np.zeros(0)) for n, m in mods.items()}
        ref_rw, _ = out["python"]
        for name in ("cpp", "rust"):
            np.testing.assert_allclose(out[name][0], ref_rw, rtol=0.0, atol=1e-15, err_msg=name)


@pytest.mark.parametrize("fn", ["allocate_qpw", "allocate_qpg"])
def test_weighted_allocators_match_torque_across_backends_on_pyramid(
    adcs_backends: dict[str, Any], fn: str
) -> None:
    """Redundant 4-wheel pyramid + 3 MTQs: achieved torque matches, commands within limits."""
    mods = _alloc_modules(adcs_backends)
    a_rw = _pyramid()
    a_mtq = np.eye(3)
    rw_max = np.full(4, 0.02)
    mtq_max = np.full(3, 0.5)
    for tau in _TAUS:
        torques = {}
        for name, mod in mods.items():
            u_rw, u_mtq = _call(mod, fn, tau, a_rw, a_mtq, rw_max, mtq_max)
            assert np.all(np.abs(u_rw) <= rw_max * (1.0 + 1e-12)), name
            assert np.all(np.abs(u_mtq) <= mtq_max * (1.0 + 1e-12)), name
            torques[name] = a_rw @ u_rw + np.cross(a_mtq @ u_mtq, _B)
        for name in ("cpp", "rust"):
            np.testing.assert_allclose(
                torques[name], torques["python"], rtol=0.0, atol=1e-12, err_msg=name
            )


def _simulate_all(allocator: Any, with_mtq: bool) -> dict[str, Any]:
    earth = Earth()
    mu = earth.gravitational_parameter
    r0 = 6_878_137.0
    v0 = math.sqrt(mu / r0)
    env = Environment(planetary_body=earth, magnetic_field=IGRF14())
    dyn = DynamicsConfig(forces=[], torques=[])
    geom = SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[])
    # Small wheel torque limits so the requests saturate and the weights matter.
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), axis, 1e-4, _RW_MAX_TORQUE, 0.5)
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]
    mtqs = (
        [
            Magnetorquer((0.0, 0.0, 0.0), axis, 0.5)
            for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        ]
        if with_mtq
        else []
    )
    sensors = [
        Gyroscope(
            position=np.zeros(3),
            orientation=np.array([1.0, 0.0, 0.0, 0.0]),
            misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
            saturation_value=10.0,
            noise=1e-30 * np.eye(3),
            bias=np.zeros(3),
        ),
        Magnetometer(
            position=np.zeros(3),
            orientation=np.array([1.0, 0.0, 0.0, 0.0]),
            misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
            saturation_value=1.0,
            noise=1e-30 * np.eye(3),
            bias=np.zeros(3),
        ),
    ]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(
            kp=np.diag((0.05, 0.05, 0.05)), kd=np.diag((0.08, 0.08, 0.08))
        ),
        allocator=allocator,
    )
    adcs = ADCSSubsystem(
        sensors=sensors, reaction_wheels=wheels, magnetorquers=mtqs, controller=ctrl, N=1
    )
    state = State(
        attitude=AttitudeState(orientation=(0.98, 0.1, -0.1, 0.1), rates=(0.03, -0.02, 0.04)),
        orbit=OrbitalState.from_cartesian((r0, 0.0, 0.0), (0.0, v0, 0.0), julian_date=2_461_000.5),
        internal=WheelMomentumState(wheel_momentum=np.zeros(len(wheels))),
    )
    sat = Satellite(geometry=geom, adcs=adcs)
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=3.0)
    rf = ResultsFormat(
        N=1,
        satellite_attitude=True,
        satellite_rate=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
    )
    return {
        b: simulate(sat, env, dyn, state, solver, backend=b, resultsformat=rf).satellites["sat_000"]
        for b in BACKENDS
    }


@pytest.mark.parametrize(
    "allocator", [QPWAllocator(), QPGAllocator(0.1)], ids=["QPW", "QPG"]
)
def test_weighted_allocator_simulate_3rw_matches_across_backends(allocator: Any) -> None:
    """Closed loop on three orthogonal wheels (unique optimum): backends agree, and the
    weighted allocator commands differ from QPAllocator's once the request saturates."""
    results = _simulate_all(allocator, with_mtq=False)
    plain = _simulate_all(QPAllocator(), with_mtq=False)
    ref = results["Python"]
    assert np.all(np.isfinite(ref.commanded_wheel_torque))
    for b in BACKENDS:
        res = results[b]
        assert np.all(np.abs(res.commanded_wheel_torque) <= _RW_MAX_TORQUE * (1.0 + 1e-12)), b
        assert not np.allclose(
            res.commanded_wheel_torque, plain[b].commanded_wheel_torque, rtol=0.0, atol=1e-9
        ), b
        if b == "Python":
            continue
        for field in ("satellite_attitude", "satellite_rate", "commanded_wheel_torque"):
            np.testing.assert_allclose(
                getattr(res, field), getattr(ref, field), rtol=1e-9, atol=1e-12, err_msg=f"{b} {field}"
            )


@pytest.mark.parametrize(
    "allocator", [QPWAllocator(), QPGAllocator(0.1)], ids=["QPW", "QPG"]
)
def test_weighted_allocator_simulate_3rw_3mtq_runs_on_all_backends(allocator: Any) -> None:
    """Closed loop with wheels and magnetorquers: finite commands within limits everywhere."""
    results = _simulate_all(allocator, with_mtq=True)
    for b, res in results.items():
        assert np.all(np.isfinite(res.satellite_attitude)), b
        assert np.all(np.abs(res.commanded_wheel_torque) <= _RW_MAX_TORQUE * (1.0 + 1e-12)), b
        assert np.all(np.abs(res.commanded_magnetic_dipole) <= 0.5 * (1.0 + 1e-12)), b
        assert np.any(res.commanded_wheel_torque != 0.0), b
