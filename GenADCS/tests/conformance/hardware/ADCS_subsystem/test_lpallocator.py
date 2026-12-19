"""Conformance tests for LPAllocator and allocate_lp across all backends."""

import math
from importlib import import_module
from typing import Any

import numpy as np
from scipy.optimize import linprog

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OnboardInputs,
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
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    MRPFeedbackLinearized,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import LPAllocator
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.state import WheelMomentumState

_SIM_BACKEND = {"python": "Python", "cpp": "C", "rust": "Rust"}
_SB = math.sqrt(2.0 / 3.0)
_CB = math.sqrt(1.0 / 3.0)
# Magic-angle 4-RW pyramid spin axes (columns), tan(b) = sqrt(2).
_PYRAMID = np.array(
    [[_SB, 0.0, -_SB, 0.0], [0.0, _SB, 0.0, -_SB], [_CB, _CB, _CB, _CB]],
    dtype=np.float64,
)


def _alloc_module(adcs_api: Any) -> Any:
    return import_module(f"{adcs_api.__name__}.controllers.allocator")


def _achieved_torque(
    a_rw: np.ndarray,
    a_mtq: np.ndarray,
    b_body: np.ndarray,
    u_rw: np.ndarray,
    u_mtq: np.ndarray,
) -> np.ndarray:
    tau = np.zeros(3, dtype=np.float64)
    if a_rw.shape[1] > 0:
        tau += a_rw @ u_rw
    if a_mtq.shape[1] > 0:
        tau += np.cross(a_mtq @ u_mtq, b_body)
    return tau


def test_lp_allocator_kind_conformance(adcs_api: Any) -> None:
    assert adcs_api.LPAllocator().kind == 2


def test_lp_allocator_underactuated_and_saturation_conformance(adcs_api: Any) -> None:
    alloc_mod = _alloc_module(adcs_api)
    a_rw = np.array([[0.0], [0.0], [1.0]], dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 4e-5], dtype=np.float64)
    rw_max = np.array([0.01], dtype=np.float64)
    mtq_max = np.full(3, 1.0, dtype=np.float64)

    # Feasible exact case
    tau_exact = np.array([2e-5, -1e-5, 0.005], dtype=np.float64)
    u_rw, u_mtq = alloc_mod.allocate_lp(
        tau_exact, a_rw, a_mtq, b_body, rw_max, mtq_max
    )
    tau = _achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq)
    assert np.allclose(tau, tau_exact, atol=1e-11)
    assert np.all(np.abs(u_rw) <= rw_max + 1e-12)
    assert np.all(np.abs(u_mtq) <= mtq_max + 1e-12)

    # Saturated colinear case
    tau_sat = np.array([2e-5, 1e-5, 0.05], dtype=np.float64)
    u_rw_s, u_mtq_s = alloc_mod.allocate_lp(
        tau_sat, a_rw, a_mtq, b_body, rw_max, mtq_max
    )
    tau_s = _achieved_torque(a_rw, a_mtq, b_body, u_rw_s, u_mtq_s)
    scale = np.linalg.norm(tau_s) / np.linalg.norm(tau_sat)
    assert 0.0 < scale < 1.0
    assert np.allclose(tau_s, scale * tau_sat, atol=1e-11)


def test_lp_allocator_infeasible_returns_zero_conformance(adcs_api: Any) -> None:
    alloc_mod = _alloc_module(adcs_api)
    a_rw = np.zeros((3, 0), dtype=np.float64)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([0.0, 0.0, 3e-5], dtype=np.float64)
    rw_max = np.zeros(0, dtype=np.float64)
    mtq_max = np.full(3, 1.0, dtype=np.float64)

    u_rw, u_mtq = alloc_mod.allocate_lp(
        np.array([1e-5, 0.0, 1e-5]), a_rw, a_mtq, b_body, rw_max, mtq_max
    )
    assert u_rw.size == 0
    assert np.allclose(u_mtq, 0.0, atol=1e-14)


def _scipy_lexicographic_lp(
    tau_ref: np.ndarray,
    a_rw: np.ndarray,
    a_mtq: np.ndarray,
    b_body: np.ndarray,
    rw_max: np.ndarray,
    mtq_max: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Independent HiGHS reference: max T, then min sum |u_k| / u_max_k at that T.

    Returns ``(T / ||tau_ref||, u / u_max)``.
    """
    cols = [a_rw[:, j] * rw_max[j] for j in range(a_rw.shape[1])]
    cols += [np.cross(a_mtq[:, j], b_body) * mtq_max[j] for j in range(a_mtq.shape[1])]
    m = np.array(cols, dtype=np.float64).T
    n = m.shape[1]
    s = max(np.abs(m).max(), np.linalg.norm(tau_ref))
    m_n, t_n = m / s, tau_ref / s
    opts = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
    r1 = linprog(
        np.r_[np.zeros(n), -1.0],
        A_eq=np.hstack([m_n, -t_n[:, None]]),
        b_eq=np.zeros(3),
        bounds=[(-1.0, 1.0)] * n + [(0.0, 1.0)],
        method="highs",
        options=opts,
    )
    assert r1.status == 0, r1.message
    t_frac = float(r1.x[-1])
    r2 = linprog(
        np.ones(2 * n),
        A_ub=np.hstack([np.eye(n), np.eye(n)]),
        b_ub=np.ones(n),
        A_eq=np.hstack([m_n, -m_n]),
        b_eq=t_frac * t_n,
        bounds=[(0.0, None)] * (2 * n),
        method="highs",
        options=opts,
    )
    assert r2.status == 0, r2.message
    return t_frac, r2.x[:n] - r2.x[n:]


def test_lp_allocator_matches_scipy_lexicographic_reference_conformance(
    adcs_api: Any,
) -> None:
    """Achieved torque and normalized effort match an independent HiGHS solve."""
    alloc_mod = _alloc_module(adcs_api)
    b_body = np.array([2e-5, -1e-5, 3e-5], dtype=np.float64)
    configs = (
        (_PYRAMID, np.zeros((3, 0)), np.full(4, 5e-3), np.zeros(0)),
        (np.eye(3), np.eye(3), np.full(3, 5e-3), np.full(3, 0.2)),
        (_PYRAMID, np.eye(3), np.full(4, 5e-3), np.full(3, 0.2)),
    )
    rng = np.random.default_rng(7)
    for a_rw, a_mtq, rw_max, mtq_max in configs:
        u_max = np.concatenate([rw_max, mtq_max])
        for _ in range(40):
            tau_ref = rng.normal(size=3) * 10.0 ** rng.uniform(-7.0, -1.5)
            t_ref, y_ref = _scipy_lexicographic_lp(
                tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max
            )
            u_rw, u_mtq = alloc_mod.allocate_lp(
                tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max
            )
            y = np.concatenate([np.asarray(u_rw), np.asarray(u_mtq)]) / u_max
            assert np.all(np.abs(y) <= 1.0 + 1e-12)
            tau = _achieved_torque(a_rw, a_mtq, b_body, u_rw, u_mtq)
            np.testing.assert_allclose(
                tau, t_ref * tau_ref, rtol=0.0, atol=1e-8 * np.linalg.norm(tau_ref)
            )
            effort, effort_ref = np.abs(y).sum(), np.abs(y_ref).sum()
            assert effort <= effort_ref * (1.0 + 1e-8) + 1e-12, (effort, effort_ref)


def test_lp_allocator_closed_loop_slew_conformance(adcs_api: Any) -> None:
    """A 20 deg LPAllocator slew on a 4-RW pyramid converges, no wheel saturates."""
    backend = _SIM_BACKEND[adcs_api.__name__.split(".")[2]]
    earth = Earth()
    r0 = 7_000_000.0
    v0 = math.sqrt(earth.gravitational_parameter / r0)
    ident = np.array([1.0, 0.0, 0.0, 0.0])
    sensors = [
        Gyroscope(
            position=np.zeros(3), orientation=ident, misalignment=ident,
            saturation_value=10.0, noise=1e-30 * np.eye(3), bias=np.zeros(3),
        ),
        Magnetometer(
            position=np.zeros(3), orientation=ident, misalignment=ident,
            saturation_value=1.0, noise=1e-30 * np.eye(3), bias=np.zeros(3),
        ),
    ]
    max_momentum = 0.05
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), tuple(axis), 1e-5, 5e-3, max_momentum)
        for axis in _PYRAMID.T
    ]
    half = math.radians(20.0) / 2.0
    q_goal = (math.cos(half),) + (math.sin(half) / math.sqrt(3.0),) * 3
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.01, kd=0.2), allocator=LPAllocator()
    )
    adcs = ADCSSubsystem(
        sensors=sensors,
        reaction_wheels=wheels,
        N=1,
        state_machine=ADCSStateMachine(
            initial="slew",
            modes=[ADCSMode("slew", goal=QuaternionGoal(q_goal), controller=ctrl)],
        ),
    )
    sat = Satellite(
        geometry=SatelliteGeometry(
            mass=4.0, inertia=np.diag((0.05, 0.06, 0.04)), panels=[]
        ),
        adcs=adcs,
    )
    state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            (r0, 0.0, 0.0), (0.0, v0, 0.0), julian_date=2_461_000.5
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(4)),
    )
    res = simulate(
        sat,
        Environment(planetary_body=earth, magnetic_field=IGRF14()),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(dt=0.2), tf=120.0),
        backend=backend,
        resultsformat=ResultsFormat(N=5, satellite_attitude=True, goal_attitude=True),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    ).satellites["sat_000"]

    h = np.abs(np.asarray(res.satellite_wheel_momenta))
    q, q_goal = np.asarray(res.satellite_attitude), np.asarray(res.goal_attitude)
    dot = np.abs(np.sum(q * q_goal, axis=1))
    err_deg = np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))
    assert err_deg[0] > 19.9
    assert err_deg[-1] < 0.1, err_deg[-1]
    assert h.max() < 0.1 * max_momentum, h.max()
