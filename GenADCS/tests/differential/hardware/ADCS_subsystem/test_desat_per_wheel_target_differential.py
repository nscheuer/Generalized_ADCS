"""Differential tests for per-wheel HoganSchaubManagement targets through simulate()."""

from __future__ import annotations

import math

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
    BDot,
    HoganSchaubManagement,
    L2Allocator,
    MRPFeedbackLinearized,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer
from GenADCS.backends.python.state import WheelMomentumState

BACKENDS = ("Python", "C", "Rust")
IDENTITY = (1.0, 0.0, 0.0, 0.0)
# Standard pyramid: rows are spin axes (s, 0, c), (0, s, c), (-s, 0, c), (0, -s, c).
_BETA = math.radians(54.735610317245346)
PYRAMID = np.array(
    [
        (math.sin(_BETA), 0.0, math.cos(_BETA)),
        (0.0, math.sin(_BETA), math.cos(_BETA)),
        (-math.sin(_BETA), 0.0, math.cos(_BETA)),
        (0.0, -math.sin(_BETA), math.cos(_BETA)),
    ]
)
# A n = 0 for the pyramid: x: s - s, y: -s + s, z: c - c + c - c.
NULL_VEC = np.array([1.0, -1.0, 1.0, -1.0]) / 2.0
TARGETS = np.array([0.02, -0.01, 0.03, 0.015])
H_MAX = 0.5


def _setup(
    desat: HoganSchaubManagement,
    h0: np.ndarray,
    *,
    mtqs: bool,
    w0=(0.0, 0.0, 0.0),
    in_mode: bool = False,
):
    earth = Earth()
    r0 = 6_878_137.0
    v0 = math.sqrt(earth.gravitational_parameter / r0)
    env = Environment(planetary_body=earth, magnetic_field=IGRF14())
    wheels = [ReactionWheel((0.0, 0.0, 0.0), tuple(a), 1e-4, 0.05, H_MAX) for a in PYRAMID]
    sensors = []
    magnetorquers = []
    if mtqs:
        ident = np.array(IDENTITY)
        sensors = [
            Gyroscope(np.zeros(3), ident, ident, 10.0, 1e-30 * np.eye(3), np.zeros(3)),
            Magnetometer(np.zeros(3), ident, ident, 1.0, 1e-30 * np.eye(3), np.zeros(3)),
        ]
        magnetorquers = [
            Magnetorquer((0.0, 0.0, 0.0), axis, 0.5)
            for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        ]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.05, kd=0.08),
        allocator=L2Allocator(),
        desaturation=desat,
    )
    state_machine = None
    if in_mode:
        # The controller sits on a state-machine mode, not on the default slot.
        state_machine = ADCSStateMachine(
            initial="detumble",
            modes=[
                ADCSMode("detumble", controller=BDot(gain=1.0)),
                ADCSMode("hold", goal=QuaternionGoal(IDENTITY), controller=ctrl),
            ],
        )
        ctrl = None
    sat = Satellite(
        geometry=SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[]),
        adcs=ADCSSubsystem(
            sensors=sensors,
            reaction_wheels=wheels,
            magnetorquers=magnetorquers,
            controller=ctrl,
            state_machine=state_machine,
            N=1,
        ),
    )
    state = State(
        attitude=AttitudeState(IDENTITY, w0),
        orbit=OrbitalState.from_cartesian((r0, 0.0, 0.0), (0.0, v0, 0.0), julian_date=2_461_000.5),
        internal=WheelMomentumState(wheel_momentum=h0),
    )
    return sat, env, DynamicsConfig([], []), state


def _run(
    sat: Satellite,
    env: Environment,
    dyn: DynamicsConfig,
    state: State,
    backend: str,
    dt: float,
    tf: float,
    **fields: bool,
):
    rf = ResultsFormat(N=1, satellite_wheel_momenta=True, **fields)
    solver = CoupledSolver(CoupledRK4Propagator(dt=dt), tf=tf)
    return simulate(
        sat,
        env,
        dyn,
        state,
        solver,
        backend=backend,
        resultsformat=rf,
        onboard_inputs=OnboardInputs(
            attitude="ideal" if sat.adcs.state_machine else "estimated",
            angular_rate="ideal",
            wheel_momentum="ideal",
        ),
    ).satellites["sat_000"]


def test_each_wheel_reaches_its_own_target_closed_form() -> None:
    """Null-space only: h_j = t + c (1 - k dt)^j n exactly (attitude held, A n = 0)."""
    k, c, dt, tf = 0.5, 0.04, 0.1, 20.0
    h0 = TARGETS + c * NULL_VEC
    setup = _setup(HoganSchaubManagement(gain=k, target_momentum=TARGETS), h0, mtqs=False)
    steps = np.arange(int(round(tf / dt)) + 1)
    expected = TARGETS + c * (1.0 - k * dt) ** steps[:, None] * NULL_VEC

    results = {b: _run(*setup, b, dt, tf).satellite_wheel_momenta for b in BACKENDS}
    for b, h in results.items():
        assert h.shape == expected.shape, b
        np.testing.assert_allclose(h, expected, rtol=0.0, atol=1e-12, err_msg=b)
        # Final residual c (1 - k dt)^200 |n_i| = 0.04 * 0.95^200 * 0.5 < 1e-6.
        assert np.max(np.abs(h[-1] - TARGETS)) < 1e-6, b
    for b in ("C", "Rust"):
        np.testing.assert_allclose(results[b], results["Python"], rtol=0.0, atol=1e-14, err_msg=b)


def test_per_wheel_targets_with_mtq_dump_agree_across_backends() -> None:
    h0 = np.array([0.06, -0.03, 0.01, 0.04])
    setup = _setup(
        HoganSchaubManagement(gain=0.5, target_momentum=TARGETS, mtq_gain=0.2),
        h0,
        mtqs=True,
        w0=(0.002, -0.001, 0.0015),
    )
    fields = dict(satellite_attitude=True, satellite_rate=True, commanded_magnetic_dipole=True)
    results = {b: _run(*setup, b, 0.2, 60.0, **fields) for b in BACKENDS}
    ref = results["Python"]
    # The null-space part of h - t decays at rate k; the body-frame part A (h - t)
    # is dumped by the (saturated, so slower) magnetorquers.
    for res in results.values():
        e0, ef = h0 - TARGETS, res.satellite_wheel_momenta[-1] - TARGETS
        assert abs(ef @ NULL_VEC) < 1e-3 * abs(e0 @ NULL_VEC)
        assert np.linalg.norm(PYRAMID.T @ ef) < np.linalg.norm(PYRAMID.T @ e0)
    assert np.any(np.abs(ref.commanded_magnetic_dipole) > 1e-6)
    for b in ("C", "Rust"):
        for name in ("satellite_wheel_momenta", "satellite_attitude", "satellite_rate"):
            np.testing.assert_allclose(
                getattr(results[b], name), getattr(ref, name), rtol=1e-9, atol=1e-11,
                err_msg=f"{b} {name}",
            )
        np.testing.assert_allclose(
            results[b].commanded_magnetic_dipole, ref.commanded_magnetic_dipole,
            rtol=1e-8, atol=1e-10, err_msg=b,
        )


@pytest.mark.parametrize("backend", BACKENDS)
def test_scalar_and_broadcast_vector_are_bit_identical(backend: str) -> None:
    h0 = np.array([0.06, -0.03, 0.01, 0.04])
    fields = dict(
        satellite_attitude=True,
        satellite_rate=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
    )
    out = []
    for target in (0.02, [0.02] * 4):
        setup = _setup(
            HoganSchaubManagement(gain=0.5, target_momentum=target, mtq_gain=0.2),
            h0,
            mtqs=True,
            w0=(0.002, -0.001, 0.0015),
        )
        out.append(_run(*setup, backend, 0.2, 10.0, **fields))
    for name in ("satellite_wheel_momenta", *fields):
        assert np.array_equal(getattr(out[0], name), getattr(out[1], name)), name


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    ("target", "match"),
    (
        ([0.0, 0.0, 0.0], "3 entries"),
        ([0.0, -0.6, 0.0, 0.0], "exceeds"),
        (0.6, "exceeds"),
    ),
)
@pytest.mark.parametrize("in_mode", (False, True))
def test_bad_targets_raise_at_setup(backend: str, target, match: str, in_mode: bool) -> None:
    desat = HoganSchaubManagement(gain=0.5, target_momentum=target)
    setup = _setup(desat, np.zeros(4), mtqs=True, in_mode=in_mode)
    with pytest.raises(ValueError, match=match):
        _run(*setup, backend, 0.2, 0.4)
