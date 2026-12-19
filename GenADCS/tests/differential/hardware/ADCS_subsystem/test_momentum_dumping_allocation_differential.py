"""Differential tests for LPAllocator and QPAllocator with HoganSchaubManagement."""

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
    AttitudeController,
    MRPFeedbackLinearized,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import (
    HoganSchaubManagement,
    LPAllocator,
    QPAllocator,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.state import WheelMomentumState

BACKENDS = ("Python", "C", "Rust")


def _pyramid_axes() -> list[tuple[float, float, float]]:
    """Standard 4-RW pyramid spin axes (rows of spin-axis matrix, unit vectors)."""
    beta = math.radians(54.735610317245346)
    s = math.sin(beta)
    c = math.cos(beta)
    return [
        (s, 0.0, c),
        (0.0, s, c),
        (-s, 0.0, c),
        (0.0, -s, c),
    ]


def _make_setup(
    alloc_cls: type,
    mtq_gain: float,
    wheel_momentum: np.ndarray,
    q0: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    w0: tuple[float, float, float] = (0.0, 0.0, 0.0),
):
    earth = Earth()
    mu = earth.gravitational_parameter
    r0 = 6_878_137.0
    v0 = math.sqrt(mu / r0)
    env = Environment(planetary_body=earth, magnetic_field=IGRF14())
    dyn = DynamicsConfig(forces=[], torques=[])
    geom = SatelliteGeometry(
        mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[]
    )
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), axis, 1e-4, 0.02, 0.5)
        for axis in _pyramid_axes()
    ]
    mtqs = [
        Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.5),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.5),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.5),
    ]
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
            kp=np.diag((0.05, 0.05, 0.05)),
            kd=np.diag((0.08, 0.08, 0.08)),
        ),
        allocator=alloc_cls(),
        desaturation=HoganSchaubManagement(
            gain=0.5, target_momentum=0.0, mtq_gain=mtq_gain
        ),
    )
    adcs = ADCSSubsystem(
        sensors=sensors,
        reaction_wheels=wheels,
        magnetorquers=mtqs,
        controller=ctrl,
        N=1,
    )
    state = State(
        attitude=AttitudeState(orientation=q0, rates=w0),
        orbit=OrbitalState.from_cartesian(
            (r0, 0.0, 0.0), (0.0, v0, 0.0), julian_date=2_461_000.5
        ),
        internal=WheelMomentumState(wheel_momentum=wheel_momentum),
    )
    return Satellite(geometry=geom, adcs=adcs), env, dyn, state


@pytest.mark.parametrize("alloc_cls", [LPAllocator, QPAllocator])
def test_lp_qp_hogan_schaub_preserves_mtq_dump_and_compensates_torque(
    alloc_cls: type,
) -> None:
    """LP/QP with HoganSchaubManagement preserve MTQ dump commands and compensate tau_mtq."""
    h0 = np.array([0.005, -0.002, 0.004, 0.001], dtype=np.float64)
    sat, env, dyn, state = _make_setup(alloc_cls, mtq_gain=0.2, wheel_momentum=h0)
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.2), tf=1.0)
    rf = ResultsFormat(
        N=1,
        satellite_attitude=True,
        satellite_rate=True,
        satellite_wheel_momenta=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
    )

    results = {
        b: simulate(
            sat,
            env,
            dyn,
            state,
            solver,
            backend=b,
            resultsformat=rf,
            onboard_inputs=OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
        ).satellites["sat_000"]
        for b in BACKENDS
    }

    ref = results["Python"]
    # MTQ dumping commands must be preserved (non-zero) and wheel torque must compensate.
    assert np.any(np.abs(ref.commanded_magnetic_dipole) > 1e-6)
    assert np.any(np.abs(ref.commanded_wheel_torque) > 1e-9)
    # Since spacecraft starts at target attitude/rate and tau_mtq is compensated by RWs,
    # pointing error and angular rate must remain tiny (only ZOH B-field variation over dt).
    assert np.max(np.abs(ref.satellite_rate)) < 1e-6
    assert np.max(np.abs(ref.satellite_attitude[:, 1:])) < 1e-6

    a_rw_rows = np.array(_pyramid_axes(), dtype=np.float64)
    for b in ("C", "Rust"):
        res = results[b]
        np.testing.assert_allclose(
            res.satellite_attitude, ref.satellite_attitude, rtol=1e-9, atol=1e-11, err_msg=b
        )
        np.testing.assert_allclose(
            res.satellite_rate, ref.satellite_rate, rtol=1e-9, atol=1e-11, err_msg=b
        )
        np.testing.assert_allclose(
            res.commanded_magnetic_dipole,
            ref.commanded_magnetic_dipole,
            rtol=1e-9,
            atol=1e-11,
            err_msg=b,
        )
        if alloc_cls is LPAllocator:
            np.testing.assert_allclose(
                res.commanded_wheel_torque,
                ref.commanded_wheel_torque,
                rtol=1e-8,
                atol=1e-10,
                err_msg=b,
            )
            np.testing.assert_allclose(
                res.satellite_wheel_momenta,
                ref.satellite_wheel_momenta,
                rtol=1e-8,
                atol=1e-10,
                err_msg=b,
            )
        else:
            assert np.all(np.abs(res.commanded_wheel_torque) <= 0.02 + 1e-12), b
            np.testing.assert_allclose(
                res.commanded_wheel_torque @ a_rw_rows,
                ref.commanded_wheel_torque @ a_rw_rows,
                rtol=1e-6,
                atol=1e-9,
                err_msg=b,
            )
            np.testing.assert_allclose(
                res.satellite_wheel_momenta,
                ref.satellite_wheel_momenta,
                rtol=1e-4,
                atol=1e-6,
                err_msg=b,
            )


@pytest.mark.parametrize("alloc_cls", [LPAllocator, QPAllocator])
def test_lp_qp_hogan_schaub_nullspace_desaturation_preserves_torque(
    alloc_cls: type,
) -> None:
    """LP/QP with HoganSchaubManagement desaturate null-space momentum without pointing error."""
    # Nullspace vector of the symmetric 4-RW pyramid is [1, -1, 1, -1] / 2
    null_vec = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)
    h0 = 0.02 * null_vec
    sat, env, dyn, state = _make_setup(alloc_cls, mtq_gain=0.0, wheel_momentum=h0)
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.2), tf=2.0)
    rf = ResultsFormat(
        N=1,
        satellite_attitude=True,
        satellite_rate=True,
        satellite_wheel_momenta=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
    )

    results = {
        b: simulate(
            sat,
            env,
            dyn,
            state,
            solver,
            backend=b,
            resultsformat=rf,
            onboard_inputs=OnboardInputs(angular_rate="ideal", wheel_momentum="ideal"),
        ).satellites["sat_000"]
        for b in BACKENDS
    }

    ref = results["Python"]
    h_init_norm = float(np.linalg.norm(ref.satellite_wheel_momenta[0]))
    h_final_norm = float(np.linalg.norm(ref.satellite_wheel_momenta[-1]))
    assert h_final_norm < 0.5 * h_init_norm
    assert np.max(np.abs(ref.satellite_rate)) < 1e-11
    assert np.max(np.abs(ref.satellite_attitude[:, 1:])) < 1e-11
    assert np.all(np.abs(ref.commanded_wheel_torque) <= 0.02 + 1e-12)

    for b in ("C", "Rust"):
        res = results[b]
        np.testing.assert_allclose(
            res.satellite_attitude, ref.satellite_attitude, rtol=1e-9, atol=1e-11, err_msg=b
        )
        np.testing.assert_allclose(
            res.satellite_rate, ref.satellite_rate, rtol=1e-9, atol=1e-11, err_msg=b
        )
        np.testing.assert_allclose(
            res.commanded_wheel_torque,
            ref.commanded_wheel_torque,
            rtol=1e-9,
            atol=1e-11,
            err_msg=b,
        )
        np.testing.assert_allclose(
            res.satellite_wheel_momenta,
            ref.satellite_wheel_momenta,
            rtol=1e-9,
            atol=1e-11,
            err_msg=b,
        )
