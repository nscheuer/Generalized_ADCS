"""Differential tests for LPAllocator and QPAllocator across Python, C++, and Rust."""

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


def _alloc_modules(adcs_backends: dict[str, Any]) -> dict[str, Any]:
    return {
        name: import_module(f"{api.__name__}.controllers.allocator")
        for name, api in adcs_backends.items()
    }


@pytest.mark.parametrize("fn_name", ["allocate_lp", "allocate_qp"])
def test_allocate_lp_qp_4rw_pyramid_standalone(
    adcs_backends: dict[str, Any], fn_name: str
) -> None:
    """Standalone allocate_lp and allocate_qp match across Python, C++, and Rust on a 4-RW pyramid."""
    mods = _alloc_modules(adcs_backends)
    a_rw = np.array(_pyramid_axes(), dtype=np.float64).T  # (3, 4)
    a_mtq = np.eye(3, dtype=np.float64)
    b_body = np.array([2.1e-5, -1.3e-5, 3.4e-5], dtype=np.float64)
    rw_max = np.full(4, 0.02, dtype=np.float64)
    mtq_max = np.full(3, 0.5, dtype=np.float64)

    cases = [
        # Achievable torque within pyramid bounds
        np.array([0.008, -0.006, 0.010], dtype=np.float64),
        # Saturated torque exceeding pyramid bounds
        np.array([0.08, -0.05, 0.12], dtype=np.float64),
        # Zero torque
        np.zeros(3, dtype=np.float64),
    ]

    for tau_ref in cases:
        outputs = {
            name: getattr(mod, fn_name)(tau_ref, a_rw, a_mtq, b_body, rw_max, mtq_max)
            for name, mod in mods.items()
        }
        ref_rw, ref_mtq = outputs["python"]
        for name in ("cpp", "rust"):
            u_rw, u_mtq = outputs[name]
            np.testing.assert_allclose(u_rw, ref_rw, atol=1e-12, rtol=1e-12, err_msg=name)
            np.testing.assert_allclose(u_mtq, ref_mtq, atol=1e-12, rtol=1e-12, err_msg=name)


@pytest.mark.parametrize("alloc_cls", [LPAllocator, QPAllocator])
def test_lp_qp_allocator_simulate_4rw_pyramid_differential(alloc_cls: type) -> None:
    """End-to-end simulate() with LPAllocator and QPAllocator on a 4-RW pyramid matches across Python, C++, and Rust."""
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
    )
    adcs = ADCSSubsystem(
        sensors=sensors,
        reaction_wheels=wheels,
        magnetorquers=mtqs,
        controller=ctrl,
        N=1,
    )
    state = State(
        attitude=AttitudeState(
            orientation=(0.98, 0.1, -0.1, 0.1), rates=(0.03, -0.02, 0.04)
        ),
        orbit=OrbitalState.from_cartesian(
            (r0, 0.0, 0.0), (0.0, v0, 0.0), julian_date=2_461_000.5
        ),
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
    a_rw_rows = np.array(_pyramid_axes(), dtype=np.float64)  # (4, 3)
    assert np.any(ref.commanded_wheel_torque != 0.0)
    for b in ("C", "Rust"):
        res = results[b]
        np.testing.assert_allclose(
            res.satellite_attitude, ref.satellite_attitude, rtol=1e-9, atol=1e-11, err_msg=b
        )
        np.testing.assert_allclose(
            res.satellite_rate, ref.satellite_rate, rtol=1e-9, atol=1e-11, err_msg=b
        )
        if alloc_cls is LPAllocator:
            np.testing.assert_allclose(
                res.commanded_wheel_torque, ref.commanded_wheel_torque, rtol=1e-9, atol=1e-11, err_msg=b
            )
            np.testing.assert_allclose(
                res.commanded_magnetic_dipole, ref.commanded_magnetic_dipole, rtol=1e-7, atol=1e-10, err_msg=b
            )
        else:
            # 4-RW + 3-MTQ QP has a 4D nullspace; verify bounds and net RW torque match.
            assert np.all(np.abs(res.commanded_wheel_torque) <= 0.02 + 1e-12), b
            assert np.all(np.abs(res.commanded_magnetic_dipole) <= 0.5 + 1e-12), b
            np.testing.assert_allclose(
                res.commanded_wheel_torque @ a_rw_rows,
                ref.commanded_wheel_torque @ a_rw_rows,
                rtol=1e-6,
                atol=1e-9,
                err_msg=b,
            )
