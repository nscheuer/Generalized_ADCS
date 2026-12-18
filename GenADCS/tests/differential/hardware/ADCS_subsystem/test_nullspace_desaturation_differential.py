"""Fast differential tests for constraint-aware null-space desaturation (Issue #18)."""

from importlib import import_module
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
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    HoganSchaubManagement,
    L2Allocator,
    LInfinityAllocator,
    MRPFeedbackLinearized,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal
from GenADCS.backends.python.state import WheelMomentumState

BACKENDS = ("Python", "C", "Rust")
BACKEND_MODULE_NAMES = ("python", "cpp", "rust")


def _pyramid_4_wheels() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """4-wheel configuration with an asymmetric 1D null-space vector."""
    s3 = 1.0 / math.sqrt(3.0)
    a_mat = np.array(
        [[1.0, 0.0, 0.0, s3], [0.0, 1.0, 0.0, s3], [0.0, 0.0, 1.0, s3]],
        dtype=np.float64,
    )
    a_pinv = np.linalg.pinv(a_mat)
    null_proj = np.eye(4) - a_pinv @ a_mat
    _, _, vh = np.linalg.svd(a_mat, full_matrices=True)
    null_basis = np.ascontiguousarray(vh[3:].T)
    return a_mat, a_pinv, null_basis, null_proj


@pytest.mark.parametrize("alloc_name", ("l2", "linfinity"))
def test_allocator_nullspace_scaling_preserves_body_torque_differential(
    alloc_name: str,
) -> None:
    """Scaling u_null keeps |u| <= max_torque and preserves A @ u == tau_c across backends."""
    a_mat, a_pinv, null_basis, null_proj = _pyramid_4_wheels()
    max_t = np.array([0.05, 0.05, 0.05, 0.05], dtype=np.float64)

    # Case 1: Zero body torque command, huge asymmetric desaturation request
    tau_zero = np.zeros(3, dtype=np.float64)
    u0_large = np.array([1.2, -0.4, 0.8, -2.5], dtype=np.float64)

    # Case 2: Non-zero feasible body torque command + large desaturation request
    tau_feasible = np.array([0.02, -0.015, 0.01], dtype=np.float64)

    # Case 3: Infeasible body torque command (u_ctrl already exceeds max_torque)
    tau_infeasible = np.array([0.5, 0.0, 0.0], dtype=np.float64)

    ctrl_modules = {
        name: import_module(
            f"GenADCS.backends.{name}.hardware.ADCS_subsystem.controllers.allocator"
        )
        for name in BACKEND_MODULE_NAMES
    }

    for tau_c, check_body_torque in (
        (tau_zero, True),
        (tau_feasible, True),
        (tau_infeasible, False),
    ):
        outputs: dict[str, np.ndarray] = {}
        for name, mod in ctrl_modules.items():
            if alloc_name == "l2":
                u = np.asarray(
                    mod.allocate_l2(tau_c, a_pinv, null_proj, u0_large, max_t),
                    dtype=np.float64,
                )
            else:
                u = np.asarray(
                    mod.allocate_linfinity(
                        tau_c, a_pinv, null_basis, null_proj, u0_large, max_t
                    ),
                    dtype=np.float64,
                )
            outputs[name] = u
            assert np.all(np.abs(u) <= max_t + 1e-15), f"{name} exceeded torque limits"
            if check_body_torque:
                np.testing.assert_allclose(
                    a_mat @ u,
                    tau_c,
                    atol=1e-12,
                    err_msg=f"{name} {alloc_name} corrupted body torque",
                )

        ref = outputs["python"]
        for name in ("cpp", "rust"):
            np.testing.assert_allclose(
                outputs[name],
                ref,
                rtol=1e-10,
                atol=1e-12,
                err_msg=f"{name} {alloc_name} diverged from python",
            )


@pytest.mark.parametrize("allocator_cls", (L2Allocator, LInfinityAllocator))
def test_stationary_spacecraft_saturated_nullspace_desat_zero_excursion(
    allocator_cls,
) -> None:
    """Stationary spacecraft at target attitude with saturated nullspace desaturation
    experiences zero unintended body torque and zero attitude excursion across backends.
    """
    a_mat, _, null_basis, _ = _pyramid_4_wheels()
    null_vec = null_basis[:, 0]

    # Asymmetric wheel momentum with large null-space component so u_0 exceeds max_torque=0.05
    h0 = 0.6 * null_vec
    target_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    geometry = SatelliteGeometry(
        mass=10.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[]
    )
    max_torque = 0.05
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), tuple(a_mat[:, i]), 1e-3, max_torque, 2.0)
        for i in range(4)
    ]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.5, kd=1.4),
        allocator=allocator_cls(),
        desaturation=HoganSchaubManagement(gain=1.0, target_momentum=0.0),
    )
    sat = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(
            reaction_wheels=wheels,
            N=1,
            state_machine=ADCSStateMachine(
                initial="hold",
                modes=[ADCSMode("hold", goal=QuaternionGoal(target_q), controller=ctrl)],
            ),
        ),
    )

    earth = Earth()
    r0 = 6_878_137.0
    v0 = math.sqrt(earth.gravitational_parameter / r0)
    env = Environment(planetary_body=earth)
    dyn = DynamicsConfig([], [])
    state = State(
        attitude=AttitudeState(target_q, (0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            (r0, 0.0, 0.0), (0.0, v0, 0.0), julian_date=2_461_000.5
        ),
        internal=WheelMomentumState(wheel_momentum=h0),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.05), tf=3.0)
    rf = ResultsFormat(
        N=1,
        satellite_attitude=True,
        satellite_rate=True,
        satellite_wheel_momenta=True,
        commanded_wheel_torque=True,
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
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
            ),
        ).satellites["sat_000"]
        for b in BACKENDS
    }

    for b in BACKENDS:
        res = results[b]
        # Torque limits respected
        assert np.all(
            np.abs(res.commanded_wheel_torque) <= max_torque + 1e-12
        ), f"{b} exceeded wheel torque limit"
        # At least one wheel is actually saturated (confirming we hit the limit)
        assert np.isclose(
            np.max(np.abs(res.commanded_wheel_torque[0])), max_torque, atol=1e-9
        ), f"{b} did not reach wheel torque limit as expected"
        # Zero unintended body torque: A @ u_rw == 0 at every step
        body_torques = res.commanded_wheel_torque @ a_mat.T
        np.testing.assert_allclose(
            body_torques,
            0.0,
            atol=1e-12,
            err_msg=f"{b} produced unintended body torque",
        )
        # Zero attitude excursion and zero body rate
        dots = np.abs(res.satellite_attitude @ target_q)
        assert np.all(dots > 1.0 - 1e-12), f"{b} experienced attitude excursion"
        np.testing.assert_allclose(
            res.satellite_rate,
            0.0,
            atol=1e-12,
            err_msg=f"{b} experienced non-zero angular rate",
        )
        # Desaturation still makes progress (wheel momentum norm decreases)
        assert np.linalg.norm(res.satellite_wheel_momenta[-1]) < np.linalg.norm(
            h0
        ), f"{b} failed to desaturate wheel momentum"

    ref = results["Python"]
    for b in ("C", "Rust"):
        np.testing.assert_allclose(
            results[b].commanded_wheel_torque, ref.commanded_wheel_torque, rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(
            results[b].satellite_wheel_momenta, ref.satellite_wheel_momenta, rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(
            results[b].satellite_attitude, ref.satellite_attitude, rtol=1e-10, atol=1e-12
        )
