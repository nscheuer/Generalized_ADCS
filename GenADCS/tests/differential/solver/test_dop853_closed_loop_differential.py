"""Cross-backend differential tests for closed-loop DOP853 derivative invalidation."""

from __future__ import annotations

import numpy as np


def _build_base_scenario(
    *,
    obc_enabled: bool = False,
    obc_N: int = 1,
):
    import GenADCS
    from GenADCS.backends.python.hardware import (
        ADCSMode,
        ADCSStateMachine,
        After,
        AttitudeController,
        L2Allocator,
        Mode,
        MRPFeedbackLinearized,
        NoController,
        NoDesaturation,
        OBCStateMachine,
        OBCSubsystem,
        Passthrough,
        ReactionWheel,
        Transition,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
        NoGoal,
        QuaternionGoal,
    )

    env = GenADCS.Environment(planetary_body=GenADCS.Earth())
    mu = env.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    speed = float(np.sqrt(mu / radius))
    geometry = GenADCS.SatelliteGeometry(10.0, np.diag((0.15, 0.12, 0.08)))
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-3, 0.2, 1.0),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-3, 0.2, 1.0),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-3, 0.2, 1.0),
    ]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.5, kd=1.4),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
        desaturation=NoDesaturation(),
    )
    target_q = np.array([1.0, 0.0, 0.0, 0.0])

    if obc_enabled:
        adcs_sm = ADCSStateMachine(
            initial="idle",
            modes=[
                ADCSMode("idle", goal=NoGoal(), controller=NoController()),
                ADCSMode("track", goal=QuaternionGoal(target_q), controller=ctrl),
            ],
        )
        obc = OBCSubsystem(
            N=obc_N,
            state_machine=OBCStateMachine(
                initial="boot",
                modes=[
                    Mode("boot", bindings={"adcs": "idle"}),
                    Mode("active", bindings={"adcs": "track"}),
                ],
                transitions=[Transition("boot", "active", After(0.5))],
            ),
        )
    else:
        adcs_sm = ADCSStateMachine(
            initial="track",
            modes=[ADCSMode("track", goal=QuaternionGoal(target_q), controller=ctrl)],
        )
        obc = None

    def make_sat(adcs_N: int, obc_n: int):
        obc_obj = obc
        if obc_obj is not None and obc_n != obc_N:
            obc_obj = OBCSubsystem(
                N=obc_n,
                state_machine=obc.state_machine,
            )
        return GenADCS.Satellite(
            geometry,
            adcs=GenADCS.ADCSSubsystem(
                reaction_wheels=wheels,
                N=adcs_N,
                state_machine=adcs_sm,
            ),
            obc=obc_obj,
        )

    dyn = GenADCS.DynamicsConfig()
    q0 = np.array([np.cos(np.pi / 6.0), np.sin(np.pi / 6.0), 0.0, 0.0])
    state = GenADCS.State(
        GenADCS.AttitudeState(q0, (0.05, -0.04, 0.03)),
        GenADCS.OrbitalState.from_cartesian(
            (radius, 0.0, 0.0), (0.0, speed, 0.0), 2_461_000.5
        ),
        internal=GenADCS.WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    return make_sat, env, dyn, state


def _assert_matches_reference(ref_res, act_res) -> None:
    ref = ref_res.satellites["sat_000"]
    act = act_res.satellites["sat_000"]
    np.testing.assert_allclose(act.times_s, ref.times_s, rtol=0.0, atol=1e-12)
    ref_q = ref.fields["satellite_attitude"]
    act_q = act.fields["satellite_attitude"]
    signs = np.where(np.sum(ref_q * act_q, axis=1) < 0.0, -1.0, 1.0)[:, None]
    np.testing.assert_allclose(act_q * signs, ref_q, rtol=1e-8, atol=1e-8)
    for field in (
        "satellite_rate",
        "satellite_position",
        "satellite_velocity",
    ):
        np.testing.assert_allclose(
            act.fields[field], ref.fields[field], rtol=1e-8, atol=1e-8
        )


def test_dop853_closed_loop_rw_matches_rk4_differential() -> None:
    import GenADCS

    make_sat, env, dyn, state = _build_base_scenario(obc_enabled=False)
    tf = 1.5

    rk4_sat = make_sat(adcs_N=10, obc_n=10)
    rk4_solver = GenADCS.Solver(
        dynamics=dyn,
        coupled=GenADCS.CoupledSolver(
            GenADCS.CoupledRK4Propagator(0.025),
            tf=tf,
            progress=False,
        ),
    )
    rk4_fmt = GenADCS.ResultsFormat(
        N=10, satellite_position=True, satellite_velocity=True
    )
    rk4_ref = GenADCS.simulate(
        rk4_sat,
        env,
        dyn,
        state,
        rk4_solver,
        backend="cpp",
        resultsformat=rk4_fmt,
        onboard_inputs=GenADCS.OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )

    dop_sat = make_sat(adcs_N=1, obc_n=1)
    dop_solver = GenADCS.Solver(
        dynamics=dyn,
        coupled=GenADCS.CoupledSolver(
            GenADCS.CoupledDOP853Propagator(0.25, rtol=1e-10, atol=1e-12),
            tf=tf,
            progress=False,
        ),
    )
    dop_fmt = GenADCS.ResultsFormat(
        N=1, satellite_position=True, satellite_velocity=True
    )
    for backend_arg in ("Python", "cpp", "rust"):
        dop_res = GenADCS.simulate(
            dop_sat,
            env,
            dyn,
            state,
            dop_solver,
            backend=backend_arg,
            resultsformat=dop_fmt,
            onboard_inputs=GenADCS.OnboardInputs(
                attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
            ),
        )
        _assert_matches_reference(rk4_ref, dop_res)


def test_dop853_obc_mode_switch_matches_rk4_differential() -> None:
    import GenADCS

    make_sat, env, dyn, state = _build_base_scenario(obc_enabled=True, obc_N=1)
    tf = 1.5

    rk4_sat = make_sat(adcs_N=10, obc_n=10)
    rk4_solver = GenADCS.Solver(
        dynamics=dyn,
        coupled=GenADCS.CoupledSolver(
            GenADCS.CoupledRK4Propagator(0.025),
            tf=tf,
            progress=False,
        ),
    )
    rk4_fmt = GenADCS.ResultsFormat(
        N=10, satellite_position=True, satellite_velocity=True
    )
    rk4_ref = GenADCS.simulate(
        rk4_sat,
        env,
        dyn,
        state,
        rk4_solver,
        backend="cpp",
        resultsformat=rk4_fmt,
        onboard_inputs=GenADCS.OnboardInputs(
            attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
        ),
    )

    dop_sat = make_sat(adcs_N=1, obc_n=1)
    dop_solver = GenADCS.Solver(
        dynamics=dyn,
        coupled=GenADCS.CoupledSolver(
            GenADCS.CoupledDOP853Propagator(0.25, rtol=1e-10, atol=1e-12),
            tf=tf,
            progress=False,
        ),
    )
    dop_fmt = GenADCS.ResultsFormat(
        N=1, satellite_position=True, satellite_velocity=True
    )
    for backend_arg in ("Python", "cpp", "rust"):
        dop_res = GenADCS.simulate(
            dop_sat,
            env,
            dyn,
            state,
            dop_solver,
            backend=backend_arg,
            resultsformat=dop_fmt,
            onboard_inputs=GenADCS.OnboardInputs(
                attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
            ),
        )
        _assert_matches_reference(rk4_ref, dop_res)
