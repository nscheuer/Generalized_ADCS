from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np

from GenADCS import OnboardInputs


def _build_timeline_scenario(
    backend: SimpleNamespace, timeline_override: list[tuple[float, Any]] | None = None
):
    goals_mod = import_module(
        f"GenADCS.backends.{backend.name}.hardware.ADCS_subsystem.goals"
    )
    sensors_mod = import_module(
        f"GenADCS.backends.{backend.name}.hardware.ADCS_subsystem.sensors"
    )
    hw = backend.hardware

    env = backend.environment.Environment(
        planetary_body=backend.environment.Earth(),
        magnetic_field=backend.environment.IGRF14(),
    )
    mu = env.planetary_body.gravitational_parameter
    radius = 7_000_000.0
    speed = float(np.sqrt(mu / radius))
    state = backend.state.State(
        backend.state.AttitudeState([1.0, 0.0, 0.0, 0.0], [0.05, -0.03, 0.08]),
        backend.state.OrbitalState.from_cartesian(
            [radius, 0.0, 0.0], [0.0, speed, 0.0], 2461000.5
        ),
        backend.state.InternalState(wheel_momentum=np.zeros(3)),
    )

    inertia = np.diag([0.13, 0.10, 0.05])
    geometry = hw.SatelliteGeometry(12.0, inertia)

    gyro = sensors_mod.Gyroscope(
        np.zeros(3),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        10.0,
        1e-30 * np.eye(3),
        np.zeros(3),
    )
    mag = sensors_mod.Magnetometer(
        np.zeros(3),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        1e-3,
        1e-30 * np.eye(3),
        np.zeros(3),
    )

    wheels = [
        hw.ReactionWheel(np.zeros(3), axis, 1e-4, 0.05, 0.5)
        for axis in np.eye(3)
    ]
    mtqs = [
        hw.Magnetorquer(np.zeros(3), axis, 0.5)
        for axis in np.eye(3)
    ]

    standby = hw.ADCSMode(
        name="standby",
        goal=goals_mod.NoGoal(),
        controller=hw.NoController(),
    )
    detumble = hw.ADCSMode(
        name="detumble",
        goal=goals_mod.NoGoal(),
        controller=hw.BDot(gain=1e4),
    )
    pointing = hw.ADCSMode(
        name="pointing",
        goal=goals_mod.NadirGoal(),
        controller=hw.AttitudeController(
            feedback=hw.MRPFeedbackLinearized(
                kp=0.5 * np.eye(3),
                kd=0.2 * np.eye(3),
            ),
            feedforward=hw.Passthrough(),
            allocator=hw.L2Allocator(),
            desaturation=hw.NoDesaturation(),
        ),
    )

    # Intentionally unsorted with a t=0.0 entry, a mode transition at t=0.5,
    # and a Goal-only transition at t=1.0.
    timeline = (
        timeline_override
        if timeline_override is not None
        else [
            (1.0, goals_mod.QuaternionGoal(np.array([0.0, 1.0, 0.0, 0.0]))),
            (0.0, "detumble"),
            (0.5, "pointing"),
        ]
    )
    adcs_sm = hw.ADCSStateMachine(
        initial="standby",
        modes=[standby, detumble, pointing],
        timeline=timeline,
    )

    adcs = hw.ADCSSubsystem(
        N=1,
        sensors=[gyro, mag],
        reaction_wheels=wheels,
        magnetorquers=mtqs,
        state_machine=adcs_sm,
    )
    sat = hw.Satellite(geometry, adcs=adcs)
    dyn = backend.config.DynamicsConfig()
    return state, sat, env, dyn


def _assert_timeline_results_match(results: dict[str, Any]) -> None:
    expected_modes = np.array([1, 1, 2, 2, 2, 2, 2], dtype=float)
    expected_goals = np.array([0, 0, 1, 1, 2, 2, 2], dtype=float)

    ref = results["python"].satellites["sat_000"]
    np.testing.assert_array_equal(ref.fields["adcs_mode"].ravel(), expected_modes)
    np.testing.assert_array_equal(ref.fields["adcs_goal"].ravel(), expected_goals)

    for name in ("cpp", "rust"):
        samples = results[name].satellites["sat_000"]
        np.testing.assert_allclose(samples.times_s, ref.times_s, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(
            samples.fields["adcs_mode"].ravel(), expected_modes
        )
        np.testing.assert_array_equal(
            samples.fields["adcs_goal"].ravel(), expected_goals
        )

        ref_q = ref.fields["satellite_attitude"]
        act_q = samples.fields["satellite_attitude"]
        signs = np.where(np.sum(ref_q * act_q, axis=1) < 0.0, -1.0, 1.0)[:, None]
        np.testing.assert_allclose(act_q * signs, ref_q, rtol=1e-6, atol=1e-6)

        for field in (
            "satellite_rate",
            "commanded_wheel_torque",
            "commanded_magnetic_dipole",
            "reference_torque",
        ):
            np.testing.assert_allclose(
                samples.fields[field], ref.fields[field], rtol=1e-6, atol=1e-6
            )

        # Compare goal_attitude where goal is active (t >= 0.5) and goal_rate
        # where NadirGoal is active (t in [0.5, 1.0)); QuaternionGoal leaves rate unspecified.
        ref_gq = ref.fields["goal_attitude"][2:]
        act_gq = samples.fields["goal_attitude"][2:]
        gsigns = np.where(np.sum(ref_gq * act_gq, axis=1) < 0.0, -1.0, 1.0)[:, None]
        np.testing.assert_allclose(act_gq * gsigns, ref_gq, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            samples.fields["goal_rate"][2:4],
            ref.fields["goal_rate"][2:4],
            rtol=1e-6,
            atol=1e-6,
        )


def test_adcs_timeline_coupled_differential(solver_backends: dict[str, Any]) -> None:
    results = {}
    for name, backend in solver_backends.items():
        state, sat, env, dyn = _build_timeline_scenario(backend)
        solver = backend.solver.Solver(
            dynamics=dyn,
            coupled=backend.solver.CoupledSolver(
                backend.propagation.CoupledRK4Propagator(0.25),
                tf=1.5,
            ),
        )
        fmt = backend.ResultsFormat(
            adcs_mode=True,
            adcs_goal=True,
            goal_attitude=True,
            goal_rate=True,
            reference_torque=True,
            commanded_wheel_torque=True,
            commanded_magnetic_dipole=True,
        )
        results[name] = backend.simulate(
            sat,
            env,
            dyn,
            state,
            solver,
            resultsformat=fmt,
            seed=0,
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
            ),
        )
    _assert_timeline_results_match(results)


def test_adcs_timeline_uncoupled_differential(solver_backends: dict[str, Any]) -> None:
    results = {}
    for name, backend in solver_backends.items():
        goals_mod = import_module(
            f"GenADCS.backends.{backend.name}.hardware.ADCS_subsystem.goals"
        )
        # Start in standby (NoController) so uncoupled BDot t=0 init doesn't
        # affect t=0.25, then transition to pointing (t=0.5) and QuaternionGoal (t=1.0).
        timeline = [
            (1.0, goals_mod.QuaternionGoal(np.array([0.0, 1.0, 0.0, 0.0]))),
            (0.0, "standby"),
            (0.5, "pointing"),
        ]
        state, sat, env, dyn = _build_timeline_scenario(backend, timeline_override=timeline)
        solver = backend.solver.Solver(
            dynamics=dyn,
            orbital=backend.solver.OrbitalSolver(
                backend.propagation.KeplerianOrbitalPropagator(0.25)
            ),
            attitude=backend.solver.AttitudeSolver(
                backend.propagation.RK4AttitudePropagator(0.25)
            ),
            tf=1.5,
        )
        fmt = backend.ResultsFormat(
            adcs_mode=True,
            adcs_goal=True,
            goal_attitude=True,
            goal_rate=True,
            reference_torque=True,
            commanded_wheel_torque=True,
            commanded_magnetic_dipole=True,
        )
        results[name] = backend.simulate(
            sat,
            env,
            dyn,
            state,
            solver,
            resultsformat=fmt,
            seed=0,
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
            ),
        )
    expected_modes = np.array([0, 0, 2, 2, 2, 2, 2], dtype=float)
    expected_goals = np.array([0, 0, 1, 1, 2, 2, 2], dtype=float)
    ref = results["python"].satellites["sat_000"]
    np.testing.assert_array_equal(ref.fields["adcs_mode"].ravel(), expected_modes)
    np.testing.assert_array_equal(ref.fields["adcs_goal"].ravel(), expected_goals)
    for name in ("cpp", "rust"):
        samples = results[name].satellites["sat_000"]
        np.testing.assert_allclose(samples.times_s, ref.times_s, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(samples.fields["adcs_mode"].ravel(), expected_modes)
        np.testing.assert_array_equal(samples.fields["adcs_goal"].ravel(), expected_goals)
        ref_q = ref.fields["satellite_attitude"]
        act_q = samples.fields["satellite_attitude"]
        signs = np.where(np.sum(ref_q * act_q, axis=1) < 0.0, -1.0, 1.0)[:, None]
        np.testing.assert_allclose(act_q * signs, ref_q, rtol=1e-6, atol=1e-6)
        for field in ("satellite_rate", "commanded_wheel_torque", "reference_torque"):
            np.testing.assert_allclose(
                samples.fields[field], ref.fields[field], rtol=1e-6, atol=1e-6
            )


def test_adcs_timeline_python_objects_with_cpp_backend(
    solver_backends: dict[str, Any],
) -> None:
    py_backend = solver_backends["python"]
    cpp_backend = solver_backends["cpp"]
    state, sat, env, dyn = _build_timeline_scenario(py_backend)
    solver = py_backend.solver.Solver(
        dynamics=dyn,
        coupled=py_backend.solver.CoupledSolver(
            py_backend.propagation.CoupledRK4Propagator(0.25),
            tf=1.5,
        ),
    )
    fmt = py_backend.ResultsFormat(
        adcs_mode=True,
        adcs_goal=True,
        goal_attitude=True,
        goal_rate=True,
        reference_torque=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
    )
    py_res = py_backend.simulate(
        sat,
        env,
        dyn,
        state,
        solver,
        resultsformat=fmt,
        seed=0,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    )
    cpp_res = cpp_backend.simulate(
        sat,
        env,
        dyn,
        state,
        solver,
        resultsformat=fmt,
        seed=0,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    )

    py_sat = py_res.satellites["sat_000"]
    cpp_sat = cpp_res.satellites["sat_000"]
    assert list(cpp_sat.fields["adcs_mode"]) == list(py_sat.fields["adcs_mode"])
    assert list(cpp_sat.fields["adcs_goal"]) == list(py_sat.fields["adcs_goal"])
    np.testing.assert_allclose(
        cpp_sat.fields["commanded_wheel_torque"],
        py_sat.fields["commanded_wheel_torque"],
        rtol=1e-8,
        atol=1e-8,
    )
