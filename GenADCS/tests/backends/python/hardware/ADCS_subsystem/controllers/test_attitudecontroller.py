"""End-to-end tests for AttitudeController, ResultsFormat, and plotting."""

import numpy as np

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Earth, Environment, IGRF14
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    ADCSSubsystem,
    AttitudeController,
    BDot,
    HoganSchaubManagement,
    L2Allocator,
    LInfinityAllocator,
    Magnetorquer,
    MRPFeedbackLinearized,
    NoDesaturation,
    Passthrough,
    ReactionWheel,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal, QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.propagation import (
    KeplerianOrbitalPropagator,
    RK4AttitudePropagator,
)
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import AttitudeSolver, OrbitalSolver, Solver
from GenADCS.backends.python.state import (
    AttitudeState,
    OrbitalState,
    State,
    WheelMomentumState,
)


def test_attitude_controller_tracks_quaternion_goal() -> None:
    geometry = SatelliteGeometry(mass=10.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[])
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
    sat = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(
            reaction_wheels=wheels,
            N=1,
            state_machine=ADCSStateMachine(
                initial="track",
                modes=[ADCSMode("track", goal=QuaternionGoal(target_q), controller=ctrl)],
            ),
        ),
    )
    env = Environment(planetary_body=Earth())
    q0 = np.array([np.cos(np.pi / 6.0), np.sin(np.pi / 6.0), 0.0, 0.0])
    state = State(
        attitude=AttitudeState(q0, (0.05, -0.04, 0.03)),
        orbit=OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.05)),
        attitude=AttitudeSolver(RK4AttitudePropagator(0.05)),
        tf=20.0,
    )
    res = simulate(
        sat,
        env,
        DynamicsConfig([], []),
        state,
        solver,
        resultsformat=ResultsFormat(
            N=2,
            satellite_attitude=True,
            satellite_rate=True,
            reference_torque=True,
            commanded_wheel_torque=True,
        ),
    )
    sat_res = res.satellites["sat_000"]
    assert abs(np.dot(sat_res.satellite_attitude[-1], target_q)) > 0.999
    assert np.linalg.norm(sat_res.satellite_rate[-1]) < 1e-3


def test_attitude_controller_4_wheels_linfinity_and_hogan_schaub() -> None:
    s3 = 1.0 / np.sqrt(3.0)
    a_mat = np.array(
        [[1.0, 0.0, 0.0, s3], [0.0, 1.0, 0.0, s3], [0.0, 0.0, 1.0, s3]],
        dtype=np.float64,
    )
    _, _, vh = np.linalg.svd(a_mat, full_matrices=True)
    null_vec = vh[3:].T[:, 0]

    geometry = SatelliteGeometry(mass=10.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[])
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-3, 0.2, 2.0),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-3, 0.2, 2.0),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-3, 0.2, 2.0),
        ReactionWheel((0.0, 0.0, 0.0), (s3, s3, s3), 1e-3, 0.2, 2.0),
    ]
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.5, kd=1.4),
        allocator=LInfinityAllocator(),
        desaturation=HoganSchaubManagement(gain=0.5, target_momentum=0.0),
    )
    sat = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(
            reaction_wheels=wheels,
            N=1,
            state_machine=ADCSStateMachine(
                initial="track",
                modes=[ADCSMode("track", goal=QuaternionGoal((1.0, 0.0, 0.0, 0.0)), controller=ctrl)],
            ),
        ),
    )
    env = Environment(planetary_body=Earth())
    h0 = 0.4 * null_vec
    state = State(
        attitude=AttitudeState((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 7_612.6, 0.0), 2_461_000.5
        ),
        internal=WheelMomentumState(wheel_momentum=h0),
    )
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.05)),
        attitude=AttitudeSolver(RK4AttitudePropagator(0.05)),
        tf=15.0,
    )
    res = simulate(
        sat,
        env,
        DynamicsConfig([], []),
        state,
        solver,
        resultsformat=ResultsFormat(N=2, satellite_wheel_momenta=True),
    )
    h_final = res.satellites["sat_000"].satellite_wheel_momenta[-1]
    assert np.linalg.norm(h_final) < 0.05 * np.linalg.norm(h0)


def test_control_and_goal_resultsformat_and_plots() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from GenADCS.backends.shared.plotting import (
        AbsolutePointingErrorPlot,
        AttitudeControlErrorPlot,
        CommandedMagneticDipolePlot,
        CommandedWheelTorquePlot,
        FeedforwardAttitudePlot,
        FeedforwardRatePlot,
        FeedforwardTorquePlot,
        GoalAttitudePlot,
        GoalRatePlot,
        ReferenceTorquePlot,
        plot,
    )

    geometry = SatelliteGeometry(mass=10.0, inertia=np.diag((0.1, 0.1, 0.1)), panels=[])
    wheels = [ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-3, 0.1, 1.0)]
    mtqs = [
        Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1.0),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0),
    ]
    mag = Magnetometer(
        position=np.zeros(3),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=1.0,
        noise=1e-18 * np.eye(3),
        bias=np.zeros(3),
    )
    gyro = Gyroscope(
        position=np.zeros(3),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=10.0,
        noise=1e-18 * np.eye(3),
        bias=np.zeros(3),
    )
    sat = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(
            reaction_wheels=wheels,
            magnetorquers=mtqs,
            sensors=[mag, gyro],
            N=1,
            state_machine=ADCSStateMachine(
                initial="nadir",
                modes=[ADCSMode("nadir", goal=NadirGoal(), controller=BDot(1e4))],
            ),
        ),
    )
    env = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    state = State(
        attitude=AttitudeState((1.0, 0.0, 0.0, 0.0), (0.02, -0.01, 0.01)),
        orbit=OrbitalState.from_cartesian(
            (6_878_137.0, 0.0, 0.0), (0.0, 5_382.9, 5_382.9), 2_461_000.5
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(1)),
    )
    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(0.5)),
        attitude=AttitudeSolver(RK4AttitudePropagator(0.5)),
        tf=5.0,
    )
    rf = ResultsFormat(
        N=2,
        satellite_attitude=True,
        goal_attitude=True,
        goal_rate=True,
        feedforward_torque=True,
        feedforward_attitude=True,
        feedforward_rate=True,
        reference_torque=True,
        commanded_wheel_torque=True,
        commanded_magnetic_dipole=True,
    )
    res = simulate(sat, env, DynamicsConfig([], []), state, solver, resultsformat=rf)
    sat_res = res.satellites["sat_000"]
    assert sat_res.goal_attitude.shape == (len(sat_res.times_s), 4)
    assert np.all(np.isfinite(sat_res.goal_attitude))
    assert sat_res.goal_rate.shape == (len(sat_res.times_s), 3)
    assert sat_res.commanded_wheel_torque.shape == (len(sat_res.times_s), 1)
    assert sat_res.commanded_magnetic_dipole.shape == (len(sat_res.times_s), 3)
    assert np.any(sat_res.commanded_magnetic_dipole != 0.0)

    fig, _ = plot(
        res,
        GoalAttitudePlot(),
        GoalRatePlot(),
        FeedforwardTorquePlot(),
        FeedforwardAttitudePlot(),
        FeedforwardRatePlot(),
        ReferenceTorquePlot(),
        CommandedWheelTorquePlot(),
        CommandedMagneticDipolePlot(),
        AbsolutePointingErrorPlot(option="magnitude"),
        layout=(5, 2),
    )
    plt.close(fig)

    # ACE requires estimated_attitude (an estimator); APE works without one.
    ape_t, ape_deg = AbsolutePointingErrorPlot(option="magnitude")._series(res)
    assert ape_t.shape == (len(sat_res.times_s),)
    assert np.all(np.isfinite(ape_deg))
    import pytest
    with pytest.raises(ValueError, match="estimator"):
        AttitudeControlErrorPlot()._series(res)


def test_mtq_pinv_allocation_generalizability_and_enable_toggle() -> None:
    from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.controller import (
        allocate_dipoles,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.runtime import (
        prepare_controllers,
        sync_actuator_enable,
    )

    # 4 non-orthogonal MTQs: 3 orthogonal + diagonal
    s3 = 1.0 / np.sqrt(3.0)
    mtq_axes = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [s3, s3, s3]],
        dtype=np.float64,
    )
    base_mtq_max = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)
    rt = prepare_controllers([], [], mtq_axes, base_mtq_max.copy())
    assert rt.mtq_pinv.shape == (4, 3)

    desired = np.array([1.2, -0.7, 0.5], dtype=np.float64)
    cmd = np.zeros(4, dtype=np.float64)
    allocate_dipoles(desired, rt.mtq_pinv, rt.mtq_max_dipole, cmd)
    np.testing.assert_allclose(mtq_axes.T @ cmd, desired, atol=1e-12)

    # Disable MTQ 3 -> remaining 3 orthogonal MTQs must still realize desired exactly
    mtq_en = np.array([True, True, True, False], dtype=np.bool_)
    rw_en = np.zeros(0, dtype=np.bool_)
    base_rw_max = np.zeros(0, dtype=np.float64)
    rw_cmd = np.zeros(0, dtype=np.float64)
    sync_actuator_enable(rw_en, mtq_en, base_rw_max, base_mtq_max, rt, rw_cmd, cmd)
    assert cmd[3] == 0.0
    assert np.allclose(rt.mtq_pinv[3, :], 0.0)
    allocate_dipoles(desired, rt.mtq_pinv, rt.mtq_max_dipole, cmd)
    assert cmd[3] == 0.0
    np.testing.assert_allclose(mtq_axes[:3].T @ cmd[:3], desired, atol=1e-12)

    # Non-orthogonal 2-MTQ layout (e.g. 60 deg apart in XY) -> exact in XY plane
    mtq2 = np.array([[1.0, 0.0, 0.0], [0.5, np.sqrt(3.0) / 2.0, 0.0]], dtype=np.float64)
    rt2 = prepare_controllers([], [], mtq2, np.array([10.0, 10.0]))
    cmd2 = np.zeros(2, dtype=np.float64)
    desired2 = np.array([0.8, 0.6, 0.0], dtype=np.float64)
    allocate_dipoles(desired2, rt2.mtq_pinv, rt2.mtq_max_dipole, cmd2)
    np.testing.assert_allclose(mtq2.T @ cmd2, desired2, atol=1e-12)


def test_rw_null_basis_generalizability_and_disable_enable() -> None:
    from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.runtime import (
        ControllerTable,
        init_controller_work,
        prepare_controllers,
        step_controller,
        sync_actuator_enable,
    )
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor_sampling import (
        prepare_sensors,
    )

    s3 = 1.0 / np.sqrt(3.0)
    # 5 wheels: 3 orthogonal + 2 redundant
    wheel_axes = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [s3, s3, s3],
            [s3, -s3, s3],
        ],
        dtype=np.float64,
    )
    base_rw_max = np.full(5, 0.2, dtype=np.float64)
    ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.5, kd=1.4),
        allocator=LInfinityAllocator(),
        desaturation=HoganSchaubManagement(gain=0.5, target_momentum=0.0),
    )
    tbl = ControllerTable()
    idx = tbl.register(ctrl)
    rt = prepare_controllers(
        [],
        [],
        np.zeros((0, 3), dtype=np.float64),
        np.zeros(0, dtype=np.float64),
        table=tbl,
        wheel_axes=wheel_axes,
        wheel_max_torque=base_rw_max.copy(),
    )
    assert rt.null_basis.shape == (5, 5)
    assert int(rt.null_dim[0]) == 2
    nb = rt.null_basis[:, : int(rt.null_dim[0])]
    np.testing.assert_allclose(wheel_axes.T @ nb, 0.0, atol=1e-12)
    np.testing.assert_allclose(nb.T @ nb, np.eye(2), atol=1e-12)

    # Disable wheels 1 and 3 -> 3 active wheels (0, 2, 4), rank 3, null_dim = 0
    rw_en = np.array([True, False, True, False, True], dtype=np.bool_)
    mtq_en = np.zeros(0, dtype=np.bool_)
    base_mtq_max = np.zeros(0, dtype=np.float64)
    rw_cmd = np.ones(5, dtype=np.float64)
    mtq_cmd = np.zeros(0, dtype=np.float64)
    sync_actuator_enable(rw_en, mtq_en, base_rw_max, base_mtq_max, rt, rw_cmd, mtq_cmd)
    assert rw_cmd[1] == 0.0 and rw_cmd[3] == 0.0
    assert int(rt.null_dim[0]) == 0
    assert np.allclose(rt.null_basis, 0.0)

    # Step controller -> disabled wheels must stay at 0.0 torque
    sc = prepare_sensors([], Environment(planetary_body=Earth()))
    work = init_controller_work()
    step_controller(
        idx,
        0.05,
        np.array([np.cos(0.1), np.sin(0.1), 0.0, 0.0]),
        np.array([0.05, -0.02, 0.01]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.zeros(3),
        np.array([0.1, 0.2, -0.1, 0.3, -0.2]),
        np.zeros(0),
        sc,
        rt,
        work,
        rw_cmd,
        mtq_cmd,
    )
    assert rw_cmd[1] == 0.0
    assert rw_cmd[3] == 0.0

    # Re-enable wheel 3 -> 4 active wheels (0, 2, 3, 4), rank 3, null_dim = 1
    rw_en[3] = True
    sync_actuator_enable(rw_en, mtq_en, base_rw_max, base_mtq_max, rt, rw_cmd, mtq_cmd)
    assert int(rt.null_dim[0]) == 1
    assert np.allclose(rt.null_basis[1, :], 0.0)
    nb1 = rt.null_basis[:, :1]
    np.testing.assert_allclose(wheel_axes.T @ nb1, 0.0, atol=1e-12)
    np.testing.assert_allclose(nb1.T @ nb1, np.eye(1), atol=1e-12)
