"""Backend namespaces, satellites and runs for the saved-configuration tests."""

from importlib import import_module
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from GenADCS import OnboardInputs
from GenADCS.backends.shared.simulationresult import SimulationResult

BACKEND_NAMES = {"python": "Python", "cpp": "C", "rust": "Rust"}
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
ZERO = np.zeros(3)
# Neither value is exact in float32, so a codec that loses precision fails the tests.
EPOCH_JD = 2461000.5 + 1.0 / 3.0
X0 = 6_878_137.3


def load_backend(name: str) -> SimpleNamespace:
    def module(path: str):
        return import_module(f"GenADCS.backends.{name}.{path}")

    return SimpleNamespace(
        name=name,
        backend=BACKEND_NAMES[name],
        env=module("environment"),
        gravity=module("environment.gravity"),
        config=module("config"),
        dynamics=module("dynamics"),
        hardware=module("hardware"),
        sensors=module("hardware.ADCS_subsystem.sensors"),
        propagation=module("propagation"),
        solver=module("solver"),
        state=module("state"),
        simulate=module("simulate").simulate,
        simulate_constellation=module("simulate_constellation").simulate_constellation,
        ResultsFormat=module("simulate").ResultsFormat,
    )


@pytest.fixture(params=tuple(BACKEND_NAMES), ids=lambda name: name)
def api(request: Any) -> SimpleNamespace:
    try:
        return load_backend(request.param)
    except ImportError as exc:
        pytest.fail(f"{request.param} backend is unavailable; build its extension first: {exc}")


def geometry(api: SimpleNamespace):
    hw = api.hardware
    panels = [
        hw.SatellitePanel((0.05, 0.0, 0.0), (0.0, 1.5707963267948966, 0.0), (0.1, 0.2), 0.1, 0.2, 0.7, 2.2),
        hw.SatellitePanel((0.0, -0.05, 0.01), (1.5707963267948966, 0.0, 0.0), (0.1, 0.3), 0.3, 0.3, 0.4, 2.0),
    ]
    return hw.SatelliteGeometry(4.0, np.diag([0.031, 0.029, 0.011]), panels, [0.001, -0.002, 0.0])


def satellite(api: SimpleNamespace, sensors: bool = True):
    hw = api.hardware
    adcs = hw.ADCSSubsystem(
        [hw.ReactionWheel(ZERO, axis, 1.2e-5, 2e-3, 1e-2) for axis in np.eye(3)],
        [hw.Magnetorquer(ZERO, axis, 0.2) for axis in np.eye(3)],
    )
    if sensors:
        adcs.sensors = [
            api.sensors.Gyroscope(ZERO, IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8, np.array([1e-4, -2e-4, 5e-5])),
            api.sensors.Magnetometer(ZERO, IDENTITY, IDENTITY, 1e-3, np.eye(3) * 1e-16, np.zeros(3)),
        ]
        adcs.N = 2
    return hw.Satellite(geometry(api), adcs)


def environment(api: SimpleNamespace):
    return api.env.Environment(atmosphere=api.env.NRLMSISE00(), magnetic_field=api.env.IGRF14(),
                               j_gravity=api.gravity.J2(), ephemeris=api.env.DE421())


def full_dynamics(api: SimpleNamespace, env):
    d, geom = api.dynamics, geometry(api)
    return api.config.DynamicsConfig(
        forces=[d.ZonalForceModel(geom, env, degrees=(2, 3)), d.ProjectedAreaDragForceModel(geom),
                d.ProjectedAreaSRPForceModel(geom), d.LunisolarForceModel(geom, env.ephemeris)],
        torques=[d.StaticGravityGradientModel(geom), d.ProjectedAreaDragTorqueModel(geom),
                 d.ProjectedAreaSRPTorqueModel(geom), d.StaticResidualDipoleModel(np.array([1e-3, -2e-3, 5e-4]))],
    )


def cartesian_state(api: SimpleNamespace, offset: float = 0.0):
    st = api.state
    return st.State(
        st.AttitudeState(np.array([0.96, 0.1, -0.2, 0.15]), np.array([0.01, -0.02, 0.03])),
        st.OrbitalState.from_cartesian([X0 + offset, 0.0, 0.0], [0.0, 5000.0, 5612.6], EPOCH_JD),
        st.InternalState(wheel_momentum=np.array([1e-4, 0.0, -2e-4])),
    )


def keplerian_state(api: SimpleNamespace):
    st = api.state
    return st.State(
        st.AttitudeState(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0.0, 0.001, -0.002])),
        st.OrbitalState.from_keplerian(X0, 0.001, 0.9, 0.1, 0.2, 0.3, EPOCH_JD),
        st.InternalState(wheel_momentum=np.zeros(3)),
    )


ESTIMATORS = ("AttitudeMEKF", "AttitudeSequentialUKF", "AugmentedAttitudeMEKF", "AugmentedAttitudeSRUKF")
SEQUENTIAL = ("AttitudeSequentialUKF", "AttitudeSequentialSRUKF")
LIMB_MARGIN = float(np.radians(5.0))


def module_of(api: SimpleNamespace, path: str) -> Any:
    return __import__(f"GenADCS.backends.{api.name}.{path}", fromlist=["_"])


def record_names(api, name):
    # The C++ constructor takes a set, the Rust one a sequence.
    return {name} if api.name == "cpp" else (name,)


def make_estimator(api, kind):
    est = module_of(api, "hardware.ADCS_subsystem.estimator.attitude_estimator")
    q = np.array([0.96, 0.1, -0.2, 0.15]) / np.linalg.norm([0.96, 0.1, -0.2, 0.15])
    rate = np.array([0.01, -0.02, 0.03])
    if kind.startswith("Augmented"):
        # Gyro bias estimated (3 states) on top of the 6 attitude/rate states.
        cov = np.diag([1e-2] * 3 + [1e-4] * 3 + [1e-6] * 3)
        extra = dict(sensor_bias_psd=np.full(3, 1e-12), initial_sensor_bias=np.zeros(3))
        if kind != "AugmentedAttitudeMEKF":
            extra.update(alpha=1e-3, beta=2.0, kappa=0.0)
        return getattr(est, kind)(q, rate, cov, 1e-10, record=record_names(api, "estimated_sensor_biases"), **extra)
    # The EKF keeps the full quaternion (7 states); the others an attitude error (6).
    cov = np.diag([1e-2] * (4 if kind == "AttitudeEKF" else 3) + [1e-4] * 3)
    # Both fine-sensor options are off by default: save them switched on.
    options = (dict(fine_sensor_underweighting=True, fine_sensor_no_reading_update=True)
               if kind in SEQUENTIAL else {})
    return getattr(est, kind)(q, rate, cov, 1e-10, record=record_names(api, "estimated_attitude"), **options)


def rich_satellite(api, estimator="AttitudeMEKF"):
    """Every part to_satellite() must bring back, built with ``api``'s classes."""
    hw = api.hardware
    goals = module_of(api, "hardware.ADCS_subsystem.goals")
    bias = module_of(api, "bias")
    wheels = [hw.ReactionWheel(ZERO, axis, 1.2e-5, 2e-3, 1e-2) for axis in np.eye(3)]
    for wheel, name in zip(wheels, ("rw_x", "rw_y", "rw_z")):
        wheel.name = name
    wheels[2].enabled = False
    magnetorquers = [hw.Magnetorquer(ZERO, axis, 0.2) for axis in np.eye(3)]
    for device, name in zip(magnetorquers, ("mtq_x", "mtq_y", "mtq_z")):
        device.name = name
    magnetorquers[1].enabled = False
    adcs = hw.ADCSSubsystem(wheels, magnetorquers)
    gyro = api.sensors.Gyroscope(ZERO, IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8,
                                 bias.RandomWalkBias(1e-4, 2e-4),
                                 estimate_bias=estimator.startswith("Augmented"))
    magnetometer = api.sensors.Magnetometer(ZERO, IDENTITY, IDENTITY, 1e-3, np.eye(3) * 1e-16, np.zeros(3))
    tracker = api.sensors.AutonomousStarTracker(ZERO, IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-8, np.zeros(3),
                                                fov_half_angle=np.radians(10.0), earth_limb_margin=LIMB_MARGIN)
    spare = api.sensors.Magnetometer(ZERO, IDENTITY, IDENTITY, 1e-3, np.eye(3) * 1e-14, np.zeros(3))
    spare.enabled = False
    adcs.sensors = [gyro, magnetometer, tracker, spare]
    adcs.N = 2
    adcs.estimator = make_estimator(api, estimator)
    pointing = hw.AttitudeController(
        feedback=hw.QuaternionPD(kp=0.004, kd=0.12), feedforward=hw.Passthrough(),
        allocator=hw.L2Allocator(), desaturation=hw.HoganSchaubManagement(gain=0.01, mtq_gain=0.5))
    adcs.controller = pointing
    adcs.state_machine = hw.ADCSStateMachine(
        initial="detumble",
        modes=[
            hw.ADCSMode("detumble", goal=goals.NoGoal(), controller=hw.BDot(gain=1e4),
                        actuators={"rw_x": False, "rw_y": False}),
            hw.ADCSMode("point", goal=goals.NadirGoal(boresight=np.array([0.0, 0.6, 0.8])),
                        controller=pointing, sensors={"*": True}, actuators={"rw_x": True}),
            hw.ADCSMode("safe", goal=goals.NoGoal(), controller=hw.NoController()),
        ],
        timeline=[(1.0, "point")],
    )
    obc = hw.OBCSubsystem(
        state_machine=hw.OBCStateMachine(
            initial="startup",
            modes=[
                hw.Mode("startup", bindings={"adcs": "detumble"}),
                hw.Mode("science", bindings={"adcs": ("point", goals.NadirGoal())}, duration=30.0),
                hw.Mode("safe_mode", bindings={"adcs": "safe", "actuators": {"mtq_x": False}}),
            ],
            transitions=[
                hw.Transition("startup", "science", hw.After(1.5)),
                hw.Transition("science", "startup", hw.Telecommand("reset"), priority=1),
                hw.Transition("science", "safe_mode", hw.FDIRTriggered("spin")),
            ],
        ),
        fdir=hw.FDIR([hw.AngularRateMonitor(0.5, "spin", "safe_mode")], "safe_mode"),
        N=2,
        timeline=[(2.5, "reset")],
    )
    state_machine = __import__("GenADCS.backends.python.hardware.state_machine",
                               fromlist=["StateMachine"]).StateMachine("science")
    return hw.Satellite(geometry=geometry(api), adcs=adcs, obc=obc, state_machine=state_machine)


def run_rich(api: SimpleNamespace, sat: Any, seed: int = 7) -> SimulationResult:
    env = environment(api)
    dynamics = api.config.DynamicsConfig(torques=[api.dynamics.StaticGravityGradientModel(sat.geometry)])
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.5), tf=4.0, progress=False)
    fmt = api.ResultsFormat(
        satellite_wheel_momenta=True, estimated_attitude=True, estimated_rate=True,
        gyroscope_reading=True, magnetometer_reading=True, autonomous_star_tracker_reading=True,
        obc_mode=True, adcs_mode=True, adcs_goal=True, goal_attitude=True,
        commanded_wheel_torque=True, commanded_magnetic_dipole=True)
    return api.simulate(
        sat,
        env,
        dynamics,
        cartesian_state(api),
        solver,
        backend=api.backend,
        resultsformat=fmt,
        seed=seed,
        onboard_inputs=OnboardInputs(orbit="ideal", wheel_momentum="ideal"),
    )


def hardware_objects(api):
    """One of each hardware class the satellite codec saves, for ``api``."""
    hw = api.hardware
    goals = module_of(api, "hardware.ADCS_subsystem.goals")
    bias = module_of(api, "bias")
    sat = rich_satellite(api)
    items = [*sat.adcs.reaction_wheels, *sat.adcs.magnetorquers, *sat.adcs.sensors,
             sat.adcs.controller, sat.adcs.state_machine, sat.obc]
    items += [make_estimator(api, kind) for kind in ESTIMATORS]
    items += [make_estimator(api, kind) for kind in ("AttitudeEKF", "AttitudeBatchedUKF", "AttitudeSequentialSRUKF",
                                                   "AugmentedAttitudeUKF")]
    items += [goals.QuaternionGoal(np.array([0.5, 0.5, 0.5, 0.5])), goals.SunGoal(), goals.ZenithGoal(),
              goals.AlongTrackGoal(), goals.CrossTrackGoal(), goals.VelocityGoal(),
              goals.CoordinateGoal(42.36, -71.09, 0.0), goals.AngularRateGoal(np.array([0.0, 0.0, 0.01]))]
    items += [hw.Lovera(np.eye(3) * 1e-3, np.eye(3) * 1e-2), hw.MagSpin(axis=np.array([0.0, 0.0, 1.0]), target_momentum=1e-3),
              hw.BCross(1e-3), hw.Wisniewski(np.eye(3) * 1e-3, np.eye(3) * 1e-2),
              hw.AttitudeController(feedback=hw.MRPFeedbackLinearized(kp=0.1, kd=0.5),
                                    allocator=hw.LInfinityAllocator(), desaturation=hw.NoDesaturation())]
    items += [hw.InFOV(42.36, -71.09, 0.0, 30.0), hw.Completion(), bias.LinearDrift(1e-6, 1e-3),
              bias.ScaleFactorError(1e-3), bias.FixedBias(2e-3)]
    if hasattr(hw, "Thruster"):
        thruster = hw.Thruster(ZERO, np.array([0.0, 0.0, 1.0]), 0.1, 200.0)
        thruster.name, thruster.enabled = "thr", False
        items.append(thruster)
    return items


def assert_identical(first: SimulationResult, second: SimulationResult) -> None:
    assert first.backend == second.backend and first.N == second.N
    assert first.epoch_jd == second.epoch_jd
    assert first.satellites.keys() == second.satellites.keys()
    for key, sat in first.satellites.items():
        other = second.satellites[key]
        assert sat.times_s.tobytes() == other.times_s.tobytes()
        assert sat.fields.keys() == other.fields.keys()
        for name, values in sat.fields.items():
            assert values.dtype == other.fields[name].dtype, name
            assert values.tobytes() == other.fields[name].tobytes(), f"{key}.{name} differs"


def results_format(api, **extra):
    return api.ResultsFormat(satellite_position=True, satellite_velocity=True, total_force=True,
                             total_torque=True, **extra)


def rk4_run(api):
    env = environment(api)
    dynamics = api.config.DynamicsConfig(torques=[api.dynamics.StaticGravityGradientModel(satellite(api).geometry)])
    solver = api.solver.Solver(dynamics=dynamics, coupled=api.solver.CoupledSolver(
        api.propagation.CoupledRK4Propagator(0.5), tf=4.0, progress=False))
    fmt = results_format(api, gyroscope_reading=True, magnetometer_reading=True)
    return satellite(api), env, dynamics, cartesian_state(api), solver, fmt


def dop853_run(api):
    env = environment(api)
    dynamics = full_dynamics(api, env)
    solver = api.solver.CoupledSolver(
        # Long steps and tight per-state tolerances: the accepted steps depend on atol.
        api.propagation.CoupledDOP853Propagator(60.0, rtol=1e-12, atol=np.full(16, 1e-15), max_step=45.0,
                                                min_step=1e-4),
        tf=120.0, progress=False)
    return satellite(api, sensors=False), env, dynamics, cartesian_state(api), solver, results_format(api)


def split_run(api: SimpleNamespace) -> tuple[Any, Any, Any, Any, Any, Any]:
    env = api.env.Environment(magnetic_field=api.env.IGRF14())
    dynamics = api.config.DynamicsConfig()
    solver = api.solver.Solver(
        dynamics=dynamics,
        orbital=api.solver.OrbitalSolver(api.propagation.KeplerianOrbitalPropagator(0.5)),
        attitude=api.solver.AttitudeSolver(api.propagation.RK4AttitudePropagator(0.5)),
        tf=3.0, progress=False)
    return satellite(api, sensors=False), env, dynamics, cartesian_state(api), solver, results_format(api)


RUNS = {"coupled_rk4_sensors": rk4_run, "coupled_dop853_disturbances": dop853_run, "split_keplerian": split_run}


def random_walk_gyro_run(api):
    """A gyro whose bias is a random walk: the bias changes every step, from the seeded generator."""
    bias = __import__(f"GenADCS.backends.{api.name}.bias", fromlist=["RandomWalkBias"])
    sat = satellite(api, sensors=False)
    sat.adcs.sensors = [api.sensors.Gyroscope(ZERO, IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8,
                                              bias.RandomWalkBias(1e-3, 0.0))]
    env = api.env.Environment(magnetic_field=api.env.IGRF14())
    dynamics = api.config.DynamicsConfig()
    solver = api.solver.Solver(dynamics=dynamics, coupled=api.solver.CoupledSolver(
        api.propagation.CoupledRK4Propagator(0.5), tf=5.0, progress=False))
    return sat, env, dynamics, cartesian_state(api), solver, results_format(api, gyroscope_reading=True)
