"""1-day mission example with OBC state machine, full sensor suite, MEKF, and Godot viewer.

Phases (24 hours total):
  - Hours 0-6: Detumbling with magnetorquers, bringing sensors online class by class,
    then enabling reaction wheels.
  - Hours 6-24: Alternating Sun pointing, Nadir pointing, and Coordinate pointing.

Run from the repository root with:
``venv/bin/python GenADCS/examples/hardware/OBC_subsystem/example_obc_godot.py``
"""

from importlib import import_module
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

BACKEND = "Rust"  # "Python", "C", or "Rust"
_BACKEND_PKG = {"Python": "python", "C": "cpp", "Rust": "rust"}[BACKEND]

_config = import_module(f"GenADCS.backends.{_BACKEND_PKG}.config")
_dynamics = import_module(f"GenADCS.backends.{_BACKEND_PKG}.dynamics")
_environment = import_module(f"GenADCS.backends.{_BACKEND_PKG}.environment")
_hardware = import_module(f"GenADCS.backends.{_BACKEND_PKG}.hardware")
_adcs_sub = import_module(f"GenADCS.backends.{_BACKEND_PKG}.hardware.ADCS_subsystem")
_goals = import_module(f"GenADCS.backends.{_BACKEND_PKG}.hardware.ADCS_subsystem.goals")
_sensors = import_module(f"GenADCS.backends.{_BACKEND_PKG}.hardware.ADCS_subsystem.sensors")
_propagation = import_module(f"GenADCS.backends.{_BACKEND_PKG}.propagation")
_simulate = import_module(f"GenADCS.backends.{_BACKEND_PKG}.simulate")
_solver = import_module(f"GenADCS.backends.{_BACKEND_PKG}.solver")
_state = import_module(f"GenADCS.backends.{_BACKEND_PKG}.state")

DynamicsConfig = _config.DynamicsConfig
StaticGravityGradientModel = _dynamics.StaticGravityGradientModel
DE421 = _environment.DE421
Earth = _environment.Earth
Environment = _environment.Environment
IGRF14 = _environment.IGRF14
ADCSMode = _hardware.ADCSMode
ADCSStateMachine = _hardware.ADCSStateMachine
ADCSSubsystem = _hardware.ADCSSubsystem
AngularRateMonitor = _hardware.AngularRateMonitor
AttitudeController = _hardware.AttitudeController
AttitudeMEKF = _adcs_sub.AttitudeMEKF
BDot = _hardware.BDot
Completion = _hardware.Completion
FDIR = _hardware.FDIR
InFOV = _hardware.InFOV
L2Allocator = _hardware.L2Allocator
MRPFeedbackLinearized = _hardware.MRPFeedbackLinearized
Magnetorquer = _hardware.Magnetorquer
Mode = _hardware.Mode
OBCStateMachine = _hardware.OBCStateMachine
OBCSubsystem = _hardware.OBCSubsystem
Passthrough = _hardware.Passthrough
ReactionWheel = _hardware.ReactionWheel
Satellite = _hardware.Satellite
SatelliteGeometry = _hardware.SatelliteGeometry
SatellitePanel = _hardware.SatellitePanel
Telecommand = _hardware.Telecommand
Transition = _hardware.Transition
CoordinateGoal = _goals.CoordinateGoal
NadirGoal = _goals.NadirGoal
NoGoal = _goals.NoGoal
SunGoal = _goals.SunGoal
Accelerometer = _sensors.Accelerometer
AutonomousStarTracker = _sensors.AutonomousStarTracker
CoarseSunSensor = _sensors.CoarseSunSensor
FineEarthSensor = _sensors.FineEarthSensor
FineSunSensor = _sensors.FineSunSensor
GNSS = _sensors.GNSS
Gyroscope = _sensors.Gyroscope
Magnetometer = _sensors.Magnetometer
KeplerianOrbitalPropagator = _propagation.KeplerianOrbitalPropagator
RK4AttitudePropagator = _propagation.RK4AttitudePropagator
ResultsFormat = _simulate.ResultsFormat
simulate = _simulate.simulate
AttitudeSolver = _solver.AttitudeSolver
OrbitalSolver = _solver.OrbitalSolver
Solver = _solver.Solver
AttitudeState = _state.AttitudeState
OrbitalState = _state.OrbitalState
State = _state.State
WheelMomentumState = _state.WheelMomentumState
from GenADCS.backends.shared.plotting import (
    ADCSModePlot,
    AbsoluteKnowledgeErrorQuaternionPlot,
    AbsolutePointingErrorPlot,
    AttitudeControlErrorPlot,
    BodyAngularRatePlot,
    OBCModePlot,
    WheelMomentumPlot,
    plot,
)
from GenADCS.backends.shared.viewer import viewer


def _mount(axis):
    """Body-to-sensor quaternion rotating ``axis`` onto sensor boresight (+Z)."""
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    z = np.array([0.0, 0.0, 1.0])
    dot = float(np.clip(np.dot(z, axis), -1.0, 1.0))
    if dot < -0.999999:
        return np.array([0.0, 1.0, 0.0, 0.0])
    # Active rotation from +Z to axis is [1+dot, z x axis]; conjugate gives body->sensor.
    q = np.r_[1.0 + dot, -np.cross(z, axis)]
    return q / np.linalg.norm(q)


def _sensor_noise(sigmas):
    return np.diag(np.square(np.asarray(sigmas, dtype=float)))


def build_adcs(coord_goal: CoordinateGoal) -> ADCSSubsystem:
    """Configure ADCS modes for detumble, sun pointing, nadir pointing, and coordinate pointing."""
    wheels = [
        ReactionWheel((0.025, -0.015, -0.04), (1.0, 0.0, 0.0), 1e-3, 0.2, 1.0, name="rw_x"),
        ReactionWheel((-0.025, 0.015, -0.065), (0.0, 1.0, 0.0), 1e-3, 0.2, 1.0, name="rw_y"),
        ReactionWheel((0.0, 0.0, -0.095), (0.0, 0.0, 1.0), 1e-3, 0.2, 1.0, name="rw_z"),
    ]
    mtqs = [
        Magnetorquer((0.0, 0.035, 0.04), (1.0, 0.0, 0.0), 0.5),
        Magnetorquer((-0.035, 0.0, 0.04), (0.0, 1.0, 0.0), 0.5),
        Magnetorquer((0.035, -0.035, 0.02), (0.0, 0.0, 1.0), 0.5),
    ]
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    sensors = [
        Gyroscope(
            np.array([-0.025, 0.025, 0.0]),
            identity,
            identity,
            0.2,
            _sensor_noise([2e-5] * 3),
            np.array([1.2e-5, -0.8e-5, 0.5e-5]),
        ),
        Magnetometer(
            np.array([0.0, -0.04, -0.12]),
            identity,
            identity,
            8e-4,
            _sensor_noise([80e-9] * 3),
            np.array([12e-9, -8e-9, 5e-9]),
        ),
        AutonomousStarTracker(
            np.array([0.0, 0.025, -0.14]),
            _mount([0.0, 0.0, -1.0]),
            identity,
            1.0,
            _sensor_noise([8e-6] * 3),
            np.zeros(3),
            fov_half_angle=np.deg2rad(25.0),
        ),
    ]
    # Six body-face coarse Sun sensors, two fine Sun heads, one nadir Earth head, GNSS, accelerometer
    face_offsets = [
        ([1, 0, 0], (0.05, 0.0, 0.0)),
        ([-1, 0, 0], (-0.05, 0.0, 0.0)),
        ([0, 1, 0], (0.0, 0.05, 0.0)),
        ([0, -1, 0], (0.0, -0.05, 0.0)),
        ([0, 0, 1], (0.0, 0.0, 0.15)),
        ([0, 0, -1], (0.0, 0.0, -0.15)),
    ]
    for axis, pos in face_offsets:
        sensors.append(
            CoarseSunSensor(
                np.array(pos, dtype=float),
                _mount(axis),
                identity,
                np.array([0.0, 0.0, 1.0]),
                1.0,
                1.0,
                2.5e-5,
                0.0,
                np.deg2rad(80.0),
            )
        )
    sensors.extend([
        FineSunSensor(
            np.array([0.03, 0.0, -0.14]),
            _mount([0.0, 0.0, -1.0]),
            identity,
            _sensor_noise([np.deg2rad(0.003)] * 2),
            np.zeros(2),
            np.deg2rad([35.0, 35.0]),
        ),
        FineSunSensor(
            np.array([-0.03, 0.0, -0.14]),
            _mount([0.0, 0.0, -1.0]),
            identity,
            _sensor_noise([np.deg2rad(0.003)] * 2),
            np.zeros(2),
            np.deg2rad([35.0, 35.0]),
        ),
        FineEarthSensor(
            np.array([0.0, 0.0, 0.14]),
            identity,
            identity,
            _sensor_noise([np.deg2rad(0.005)] * 2),
            np.zeros(2),
            np.deg2rad([30.0, 30.0]),
        ),
        GNSS(
            _sensor_noise([2.0, 2.0, 3.0, 0.015, 0.015, 0.02]),
            np.array([0.4, -0.3, 0.2, 0.002, -0.001, 0.0015]),
        ),
        Accelerometer(
            np.array([0.02, 0.02, -0.02]),
            identity,
            identity,
            2.0,
            _sensor_noise([100e-6] * 3),
            np.array([20e-6, -15e-6, 10e-6]),
        ),
    ])
    estimator = AttitudeMEKF(
        (0.9998, 0.01, -0.015, 0.02),
        (0.0022, -0.0017, 0.0018),
        np.diag([np.deg2rad(2.0) ** 2] * 3 + [np.deg2rad(0.02) ** 2] * 3),
        np.eye(3) * 1e-10,
    )
    att_ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.0001, kd=0.01),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    adcs_sm = ADCSStateMachine(
        initial="detumble",
        modes=[
            ADCSMode(
                "detumble",
                goal=NoGoal(),
                controller=BDot(gain=5e4),
                actuators={"Magnetorquer": True, "ReactionWheel": False},
            ),
            ADCSMode(
                "sun_point",
                goal=SunGoal(),
                controller=att_ctrl,
                sensors={"*": True},
                actuators={"ReactionWheel": True, "Magnetorquer": True},
            ),
            ADCSMode("nadir_point", goal=NadirGoal(), controller=att_ctrl),
            ADCSMode("coord_point", goal=coord_goal, controller=att_ctrl),
        ],
    )
    return ADCSSubsystem(
        reaction_wheels=wheels,
        magnetorquers=mtqs,
        sensors=sensors,
        estimator=estimator,
        N=1,
        state_machine=adcs_sm,
    )


def build_obc(coord_goal: CoordinateGoal) -> OBCSubsystem:
    """1-day OBC mission: 6h commissioning (sensors class-by-class + RWs) -> 18h alternating pointing."""
    hour = 3_600.0
    state_machine = OBCStateMachine(
        initial="commissioning",
        modes=[
            Mode(
                "commissioning",
                initial_submode="detumble_mag_gyro",
                bindings={"adcs": "detumble", "actuators": {"Magnetorquer": True, "ReactionWheel": False}},
                submodes=[
                    Mode(
                        "detumble_mag_gyro",
                        duration=hour,
                        bindings={"sensors": {"*": False, "Magnetometer": True, "Gyroscope": True}},
                    ),
                    Mode(
                        "detumble_css",
                        duration=hour,
                        bindings={"sensors": {"CoarseSunSensor": True}},
                    ),
                    Mode(
                        "detumble_fine_optical",
                        duration=hour,
                        bindings={"sensors": {"FineSunSensor": True, "FineEarthSensor": True}},
                    ),
                    Mode(
                        "detumble_star_tracker",
                        duration=hour,
                        bindings={"sensors": {"AutonomousStarTracker": True}},
                    ),
                    Mode(
                        "detumble_nav",
                        duration=hour,
                        bindings={"sensors": {"GNSS": True, "Accelerometer": True}},
                    ),
                    Mode(
                        "wheels_on",
                        duration=hour,
                        bindings={"actuators": {"Magnetorquer": True, "ReactionWheel": True}},
                    ),
                ],
            ),
            Mode(
                "operations",
                initial_submode="sun_point",
                bindings={"adcs": "sun_point"},
                submodes=[
                    Mode("sun_point", bindings={"adcs": "sun_point"}),
                    Mode("nadir_point", bindings={"adcs": "nadir_point"}),
                    Mode("coord_point", bindings={"adcs": ("coord_point", coord_goal)}),
                ],
            ),
        ],
        transitions=[
            Transition("commissioning.detumble_mag_gyro", "commissioning.detumble_css", Completion()),
            Transition("commissioning.detumble_css", "commissioning.detumble_fine_optical", Completion()),
            Transition("commissioning.detumble_fine_optical", "commissioning.detumble_star_tracker", Completion()),
            Transition("commissioning.detumble_star_tracker", "commissioning.detumble_nav", Completion()),
            Transition("commissioning.detumble_nav", "commissioning.wheels_on", Completion()),
            Transition("commissioning.wheels_on", "operations", Completion()),
            Transition("operations.*", "operations.nadir_point", Telecommand("TO_NADIR")),
            Transition("operations.*", "operations.coord_point", Telecommand("TO_COORD")),
            Transition("operations.*", "operations.sun_point", Telecommand("TO_SUN")),
        ],
        timeline=[
            (8.0 * hour, "TO_NADIR"),
            (10.0 * hour, "TO_COORD"),
            (12.0 * hour, "TO_SUN"),
            (14.0 * hour, "TO_NADIR"),
            (16.0 * hour, "TO_COORD"),
            (18.0 * hour, "TO_SUN"),
            (20.0 * hour, "TO_NADIR"),
            (22.0 * hour, "TO_COORD"),
        ],
    )
    return OBCSubsystem(state_machine=state_machine, N=1)


def main(show: bool = True) -> None:
    dt = 1.0
    tf = 86_400.0  # 1-day mission
    jd0 = 2_461_000.5

    coord_goal = CoordinateGoal(lat=15.0, lon=10.0)

    panels = [
        SatellitePanel((0.05, 0.0, 0.0), (0.0, np.pi / 2, 0.0), (0.3, 0.1)),
        SatellitePanel((-0.05, 0.0, 0.0), (0.0, -np.pi / 2, 0.0), (0.3, 0.1)),
        SatellitePanel((0.0, 0.05, 0.0), (-np.pi / 2, 0.0, 0.0), (0.1, 0.3)),
        SatellitePanel((0.0, -0.05, 0.0), (np.pi / 2, 0.0, 0.0), (0.1, 0.3)),
        SatellitePanel((0.0, 0.0, 0.15), (0.0, 0.0, 0.0), (0.1, 0.1)),
        SatellitePanel((0.0, 0.0, -0.15), (np.pi, 0.0, 0.0), (0.1, 0.1)),
    ]
    geometry = SatelliteGeometry(
        mass=12.0,
        inertia=np.diag((0.18, 0.09, 0.04)),
        panels=panels,
    )
    adcs = build_adcs(coord_goal)
    obc = build_obc(coord_goal)
    satellite = Satellite(geometry=geometry, adcs=adcs, obc=obc)

    environment = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
    dynamics = DynamicsConfig(forces=[], torques=[StaticGravityGradientModel(geometry)])

    state = State(
        attitude=AttitudeState(
            orientation=(1.0, 0.0, 0.0, 0.0),
            rates=(0.005, -0.004, 0.003),
        ),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 5_382.9, 5_382.9),
            julian_date=jd0,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )

    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=dt)),
        attitude=AttitudeSolver(RK4AttitudePropagator(dt=dt)),
        tf=tf,
        progress=True,
    )

    start = perf_counter()
    result = simulate(
        satellite,
        environment,
        dynamics,
        state,
        solver,
        backend=BACKEND,
        resultsformat=ResultsFormat(
            N=15,
            satellite_attitude=True,
            satellite_rate=True,
            satellite_position=True,
            satellite_velocity=True,
            satellite_wheel_momenta=True,
            commanded_magnetic_dipole=True,
            goal_attitude=True,
            estimated_attitude=True,
            estimated_rate=True,
            obc_mode=True,
            adcs_mode=True,
            adcs_goal=True,
        ),
    )
    elapsed = perf_counter() - start
    sat_res = result.satellites["sat_000"]
    print(f"1-day mission ({BACKEND}) | Elapsed: {elapsed:.3f} s | samples: {len(sat_res.times_s)}")

    if show:
        viewer(result, ephem=environment.ephemeris)
    plot(
        result,
        OBCModePlot(),
        ADCSModePlot(),
        BodyAngularRatePlot(),
        WheelMomentumPlot(),
        layout=(2, 2),
        title="1-Day Mission: 6h Commissioning & 18h Alternating Pointing",
        figure_kwargs={"figsize": (15, 9)},
        show=show,
    )
    import matplotlib.pyplot as plt

    _, err_ax = plt.subplots(figsize=(12, 5))
    for err_plot in (
        AbsolutePointingErrorPlot(option="magnitude", labels=("APE",), colors=("tab:blue",)),
        AbsoluteKnowledgeErrorQuaternionPlot(option="magnitude", labels=("AKE",), colors=("tab:orange",)),
        AttitudeControlErrorPlot(option="magnitude", labels=("ACE",), colors=("tab:green",)),
    ):
        err_plot.draw(err_ax, [result], "single")
    err_ax.set_title("Attitude Errors: APE, AKE & ACE")
    err_ax.legend(loc="upper right")
    if show:
        plt.show()


if __name__ == "__main__":
    main()
