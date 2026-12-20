"""Learning GenADCS: OBC and ADCS state machines.

The OBC runs the mission: a short checkout, then detumbling until either a
telecommand or low body rate in sunlight (`RateBelow(...) & ~InEclipse()`) moves
the spacecraft to nominal Sun pointing, with a downlink mode whenever a ground
station is in view in sunlight (`in_view & ~InEclipse()`). FDIR drops it into
safe mode if the body rate ever exceeds 0.5 rad/s. It also exports the OBC
state machine as a PlantUML (`.puml`) diagram.

Run from the repository root:
    python GenADCS/examples/learning_genadcs/state_machines.py [Python|C|Rust]
"""
import sys
from pathlib import Path

import numpy as np

from GenADCS import (
    ADCSSubsystem,
    AttitudeSolver,
    AttitudeState,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    KeplerianOrbitalPropagator,
    Magnetorquer,
    OnboardInputs,
    OrbitalSolver,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    RK4AttitudePropagator,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    FDIR,
    ADCSMode,
    ADCSStateMachine,
    After,
    AngularRateMonitor,
    AttitudeController,
    BDot,
    InEclipse,
    InFOV,
    L2Allocator,
    Mode,
    MRPFeedbackLinearized,
    OBCStateMachine,
    OBCSubsystem,
    Passthrough,
    RateBelow,
    Telecommand,
    Transition,
    WheelAbove,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import CoordinateGoal, NoGoal, SunGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

backend = sys.argv[1] if len(sys.argv) > 1 else "Python"  # "Python", "C" or "Rust"
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])

# --- Hardware ---------------------------------------------------------------
geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[])
axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
wheels = [ReactionWheel((0.0, 0.0, 0.0), a, 1e-3, 0.01, 0.05) for a in axes]
magnetorquers = [Magnetorquer((0.0, 0.0, 0.0), a, 0.5) for a in axes]
magnetometer = Magnetometer(
    position=np.zeros(3), orientation=IDENTITY, misalignment=IDENTITY,
    saturation_value=1.0, noise=1e-16 * np.eye(3), bias=np.zeros(3),
)
pointing = AttitudeController(
    feedback=MRPFeedbackLinearized(kp=0.05, kd=0.4),
    feedforward=Passthrough(),
    allocator=L2Allocator(),
)
ground_station = CoordinateGoal(lat=78.2, lon=15.4)  # Svalbard

# --- ADCS state machine: how to point ----------------------------------------
adcs = ADCSSubsystem(
    reaction_wheels=wheels,
    magnetorquers=magnetorquers,
    sensors=[magnetometer],
    state_machine=ADCSStateMachine(
        initial="detumble",
        modes=[
            ADCSMode("detumble", goal=NoGoal(), controller=BDot(gain=5e4),
                     actuators={"reaction_wheels": False, "magnetorquers": True}),
            ADCSMode("sun_point", goal=SunGoal(), controller=pointing,
                     actuators={"*": True}),
            ADCSMode("downlink", goal=ground_station, controller=pointing),
            ADCSMode("safe", goal=NoGoal(), controller=BDot(gain=5e4),
                     actuators={"reaction_wheels": False, "magnetorquers": True}),
        ],
    ),
)

# --- OBC state machine: what the mission is doing ----------------------------
in_view = InFOV(lat=78.2, lon=15.4, max_off_nadir_deg=60.0)
obc = OBCSubsystem(
    state_machine=OBCStateMachine(
        initial="checkout",
        modes=[
            Mode("checkout", bindings={"adcs": "detumble", "actuators": {"*": False}}),
            Mode("detumble", bindings={"adcs": "detumble"}),
            Mode("nominal", initial_submode="sun_point", submodes=[
                Mode("sun_point", bindings={"adcs": "sun_point"}),
                Mode("downlink", bindings={"adcs": "downlink"}),
            ]),
            Mode("safe_mode", bindings={"adcs": "safe"}),
        ],
        transitions=[
            Transition("checkout", "detumble", After(300.0)),
            Transition("detumble", "nominal", Telecommand("ENTER_NOMINAL")),
            Transition("detumble", "nominal", RateBelow(0.015) & ~InEclipse()),
            Transition("nominal.sun_point", "nominal.downlink", in_view & ~InEclipse()),
            Transition("nominal.downlink", "nominal.sun_point", ~in_view | InEclipse()),
            Transition("nominal.*", "detumble", WheelAbove(0.5)),
            Transition("*", "safe_mode", Telecommand("ENTER_SAFE")),
        ],
    ),
    fdir=FDIR(monitors=[AngularRateMonitor(max_rate=0.5)], safe_mode="safe_mode"),
    timeline=[(2_400.0, "ENTER_NOMINAL")],
)
puml_path = Path(__file__).with_suffix(".puml")
obc.export_puml(puml_path, title="Learning GenADCS OBC State Machine")
print(f"Exported OBC state machine diagram to {puml_path}")
satellite = Satellite(geometry=geometry, adcs=adcs, obc=obc)

# --- Run -----------------------------------------------------------------
environment = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
dynamics = DynamicsConfig(forces=[], torques=[])
initial = State(
    attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.05, -0.04, 0.03)),
    orbit=OrbitalState.from_cartesian(
        position=(6_878_137.0, 0.0, 0.0),
        velocity=(0.0, 1_329.0, 7_496.0),  # about 80° inclination
        julian_date=2_461_000.5,
    ),
    internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
)
dt = 0.5
solver = Solver(
    orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=dt)),
    attitude=AttitudeSolver(RK4AttitudePropagator(dt=dt)),
    tf=17_040.0,  # about three 5677 s orbits, on the 10 s recording grid
)
result = simulate(
    satellite, environment, dynamics, initial, solver, backend=backend,
    resultsformat=ResultsFormat(N=20, obc_mode=True, adcs_mode=True, satellite_rate=True),
    onboard_inputs=OnboardInputs(
        attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
    ),
)

# --- Print every mode change ---------------------------------------------
run = result.satellites["sat_000"]
obc_modes = ["checkout", "detumble", "nominal.sun_point", "nominal.downlink", "safe_mode"]
adcs_modes = ["detumble", "sun_point", "downlink", "safe"]
obc_ids = run.obc_mode.astype(int).ravel()
adcs_ids = run.adcs_mode.astype(int).ravel()
print(f"{result.backend}: mode changes")
for i in range(len(obc_ids)):
    if i == 0 or obc_ids[i] != obc_ids[i - 1] or adcs_ids[i] != adcs_ids[i - 1]:
        print(f"  t = {run.times_s[i]:7.0f} s   OBC {obc_modes[obc_ids[i]]:<18} ADCS {adcs_modes[adcs_ids[i]]}")
