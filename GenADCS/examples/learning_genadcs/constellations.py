"""Learning GenADCS: simulating a heterogeneous constellation in one call.

Three distinct spacecraft propagate together at a common UTC epoch:
  - sat_000: 3U magnetorquer B-dot detumbler (0 reaction wheels, ADCS N=4)
  - sat_001: 6U three-wheel Sun pointer (3 orthogonal wheels, ADCS N=2)
  - sat_002: 12U four-wheel spacecraft whose OBC state machine detumbles first,
             then switches to nadir pointing once RateBelow(0.035) (4 wheels, N=1)

Run from the repository root:
    python GenADCS/examples/learning_genadcs/constellations.py [Python|C|Rust]
"""
import sys

import numpy as np

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    Magnetorquer,
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate_constellation,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    BDot,
    L2Allocator,
    Mode,
    MRPFeedbackLinearized,
    OBCStateMachine,
    OBCSubsystem,
    Passthrough,
    RateBelow,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal, NoGoal, SunGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

backend = sys.argv[1] if len(sys.argv) > 1 else "Python"  # "Python", "C" or "Rust"
EPOCH_JD = 2_461_000.5
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
AXES_3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

# --- sat_000: 3U magnetorquer B-dot detumbler (0 reaction wheels) ------------
mtq_3u = [Magnetorquer((0.0, 0.0, 0.0), axis, max_dipole=0.2) for axis in AXES_3]
mag_0 = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1e-3, 1e-16 * np.eye(3), np.zeros(3))
sat_0 = Satellite(
    geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.035, 0.035, 0.008)), panels=[]),
    adcs=ADCSSubsystem(
        magnetorquers=mtq_3u,
        sensors=[mag_0],
        N=4,
        state_machine=ADCSStateMachine(
            initial="detumble",
            modes=[ADCSMode("detumble", goal=NoGoal(), controller=BDot(gain=3e4))],
        ),
    ),
)

# --- sat_001: 6U three-wheel Sun pointer -------------------------------------
wheels_3 = [ReactionWheel((0.0, 0.0, 0.0), axis, 5e-4, 0.005, 0.03) for axis in AXES_3]
sun_ctrl = AttitudeController(
    feedback=MRPFeedbackLinearized(kp=0.03, kd=0.25),
    feedforward=Passthrough(),
    allocator=L2Allocator(),
)
sat_1 = Satellite(
    geometry=SatelliteGeometry(mass=10.0, inertia=np.diag((0.12, 0.10, 0.06)), panels=[]),
    adcs=ADCSSubsystem(
        reaction_wheels=wheels_3,
        N=2,
        state_machine=ADCSStateMachine(
            initial="sun",
            modes=[ADCSMode("sun", goal=SunGoal(), controller=sun_ctrl)],
        ),
    ),
)

# --- sat_002: 12U four-wheel pyramid + OBC detumble -> nadir transition ------
pyramid = np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1]], dtype=float)
pyramid /= np.linalg.norm(pyramid, axis=1)[:, None]
wheels_4 = [ReactionWheel((0.0, 0.0, 0.0), tuple(a), 1e-3, 0.01, 0.05) for a in pyramid]
mtq_12u = [Magnetorquer((0.0, 0.0, 0.0), axis, max_dipole=1.5) for axis in AXES_3]
mag_2 = Magnetometer(np.zeros(3), IDENTITY, IDENTITY, 1e-3, 1e-16 * np.eye(3), np.zeros(3))
nadir_ctrl = AttitudeController(
    feedback=MRPFeedbackLinearized(kp=0.06, kd=0.45),
    feedforward=Passthrough(),
    allocator=L2Allocator(),
)
sat_2 = Satellite(
    geometry=SatelliteGeometry(mass=16.0, inertia=np.diag((0.24, 0.20, 0.14)), panels=[]),
    adcs=ADCSSubsystem(
        reaction_wheels=wheels_4,
        magnetorquers=mtq_12u,
        sensors=[mag_2],
        N=1,
        state_machine=ADCSStateMachine(
            initial="detumble",
            modes=[
                ADCSMode("detumble", goal=NoGoal(), controller=BDot(gain=1e5),
                         actuators={"reaction_wheels": False, "magnetorquers": True}),
                ADCSMode("nadir", goal=NadirGoal(), controller=nadir_ctrl,
                         actuators={"reaction_wheels": True, "magnetorquers": False}),
            ],
        ),
    ),
    obc=OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="detumble",
            modes=[
                Mode("detumble", bindings={"adcs": "detumble"}),
                Mode("nadir", bindings={"adcs": "nadir"}),
            ],
            transitions=[Transition("detumble", "nadir", RateBelow(0.035))],
        ),
    ),
)

# --- Shared environment, broadcast dynamics, distinct orbits at EPOCH_JD -----
environment = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
dynamics = DynamicsConfig(forces=[], torques=[])  # single instance broadcast to all 3 satellites

states = [
    State(  # sat_000: 500 km, ~52 deg inclination, tumbling
        attitude=AttitudeState(orientation=IDENTITY, rates=(0.08, -0.06, 0.05)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0), velocity=(0.0, 4_687.0, 5_998.0), julian_date=EPOCH_JD,
        ),
    ),
    State(  # sat_001: 600 km, near-polar orbit, starting at rest away from Sun
        attitude=AttitudeState(orientation=IDENTITY, rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(0.0, 6_978_137.0, 0.0), velocity=(-1_005.0, 0.0, 7_492.0), julian_date=EPOCH_JD,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    ),
    State(  # sat_002: 550 km polar orbit, moderate tumble before nadir acquisition
        attitude=AttitudeState(orientation=IDENTITY, rates=(0.032, -0.022, 0.015)),
        orbit=OrbitalState.from_cartesian(
            position=(6_928_137.0, 0.0, 0.0), velocity=(0.0, 660.0, 7_558.0), julian_date=EPOCH_JD,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(4)),
    ),
]

solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=1_200.0, progress=False)
result = simulate_constellation(
    [sat_0, sat_1, sat_2],
    environment,
    dynamics,
    states,
    solver,
    backend=backend,
    seed=42,
    onboard_inputs=OnboardInputs(
        attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
    ),
    resultsformat=ResultsFormat(
        N=4, satellite_rate=True, satellite_wheel_momenta=True, goal_attitude=True, adcs_mode=True
    ),
)

def pointing_err_deg(sat_res) -> float:
    dot = abs(float(sat_res.satellite_attitude[-1] @ sat_res.goal_attitude[-1]))
    return float(np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))

r0, r1, r2 = (result.satellites[k] for k in ("sat_000", "sat_001", "sat_002"))
rate0 = np.linalg.norm(r0.satellite_rate, axis=1)
switch_idx = int(np.argmax(r2.adcs_mode.ravel() == 1))
print(f"{result.backend}: {len(result.satellites)} satellites, {len(r0.times_s)} samples each")
print(f"  sat_000 (0 wheels {r0.satellite_wheel_momenta.shape}): rate {rate0[0]:.4f} -> {rate0[-1]:.4f} rad/s")
print(f"  sat_001 (3 wheels {r1.satellite_wheel_momenta.shape}): final Sun pointing error {pointing_err_deg(r1):.2f} deg")
print(
    f"  sat_002 (4 wheels {r2.satellite_wheel_momenta.shape}): "
    f"OBC -> nadir at t = {r2.times_s[switch_idx]:.0f} s, final error {pointing_err_deg(r2):.2f} deg"
)
