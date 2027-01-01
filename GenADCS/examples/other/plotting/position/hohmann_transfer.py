"""Two-burn Hohmann transfer from 500 km to 1000 km LEO using thrusters and telecommands.

Demonstrates:
  - Continuous prograde pointing via ``ADCSStateMachine`` (``VelocityGoal`` + reaction wheels).
  - Firing a ``Thruster`` at perigee and apogee via ``OBCStateMachine`` ``Telecommand``s.
  - Visualizing the transfer ellipse and circularized orbit in Godot and matplotlib.

Run from the repository root:
    venv/bin/python GenADCS/examples/other/plotting/position/hohmann_transfer.py
"""

import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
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
    Thruster,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    Telecommand,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import VelocityGoal
from GenADCS.backends.shared.plotting import (
    AltitudePlot,
    ForcePlot,
    OBCModePlot,
    VelocityPlot,
    plot,
)
from GenADCS.backends.shared.viewer import viewer

BACKEND = "Python"  # "Python", "C", or "Rust"


def main(backend: str = BACKEND, show: bool = True):
    earth = Earth()
    mu = earth.gravitational_parameter
    r1 = 6_878_137.0  # 500 km circular LEO
    r2 = 7_378_137.0  # 1000 km target circular LEO
    v1 = math.sqrt(mu / r1)

    # Hohmann transfer parameters.
    a_tr = 0.5 * (r1 + r2)
    v_p = math.sqrt(mu * (2.0 / r1 - 1.0 / a_tr))
    v_a = math.sqrt(mu * (2.0 / r2 - 1.0 / a_tr))
    v2 = math.sqrt(mu / r2)
    dv1 = v_p - v1
    dv2 = v2 - v_a
    t_transfer = math.pi * math.sqrt(a_tr ** 3 / mu)

    mass = 12.0
    thrust = 20.0
    dt_b1 = mass * dv1 / thrust
    dt_b2 = mass * dv2 / thrust

    # Center the two finite burns at perigee and apogee (half a transfer orbit apart).
    t_b1_start = 600.0
    t_b1_end = t_b1_start + dt_b1
    t_b2_start = (t_b1_start + 0.5 * dt_b1) + t_transfer - 0.5 * dt_b2
    t_b2_end = t_b2_start + dt_b2
    # Include ~1 full orbit at the target 1000 km altitude. A whole number of
    # 1 s steps keeps the final state in the result.
    tf = float(math.ceil(t_b2_end + 6_500.0))

    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-3, 0.2, 1.0, name="rw_x"),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-3, 0.2, 1.0, name="rw_y"),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-3, 0.2, 1.0, name="rw_z"),
    ]
    # VelocityGoal aligns body +Z with inertial velocity, so orient thruster along +Z.
    thruster = Thruster(
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 1.0),
        thrust=thrust,
        isp=220.0,
        misalignment=(0.0, 0.0, 0.0),
        noise=0.0,
        bias=0.0,
        enabled=False,
        name="main_thruster",
    )
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.5, kd=1.4),
        allocator=L2Allocator(),
    )
    adcs_sm = ADCSStateMachine(
        modes=[ADCSMode("PROGRADE", goal=VelocityGoal(), controller=controller)],
        initial="PROGRADE",
    )
    obc_sm = OBCStateMachine(
        modes=[
            Mode("COAST", bindings={"adcs": "PROGRADE", "actuators": {"main_thruster": False}}),
            Mode("BURN_1", bindings={"adcs": "PROGRADE", "actuators": {"main_thruster": True}}),
            Mode("BURN_2", bindings={"adcs": "PROGRADE", "actuators": {"main_thruster": True}}),
        ],
        initial="COAST",
        transitions=[
            Transition("COAST", "BURN_1", trigger=Telecommand("START_BURN_1", actuators={"main_thruster": True})),
            Transition("BURN_1", "COAST", trigger=Telecommand("END_BURN_1", actuators={"main_thruster": False})),
            Transition("COAST", "BURN_2", trigger=Telecommand("START_BURN_2", actuators={"main_thruster": True})),
            Transition("BURN_2", "COAST", trigger=Telecommand("END_BURN_2", actuators={"main_thruster": False})),
        ],
        timeline=[
            (t_b1_start, "START_BURN_1"),
            (t_b1_end, "END_BURN_1"),
            (t_b2_start, "START_BURN_2"),
            (t_b2_end, "END_BURN_2"),
        ],
    )

    satellite = Satellite(
        geometry=SatelliteGeometry(
            mass=mass,
            inertia=np.diag((0.13, 0.10, 0.05)),
            panels=[],
        ),
        adcs=ADCSSubsystem(
            reaction_wheels=wheels,
            thrusters=[thruster],
            state_machine=adcs_sm,
            N=1,
        ),
        obc=OBCSubsystem(state_machine=obc_sm, N=1),
    )

    environment = Environment(planetary_body=earth, ephemeris=DE421())
    dynamics = DynamicsConfig(forces=[], torques=[])

    # Initial velocity is +Y GCRS; rotate -90 deg about +X to align body +Z with +Y.
    q0 = np.array([math.cos(math.pi / 4.0), -math.sin(math.pi / 4.0), 0.0, 0.0], dtype=float)
    state = State(
        attitude=AttitudeState(orientation=q0, rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(r1, 0.0, 0.0),
            velocity=(0.0, v1, 0.0),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )

    solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=tf, progress=True)
    result = simulate(
        satellite,
        environment,
        dynamics,
        state,
        solver,
        backend=backend,
        resultsformat=ResultsFormat(
            N=1,
            satellite_position=True,
            satellite_velocity=True,
            satellite_attitude=True,
            satellite_rate=True,
            total_force=True,
            obc_mode=True,
        ),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    )

    sat = result.satellites["sat_000"]
    pos = np.asarray(sat.satellite_position)
    vel = np.asarray(sat.satellite_velocity)
    r_mag = np.linalg.norm(pos, axis=1)
    v_mag = np.linalg.norm(vel, axis=1)
    sma = 1.0 / (2.0 / r_mag - (v_mag ** 2) / mu)
    print(f"[{backend}] Initial SMA: {sma[0] / 1000.0:.2f} km | Final SMA: {sma[-1] / 1000.0:.2f} km (target {r2 / 1000.0:.2f} km)")

    if show:
        viewer(result, ephem=environment.ephemeris)

    plot(
        result,
        OBCModePlot(),
        ForcePlot(),
        AltitudePlot(),
        VelocityPlot(),
        layout=(2, 2),
        title=f"Hohmann Transfer 500 km -> 1000 km ({backend})",
        figure_kwargs={"figsize": (14, 9)},
        show=show,
    )
    if show:
        plt.show()
    return result


if __name__ == "__main__":
    main()
