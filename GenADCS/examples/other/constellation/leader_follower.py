"""Two-satellite leader-follower formation demonstrating differential aerodynamic drag.

Both spacecraft have an elongated 0.1 x 0.5 x 2.0 m geometry with a large
1.0 m^2 (+Z) face and a small 0.05 m^2 (+X) face:
  - ``sat_000`` (leader) holds ``VelocityGoal`` (large 1.0 m^2 face into the wind -> high drag).
  - ``sat_001`` (follower) holds ``NadirGoal`` (small 0.05 m^2 face into the wind -> low drag).

Because the leader experiences ~20x more drag, it loses orbital energy faster
and drops ~10 km in altitude over 4 hours while the follower stays near 300 km.

Run from the repository root:
    venv/bin/python GenADCS/examples/other/constellation/leader_follower.py
"""

import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    NRLMSISE00,
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    WheelMomentumState,
    simulate_constellation,
)
from GenADCS.backends.python.dynamics import ProjectedAreaDragForceModel
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal, VelocityGoal
from GenADCS.backends.shared.plotting import AltitudePlot, ForcePlot, plot
from GenADCS.backends.shared.viewer import viewer


BACKEND = "C"  # "Python", "C", or "Rust"


def main(backend: str = BACKEND, show: bool = True):
    earth = Earth()
    mu = earth.gravitational_parameter
    r0 = 6_378_137.0 + 300_000.0  # 300 km circular LEO
    v0 = math.sqrt(mu / r0)
    separation_m = 40.0
    dtheta = -separation_m / r0  # follower 40 m behind leader along-track

    # Elongated 0.1 x 0.5 x 2.0 m spacecraft:
    #   +Z / -Z faces: 0.5 x 2.0 = 1.0 m^2 (large drag area)
    #   +X / -X faces: 0.5 x 0.1 = 0.05 m^2 (small drag area, 20x smaller)
    #   +Y / -Y faces: 2.0 x 0.1 = 0.20 m^2
    geometry = SatelliteGeometry(
        mass=4.0,
        inertia=np.diag((0.5, 0.5, 0.1)),
        panels=[
            SatellitePanel(position=(1.0, 0.0, 0.0), orientation=(0.0, math.pi / 2, 0.0), dimensions=(0.1, 0.5), cd=2.2),
            SatellitePanel(position=(-1.0, 0.0, 0.0), orientation=(0.0, -math.pi / 2, 0.0), dimensions=(0.1, 0.5), cd=2.2),
            SatellitePanel(position=(0.0, 0.25, 0.0), orientation=(-math.pi / 2, 0.0, 0.0), dimensions=(2.0, 0.1), cd=2.2),
            SatellitePanel(position=(0.0, -0.25, 0.0), orientation=(math.pi / 2, 0.0, 0.0), dimensions=(2.0, 0.1), cd=2.2),
            SatellitePanel(position=(0.0, 0.0, 0.05), orientation=(0.0, 0.0, 0.0), dimensions=(2.0, 0.5), cd=2.2),
            SatellitePanel(position=(0.0, 0.0, -0.05), orientation=(math.pi, 0.0, 0.0), dimensions=(2.0, 0.5), cd=2.2),
        ],
    )
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-3, 0.2, 1.0, name="rw_x"),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-3, 0.2, 1.0, name="rw_y"),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-3, 0.2, 1.0, name="rw_z"),
    ]
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.1, kd=0.4),
        allocator=L2Allocator(),
    )

    leader = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(
            reaction_wheels=wheels,
            state_machine=ADCSStateMachine(
                modes=[ADCSMode("HIGH_DRAG", goal=VelocityGoal(), controller=controller)],
                initial="HIGH_DRAG",
            ),
            N=1,
        ),
    )
    follower = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(
            reaction_wheels=wheels,
            state_machine=ADCSStateMachine(
                modes=[ADCSMode("LOW_DRAG", goal=NadirGoal(), controller=controller)],
                initial="LOW_DRAG",
            ),
            N=1,
        ),
    )

    environment = Environment(
        planetary_body=earth,
        ephemeris=DE421(),
        atmosphere=NRLMSISE00(),
    )
    dynamics = DynamicsConfig(
        forces=[ProjectedAreaDragForceModel(geometry)],
        torques=[],
    )

    # Leader starts with body +Z (1.0 m^2 face) aligned with +Y velocity.
    q_vel = np.array([math.cos(math.pi / 4.0), -math.sin(math.pi / 4.0), 0.0, 0.0], dtype=float)
    leader_state = State(
        attitude=AttitudeState(orientation=q_vel, rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(r0, 0.0, 0.0),
            velocity=(0.0, v0, 0.0),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    follower_state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(r0 * math.cos(dtheta), r0 * math.sin(dtheta), 0.0),
            velocity=(-v0 * math.sin(dtheta), v0 * math.cos(dtheta), 0.0),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )

    solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=14_400.0, progress=True)
    result = simulate_constellation(
        [leader, follower],
        environment,
        dynamics,
        [leader_state, follower_state],
        solver,
        backend=backend,
        resultsformat=ResultsFormat(
            N=10,
            satellite_position=True,
            satellite_velocity=True,
            satellite_attitude=True,
            satellite_rate=True,
            aerodynamic_force=True,
            total_force=True,
        ),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    )

    p0 = np.asarray(result.satellites["sat_000"].satellite_position)
    p1 = np.asarray(result.satellites["sat_001"].satellite_position)
    alt0 = (np.linalg.norm(p0, axis=1) - 6_378_137.0) / 1000.0
    alt1 = (np.linalg.norm(p1, axis=1) - 6_378_137.0) / 1000.0
    sep = np.linalg.norm(p0 - p1, axis=1)
    print(f"Leader   alt: {alt0[0]:.3f} -> {alt0[-1]:.3f} km (delta {alt0[-1] - alt0[0]:+.3f} km)")
    print(f"Follower alt: {alt1[0]:.3f} -> {alt1[-1]:.3f} km (delta {alt1[-1] - alt1[0]:+.3f} km)")
    print(f"Separation:   {sep[0]:.1f} -> {sep[-1]:.1f} m")

    if show:
        viewer(result, ephem=environment.ephemeris, model="mms")

    plot(
        result,
        AltitudePlot(),
        ForcePlot(),
        layout=(1, 2),
        title="Differential Drag: High-Area Leader vs Low-Area Follower",
        figure_kwargs={"figsize": (13, 5)},
        show=show,
    )
    if show:
        plt.show()
    return result


if __name__ == "__main__":
    main()
