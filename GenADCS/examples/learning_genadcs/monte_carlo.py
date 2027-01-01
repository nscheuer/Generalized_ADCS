"""Learning GenADCS: parallel Monte Carlo simulations for a multi-satellite fleet.

Runs a 24-trial constellation Monte Carlo ensemble across two distinct
spacecraft—each with its own hardware, OBCStateMachine, ADCSStateMachine, and
MCConfig—and optionally saves four ensemble visualization figures.

Run from the repository root:
    python GenADCS/examples/learning_genadcs/monte_carlo.py [Python|C|Rust] [--save DIR] [--show]
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib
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
    MCConfig,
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
    simulate_mc,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    After,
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
from GenADCS.backends.shared.plotting import (
    AngularMagnitudePlot,
    BodyAngularRatePlot,
    OBCModePlot,
    plot,
)


def random_small_angle_quaternion(
    rng: np.random.Generator, max_angle_deg: float = 35.0
) -> np.ndarray:
    """Draw a unit Hamilton quaternion (w, x, y, z) within +/-max_angle_deg of identity."""
    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis)
    angle = np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg))
    half = 0.5 * angle
    return np.array([np.cos(half), *(np.sin(half) * axis)], dtype=float)


def build_constellation() -> tuple[list[Satellite], Environment, list[DynamicsConfig], list[State]]:
    """Construct two spacecraft with independent OBC and ADCS state machines."""
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    # --- sat_000: reaction-wheel nadir imager (coarse acquire -> fine nadir) ---
    geom_0 = SatelliteGeometry(mass=14.0, inertia=np.diag((0.16, 0.14, 0.10)), panels=[])
    wheels_0 = [ReactionWheel((0.0, 0.0, 0.0), a, 1e-3, 0.0035, 0.10) for a in axes]
    coarse_ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.004, kd=0.035),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    fine_ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.014, kd=0.090),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    sat_0 = Satellite(
        geometry=geom_0,
        adcs=ADCSSubsystem(
            reaction_wheels=wheels_0,
            state_machine=ADCSStateMachine(
                initial="acquire",
                modes=[
                    ADCSMode("acquire", goal=NadirGoal(), controller=coarse_ctrl),
                    ADCSMode("nadir", goal=NadirGoal(), controller=fine_ctrl),
                ],
            ),
        ),
        obc=OBCSubsystem(
            state_machine=OBCStateMachine(
                initial="acquire",
                modes=[
                    Mode("acquire", bindings={"adcs": "acquire"}),
                    Mode("nadir_ops", bindings={"adcs": "nadir"}),
                ],
                transitions=[
                    Transition("acquire", "nadir_ops", RateBelow(0.010)),
                    Transition("acquire", "nadir_ops", After(90.0)),
                ],
            ),
        ),
    )

    # --- sat_001: magnetorquer + reaction-wheel spacecraft (checkout -> BDot -> Sun) ---
    geom_1 = SatelliteGeometry(mass=10.0, inertia=np.diag((0.12, 0.10, 0.07)), panels=[])
    wheels_1 = [ReactionWheel((0.0, 0.0, 0.0), a, 1e-3, 0.006, 0.08) for a in axes]
    mtqs_1 = [Magnetorquer((0.0, 0.0, 0.0), a, 3.0) for a in axes]
    mag_1 = Magnetometer(
        position=np.zeros(3),
        orientation=identity,
        misalignment=identity,
        saturation_value=1.0,
        noise=1e-16 * np.eye(3),
        bias=np.zeros(3),
    )
    sun_ctrl = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.012, kd=0.090),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    sat_1 = Satellite(
        geometry=geom_1,
        adcs=ADCSSubsystem(
            reaction_wheels=wheels_1,
            magnetorquers=mtqs_1,
            sensors=[mag_1],
            state_machine=ADCSStateMachine(
                initial="detumble",
                modes=[
                    ADCSMode(
                        "detumble",
                        goal=NoGoal(),
                        controller=BDot(gain=8e4),
                        actuators={"reaction_wheels": False, "magnetorquers": True},
                    ),
                    ADCSMode(
                        "sun_point",
                        goal=SunGoal(),
                        controller=sun_ctrl,
                        actuators={"reaction_wheels": True, "magnetorquers": False},
                    ),
                ],
            ),
        ),
        obc=OBCSubsystem(
            state_machine=OBCStateMachine(
                initial="checkout",
                modes=[
                    Mode("checkout", bindings={"adcs": "detumble", "actuators": {"*": False}}),
                    Mode("detumble", bindings={"adcs": "detumble"}),
                    Mode("sun_point", bindings={"adcs": "sun_point"}),
                ],
                transitions=[
                    Transition("checkout", "detumble", After(25.0)),
                    Transition("detumble", "sun_point", After(95.0)),
                ],
            ),
        ),
    )

    environment = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
    dynamics = [DynamicsConfig(forces=[], torques=[]), DynamicsConfig(forces=[], torques=[])]

    orbit_0 = OrbitalState.from_cartesian(
        position=(6_878_137.0, 0.0, 0.0),
        velocity=(0.0, 1_329.0, 7_496.0),
        julian_date=2_461_000.5,
    )
    orbit_1 = OrbitalState.from_cartesian(
        position=(0.0, 6_878_137.0, 0.0),
        velocity=(-1_329.0, 0.0, 7_496.0),
        julian_date=2_461_000.5,
    )
    states = [
        State(
            attitude=AttitudeState(orientation=identity, rates=(0.04, -0.03, 0.02)),
            orbit=orbit_0,
            internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
        ),
        State(
            attitude=AttitudeState(orientation=identity, rates=(0.05, -0.04, 0.035)),
            orbit=orbit_1,
            internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
        ),
    ]
    return [sat_0, sat_1], environment, dynamics, states


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", nargs="?", default="Python", choices=("Python", "C", "Rust"))
    parser.add_argument("--save", type=Path, default=None, help="directory for PNG figures")
    parser.add_argument("--show", action="store_true", help="display figures interactively")
    args = parser.parse_args()

    if not args.show:
        matplotlib.use("Agg")
        warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")

    import matplotlib.pyplot as plt

    satellites, environment, dynamics, states = build_constellation()
    base_j0 = satellites[0].geometry.inertia
    base_j1 = satellites[1].geometry.inertia

    # Independent per-satellite randomization configurations
    cfg_0 = MCConfig(
        q=lambda rng: random_small_angle_quaternion(rng, max_angle_deg=35.0),
        w=lambda rng: rng.uniform(-0.05, 0.05, size=3),
        inertia=lambda rng: base_j0 * rng.uniform(0.88, 1.12, size=3),
    )
    cfg_1 = MCConfig(
        q=lambda rng: random_small_angle_quaternion(rng, max_angle_deg=45.0),
        w=lambda rng: rng.uniform(0.035, 0.075, size=3) * rng.choice([-1.0, 1.0], size=3),
        mass=lambda rng: rng.uniform(9.0, 11.0),
        inertia=lambda rng: base_j1 * rng.uniform(0.90, 1.10, size=3),
    )

    solver = Solver(
        orbital=OrbitalSolver(KeplerianOrbitalPropagator(dt=1.0)),
        attitude=AttitudeSolver(RK4AttitudePropagator(dt=1.0)),
        tf=240.0,
        progress=False,
    )

    # 1. Ensemble execution
    mc = simulate_mc(
        satellites,
        environment,
        dynamics,
        states,
        solver,
        [cfg_0, cfg_1],
        n_runs=24,
        backend=args.backend,
        seed=42,
        resultsformat=ResultsFormat(N=2, obc_mode=True, adcs_mode=True, satellite_rate=True),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    )

    # Slice all runs for each satellite to compute final rate statistics
    sat0_final_rates = [np.linalg.norm(s.satellite_rate[-1]) for s in mc.satellite("sat_000")]
    sat1_final_rates = [np.linalg.norm(s.satellite_rate[-1]) for s in mc.satellite("sat_001")]
    print(
        f"{mc.backend}: {len(mc)} runs, failures={mc.failures}, "
        f"sat_000 final |w| mean={np.mean(sat0_final_rates):.5f} rad/s, "
        f"sat_001 final |w| mean={np.mean(sat1_final_rates):.5f} rad/s"
    )

    if args.save is None and not args.show:
        return

    if args.save is not None:
        args.save.mkdir(parents=True, exist_ok=True)

    # 2. Indexing into a single trial and one constellation member (sat_001)
    fig_idx, _ = plot(
        mc["run_000"],
        AngularMagnitudePlot(
            satellite="sat_001",
            title="sat_001 |ω| (run_000)",
            colors=("#1f77b4",),
        ),
        OBCModePlot(satellite="sat_001", title="sat_001 OBC mode timeline (run_000)"),
        layout=(1, 2),
        figure_kwargs={"figsize": (11, 4.2)},
        show=args.show,
    )
    if args.save is not None:
        fig_idx.savefig(args.save / "mc_indexing.png", dpi=150)
    if not args.show:
        plt.close(fig_idx)

    # 3. Ensemble modes across all 24 runs: spaghetti, 1sigma, and 10-90
    xyz_colors = ("#1f77b4", "#ff7f0e", "#2ca02c")
    ensemble_views = (
        ("spaghetti", "mc_spaghetti.png"),
        ("1sigma", "mc_1sigma.png"),
        ("10-90", "mc_10_90.png"),
    )
    for mode, filename in ensemble_views:
        fig, _ = plot(
            mc,
            BodyAngularRatePlot(
                satellite="sat_000",
                title=f"sat_000 body rates ({mode})",
                colors=xyz_colors,
            ),
            AngularMagnitudePlot(
                satellite="sat_001",
                title=f"sat_001 |ω| ({mode})",
                colors=("#1f77b4",),
            ),
            mode=mode,
            layout=(1, 2),
            figure_kwargs={"figsize": (11, 4.2)},
            show=args.show,
        )
        if args.save is not None:
            fig.savefig(args.save / filename, dpi=150)
        if not args.show:
            plt.close(fig)


if __name__ == "__main__":
    main()
