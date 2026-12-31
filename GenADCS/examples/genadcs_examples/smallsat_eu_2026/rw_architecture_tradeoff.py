"""SmallSat EU 2026 example: Reaction Wheel Architecture Tradeoff (Rust backend).

Compares 3+0 (MTQ-only), 3+1 (MTQ + 1 RW), and 3+3 (MTQ + 3 RW) actuator
architectures using identical 100-trial Monte Carlo studies with the same
LP-allocated PD controller over a 1000-second horizon.
"""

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
    MCConfig,
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    WheelMomentumState,
    simulate_mc,
)
from GenADCS.backends.python.hardware import (
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator import LPAllocator
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import VectorGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.shared.plotting import AbsolutePointingErrorPlot, plot


def make_3u_satellite(wheel_axes: list[tuple[float, float, float]]) -> Satellite:
    """Build the 4 kg 3U CubeSat with 3 MTQs and the requested reaction wheels."""
    magnetorquers = [
        Magnetorquer(position=(0.0, 0.0, 0.0), orientation=tuple(axis), max_dipole=0.2)
        for axis in np.eye(3)
    ]
    reaction_wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=axis,
            max_torque=0.23e-3,
            rotational_inertia=5.7e-6,
            max_momentum=3.5e-3,
        )
        for axis in wheel_axes
    ]
    magnetometer = Magnetometer(
        position=np.zeros(3),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=1.0,
        noise=1e-18 * np.eye(3),
        bias=np.zeros(3),
    )
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=2e-3, kd=1.5e-2),
        feedforward=Passthrough(),
        allocator=LPAllocator(),
    )
    goal = VectorGoal(inertial_vector=(1.0, 0.0, 0.0), body_axis=(0.0, 0.0, 1.0))
    return Satellite(
        geometry=SatelliteGeometry(mass=4.0, inertia=np.diag((0.03, 0.03, 0.01))),
        adcs=ADCSSubsystem(
            sensors=[magnetometer],
            reaction_wheels=reaction_wheels,
            magnetorquers=magnetorquers,
            N=1,
            state_machine=ADCSStateMachine(
                initial="point",
                modes=[ADCSMode("point", goal=goal, controller=controller)],
            ),
        ),
    )


def random_unit_quaternion(rng: np.random.Generator) -> np.ndarray:
    """Sample a small randomized initial attitude around the identity quaternion."""
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(-0.35, 0.35)
    return np.array([np.cos(angle / 2.0), *(np.sin(angle / 2.0) * axis)])


def random_goal(rng: np.random.Generator) -> VectorGoal:
    """Sample a randomized inertial pointing goal within 45 deg of +Z."""
    theta = rng.uniform(0.0, np.deg2rad(45.0))
    phi = rng.uniform(0.0, 2.0 * np.pi)
    vec = (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta))
    return VectorGoal(inertial_vector=vec, body_axis=(0.0, 0.0, 1.0))


def summarize_errors(mc_result) -> tuple[float, float, float]:
    """Return (mean_deg, pct_below_1deg, pct_below_5deg) of final pointing errors."""
    panel = AbsolutePointingErrorPlot(option="magnitude")
    finals = [float(panel._series(run)[1][-1, 0]) for run in mc_result]
    arr = np.asarray(finals, dtype=float)
    return float(arr.mean()), float(np.mean(arr < 1.0) * 100.0), float(np.mean(arr < 5.0) * 100.0)


def main() -> None:
    environment = Environment(
        planetary_body=Earth(),
        ephemeris=DE421(),
        magnetic_field=IGRF14(),
    )
    dynamics = DynamicsConfig(forces=[], torques=[])
    solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=1_000.0, progress=False)
    onboard = OnboardInputs(
        attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
    )
    fmt = ResultsFormat(N=10, goal_attitude=True)

    architectures = {
        "3+0 (MTQ-only)": [],
        "3+1 (MTQ + 1 RW)": [(0.0, 0.0, 1.0)],
        "3+3 (MTQ + 3 RW)": [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)],
    }

    orbit = OrbitalState.from_cartesian(
        position=(5_000_000.0, 0.0, 5_000_000.0),
        velocity=(0.0, 7_500.0, 0.0),
        julian_date=2_451_545.22,
    )
    mc_config = MCConfig(
        q=random_unit_quaternion,
        w=lambda rng: rng.uniform(-0.015, 0.015, size=3),
        goal=random_goal,
    )

    results = {}
    print(f"{'Configuration':<20} {'Mean (deg)':>10} {'% < 1 deg':>10} {'% < 5 deg':>10}")
    print("-" * 54)
    for label, wheel_axes in architectures.items():
        satellite = make_3u_satellite(wheel_axes)
        initial = State(
            attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
            orbit=orbit,
            internal=WheelMomentumState(wheel_momentum=np.zeros(len(wheel_axes))),
        )
        mc = simulate_mc(
            satellite,
            environment,
            dynamics,
            initial,
            solver,
            mc_config,
            n_runs=100,
            backend="Rust",
            resultsformat=fmt,
            seed=42,
            onboard_inputs=onboard,
        )
        results[label] = mc
        mean_deg, pct_1, pct_5 = summarize_errors(mc)
        print(f"{label:<20} {mean_deg:>10.2f} {pct_1:>9.0f}% {pct_5:>9.0f}%")

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
    for ax, (label, mc) in zip(axes, results.items()):
        AbsolutePointingErrorPlot(
            option="magnitude",
            title=label,
            ylabel="Pointing error [deg]",
        ).draw(ax, list(mc), mode="1sigma")
    fig.suptitle("Reaction Wheel Architecture Tradeoff (100-trial Monte Carlo, mean ± 1σ · Rust)")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
