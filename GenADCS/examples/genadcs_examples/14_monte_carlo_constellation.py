"""14 - Monte Carlo constellation: two satellites, two MCConfigs.

What it teaches: the sequence form of ``simulate_mc`` -- lists of satellites,
dynamics and states, plus one ``MCConfig`` per satellite. Each member of the
constellation is randomized differently (different attitude scatter, rate
scatter and inertia scatter), and ``mc.satellite()`` slices the ensemble per
member so their statistics can be reported separately. This is the final
combination of the series: state machines (10), Monte Carlo (12) and
constellations (13) together.

Builds on: 12_monte_carlo_single (ensemble randomization, now per satellite)
and 13_constellation (multiple satellites, now randomized together).

Run from the repository root:
    python GenADCS/examples/genadcs_examples/14_monte_carlo_constellation.py [Rust|C|Python] [--show] [--save DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from GenADCS import (
    DE421,
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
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
    plot,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _random_small_angle_quaternion(rng: np.random.Generator, max_angle_deg: float) -> np.ndarray:
    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis)
    angle = np.deg2rad(rng.uniform(-max_angle_deg, max_angle_deg))
    half = 0.5 * angle
    return np.array([np.cos(half), *(np.sin(half) * axis)], dtype=float)


def _wheels(max_torque: float, max_momentum: float) -> list[ReactionWheel]:
    return [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=axis,
            rotational_inertia=0.005,
            max_torque=max_torque,
            max_momentum=max_momentum,
        )
        for axis in AXES
    ]


def _controller(kp: float, kd: float) -> AttitudeController:
    return AttitudeController(
        feedback=MRPFeedbackLinearized(kp=kp, kd=kd),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )


def build_constellation() -> tuple[list[Satellite], Environment, list[DynamicsConfig], list[State]]:
    """Two spacecraft: a nadir imager and a magnetorquer + wheel Sun pointer."""
    # sat_000: reaction-wheel nadir imager (coarse acquire -> fine nadir).
    sat_0 = Satellite(
        geometry=SatelliteGeometry(mass=14.0, inertia=np.diag((0.16, 0.14, 0.10)), panels=[]),
        adcs=ADCSSubsystem(
            reaction_wheels=_wheels(1e-3, 0.10),
            state_machine=ADCSStateMachine(
                initial="acquire",
                modes=[
                    ADCSMode("acquire", goal=NadirGoal(), controller=_controller(0.004, 0.035)),
                    ADCSMode("nadir", goal=NadirGoal(), controller=_controller(0.014, 0.090)),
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
    # sat_001: magnetorquers + wheels (checkout -> B-dot detumble -> Sun).
    sat_1 = Satellite(
        geometry=SatelliteGeometry(mass=10.0, inertia=np.diag((0.12, 0.10, 0.07)), panels=[]),
        adcs=ADCSSubsystem(
            reaction_wheels=_wheels(1e-3, 0.08),
            magnetorquers=[
                Magnetorquer(position=(0.0, 0.0, 0.0), orientation=axis, max_dipole=3.0)
                for axis in AXES
            ],
            sensors=[
                Magnetometer(
                    position=np.zeros(3),
                    orientation=IDENTITY,
                    misalignment=IDENTITY,
                    saturation_value=1.0,
                    noise=1e-16 * np.eye(3),
                    bias=np.zeros(3),
                )
            ],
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
                        controller=_controller(0.012, 0.090),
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
    states = [
        State(
            attitude=AttitudeState(orientation=IDENTITY, rates=(0.04, -0.03, 0.02)),
            orbit=OrbitalState.from_cartesian(
                position=(6_878_137.0, 0.0, 0.0),
                velocity=(0.0, 1_329.0, 7_496.0),
                julian_date=2_461_000.5,
            ),
            internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
        ),
        State(
            attitude=AttitudeState(orientation=IDENTITY, rates=(0.05, -0.04, 0.035)),
            orbit=OrbitalState.from_cartesian(
                position=(0.0, 6_878_137.0, 0.0),
                velocity=(-1_329.0, 0.0, 7_496.0),
                julian_date=2_461_000.5,
            ),
            internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
        ),
    ]
    return [sat_0, sat_1], environment, dynamics, states


def main(backend: str = "Rust", show: bool = False, save: Path | None = None):
    if not show:
        matplotlib.use("Agg")

    satellites, environment, dynamics, states = build_constellation()
    base_j0 = satellites[0].geometry.inertia
    base_j1 = satellites[1].geometry.inertia
    configs = [
        MCConfig(
            q=lambda rng: _random_small_angle_quaternion(rng, 35.0),
            w=lambda rng: rng.uniform(-0.05, 0.05, size=3),
            inertia=lambda rng: base_j0 * rng.uniform(0.88, 1.12, size=3),
        ),
        MCConfig(
            q=lambda rng: _random_small_angle_quaternion(rng, 45.0),
            w=lambda rng: rng.uniform(0.035, 0.075, size=3) * rng.choice([-1.0, 1.0], size=3),
            mass=lambda rng: rng.uniform(9.0, 11.0),
            inertia=lambda rng: base_j1 * rng.uniform(0.90, 1.10, size=3),
        ),
    ]
    solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=240.0, progress=False)
    mc = simulate_mc(
        satellites,
        environment,
        dynamics,
        states,
        solver,
        configs,
        n_runs=16,
        backend=backend,
        seed=42,
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
        resultsformat=ResultsFormat(N=2, satellite_rate=True),
    )

    final_rates = {
        sat_id: [np.linalg.norm(run.satellite_rate[-1]) for run in mc.satellite(sat_id)]
        for sat_id in ("sat_000", "sat_001")
    }
    print(f"{mc.backend}: {len(mc)} runs, failures={len(mc.failures or [])}")
    for sat_id, rates in final_rates.items():
        print(
            f"  {sat_id}: final |w| mean={np.mean(rates):.5f} rad/s, max={np.max(rates):.5f} rad/s"
        )

    fig, _ = plot(
        mc,
        BodyAngularRatePlot(satellite="sat_000", title="sat_000 body rates (1 sigma)"),
        AngularMagnitudePlot(satellite="sat_001", title="sat_001 |w| (1 sigma)"),
        mode="1sigma",
        layout=(1, 2),
        figure_kwargs={"figsize": (11, 4.2)},
        title="14 - Two-satellite Monte Carlo",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "14_monte_carlo_constellation.png", dpi=150)
        print(f"saved {save / '14_monte_carlo_constellation.png'}")
    if not show:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return mc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", nargs="?", default="Rust", choices=("Rust", "C", "Python"))
    parser.add_argument("--show", action="store_true", help="display the figure interactively")
    parser.add_argument("--save", type=Path, default=None, help="directory for the PNG figure")
    args = parser.parse_args()
    main(backend=args.backend, show=args.show, save=args.save)
