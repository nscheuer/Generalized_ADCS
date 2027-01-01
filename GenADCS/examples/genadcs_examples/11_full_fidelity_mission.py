"""11 - Full-fidelity mission: one orbit, everything switched on.

What it teaches: all previous examples combined in one run. J2 gravity,
atmospheric drag, solar radiation pressure, lunisolar gravity and gravity
gradient, plus a residual dipole; an MEKF on magnetometer + gyroscope; a
3-wheel nadir controller; and OBC + ADCS state machines (checkout, detumble,
then nominal nadir, with FDIR safe mode) over one full 500 km orbit.

Builds on: every previous example -- 02 (environment and J2), 08 (MEKF),
09/10 (ADCS and OBC state machines) and 05 (wheel pointing).

Run from the repository root:
    python GenADCS/examples/genadcs_examples/11_full_fidelity_mission.py [Rust|C|Python] [--show] [--save DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from GenADCS import (
    DE421,
    IGRF14,
    NRLMSISE00,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    Magnetorquer,
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    State,
    WheelMomentumState,
    simulate,
)
from GenADCS.backends.python.dynamics import (
    LunisolarForceModel,
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPForceModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
    ZonalForceModel,
)
from GenADCS.backends.python.hardware import (
    FDIR,
    ADCSMode,
    ADCSStateMachine,
    After,
    AngularRateMonitor,
    AttitudeController,
    BDot,
    L2Allocator,
    Mode,
    MRPFeedbackLinearized,
    OBCStateMachine,
    OBCSubsystem,
    Passthrough,
    RateBelow,
    Telecommand,
    Transition,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import NadirGoal, NoGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer
from GenADCS.backends.shared.plotting import (
    AbsoluteKnowledgeErrorQuaternionPlot,
    AbsolutePointingErrorPlot,
    BodyAngularRatePlot,
    WheelMomentumPlot,
    plot,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _pointing_error_deg(run) -> float:
    dot = abs(float(run.satellite_attitude[-1] @ run.goal_attitude[-1]))
    return float(np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))


def _knowledge_error_deg(run) -> float:
    dot = abs(float(run.satellite_attitude[-1] @ run.estimated_attitude[-1]))
    return float(np.rad2deg(2.0 * np.arccos(np.clip(dot, 0.0, 1.0))))


def main(backend: str = "Rust", show: bool = False, save: Path | None = None):
    if not show:
        matplotlib.use("Agg")

    panels = [
        SatellitePanel(
            position=(0.15, 0.0, 0.0), orientation=(0.0, np.pi / 2, 0.0), dimensions=(0.3, 0.4)
        ),
        SatellitePanel(
            position=(-0.15, 0.0, 0.0), orientation=(0.0, -np.pi / 2, 0.0), dimensions=(0.3, 0.4)
        ),
        SatellitePanel(
            position=(0.0, 0.15, 0.0), orientation=(-np.pi / 2, 0.0, 0.0), dimensions=(0.4, 0.3)
        ),
        SatellitePanel(
            position=(0.0, -0.15, 0.0), orientation=(np.pi / 2, 0.0, 0.0), dimensions=(0.4, 0.3)
        ),
        SatellitePanel(
            position=(0.0, 0.0, 0.2), orientation=(0.0, 0.0, 0.0), dimensions=(0.3, 0.3)
        ),
        SatellitePanel(
            position=(0.0, 0.0, -0.2), orientation=(np.pi, 0.0, 0.0), dimensions=(0.3, 0.3)
        ),
    ]
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=panels)
    wheels = [
        ReactionWheel(
            position=(0.0, 0.0, 0.0),
            orientation=axis,
            rotational_inertia=0.005,
            max_torque=0.01,
            max_momentum=0.1,
        )
        for axis in AXES
    ]
    magnetorquers = [
        Magnetorquer(position=(0.0, 0.0, 0.0), orientation=axis, max_dipole=0.5) for axis in AXES
    ]
    magnetometer = Magnetometer(
        position=np.zeros(3),
        orientation=IDENTITY,
        misalignment=IDENTITY,
        saturation_value=1e-3,
        noise=(5e-8) ** 2 * np.eye(3),
        bias=np.zeros(3),
    )
    gyroscope = Gyroscope(
        position=np.zeros(3),
        orientation=IDENTITY,
        misalignment=IDENTITY,
        saturation_value=10.0,
        noise=(1e-4) ** 2 * np.eye(3),
        bias=np.zeros(3),
    )
    initial_rate = np.array([0.08, -0.06, 0.05])
    mekf = AttitudeMEKF(
        np.array([np.cos(0.05), np.sin(0.05), 0.0, 0.0]),
        initial_rate + np.array([1e-3, -1e-3, 2e-3]),
        1e-2 * np.eye(6),
        1e-8 * np.eye(3),
    )
    pointing = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.5, kd=1.4),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    adcs = ADCSSubsystem(
        reaction_wheels=wheels,
        magnetorquers=magnetorquers,
        sensors=[magnetometer, gyroscope],
        estimator=mekf,
        N=1,
        state_machine=ADCSStateMachine(
            initial="detumble",
            modes=[
                ADCSMode(
                    "detumble",
                    goal=NoGoal(),
                    controller=BDot(gain=5e5),
                    actuators={"reaction_wheels": False, "magnetorquers": True},
                ),
                ADCSMode("nadir", goal=NadirGoal(), controller=pointing, actuators={"*": True}),
                ADCSMode(
                    "safe",
                    goal=NoGoal(),
                    controller=BDot(gain=5e5),
                    actuators={"reaction_wheels": False, "magnetorquers": True},
                ),
            ],
        ),
    )
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="checkout",
            modes=[
                Mode("checkout", bindings={"adcs": "detumble", "actuators": {"*": False}}),
                Mode("detumble", bindings={"adcs": "detumble"}),
                Mode("nominal", bindings={"adcs": "nadir"}),
                Mode("safe_mode", bindings={"adcs": "safe"}),
            ],
            transitions=[
                Transition("checkout", "detumble", After(60.0)),
                Transition("detumble", "nominal", Telecommand("ENTER_NOMINAL")),
                Transition("detumble", "nominal", RateBelow(0.015)),
                Transition("*", "safe_mode", Telecommand("ENTER_SAFE")),
            ],
        ),
        fdir=FDIR(monitors=[AngularRateMonitor(max_rate=0.5)], safe_mode="safe_mode"),
        timeline=[(300.0, "ENTER_NOMINAL")],
    )
    satellite = Satellite(geometry=geometry, adcs=adcs, obc=obc)

    environment = Environment(
        planetary_body=Earth(),
        atmosphere=NRLMSISE00(),
        ephemeris=DE421(),
        magnetic_field=IGRF14(),
    )
    dynamics = DynamicsConfig(
        forces=[
            ZonalForceModel(geometry, environment, degrees=(2, 3, 4, 5, 6)),
            ProjectedAreaDragForceModel(geometry),
            ProjectedAreaSRPForceModel(geometry),
            LunisolarForceModel(geometry, environment.ephemeris),
        ],
        torques=[
            ProjectedAreaDragTorqueModel(geometry),
            ProjectedAreaSRPTorqueModel(geometry),
            StaticGravityGradientModel(geometry),
            StaticResidualDipoleModel((0.0005, -0.0003, 0.0004)),
        ],
    )
    initial = State(
        attitude=AttitudeState(orientation=IDENTITY, rates=tuple(initial_rate)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0),
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=5_680.0, progress=False)
    result = simulate(
        satellite,
        environment,
        dynamics,
        initial,
        solver,
        backend=backend,
        seed=42,
        onboard_inputs=OnboardInputs(
            attitude="estimated", angular_rate="estimated", orbit="ideal", wheel_momentum="ideal"
        ),
        resultsformat=ResultsFormat(
            N=20,
            satellite_attitude=True,
            satellite_rate=True,
            satellite_wheel_momenta=True,
            goal_attitude=True,
            estimated_attitude=True,
            estimated_rate=True,
            obc_mode=True,
            adcs_mode=True,
        ),
    )

    run = result.satellites["sat_000"]
    obc_ids = run.obc_mode.astype(int).ravel()
    print(f"{result.backend}: full-fidelity one-orbit mission, {len(run.times_s)} samples")
    print(f"final pointing error: {_pointing_error_deg(run):.3f} deg")
    print(f"final attitude knowledge error: {_knowledge_error_deg(run):.3f} deg")
    print(f"OBC mode: {obc_ids[0]} -> {obc_ids[-1]} (checkout/detumble/nominal/safe)")
    print(f"final body rate: {np.linalg.norm(run.satellite_rate[-1]):.4f} rad/s")

    fig, _ = plot(
        result,
        AbsolutePointingErrorPlot(option="magnitude", title="Pointing error"),
        AbsoluteKnowledgeErrorQuaternionPlot(option="magnitude", title="Attitude knowledge error"),
        BodyAngularRatePlot(title="Body angular rate"),
        WheelMomentumPlot(title="Wheel momentum"),
        layout=(2, 2),
        title="11 - Full-fidelity one-orbit mission",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "11_full_fidelity_mission.png", dpi=150)
        print(f"saved {save / '11_full_fidelity_mission.png'}")
    if not show:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", nargs="?", default="Rust", choices=("Rust", "C", "Python"))
    parser.add_argument("--show", action="store_true", help="display the figure interactively")
    parser.add_argument("--save", type=Path, default=None, help="directory for the PNG figure")
    args = parser.parse_args()
    main(backend=args.backend, show=args.show, save=args.save)
