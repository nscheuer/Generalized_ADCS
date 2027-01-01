"""10 - OBC state machine: checkout, detumble, nominal submodes, FDIR.

What it teaches: an ``OBCSubsystem`` supervising the ADCS of 09. The mission
checks out (actuators off), detumbles, then enters nominal -- Sun pointing
by default, with a downlink submode when a ground station is in view in
sunlight -- via a telecommand or a low-rate condition. FDIR drops the
spacecraft into safe mode if the body rate exceeds 0.5 rad/s, and a second
telecommand can enter safe mode directly.

The 600 s run ends before the ground station comes into view and never
exceeds the FDIR rate limit, so the downlink submode and the FDIR trip are
configured but not exercised. Safe mode is entered by the telecommand at
480 s.

Builds on: 09_adcs_state_machine (the ADCS modes it binds to) -- the ADCS
modes are unchanged; only the OBC layer and its transitions are new.

Run from the repository root:
    python GenADCS/examples/genadcs_examples/10_obc_state_machine.py [C|Rust|Python] [--show] [--save DIR]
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
    OnboardInputs,
    OrbitalState,
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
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
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    CoordinateGoal,
    NoGoal,
    SunGoal,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer
from GenADCS.backends.shared.plotting import (
    ADCSModePlot,
    BodyAngularRatePlot,
    OBCModePlot,
    plot,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def main(backend: str = "C", show: bool = False, save: Path | None = None):
    if not show:
        matplotlib.use("Agg")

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
        saturation_value=1.0,
        noise=1e-16 * np.eye(3),
        bias=np.zeros(3),
    )
    pointing = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.05, kd=0.4),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    ground_station = CoordinateGoal(lat=78.2, lon=15.4)  # Svalbard
    adcs = ADCSSubsystem(
        reaction_wheels=wheels,
        magnetorquers=magnetorquers,
        sensors=[magnetometer],
        state_machine=ADCSStateMachine(
            initial="detumble",
            modes=[
                ADCSMode(
                    "detumble",
                    goal=NoGoal(),
                    controller=BDot(gain=5e5),
                    actuators={"reaction_wheels": False, "magnetorquers": True},
                ),
                ADCSMode("sun_point", goal=SunGoal(), controller=pointing, actuators={"*": True}),
                ADCSMode("downlink", goal=ground_station, controller=pointing),
                ADCSMode(
                    "safe",
                    goal=NoGoal(),
                    controller=BDot(gain=5e5),
                    actuators={"reaction_wheels": False, "magnetorquers": True},
                ),
            ],
        ),
    )

    in_view = InFOV(lat=78.2, lon=15.4, max_off_nadir_deg=60.0)
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="checkout",
            modes=[
                Mode("checkout", bindings={"adcs": "detumble", "actuators": {"*": False}}),
                Mode("detumble", bindings={"adcs": "detumble"}),
                Mode(
                    "nominal",
                    initial_submode="sun_point",
                    submodes=[
                        Mode("sun_point", bindings={"adcs": "sun_point"}),
                        Mode("downlink", bindings={"adcs": "downlink"}),
                    ],
                ),
                Mode("safe_mode", bindings={"adcs": "safe"}),
            ],
            transitions=[
                Transition("checkout", "detumble", After(60.0)),
                Transition("detumble", "nominal", Telecommand("ENTER_NOMINAL")),
                Transition("detumble", "nominal", RateBelow(0.015) & ~InEclipse()),
                Transition("nominal.sun_point", "nominal.downlink", in_view & ~InEclipse()),
                Transition("nominal.downlink", "nominal.sun_point", ~in_view | InEclipse()),
                Transition("nominal.*", "detumble", WheelAbove(0.5)),
                Transition("*", "safe_mode", Telecommand("ENTER_SAFE")),
            ],
        ),
        fdir=FDIR(monitors=[AngularRateMonitor(max_rate=0.5)], safe_mode="safe_mode"),
        timeline=[(240.0, "ENTER_NOMINAL"), (480.0, "ENTER_SAFE")],
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=12.0, inertia=np.diag((0.15, 0.12, 0.08)), panels=[]),
        adcs=adcs,
        obc=obc,
    )
    environment = Environment(planetary_body=Earth(), ephemeris=DE421(), magnetic_field=IGRF14())
    initial = State(
        attitude=AttitudeState(orientation=IDENTITY, rates=(0.05, -0.04, 0.03)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 1_329.0, 7_496.0),  # about 80 deg inclination
            julian_date=2_461_000.5,
        ),
        internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.5), tf=600.0, progress=False)
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        initial,
        solver,
        backend=backend,
        resultsformat=ResultsFormat(
            N=10, obc_mode=True, adcs_mode=True, satellite_rate=True, goal_attitude=True
        ),
        onboard_inputs=OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        ),
    )

    run = result.satellites["sat_000"]
    obc_names = ["checkout", "detumble", "nominal.sun_point", "nominal.downlink", "safe_mode"]
    adcs_names = ["detumble", "sun_point", "downlink", "safe"]
    obc_ids = run.obc_mode.astype(int).ravel()
    adcs_ids = run.adcs_mode.astype(int).ravel()
    print(f"{result.backend}: OBC + ADCS state machines, {len(run.times_s)} samples")
    previous = (-1, -1)
    for i in range(len(obc_ids)):
        current = (int(obc_ids[i]), int(adcs_ids[i]))
        if current != previous:
            print(
                f"  t = {run.times_s[i]:6.0f} s   OBC {obc_names[current[0]]:<18} "
                f"ADCS {adcs_names[current[1]]}"
            )
            previous = current
    print(f"final body rate: {np.linalg.norm(run.satellite_rate[-1]):.4f} rad/s")

    fig, _ = plot(
        result,
        OBCModePlot(title="OBC mode"),
        ADCSModePlot(title="ADCS mode"),
        BodyAngularRatePlot(title="Body angular rate"),
        layout=(3, 1),
        title="10 - OBC + ADCS state machines",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "10_obc_state_machine.png", dpi=150)
        print(f"saved {save / '10_obc_state_machine.png'}")
    if not show:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", nargs="?", default="C", choices=("C", "Rust", "Python"))
    parser.add_argument("--show", action="store_true", help="display the figure interactively")
    parser.add_argument("--save", type=Path, default=None, help="directory for the PNG figure")
    args = parser.parse_args()
    main(backend=args.backend, show=args.show, save=args.save)
