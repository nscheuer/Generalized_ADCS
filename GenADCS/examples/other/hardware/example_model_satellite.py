"""A controller that believes the wrong inertia (simulate's ``model_satellite``).

The controller uses a copy of the plant with a different inertia. This
example supplies the true attitude and rate to isolate the effect of the
controller's inertia assumption on settling time.

Run the example from the repository root with
``venv/bin/python GenADCS/examples/other/hardware/example_model_satellite.py``
"""

import copy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Environment,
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
    ADCSMode,
    ADCSStateMachine,
    AttitudeController,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal


def main(show: bool = True, backend: str = "Python"):
    inertia = np.diag((0.03, 0.04, 0.05))
    wheels = [
        ReactionWheel((0.0, 0.0, 0.0), tuple(axis), 1e-5, 5e-3, 5e-2) for axis in np.eye(3)
    ]
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.01, kd=0.14),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    adcs = ADCSSubsystem(
        reaction_wheels=wheels,
        N=1,
        state_machine=ADCSStateMachine(
            initial="point",
            modes=[
                ADCSMode("point", goal=QuaternionGoal((1.0, 0.0, 0.0, 0.0)), controller=controller)
            ],
        ),
    )
    satellite = Satellite(SatelliteGeometry(4.0, inertia), adcs=adcs)
    angle = 0.2
    axis = np.array([1.0, 2.0, 2.0]) / 3.0
    state = State(
        AttitudeState(np.concatenate(([np.cos(angle / 2)], np.sin(angle / 2) * axis)), (0.0, 0.0, 0.0)),
        OrbitalState.from_cartesian((7_000_000.0, 0.0, 0.0), (0.0, 6_800.0, 3_100.0), 2_461_000.5),
        WheelMomentumState(wheel_momentum=np.zeros(3)),
    )
    solver = CoupledSolver(CoupledRK4Propagator(0.1), tf=150.0, progress=False)

    results = {}
    for error in (-0.3, 0.0, 0.3):
        model = copy.deepcopy(satellite)
        model.geometry = SatelliteGeometry(4.0, (1.0 + error) * inertia)
        result = simulate(
            satellite,
            Environment(),
            DynamicsConfig(forces=[], torques=[]),
            state,
            solver,
            backend=backend,
            resultsformat=ResultsFormat(N=10),
            model_satellite=model,
            onboard_inputs=OnboardInputs(
                attitude="ideal", angular_rate="ideal", wheel_momentum="ideal"
            ),
        )
        fields = result.satellites["sat_000"]
        q = np.asarray(fields.satellite_attitude)
        error_angle = 2.0 * np.arccos(np.clip(np.abs(q[:, 0]), 0.0, 1.0))
        outside = np.flatnonzero(error_angle > 0.02 * angle)
        first_settled = outside[-1] + 1 if outside.size else 0
        settle = (
            f"settles (2 %) at {fields.times_s[first_settled]:5.1f} s"
            if first_settled < len(fields.times_s)
            else "outside 2 % at the last sample"
        )
        print(
            f"model inertia {1.0 + error:.1f} J, {settle}, "
            f"final error {error_angle[-1]:.1e} rad"
        )
        results[error] = result
    if show:
        import matplotlib.pyplot as plt

        for error, result in results.items():
            fields = result.satellites["sat_000"]
            q = np.asarray(fields.satellite_attitude)
            plt.semilogy(
                fields.times_s,
                2.0 * np.arccos(np.clip(np.abs(q[:, 0]), 0.0, 1.0)),
                label=f"model inertia {1.0 + error:.1f} J",
            )
        plt.xlabel("time [s]")
        plt.ylabel("pointing error [rad]")
        plt.legend()
        plt.show()
    return results


if __name__ == "__main__":
    main()
