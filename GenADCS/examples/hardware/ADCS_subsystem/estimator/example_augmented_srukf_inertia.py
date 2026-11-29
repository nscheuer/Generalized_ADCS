"""Example: AugmentedAttitudeSRUKF estimating the satellite inertia matrix."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import numpy as np

from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import DE421, Earth, Environment
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import (
    ADCSMode,
    ADCSStateMachine,
    ADCSSubsystem,
    AttitudeController,
    AugmentedAttitudeSRUKF,
    L2Allocator,
    MRPFeedbackLinearized,
    Passthrough,
    ReactionWheel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import AngularRateGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    Gyroscope,
)
from GenADCS.backends.python.propagation import CoupledRK4Propagator
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import CoupledSolver
from GenADCS.backends.python.state import AttitudeState, InternalState, OrbitalState, State
from GenADCS.backends.shared.plotting import (
    EstimatedInertiaPlot,
    EstimatedRatePlot,
    plot,
)


def run_example(*, show: bool = True):
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    true_inertia = np.array([
        [0.14, 0.01, -0.005],
        [0.01, 0.11, 0.004],
        [-0.005, 0.004, 0.06],
    ])
    initial_inertia = np.diag([0.11, 0.09, 0.08])

    wheels = [
        ReactionWheel(np.zeros(3), axis, 1e-4, 0.01, 0.5, identity)
        for axis in np.eye(3)
    ]
    gyro = Gyroscope(np.zeros(3), identity, identity, 10.0, np.eye(3) * 1e-10, np.zeros(3))
    tracker = AutonomousStarTracker(
        np.zeros(3),
        identity,
        identity,
        1.0,
        np.eye(3) * 1e-8,
        np.zeros(3),
        fov_half_angle=np.deg2rad(5.0),
    )

    p0 = np.diag([1e-3] * 3 + [1e-5] * 3 + [4e-4] * 3 + [1e-4] * 3)
    estimator = AugmentedAttitudeSRUKF(
        quaternion=identity,
        rate=np.array([0.05, -0.04, 0.06]),
        covariance=p0,
        acceleration_psd=1e-10,
        estimate_inertia=True,
        initial_inertia=initial_inertia,
        inertia_psd=1e-12,
    )
    controller = AttitudeController(
        feedback=MRPFeedbackLinearized(kp=0.002, kd=0.02),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )
    adcs_sm = ADCSStateMachine(
        initial="rate_control",
        modes=[
            ADCSMode(
                "rate_control",
                goal=AngularRateGoal(np.array([0.0, 0.0, 0.0])),
                controller=controller,
                sensors={"*": True},
                actuators={"ReactionWheel": True},
            )
        ],
    )
    satellite = Satellite(
        SatelliteGeometry(12.0, true_inertia, []),
        ADCSSubsystem(
            reaction_wheels=wheels,
            sensors=[gyro, tracker],
            estimator=estimator,
            state_machine=adcs_sm,
        ),
    )
    state = State(
        AttitudeState(identity, np.array([0.05, -0.04, 0.06])),
        OrbitalState.from_cartesian((6878137.0, 0.0, 0.0), (0.0, 7612.6, 0.0), 2461000.5),
        InternalState(np.zeros(3)),
    )
    env = Environment(planetary_body=Earth(), ephemeris=DE421())
    result = simulate(
        satellite,
        env,
        DynamicsConfig(),
        state,
        CoupledSolver(CoupledRK4Propagator(0.5), tf=180.0, progress=True),
        resultsformat=ResultsFormat(
            estimated_attitude=True,
            estimated_rate=True,
            estimated_inertia=True,
        ),
    )
    sat_res = result.satellites["sat_000"]
    print("True inertia [Jxx,Jyy,Jzz,Jxy,Jxz,Jyz]:", [true_inertia[0, 0], true_inertia[1, 1], true_inertia[2, 2], true_inertia[0, 1], true_inertia[0, 2], true_inertia[1, 2]])
    print("Final estimated inertia:", sat_res.estimated_inertia[-1])
    plot(result, EstimatedRatePlot(), EstimatedInertiaPlot(), layout=(1, 2), show=show)
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return result


if __name__ == "__main__":
    run_example(show=True)
