"""Example: AugmentedAttitudeSRUKF estimating the satellite inertia matrix."""

# Select the backend for this example: "rust", "cpp", or "python".
backend = "python"

from importlib import import_module
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import numpy as np

from GenADCS.backends.shared.plotting import (
    EstimatedInertiaPlot,
    EstimatedRatePlot,
    plot,
)


def run_example(*, show: bool = True, backend: str = backend):
    if backend not in ("rust", "cpp", "python"):
        raise ValueError("backend must be rust, cpp, or python")
    _config = import_module(f"GenADCS.backends.{backend}.config")
    DynamicsConfig = _config.DynamicsConfig
    _environment = import_module(f"GenADCS.backends.{backend}.environment")
    DE421, Earth, Environment = _environment.DE421, _environment.Earth, _environment.Environment
    _hardware = import_module(f"GenADCS.backends.{backend}.hardware")
    Satellite, SatelliteGeometry = _hardware.Satellite, _hardware.SatelliteGeometry
    _adcs = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem")
    ADCSMode, ADCSStateMachine, ADCSSubsystem = (
        _adcs.ADCSMode,
        _adcs.ADCSStateMachine,
        _adcs.ADCSSubsystem,
    )
    AttitudeController, AugmentedAttitudeSRUKF = _adcs.AttitudeController, _adcs.AugmentedAttitudeSRUKF
    L2Allocator, MRPFeedbackLinearized, Passthrough, ReactionWheel = (
        _adcs.L2Allocator,
        _adcs.MRPFeedbackLinearized,
        _adcs.Passthrough,
        _adcs.ReactionWheel,
    )
    _goals = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.goals")
    AngularRateGoal = _goals.AngularRateGoal
    _sensors = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.sensors")
    AutonomousStarTracker, Gyroscope = _sensors.AutonomousStarTracker, _sensors.Gyroscope
    _propagation = import_module(f"GenADCS.backends.{backend}.propagation")
    CoupledRK4Propagator = _propagation.CoupledRK4Propagator
    _simulate = import_module(f"GenADCS.backends.{backend}.simulate")
    ResultsFormat, simulate = _simulate.ResultsFormat, _simulate.simulate
    _solver = import_module(f"GenADCS.backends.{backend}.solver")
    CoupledSolver = _solver.CoupledSolver
    _state = import_module(f"GenADCS.backends.{backend}.state")
    AttitudeState, InternalState, OrbitalState, State = (
        _state.AttitudeState,
        _state.InternalState,
        _state.OrbitalState,
        _state.State,
    )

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
        CoupledSolver(CoupledRK4Propagator(0.5), tf=180.0, progress=False),
        resultsformat=ResultsFormat(
            estimated_attitude=True,
            estimated_rate=True,
            estimated_inertia=True,
        ),
    )
    sat_res = result.satellites["sat_000"]
    print(f"[{backend}] Final estimated inertia:", sat_res.estimated_inertia[-1])
    plot(result, EstimatedRatePlot(), EstimatedInertiaPlot(), layout=(1, 2), show=show)
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return result


if __name__ == "__main__":
    run_example(show=True, backend=backend)
