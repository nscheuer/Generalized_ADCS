"""Example: AugmentedAttitudeSRUKF estimating the satellite inertia matrix.

Inertia is observable only while the body accelerates: the filter compares the
known wheel torque with the change in rate. Holding one rate gives it almost
nothing to work with, so the example commands a sequence of rate goals about
each body axis and one oblique axis (persistent excitation). The second figure
shows the relative error of each principal moment of inertia over time.
"""

# Select the backend for this example: "rust", "cpp", or "python".
backend = "python"

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import numpy as np

from GenADCS.backends.shared.plotting import (
    EstimatedInertiaPlot,
    EstimatedRatePlot,
    plot,
)

# Persistent excitation: a new rate goal every EXCITATION_PERIOD_S seconds,
# cycling through these body rates [rad/s].
EXCITATION_PERIOD_S = 20.0
EXCITATION_RATES = (
    (0.1, 0.0, 0.0),
    (0.0, 0.1, 0.0),
    (0.0, 0.0, 0.1),
    (-0.06, 0.06, -0.06),
)


def principal_inertia_error(estimated_inertia, true_inertia):
    """Relative error of each principal moment, rows in time, smallest moment first."""
    e = np.asarray(estimated_inertia, dtype=float)
    full = np.stack(
        [
            np.stack([e[:, 0], e[:, 3], e[:, 4]], axis=-1),
            np.stack([e[:, 3], e[:, 1], e[:, 5]], axis=-1),
            np.stack([e[:, 4], e[:, 5], e[:, 2]], axis=-1),
        ],
        axis=-2,
    )
    true_moments = np.linalg.eigvalsh(true_inertia)
    return (np.linalg.eigvalsh(full) - true_moments) / true_moments


def plot_inertia_error(times, error, *, show):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    for i in range(error.shape[1]):
        ax.semilogy(times, np.abs(error[:, i]) * 100.0, label=f"principal moment {i + 1}")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("|relative error| [%]")
    ax.set_title("Estimated inertia error against the true inertia")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    if not show:
        plt.close(fig)
    return fig


def run_example(*, show: bool = True, backend: str = backend):
    if backend not in ("rust", "cpp", "python"):
        raise ValueError("backend must be rust, cpp, or python")
    from GenADCS import (
        ADCSSubsystem,
        AttitudeState,
        CoupledRK4Propagator,
        CoupledSolver,
        DE421,
        DynamicsConfig,
        Earth,
        Environment,
        InternalState,
        OnboardInputs,
        OrbitalState,
        ReactionWheel,
        ResultsFormat,
        Satellite,
        SatelliteGeometry,
        State,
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
    from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AugmentedAttitudeSRUKF
    from GenADCS.backends.python.hardware.ADCS_subsystem.goals import AngularRateGoal
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
        AutonomousStarTracker,
        Gyroscope,
    )

    identity = np.array([1.0, 0.0, 0.0, 0.0])
    true_inertia = np.array([
        [0.14, 0.01, -0.005],
        [0.01, 0.11, 0.004],
        [-0.005, 0.004, 0.06],
    ])
    initial_inertia = np.diag([0.11, 0.09, 0.08])

    wheels = [
        ReactionWheel(np.zeros(3), axis, 1e-4, 0.01, 0.5)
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
    # Step through the excitation rates for the whole run.
    tf = 180.0
    schedule = [
        np.array(EXCITATION_RATES[k % len(EXCITATION_RATES)])
        for k in range(int(tf / EXCITATION_PERIOD_S))
    ]
    adcs_sm = ADCSStateMachine(
        initial="rate_control",
        timeline=[
            (k * EXCITATION_PERIOD_S, AngularRateGoal(rate))
            for k, rate in enumerate(schedule)
            if k > 0
        ],
        modes=[
            ADCSMode(
                "rate_control",
                goal=AngularRateGoal(schedule[0]),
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
        CoupledSolver(CoupledRK4Propagator(0.5), tf=tf, progress=False),
        backend={"python": "Python", "cpp": "C", "rust": "Rust"}[backend],
        resultsformat=ResultsFormat(
            estimated_attitude=True,
            estimated_rate=True,
            estimated_inertia=True,
        ),
        onboard_inputs=OnboardInputs(wheel_momentum="ideal"),
    )
    sat_res = result.satellites["sat_000"]
    print(f"[{backend}] Final estimated inertia:", sat_res.estimated_inertia[-1])
    error = principal_inertia_error(sat_res.estimated_inertia, true_inertia)
    print(
        f"[{backend}] Principal-moment relative error at start / end [%]:",
        np.round(error[0] * 100.0, 3),
        np.round(error[-1] * 100.0, 3),
    )
    plot(result, EstimatedRatePlot(), EstimatedInertiaPlot(), layout=(1, 2), show=show)
    plot_inertia_error(sat_res.times_s, error, show=show)
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return result


if __name__ == "__main__":
    run_example(show=True, backend=backend)
