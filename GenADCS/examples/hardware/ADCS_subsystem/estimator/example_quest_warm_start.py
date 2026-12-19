"""Compare AttitudeMEKF cold-start, QUEST 10s warm-start, and reset_estimator=True."""

import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from GenADCS import OnboardInputs
from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import DE421, IGRF14, Earth, Environment
from GenADCS.backends.python.hardware import (
    ADCSSubsystem,
    Satellite,
    SatelliteGeometry,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import (
    AttitudeMEKF,
    AttitudeQUEST,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor,
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import (
    ADCSMode,
    ADCSStateMachine,
)
from GenADCS.backends.python.propagation import CoupledRK4Propagator
from GenADCS.backends.python.simulate import ResultsFormat, simulate
from GenADCS.backends.python.solver import CoupledSolver
from GenADCS.backends.python.state import AttitudeState, OrbitalState, State

JD0 = 2_461_000.5
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _sun_direction(jd: float) -> np.ndarray:
    """Low-precision Sun unit vector in ECI for setting up a sunlit initial state."""
    n = jd - 2451545.0
    mean_lon = math.radians((280.460 + 0.9856474 * n) % 360.0)
    mean_anom = math.radians((357.528 + 0.9856003 * n) % 360.0)
    lon = (
        mean_lon
        + math.radians(1.915) * math.sin(mean_lon * 0.0 + mean_anom)
        + math.radians(0.020) * math.sin(2.0 * mean_anom)
    )
    eps = math.radians(23.439 - 3.6e-7 * n)
    v = np.array(
        [math.cos(lon), math.cos(eps) * math.sin(lon), math.sin(eps) * math.sin(lon)]
    )
    return v / np.linalg.norm(v)


def _sun_aligned_attitude(sun: np.ndarray) -> np.ndarray:
    """Quaternion aligning body +z with the inertial Sun direction."""
    a = sun / np.linalg.norm(sun)
    b = np.array([0.0, 0.0, 1.0])
    q = np.concatenate(([1.0 + np.dot(a, b)], np.cross(a, b)))
    return q / np.linalg.norm(q)


def _sensors():
    return [
        Magnetometer(
            np.zeros(3),
            IDENTITY,
            IDENTITY,
            1.0,
            np.eye(3) * (5e-8) ** 2,
            np.zeros(3),
        ),
        CoarseSunSensor(
            np.zeros(3),
            IDENTITY,
            IDENTITY,
            np.array([0.0, 0.0, 1.0]),
            1.0,
            1.0,
            1e-6,
            0.0,
            np.pi / 2.0,
        ),
        Gyroscope(
            np.zeros(3),
            IDENTITY,
            IDENTITY,
            1.0,
            np.eye(3) * (1e-4) ** 2,
            np.zeros(3),
        ),
    ]


def _attitude_error_deg(q_est: np.ndarray, q_true: np.ndarray) -> np.ndarray:
    dots = np.clip(np.abs(np.sum(q_est * q_true, axis=1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))


def _build_and_run(mode: str, *, tf: float = 60.0, progress: bool = False):
    """Run one of: 'mekf_only', 'quest_warm_start', or 'quest_cold_reset'."""
    sun = _sun_direction(JD0)
    q_true_init = _sun_aligned_attitude(sun)
    radius = 6_878_137.0
    speed = math.sqrt(Earth().gravitational_parameter / radius)
    pos = radius * sun
    axis = np.array([0.0, 0.0, 1.0])
    vel = speed * np.cross(axis, pos) / np.linalg.norm(np.cross(axis, pos))
    state = State(
        AttitudeState(q_true_init, (0.002, -0.001, 0.003)),
        OrbitalState.from_cartesian(tuple(pos), tuple(vel), JD0),
    )

    # Deliberately give the MEKF a poor initial guess (IDENTITY) and a tight
    # prior covariance so the difference between cold-start, warm-start, and
    # reset_estimator=True is clearly visible.
    mekf = AttitudeMEKF(IDENTITY, np.zeros(3), np.eye(6) * 1e-6, 1e-8)
    sensors = _sensors()

    if mode == "mekf_only":
        adcs = ADCSSubsystem(sensors=sensors, estimator=mekf)
    elif mode in ("quest_warm_start", "quest_cold_reset"):
        sm = ADCSStateMachine(
            initial="commissioning",
            modes=[
                ADCSMode(name="commissioning", estimator=AttitudeQUEST()),
                ADCSMode(
                    name="nominal",
                    estimator=mekf,
                    reset_estimator=(mode == "quest_cold_reset"),
                ),
            ],
            timeline=[(10.0, "nominal")],
        )
        adcs = ADCSSubsystem(sensors=sensors, state_machine=sm)
    else:
        raise ValueError(f"unknown mode: {mode!r}")

    satellite = Satellite(
        SatelliteGeometry(4.0, np.diag([0.035, 0.035, 0.008]), []),
        adcs,
    )
    return simulate(
        satellite,
        Environment(
            planetary_body=Earth(), magnetic_field=IGRF14(), ephemeris=DE421()
        ),
        DynamicsConfig(forces=[], torques=[]),
        state,
        CoupledSolver(CoupledRK4Propagator(1.0), tf=tf, progress=progress),
        onboard_inputs=OnboardInputs(orbit="ideal"),
        resultsformat=ResultsFormat(
            N=1,
            satellite_attitude=True,
            estimated_attitude=True,
            estimated_covariance=True,
        ),
        seed=7,
    )


def run_example(*, progress: bool = False):
    """Run all three cases and return a dict of simulation results."""
    return {
        "mekf_only": _build_and_run("mekf_only", progress=progress),
        "quest_warm_start": _build_and_run("quest_warm_start", progress=progress),
        "quest_cold_reset": _build_and_run("quest_cold_reset", progress=progress),
    }


def main():
    import matplotlib.pyplot as plt

    results = run_example(progress=True)
    styles = {
        "mekf_only": ("MEKF only (no QUEST)", "--"),
        "quest_warm_start": ("QUEST 10s -> MEKF (warm-start)", "-"),
        "quest_cold_reset": ("QUEST 10s -> MEKF (reset_estimator=True)", ":"),
    }

    fig, (ax_err, ax_cov) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for key, (label, linestyle) in styles.items():
        sat = results[key].satellites["sat_000"]
        t = sat.times_s
        err = _attitude_error_deg(
            sat.fields["estimated_attitude"], sat.fields["satellite_attitude"]
        )
        cov_trace = np.trace(
            sat.fields["estimated_covariance"].reshape(-1, 6, 6), axis1=1, axis2=2
        )
        print(
            f"{key:18s} | t=0s: {err[0]:6.2f} deg | "
            f"t=10s: {err[10]:6.2f} deg | "
            f"t=11s: {err[11]:6.2f} deg | "
            f"t=60s: {err[-1]:6.2f} deg"
        )
        ax_err.plot(t, err, linestyle=linestyle, linewidth=2.0, label=label)
        ax_cov.plot(t, cov_trace, linestyle=linestyle, linewidth=2.0, label=label)

    for ax in (ax_err, ax_cov):
        ax.axvline(10.0, color="0.4", linestyle="-.", linewidth=1.2, label="Mode switch (10 s)")
        ax.grid(True, alpha=0.3)

    ax_err.set_ylabel("Attitude error [deg]")
    ax_err.set_title("QUEST 10 s Commissioning -> MEKF: Warm-Start vs. reset_estimator=True")
    ax_err.legend()

    ax_cov.set_xlabel("Time [s]")
    ax_cov.set_ylabel("Covariance trace")
    ax_cov.set_yscale("symlog", linthresh=1e-9)

    fig.tight_layout()
    plt.show()
    return results


if __name__ == "__main__":
    main()
