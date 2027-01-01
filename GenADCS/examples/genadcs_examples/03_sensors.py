"""03 - Sensors: a magnetometer and a gyroscope, and nothing else.

What it teaches: sensor construction (position, orientation, misalignment,
saturation, noise covariance, bias) and the difference between a sensor's
clean (noiseless) reading and its noisy, biased reading. There is no
controller or estimator: the bare spacecraft from 01 tumbles and the two
sensors simply report what they see.

Builds on: 01_satellite_geometry (same tumbling spacecraft) and
02_orbit_and_environment (the magnetic field the magnetometer measures).

Run from the repository root:
    python GenADCS/examples/genadcs_examples/03_sensors.py [Rust|C|Python] [--show] [--save DIR]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from GenADCS import (
    IGRF14,
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope, Magnetometer
from GenADCS.backends.shared.plotting import GyroscopePlot, MagnetometerPlot, plot

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def main(backend: str = "Rust", show: bool = False, save: Path | None = None):
    if not show:
        matplotlib.use("Agg")

    magnetometer = Magnetometer(
        position=np.zeros(3),
        orientation=IDENTITY,
        misalignment=IDENTITY,
        saturation_value=1e-3,
        noise=(5e-8) ** 2 * np.eye(3),
        bias=np.array([1e-7, -2e-7, 1.5e-7]),
    )
    gyroscope = Gyroscope(
        position=np.zeros(3),
        orientation=IDENTITY,
        misalignment=IDENTITY,
        saturation_value=10.0,
        noise=(1e-4) ** 2 * np.eye(3),
        bias=np.array([1e-4, -2e-4, 1.5e-4]),
    )
    satellite = Satellite(
        geometry=SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[]),
        adcs=ADCSSubsystem(sensors=[magnetometer, gyroscope], N=1),
    )
    environment = Environment(planetary_body=Earth(), magnetic_field=IGRF14())
    initial = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.015, 0.02)),
        orbit=OrbitalState.from_cartesian(
            position=(6_878_137.0, 0.0, 0.0),
            velocity=(0.0, 7_612.6, 0.0),
            julian_date=2_461_000.5,
        ),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=120.0, progress=False)
    result = simulate(
        satellite,
        environment,
        DynamicsConfig(forces=[], torques=[]),
        initial,
        solver,
        backend=backend,
        seed=42,
        resultsformat=ResultsFormat(
            N=2,
            magnetometer_clean=True,
            magnetometer_reading=True,
            gyroscope_clean=True,
            gyroscope_reading=True,
        ),
    )

    run = result.satellites["sat_000"]
    mag_error = np.linalg.norm(run.magnetometer_reading[-1] - run.magnetometer_clean[-1])
    gyro_error = np.linalg.norm(run.gyroscope_reading[-1] - run.gyroscope_clean[-1])
    print(f"{result.backend}: {len(run.times_s)} samples, magnetometer + gyroscope only")
    print(f"final |mag reading - clean|: {mag_error:.3e} T (bias + noise)")
    print(f"final |gyro reading - clean|: {gyro_error:.3e} rad/s (bias + noise)")

    fig, _ = plot(
        result,
        MagnetometerPlot(title="Magnetometer"),
        GyroscopePlot(title="Gyroscope"),
        layout=(2, 1),
        title="03 - Sensor readings vs clean truth",
        show=show,
    )
    if save is not None:
        save.mkdir(parents=True, exist_ok=True)
        fig.savefig(save / "03_sensors.png", dpi=150)
        print(f"saved {save / '03_sensors.png'}")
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
