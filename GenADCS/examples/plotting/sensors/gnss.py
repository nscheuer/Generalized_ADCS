"""Plot GNSS position and velocity measurements in two panels."""

# Select the backend for this example: "rust", "cpp", or "python".
backend = "python"

if backend not in ("rust", "cpp", "python"):
    raise ValueError("backend must be rust, cpp, or python")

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
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import GNSS
from GenADCS.backends.shared.plotting import GNSSPositionPlot, GNSSVelocityPlot, plot

def main():
    sigma = np.array([8., 8., 8., .02, .02, .02])
    gnss = GNSS(np.diag(sigma**2), np.array([2., -3., 1., .005, -.004, .003]))
    satellite = Satellite(SatelliteGeometry(12., np.diag((.13, .10, .05)), panels=[]),
                          ADCSSubsystem(sensors=[gnss]))
    state = State(AttitudeState((1., 0., 0., 0.), (0., 0., 0.)),
        OrbitalState.from_cartesian((6_878_137., 0., 0.), (0., 7_612.6, 0.), 2_461_000.5))
    result = simulate(satellite, Environment(planetary_body=Earth()), DynamicsConfig(), state,
        CoupledSolver(CoupledRK4Propagator(.25), tf=60., progress=True),
        resultsformat=ResultsFormat(gnss_clean=True, gnss_reading=True), backend={"python": "Python", "cpp": "C", "rust": "Rust"}[backend])
    plot(result, GNSSPositionPlot(), GNSSVelocityPlot(), layout=(2, 1),
         title="GNSS Position and Velocity", show=False)
    import matplotlib.pyplot as plt
    plt.show()
    return result

if __name__ == '__main__':
    main()
