"""Plot star tracker quaternion readings as Earth enters its exclusion cone.

Run with ``venv/bin/python GenADCS/examples/other/plotting/sensors/star_tracker.py``.
"""

# Select the backend for this example: "rust", "cpp", or "python".
backend = "python"

if backend not in ("rust", "cpp", "python"):
    raise ValueError("backend must be rust, cpp, or python")

from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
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
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
)
from GenADCS.backends.shared.plotting import StarTrackerPlot, plot


def main():
    identity = np.array([1., 0., 0., 0.])
    tracker = AutonomousStarTracker(np.zeros(3), identity, identity, 1.,
                                    np.eye(3) * 1e-6, np.zeros(3),
                                    fov_half_angle=np.deg2rad(25.))
    geometry = SatelliteGeometry(12., np.eye(3) * .1, panels=[])
    satellite = Satellite(geometry, ADCSSubsystem(sensors=[tracker]))
    state = State(
        AttitudeState(identity, (0., -np.pi / 40., 0.)),
        OrbitalState.from_cartesian((6_878_137., 0., 0.), (0., 7_612.6, 0.), 2_461_000.5),
    )
    result = simulate(satellite, Environment(planetary_body=Earth(), ephemeris=DE421()), DynamicsConfig(), state,
                      CoupledSolver(CoupledRK4Propagator(.25), tf=20., progress=True),
                      resultsformat=ResultsFormat(autonomous_star_tracker_clean=True,
                                                  autonomous_star_tracker_reading=True), backend={"python": "Python", "cpp": "C", "rust": "Rust"}[backend])
    plot(result, StarTrackerPlot(), show=False)
    import matplotlib.pyplot as plt
    plt.show()
    return result


if __name__ == '__main__':
    main()
