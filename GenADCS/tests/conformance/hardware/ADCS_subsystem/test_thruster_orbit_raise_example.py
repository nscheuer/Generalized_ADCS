"""The thruster orbit-raise example raises the orbit on every backend.

The example burns a 0.5 N thruster for 300 s (telecommands at 120 s and 420 s)
on a 12 kg satellite in a 6878.137 km circular orbit, thrust held along the
initial velocity direction. A tangential burn of dv = F t / m = 12.5 m/s raises
the semi-major axis by 2 a dv / v = 22.6 km. The thrust direction is fixed in
inertial space while the velocity turns by n t = 26.6 deg by the end of the
burn, so the rise lies between cos(26.6 deg) and 1 times that value. With the
attitude quaternion read the wrong way round the same burn lowers the orbit by
about 21 km.
"""

from importlib import import_module
import math
import sys
from typing import Any

import numpy as np
import pytest

EXAMPLE = "GenADCS.examples.other.hardware.ADCS_subsystem.actuators.example_thruster_orbit_raise"
MU = 3.986004418e14  # m^3/s^2
RADIUS = 6_878_137.0  # m
THRUST, MASS, BURN_S, BURN_END_S = 0.5, 12.0, 300.0, 420.0


def _semi_major_axis(position: np.ndarray, velocity: np.ndarray) -> float:
    return 1.0 / (2.0 / np.linalg.norm(position) - velocity @ velocity / MU)


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
@pytest.mark.parametrize("backend", ("Python", "C", "Rust"))
def test_orbit_raise_example_raises_semi_major_axis(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(sys, "path", list(sys.path))
    example: Any = import_module(EXAMPLE)
    try:
        result = example.main(backend=backend, show=False)
    finally:
        plt.close("all")

    rows = result.satellites["sat_000"]
    position = np.asarray(rows.satellite_position)
    velocity = np.asarray(rows.satellite_velocity)
    rise = _semi_major_axis(position[-1], velocity[-1]) - _semi_major_axis(
        position[0], velocity[0]
    )

    speed = math.sqrt(MU / RADIUS)
    tangential_rise = 2.0 * RADIUS * (THRUST * BURN_S / MASS) / speed
    turn = speed / RADIUS * BURN_END_S
    assert tangential_rise == pytest.approx(22.59e3, rel=1e-3)
    assert 0.99 * math.cos(turn) * tangential_rise < rise < 1.01 * tangential_rise
