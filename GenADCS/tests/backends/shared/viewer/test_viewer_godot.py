"""Read a Python export with the actual viewer, without a display or a GPU."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.shared.simulationresult.satellite_configuration import (
    from_satellite,
)
from GenADCS.backends.shared.simulationresult.simulationresult import (
    SatelliteResult,
    SimulationResult,
)
from GenADCS.backends.shared.viewer import binary_manager
from GenADCS.backends.shared.viewer.from_results import results_to_vizlog


def test_headless_godot_reads_export(tmp_path: Path) -> None:
    if not os.environ.get("ADCS_VIEWER_BIN"):
        pytest.skip("Set ADCS_VIEWER_BIN to run the headless viewer suite")
    times = np.arange(121.0)
    radius = 7.0e6
    speed = np.sqrt(3.986004415e14 / radius)
    phase = times * (speed / radius)
    x, y, z = np.cos(phase), np.sin(phase), np.zeros_like(times)
    # GenADCS stores inertial to body. In the viewer body +X points along inertial +Y.
    q = np.array([1.0, 0.0, 0.0, -1.0]) / np.sqrt(2)
    fields = {
        "satellite_position": radius * np.column_stack((x, y, z)),
        "satellite_velocity": speed * np.column_stack((-y, x, z)),
        "satellite_attitude": np.tile(q, (len(times), 1)),
        "satellite_rate": np.zeros((len(times), 3)),
    }
    satellite = Satellite(SatelliteGeometry(10.0, np.eye(3)))
    rows = SatelliteResult(times, fields, from_satellite(satellite, "Python"))
    sim = SimulationResult(2460310.5, 1, "Python", {"sat_000": rows})
    log = results_to_vizlog(sim, tmp_path / "orbit")
    project = Path(binary_manager.__file__).parent / "viewer"
    run = subprocess.run(
        [
            str(binary_manager.find_viewer()),
            "--headless",
            "--path",
            str(project),
            "--script",
            "res://tests/run_tests.gd",
            "--",
            "--fixture",
            str(log),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=90,
        check=False,
    )
    assert run.returncode == 0, run.stdout
    assert "SCRIPT ERROR:" not in run.stdout, run.stdout
    assert "ALL PASSED" in run.stdout, run.stdout
