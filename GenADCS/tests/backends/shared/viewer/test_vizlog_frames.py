"""Independent wire and scene checks for the viewer, without a display."""

import json
import struct
from pathlib import Path

import numpy as np

from GenADCS import Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.satellite_geometry import SatellitePanel
from GenADCS.backends.shared.simulationresult import SatelliteResult, SimulationResult
from GenADCS.backends.shared.simulationresult.satellite_configuration import (
    from_satellite,
)
from GenADCS.backends.shared.viewer import results_to_vizlog
from GenADCS.backends.shared.viewer.protocol import (
    MsgType,
    encode_block,
    encode_row,
    pack_frame,
)


def test_scene_panel_and_body_to_inertial_rotation(tmp_path: Path) -> None:
    # Pitching the panel +90 degrees turns its local +Z normal into body +X.
    panel = SatellitePanel((0.1, 0.2, 0.3), (0.0, np.pi / 2, 0.0), (0.2, 0.3))
    sat = Satellite(SatelliteGeometry(5.0, np.eye(3), panels=[panel]))
    # The simulator stores inertial to body, here +90 degrees about Z. Flip
    # the sign at the next sample to check the viewer's sign continuity.
    h = np.sqrt(0.5)
    fields = {
        "satellite_attitude": np.array([[h, 0, 0, h], [-h, 0, 0, -h]]),
        "satellite_position": np.array([[7e6, 0, 0], [7e6, 7500, 0]]),
        "satellite_velocity": np.array([[0, 7500, 0], [0, 7500, 0]]),
    }
    rows = SatelliteResult(np.array([0.0, 1.0]), fields, from_satellite(sat, "Python"))
    result = SimulationResult(2460310.5, 1, "Python", {"sat_000": rows})
    path = results_to_vizlog(result, tmp_path / "case.vizlog")
    scene = json.loads((path / "scene.json").read_text(encoding="utf-8"))
    face = scene["panels"][0]
    np.testing.assert_allclose(face["position_body_m"], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(face["normal_body"], [1, 0, 0], atol=1e-15)
    np.testing.assert_allclose(face["x_axis_body"], [0, 0, -1], atol=1e-15)
    np.testing.assert_allclose(face["y_axis_body"], [0, 1, 0], atol=1e-15)
    np.testing.assert_allclose(face["area_m2"], 0.06)
    run = path / "runs" / "sat_000"
    np.testing.assert_allclose(
        np.fromfile(run / "r_sc.f64", "<f8"), [7000, 0, 0, 7000, 7.5, 0]
    )
    # The viewer rotates body +X to inertial -Y, the inverse of the input.
    q = np.fromfile(run / "q_gcrs_body.f64", "<f8").reshape(2, 4)
    np.testing.assert_allclose(q[0], q[1], atol=1e-15)
    w, x, y, z = q[0]
    axis = [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)]
    np.testing.assert_allclose(axis, [0, -1, 0], atol=1e-15)


def test_v1_wire_order() -> None:
    """A row interleaves fields, while a block stores one whole channel at a time."""
    row = encode_row("a", np.array([1, 2, 3]))
    assert pack_frame(MsgType.ROW, row, seq=7) == struct.pack(
        "<4sHHIQHc3d", b"ADVZ", 1, 3, 27, 7, 1, b"a", 1, 2, 3
    )
    block = encode_block("a", 8, [np.array([[1], [4]]), np.array([[2, 3], [5, 6]])])
    assert block == struct.pack("<HcII6d", 1, b"a", 8, 2, 1, 4, 2, 3, 5, 6)
