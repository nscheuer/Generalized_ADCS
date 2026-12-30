"""Body-face photodiodes in the public examples read the Sun from their own face (issue #1070)."""

from importlib import import_module

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors.coarse_sun_sensor import (
    CoarseSunSensor,
)

IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
FACES = ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])


@pytest.mark.parametrize(
    "name",
    [
        "plotting.sensors.flagship_leo_all_sensors",
        "plotting.estimators.flagship_leo_all_sensors",
        "hardware.OBC_subsystem.example_obc_godot",
    ],
)
def test_face_photodiode_reads_sun_on_its_own_face(name: str) -> None:
    mount = import_module(f"GenADCS.examples.other.{name}")._mount
    # Same construction as the examples: boresight +Z in sensor axes, mounted per face.
    diodes = [
        CoarseSunSensor(
            np.asarray(face, dtype=float) * 0.9,
            mount(face),
            IDENTITY,
            np.array([0.0, 0.0, 1.0]),
            1.0,
            1.0,
            2.5e-5,
            0.0,
            np.deg2rad(80.0),
        )
        for face in FACES
    ]
    for i, sun in enumerate(FACES):
        sun = np.asarray(sun, dtype=float)
        readings = [d.noiseless_biasfree_measurement(sun, IDENTITY) for d in diodes]
        expected = np.zeros(len(FACES))
        expected[i] = 1.0
        np.testing.assert_allclose(readings, expected, atol=1e-12)
