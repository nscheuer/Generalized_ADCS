"""Earth-horizon presets ported from GenADCS 0.2.2 ``create_earth_horizon``.

0.2.2's ``EarthHorizonSensor`` becomes 3.0's two-axis
:class:`FineEarthSensor`, which reads two angles of the Earth direction about
its +Z boresight. The 0.2.2 half-cone field of view becomes the same limit on
both angles, ``fov_half_angles = (fov, fov)``, so the field of view is square
rather than round; and the per-axis noise becomes ``diag(sigma**2, sigma**2)``.
"""

__all__ = [
    "create_generic_earth_horizon",
    "create_irst_horizon_sensor",
]

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import FineEarthSensor

from .._common import IDENTITY_QUATERNION, boresight_mounting


def create_generic_earth_horizon(
    boresight: ArrayLike = np.array([0.0, 0.0, -1.0]),
    fov_deg: float = 90.0,
    noise_deg: float = 0.5,
) -> FineEarthSensor:
    r"""Create a generic Earth horizon sensor.

    :param boresight: Sensor boresight in the body frame; nadir (-Z) by default.
    :param fov_deg: Half-angle field of view on each axis [deg].
    :param noise_deg: 1-sigma measurement noise per axis [deg].
    """
    sigma = np.deg2rad(noise_deg)
    half_angle = np.deg2rad(fov_deg)
    return FineEarthSensor(
        np.zeros(3),
        boresight_mounting(boresight),
        IDENTITY_QUATERNION.copy(),
        np.diag([sigma**2, sigma**2]),
        np.zeros(2),
        np.array([half_angle, half_angle]),
    )


def create_irst_horizon_sensor(
    boresight: ArrayLike = np.array([0.0, 0.0, -1.0]),
) -> FineEarthSensor:
    r"""Create an infrared scanning telescope (IRST) Earth horizon sensor.

    Typical performance for a miniaturized IR horizon sensor: 60 deg half-cone
    field of view and about 0.25 deg (1-sigma per axis) nadir accuracy.
    """
    return create_generic_earth_horizon(boresight, 60.0, 0.25)
