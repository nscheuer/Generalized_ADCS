"""GNSS receiver preset ported from GenADCS 0.2.2 ``create_cubesat_GPS``."""

__all__ = ["create_pumpkinspace_GPSRM1"]

from typing import Any

import numpy as np

from GenADCS.backends.python.bias import Bias
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import GNSS

from .._common import RandomSource, generator, random_unit_vector


def create_pumpkinspace_GPSRM1(
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
    *,
    rng: RandomSource = None,
) -> list[GNSS]:
    r"""Create a Pumpkin Space GPSRM 1 receiver model.

    Default error model provenance:
        Package-level representative simulation values, not vendor or flight
        calibration: a position bias of magnitude :math:`\mathcal{U}(1, 10)` m
        and a velocity bias of :math:`\mathcal{U}(0.1, 1)` m/s in random
        directions, bias random walks of ``0.01 m/sqrt(s)`` and
        ``1e-4 m/s/sqrt(s)``, and ``0.1`` (m, m/s) noise on every component.
        ``bias`` overrides with a ``Bias`` or 6-vector; ``noise`` with a 6x6
        covariance.

    Differs from 0.2.2: 0.2.2's GPS read the orbital state in km and km/s
    and reported in ECEF, so the same numbers there meant km-level position
    errors and velocity biases of up to 1 km/s. 3.0's :class:`GNSS` works in
    m and m/s in the inertial frame, and this preset reads the numbers in
    those units, which gives a receiver of plausible accuracy.

    Source for hardware identity:
        https://www.pumpkinspace.com/store/p58/GNSS_Receiver_Module_%28GPSRM_1%29_Kit.html
    """
    if bias is None:
        rand = generator(rng)
        position = random_unit_vector(rand, 3) * rand.uniform(1.0, 10.0)
        velocity = random_unit_vector(rand, 3) * rand.uniform(0.1, 1.0)
        bias = Bias(
            np.concatenate((position, velocity)),
            np.concatenate((0.01 * np.ones(3), 0.0001 * np.ones(3))),
        )
    elif not isinstance(bias, Bias):
        bias = np.asarray(bias, dtype=float)
    noise = np.eye(6) * 0.1**2 if noise is None else np.asarray(noise, dtype=float)
    return [GNSS(noise, bias, estimate_bias)]
