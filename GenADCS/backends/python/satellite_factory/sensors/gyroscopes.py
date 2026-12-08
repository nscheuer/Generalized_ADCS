"""Gyroscope presets ported from GenADCS 0.2.2 ``create_cubesat_gyro``.

0.2.2 built one single-axis ``Gyro`` per channel. 3.0 gyroscopes are
three-axis, so each orthonormal triad of ``axes`` rows becomes one
:class:`Gyroscope` with noise covariance ``diag(std**2)`` and a per-channel
:class:`Bias`. Rates are in rad/s. A random default bias is drawn from
``rng`` (a ``numpy.random.Generator`` or a seed). ``bias`` and ``noise``
overrides hold one entry per returned sensor: a ``Bias`` or 3-vector, and a
3x3 covariance.
"""

__all__ = [
    "create_analog_devices_pib_gyros",
    "create_gnb_rate_sensors",
    "create_ICM20948_IMU",
    "create_adis16405_gyros",
    "create_bmx055_gyros",
    "create_itg3200_gyros",
    "create_intrepid_mainboard_gyros",
]

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope

from .._common import (
    DEG2RAD,
    GYROSCOPE_SATURATION,
    RandomSource,
    generator,
    random_unit_vector,
)
from ._triads import build_triads


def _channels(axes: ArrayLike) -> int:
    return int(np.atleast_2d(np.asarray(axes, dtype=float)).shape[0])


def create_ICM20948_IMU(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
    *,
    rng: RandomSource = None,
) -> list[Gyroscope]:
    r"""Create an ICM-20948 gyro triad.

    Default error model provenance:
        Package-level representative simulation values for BeaverCube-style
        examples, not tied to a data sheet or flight calibration: a random
        bias of magnitude :math:`\mathcal{U}(0.01, 0.2)` deg/s in a random
        direction, a ``0.0004 deg/s/sqrt(s)`` bias random walk and
        ``0.03 deg/s`` noise.
    """
    e_bias = 0.0
    if bias is None:
        rand = generator(rng)
        e_bias = random_unit_vector(rand, 3) * rand.uniform(0.01, 0.2) * DEG2RAD
    return build_triads(
        Gyroscope, axes, GYROSCOPE_SATURATION, 0.03 * DEG2RAD, e_bias, 0.0004 * DEG2RAD,
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_gnb_rate_sensors(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
) -> list[Gyroscope]:
    r"""Create the nominal BRITE/GNB orthogonal rate-sensor triad.

    The BRITE ADCS design gives gyro noise density ``0.05 deg/s/sqrt(Hz)`` and
    long-term bias variation ``0.2 deg/s``. The factory represents the bias
    variation as a bounded per-axis bias uncertainty, with ``0.0004
    deg/s/sqrt(s)`` used as a conservative assumed bias random walk.
    """
    bound = 0.2 * DEG2RAD
    return build_triads(
        Gyroscope, axes, GYROSCOPE_SATURATION, 0.05 * DEG2RAD, 0.0, 0.0004 * DEG2RAD,
        (-bound, bound),
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_analog_devices_pib_gyros(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
) -> list[Gyroscope]:
    r"""Create the LightSail 2 primary PIB gyro triad.

    The default biases are the Dec 2020-Feb 2021 flight cross-calibration
    values ``[0.47837, 0.14098, 0.043055] deg/s`` and the default white-noise
    standard deviation is ``0.27 deg/s`` per axis.
    """
    return build_triads(
        Gyroscope, axes, GYROSCOPE_SATURATION, 0.27 * DEG2RAD,
        np.tile(np.array([0.47837, 0.14098, 0.043055]) * DEG2RAD, _channels(axes) // 3),
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_intrepid_mainboard_gyros(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
) -> list[Gyroscope]:
    r"""Create the LightSail 2 secondary mainboard gyro triad.

    These gyros were uncalibrated and used in modes that did not require
    accurate attitude knowledge. The default ``noise`` uses ``1 deg/s`` per
    axis as a conservative white-noise floor so estimator covariances stay
    non-singular; it is a modeling assumption, not a calibration value.
    """
    return build_triads(
        Gyroscope, axes, GYROSCOPE_SATURATION, 1.0 * DEG2RAD,
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_adis16405_gyros(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
    *,
    rng: RandomSource = None,
) -> list[Gyroscope]:
    r"""Create the Analog Devices ADIS16405 gyro channels used on RAX-1 and RAX-2.

    Default error model provenance:
        ``bias`` defaults to a Gaussian turn-on bias with 3 deg/s one-sigma
        component error, a ``3.14e-5 rad/s^(3/2)`` rate random walk, and
        bounds of the reported 0.007 deg/s in-run stability around the sampled
        turn-on bias. ``noise`` defaults to 0.9 deg/s output-noise RMS. The
        reported angle random walk ``4.89e-4 rad/s^(1/2)`` is not represented.

    Source:
        J. C. Springmann, *Satellite Attitude Determination with Low-Cost
        Sensors*, Ph.D. dissertation, University of Michigan, 2013,
        https://hdl.handle.net/2027.42/102312
    """
    e_bias = 0.0
    stability = 0.007 * DEG2RAD
    if bias is None:
        e_bias = generator(rng).normal(0.0, 3.0 * DEG2RAD, size=_channels(axes))
    return build_triads(
        Gyroscope, axes, GYROSCOPE_SATURATION, 0.9 * DEG2RAD, e_bias, 3.14e-5,
        (np.asarray(e_bias) - stability, np.asarray(e_bias) + stability),
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_bmx055_gyros(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
) -> list[Gyroscope]:
    r"""Create one Bosch Sensortec BMX055 gyroscope triad used on MOVE-II.

    Default error model provenance:
        ``bias`` defaults to the MOVE-II HIL simulation vector
        ``[1.75e-3, 3.49e-3, -1.75e-3] rad/s`` for one triad and ``noise`` to
        ``sigma = 8.727e-4 rad/s``. Scale factor, misalignment, quantization,
        filtering and bias random walk in the source are not represented.

    Source:
        J. Kiesbye, Hardware-in-the-Loop Verification of the Distributed,
        Magnetorquer-Based Attitude Determination & Control System of the
        CubeSat MOVE-II, Master's thesis RT-MA 2017/16, TU Munich,
        https://mediatum.ub.tum.de/doc/1483411/document.pdf
    """
    return build_triads(
        Gyroscope, axes, GYROSCOPE_SATURATION, 8.727e-4,
        np.tile([1.75e-3, 3.49e-3, -1.75e-3], _channels(axes) // 3),
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_itg3200_gyros(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
    *,
    rng: RandomSource = None,
) -> list[Gyroscope]:
    r"""Create one ESTCube-1 InvenSense ITG-3200 gyro triad.

    Default error model provenance:
        ``bias`` defaults to a uniform initial bias over +/-0.5 deg/s per
        channel, bounded to that range, and ``noise`` to Gaussian 1.8 deg/s.
        These are the ESTCube-1 preflight simulator values.

    Source:
        A. Slavinskis et al., Flight Results of ESTCube-1 Attitude
        Determination System, Journal of Aerospace Engineering 29 (2016),
        doi:10.1061/(ASCE)AS.1943-5525.0000504
    """
    bound = 0.5 * DEG2RAD
    e_bias = generator(rng).uniform(-bound, bound, size=_channels(axes)) if bias is None else 0.0
    return build_triads(
        Gyroscope, axes, GYROSCOPE_SATURATION, 1.8 * DEG2RAD, e_bias, 0.0, (-bound, bound),
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )
