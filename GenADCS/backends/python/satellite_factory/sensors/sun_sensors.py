"""Sun-sensor presets ported from GenADCS 0.2.2 ``create_cubesat_sunpair``.

0.2.2's ``SunSensor(axis, efficiency)`` becomes 3.0's
:class:`CoarseSunSensor` with ``normal = axis`` and ``sensitivity =
efficiency``; 0.2.2's ``SunPair`` becomes :class:`CoarseSunSensorPair`.
0.2.2 sensors had no field of view or saturation; 3.0 requires both, so a
:class:`CoarseSunSensor` sees its whole front hemisphere (``fov_half_angle =
pi/2``, which is where 0.2.2's ``max(cos, 0)`` reading is nonzero) and
saturates at twice its sensitivity. ``bias`` overrides hold one float or
``Bias`` per sensor; ``noise`` overrides hold one noise variance per sensor.
"""

__all__ = [
    "create_Clydespace_3U_array",
    "create_elmos_sun_sensors",
    "create_gnb_sun_sensors",
    "create_hamamatsu_s3931_sun_sensors",
    "create_nano_iss60_sun_sensors",
    "create_osram_sfh2430_sun_sensors",
]

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.bias import Bias
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    CoarseSunSensor,
    CoarseSunSensorPair,
)

from .._common import (
    DEG2RAD,
    IDENTITY_QUATERNION,
    SUN_SENSOR_SATURATION_FACTOR,
    RandomSource,
    axes_from_az_el_deg,
    generator,
    per_sensor,
)


def _sun_sensors(
    axes: ArrayLike,
    sensitivity: float,
    std_noise: float,
    bias: ArrayLike = 0.0,
    bounds: tuple[float, float] = (-np.inf, np.inf),
    *,
    bias_override: Any = None,
    noise_override: Any = None,
    estimate_bias: bool = False,
) -> list[CoarseSunSensor]:
    rows = np.atleast_2d(np.asarray(axes, dtype=float))
    count = rows.shape[0]
    if rows.shape[1] != 3:
        raise ValueError("axes must have rows of 3 components")
    initial = np.broadcast_to(np.asarray(bias, dtype=float), (count,))
    biases = per_sensor(bias_override, count, "bias")
    variances = per_sensor(noise_override, count, "noise")
    return [
        CoarseSunSensor(
            np.zeros(3),
            IDENTITY_QUATERNION.copy(),
            IDENTITY_QUATERNION.copy(),
            rows[j].copy(),
            sensitivity,
            SUN_SENSOR_SATURATION_FACTOR * sensitivity,
            std_noise**2 if variances is None else float(variances[j]),
            Bias(initial[j], 0.0, bounds) if biases is None else biases[j],
            np.pi / 2.0,
            estimate_bias,
        )
        for j in range(count)
    ]


def create_Clydespace_3U_array(
    axis: ArrayLike = np.array([1.0, 0.0, 0.0]),
    bias: float | Bias | None = None,
    noise: float | None = None,
    estimate_bias: bool = False,
    *,
    rng: RandomSource = None,
) -> list[CoarseSunSensorPair]:
    r"""Create a Clyde Space 3U solar-array Sun-sensor pair proxy.

    The two opposed array faces along ``axis`` read as one signed
    :class:`CoarseSunSensorPair` with efficiency ``0.3`` on both sides.

    Default error model provenance:
        Package-level representative simulation values for BeaverCube-style
        examples, not tied to a data sheet or flight calibration: a bias of
        :math:`0.3\,\mathcal{U}(0, 0.2)` with a ``3e-6 /sqrt(s)`` random walk
        and noise standard deviation ``3e-4``. ``noise`` overrides the noise
        variance.
    """
    sun_eff = 0.3
    if bias is None:
        bias = Bias(generator(rng).uniform(0.0, 0.2) * sun_eff, 0.00001 * sun_eff)
    variance = (0.001 * sun_eff) ** 2 if noise is None else float(noise)
    return [
        CoarseSunSensorPair(
            np.zeros(3),
            IDENTITY_QUATERNION.copy(),
            IDENTITY_QUATERNION.copy(),
            np.asarray(axis, dtype=float).copy(),
            (sun_eff, sun_eff),
            variance,
            bias,
            estimate_bias,
        )
    ]


def create_gnb_sun_sensors(
    axes: ArrayLike = np.vstack((np.eye(3), -np.eye(3))),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
) -> list[CoarseSunSensor]:
    r"""Create the final BRITE/GNB six-face dedicated Sun-sensor set.

    The public GNB summary gives one dedicated sensor per spacecraft face and
    accuracy/resolution specifications, but not statistical noise or bias
    values. The default noise uses ``sin(1 deg)`` as a conservative cosine
    measurement noise floor so estimator covariances stay non-singular; it is
    a modeling assumption, not a calibration value.
    """
    return _sun_sensors(
        axes, 1.0, np.sin(1.0 * DEG2RAD),
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_elmos_sun_sensors(
    axes: ArrayLike | None = None,
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
) -> list[CoarseSunSensor]:
    r"""Create the LightSail 2 coarse Sun-sensor set.

    LightSail 2 had four Elmos Sun sensors on deployable solar panels and one
    on the -Z spacecraft face. Exact deployed-panel boresights are not encoded,
    so panel sensors use a nominal +/-X/+Y layout and the -Z sensor uses the
    documented body vector. The default noise ``sin(5 deg)`` is a conservative
    modeling assumption, not a calibration value.
    """
    if axes is None:
        axes = np.array(
            [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
            ]
        )
    return _sun_sensors(
        axes, 1.0, np.sin(5.0 * DEG2RAD),
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_hamamatsu_s3931_sun_sensors(
    axes: ArrayLike = np.array([[1.0, 0.0, 0.0]]),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
    *,
    rng: RandomSource = None,
) -> list[CoarseSunSensor]:
    r"""Create ESTCube-1 Hamamatsu S3931 one-dimensional Sun-sensor channels.

    ESTCube-1 had six Sun-sensor assemblies, one per face, each with two
    S3931 one-dimensional PSDs. This helper returns one channel per row of
    ``axes``. The preflight simulator used angular noise of about 1.25 deg and
    initial angular bias uniform over +/-1 deg.

    Default error model provenance:
        ``bias`` is drawn uniformly over :math:`\pm\sin(1^\circ)` and bounded
        to it; ``noise`` is :math:`\sin(1.25^\circ)`. The finite +/-36.7 deg
        useful field of view and incidence-dependent covariance are not
        encoded.

    Source:
        A. Slavinskis et al., Flight Results of ESTCube-1 Attitude
        Determination System, Journal of Aerospace Engineering 29 (2016),
        doi:10.1061/(ASCE)AS.1943-5525.0000504
    """
    bound = np.sin(1.0 * DEG2RAD)
    count = np.atleast_2d(np.asarray(axes, dtype=float)).shape[0]
    e_bias = generator(rng).uniform(-bound, bound, size=count) if bias is None else 0.0
    return _sun_sensors(
        axes, 1.0, np.sin(1.25 * DEG2RAD), e_bias, (-bound, bound),
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_osram_sfh2430_sun_sensors(
    az_el_deg: ArrayLike | None = None,
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
) -> list[CoarseSunSensor]:
    r"""Create OSRAM SFH2430 photodiode channels used on RAX.

    One photodiode per ``(azimuth, elevation)`` row in degrees, with normal
    :math:`(\cos e \cos a, \cos e \sin a, \sin e)`; the default is one diode
    along +X. RAX-1 used 9 and RAX-2 used 17. The RAX estimator simulations
    used 0.05 V additive white noise with scale factors of about 2.5-4 V, so
    the sensitivity is 3.0 V and the noise 0.05 V. The additive bias is zero
    because the RAX calibration estimated scale factor and mounting angles
    instead.

    Source:
        J. C. Springmann and J. W. Cutler, On-Orbit Calibration of Photodiodes
        for Attitude Determination, Journal of Guidance, Control, and Dynamics
        37(6) (2014), doi:10.2514/1.G000175
    """
    if az_el_deg is None:
        az_el_deg = np.array([[0.0, 0.0]])
    return _sun_sensors(
        axes_from_az_el_deg(az_el_deg), 3.0, 0.05,
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_nano_iss60_sun_sensors(
    axes: ArrayLike = np.array([[1.0, 0.0, 0.0]]),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
) -> list[CoarseSunSensor]:
    r"""Create Solar MEMS NANO-ISS60 Sun-sensor proxies used on MOVE-II.

    The NANO-ISS60 is a two-axis analog Sun sensor; like 0.2.2, each is
    represented by one body-normal coarse Sun sensor per row of ``axes``.

    Default error model provenance:
        ``noise`` approximates the MOVE-II HIL angular noise ``0.06 deg`` as
        :math:`\sin(0.06^\circ)`. No nominal fixed bias was given, so ``bias``
        defaults to zero.

    Source:
        J. Kiesbye, Hardware-in-the-Loop Verification of the Distributed,
        Magnetorquer-Based Attitude Determination & Control System of the
        CubeSat MOVE-II, Master's thesis RT-MA 2017/16, TU Munich,
        https://mediatum.ub.tum.de/doc/1483411/document.pdf
    """
    return _sun_sensors(
        axes, 1.0, np.sin(0.06 * DEG2RAD),
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )
