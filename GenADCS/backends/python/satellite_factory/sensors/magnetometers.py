"""Magnetometer presets ported from GenADCS 0.2.2 ``create_cubesat_MTM``.

0.2.2 built one single-axis ``MTM`` per channel. 3.0 magnetometers are
three-axis, so each orthonormal triad of ``axes`` rows becomes one
:class:`Magnetometer` with noise covariance ``diag(std**2)`` and a per-channel
:class:`Bias`. Readings are in tesla. A random default bias is drawn from
``rng`` (a ``numpy.random.Generator`` or a seed). ``bias`` and ``noise``
overrides hold one entry per returned sensor: a ``Bias`` or 3-vector, and a
3x3 covariance.
"""

__all__ = [
    "create_gnb_magnetometer",
    "create_isis_magnetometer",
    "create_adis16405_magnetometers",
    "create_bmx055_magnetometers",
    "create_honeywell_lightsail2_magnetometers",
    "create_hmc5883l_magnetometers",
    "create_micromag3_magnetometers",
]

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Magnetometer

from .._common import MAGNETOMETER_SATURATION, RandomSource, generator, random_unit_vector
from ._triads import build_triads


def _channels(axes: ArrayLike) -> int:
    return int(np.atleast_2d(np.asarray(axes, dtype=float)).shape[0])


def create_isis_magnetometer(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
    *,
    rng: RandomSource = None,
) -> list[Magnetometer]:
    r"""Create an ISIS magnetometer triad.

    Default error model provenance:
        Package-level representative simulation values, not traceable vendor
        or flight-calibration values: a random bias of magnitude
        :math:`\mathcal{U}(10^{-9}, 10^{-7})` T in a random direction, a
        ``1e-9 T/sqrt(s)`` bias random walk and ``3e-7 T`` noise.

    Source for hardware identity:
        https://satsearch.co/products/isis-isis-magnetorquer-board-i-mtq
    """
    rand = generator(rng) if bias is None else None
    e_bias = (
        random_unit_vector(rand, 3) * rand.uniform(1e-9, 1e-7) if rand is not None else 0.0
    )
    return build_triads(
        Magnetometer, axes, MAGNETOMETER_SATURATION, 3e-7, e_bias, 1e-9,
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_gnb_magnetometer(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
) -> list[Magnetometer]:
    r"""Create the nominal BRITE/GNB three-axis magnetometer.

    The BRITE ADCS design gives magnetometer noise ``2.0e-7 T`` and worst-case
    bias ``4.0e-6 T``. The factory represents the latter as a bounded
    per-axis bias uncertainty because no fixed flight bias vector was found.
    The ``1.0e-9 T/sqrt(s)`` bias random walk is a conservative modeling
    assumption, not a source-backed BRITE/GNB calibration value.
    """
    return build_triads(
        Magnetometer, axes, MAGNETOMETER_SATURATION, 2.0e-7, 0.0, 1.0e-9, (-4.0e-6, 4.0e-6),
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_honeywell_lightsail2_magnetometers(
    axes: ArrayLike | None = None,
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
) -> list[Magnetometer]:
    r"""Create the two LightSail 2 three-axis Honeywell magnetometers.

    LightSail 2 had one 3-axis unit on the +X solar panel and one on the +Y
    solar panel. Exact sensor-to-body rotation matrices are not encoded here,
    so each unit is an orthogonal triad in body axes. The published 1-sigma
    noise is ``0.2 uT``; no fixed bias is assigned.
    """
    if axes is None:
        axes = np.vstack((np.eye(3), np.eye(3)))
    return build_triads(
        Magnetometer, axes, MAGNETOMETER_SATURATION, 0.2e-6,
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_adis16405_magnetometers(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
    *,
    rng: RandomSource = None,
) -> list[Magnetometer]:
    r"""Create the ADIS16405 integrated magnetometer channels used on RAX.

    Default error model provenance:
        ``bias`` defaults to a Gaussian initial bias with 400 nT one-sigma
        component error and ``noise`` to 125 nT output-noise RMS. These are
        ADIS16405 component characterization values reported for the RAX
        attitude-determination system, not a fixed RAX flight bias vector.

    Source:
        J. C. Springmann, *Satellite Attitude Determination with Low-Cost
        Sensors*, Ph.D. dissertation, University of Michigan, 2013,
        https://hdl.handle.net/2027.42/102312
    """
    e_bias = generator(rng).normal(0.0, 400e-9, size=_channels(axes)) if bias is None else 0.0
    return build_triads(
        Magnetometer, axes, MAGNETOMETER_SATURATION, 125e-9, e_bias,
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_micromag3_magnetometers(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
) -> list[Magnetometer]:
    r"""Create the PNI MicroMag3 magnetometer channels used on RAX.

    Default error model provenance:
        ``noise`` defaults to the 100 nT Gaussian magnetometer noise used in
        the RAX sensor-error simulations. The default constant ``bias`` is zero
        because the RAX flight calibration treated the MicroMag3 error as
        scale-factor, nonorthogonality, constant-bias and current-dependent
        terms, not as a single published mission bias vector.

    Source:
        J. C. Springmann, *Satellite Attitude Determination with Low-Cost
        Sensors*, Ph.D. dissertation, University of Michigan, 2013,
        https://hdl.handle.net/2027.42/102312
    """
    return build_triads(
        Magnetometer, axes, MAGNETOMETER_SATURATION, 100e-9,
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_bmx055_magnetometers(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
) -> list[Magnetometer]:
    r"""Create one Bosch Sensortec BMX055 magnetometer triad used on MOVE-II.

    Default error model provenance:
        ``bias`` defaults to the MOVE-II HIL simulation vector
        ``[2.0e-6, -3.0e-6, 3.0e-6] T`` for one triad and ``noise`` to
        additive Gaussian white noise with ``sigma = 5.0e-7 T``. Scale factor,
        misalignment, quantization and filtering in the source are not
        represented.

    Source:
        J. Kiesbye, Hardware-in-the-Loop Verification of the Distributed,
        Magnetorquer-Based Attitude Determination & Control System of the
        CubeSat MOVE-II, Master's thesis RT-MA 2017/16, TU Munich,
        https://mediatum.ub.tum.de/doc/1483411/document.pdf
    """
    return build_triads(
        Magnetometer, axes, MAGNETOMETER_SATURATION, 5.0e-7,
        np.tile([2.0e-6, -3.0e-6, 3.0e-6], _channels(axes) // 3),
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )


def create_hmc5883l_magnetometers(
    axes: ArrayLike = np.eye(3),
    bias: Any = None,
    noise: Any = None,
    estimate_bias: bool = False,
    *,
    rng: RandomSource = None,
) -> list[Magnetometer]:
    r"""Create one ESTCube-1 Honeywell HMC5883L magnetometer triad.

    Default error model provenance:
        ``bias`` defaults to a uniform initial bias over +/-2400 nT, bounded to
        that range. The ESTCube-1 preflight simulator modeled magnetic-field
        direction noise as Gaussian 1.6 deg; ``noise`` approximates it as a
        transverse component error ``50 uT * sin(1.6 deg)`` for a
        representative 50 uT field.

    Source:
        A. Slavinskis et al., Flight Results of ESTCube-1 Attitude
        Determination System, Journal of Aerospace Engineering 29 (2016),
        doi:10.1061/(ASCE)AS.1943-5525.0000504
    """
    bound = 2400e-9
    e_bias = generator(rng).uniform(-bound, bound, size=_channels(axes)) if bias is None else 0.0
    return build_triads(
        Magnetometer, axes, MAGNETOMETER_SATURATION, 50e-6 * np.sin(1.6 * np.pi / 180.0),
        e_bias, 0.0, (-bound, bound),
        bias_override=bias, noise_override=noise, estimate_bias=estimate_bias,
    )
