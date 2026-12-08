"""Magnetorquer presets ported from GenADCS 0.2.2 ``create_cubesat_MTQ``.

0.2.2's ``MTQ(axis, max_torque, bias, noise)`` becomes 3.0's
:class:`Magnetorquer(position, orientation, max_dipole, noise, bias)`; its
``max_torque`` was the dipole limit in A m^2. Bias and noise are floats in
3.0; a 0.2.2-style ``Bias`` passed in is reduced to its initial value.
"""

__all__ = [
    "create_estcube1_magnetorquers",
    "create_gnb_air_core_magnetorquers",
    "create_isis_magnetorquer_board",
    "create_moveii_pcb_magnetorquers",
    "create_stras_space_torque_rods",
]

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.bias import Bias
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators import Magnetorquer

from .._common import scalar_value


def _magnetorquers(
    axes: ArrayLike,
    max_dipole: float,
    bias: Sequence[float | Bias] | None,
    noise: Sequence[float] | None,
) -> list[Magnetorquer]:
    rows = np.atleast_2d(np.asarray(axes, dtype=float))
    count = rows.shape[0]
    biases = [0.0] * count if bias is None else [scalar_value(b, "bias") for b in bias]
    noises = [0.0] * count if noise is None else [scalar_value(n, "std_noise") for n in noise]
    if len(biases) != count or len(noises) != count:
        raise ValueError("bias and noise must have one entry per axis")
    return [
        Magnetorquer(
            (0.0, 0.0, 0.0),
            (float(axis[0]), float(axis[1]), float(axis[2])),
            max_dipole,
            noise=noises[j],
            bias=biases[j],
        )
        for j, axis in enumerate(rows)
    ]


def create_isis_magnetorquer_board(
    axes: ArrayLike = np.eye(3),
    bias: Sequence[float | Bias] | None = None,
    noise: Sequence[float] | None = None,
) -> list[Magnetorquer]:
    r"""Create the ISIS Magnetorquer Board (iMTQ) three-axis set, 0.2 A m^2 per axis.

    0.2.2 computed a random bias and a 1e-4 noise and then overwrote both
    with zero, so the defaults are zero here too.

    Source for hardware identity:
        https://satsearch.co/products/isis-isis-magnetorquer-board-i-mtq
    """
    return _magnetorquers(axes, 0.2, bias, noise)


def create_gnb_air_core_magnetorquers(
    axes: ArrayLike = np.eye(3),
    bias: Sequence[float | Bias] | None = None,
    noise: Sequence[float] | None = None,
) -> list[Magnetorquer]:
    r"""Create the nominal BRITE/GNB three-axis air-core coil set.

    The BRITE ADCS design gives three orthogonal magnetorquers with maximum
    dipole ``0.12 A m^2``. No source-backed dipole noise or bias values were
    found, so the default error models are zero unless supplied by the caller.
    """
    return _magnetorquers(axes, 0.12, bias, noise)


def create_stras_space_torque_rods(
    axes: ArrayLike = np.eye(3),
    bias: Sequence[float | Bias] | None = None,
    noise: Sequence[float] | None = None,
) -> list[Magnetorquer]:
    r"""Create the LightSail 2 three-axis magnetic torque-rod set.

    LightSail 2 used three Stras Space torque rods with maximum dipole
    ``1.0 A m^2``. Public sources do not provide dipole noise or bias values,
    so the default error models are zero unless supplied by the caller.
    """
    return _magnetorquers(axes, 1.0, bias, noise)


def create_estcube1_magnetorquers(
    axes: ArrayLike = np.eye(3),
    bias: Sequence[float | Bias] | None = None,
    noise: Sequence[float] | None = None,
) -> list[Magnetorquer]:
    r"""Create the nominal ESTCube-1 electromagnetic coil set.

    ESTCube-1 used three electromagnetic coils with nominal axes aligned to the
    spacecraft body axes and approximately 0.1 A m^2 nominal dipole authority per
    coil. Flight results reported substantial actuator nonidealities, including
    axis misalignment, positive/negative gain asymmetry, and residual magnetic
    moment; this factory captures the nominal dipole limit only unless explicit
    ``bias`` or ``noise`` values are supplied.

    Sources: Ehrpais et al. 2016, Nanosatellite spin-up using magnetic
    actuators: ESTCube-1 flight results, Acta Astronautica 128
    (doi:10.1016/j.actaastro.2016.07.032), and Slavinskis et al. 2016, Flight
    results of ESTCube-1 attitude determination system, Journal of Aerospace
    Engineering 29 (doi:10.1061/(ASCE)AS.1943-5525.0000504).
    """
    return _magnetorquers(axes, 0.1, bias, noise)


def create_moveii_pcb_magnetorquers(
    axes: ArrayLike = np.eye(3),
    bias: Sequence[float | Bias] | None = None,
    noise: Sequence[float] | None = None,
) -> list[Magnetorquer]:
    r"""Create a simplified MOVE-II custom PCB-coil magnetorquer set.

    MOVE-II used six in-house PCB-integrated magnetorquer coils distributed over
    the ADCS panels. The published summary gives approximately 0.05 A m^2 per
    coil and 0.10 A m^2 per axis at room temperature. Because the exact
    per-panel body-axis sign table was not recovered, this helper returns a
    three-axis equivalent commandable set with 0.10 A m^2 per axis.

    Default error model provenance:
        No stochastic dipole-noise value was found. The source reports a
        residual magnetic moment of ``[-0.001, 0.012, -0.045] A m^2``; that is a
        spacecraft disturbance (see ``create_moveii_cubesat``), not
        command-channel noise, so ``bias`` and ``noise`` default to zero.

    Source:
        Messmann et al., Magnetic Attitude Control for the MOVE-II Mission,
        EUCASS 2017 (doi:10.13009/EUCASS2017-664).
    """
    return _magnetorquers(axes, 0.10, bias, noise)
