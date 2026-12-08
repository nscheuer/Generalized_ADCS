"""Reaction-wheel presets ported from GenADCS 0.2.2 ``create_cubesat_RW``.

0.2.2's ``RW(axis, max_torque, J, h_max, bias, noise, h_meas_noise)`` becomes
3.0's :class:`ReactionWheel(position, orientation, rotational_inertia,
max_torque, max_momentum, noise, bias)`. Bias and noise are floats in 3.0; a
0.2.2-style ``Bias`` passed in is reduced to its initial value. 3.0 has no
wheel-momentum measurement yet, so 0.2.2's ``h_meas_noise`` has no home, and
the 3.0 plant does not yet apply wheel torque bias or noise (it rejects
nonzero values), so the presets default both to zero.
"""

__all__ = [
    "create_cubewheel_smallplus_rw",
    "create_sfl_reaction_wheels",
    "create_sinclair_interplanetary_momentum_wheel",
]

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.bias import Bias
from GenADCS.backends.python.hardware.ADCS_subsystem.actuators import ReactionWheel

from .._common import scalar_value


def _wheel(
    axis: ArrayLike,
    rotational_inertia: float,
    max_torque: float,
    max_momentum: float,
    bias: float | Bias,
    noise: float,
) -> ReactionWheel:
    a = np.asarray(axis, dtype=float)
    if a.shape != (3,):
        raise ValueError("axis must be a 3-vector")
    return ReactionWheel(
        (0.0, 0.0, 0.0),
        (float(a[0]), float(a[1]), float(a[2])),
        rotational_inertia,
        max_torque,
        max_momentum,
        noise=scalar_value(noise, "std_noise"),
        bias=scalar_value(bias, "bias"),
    )


def create_cubewheel_smallplus_rw(
    axis: ArrayLike = np.array([1.0, 0.0, 0.0]),
    bias: float | Bias | None = None,
    noise: float | None = None,
) -> ReactionWheel:
    r"""Create a CubeSpace CubeWheel Small+ reaction wheel, as used on BeaverCube 2.

    Maximum torque ``0.0023 N m``, rotor inertia ``5.7e-6 kg m^2`` and
    momentum capacity ``0.0036 N m s``. 0.2.2 drew a torque bias from
    :math:`\mathcal{N}(0, (3 \times 10^{-7})^2)` N m with a ``1e-9`` random
    walk and used ``1e-6 N m`` torque noise and ``1e-6 N m s`` momentum
    measurement noise. The 3.0 plant cannot apply these yet, so bias and noise
    default to zero.
    """
    return _wheel(axis, 5.7e-6, 0.0023, 0.0036, 0.0 if bias is None else bias, 0.0 if noise is None else noise)


def create_sfl_reaction_wheels(
    axes: ArrayLike = np.eye(3),
    bias: Sequence[float | Bias] | None = None,
    noise: Sequence[float] | None = None,
) -> list[ReactionWheel]:
    r"""Create the nominal three-wheel BRITE/GNB reaction-wheel assembly.

    The BRITE/GNB hardware summary gives an orthogonal three-wheel assembly
    with per-wheel rotor inertia ``5.12e-5 kg m^2``, momentum capacity
    ``0.030 N m s``, and maximum torque ``0.002 N m``. No source-backed torque
    noise or torque bias values were found, so both default to zero.
    """
    rows = np.atleast_2d(np.asarray(axes, dtype=float))
    count = rows.shape[0]
    biases = [0.0] * count if bias is None else list(bias)
    noises = [0.0] * count if noise is None else list(noise)
    if len(biases) != count or len(noises) != count:
        raise ValueError("bias and noise must have one entry per wheel")
    return [_wheel(rows[j], 5.12e-5, 0.002, 0.030, biases[j], noises[j]) for j in range(count)]


def create_sinclair_interplanetary_momentum_wheel(
    axis: ArrayLike = np.array([0.0, 1.0, 0.0]),
    bias: float | Bias | None = None,
    noise: float | None = None,
) -> ReactionWheel:
    r"""Create the LightSail 2 single +Y momentum wheel.

    LightSail 2 used one Sinclair Interplanetary momentum wheel about +Y with
    maximum torque ``5.0e-3 N m`` and maximum angular momentum
    ``0.06 N m s`` at ``5920 rpm``. The public source does not provide a rotor
    inertia directly, so it is inferred from :math:`H = J\omega` as
    ``0.06 / (5920 * 2 pi / 60) = 9.68e-5 kg m^2``. Torque noise and torque
    bias default to zero.

    Source: Mansell et al. 2023, LightSail 2 Solar Sail Control and Orbit
    Evolution, Aerospace 10(7) 579 (doi:10.3390/aerospace10070579).
    """
    return _wheel(
        axis,
        0.06 / (5920.0 * 2.0 * np.pi / 60.0),
        5.0e-3,
        0.06,
        0.0 if bias is None else bias,
        0.0 if noise is None else noise,
    )
