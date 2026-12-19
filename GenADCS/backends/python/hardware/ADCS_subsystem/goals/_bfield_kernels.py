"""Numba-compiled magnetic-field pointing references.

The three goals point body +Z (or a custom boresight) along a direction built
from the local geomagnetic field ``B`` in the inertial frame:

* mode 0, ``BFieldGoal``: ``z = B / |B|``;
* mode 1, ``AntiBFieldGoal``: ``z = -B / |B|``;
* mode 2, ``PerpBFieldGoal``: ``z = unit(B_hat x v_hat)``, falling back to
  ``B_hat x e_x`` and then ``B_hat x e_y`` when the cross product norm is below
  ``1e-6``.

Roll follows the orbit goals' ``constrain_roll`` rule. When False (the
default), the shortest-arc rotation from the current attitude aligns the
boresight and the reference rate is the turn rate of ``z``. When True, body +X
lies along the orbital along-track direction projected normal to ``z``, or
along the radial direction when the two are parallel (the SunGoal rule), and
the body rate is the exact rate of that frame. ``dB/dt`` is the exact time
derivative of the field model along the motion: the field gradient times the
Earth-fixed velocity, the Earth-orientation rate and the secular variation of
the coefficients.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

from GenADCS.backends.python.environment.magnetic_field_model.chaos8.chaos8 import (
    chaos8_field_and_rate_inertial_tesla,
)
from GenADCS.backends.python.environment.magnetic_field_model.igrf14.igrf14 import (
    igrf14_field_and_rate_inertial_tesla,
)
from GenADCS.backends.python.environment.magnetic_field_model.wmm.wmm import (
    wmm_field_and_rate_inertial_tesla,
)
from GenADCS.backends.shared import _runtime_spec as layout
from GenADCS.backends.shared._runtime_spec import (
    MAGNETIC_CHAOS8,
    MAGNETIC_IGRF14,
    MAGNETIC_WMM,
)

from ._orbital_kernels import orbit_axes, pointing_reference, unit_rate

#: Norm below which ``B_hat x v_hat`` falls back to a fixed inertial axis.
PERP_FALLBACK_TOLERANCE = 1e-6


@njit(cache=True)
def _bfield_reference(
    state: np.ndarray,
    b_eci: np.ndarray,
    b_dot_eci: np.ndarray,
    mode: int,
    boresight: np.ndarray,
    mu: float,
    constrain_roll: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference for a given inertial field ``b_eci`` [T] and its rate [T/s].

    ``mode`` is 0 (along B), 1 (against B) or 2 (perpendicular to B and the
    velocity). Returns the scalar-first body-from-inertial quaternion and the
    body-frame reference rate.
    """
    position = state[layout.POSITION]
    velocity = state[layout.VELOCITY]
    radial, radial_dot, tangent, tangent_dot, acceleration = orbit_axes(position, velocity, mu)
    if np.linalg.norm(b_eci) <= 0.0:
        raise ValueError("magnetic field vector must be nonzero")
    b_hat, b_hat_dot = unit_rate(b_eci, b_dot_eci)
    if mode == 0:
        z, z_dot = b_hat, b_hat_dot
    elif mode == 1:
        z, z_dot = -b_hat, -b_hat_dot
    else:
        v_hat, v_hat_dot = unit_rate(velocity, acceleration)
        perp = np.cross(b_hat, v_hat)
        perp_dot = np.cross(b_hat_dot, v_hat) + np.cross(b_hat, v_hat_dot)
        if np.linalg.norm(perp) < PERP_FALLBACK_TOLERANCE:
            axis = np.array([1.0, 0.0, 0.0])
            perp = np.cross(b_hat, axis)
            perp_dot = np.cross(b_hat_dot, axis)
            if np.linalg.norm(perp) < PERP_FALLBACK_TOLERANCE:
                axis = np.array([0.0, 1.0, 0.0])
                perp = np.cross(b_hat, axis)
                perp_dot = np.cross(b_hat_dot, axis)
        z, z_dot = unit_rate(perp, perp_dot)

    x_raw, x_dot_raw = tangent, tangent_dot
    if np.linalg.norm(x_raw - np.dot(x_raw, z) * z) < 1e-10:
        x_raw, x_dot_raw = radial, radial_dot
    return pointing_reference(state, z, z_dot, x_raw, x_dot_raw, boresight, constrain_roll)


@njit(cache=True)
def _runtime_field_and_rate(
    position: np.ndarray, velocity: np.ndarray, epoch_jd: float, runtime: Any
) -> tuple[np.ndarray, np.ndarray]:
    """Field [T] and its rate [T/s] in ECI from the simulation's model."""
    if runtime.magnetic_kind == MAGNETIC_IGRF14:
        return igrf14_field_and_rate_inertial_tesla(
            position,
            velocity,
            epoch_jd,
            runtime.magnetic_times,
            runtime.magnetic_g,
            runtime.magnetic_h,
        )
    if runtime.magnetic_kind == MAGNETIC_CHAOS8:
        return chaos8_field_and_rate_inertial_tesla(
            position,
            velocity,
            epoch_jd,
            runtime.magnetic_times,
            runtime.magnetic_g,
            runtime.magnetic_h,
            runtime.magnetic_static_g,
            runtime.magnetic_static_h,
            runtime.magnetic_include_static,
        )
    if runtime.magnetic_kind == MAGNETIC_WMM:
        return wmm_field_and_rate_inertial_tesla(
            position,
            velocity,
            epoch_jd,
            runtime.magnetic_times[0],
            runtime.magnetic_g,
            runtime.magnetic_h,
        )
    raise ValueError(
        "magnetic field goals require environment.magnetic_field (IGRF14, CHAOS8 or WMM)"
    )


@njit(cache=True)
def _bfield_goal(
    state: np.ndarray,
    epoch_jd: float,
    runtime: Any,
    mode: int,
    boresight: np.ndarray,
    constrain_roll: bool = False,
):
    """Model-driven reference: B and its exact rate, then the frame."""
    position = np.ascontiguousarray(state[layout.POSITION])
    velocity = np.ascontiguousarray(state[layout.VELOCITY])
    if np.linalg.norm(position) <= 0.0:
        raise ValueError("orbital frame is undefined at zero position")
    b, b_dot = _runtime_field_and_rate(position, velocity, epoch_jd, runtime)
    return _bfield_reference(
        state, b, b_dot, mode, boresight, runtime.mu, constrain_roll
    )


@njit(cache=True)
def _bfield(state, epoch_jd, runtime, boresight, constrain_roll=False):
    return _bfield_goal(state, epoch_jd, runtime, 0, boresight, constrain_roll)


@njit(cache=True)
def _anti_bfield(state, epoch_jd, runtime, boresight, constrain_roll=False):
    return _bfield_goal(state, epoch_jd, runtime, 1, boresight, constrain_roll)


@njit(cache=True)
def _perp_bfield(state, epoch_jd, runtime, boresight, constrain_roll=False):
    return _bfield_goal(state, epoch_jd, runtime, 2, boresight, constrain_roll)
