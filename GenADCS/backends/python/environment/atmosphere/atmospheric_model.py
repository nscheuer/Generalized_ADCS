import numpy as np
from numba import njit
from numpy.typing import NDArray

from GenADCS.backends.python.helpers.math.frames.conversions import (
    EARTH_ROTATION_RATE_RAD_S,
)


@njit(cache=True, nogil=True)
def atmospheric_density(
    position_inertial_m: NDArray[np.float64], epoch_jd: float
) -> float:
    r"""Atmospheric mass density at an ECI position and UTC Julian date.

    :param position_inertial_m: Inertial position vector in ECI coordinates [m].
    :type position_inertial_m: NDArray[np.float64]
    :param epoch_jd: UTC Julian date.
    :type epoch_jd: float

    :return: Atmospheric density [kg/m³].
    :rtype: float

    """
    raise NotImplementedError


@njit(cache=True, nogil=True)
def co_rotating_atmosphere_velocity(
    position_inertial_m: NDArray[np.float64],
    epoch_jd: float,
    angular_velocity_inertial_rad_s: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    r"""Rigidly co-rotating atmospheric velocity in ECI coordinates [m/s].

    The optional angular-velocity vector allows callers to supply their own
    Earth orientation. By default the mean sidereal rate is used along ECI z.

    :param position_inertial_m: Inertial position vector in ECI coordinates [m].
    :type position_inertial_m: NDArray[np.float64]
    :param epoch_jd: UTC Julian date.
    :type epoch_jd: float
    :param angular_velocity_inertial_rad_s: Optional inertial angular velocity vector [rad/s].
    :type angular_velocity_inertial_rad_s: NDArray[np.float64] | None

    :return: Co-rotating atmospheric velocity vector in ECI coordinates [m/s].
    :rtype: NDArray[np.float64]

    """
    if angular_velocity_inertial_rad_s is None:
        omega = np.array((0.0, 0.0, EARTH_ROTATION_RATE_RAD_S))
    else:
        omega = angular_velocity_inertial_rad_s
    return np.cross(omega, position_inertial_m)


class AtmosphericModel:
    r"""Base atmospheric model interface providing density and co-rotating velocity."""

    density = staticmethod(atmospheric_density)
    velocity = staticmethod(co_rotating_atmosphere_velocity)
