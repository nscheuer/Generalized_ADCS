"""Fixed body-frame residual magnetic dipole."""

import numpy as np
from numba import njit

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.helpers.math.frames.frames import inertial_to_body


@njit(cache=True, nogil=True)
def static_residual_dipole_torque(
    dipole_b: np.ndarray, magnetic_field_i: np.ndarray, q_b_from_i: np.ndarray
) -> np.ndarray:
    r"""Return :math:`m \times B` in body frame [N m], with :math:`m` [A m^2] and :math:`B` [T].

    :param dipole_b: Residual magnetic dipole moment in body coordinates [A m^2].
    :type dipole_b: np.ndarray
    :param magnetic_field_i: Ambient magnetic field in inertial coordinates [T].
    :type magnetic_field_i: np.ndarray
    :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
    :type q_b_from_i: np.ndarray

    :return: Magnetic dipole torque in body coordinates [N m].
    :rtype: np.ndarray
    """
    return np.cross(dipole_b, inertial_to_body(magnetic_field_i, q_b_from_i))


class StaticResidualDipoleModel:
    r"""Fixed body-frame residual magnetic dipole torque model."""

    def __init__(self, dipole_b: np.ndarray) -> None:
        self.dipole_b = np.ascontiguousarray(dipole_b, dtype=np.float64)
        if self.dipole_b.shape != (3,) or not np.all(np.isfinite(self.dipole_b)):
            raise ValueError("dipole_b must be a finite body-frame 3-vector")

    def evaluate(
        self,
        position_i: np.ndarray,
        q_b_from_i: np.ndarray,
        epoch_jd: float,
        environment: Environment,
    ) -> np.ndarray:
        r"""Evaluate residual magnetic dipole torque in body coordinates [N m].

        :param position_i: Spacecraft inertial position [m].
        :type position_i: np.ndarray
        :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
        :type q_b_from_i: np.ndarray
        :param epoch_jd: Epoch in Julian days.
        :type epoch_jd: float
        :param environment: Environment providing the magnetic field model.
        :type environment: Environment

        :return: Magnetic dipole torque in body coordinates [N m].
        :rtype: np.ndarray
        """
        if environment.magnetic_field is None:
            raise ValueError("residual dipole requires environment.magnetic_field")
        field_i = environment.magnetic_field.field_inertial_tesla(
            np.asarray(position_i, dtype=np.float64),
            epoch_jd,
        )
        return static_residual_dipole_torque(
            self.dipole_b,
            field_i,
            np.asarray(q_b_from_i, dtype=np.float64),
        )
