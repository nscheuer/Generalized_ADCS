"""Uncommanded body-fixed force, such as a leak or outgassing.

The torque about the center of mass is ``r x F``. Reference: F. L. Markley and
J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and
Control*, Springer, 2014, ch. 3, doi:10.1007/978-1-4939-0802-8.
"""

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from GenADCS.backends.python.helpers.math.frames.frames import body_to_inertial
from GenADCS.backends.shared._body_disturbances import noise_profile

from .._body_disturbances import DISTURBANCE_STREAM, disturbance_draw, finite_vector, noise_factor


@njit(cache=True, nogil=True)
def body_fixed_force(
    q_b_from_i: np.ndarray,
    force_b: np.ndarray,
    arm_b: np.ndarray,
    noise_factor_b: np.ndarray,
    seed: int,
    tick: int,
    stream: int = DISTURBANCE_STREAM,
    profile: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return the inertial force [N] and the body torque :math:`r \times F` [N m].

    The noise is shifted and clipped before adding the nominal body force.
    The same draw determines both the force and the moment.

    :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
    :type q_b_from_i: np.ndarray
    :param force_b: Nominal body-frame force [N].
    :type force_b: np.ndarray
    :param arm_b: Point of application minus the center of mass, body frame [m].
    :type arm_b: np.ndarray
    :param noise_factor_b: 3x3 factor :math:`L` of the force noise covariance [N].
    :type noise_factor_b: np.ndarray
    :param seed: Simulation seed.
    :type seed: int
    :param tick: Plant step whose draw is used.
    :type tick: int
    :param stream: Philox stream of this model.
    :type stream: int
    :param profile: Optional rows of per-axis noise means, lower bounds and upper bounds.
    :type profile: np.ndarray | None

    :return: Force in inertial coordinates [N] and torque in body coordinates [N m].
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    force = force_b.copy()
    if np.any(noise_factor_b != 0.0):
        force += disturbance_draw(noise_factor_b, seed, tick, stream, profile)
    return body_to_inertial(force, q_b_from_i), np.cross(arm_b, force)


class BodyFixedForceModel:
    r"""Force fixed in the body frame, applied at ``point_b``.

    It gives the force :math:`F = F_0 + n` and the torque
    :math:`(p - c) \times F` about the center of mass :math:`c`. With
    ``point_b=None`` the force acts through the center of mass and gives no
    torque. The noise :math:`n` is drawn once per plant step and held.

    :param force_b: Nominal force in body coordinates [N].
    :type force_b: ArrayLike
    :param point_b: Point of application in body coordinates [m], or ``None``.
    :type point_b: ArrayLike | None
    :param noise: ``None`` (no noise), ``GaussianWhiteNoise(sigma)`` or ``Noise(covariance, mean, bounds)`` [N].
    :type noise: object
    """

    def __init__(
        self, force_b: ArrayLike, point_b: ArrayLike | None = None, noise: object = None
    ) -> None:
        self.force_b = finite_vector(force_b, "force_b")
        self.point_b = None if point_b is None else finite_vector(point_b, "point_b")
        self.noise = noise
        self.noise_factor = noise_factor(noise)

    def evaluate(
        self,
        q_b_from_i: ArrayLike,
        center_of_mass: ArrayLike = (0.0, 0.0, 0.0),
        seed: int = 0,
        tick: int = 0,
        stream: int = DISTURBANCE_STREAM,
    ) -> tuple[np.ndarray, np.ndarray]:
        r"""Evaluate the force and torque held over plant step ``tick``.

        :param q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
        :type q_b_from_i: ArrayLike
        :param center_of_mass: Body-frame center of mass [m].
        :type center_of_mass: ArrayLike
        :param seed: Simulation seed.
        :type seed: int
        :param tick: Plant step.
        :type tick: int
        :param stream: Philox stream (``DISTURBANCE_STREAM`` plus the model index).
        :type stream: int

        :return: Inertial force [N] and body torque [N m].
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        arm = (
            np.zeros(3)
            if self.point_b is None
            else self.point_b - finite_vector(center_of_mass, "center_of_mass")
        )
        return body_fixed_force(
            np.ascontiguousarray(q_b_from_i, dtype=np.float64),
            self.force_b,
            arm,
            self.noise_factor,
            int(seed),
            int(tick),
            int(stream),
            noise_profile(self.noise),
        )
