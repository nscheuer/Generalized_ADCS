"""Constant body-frame torque with optional per-step Gaussian noise.

The torque enters Euler's equation. Reference: F. L. Markley and
J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and
Control*, Springer, 2014, ch. 3, doi:10.1007/978-1-4939-0802-8.
"""

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from GenADCS.backends.shared._body_disturbances import noise_profile

from .._body_disturbances import DISTURBANCE_STREAM, disturbance_draw, finite_vector, noise_factor


@njit(cache=True, nogil=True)
def constant_torque(
    torque_b: np.ndarray,
    noise_factor_b: np.ndarray,
    seed: int,
    tick: int,
    stream: int = DISTURBANCE_STREAM,
    profile: np.ndarray | None = None,
) -> np.ndarray:
    r"""Return the nominal torque plus the shifted, clipped draw [N m].

    :math:`z` is three standard normals from Philox stream ``stream`` at
    ``tick``. A zero ``noise_factor_b`` returns ``torque_b`` without a draw.

    :param torque_b: Nominal body-frame torque [N m].
    :type torque_b: np.ndarray
    :param noise_factor_b: 3x3 factor :math:`L` of the torque noise covariance [N m].
    :type noise_factor_b: np.ndarray
    :param seed: Simulation seed.
    :type seed: int
    :param tick: Plant step whose draw is returned.
    :type tick: int
    :param stream: Philox stream of this model.
    :type stream: int
    :param profile: Optional rows of per-axis noise means, lower bounds and upper bounds.
    :type profile: np.ndarray | None

    :return: Body-frame torque [N m].
    :rtype: np.ndarray
    """
    torque = torque_b.copy()
    if np.any(noise_factor_b != 0.0):
        torque += disturbance_draw(noise_factor_b, seed, tick, stream, profile)
    return torque


class ConstantTorqueModel:
    r"""Constant body-frame torque :math:`\tau = \tau_0 + n`.

    The noise :math:`n` is drawn once per plant step ``dt`` and held over the
    step. Its covariance is per step, so its effect on the attitude scales
    with ``dt``.

    :param torque_b: Nominal torque in body coordinates [N m].
    :type torque_b: ArrayLike
    :param noise: ``None`` (no noise), ``GaussianWhiteNoise(sigma)`` or ``Noise(covariance, mean, bounds)`` [N m].
    :type noise: object
    """

    def __init__(self, torque_b: ArrayLike, noise: object = None) -> None:
        self.torque_b = finite_vector(torque_b, "torque_b")
        self.noise = noise
        self.noise_factor = noise_factor(noise)

    def evaluate(
        self, seed: int = 0, tick: int = 0, stream: int = DISTURBANCE_STREAM
    ) -> np.ndarray:
        r"""Evaluate the torque held over plant step ``tick`` [N m].

        :param seed: Simulation seed.
        :type seed: int
        :param tick: Plant step.
        :type tick: int
        :param stream: Philox stream (``DISTURBANCE_STREAM`` plus the model index).
        :type stream: int

        :return: Body-frame torque [N m].
        :rtype: np.ndarray
        """
        return constant_torque(
            self.torque_b, self.noise_factor, int(seed), int(tick), int(stream),
            noise_profile(self.noise),
        )
