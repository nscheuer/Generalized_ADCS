"""Constant body-frame torque with optional per-step Gaussian noise.

The torque enters Euler's equation. Reference: F. L. Markley and
J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and
Control*, Springer, 2014, ch. 3, doi:10.1007/978-1-4939-0802-8.
"""
import numpy as np

from GenADCS.backends.shared._body_disturbances import noise_profile

from .._body_disturbances import finite_vector, noise_factor
from .._dynamics import DISTURBANCE_STREAM, constant_torque


class ConstantTorqueModel:
    r"""Constant body-frame torque :math:`\tau = \tau_0 + n`.

    The noise :math:`n` is drawn once per plant step ``dt`` and held over the
    step. Its covariance is per step, so its effect scales with ``dt``.

    :param torque_b: Nominal torque in body coordinates [N m].
    :param noise: ``None``, ``GaussianWhiteNoise(sigma)`` or ``Noise(covariance, mean, bounds)`` [N m].
    """

    def __init__(self, torque_b, noise=None):
        self.torque_b = finite_vector(torque_b, "torque_b")
        self.noise = noise
        self.noise_factor = noise_factor(noise)

    def evaluate(self, seed=0, tick=0, stream=DISTURBANCE_STREAM):
        """Evaluate the body torque held over plant step ``tick`` [N m]."""
        return np.asarray(constant_torque(
            self.torque_b, self.noise_factor, int(seed), int(tick), int(stream),
            noise_profile(self.noise),
        ))

__all__ = ["ConstantTorqueModel", "constant_torque"]
