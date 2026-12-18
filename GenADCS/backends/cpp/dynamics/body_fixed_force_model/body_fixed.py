"""Uncommanded body-fixed force, such as a leak or outgassing.

The torque about the center of mass is ``r x F``. Reference: F. L. Markley and
J. L. Crassidis, *Fundamentals of Spacecraft Attitude Determination and
Control*, Springer, 2014, ch. 3, doi:10.1007/978-1-4939-0802-8.
"""

import numpy as np

try:
    from GenADCS.backends.cpp.dynamics._dynamics import (
        DISTURBANCE_STREAM,
        body_fixed_force,
    )
except ModuleNotFoundError as exc:
    if exc.name != "GenADCS.backends.cpp.dynamics._dynamics":
        raise
    hint = "From the GenADCS source root, run 'just -f build.cpp.just build' in this environment."
    raise ModuleNotFoundError(f"{exc}. {hint}", name=exc.name, path=exc.path) from exc

from GenADCS.backends.shared._body_disturbances import noise_profile

from .._body_disturbances import finite_vector, noise_factor


class BodyFixedForceModel:
    r"""Force fixed in the body frame, applied at ``point_b``.

    It gives the force :math:`F = F_0 + n` and the torque
    :math:`(p - c) \times F` about the center of mass :math:`c`. With
    ``point_b=None`` the force acts through the center of mass and gives no
    torque. The noise :math:`n` is drawn once per plant step and held.

    :param force_b: Nominal force in body coordinates [N].
    :param point_b: Point of application in body coordinates [m], or ``None``.
    :param noise: ``None``, ``GaussianWhiteNoise(sigma)`` or ``Noise(covariance, mean, bounds)`` [N].
    """

    def __init__(self, force_b, point_b=None, noise=None):
        self.force_b = finite_vector(force_b, "force_b")
        self.point_b = None if point_b is None else finite_vector(point_b, "point_b")
        self.noise = noise
        self.noise_factor = noise_factor(noise)

    def evaluate(self, q_b_from_i, center_of_mass=(0.0, 0.0, 0.0), seed=0, tick=0,
                 stream=DISTURBANCE_STREAM):
        """Evaluate the inertial force [N] and body torque [N m] held over ``tick``."""
        arm = (
            np.zeros(3)
            if self.point_b is None
            else self.point_b - finite_vector(center_of_mass, "center_of_mass")
        )
        force_i, torque_b = body_fixed_force(
            np.asarray(q_b_from_i, dtype=np.float64), self.force_b, arm,
            self.noise_factor, int(seed), int(tick), int(stream), noise_profile(self.noise),
        )
        return np.asarray(force_i), np.asarray(torque_b)
