"""Shared configuration for the constant-torque and body-fixed force models.

Both models add an optional Gaussian draw that is held for one plant step.
The draw for plant step ``tick`` of a simulation with seed ``seed`` is
``clip(mean + L @ standard_normals(seed, tick, DISTURBANCE_STREAM + k, 3),
lower, upper)`` before the nominal load is added. Here ``L``
is the model's noise factor and ``k`` its index among the body-fixed force
models in ``dynamics.forces`` followed by the constant-torque models in
``dynamics.torques``.
"""

import numpy as np

DISTURBANCE_STREAM = 0x60000000


def noise_factor(noise: object) -> np.ndarray:
    r"""Return the 3x3 factor :math:`L` with noise covariance :math:`L L^T`.

    ``None`` gives a zero factor (no noise). ``GaussianWhiteNoise(sigma)`` gives
    :math:`\sigma I`. ``Noise(covariance)`` with a 3x3 covariance gives its
    Cholesky factor. Noise classes from any backend are accepted by name.

    :param noise: ``None``, a ``GaussianWhiteNoise`` or a ``Noise`` instance.
    :type noise: object

    :return: Lower-triangular 3x3 noise factor.
    :rtype: np.ndarray

    :raises TypeError: If ``noise`` is another noise class or an unconfigured ``Noise``.
    :raises ValueError: If the standard deviation or covariance is invalid.
    """
    if noise is None:
        return np.zeros((3, 3))
    name = type(noise).__name__
    if name == "GaussianWhiteNoise":
        sigma = float(getattr(noise, "standard_deviation"))
        if not np.isfinite(sigma) or sigma < 0.0:
            raise ValueError("noise standard_deviation must be finite and non-negative")
        return sigma * np.eye(3)
    if name == "Noise":
        factor = getattr(noise, "cholesky_factor", None)
        if factor is None:
            raise TypeError("noise must be configured with a 3x3 covariance")
        factor = np.ascontiguousarray(factor, dtype=np.float64)
        if factor.shape != (3, 3) or not np.all(np.isfinite(factor)):
            raise ValueError("noise covariance must be a finite 3x3 matrix")
        return factor
    raise TypeError("noise must be None, GaussianWhiteNoise or Noise")


def noise_profile(noise: object) -> np.ndarray | None:
    """Return rows of per-axis means, lower limits and upper limits, if configured."""
    mean = getattr(noise, "mean", None)
    bounds = getattr(noise, "bounds", None)
    if mean is None and bounds is None:
        return None
    lower, upper = (-np.inf, np.inf) if bounds is None else bounds
    profile = np.empty((3, 3))
    profile[0] = 0.0 if mean is None else mean
    profile[1] = lower
    profile[2] = upper
    if not np.isfinite(profile[0]).all():
        raise ValueError("noise mean must be finite")
    if not np.all(profile[1] <= profile[2]):
        raise ValueError("noise lower bounds must be <= upper bounds")
    if np.all(profile[0] == 0) and np.isneginf(profile[1]).all() and np.isposinf(profile[2]).all():
        return None
    return profile


class BodyDisturbance:
    """Noise configuration shared by constant torques and body-fixed forces."""

    def __init__(self, noise: object) -> None:
        noise_factor(noise)  # Reject invalid inputs at construction as before.
        self.noise = noise

    @property
    def noise_factor(self) -> np.ndarray:
        """Derive the factor from the same noise object as the mean and bounds."""
        return noise_factor(self.noise)


def finite_vector(value: object, name: str) -> np.ndarray:
    """Return ``value`` as a finite float 3-vector or raise ``ValueError``."""
    vector = np.ascontiguousarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite body-frame 3-vector")
    return vector


def prepare_body_disturbances(
    forces: list[object] | tuple[object, ...],
    torques: list[object] | tuple[object, ...],
    center_of_mass: object,
) -> dict[str, np.ndarray | bool]:
    """Collect body-fixed forces and constant torques into runtime arrays.

    The noise-free parts are summed into a body torque and a body force. Each
    model with noise adds one row to the noise arrays: its factor, its arm
    (zero for a torque), whether it is a force, and its Philox stream.
    Mean and clipping rows are allocated only if a model needs them.

    :param forces: ``dynamics.forces``.
    :type forces: list | tuple
    :param torques: ``dynamics.torques``.
    :type torques: list | tuple
    :param center_of_mass: Body-frame center of mass [m].
    :type center_of_mass: object

    :return: Arrays named like the runtime fields.
    :rtype: dict
    """
    com = finite_vector(center_of_mass, "center_of_mass")
    models = [m for m in forces if type(m).__name__ == "BodyFixedForceModel"]
    models += [m for m in torques if type(m).__name__ == "ConstantTorqueModel"]
    torque = np.zeros(3)
    force = np.zeros(3)
    factors, arms, is_force, streams = [], [], [], []
    profiles = []
    any_force = False
    for k, model in enumerate(models):
        factor = np.ascontiguousarray(model.noise_factor, dtype=np.float64)
        noisy = bool(np.any(factor != 0.0))
        if type(model).__name__ == "BodyFixedForceModel":
            arm = (
                np.zeros(3)
                if model.point_b is None
                else np.asarray(model.point_b, dtype=np.float64) - com
            )
            nominal = np.asarray(model.force_b, dtype=np.float64)
            force += nominal
            torque += np.cross(arm, nominal)
            any_force = any_force or noisy or bool(np.any(nominal != 0.0))
        else:
            arm = np.zeros(3)
            torque += np.asarray(model.torque_b, dtype=np.float64)
        if noisy:
            profiles.append(noise_profile(model.noise))
            factors.append(factor)
            arms.append(arm)
            is_force.append(type(model).__name__ == "BodyFixedForceModel")
            streams.append(DISTURBANCE_STREAM + k)
    # Keep the ordinary covariance-only path free of per-draw shaping.
    if any(profile is not None for profile in profiles):
        default = np.array([[0.0] * 3, [-np.inf] * 3, [np.inf] * 3])
        profiles = [default if profile is None else profile for profile in profiles]
    else:
        profiles = []
    return {
        "disturbance_profiles": np.asarray(profiles, dtype=np.float64).reshape((-1, 3, 3)),
        "disturbance_torque_nominal": np.ascontiguousarray(torque),
        "disturbance_force_nominal": np.ascontiguousarray(force),
        "disturbance_factors": np.ascontiguousarray(
            np.array(factors, dtype=np.float64).reshape((-1, 3, 3))
        ),
        "disturbance_arms": np.ascontiguousarray(
            np.array(arms, dtype=np.float64).reshape((-1, 3))
        ),
        "disturbance_is_force": np.ascontiguousarray(np.array(is_force, dtype=np.bool_)),
        "disturbance_streams": np.ascontiguousarray(np.array(streams, dtype=np.int64)),
        "body_fixed_force": any_force,
    }
