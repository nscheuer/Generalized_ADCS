"""Numba-compatible autonomous star-tracker measurement model."""

import numpy as np

from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    star_tracker_angle_jacobian,
)
from GenADCS.backends.python.bias.bias import Bias
from GenADCS.backends.python.helpers.random.philox import next_draw

from .kernels import (
    star_tracker_excluded,
    star_tracker_information,
    star_tracker_measurement,
    star_tracker_mrp_jacobian,
    star_tracker_residual,
)
from .sensor import Sensor


class AutonomousStarTracker:
    """Attitude sensor with a forward (+Z) exclusion cone for bright bodies.

    By default the forward cone ``fov_half_angle`` excludes both Earth and Sun
    centers. Set ``earth_limb_margin`` in radians to exclude Earth's apparent
    disk plus this clearance instead. Zero rejects the disk alone. In this
    mode ``earth_inertial`` must point from spacecraft to Earth center in
    metres. The Sun cone is unchanged. Noise covariance is in the tracker frame.
    The tracker applies no bias: a constant ``bias`` vector is stored and
    ignored, and a non-zero bias model is rejected.
    """

    # Older pickled trackers have no limb setting.
    _earth_limb_margin: float | None = None

    def __init__(
        self,
        position: np.ndarray,
        orientation: np.ndarray,
        misalignment: np.ndarray,
        saturation_value: float,
        noise: np.ndarray,
        bias: np.ndarray,
        fov_half_angle: float = np.pi,
        estimate_bias: bool = False,
        earth_limb_margin: float | None = None,
    ) -> None:
        if isinstance(bias, Bias):
            if bias:
                raise ValueError(
                    "AutonomousStarTracker applies no bias and cannot take a bias model"
                )
            bias = np.zeros(3)
        base = Sensor(
            position, orientation, misalignment, saturation_value, noise, bias,
            estimate_bias=estimate_bias,
        )
        self.position = base.position
        self.orientation = base.orientation
        self.misalignment = base.misalignment
        self.saturation_value = base.saturation_value
        self.noise = base.noise
        self.noise_cholesky = np.linalg.cholesky(self.noise)
        self.bias = base.bias
        self.estimate_bias = base.estimate_bias
        self.enabled = base.enabled
        if not np.isfinite(fov_half_angle) or not 0 < fov_half_angle <= np.pi:
            raise ValueError("fov_half_angle must be in (0, pi]")
        self.fov_half_angle = float(fov_half_angle)
        if earth_limb_margin is not None:
            if not 0.0 <= earth_limb_margin <= np.pi:
                raise ValueError("earth_limb_margin must be in [0, pi]")
            self._earth_limb_margin = float(earth_limb_margin)

    @property
    def earth_limb_margin(self) -> float | None:
        return self._earth_limb_margin

    def noiseless_biasfree_measurement(self, attitude: np.ndarray) -> np.ndarray:
        return star_tracker_measurement(
            attitude, self.orientation, self.misalignment, self.noise_cholesky, False
        )

    def noiseless_biased_measurement(self, attitude: np.ndarray) -> np.ndarray:
        return self.noiseless_biasfree_measurement(attitude)

    def noisy_biasfree_measurement(self, attitude: np.ndarray) -> np.ndarray:
        return star_tracker_measurement(
            attitude,
            self.orientation,
            self.misalignment,
            self.noise_cholesky,
            True,
            next_draw(self, 3),
        )

    def noisy_biased_measurement(self, attitude: np.ndarray) -> np.ndarray:
        return self.noisy_biasfree_measurement(attitude)

    def residual(
        self, measured_attitude: np.ndarray, estimated_attitude: np.ndarray
    ) -> np.ndarray:
        return star_tracker_residual(measured_attitude, estimated_attitude)

    def jacobian_relative_quaternion(self) -> np.ndarray:
        return 2.0 * np.eye(3)

    def jacobian_relative_mrp(self, delta_mrp: np.ndarray) -> np.ndarray:
        return star_tracker_mrp_jacobian(delta_mrp)

    def jacobian_relative_angle_vector(self, delta_angle: np.ndarray) -> np.ndarray:
        return star_tracker_angle_jacobian(delta_angle)

    def availability(
        self,
        attitude: np.ndarray | None = None,
        earth_inertial: np.ndarray | None = None,
        sun_inertial: np.ndarray | None = None,
    ) -> bool:
        if not self.enabled:
            return False
        if attitude is None:
            return True
        margin = self.earth_limb_margin
        if earth_inertial is not None and star_tracker_excluded(
            np.asarray(earth_inertial, dtype=np.float64),
            attitude,
            self.orientation,
            self.misalignment,
            self.fov_half_angle,
            -1.0 if margin is None else margin,
        ):
            return False
        return sun_inertial is None or not star_tracker_excluded(
            np.asarray(sun_inertial, dtype=np.float64),
            attitude,
            self.orientation,
            self.misalignment,
            self.fov_half_angle,
        )

    def fisher_information_matrix(self) -> np.ndarray:
        if not self.enabled:
            return np.zeros((3, 3))
        # Mounting maps body attitude error into tracker coordinates.
        return star_tracker_information(self.noise, self.orientation, self.misalignment)
