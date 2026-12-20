"""Numba-compatible autonomous star-tracker measurement model."""

import numpy as np

from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    star_tracker_angle_jacobian,
)
from GenADCS.backends.python.bias.bias import Bias
from GenADCS.backends.python.environment.star_catalogue import StarCatalogue
from GenADCS.backends.python.environment.star_catalogue.kernels import (
    count_visible_stars,
    in_forward_cone,
    sensor_boresight_inertial,
)
from GenADCS.backends.python.environment.star_catalogue.star_catalogue import (
    EARTH_RADIUS_M,
)
from GenADCS.backends.python.helpers.random.philox import next_draw
from GenADCS.backends.shared.validation import noise_cholesky

from .kernels import (
    star_tracker_earth_excluded,
    star_tracker_information,
    star_tracker_measurement,
    star_tracker_mrp_jacobian,
    star_tracker_residual,
    star_tracker_sun_excluded,
)
from .sensor import Sensor, StandaloneStream


class AutonomousStarTracker:
    """Attitude sensor with Sun and Earth limb exclusions on its +Z boresight.

    The Sun blocks a reading when its angle from the boresight is strictly
    less than ``fov_half_angle`` (radians, default pi/6 or 30 degrees).
    Angles above 90 degrees extend behind the sensor. A reading is also
    unavailable while the boresight is within ``earth_limb_margin``
    radians of Earth's apparent disk (spherical Earth, tangency included).
    ``earth_inertial`` must point from spacecraft to Earth center in metres.
    Noise covariance is in the tracker frame. The tracker applies no bias: a
    constant ``bias`` vector is stored and ignored, and a non-zero bias model
    is rejected.

    Optional star-field gates (all off by default):

    - ``moon_exclusion_half_angle > 0``: unavailable while the Moon centre lies
      within that angle of the boresight, including angles beyond 90 degrees.
    - ``min_stars > 0``: unavailable while fewer than ``min_stars`` catalogue
      stars lie within ``star_fov_half_angle`` of the boresight and outside
      the Earth and Moon discs. With no explicit ``star_catalogue``, a run
      uses the environment's catalogue, then :meth:`StarCatalogue.default`
      (30 bright stars). Standalone availability uses the tracker alone.

    Bright-body exclusion cones and minimum star counts follow Liebe (2002),
    "Accuracy performance of star trackers - a tutorial", IEEE TAES 38(2).
    """

    # Older pickled trackers have no limb setting.
    _earth_limb_margin: float = 0.0

    _measurement_stream = StandaloneStream.AUTONOMOUS_STAR_TRACKER
    seed = 0

    def __init__(
        self,
        position: np.ndarray,
        orientation: np.ndarray,
        misalignment: np.ndarray,
        saturation_value: float,
        noise: np.ndarray,
        bias: np.ndarray,
        fov_half_angle: float = np.pi / 6.0,
        estimate_bias: bool = False,
        earth_limb_margin: float = 0.0,
        *,
        min_stars: int = 0,
        star_fov_half_angle: float = np.deg2rad(10.0),
        star_catalogue: StarCatalogue | None = None,
        moon_exclusion_half_angle: float = 0.0,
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
        self.noise_cholesky = noise_cholesky(self.noise)
        self.bias = base.bias
        self.estimate_bias = base.estimate_bias
        self.enabled = base.enabled
        if not np.isfinite(fov_half_angle) or not 0 < fov_half_angle <= np.pi:
            raise ValueError("fov_half_angle must be in (0, pi]")
        self.fov_half_angle = float(fov_half_angle)
        if not 0.0 <= earth_limb_margin <= np.pi:
            raise ValueError("earth_limb_margin must be in [0, pi]")
        self._earth_limb_margin = float(earth_limb_margin)
        if isinstance(min_stars, bool) or int(min_stars) != min_stars or min_stars < 0:
            raise ValueError("min_stars must be a nonnegative integer")
        if not np.isfinite(star_fov_half_angle) or not 0 < star_fov_half_angle <= np.pi:
            raise ValueError("star_fov_half_angle must be in (0, pi]")
        if (
            not np.isfinite(moon_exclusion_half_angle)
            or not 0 <= moon_exclusion_half_angle <= np.pi
        ):
            raise ValueError("moon_exclusion_half_angle must be in [0, pi]")
        self.min_stars = int(min_stars)
        self.star_fov_half_angle = float(star_fov_half_angle)
        self.moon_exclusion_half_angle = float(moon_exclusion_half_angle)
        self.star_catalogue = star_catalogue

    @property
    def star_catalogue(self) -> StarCatalogue | None:
        return self._star_catalogue

    @star_catalogue.setter
    def star_catalogue(self, value: StarCatalogue | None) -> None:
        self.use_environment_catalogue = value is None and self.min_stars > 0
        self._star_catalogue = StarCatalogue.default() if self.use_environment_catalogue else value

    @property
    def earth_limb_margin(self) -> float:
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
        moon_inertial: np.ndarray | None = None,
        position: np.ndarray | None = None,
        earth_radius: float = EARTH_RADIUS_M,
    ) -> bool:
        """Whether the tracker reports at ``attitude``.

        ``earth_inertial``, ``sun_inertial`` and ``moon_inertial`` point from
        the spacecraft to each body [m]; ``position`` is the spacecraft
        position [m], used for Earth occlusion of catalogue stars.
        """
        if not self.enabled:
            return False
        if attitude is None:
            return True
        if earth_inertial is not None and star_tracker_earth_excluded(
            np.asarray(earth_inertial, dtype=np.float64),
            attitude,
            self.orientation,
            self.misalignment,
            self.earth_limb_margin,
        ):
            return False
        if sun_inertial is not None and star_tracker_sun_excluded(
            np.asarray(sun_inertial, dtype=np.float64),
            attitude,
            self.orientation,
            self.misalignment,
            self.fov_half_angle,
        ):
            return False
        from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
            rotate_inertial_to_sensor,
        )

        attitude = np.asarray(attitude, dtype=np.float64)
        if moon_inertial is not None and self.moon_exclusion_half_angle > 0.0:
            vector = rotate_inertial_to_sensor(
                np.asarray(moon_inertial, dtype=np.float64),
                attitude, self.orientation, self.misalignment,
            )
            if in_forward_cone(vector, self.moon_exclusion_half_angle):
                return False
        if self.min_stars > 0:
            assert self.star_catalogue is not None
            count = count_visible_stars(
                self.star_catalogue.directions,
                sensor_boresight_inertial(attitude, self.orientation, self.misalignment),
                self.star_fov_half_angle,
                np.zeros(3) if position is None else np.asarray(position, dtype=np.float64),
                float(earth_radius),
                np.zeros(3) if moon_inertial is None else np.asarray(moon_inertial, dtype=np.float64),
                self.min_stars,
            )
            if count < self.min_stars:
                return False
        return True

    def fisher_information_matrix(self) -> np.ndarray:
        if not self.enabled:
            return np.zeros((3, 3))
        # Mounting maps body attitude error into tracker coordinates.
        return star_tracker_information(self.noise, self.orientation, self.misalignment)
