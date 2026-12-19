"""Numba-compatible photodiode coarse Sun sensor."""

import numpy as np

from GenADCS.backends.python.helpers.math.rotations.sensor_kernels import (
    coarse_sun_attitude_jacobian,
)
from GenADCS.backends.python.bias.bias import Bias, as_bias_model
from GenADCS.backends.python.helpers.random.philox import next_draw
from GenADCS.backends.shared.earth_constants import EARTH_EQUATORIAL_RADIUS_M
from GenADCS.backends.shared.validation import check_shape

from .kernels import (
    coarse_sun_available,
    coarse_sun_information,
    earthshine_attitude_jacobian,
    earthshine_measurement,
    scalar_sun_measurement,
)
from .sensor import StandaloneStream, advance_sensor_bias

#: WGS84 equatorial radius in metres, the Earth radius used across GenADCS.
EARTH_RADIUS_M = EARTH_EQUATORIAL_RADIUS_M


def _checked_albedo(albedo: float) -> float:
    albedo = float(albedo)
    if not np.isfinite(albedo) or albedo < 0.0:
        raise ValueError("albedo must be finite and non-negative")
    return albedo


def _checked_earth_radius(earth_radius: float) -> float:
    earth_radius = float(earth_radius)
    if not np.isfinite(earth_radius) or earth_radius <= 0.0:
        raise ValueError("earth_radius must be finite and positive")
    return earth_radius


class CoarseSunSensor:
    r"""One photodiode; mounting quaternions map body axes to sensor axes.

    ``normal`` is expressed in sensor coordinates. ``noise_variance`` is the
    scalar measurement variance, and ``fov_half_angle`` is in radians.
    The cone admits direct sunlight and the point Earth reflection separately.
    Outside both cones the diode still reports electronic bias and noise.

    Earthshine (Earth albedo). A photodiode cannot tell direct sunlight from
    sunlight reflected off the Earth. With ``albedo`` :math:`a > 0` the clean
    reading gains the term

    .. math::

        y_\oplus = k\, a \left(\frac{R_\oplus}{|\mathbf r|}\right)^2
        \max(\hat{\mathbf r}\cdot\hat{\mathbf s}_\oplus, 0)\,
        \max(\mathbf n\cdot\hat{\mathbf n}_{\mathrm{nadir}}, 0),

    with :math:`k` the sensitivity, :math:`\mathbf r` the satellite position,
    :math:`\hat{\mathbf s}_\oplus` the Sun direction from the Earth's centre
    and :math:`\mathbf n` the sensor normal. The Earth is a Lambertian
    reflector seen as a point at the sub-satellite point, as in GenADCS
    0.2.2's ``SunSensorWithEarthshine``; the disc integration, the latitude
    and cloud dependence of the albedo and the crescent seen from inside the
    umbra are left out (Bhanderi and Bak, "Modeling Earth Albedo for
    Satellites in Earth Orbit", AIAA GNC 2005, doi:10.2514/6.2005-6465, give
    the full model). The term is added before bias, noise and clamping, is
    scaled by the scale-factor error, and is zero in eclipse, where the
    reading stays ``NaN``. ``albedo=0`` (the default) is the plain sensor;
    0.3 is the usual global mean (Stephens et al., "The albedo of Earth",
    Rev. Geophys. 53, 2015, doi:10.1002/2014RG000449). The truth samplers
    add it; the filters predict the cosine law only, so earthshine is an
    unmodelled error for them.

    The measurement and Jacobian methods take an optional satellite
    ``position`` (inertial, m). With it, ``sun_inertial`` must be the full
    satellite-to-Sun vector in metres, so that ``sun_inertial + position`` is
    the Sun from the Earth's centre. Without it, or with ``albedo=0``, they
    are the plain cosine law.
    """

    _measurement_stream = StandaloneStream.COARSE_SUN_SENSOR
    seed = 0

    def __init__(
        self,
        position: np.ndarray,
        orientation: np.ndarray,
        misalignment: np.ndarray,
        normal: np.ndarray,
        sensitivity: float,
        saturation_value: float,
        noise_variance: float,
        bias: float | Bias,
        fov_half_angle: float,
        estimate_bias: bool = False,
        *,
        albedo: float = 0.0,
        earth_radius: float = EARTH_RADIUS_M,
    ) -> None:
        check_shape("position", position, (3,))
        check_shape("normal", normal, (3,))
        check_shape("orientation", orientation, (4,))
        check_shape("misalignment", misalignment, (4,))
        norm = np.sqrt(np.dot(normal, normal))
        if norm == 0.0:
            raise ValueError("normal must be nonzero")
        if sensitivity <= 0.0:
            raise ValueError("sensitivity must be positive")
        if saturation_value <= 0.0:
            raise ValueError("saturation_value must be positive")
        if noise_variance <= 0.0:
            raise ValueError("noise_variance must be positive")
        if fov_half_angle <= 0.0 or fov_half_angle > np.pi / 2.0:
            raise ValueError("fov_half_angle must be in (0, pi/2]")
        self.position = position
        self.orientation = orientation / np.sqrt(np.dot(orientation, orientation))
        self.misalignment = misalignment / np.sqrt(np.dot(misalignment, misalignment))
        self.normal = normal / norm
        self.sensitivity = sensitivity
        self.saturation_value = saturation_value
        self.noise_variance = noise_variance
        self.noise_std = np.sqrt(noise_variance)
        self.bias_model, self.bias = as_bias_model(bias, 1, "CoarseSunSensor")
        if isinstance(bias, Bias):
            self.bias = self.bias_model.bias.item()
        self.estimate_bias = bool(estimate_bias)
        self.fov_half_angle = fov_half_angle
        self.albedo = albedo
        self.earth_radius = earth_radius
        self.enabled = True

    @property
    def albedo(self) -> float:
        """Bond albedo of the Earth for the earthshine term; 0 turns it off."""
        return self._albedo

    @albedo.setter
    def albedo(self, value: float) -> None:
        self._albedo = _checked_albedo(value)

    @property
    def earth_radius(self) -> float:
        """Earth radius in metres for the earthshine term."""
        return self._earth_radius

    @earth_radius.setter
    def earth_radius(self, value: float) -> None:
        self._earth_radius = _checked_earth_radius(value)

    def _sun_from_earth(
        self, sun_inertial: np.ndarray, position: np.ndarray
    ) -> np.ndarray:
        sun = np.asarray(sun_inertial, dtype=float)
        position = np.asarray(position, dtype=float)
        if position.shape != (3,):
            raise ValueError("position must have 3 components")
        if np.dot(sun, sun) <= np.dot(position, position):
            raise ValueError(
                "with position, sun_inertial must be the satellite-to-Sun "
                "vector in metres"
            )
        return sun + position

    def earthshine_measurement(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, position: np.ndarray
    ) -> float:
        """The bias- and noise-free earthshine term alone, ignoring eclipse."""
        if self.albedo == 0.0:
            return 0.0
        return earthshine_measurement(
            self._sun_from_earth(sun_inertial, position),
            np.asarray(position, dtype=float),
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.albedo,
            self.earth_radius,
            self.fov_half_angle,
        )

    def _earthshine(
        self,
        sun_inertial: np.ndarray,
        attitude: np.ndarray,
        position: np.ndarray | None,
    ) -> float:
        if position is None:
            return 0.0
        return self.earthshine_measurement(sun_inertial, attitude, position)

    def _jacobian(
        self,
        sun_inertial: np.ndarray,
        attitude: np.ndarray,
        parameter: np.ndarray,
        kind: int,
        position: np.ndarray | None,
    ) -> np.ndarray:
        result = coarse_sun_attitude_jacobian(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            parameter,
            kind,
            self.fov_half_angle,
        )
        if position is None or self.albedo == 0.0:
            return result
        return result + earthshine_attitude_jacobian(
            self._sun_from_earth(sun_inertial, position),
            np.asarray(position, dtype=float),
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.albedo,
            self.earth_radius,
            parameter,
            kind,
            self.fov_half_angle,
        )

    def advance_bias(
        self, elapsed_seconds: float, standard_normal_draw: np.ndarray | None = None
    ) -> None:
        """Advance the bias by its model: drift plus a random-walk step."""
        advance_sensor_bias(self, elapsed_seconds, standard_normal_draw)

    def _effective_bias(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, earthshine: float = 0.0
    ) -> float:
        """Current bias plus the scale-factor error of the unsaturated ideal value."""
        scale = self.bias_model.scale_factor_error[0]
        if scale == 0.0:
            return self.bias
        return self.bias + scale * scalar_sun_measurement(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.bias,
            self.noise_std,
            np.inf,
            False,
            False,
            None,
            earthshine,
            self.fov_half_angle,
        )

    def noiseless_biasfree_measurement(
        self,
        sun_inertial: np.ndarray,
        attitude: np.ndarray,
        position: np.ndarray | None = None,
    ) -> float:
        return scalar_sun_measurement(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.bias,
            self.noise_std,
            self.saturation_value,
            False,
            False,
            None,
            self._earthshine(sun_inertial, attitude, position),
            self.fov_half_angle,
        )

    def noiseless_biased_measurement(
        self,
        sun_inertial: np.ndarray,
        attitude: np.ndarray,
        position: np.ndarray | None = None,
    ) -> float:
        earthshine = self._earthshine(sun_inertial, attitude, position)
        return scalar_sun_measurement(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self._effective_bias(sun_inertial, attitude, earthshine),
            self.noise_std,
            self.saturation_value,
            True,
            False,
            None,
            earthshine,
            self.fov_half_angle,
        )

    def noisy_biasfree_measurement(
        self,
        sun_inertial: np.ndarray,
        attitude: np.ndarray,
        position: np.ndarray | None = None,
    ) -> float:
        earthshine = self._earthshine(sun_inertial, attitude, position)
        return scalar_sun_measurement(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.bias,
            self.noise_std,
            self.saturation_value,
            False,
            True,
            next_draw(self, 1),
            earthshine,
            self.fov_half_angle,
        )

    def noisy_biased_measurement(
        self,
        sun_inertial: np.ndarray,
        attitude: np.ndarray,
        position: np.ndarray | None = None,
    ) -> float:
        earthshine = self._earthshine(sun_inertial, attitude, position)
        return scalar_sun_measurement(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self._effective_bias(sun_inertial, attitude, earthshine),
            self.noise_std,
            self.saturation_value,
            True,
            True,
            next_draw(self, 1),
            earthshine,
            self.fov_half_angle,
        )

    def jacobian_bias(self) -> float:
        return 1.0

    def jacobian_relative_quaternion(
        self,
        sun_inertial: np.ndarray,
        attitude: np.ndarray,
        delta_quaternion: np.ndarray,
        position: np.ndarray | None = None,
    ) -> np.ndarray:
        return self._jacobian(sun_inertial, attitude, delta_quaternion, 0, position)

    def jacobian_relative_mrp(
        self,
        sun_inertial: np.ndarray,
        attitude: np.ndarray,
        delta_mrp: np.ndarray,
        position: np.ndarray | None = None,
    ) -> np.ndarray:
        return self._jacobian(sun_inertial, attitude, delta_mrp, 1, position)

    def jacobian_relative_angle_vector(
        self,
        sun_inertial: np.ndarray,
        attitude: np.ndarray,
        delta_angle: np.ndarray,
        position: np.ndarray | None = None,
    ) -> np.ndarray:
        return self._jacobian(sun_inertial, attitude, delta_angle, 2, position)

    def availability(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, sun_visible: bool = True
    ) -> bool:
        return bool(
            coarse_sun_available(
                sun_inertial,
                attitude,
                self.orientation,
                self.misalignment,
                self.normal,
                self.fov_half_angle,
                self.enabled,
                sun_visible,
            )
        )

    def fisher_information_matrix(
        self, sun_inertial: np.ndarray, attitude: np.ndarray, sun_visible: bool = True
    ) -> np.ndarray:
        if not self.availability(sun_inertial, attitude, sun_visible):
            return np.zeros((3, 3))
        return coarse_sun_information(
            sun_inertial,
            attitude,
            self.orientation,
            self.misalignment,
            self.normal,
            self.sensitivity,
            self.noise_variance,
        )
