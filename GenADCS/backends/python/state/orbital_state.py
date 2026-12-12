from dataclasses import dataclass, field
from typing import cast

import numpy as np

from GenADCS.backends.python.environment.ephemeris import (
    BODY_EARTH,
    BODY_MOON,
    BODY_SUN,
    EphemerisModel,
)
from GenADCS.backends.python.environment.gravity.j_gravity_model import EARTH_MU_M3_S2
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tdb_jd

KM_TO_M = 1000.0


def keplerian_to_cartesian(
    elements: object,
    mu: float = EARTH_MU_M3_S2,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Convert classical Keplerian elements to ECI position and velocity.

    :param elements: ``(a, e, i, raan, argp, nu)`` with ``a`` in meters and
        angles in radians.
    :type elements: object
    :param mu: Central-body gravitational parameter in m^3/s^2.
    :type mu: float
    :return: Position vector in meters and velocity vector in m/s.
    :rtype: tuple[np.ndarray, np.ndarray]

    """
    a, e, inc, raan, argp, nu = (float(value) for value in elements)
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError("gravitational parameter must be positive and finite")
    if not all(np.isfinite(value) for value in (a, e, inc, raan, argp, nu)):
        raise ValueError("Keplerian elements must be finite")
    if e < 0.0:
        raise ValueError("eccentricity must be non-negative")
    p = a * (1.0 - e * e)
    if not np.isfinite(p) or p <= 0.0:
        raise ValueError(
            "semi_major_axis and eccentricity must yield a positive semi-latus rectum"
        )
    cos_nu, sin_nu = np.cos(nu), np.sin(nu)
    denom = 1.0 + e * cos_nu
    if not np.isfinite(denom) or denom <= 0.0:
        raise ValueError("true_anomaly is out of bounds for orbit")
    r_mag = p / denom
    v_scale = np.sqrt(mu / p)
    r_pf = np.array([r_mag * cos_nu, r_mag * sin_nu, 0.0], dtype=np.float64)
    v_pf = np.array([-v_scale * sin_nu, v_scale * (e + cos_nu), 0.0], dtype=np.float64)

    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(inc), np.sin(inc)
    cw, sw = np.cos(argp), np.sin(argp)
    rot = np.array(
        [
            [cO * cw - sO * sw * ci, -cO * sw - sO * cw * ci, sO * si],
            [sO * cw + cO * sw * ci, -sO * sw + cO * cw * ci, -cO * si],
            [sw * si, cw * si, ci],
        ],
        dtype=np.float64,
    )
    return rot @ r_pf, rot @ v_pf


@dataclass(slots=True)
class OrbitalState:
    r"""Spacecraft orbital state with Cartesian vectors, epoch, and optional ephemeris.

    :param _position: Cartesian position vector in meters with shape ``(3,)``, or ``None``.
    :type _position: np.ndarray | None
    :param _velocity: Cartesian velocity vector in m/s with shape ``(3,)``, or ``None``.
    :type _velocity: np.ndarray | None
    :param julian_date: Epoch Julian date (UTC).
    :type julian_date: float
    :param ephemeris: Optional ephemeris model for celestial body queries. Its
        ``position(body_id, epoch_jd)`` takes a TDB Julian date and returns km.
    :type ephemeris: EphemerisModel | None
    :param _keplerian_elements: Optional 6-tuple of Keplerian orbital elements.
    :type _keplerian_elements: tuple[float, float, float, float, float, float] | None

    """
    _position: np.ndarray | None
    _velocity: np.ndarray | None
    julian_date: float
    ephemeris: EphemerisModel | None = None
    _keplerian_elements: tuple[float, float, float, float, float, float] | None = None
    _body_positions: dict[str | int, np.ndarray] = field(
        default_factory=lambda: cast(dict[str | int, np.ndarray], {}),
        init=False,
        repr=False,
    )
    _body_positions_source: tuple[float, EphemerisModel | None] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        self.julian_date = float(self.julian_date)
        if not np.isfinite(self.julian_date):
            raise ValueError("julian_date must be finite")
        if self._position is not None:
            self._position = self._vector(self._position, "position")
        if self._velocity is not None:
            self._velocity = self._vector(self._velocity, "velocity")

    @staticmethod
    def _vector(value: object, name: str) -> np.ndarray:
        vector = np.asarray(value, dtype=np.float64)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must be a finite 3-vector")
        return np.ascontiguousarray(vector)

    @classmethod
    def from_cartesian(
        cls,
        position: object,
        velocity: object,
        julian_date: float,
        ephemeris: EphemerisModel | None = None,
    ) -> "OrbitalState":
        r"""Construct an ``OrbitalState`` from Cartesian position and velocity vectors.

        :param position: Cartesian position vector in meters with shape ``(3,)``.
        :type position: object
        :param velocity: Cartesian velocity vector in m/s with shape ``(3,)``.
        :type velocity: object
        :param julian_date: Epoch Julian date.
        :type julian_date: float
        :param ephemeris: Optional ephemeris model for celestial body queries.
        :type ephemeris: EphemerisModel | None
        :return: Initialized ``OrbitalState``.
        :rtype: OrbitalState

        """
        return cls(cast(np.ndarray, position), cast(np.ndarray, velocity), julian_date, ephemeris)

    @classmethod
    def from_keplerian(
        cls,
        semi_major_axis: float,
        eccentricity: float,
        inclination: float,
        ascending_node: float,
        argument_of_periapsis: float,
        true_anomaly: float,
        julian_date: float,
        ephemeris: EphemerisModel | None = None,
    ) -> "OrbitalState":
        r"""Construct an ``OrbitalState`` from classical Keplerian elements.

        :param semi_major_axis: Semi-major axis in meters.
        :type semi_major_axis: float
        :param eccentricity: Orbital eccentricity.
        :type eccentricity: float
        :param inclination: Orbital inclination in radians.
        :type inclination: float
        :param ascending_node: Right ascension of the ascending node in radians.
        :type ascending_node: float
        :param argument_of_periapsis: Argument of periapsis in radians.
        :type argument_of_periapsis: float
        :param true_anomaly: True anomaly in radians.
        :type true_anomaly: float
        :param julian_date: Epoch Julian date.
        :type julian_date: float
        :param ephemeris: Optional ephemeris model for celestial body queries.
        :type ephemeris: EphemerisModel | None
        :return: Initialized ``OrbitalState``.
        :rtype: OrbitalState

        """
        elements = (
            semi_major_axis,
            eccentricity,
            inclination,
            ascending_node,
            argument_of_periapsis,
            true_anomaly,
        )
        return cls(None, None, julian_date, ephemeris, elements)

    def _load_cartesian(self) -> None:
        if self._position is None or self._velocity is None:
            if self._keplerian_elements is None:
                raise NotImplementedError(
                    "orbital state has neither Cartesian vectors nor Keplerian elements"
                )
            position, velocity = keplerian_to_cartesian(self._keplerian_elements)
            self._position = position
            self._velocity = velocity

    @property
    def position(self) -> np.ndarray:
        r"""Return the Cartesian position vector in meters.

        :return: Position vector with shape ``(3,)``.
        :rtype: np.ndarray

        """
        self._load_cartesian()
        assert self._position is not None
        return self._position

    @property
    def velocity(self) -> np.ndarray:
        r"""Return the Cartesian velocity vector in m/s.

        :return: Velocity vector with shape ``(3,)``.
        :rtype: np.ndarray

        """
        self._load_cartesian()
        assert self._velocity is not None
        return self._velocity

    def body_position(self, body: str | int) -> np.ndarray:
        r"""Return the Earth-centered position of a celestial body at the state epoch.

        The UTC ``julian_date`` is converted to TDB for the ephemeris query and
        the ephemeris result is converted from km to meters. Results are cached
        until ``julian_date`` or ``ephemeris`` changes.

        :param body: Body name (``"sun"``, ``"earth"``, ``"moon"``) or integer body ID.
        :type body: str | int
        :return: Body position vector in meters with shape ``(3,)``.
        :rtype: np.ndarray

        """
        source = self._body_positions_source
        if (
            source is None
            or source[0] != self.julian_date
            or source[1] is not self.ephemeris
        ):
            self._body_positions.clear()
            self._body_positions_source = (self.julian_date, self.ephemeris)
        if body not in self._body_positions:
            if self.ephemeris is None:
                raise ValueError("an ephemeris must be configured")
            body_ids = {"sun": BODY_SUN, "earth": BODY_EARTH, "moon": BODY_MOON}
            body_id = body_ids[body.lower()] if isinstance(body, str) else int(body)
            self._body_positions[body] = KM_TO_M * np.asarray(
                self.ephemeris.position(body_id, utc_jd_to_tdb_jd(self.julian_date)),
                dtype=np.float64,
            )
        return self._body_positions[body]

    @property
    def sun_position(self) -> np.ndarray:
        r"""Return the Earth-centered Sun position in meters."""
        return self.body_position("sun")

    @property
    def earth_position(self) -> np.ndarray:
        r"""Return the Earth-centered Earth position in meters (zero)."""
        return self.body_position("earth")

    @property
    def moon_position(self) -> np.ndarray:
        r"""Return the Earth-centered Moon position in meters."""
        return self.body_position("moon")
