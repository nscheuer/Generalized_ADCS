from dataclasses import dataclass, field
from typing import cast

import numpy as np
from numba import njit

from GenADCS.backends.python.environment.ephemeris import (
    BODY_EARTH,
    BODY_MOON,
    BODY_SUN,
    EphemerisModel,
)
from GenADCS.backends.python.environment.gravity.j_gravity_model import EARTH_MU_M3_S2
from GenADCS.backends.python.helpers.math.frames.conversions import gcrf_to_teme_matrix
from GenADCS.backends.python.helpers.math.time.conversions import (
    utc_jd_to_tdb_jd,
    utc_jd_to_tt_jd,
)

KM_TO_M = 1000.0


#: Standard Earth gravitational parameter :math:`\mu` in m^3/s^2, the
#: IERS Conventions (2010) section 1.2 TT-compatible value the Earth body
#: and the gravity module carry.
EARTH_MU = EARTH_MU_M3_S2

# Tolerance on the eccentricity (dimensionless) and on |n|/|h| below which an
# orbit is treated as circular or equatorial (same values as GenADCS 0.2.2).
_SINGULAR_TOLERANCE = 1e-12


@njit(cache=True, nogil=True)
def _wrap_angle(angle: float) -> float:
    """Wrap to ``[0, 2pi)``, mapping only the rounded upper endpoint to zero.

    ``atan2`` returns ``-1e-17`` as easily as ``+1e-17`` for an angle that is
    exactly zero. A plain modulo turns the first into ``2pi``.
    """
    two_pi = 2.0 * np.pi
    wrapped = angle % two_pi
    if wrapped == two_pi:
        return 0.0
    return wrapped


@njit(cache=True, nogil=True)
def _keplerian_to_cartesian(
    elements: np.ndarray, mu: float
) -> tuple[np.ndarray, np.ndarray]:
    """Convert ``[a, e, i, raan, argp, nu]`` to Cartesian position and velocity.

    Perifocal (PQW) form of Vallado, *Fundamentals of Astrodynamics and
    Applications*, 4th ed., 2013, Algorithm 10 (COE2RV). SI units and radians.
    """
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError("gravitational parameter must be positive and finite")
    for k in range(6):
        if not np.isfinite(elements[k]):
            raise ValueError("Keplerian elements must be finite")
    a, e, inc, raan, argp, nu = (
        elements[0],
        elements[1],
        elements[2],
        elements[3],
        elements[4],
        elements[5],
    )
    if e < 0.0:
        raise ValueError("eccentricity must be non-negative")
    p = a * (1.0 - e * e)
    if not np.isfinite(p) or p <= 0.0:
        raise ValueError(
            "semi_major_axis and eccentricity must yield a positive semi-latus rectum"
        )
    sin_nu, cos_nu = np.sin(nu), np.cos(nu)
    denom = 1.0 + e * cos_nu
    if not np.isfinite(denom) or denom <= 0.0:
        raise ValueError("true_anomaly is out of bounds for orbit")
    r = p / denom
    sqrt_mu_p = np.sqrt(mu / p)
    r_p, r_q = r * cos_nu, r * sin_nu
    v_p, v_q = -sqrt_mu_p * sin_nu, sqrt_mu_p * (e + cos_nu)
    sin_i, cos_i = np.sin(inc), np.cos(inc)
    sin_o, cos_o = np.sin(raan), np.cos(raan)
    sin_w, cos_w = np.sin(argp), np.cos(argp)
    p_vec = np.array(
        [
            cos_o * cos_w - sin_o * sin_w * cos_i,
            sin_o * cos_w + cos_o * sin_w * cos_i,
            sin_w * sin_i,
        ]
    )
    q_vec = np.array(
        [
            -cos_o * sin_w - sin_o * cos_w * cos_i,
            -sin_o * sin_w + cos_o * cos_w * cos_i,
            cos_w * sin_i,
        ]
    )
    return p_vec * r_p + q_vec * r_q, p_vec * v_p + q_vec * v_q


@njit(cache=True, nogil=True)
def _cartesian_to_keplerian(
    position: np.ndarray, velocity: np.ndarray, mu: float
) -> tuple[float, float, float, float, float, float]:
    """Classical elliptic elements ``(a, e, i, raan, argp, nu)`` of a Cartesian state.

    Vallado, *Fundamentals of Astrodynamics and Applications*, 4th ed., 2013,
    Algorithm 9 (RV2COE), with the singular-orbit convention of GenADCS 0.2.2:
    undefined angles are set to zero and the remaining angle is chosen so that
    :func:`_keplerian_to_cartesian` reproduces the state.
    """
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError("gravitational parameter must be positive and finite")
    for k in range(3):
        if not np.isfinite(position[k]) or not np.isfinite(velocity[k]):
            raise ValueError("position and velocity must be finite")
    r_norm = np.sqrt(np.dot(position, position))
    if r_norm == 0.0:
        raise ValueError("position must be nonzero")
    v_sq = np.dot(velocity, velocity)
    h = np.cross(position, velocity)
    h_norm = np.sqrt(np.dot(h, h))
    if h_norm == 0.0:
        raise ValueError("Keplerian elements are undefined for a radial state")
    potential = mu / r_norm
    energy = 0.5 * v_sq - potential
    # Near escape speed the two terms can cancel to either sign.
    if not np.isfinite(energy) or energy >= -8.0 * np.finfo(np.float64).eps * potential:
        raise ValueError("classical elliptic elements require a bound orbit")
    a = -mu / (2.0 * energy)
    e_vec = np.cross(velocity, h) / mu - position / r_norm
    e = np.sqrt(np.dot(e_vec, e_vec))
    node = np.array([-h[1], h[0], 0.0])
    node_norm = np.sqrt(np.dot(node, node))
    # atan2(|n|, h_z) = acos(h_z/|h|) but keeps inclinations below ~1e-8 rad
    # (and within ~1e-8 rad of pi) that acos rounds to exactly 0 (or pi).
    inc = np.arctan2(node_norm, h[2])
    equatorial = node_norm <= _SINGULAR_TOLERANCE * h_norm
    # Sense of motion about +z: +1 prograde, -1 retrograde (only used when equatorial).
    direction = 1.0 if h[2] >= 0.0 else -1.0
    raan = 0.0 if equatorial else np.arctan2(node[1], node[0])
    if e > _SINGULAR_TOLERANCE:
        if equatorial:
            # Longitude of periapsis from +x, in the orbit's own sense.
            argp = np.arctan2(direction * e_vec[1], e_vec[0])
        else:
            argp = np.arctan2(
                np.dot(np.cross(node, e_vec), h) / h_norm, np.dot(node, e_vec)
            )
        nu = np.arctan2(
            np.dot(np.cross(e_vec, position), h) / h_norm, np.dot(e_vec, position)
        )
    else:
        argp = 0.0
        if equatorial:
            # True longitude from +x, in the orbit's own sense.
            nu = np.arctan2(direction * position[1], position[0])
        else:
            # Argument of latitude from the ascending node.
            nu = np.arctan2(
                np.dot(np.cross(node, position), h) / h_norm, np.dot(node, position)
            )
    return (
        a,
        e,
        inc,
        _wrap_angle(raan),
        _wrap_angle(argp),
        _wrap_angle(nu),
    )


def keplerian_to_cartesian(
    elements: object,
    mu: float = EARTH_MU,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Convert classical Keplerian elements to ECI position and velocity.

    :param elements: ``(a, e, i, raan, argp, nu)`` with ``a`` in meters and
        angles in radians.
    :type elements: object
    :param mu: Central-body gravitational parameter in m^3/s^2; defaults to
        the Earth value :data:`EARTH_MU`.
    :type mu: float
    :return: Position vector in meters and velocity vector in m/s.
    :rtype: tuple[np.ndarray, np.ndarray]

    """
    return _keplerian_to_cartesian(np.asarray(elements, dtype=np.float64), float(mu))


def _optional_array_equal(left: object, right: object) -> bool:
    if left is None or right is None:
        return left is right
    return np.array_equal(np.asarray(left), np.asarray(right))


@dataclass(slots=True, eq=False)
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

    # Standalone propagation keeps the public Julian date and its rounding error (s).
    _sgp4_epoch: tuple[float, float] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __eq__(self, other: object) -> bool:
        # See AttitudeState: array fields need np.array_equal for a bool result.
        if not isinstance(other, OrbitalState):
            return NotImplemented
        return (
            _optional_array_equal(self._position, other._position)
            and _optional_array_equal(self._velocity, other._velocity)
            and self.julian_date == other.julian_date
            and self.ephemeris is other.ephemeris
            and self._keplerian_elements == other._keplerian_elements
            and self._body_positions.keys() == other._body_positions.keys()
            and all(
                np.array_equal(self._body_positions[key], other._body_positions[key])
                for key in self._body_positions
            )
        )

    __hash__ = None  # type: ignore[assignment]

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
        :param julian_date: Epoch Julian date (UTC).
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
        :param julian_date: Epoch Julian date (UTC).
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

    @classmethod
    def from_tle(
        cls,
        line1: str,
        line2: str,
        julian_date: float | None = None,
        ephemeris: EphemerisModel | None = None,
    ) -> "OrbitalState":
        r"""Construct an ``OrbitalState`` by evaluating a TLE with SGP4.

        SGP4's TEME output is rotated to GCRF metres and metres per second
        with the package's frame model.

        :param line1: First TLE line.
        :type line1: str
        :param line2: Second TLE line.
        :type line2: str
        :param julian_date: UTC Julian date to sample; defaults to the TLE epoch.
        :type julian_date: float | None
        :param ephemeris: Optional ephemeris model for celestial body queries.
        :type ephemeris: EphemerisModel | None
        :return: Initialized ``OrbitalState``.
        :rtype: OrbitalState
        :raises ValueError: If the TLE is malformed or SGP4 reports an error.

        """
        from GenADCS.backends.python.propagation.orbital_propagators._sgp4_kernel import (
            error_message,
            sgp4_gcrf,
        )
        from GenADCS.backends.python.propagation.orbital_propagators._tle import (
            tle_record,
        )

        record, epoch_jd = tle_record(line1, line2)
        jd = epoch_jd if julian_date is None else float(julian_date)
        code, position, velocity = sgp4_gcrf(record, jd)
        if code:
            raise ValueError(error_message(code))
        return cls(position, velocity, jd, ephemeris)

    def to_tle(
        self, *, satellite_number: int = 99999, classification: str = "U"
    ) -> tuple[str, str]:
        r"""Format the osculating state as an approximate two-line element set.

        Rotate the GCRF position and velocity to TEME at the state epoch.
        The output uses osculating elements with B* set to zero. Use
        :func:`GenADCS.backends.python.propagation.fit_tle` to fit SGP4 mean
        elements instead.

        :param satellite_number: Five-digit catalogue number, 0 to 99999.
        :type satellite_number: int
        :param classification: ``"U"``, ``"C"`` or ``"S"``.
        :type classification: str
        :return: ``(line1, line2)``.
        :rtype: tuple[str, str]

        """
        import math

        from GenADCS.backends.python.propagation.orbital_propagators._tle import (
            EARTH_MU,
            _mean_anomaly,
            classical_from_rv,
            format_tle,
        )

        # Invert the SGP4 import rotation for both quasi-inertial vectors.
        to_teme = gcrf_to_teme_matrix(utc_jd_to_tt_jd(self.julian_date))
        position, velocity = self._cartesian()
        a, e, inc, raan, argp, nu = classical_from_rv(
            to_teme @ position, to_teme @ velocity, EARTH_MU
        )
        mean_motion = math.sqrt(EARTH_MU / a**3) * 86400.0 / (2.0 * math.pi)
        return format_tle(
            self.julian_date, inc, raan, e, argp, _mean_anomaly(e, nu), mean_motion,
            satellite_number=satellite_number, classification=classification,
        )

    def _cartesian(self) -> tuple[np.ndarray, np.ndarray]:
        if self._position is not None and self._velocity is not None:
            return self._position, self._velocity
        if self._keplerian_elements is None:
            raise ValueError(
                "orbital state has neither Cartesian vectors nor Keplerian elements"
            )
        return _keplerian_to_cartesian(
            np.asarray(self._keplerian_elements, dtype=np.float64), EARTH_MU
        )

    @property
    def position(self) -> np.ndarray:
        r"""Return the Cartesian position vector in meters.

        A state built with :meth:`from_keplerian` is converted with the
        perifocal map of Vallado (2013), Algorithm 10, and Earth's
        :data:`EARTH_MU`.

        :return: Position vector with shape ``(3,)``.
        :rtype: np.ndarray

        """
        return self._cartesian()[0]

    @property
    def velocity(self) -> np.ndarray:
        r"""Return the Cartesian velocity vector in m/s.

        :return: Velocity vector with shape ``(3,)``.
        :rtype: np.ndarray

        """
        return self._cartesian()[1]

    def to_keplerian(
        self, *, mu: float = EARTH_MU
    ) -> tuple[float, float, float, float, float, float]:
        r"""Return the classical elements of the state.

        The elements are computed from the Cartesian state with Vallado's
        RV2COE (*Fundamentals of Astrodynamics and Applications*, 4th ed.,
        2013, Algorithm 9). They use the order, units and names of
        :meth:`from_keplerian`, so ``from_keplerian(*to_keplerian(), jd)``
        reproduces the state. Angles are wrapped to :math:`[0, 2\pi)`.

        Where an angle is undefined it is set to zero (as in GenADCS 0.2.2):

        - circular inclined: ``argument_of_periapsis = 0`` and
          ``true_anomaly`` is the argument of latitude;
        - elliptic equatorial: ``ascending_node = 0`` and
          ``argument_of_periapsis`` is the longitude of periapsis from +x,
          measured in the direction of motion;
        - circular equatorial: both are 0 and ``true_anomaly`` is the true
          longitude from +x, measured in the direction of motion.

        An orbit is circular when :math:`e \le 10^{-12}` and equatorial when
        :math:`|\mathbf{n}| \le 10^{-12} |\mathbf{h}|`.

        :param mu: Gravitational parameter in m^3/s^2.
        :type mu: float
        :return: ``(semi_major_axis [m], eccentricity, inclination,
            ascending_node, argument_of_periapsis, true_anomaly)``, angles in
            radians.
        :rtype: tuple[float, float, float, float, float, float]
        :raises ValueError: If ``mu`` is not positive and finite, the position
            is zero, the state is radial, or the specific orbital energy
            is positive or indistinguishable from zero at float64 precision.

        """
        position, velocity = self._cartesian()
        a, e, inc, raan, argp, nu = _cartesian_to_keplerian(
            np.asarray(position, dtype=np.float64),
            np.asarray(velocity, dtype=np.float64),
            float(mu),
        )
        return (
            float(a),
            float(e),
            float(inc),
            float(raan),
            float(argp),
            float(nu),
        )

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
