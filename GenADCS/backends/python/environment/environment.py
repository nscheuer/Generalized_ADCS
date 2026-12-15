from dataclasses import dataclass, field

from .atmosphere import AtmosphericModel
from .ephemeris import EphemerisModel
from .gravity import JGravityModel
from .magnetic_field_model import MagneticFieldModel
from .planetary_body import Earth, PlanetaryBody
from .star_catalogue import StarCatalogue


@dataclass(slots=True)
class Environment:
    r"""Container for environmental models used by a simulation.

    :param planetary_body: Central planetary body model (defaults to :class:`~GenADCS.backends.python.environment.planetary_body.earth.Earth`).
    :type planetary_body: PlanetaryBody
    :param atmosphere: Optional atmospheric density/temperature model.
    :type atmosphere: AtmosphericModel | None
    :param magnetic_field: Optional geomagnetic field model.
    :type magnetic_field: MagneticFieldModel | None
    :param j_gravity: Optional zonal coefficients (J2 to J6) for a
        ``ZonalForceModel``. Setting it has no effect on its own: zonal gravity
        is applied only by a ``ZonalForceModel(geometry, environment)`` in
        ``DynamicsConfig.forces``, which reads these coefficients (Earth's
        when ``None``). ``simulate`` warns when it is set without that model.
    :type j_gravity: JGravityModel | None
    :param ephemeris: Optional planetary ephemeris model.
    :type ephemeris: EphemerisModel | None
    :param star_catalogue: Default sky for trackers with a positive minimum star count.
        An explicit tracker catalogue takes precedence.
    :type star_catalogue: StarCatalogue | None

    """
    planetary_body: PlanetaryBody = field(default_factory=Earth)
    atmosphere: AtmosphericModel | None = None
    magnetic_field: MagneticFieldModel | None = None
    j_gravity: JGravityModel | None = None
    ephemeris: EphemerisModel | None = None
    star_catalogue: StarCatalogue | None = None
