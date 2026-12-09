from dataclasses import dataclass, field

from .atmosphere import AtmosphericModel
from .ephemeris import EphemerisModel
from .gravity import JGravityModel
from .magnetic_field_model import MagneticFieldModel
from .planetary_body import Earth, PlanetaryBody


@dataclass(slots=True)
class Environment:
    r"""Container for environmental models used by a simulation.

    :param planetary_body: Central planetary body model (defaults to :class:`Earth`).
    :type planetary_body: PlanetaryBody
    :param atmosphere: Optional atmospheric density/temperature model.
    :type atmosphere: AtmosphericModel | None
    :param magnetic_field: Optional geomagnetic field model.
    :type magnetic_field: MagneticFieldModel | None
    :param j_gravity: Optional zonal harmonic gravity perturbation model.
    :type j_gravity: JGravityModel | None
    :param ephemeris: Optional planetary ephemeris model.
    :type ephemeris: EphemerisModel | None

    """
    planetary_body: PlanetaryBody = field(default_factory=Earth)
    atmosphere: AtmosphericModel | None = None
    magnetic_field: MagneticFieldModel | None = None
    j_gravity: JGravityModel | None = None
    ephemeris: EphemerisModel | None = None

    def to_json(self) -> str:
        r"""Return the models and their settings as versioned JSON.

        The document is ``{"schema": "GenADCS.Environment", "version": 1}``
        plus one entry per role, written as in GenADCS 0.2.2:
        ``{"kind": "builtin", "name": ..., "config": {...}}``, or
        ``{"kind": "custom", "class": "module:qualname", "config": ...}`` for a
        model that implements ``to_json_config()``/``from_json_config()``.

        :return: JSON text that :meth:`from_json` reads on any backend.
        :rtype: str
        """
        from GenADCS.backends.shared.runconfig import environment_to_json

        return environment_to_json(self)

    @classmethod
    def from_json(cls, text: str, allow_custom: bool = False) -> "Environment":
        r"""Rebuild an environment from :meth:`to_json` text.

        :param text: JSON text written by ``to_json`` on any backend.
        :type text: str
        :param allow_custom: Import and run custom model classes named in the text.
        :type allow_custom: bool
        :return: The rebuilt environment.
        :rtype: Environment
        :raises ValueError: On another schema or an unsupported version.
        """
        from GenADCS.backends.shared.runconfig import environment_from_json

        return environment_from_json(text, "Python", allow_custom)
