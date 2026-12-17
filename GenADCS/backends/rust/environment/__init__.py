"""Rust-backed environment models, loaded from their feature modules on demand."""

__all__ = [
    "Earth", "Environment", "PlanetaryBody", "DE421", "EphemerisModel",
    "AtmosphericModel", "NRLMSISE00", "SMADAtmosphere", "SpaceWeather",
    "IGRF14", "CHAOS8", "MagneticFieldModel", "WMM", "StarCatalogue",
    "J2", "J3", "J4", "J5", "J6", "JGravityModel",
]


def __getattr__(name):
    if name == "Environment":
        from .environment import Environment
        return Environment
    if name in ("Earth", "PlanetaryBody"):
        from . import planetary_body
        return getattr(planetary_body, name)
    if name in ("J2", "J3", "J4", "J5", "J6", "JGravityModel"):
        from . import gravity
        return getattr(gravity, name)
    if name in ("DE421", "EphemerisModel"):
        from . import ephemeris
        return getattr(ephemeris, name)
    if name in ("AtmosphericModel", "NRLMSISE00", "SMADAtmosphere", "SpaceWeather"):
        from . import atmosphere
        return getattr(atmosphere, name)
    if name in ("IGRF14", "CHAOS8", "MagneticFieldModel", "WMM"):
        from . import magnetic_field_model
        return getattr(magnetic_field_model, name)
    if name == "StarCatalogue":
        from .star_catalogue import StarCatalogue
        return StarCatalogue
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
