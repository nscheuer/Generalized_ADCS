"""Rust-backed environment models, loaded from their feature modules on demand."""

__all__ = ["Earth", "Environment", "PlanetaryBody", "DE421", "NRLMSISE00", "SMADAtmosphere", "SpaceWeather", "IGRF14", "CHAOS8", "MagneticFieldModel", "WMM", "StarCatalogue"]


def __getattr__(name):
    if name == "Environment":
        from .environment import Environment
        return Environment
    if name in ("Earth", "PlanetaryBody"):
        from . import planetary_body
        return getattr(planetary_body, name)
    if name == "DE421":
        from .ephemeris import DE421
        return DE421
    if name in ("NRLMSISE00", "SpaceWeather"):
        from . import atmosphere
        return getattr(atmosphere, name)
    if name == "SMADAtmosphere":
        from .atmosphere import SMADAtmosphere
        return SMADAtmosphere
    if name in ("IGRF14", "CHAOS8", "MagneticFieldModel", "WMM"):
        from . import magnetic_field_model
        return getattr(magnetic_field_model, name)
    if name == "StarCatalogue":
        from .star_catalogue import StarCatalogue
        return StarCatalogue
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
