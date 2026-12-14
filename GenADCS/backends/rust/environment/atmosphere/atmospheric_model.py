"""Base atmospheric model functions backed by Rust."""

from ._atmosphere import (
    EARTH_ROTATION_RATE_RAD_S,
    AtmosphericModel,
    atmospheric_density,
    co_rotating_atmosphere_velocity,
)

__all__ = ["EARTH_ROTATION_RATE_RAD_S", "AtmosphericModel", "atmospheric_density", "co_rotating_atmosphere_velocity"]
