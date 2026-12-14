"""Numba implementation of the tabulated SMAD atmosphere."""

from .smad import (
    SMAD_ALTITUDE_KM,
    SMAD_DENSITY_KG_M3,
    SMAD_EARTH_RADIUS_KM,
    SMADAtmosphere,
    smad_density,
    smad_density_altitude,
)

__all__ = [
    "SMAD_ALTITUDE_KM",
    "SMAD_DENSITY_KG_M3",
    "SMAD_EARTH_RADIUS_KM",
    "SMADAtmosphere",
    "smad_density",
    "smad_density_altitude",
]
