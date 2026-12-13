"""Tabulated SMAD atmosphere backed by the Rust numerical model."""

from .._atmosphere import SMAD_ALTITUDE_KM, SMAD_DENSITY_KG_M3, SMAD_EARTH_RADIUS_KM, SMADAtmosphere

__all__ = ["SMAD_ALTITUDE_KM", "SMAD_DENSITY_KG_M3", "SMAD_EARTH_RADIUS_KM", "SMADAtmosphere"]
