"""Sensor bias dimensions shared by attitude filter setup and result validation."""

from typing import Any

_BIAS_WIDTHS = {
    "Gyroscope": 3,
    "Magnetometer": 3,
    "CoarseSunSensor": 1,
    "FineSunSensor": 2,
    "FineEarthSensor": 2,
}


def sensor_bias_width(sensor: Any) -> int:
    """Return the number of bias states supported by this sensor kind."""
    return _BIAS_WIDTHS.get(type(sensor).__name__, 0)
