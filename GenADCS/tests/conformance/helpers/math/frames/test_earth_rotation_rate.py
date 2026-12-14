"""One Earth rotation rate on every backend, and the right one for its use.

The code needs the rate for the velocity of an Earth-fixed point in an
inertial frame (``omega x r``): the co-rotating atmosphere, the ground
velocity of the forward-motion-compensation goal and the ground-speed bound
of the OBC field-of-view condition. That is the nominal mean angular velocity
of the Earth, ``7.292115e-5 rad/s``, a defining parameter of WGS 84 and GRS80
(NIMA TR8350.2, eq. 3-6 and Table 3.1; IERS Conventions (2010), Table 1.2).

The goal and the OBC condition used ``7.2921159e-5`` before. That is the
WGS 84 rate in a frame that precesses with the equinox (TR8350.2 eq. 3-10,
``7.2921158553e-5``), which is the rate of sidereal time, not of the Earth
against inertial space.
"""

from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import pytest

NOMINAL_EARTH_RATE_RAD_S = 7.292115e-5  # TR8350.2 Table 3.1; IERS (2010) Table 1.2
PRECESSING_FRAME_RATE_RAD_S = 7.2921158553e-5  # TR8350.2 eq. 3-10
BACKENDS = ("python", "cpp", "rust")


def _module(backend: str, name: str) -> ModuleType:
    try:
        return import_module(f"GenADCS.backends.{backend}.{name}")
    except ImportError as exc:
        pytest.fail(f"{backend} backend unavailable; build extensions first: {exc}")


def test_constant_is_the_nominal_value(frames: Any) -> None:
    assert frames.EARTH_ROTATION_RATE_RAD_S == NOMINAL_EARTH_RATE_RAD_S


def test_rust_atmosphere_copy_matches_the_frames_constant() -> None:
    """The Rust atmosphere crate cannot see the frames crate and keeps a copy."""
    atmosphere = _module("rust", "environment.atmosphere.atmospheric_model")
    assert atmosphere.EARTH_ROTATION_RATE_RAD_S == NOMINAL_EARTH_RATE_RAD_S


@pytest.mark.parametrize("backend", BACKENDS)
def test_atmosphere_co_rotates_at_the_nominal_rate(backend: str) -> None:
    atmosphere = _module(backend, "environment.atmosphere")
    position = np.array([3.0e6, -5.0e6, 4.0e6])
    velocity = np.asarray(
        atmosphere.co_rotating_atmosphere_velocity(position, 2_461_000.5)
    )
    expected = np.cross([0.0, 0.0, NOMINAL_EARTH_RATE_RAD_S], position)
    np.testing.assert_allclose(velocity, expected, rtol=1e-15, atol=1e-12)


def test_nominal_rate_is_the_rate_of_the_earth_fixed_frame_in_gcrf(frames: Any) -> None:
    """The constant against the backend's own Earth orientation model.

    Over one day the Earth-fixed frame turns by one revolution plus a small
    angle relative to GCRF. The mean rate that follows is the inertial rate,
    7.2921151467e-5 rad/s (the IAU value, TR8350.2 eq. 3-7). The nominal
    value is that number rounded to seven digits, 2.0e-8 below it, while the
    precessing-frame rate is 9.7e-8 above it.
    """
    jd = 2_461_000.5
    start = np.asarray(frames.ecef_to_gcrf_matrix(jd, jd))
    end = np.asarray(frames.ecef_to_gcrf_matrix(jd + 1.0, jd + 1.0))
    relative = end @ start.T
    angle = np.arccos(np.clip(0.5 * (np.trace(relative) - 1.0), -1.0, 1.0))
    rate = (2.0 * np.pi + angle) / 86400.0
    assert abs(rate / NOMINAL_EARTH_RATE_RAD_S - 1.0) < 3e-8
    assert abs(rate / PRECESSING_FRAME_RATE_RAD_S - 1.0) > 8e-8
