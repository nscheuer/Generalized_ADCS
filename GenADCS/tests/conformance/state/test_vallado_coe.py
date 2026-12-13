"""Orbital-element conversions against Vallado's worked example.

Reference: D. A. Vallado, *Fundamentals of Astrodynamics and Applications*,
4th ed., Microcosm Press, 2013, Example 2-6 (COE2RV, Algorithm 10). The
printed position and velocity include the correction in the book's
consolidated errata (June 2019, page 120: last two decimals 68, 32, 19 and
79, 40, 10). Units: km, km/s and degrees in the book, scaled to SI here.

The same pair is used in both directions:

- COE2RV: the printed elements give the printed state to its printed digits.
- RV2COE (Algorithm 9): the printed state gives back the printed elements.
  The state is rounded to 1 m and 1 mm/s, which limits how closely p can be
  recovered (about 4 m); the angles and e are within half a unit of the
  printed last digit.
"""

from __future__ import annotations

import math
from importlib import import_module
from types import ModuleType
from typing import Any

import numpy as np
import pytest

JD = 2451545.0
# Vallado's Earth value, also GenADCS's default.
MU = 398600.4418e9

# Example 2-6 inputs as printed (km, deg).
P_KM = 11067.790
ECC = 0.83285
INC_DEG, NODE_DEG, ARGP_DEG, NU_DEG = 87.87, 227.89, 53.38, 92.335

# Example 2-6 outputs as printed, with the errata (km, km/s).
R_KM = (6525.368, 6861.532, 6449.119)
V_KMS = (4.902279, 5.533140, -1.975710)


@pytest.fixture(params=("python", "cpp", "rust"))
def state(request: Any) -> ModuleType:
    try:
        return import_module(f"GenADCS.backends.{request.param}.state")
    except ImportError as exc:
        pytest.fail(f"build the {request.param} state backend first: {exc}")


def test_coe2rv_reproduces_vallado_example_2_6(state: Any) -> None:
    a = P_KM * 1e3 / (1.0 - ECC**2)
    orbit = state.OrbitalState.from_keplerian(
        a,
        ECC,
        *np.radians([INC_DEG, NODE_DEG, ARGP_DEG, NU_DEG]),
        JD,
    )
    # Earth mu of the state conversion equals Vallado's value.
    position_km = np.asarray(orbit.position) / 1e3
    velocity_kms = np.asarray(orbit.velocity) / 1e3
    np.testing.assert_allclose(position_km, R_KM, rtol=0, atol=0.0005)
    np.testing.assert_allclose(velocity_kms, V_KMS, rtol=0, atol=0.0000005)


def test_rv2coe_recovers_vallado_example_2_6(state: Any) -> None:
    orbit = state.OrbitalState.from_cartesian(
        np.array(R_KM) * 1e3, np.array(V_KMS) * 1e3, JD
    )
    a, e, inc, node, argp, nu = orbit.to_keplerian(mu=MU)
    p_km = a * (1.0 - e * e) / 1e3
    assert p_km == pytest.approx(P_KM, abs=0.004)
    assert e == pytest.approx(ECC, abs=0.000005)
    degrees = [math.degrees(x) for x in (inc, node, argp)]
    assert degrees == pytest.approx([INC_DEG, NODE_DEG, ARGP_DEG], abs=0.005)
    assert math.degrees(nu) == pytest.approx(NU_DEG, abs=0.0005)
