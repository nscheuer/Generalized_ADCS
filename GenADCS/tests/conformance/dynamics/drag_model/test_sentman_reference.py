"""Check the quadrature Sentman reference against hand closed forms.

The reference integrates the drifting-Maxwellian fluxes numerically. These
closed forms come from evaluating those integrals by hand at the special
incidences and limits (Sentman 1961; Moe & Moe 2005), not from GenADCS.
"""

import math
from decimal import Decimal

import numpy as np
import pytest

from GenADCS.tests.conformance.dynamics.drag_model.generate_sentman_literals import decimal_erf
from GenADCS.tests.conformance.dynamics.drag_model.sentman_reference import (
    panel_coefficients,
    panel_force,
    reemission_speed,
    thermal_speed,
)

DEFAULTS = (900.0, 300.0, 0.93, 16.0)
SPEED = 7600.0
NORMAL = np.array([0.0, 0.0, 1.0])


def _velocity(angle_deg: float, speed: float = SPEED) -> np.ndarray:
    a = math.radians(angle_deg)
    return speed * np.array([math.sin(a), 0.0, math.cos(a)])


def _ratios(gas_temperature: float = 900.0, speed: float = SPEED):
    s = speed / thermal_speed(gas_temperature, 16.0)
    return s, reemission_speed(speed, 300.0, 0.93, 16.0) / speed


def test_thermal_speed_and_reemission_by_hand() -> None:
    # Atomic oxygen at 900 K: sqrt(2 k T / m) = 967.15 m/s.
    assert thermal_speed(900.0, 16.0) == pytest.approx(
        math.sqrt(2 * 1.380649e-23 * 900.0 / (16 * 1.66053906660e-27)), rel=1e-15
    )
    assert thermal_speed(900.0, 16.0) == pytest.approx(967.15, abs=0.01)
    # Full accommodation at T_w = 0 leaves nothing; no accommodation keeps V / sqrt(2).
    assert reemission_speed(SPEED, 0.0, 1.0, 16.0) == 0.0
    assert reemission_speed(SPEED, 300.0, 0.0, 16.0) == pytest.approx(SPEED / math.sqrt(2.0), rel=1e-15)


def test_ram_face_matches_closed_form() -> None:
    # gamma = 1: I1 = S + O(e^-S^2), I2 = S^2 + 1/2, so C_D = 2 + 1/S^2 + sqrt(pi) v_re/V.
    s, vre = _ratios()
    cd, cl = panel_coefficients(_velocity(0.0), NORMAL, *DEFAULTS)
    assert cd == pytest.approx(2.0 + 1.0 / s**2 + math.sqrt(math.pi) * vre, rel=1e-13)
    assert cl == 0.0


def test_edge_on_face_matches_closed_form() -> None:
    # gamma = 0: I1 = 1/(2 sqrt(pi)), I2 = 1/4.
    s, vre = _ratios()
    cd, cl = panel_coefficients(_velocity(90.0), NORMAL, *DEFAULTS)
    assert cd == pytest.approx(1.0 / (s * math.sqrt(math.pi)), rel=1e-12)
    assert cl == pytest.approx(0.5 / s**2 + 0.5 * vre / s, rel=1e-12)


@pytest.mark.parametrize("angle", (30.0, 60.0))
def test_hyperthermal_limit_matches_diffuse_flat_plate(angle: float) -> None:
    # S -> infinity, on the panel's own area: C_D -> 2 gamma + sqrt(pi) (v_re/V) gamma^2 and C_L -> sqrt(pi) (v_re/V) gamma ell.
    gamma, ell = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    vre = 0.5  # alpha = 0.5, T_w = 0: v_re/V = sqrt((1 - 0.5)/2) = 0.5.
    cd, cl = panel_coefficients(_velocity(angle), NORMAL, 1e-6, 0.0, 0.5, 16.0)
    assert cd == pytest.approx(2.0 * gamma + math.sqrt(math.pi) * vre * gamma**2, rel=1e-10)
    assert cl == pytest.approx(math.sqrt(math.pi) * vre * gamma * ell, rel=1e-10)


def test_cold_beam_is_projected_area_with_cd_two() -> None:
    # alpha = 1, T_w = 0, S -> infinity: F = -rho V^2 A gamma vhat (projected area, C_d = 2).
    velocity = _velocity(40.0)
    force = panel_force(velocity, 1e-11, NORMAL, 2.0, 1e-6, 0.0, 1.0, 16.0)
    gamma = math.cos(math.radians(40.0))
    expected = -0.5 * 1e-11 * SPEED * 2.0 * 2.0 * gamma * velocity
    np.testing.assert_allclose(force, expected, rtol=1e-10)


def test_back_face_is_shadowed_and_edge_floor_scales_as_sqrt_t() -> None:
    ram = panel_force(_velocity(0.0), 1e-11, NORMAL, 1.0, *DEFAULTS)
    back = panel_force(_velocity(180.0), 1e-11, NORMAL, 1.0, *DEFAULTS)
    assert np.linalg.norm(back) < 1e-12 * np.linalg.norm(ram)
    cold, _ = panel_coefficients(_velocity(90.0), NORMAL, 600.0, 300.0, 0.93, 16.0)
    hot, _ = panel_coefficients(_velocity(90.0), NORMAL, 1500.0, 300.0, 0.93, 16.0)
    assert hot / cold == pytest.approx(math.sqrt(1500.0 / 600.0), rel=1e-12)


@pytest.mark.parametrize("x", ("0.25", "0.5", "1", "2", "3", "-2"))
def test_decimal_erf_matches_the_standard_library(x: str) -> None:
    assert float(decimal_erf(Decimal(x))) == pytest.approx(math.erf(float(x)), rel=2e-16)
