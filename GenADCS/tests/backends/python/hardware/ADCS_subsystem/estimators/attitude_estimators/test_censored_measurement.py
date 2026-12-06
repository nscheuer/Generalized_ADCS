"""Censored (clipped) measurement moments against closed forms and sampling.

Expected values are independent of the code under test: textbook closed forms
for the rectified and the symmetrically clipped Gaussian, the positive-quadrant
moments of a bivariate normal, 400-point Gauss-Legendre quadrature of the
clipped density, and direct sampling of the sensor model.
"""

from math import asin, inf, pi, sqrt

import numpy as np
import pytest

from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.censored_measurement import (
    censored_gaussian_moments,
    censored_measurement_terms,
)


@pytest.mark.parametrize("s", [1e-3, 1.0, 40.0])
def test_rectified_gaussian_has_its_closed_form_moments(s: float) -> None:
    # Mean 0: E = s / sqrt(2 pi), Var = s^2 (1/2 - 1/(2 pi)).
    expected, variance, p_unclipped, p_low, p_high = censored_gaussian_moments(0.0, s * s, 0.0, inf)
    assert expected == pytest.approx(s / sqrt(2.0 * pi), rel=1e-14)
    assert variance == pytest.approx(s * s * (0.5 - 0.5 / pi), rel=1e-13)
    assert (p_unclipped, p_low, p_high) == pytest.approx((0.5, 0.5, 0.0), abs=1e-15)


# (mean, sigma, lower, upper), (expected, variance, p_unclipped, p_low, p_high)
CLIPPED_CASES = [
    # Symmetric clip at +/-c, mean 0, x = c / s:
    # Var = s^2 (2 Phi(x) - 1 - 2 x phi(x)) + 2 c^2 (1 - Phi(x)), Phi and phi from tables.
    ((0.0, 2.0, -2.0, 2.0),
     (0.0, 2.064234203846853, 0.6826894921370859, 0.15865525393145707, 0.15865525393145707)),
    ((0.0, 1.0, -2.0, 2.0),
     (0.0, 0.9205369256364229, 0.9544997361036416, 0.022750131948179195, 0.022750131948179195)),
    # E[max(u, 0)] = m Phi(m/s) + s phi(m/s) at m = s = 1.
    ((1.0, 1.0, 0.0, inf),
     (1.0833154705876863, 0.7510878078415915, 0.8413447460685429, 0.15865525393145707, 0.0)),
    # Gauss-Legendre quadrature of the clipped density.
    ((0.4, 0.5, 0.0, 0.9),
     (0.4184458816535295, 0.11216177189543061, 0.6294893474851464, 0.2118553985833836,
      0.15865525393144578)),
    ((-3.0, 1.0, 0.0, 2.5),
     (0.00038215106204086155, 0.0002032716789936705, 0.0013498790420676265,
      0.9986501019683929, 1.8989562465882245e-08)),
    ((0.7, 0.2, 0.1, 0.9),
     (0.6834133367458622, 0.0299461991820169, 0.8399948480369133, 0.001349898031629865,
      0.15865525393144572)),
    ((-12.0, 1.0, 0.0, 2.5),
     (1.4605201169845766e-34, 2.3857971696211347e-35, 1.7764821120776284e-33, 1.0,
      6.057494764411812e-48)),
    ((14.0, 1.0, 0.0, 2.5),
     (2.5, 9.617286211879163e-33, 6.595771446113442e-31, 7.793536819188466e-45, 1.0)),
]


@pytest.mark.parametrize("case, reference", CLIPPED_CASES)
def test_clipped_gaussian_moments_match_closed_forms_and_quadrature(case, reference) -> None:
    mean, sigma, lower, upper = case
    moments = censored_gaussian_moments(mean, sigma * sigma, lower, upper)
    np.testing.assert_allclose(moments, reference, rtol=1e-8, atol=1e-15)
    # Cauchy-Schwarz: Cov(u, clip(u))^2 = (p s^2)^2 <= s^2 Var[clip(u)].
    assert moments[1] >= (moments[2] * sigma) ** 2 * (1.0 - 1e-12)


def test_degenerate_inputs_reduce_to_the_gaussian_or_the_plain_clip() -> None:
    assert censored_gaussian_moments(0.3, 0.04, -inf, inf) == (0.3, 0.04, 1.0, 0.0, 0.0)
    assert censored_gaussian_moments(-1.0, 0.0, 0.0, 2.0)[0] == 0.0
    assert censored_gaussian_moments(3.0, 0.0, 0.0, 2.0)[0] == 2.0
    assert censored_gaussian_moments(1.0, 0.0, 0.0, 2.0)[:3] == (1.0, 0.0, 1.0)


def test_update_terms_are_exact_far_from_every_limit() -> None:
    # y = clip(max(u, lower) + v, floor, ceiling).
    assert censored_measurement_terms(0.5, 1e-4, 6.25e-10, 0.0, 0.0, 2.5) == (0.5, 1.0, 6.25e-10)
    assert censored_measurement_terms(0.3, 0.04, 1e-4, -inf, -inf, inf) == (0.3, 1.0, 1e-4)
    # 8.5 standard deviations (state plus noise) is the boundary of the exact
    # branch; just inside it the terms differ only by rounding.
    assert censored_measurement_terms(0.0851, 1e-4, 1e-8, 0.0, 0.0, 2.5) == (0.0851, 1.0, 1e-8)
    expected, slope, noise = censored_measurement_terms(0.0849, 1e-4, 1e-8, 0.0, 0.0, 2.5)
    assert slope <= 1.0
    assert (expected, slope) == pytest.approx((0.0849, 1.0), rel=1e-15)
    assert noise == pytest.approx(1e-8, rel=1e-6)


@pytest.mark.parametrize("s, r", [(0.05, 0.002), (0.002, 0.05), (0.01, 0.01)])
def test_update_terms_on_the_cut_off_match_the_bivariate_quadrant_moments(s, r) -> None:
    """Mean on the cut-off, floor at the cut-off, no ceiling.

    y = max(0, w) for u > 0 and max(0, v) for u < 0, with w = u + v. (u, w) is
    bivariate normal with correlation rho = s / sw, so with the quadrant moments

        P(u>0, w>0) = 1/4 + asin(rho) / (2 pi),
        E[w; u>0, w>0] = sw (1 + rho) / (2 sqrt(2 pi)),
        E[w^2; u>0, w>0] = sw^2 (pi/2 + asin(rho) + rho sqrt(1 - rho^2)) / (2 pi):

        E[y] = (r + sw + s) / (2 sqrt(2 pi)),  slope = P(u>0, w>0),
        E[y^2] = r^2 / 4 + E[w^2; u>0, w>0].

    State-dominated, noise-dominated and balanced.
    """
    sw = sqrt(s * s + r * r)
    rho = s / sw
    mean_y = (r + sw + s) / (2.0 * sqrt(2.0 * pi))
    second = 0.25 * r * r + sw * sw * (0.5 * pi + asin(rho) + rho * sqrt(1.0 - rho * rho)) / (
        2.0 * pi
    )
    expected, slope, noise = censored_measurement_terms(0.0, s * s, r * r, 0.0, 0.0, inf)
    assert expected == pytest.approx(mean_y, rel=1e-10)
    assert slope == pytest.approx(0.25 + asin(rho) / (2.0 * pi), rel=1e-10)
    assert slope * slope * s * s + noise == pytest.approx(second - mean_y * mean_y, rel=1e-9)


def test_update_terms_in_the_dark_without_a_cut_off_and_in_saturation() -> None:
    # Deep in the dark: no slope, and the reading is the dark reading
    # max(0, v), with mean r / sqrt(2 pi) and variance r^2 (1/2 - 1/(2 pi)).
    s, r = 0.05, 0.002
    expected, slope, noise = censored_measurement_terms(-2.0, s * s, r * r, 0.0, 0.0, 2.5)
    assert slope == 0.0
    assert expected == pytest.approx(r / sqrt(2.0 * pi), rel=1e-13)
    assert noise == pytest.approx(r * r * (0.5 - 0.5 / pi), rel=1e-12)

    # No cut-off (Tobit model): y = max(0, w), w ~ N(0, sw^2), a rectified
    # Gaussian with Cov(u, y) = s^2 / 2.
    sw = sqrt(s * s + r * r)
    expected, slope, noise = censored_measurement_terms(0.0, s * s, r * r, -inf, 0.0, inf)
    assert expected == pytest.approx(sw / sqrt(2.0 * pi), rel=1e-14)
    assert slope == pytest.approx(0.5, rel=1e-15)
    assert 0.25 * s * s + noise == pytest.approx(sw * sw * (0.5 - 0.5 / pi), rel=1e-13)

    # Saturated side, cut-off out of reach: the upper clip of w = u + v at
    # b = (c - m) / sw = 0.5: E[min(w, c)] = m - sw (phi(b) - b (1 - Phi(b)))
    # and slope = Phi(b), with phi(0.5) and Phi(0.5) from tables.
    phi_half, cdf_half = 0.3520653267642995, 0.6914624612740131
    expected, slope, _ = censored_measurement_terms(2.475, 0.0024, 0.0001, 0.0, 0.0, 2.5)
    assert expected == pytest.approx(2.475 - 0.05 * (phi_half - 0.5 * (1.0 - cdf_half)), rel=1e-13)
    assert slope == pytest.approx(cdf_half, rel=1e-13)


@pytest.mark.parametrize("noise_ratio", [0.02, 0.3, 1.0, 4.0])
@pytest.mark.parametrize("bias_in_noise", [0.0, 1.5, -1.5])
@pytest.mark.parametrize("offset", [-2.0, -0.5, 0.0, 0.7, 3.0])
@pytest.mark.parametrize("limit", ["dark", "saturation"])
def test_update_terms_match_the_sampled_sensor(noise_ratio, bias_in_noise, offset, limit) -> None:
    """Two million draws of the coarse Sun sensor model
    ``clip(max(u, bias) + v, 0, saturation)`` with the mean ``offset`` state
    standard deviations from the dark cut-off or from saturation."""
    s, saturation = 0.01, 0.9
    r = noise_ratio * s
    bias = bias_in_noise * r
    mean = (bias if limit == "dark" else saturation) + offset * s
    rng = np.random.default_rng(7)
    u = mean + s * rng.standard_normal(2_000_000)
    y = np.clip(np.maximum(u, bias) + r * rng.standard_normal(u.size), 0.0, saturation)
    expected, slope, noise = censored_measurement_terms(mean, s * s, r * r, bias, 0.0, saturation)
    scale = sqrt(s * s + r * r)
    sampled_slope = np.mean((u - mean) * (y - y.mean())) / (s * s)
    # Standard errors: 7e-4 scale on the mean, about 1e-3 (1 + r / s) on the
    # slope, and up to 1 % on the variance where clipping is rare.
    assert expected == pytest.approx(y.mean(), abs=4e-3 * scale)
    assert slope == pytest.approx(sampled_slope, abs=6e-3 * (1.0 + r / s))
    assert slope * slope * s * s + noise == pytest.approx(y.var(), rel=4e-2, abs=1e-5 * scale**2)
