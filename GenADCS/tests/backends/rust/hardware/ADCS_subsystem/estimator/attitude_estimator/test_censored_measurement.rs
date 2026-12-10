//! Closed-form checks of the censored (clipped) Gaussian moments.
//!
//! Expected values are independent of the code under test: tabulated erfc
//! values, textbook closed forms for the rectified and the symmetrically
//! clipped Gaussian, and 400-point Gauss-Legendre quadrature of the clipped
//! density for the rest.

use std::f64::consts::PI;

use super::censored_measurement::{
    censored_gaussian_moments, censored_measurement_terms, censored_measurement_update, erfc,
    CensoredTerms,
};

const INF: f64 = f64::INFINITY;

fn close(value: f64, expected: f64, rel: f64, abs_tol: f64) -> bool {
    (value - expected).abs() <= abs_tol + rel * expected.abs()
}

#[test]
fn erfc_matches_tabulated_values() {
    let table = [
        (0.0, 1.0),
        (0.1, 0.8875370839817152),
        (0.5, 0.4795001221869535),
        (1.0, 0.15729920705028513),
        (2.0, 0.004677734981047266),
        (3.0, 2.209049699858544e-05),
        (5.0, 1.5374597944280349e-12),
        (10.0, 2.088487583762545e-45),
        (20.0, 5.395865611607901e-176),
        (-0.3, 1.3286267594591274),
        (-2.0, 1.9953222650189528),
    ];
    for (x, expected) in table {
        assert!(close(erfc(x), expected, 4e-16, 0.0), "erfc({x}) = {}", erfc(x));
    }
    assert_eq!(erfc(INF), 0.0);
    assert_eq!(erfc(-INF), 2.0);
    assert!(erfc(f64::NAN).is_nan());
    // erfc(x) + erfc(-x) = 2 across the three approximation ranges.
    for x in [0.2, 0.46875, 0.47, 1.7, 3.999, 4.001, 6.0] {
        assert!(close(erfc(x) + erfc(-x), 2.0, 4e-16, 0.0));
    }
}

// erfc(x) from mpmath 1.4.1 at 50 digits, rounded to the nearest
// double: generate_erfc_table.py next to this file.
const ERFC_MPMATH: [(f64, f64); 53] = [
    (0.0, 1.0),
    (1e-300, 1.0),
    (1e-20, 1.0),
    (1.1e-16, 0.9999999999999999),
    (1e-10, 0.999999999887162),
    (0.1, 0.887537083981715),
    (0.25, 0.7236736098317631),
    (0.4284609375, 0.5445577383428137),
    (0.46875, 0.507386526782062),
    (0.47, 0.5062549491139179),
    (0.5, 0.4795001221869535),
    (1.0, 0.15729920705028513),
    (1.7, 0.01620954140922544),
    (2.0, 0.004677734981047266),
    (3.0, 2.209049699858544e-05),
    (3.70692095047071, 1.5852030351660913e-07),
    (3.999, 1.554474949099499e-08),
    (4.0, 1.541725790028002e-08),
    (4.001, 1.5290782173248732e-08),
    (5.0, 1.537459794428035e-12),
    (6.0, 2.1519736712498913e-17),
    (10.0, 2.088487583762545e-45),
    (16.749654240297513, 4.840981392262126e-124),
    (20.0, 5.395865611607901e-176),
    (26.0, 5.663192408856143e-296),
    (26.5, 2.2109076642637343e-307),
    (26.543, 2.255835022053937e-308),
    (26.543080529253025, 2.246205145736985e-308),
    (26.6, 1.088512588544227e-309),
    (26.7, 5.253110413596e-312),
    (26.8, 2.484962157e-314),
    (27.0, 5.23705e-319),
    (27.1, 2.33e-321),
    (27.2, 1e-323),
    (27.22, 5e-324),
    (27.226, 5e-324),
    (27.2260171, 5e-324),
    (27.23, 0.0),
    (27.3, 0.0),
    (30.0, 0.0),
    (1000.0, 0.0),
    (-1e-10, 1.000000000112838),
    (-0.1, 1.1124629160182848),
    (-0.3, 1.3286267594591274),
    (-0.5128534995048941, 1.5317224103202876),
    (-1.0, 1.8427007929497148),
    (-2.0, 1.9953222650189528),
    (-3.999, 1.9999999844552505),
    (-4.001, 1.9999999847092178),
    (-5.25410609342558, 1.9999999999998916),
    (-10.0, 2.0),
    (-26.6, 2.0),
    (-27.3, 2.0),
];

/// Against the mpmath table: relative error below 1e-15 for normal results
/// (a 360 000-point scan in [-27.5, 27.5] found at most 8.3e-16), and within
/// three units of 2^-1074 for subnormal ones (x > 26.543; the scan found 3).
/// The Cody approximation stops at 26.543 and returns 0 there; this
/// implementation carries on to the last nonzero double (x = 27.226).
#[test]
fn erfc_matches_the_mpmath_table() {
    let smallest = f64::from_bits(1);
    for (x, expected) in ERFC_MPMATH {
        let value = erfc(x);
        assert!(
            (value - expected).abs() <= 1e-15 * expected.abs() + 3.0 * smallest,
            "erfc({x}) = {value:e}, mpmath {expected:e}"
        );
        if expected > 0.0 {
            assert!(value > 0.0, "erfc({x}) = 0, mpmath {expected:e}");
        }
    }
}

#[test]
fn rectified_gaussian_has_its_closed_form_moments() {
    // Mean 0: E = s / sqrt(2 pi), Var = s^2 (1/2 - 1/(2 pi)).
    for s in [1e-3, 1.0, 40.0] {
        let m = censored_gaussian_moments(0.0, s * s, 0.0, INF);
        assert!(close(m.expected, s / (2.0 * PI).sqrt(), 1e-14, 0.0));
        assert!(close(m.variance, s * s * (0.5 - 0.5 / PI), 1e-13, 0.0));
        assert!(close(m.p_unclipped, 0.5, 1e-15, 0.0));
        assert!(close(m.p_low, 0.5, 1e-15, 0.0));
        assert_eq!(m.p_high, 0.0);
    }
}

#[test]
fn clipped_gaussian_moments_match_closed_forms_and_quadrature() {
    // (mean, sigma, lower, upper, expected, variance, p_unclipped, p_low, p_high)
    let cases: [[f64; 9]; 8] = [
        // Symmetric clip at +/-c, mean 0, x = c / s:
        // Var = s^2 (2 Phi(x) - 1 - 2 x phi(x)) + 2 c^2 (1 - Phi(x)),
        // with Phi and phi at 1 and 2 from tables.
        [0.0, 2.0, -2.0, 2.0, 0.0, 2.064234203846853, 0.6826894921370859,
         0.15865525393145707, 0.15865525393145707],
        [0.0, 1.0, -2.0, 2.0, 0.0, 0.9205369256364229, 0.9544997361036416,
         0.022750131948179195, 0.022750131948179195],
        // E[max(u, 0)] = m Phi(m/s) + s phi(m/s) at m = s = 1.
        [1.0, 1.0, 0.0, INF, 1.0833154705876863, 0.7510878078415915, 0.8413447460685429,
         0.15865525393145707, 0.0],
        // Gauss-Legendre quadrature of the clipped density.
        [0.4, 0.5, 0.0, 0.9, 0.4184458816535295, 0.11216177189543061, 0.6294893474851464,
         0.2118553985833836, 0.15865525393144578],
        [-3.0, 1.0, 0.0, 2.5, 0.00038215106204086155, 0.0002032716789936705,
         0.0013498790420676265, 0.9986501019683929, 1.8989562465882245e-08],
        [0.7, 0.2, 0.1, 0.9, 0.6834133367458622, 0.0299461991820169, 0.8399948480369133,
         0.001349898031629865, 0.15865525393144572],
        [-12.0, 1.0, 0.0, 2.5, 1.4605201169845766e-34, 2.3857971696211347e-35,
         1.7764821120776284e-33, 1.0, 6.057494764411812e-48],
        [14.0, 1.0, 0.0, 2.5, 2.5, 9.617286211879163e-33, 6.595771446113442e-31,
         7.793536819188466e-45, 1.0],
    ];
    for c in cases {
        let m = censored_gaussian_moments(c[0], c[1] * c[1], c[2], c[3]);
        assert!(close(m.expected, c[4], 1e-9, 1e-15), "{c:?} {m:?}");
        assert!(close(m.variance, c[5], 1e-8, 0.0), "{c:?} {m:?}");
        assert!(close(m.p_unclipped, c[6], 1e-9, 0.0), "{c:?} {m:?}");
        assert!(close(m.p_low, c[7], 1e-9, 0.0), "{c:?} {m:?}");
        assert!(close(m.p_high, c[8], 1e-9, 0.0), "{c:?} {m:?}");
        // Cauchy-Schwarz: Cov(u, clip(u))^2 = (p s^2)^2 <= s^2 Var[clip(u)].
        assert!(m.variance >= m.p_unclipped * m.p_unclipped * c[1] * c[1] * (1.0 - 1e-12));
    }
}

#[test]
fn degenerate_inputs_reduce_to_the_gaussian_or_the_plain_clip() {
    let free = censored_gaussian_moments(0.3, 0.04, -INF, INF);
    assert_eq!((free.expected, free.variance), (0.3, 0.04));
    assert_eq!((free.p_unclipped, free.p_low, free.p_high), (1.0, 0.0, 0.0));

    assert_eq!(censored_gaussian_moments(-1.0, 0.0, 0.0, 2.0).expected, 0.0);
    assert_eq!(censored_gaussian_moments(3.0, 0.0, 0.0, 2.0).expected, 2.0);
    let point = censored_gaussian_moments(1.0, 0.0, 0.0, 2.0);
    assert_eq!((point.expected, point.p_unclipped), (1.0, 1.0));
}

#[test]
fn update_terms_are_exact_far_from_every_limit() {
    // y = clip(max(u, lower) + v, floor, ceiling).
    let far = censored_measurement_terms(0.5, 1e-4, 6.25e-10, 0.0, 0.0, 2.5);
    assert_eq!((far.expected, far.slope, far.noise), (0.5, 1.0, 6.25e-10));
    assert_eq!(censored_measurement_terms(0.3, 0.04, 1e-4, -INF, -INF, INF).slope, 1.0);
    // 8.5 standard deviations (state plus noise) is the boundary of the exact
    // branch; just inside it the terms differ only by rounding.
    assert_eq!(censored_measurement_terms(0.0851, 1e-4, 1e-8, 0.0, 0.0, 2.5).slope, 1.0);
    let near = censored_measurement_terms(0.0849, 1e-4, 1e-8, 0.0, 0.0, 2.5);
    assert!(near.slope <= 1.0 && close(near.slope, 1.0, 1e-15, 0.0));
    assert!(close(near.expected, 0.0849, 1e-15, 0.0));
    assert!(close(near.noise, 1e-8, 1e-6, 0.0));
}

#[test]
fn update_terms_on_the_cut_off_match_the_bivariate_quadrant_moments() {
    // Mean on the cut-off, floor at the cut-off, no ceiling: y = max(0, w) for
    // u > 0 and max(0, v) for u < 0, with w = u + v. (u, w) is bivariate
    // normal with correlation rho = s / sw, so with the quadrant moments
    //   P(u>0, w>0) = 1/4 + asin(rho) / (2 pi),
    //   E[w; u>0, w>0] = sw (1 + rho) / (2 sqrt(2 pi)),
    //   E[w^2; u>0, w>0] = sw^2 (pi/2 + asin(rho) + rho sqrt(1 - rho^2)) / (2 pi):
    //   E[y] = (r + sw + s) / (2 sqrt(2 pi)),  slope = P(u>0, w>0),
    //   E[y^2] = r^2 / 4 + E[w^2; u>0, w>0].
    // State-dominated, noise-dominated and balanced.
    for (s, r) in [(0.05_f64, 0.002_f64), (0.002, 0.05), (0.01, 0.01)] {
        let sw = (s * s + r * r).sqrt();
        let rho = s / sw;
        let mean_y = (r + sw + s) / (2.0 * (2.0 * PI).sqrt());
        let slope = 0.25 + rho.asin() / (2.0 * PI);
        let second = 0.25 * r * r
            + sw * sw * (0.5 * PI + rho.asin() + rho * (1.0 - rho * rho).sqrt()) / (2.0 * PI);
        let edge = censored_measurement_terms(0.0, s * s, r * r, 0.0, 0.0, INF);
        assert!(close(edge.expected, mean_y, 1e-10, 0.0), "{s} {r} {edge:?}");
        assert!(close(edge.slope, slope, 1e-10, 0.0), "{s} {r} {edge:?}");
        assert!(
            close(edge.slope * edge.slope * s * s + edge.noise, second - mean_y * mean_y, 1e-9, 0.0),
            "{s} {r} {edge:?}"
        );
    }
}

#[test]
fn update_terms_in_the_dark_without_a_cut_off_and_in_saturation() {
    // Deep in the dark: no slope, and the reading is the dark reading
    // max(0, v), with mean r / sqrt(2 pi) and variance r^2 (1/2 - 1/(2 pi)).
    let (s, r) = (0.05_f64, 0.002_f64);
    let dark = censored_measurement_terms(-2.0, s * s, r * r, 0.0, 0.0, 2.5);
    assert_eq!(dark.slope, 0.0);
    assert!(close(dark.expected, r / (2.0 * PI).sqrt(), 1e-13, 0.0));
    assert!(close(dark.noise, r * r * (0.5 - 0.5 / PI), 1e-12, 0.0));

    // No cut-off (Tobit model): y = max(0, w), w ~ N(0, sw^2), a rectified
    // Gaussian with Cov(u, y) = s^2 / 2.
    let sw = (s * s + r * r).sqrt();
    let tobit = censored_measurement_terms(0.0, s * s, r * r, -INF, 0.0, INF);
    assert!(close(tobit.expected, sw / (2.0 * PI).sqrt(), 1e-14, 0.0));
    assert!(close(tobit.slope, 0.5, 1e-15, 0.0));
    assert!(close(0.25 * s * s + tobit.noise, sw * sw * (0.5 - 0.5 / PI), 1e-13, 0.0));

    // Saturated side, cut-off out of reach: the upper clip of w = u + v at
    // b = (c - m) / sw = 0.5: E[min(w, c)] = m - sw (phi(b) - b (1 - Phi(b)))
    // and slope = Phi(b), with phi(0.5) and Phi(0.5) from tables.
    let (phi_half, cdf_half) = (0.3520653267642995, 0.6914624612740131);
    let sat = censored_measurement_terms(2.475, 0.0024, 0.0001, 0.0, 0.0, 2.5);
    assert!(close(sat.expected, 2.475 - 0.05 * (phi_half - 0.5 * (1.0 - cdf_half)), 1e-13, 0.0));
    assert!(close(sat.slope, cdf_half, 1e-13, 0.0));
}

/// Change of the prediction of `u` in a Kalman update with these terms.
fn step(t: &CensoredTerms, variance: f64, reading: f64) -> f64 {
    t.slope * variance / (t.slope * t.slope * variance + t.noise) * (reading - t.expected)
}

#[test]
fn update_for_a_reading_is_unchanged_while_no_bound_is_active() {
    // Far from every limit: exactly the unclipped update.
    let plain = censored_measurement_update(0.52, 0.5, 1e-4, 6.25e-10, 0.0, 0.0, 2.5, -1.0, 1.0);
    assert_eq!((plain.expected, plain.slope, plain.noise), (0.5, 1.0, 6.25e-10));
    // (reading, mean, variance, noise variance, ceiling): 0.5 sigma dark with
    // a reading 1 sigma lit; a reading at the floor; a reading two noise
    // sigma above the floor; a reading at the ceiling.
    for (reading, mean, variance, noise, ceiling) in [
        (0.005, -0.0025, 2.5e-5, 6.25e-8, 2.5),
        (0.0, 0.0025, 2.5e-5, 6.25e-8, 2.5),
        (0.0005, 0.0025, 2.5e-5, 6.25e-8, 2.5),
        (0.9, 0.88, 4e-4, 1e-6, 0.9),
    ] {
        assert_eq!(
            censored_measurement_update(reading, mean, variance, noise, 0.0, 0.0, ceiling, -1.0, 1.0),
            censored_measurement_terms(mean, variance, noise, 0.0, 0.0, ceiling)
        );
    }
}

#[test]
fn unclipped_reading_moves_the_prediction_by_the_kalman_step_at_most() {
    // The reading is u + v, so the posterior mean of u is the Kalman one. The
    // best linear update alone would pass the reading. Estimate 1 sigma in
    // the dark, then 1 sigma in saturation.
    for (reading, mean, variance, noise, ceiling) in
        [(0.3, -0.05, 2.5e-3, 2.5e-5, 2.5), (0.8, 0.92, 4e-4, 2.5e-5, 0.9)]
    {
        let kalman = variance / (variance + noise) * (reading - mean);
        let free = censored_measurement_terms(mean, variance, noise, 0.0, 0.0, ceiling);
        assert!(step(&free, variance, reading).abs() > 1.5 * kalman.abs());
        let bounded =
            censored_measurement_update(reading, mean, variance, noise, 0.0, 0.0, ceiling, -1.0, 1.0);
        assert!(close(step(&bounded, variance, reading), kalman, 1e-12, 0.0));
        assert_eq!((bounded.expected, bounded.slope), (free.expected, free.slope));
        assert!(bounded.noise > free.noise);
    }
}

#[test]
fn step_away_from_an_unclipped_reading_is_dropped() {
    // Estimate 1 sigma in saturation, predicted reading (0.896) below the
    // reading (0.899) below the estimate (0.95): the linear update would move
    // the estimate away from the reading.
    let free = censored_measurement_terms(0.95, 2.5e-3, 1e-6, 0.0, 0.0, 0.9);
    assert!(step(&free, 2.5e-3, 0.899) > 0.0);
    let dropped = censored_measurement_update(0.899, 0.95, 2.5e-3, 1e-6, 0.0, 0.0, 0.9, -1.0, 1.0);
    assert_eq!(step(&dropped, 2.5e-3, 0.899), 0.0);
    assert_eq!((dropped.slope, dropped.noise), (free.slope, free.noise));
}

#[test]
fn variance_is_capped_at_an_even_spread_over_the_range() {
    // Range of width sqrt(12 * 0.24): the terms are those of variance 0.24
    // whatever the prediction variance. With noise variance 0.01 and no
    // cut-off that is the clipped Gaussian N(0.4, 0.5^2) on [0, 0.9] of the
    // quadrature table above.
    let greatest = -0.6 + 2.88_f64.sqrt();
    let capped = censored_measurement_update(0.0, 0.4, 100.0, 0.01, -INF, 0.0, 0.9, -0.6, greatest);
    assert!(close(capped.expected, 0.4184458816535295, 1e-9, 0.0));
    assert!(close(capped.slope, 0.6294893474851464, 1e-9, 0.0));
    assert!(close(
        capped.slope * capped.slope * 0.24 + capped.noise,
        0.11216177189543061,
        1e-8,
        0.0
    ));
    // No range: no cap.
    let wide = censored_measurement_update(0.0, 0.4, 100.0, 0.01, -INF, 0.0, 0.9, -INF, INF);
    assert_eq!(wide, censored_measurement_terms(0.4, 100.0, 0.01, -INF, 0.0, 0.9));
    assert!(wide.slope < 0.05);
}

#[test]
fn predicted_reading_stays_inside_the_clip_interval() {
    // Ceiling one noise sigma above the cut-off: outside the documented range
    // of the moments, but the predicted reading is still a possible reading.
    let tight = censored_measurement_terms(-0.036, 2.8e-4, 0.084, 0.0, 0.0, 0.0102);
    assert!((0.0..=0.0102).contains(&tight.expected));
    assert!((0.0..=1.0).contains(&tight.slope) && tight.noise > 0.0);
}
