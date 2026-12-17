//! Moments of a clipped (censored) scalar measurement for Kalman updates.
//!
//! A sensor that clips its output does not measure the quantity it clips: a
//! reading at a limit says only that the quantity is at or beyond that limit.
//! These functions replace the predicted reading, its variance and its slope
//! by the moments of the clipped reading under a Gaussian prediction, as in
//! the Tobit Kalman filter (Allik, Miller, Piovoso and Zurakowski, IEEE Trans.
//! Control Systems Technology 24(1), 2016) extended to two limits and to a
//! cut-off that acts before the sensor noise.
//!
//! The limits are arguments, so any saturating scalar channel can use them.
//! The attitude filters use them for the coarse Sun sensor only.
//!
//! `non_detection_moments` covers the fully censored case, where the sensor
//! returned no reading at all: the quantity is known only to lie at or beyond
//! a limit. The sequential UKF and SRUKF can use it for a silent fine Sun or
//! fine Earth sensor (a negative-information, or non-detection, update).

/// Outside this many standard deviations a limit has probability below 1e-16,
/// so the clipped and unclipped moments are equal in double precision.
pub const EXACT_SIGMAS: f64 = 8.5;

/// The returned noise variance is kept above this fraction of the sensor noise
/// variance, so a surely clipped reading does not make the innovation singular.
pub const NOISE_FLOOR: f64 = 1e-6;

/// A reading more than this many noise standard deviations above the cut-off
/// and the floor is taken to be unclipped there.
pub const UNCLIPPED_SIGMAS: f64 = 5.0;

/// A missing reading that the prediction put more than this many standard
/// deviations away is taken as evidence against the prediction.
pub const SURPRISE_SIGMAS: f64 = 3.0;

/// Above this many standard deviations the hazard of the normal distribution
/// is taken from its continued fraction, which does not cancel.
const HAZARD_SERIES_SIGMAS: f64 = 3.0;
const HAZARD_SERIES_TERMS: usize = 80;

const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;
const INV_SQRT_2PI: f64 = 0.3989422804014327;

/// Positive nodes and weights of the 16-point Gauss-Legendre rule on [-1, 1].
const GAUSS_NODES: [f64; 8] = [
    0.09501250983763744,
    0.2816035507792589,
    0.45801677765722737,
    0.6178762444026438,
    0.755404408355003,
    0.8656312023878318,
    0.9445750230732326,
    0.9894009349916499,
];
const GAUSS_WEIGHTS: [f64; 8] = [
    0.1894506104550685,
    0.18260341504492358,
    0.16915651939500254,
    0.14959598881657674,
    0.12462897125553388,
    0.09515851168249279,
    0.062253523938647894,
    0.027152459411754096,
];

/// Moments of a clipped Gaussian.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CensoredMoments {
    pub expected: f64,
    pub variance: f64,
    pub p_unclipped: f64,
    pub p_low: f64,
    pub p_high: f64,
}

/// Kalman update terms for a clipped scalar measurement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CensoredTerms {
    /// Predicted reading `E[y]`.
    pub expected: f64,
    /// `Cov(u, y) / Var(u)`, in `[0, 1]`; scales the measurement Jacobian.
    pub slope: f64,
    /// Replaces the sensor noise variance.
    pub noise: f64,
}

/// Complementary error function, by W. J. Cody's rational Chebyshev
/// approximations (Math. Comp. 23, 1969).
///
/// Against 50-digit mpmath on 360 000 points in [-27.5, 27.5] the relative
/// error is at most 8.3e-16 (the macOS C library `erfc` has the same maximum).
/// Below the smallest normal double (x > 26.543) the result is a subnormal
/// within 3 units of 2^-1074 of the exact value, and correctly rounded from
/// x = 26.7; it is 0 from x = 27.3 (the exact value rounds to 0 beyond
/// 27.226). The table test in tests/backends/rust/.../test_censored_measurement.rs
/// checks this; its generator is next to it.
// Cody\'s coefficients keep their published digits (same f64 as the short form).
#[allow(clippy::excessive_precision)]
pub fn erfc(x: f64) -> f64 {
    const A: [f64; 5] = [
        3.16112374387056560e00,
        1.13864154151050156e02,
        3.77485237685302021e02,
        3.20937758913846947e03,
        1.85777706184603153e-1,
    ];
    const B: [f64; 4] = [
        2.36012909523441209e01,
        2.44024637934444173e02,
        1.28261652607737228e03,
        2.84423683343917062e03,
    ];
    const C: [f64; 9] = [
        5.64188496988670089e-1,
        8.88314979438837594e00,
        6.61191906371416295e01,
        2.98635138197400131e02,
        8.81952221241769090e02,
        1.71204761263407058e03,
        2.05107837782607147e03,
        1.23033935479799725e03,
        2.15311535474403846e-8,
    ];
    const D: [f64; 8] = [
        1.57449261107098347e01,
        1.17693950891312499e02,
        5.37181101862009858e02,
        1.62138957456669019e03,
        3.29079923573345963e03,
        4.36261909014324716e03,
        3.43936767414372164e03,
        1.23033935480374942e03,
    ];
    const P: [f64; 6] = [
        3.05326634961232344e-1,
        3.60344899949804439e-1,
        1.25781726111229246e-1,
        1.60837851487422766e-2,
        6.58749161529837803e-4,
        1.63153871373020978e-2,
    ];
    const Q: [f64; 5] = [
        2.56852019228982242e00,
        1.87295284992346725e00,
        5.27905102951428412e-1,
        6.05183413124413191e-2,
        2.33520497626869185e-3,
    ];
    const INV_SQRT_PI: f64 = 5.6418958354775628695e-1;

    if x.is_nan() {
        return f64::NAN;
    }
    let y = x.abs();
    if y <= 0.46875 {
        let ysq = if y > 1.11e-16 { y * y } else { 0.0 };
        let mut num = A[4] * ysq;
        let mut den = ysq;
        for i in 0..3 {
            num = (num + A[i]) * ysq;
            den = (den + B[i]) * ysq;
        }
        return 1.0 - x * (num + A[3]) / (den + B[3]);
    }
    let mut result = if y <= 4.0 {
        let mut num = C[8] * y;
        let mut den = y;
        for i in 0..7 {
            num = (num + C[i]) * y;
            den = (den + D[i]) * y;
        }
        (num + C[7]) / (den + D[7])
    } else if y >= 27.3 {
        0.0
    } else {
        let ysq = 1.0 / (y * y);
        let mut num = P[5] * ysq;
        let mut den = ysq;
        for i in 0..4 {
            num = (num + P[i]) * ysq;
            den = (den + Q[i]) * ysq;
        }
        (INV_SQRT_PI - ysq * (num + P[4]) / (den + Q[4])) / y
    };
    if result != 0.0 {
        // exp(-y^2) in two factors, so the rounding of y^2 does not matter.
        let head = (y * 16.0).trunc() / 16.0;
        let tail = (y - head) * (y + head);
        if y < 26.543 {
            result *= (-head * head).exp() * (-tail).exp();
        } else {
            // Subnormal result (Cody stops here and returns 0). exp(-head^2)
            // would itself be subnormal and lose digits, so multiply by
            // exp(-head^2 / 2) twice: both factors stay normal and only the
            // last product is rounded to the subnormal grid. head^2 / 2 is
            // exact (head is a multiple of 1/16).
            let half = (-0.5 * head * head).exp();
            result = result * (-tail).exp() * half * half;
        }
    }
    if x < 0.0 {
        2.0 - result
    } else {
        result
    }
}

/// Moments of `clip(u, lower, upper)` for `u ~ N(mean, variance)`. A limit
/// may be infinite.
pub fn censored_gaussian_moments(mean: f64, variance: f64, lower: f64, upper: f64) -> CensoredMoments {
    if !(variance > 0.0) {
        let (expected, p_unclipped, p_low, p_high) = if mean < lower {
            (lower, 0.0, 1.0, 0.0)
        } else if mean > upper {
            (upper, 0.0, 0.0, 1.0)
        } else {
            (mean, 1.0, 0.0, 0.0)
        };
        return CensoredMoments {
            expected,
            variance: 0.0,
            p_unclipped,
            p_low,
            p_high,
        };
    }
    let s = variance.sqrt();
    let a = (lower - mean) / s;
    let b = (upper - mean) / s;
    let p_low = 0.5 * erfc(-a * INV_SQRT_2);
    let p_high = 0.5 * erfc(b * INV_SQRT_2);
    // With both limits above the mean, take the difference of upper tails.
    let p_un = if a > 0.0 {
        0.5 * erfc(a * INV_SQRT_2) - p_high
    } else {
        0.5 * erfc(-b * INV_SQRT_2) - p_low
    };
    // Not clamp(): max() maps NaN to 0.0 here, clamp() would keep NaN.
    #[allow(clippy::manual_clamp)]
    let p_un = p_un.max(0.0).min(1.0);
    let pdf_a = INV_SQRT_2PI * (-0.5 * a * a).exp();
    let pdf_b = INV_SQRT_2PI * (-0.5 * b * b).exp();
    let a_pdf = if pdf_a > 0.0 { a * pdf_a } else { 0.0 };
    let b_pdf = if pdf_b > 0.0 { b * pdf_b } else { 0.0 };

    let mut expected = mean * p_un + s * (pdf_a - pdf_b);
    if p_low > 0.0 {
        expected += lower * p_low;
    }
    if p_high > 0.0 {
        expected += upper * p_high;
    }

    // Second moment about the expected value, one region at a time.
    let shift = mean - expected;
    let mut spread =
        variance * (p_un + a_pdf - b_pdf) + 2.0 * shift * s * (pdf_a - pdf_b) + shift * shift * p_un;
    if p_low > 0.0 {
        spread += p_low * (lower - expected) * (lower - expected);
    }
    if p_high > 0.0 {
        spread += p_high * (upper - expected) * (upper - expected);
    }
    CensoredMoments {
        expected,
        variance: spread.max(0.0),
        p_unclipped: p_un,
        p_low,
        p_high,
    }
}

/// `E[1(t > 0)]`, `E[t]` and `E[t^2]` over `u > lower` for the shortfall
/// `t = max(floor - u - v, 0)` of the noisy reading below the floor.
///
/// 16-point Gauss-Legendre on four panels over the part of `u > lower` where
/// both the density of `u` and the shortfall are above rounding.
fn shortfall_moments(mean: f64, sigma: f64, noise_std: f64, lower: f64, floor: f64) -> [f64; 3] {
    let start = lower.max(mean - EXACT_SIGMAS * sigma);
    let stop = (floor + EXACT_SIGMAS * noise_std).min(mean + EXACT_SIGMAS * sigma);
    let mut out = [0.0; 3];
    if !(stop > start) {
        return out;
    }
    let half = 0.125 * (stop - start);
    for panel in 0..4 {
        let centre = start + (2 * panel + 1) as f64 * half;
        for k in 0..8 {
            for sign in [-1.0, 1.0] {
                let u = centre + sign * half * GAUSS_NODES[k];
                let z = (u - mean) / sigma;
                let weight = half * GAUSS_WEIGHTS[k] * INV_SQRT_2PI * (-0.5 * z * z).exp() / sigma;
                let t = (u - floor) / noise_std;
                let tail = 0.5 * erfc(t * INV_SQRT_2);
                let pdf_t = INV_SQRT_2PI * (-0.5 * t * t).exp();
                out[0] += weight * tail;
                out[1] += weight * noise_std * (pdf_t - t * tail);
                out[2] += weight * noise_std * noise_std * ((1.0 + t * t) * tail - t * pdf_t);
            }
        }
    }
    out
}

/// Kalman update terms for `y = clip(max(u, lower) + v, floor, ceiling)`.
///
/// `u ~ N(mean, variance)` is the unclipped prediction (`variance` from the
/// state only) and `v ~ N(0, noise_variance)` the sensor noise. `lower` is a
/// cut-off applied before the noise (`-inf` for none); `floor` and `ceiling`
/// clip the noisy output (`-inf`/`inf` for none). The slope is
/// `Cov(u, y) / Var(u)`, the probability that the reading follows `u`. The
/// innovation variance `slope^2 * variance + noise` equals `Var[y]`; `noise`
/// is never below [`NOISE_FLOOR`] times `noise_variance`.
///
/// With every limit more than [`EXACT_SIGMAS`] standard deviations away the
/// result is exactly `(mean, 1.0, noise_variance)`, the unclipped update. With
/// no cut-off in reach these are the moments of the two-limit Tobit model.
/// With the cut-off in reach the ceiling is taken to be at least five noise
/// standard deviations above `max(lower, floor)`; closer than that the moments
/// are approximate (`expected` stays inside the clip interval).
pub fn censored_measurement_terms(
    mean: f64,
    variance: f64,
    noise_variance: f64,
    lower: f64,
    floor: f64,
    ceiling: f64,
) -> CensoredTerms {
    let state_variance = variance.max(0.0);
    let noise_variance = noise_variance.max(0.0);
    let total_variance = state_variance + noise_variance;
    let sigma = state_variance.sqrt();
    let noise_std = noise_variance.sqrt();
    if mean - EXACT_SIGMAS * sigma > lower || lower + EXACT_SIGMAS * noise_std < floor {
        let reach = EXACT_SIGMAS * total_variance.sqrt();
        if mean - reach > floor && mean + reach < ceiling {
            return CensoredTerms {
                expected: mean,
                slope: 1.0,
                noise: noise_variance,
            };
        }
        // The cut-off cannot be seen: noise inside a plain clip.
        let m = censored_gaussian_moments(mean, total_variance, floor, ceiling);
        return CensoredTerms {
            expected: m.expected,
            slope: m.p_unclipped,
            noise: (m.variance - m.p_unclipped * m.p_unclipped * state_variance)
                .max(NOISE_FLOOR * noise_variance),
        };
    }

    // Below the cut-off the sensor reads the cut-off value plus noise, clipped.
    let held = censored_gaussian_moments(lower, noise_variance, floor, ceiling);
    if !(sigma > 0.0) {
        return CensoredTerms {
            expected: held.expected,
            slope: 0.0,
            noise: held.variance.max(NOISE_FLOOR * noise_variance),
        };
    }
    let a = (lower - mean) / sigma;
    let p_low = 0.5 * erfc(-a * INV_SQRT_2);
    let p_above = 0.5 * erfc(a * INV_SQRT_2);
    let pdf_a = INV_SQRT_2PI * (-0.5 * a * a).exp();
    // First and second moments of y about c, the nearer of the two plateaus.
    let c = if mean < lower { held.expected } else { mean };
    let mut first = p_low * (held.expected - c) + (mean - c) * p_above + sigma * pdf_a;
    let mut second = p_low * (held.variance + (held.expected - c) * (held.expected - c))
        + ((mean - c) * (mean - c) + total_variance) * p_above
        + sigma * (mean + lower - 2.0 * c) * pdf_a;
    let mut slope = p_above;
    if noise_std > 0.0 {
        // Above the cut-off the noisy reading can still fall below the floor.
        let t = shortfall_moments(mean, sigma, noise_std, lower, floor);
        first += t[1];
        second += 2.0 * (floor - c) * t[1] - t[2];
        slope -= t[0];
    }
    if ceiling.is_finite() {
        // ... or rise above the ceiling.
        let total = total_variance.sqrt();
        let b = (ceiling - mean) / total;
        let tail = 0.5 * erfc(b * INV_SQRT_2);
        let pdf_b = INV_SQRT_2PI * (-0.5 * b * b).exp();
        let excess = total * (pdf_b - b * tail);
        first -= excess;
        second -=
            2.0 * (ceiling - c) * excess + total_variance * ((1.0 + b * b) * tail - b * pdf_b);
        slope -= tail;
    }
    // Not clamp(): max() maps NaN to 0.0 here, clamp() would keep NaN.
    #[allow(clippy::manual_clamp)]
    let slope = slope.max(0.0).min(1.0);
    let spread = second - first * first;
    CensoredTerms {
        expected: (c + first).max(floor).min(ceiling),
        slope,
        noise: (spread - slope * slope * state_variance).max(NOISE_FLOOR * noise_variance),
    }
}

/// [`censored_measurement_terms`] for one `reading`, with the step bounded.
///
/// The terms give the best linear update over all readings under a Gaussian
/// prediction of `u`. On its own that update can move the prediction of `u`
/// further than one reading can justify, so two bounds apply:
///
/// * `u` lies in `[least, greatest]` (`-inf`/`inf` for none). The terms are
///   computed with `variance` capped at that of an even spread over this
///   range, `(greatest - least)^2 / 12`, so a prediction that is much wider
///   than the range does not make a clipped reading look uninformative;
/// * a reading below the ceiling and more than [`UNCLIPPED_SIGMAS`] noise
///   standard deviations above the cut-off and the floor is `u + v`. The step
///   of the prediction of `u`,
///   `slope * variance / (slope^2 * variance + noise) * (reading - expected)`,
///   is then no longer than the unclipped Kalman step
///   `variance / (variance + noise_variance) * (reading - mean)`: the returned
///   noise variance is raised until it is. If the step would point away from
///   the reading, `expected` is set to the reading and the prediction does
///   not move. An upward step is bounded in the same way for any reading
///   below the ceiling.
///
/// Far from every limit the result is exactly `(mean, 1.0, noise_variance)`;
/// while no bound is active it is [`censored_measurement_terms`] unchanged.
pub fn censored_measurement_update(
    reading: f64,
    mean: f64,
    variance: f64,
    noise_variance: f64,
    lower: f64,
    floor: f64,
    ceiling: f64,
    least: f64,
    greatest: f64,
) -> CensoredTerms {
    let state_variance = variance.max(0.0);
    let noise_variance = noise_variance.max(0.0);
    let span = greatest - least;
    let mut terms = censored_measurement_terms(
        mean,
        state_variance.min(span * span / 12.0),
        noise_variance,
        lower,
        floor,
        ceiling,
    );
    if terms.slope == 1.0 && terms.expected == mean {
        return terms;
    }
    let gained = terms.slope * state_variance;
    if !(gained > 0.0) || !(reading < ceiling) {
        return terms;
    }
    let innovation = terms.slope * gained + terms.noise;
    let step = gained / innovation * (reading - terms.expected);
    let kalman = state_variance / (state_variance + noise_variance) * (reading - mean);
    let unclipped = reading > lower.max(floor) + UNCLIPPED_SIGMAS * noise_variance.sqrt();
    if !(unclipped || (step > 0.0 && kalman > 0.0)) {
        return terms;
    }
    if !(step * kalman > 0.0) {
        terms.expected = reading;
    } else if step.abs() > kalman.abs() {
        // Innovation variance at which the step equals the Kalman step.
        terms.noise = gained * (reading - terms.expected) / kalman - terms.slope * gained;
    }
    terms
}

/// Mean and variance of a truncated Gaussian.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TruncatedMoments {
    pub expected: f64,
    pub variance: f64,
}

/// `(h - a, 1 - h * (h - a))` for the standard normal hazard
/// `h = pdf(a) / P(u > a)`: the mean (above `a`) and the variance of a
/// standard normal variable known to exceed `a`.
fn hazard_excess(a: f64) -> (f64, f64) {
    if a > HAZARD_SERIES_SIGMAS {
        // h = a + 1 / (a + 2 / (a + 3 / (a + ...))), evaluated from the tail.
        let mut tail = 0.0;
        for k in (2..=HAZARD_SERIES_TERMS).rev() {
            tail = k as f64 / (a + tail);
        }
        let excess = 1.0 / (a + tail);
        return (excess, excess * (tail - excess));
    }
    let upper = 0.5 * erfc(a * INV_SQRT_2);
    let hazard = INV_SQRT_2PI * (-0.5 * a * a).exp() / upper;
    let excess = hazard - a;
    (excess, 1.0 - hazard * excess)
}

/// Mean and variance of `u` given `u >= lower`, for `u ~ N(mean, variance)`.
/// For a limit from above, negate `mean` and the limit, then the returned mean.
pub fn truncated_gaussian_moments(mean: f64, variance: f64, lower: f64) -> TruncatedMoments {
    if !(variance > 0.0) {
        return TruncatedMoments {
            expected: mean.max(lower),
            variance: 0.0,
        };
    }
    let s = variance.sqrt();
    let a = (lower - mean) / s;
    if a < -EXACT_SIGMAS {
        return TruncatedMoments {
            expected: mean,
            variance,
        };
    }
    let (excess, spread) = hazard_excess(a);
    TruncatedMoments {
        expected: lower + s * excess,
        variance: variance * spread.max(0.0),
    }
}

/// Mean and variance of `u` after a reading that did not arrive.
///
/// The sensor reports only while `u < lower`; its silence says `u >= lower`
/// and nothing else. `u ~ N(mean, variance)` is the prediction. The result is
/// `truncated_gaussian_moments`, the fully censored case of the Tobit model
/// (Allik et al., 2016), with one bound: a limit more than `SURPRISE_SIGMAS`
/// standard deviations above the mean says that the prediction was wrong, not
/// that `u` sits exactly at the limit, so the standard deviation is first
/// widened to `(lower - mean) / SURPRISE_SIGMAS`. The returned variance can
/// then exceed `variance`.
///
/// Returns `(mean, variance)` unchanged when there is nothing to use: the
/// limit is more than `EXACT_SIGMAS` standard deviations below the mean
/// (silence was certain) or the variance is not positive.
pub fn non_detection_moments(mean: f64, variance: f64, lower: f64) -> TruncatedMoments {
    if !(variance > 0.0) {
        return TruncatedMoments {
            expected: mean,
            variance,
        };
    }
    let mut variance = variance;
    if lower - mean > SURPRISE_SIGMAS * variance.sqrt() {
        variance = ((lower - mean) / SURPRISE_SIGMAS).powi(2);
    }
    truncated_gaussian_moments(mean, variance, lower)
}
