#pragma once

namespace omni::hardware::estimator {

// Moments of a clipped (censored) scalar measurement for Kalman updates.
//
// A sensor that clips its output does not measure the quantity it clips: a
// reading at a limit says only that the quantity is at or beyond that limit.
// These functions replace the predicted reading, its variance and its slope
// by the moments of the clipped reading under a Gaussian prediction, as in
// the Tobit Kalman filter (Allik, Miller, Piovoso and Zurakowski, IEEE Trans.
// Control Systems Technology 24(1), 2016) extended to two limits and to a
// cut-off that acts before the sensor noise.
//
// The limits are arguments, so any saturating scalar channel can use them.
// The attitude filters use them for the coarse Sun sensor only.

// Outside this many standard deviations a limit has probability below 1e-16,
// so the clipped and unclipped moments are equal in double precision.
inline constexpr double kCensoredExactSigmas = 8.5;

// The returned noise variance is kept above this fraction of the sensor noise
// variance, so a surely clipped reading does not make the innovation singular.
inline constexpr double kCensoredNoiseFloor = 1e-6;

struct CensoredMoments {
  double expected;
  double variance;
  double p_unclipped;
  double p_low;
  double p_high;
};

struct CensoredTerms {
  double expected; // predicted reading E[y]
  double slope;    // Cov(u, y) / Var(u), in [0, 1]; scales the Jacobian
  double noise;    // replaces the sensor noise variance
};

// Moments of clip(u, lower, upper) for u ~ N(mean, variance). A limit may be
// infinite.
CensoredMoments censored_gaussian_moments(double mean, double variance,
                                          double lower, double upper);

// Kalman update terms for y = clip(max(u, lower) + v, floor, ceiling) with
// u ~ N(mean, variance) the unclipped prediction (variance from the state
// only) and v ~ N(0, noise_variance) the sensor noise. lower is a cut-off
// applied before the noise (-inf for none); floor and ceiling clip the noisy
// output (-inf/inf for none). The slope is Cov(u, y) / Var(u), the probability
// that the reading follows u. The innovation variance slope^2 * variance +
// noise equals Var[y]; noise is never below kCensoredNoiseFloor *
// noise_variance.
//
// With every limit more than kCensoredExactSigmas standard deviations away
// the result is exactly {mean, 1.0, noise_variance}, the unclipped update.
// With no cut-off in reach these are the moments of the two-limit Tobit model.
// With the cut-off in reach the ceiling is taken to be many noise standard
// deviations above it.
CensoredTerms censored_measurement_terms(double mean, double variance,
                                         double noise_variance, double lower,
                                         double floor, double ceiling);

} // namespace omni::hardware::estimator
