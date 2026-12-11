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
//
// non_detection_moments covers the fully censored case, where the sensor
// returned no reading at all: the quantity is known only to lie at or beyond
// a limit. The sequential UKF and SRUKF can use it for a silent fine Sun or
// fine Earth sensor (a negative-information, or non-detection, update).

// Outside this many standard deviations a limit has probability below 1e-16,
// so the clipped and unclipped moments are equal in double precision.
inline constexpr double kCensoredExactSigmas = 8.5;

// The returned noise variance is kept above this fraction of the sensor noise
// variance, so a surely clipped reading does not make the innovation singular.
inline constexpr double kCensoredNoiseFloor = 1e-6;

// A reading more than this many noise standard deviations above the cut-off
// and the floor is taken to be unclipped there.
inline constexpr double kCensoredUnclippedSigmas = 5.0;

// A missing reading that the prediction put more than this many standard
// deviations away is taken as evidence against the prediction.
inline constexpr double kCensoredSurpriseSigmas = 3.0;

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
// With the cut-off in reach the ceiling is taken to be at least five noise
// standard deviations above max(lower, floor); closer than that the moments
// are approximate (expected stays inside the clip interval).
CensoredTerms censored_measurement_terms(double mean, double variance,
                                         double noise_variance, double lower,
                                         double floor, double ceiling);

// censored_measurement_terms for one reading, with the step bounded.
//
// The terms give the best linear update over all readings under a Gaussian
// prediction of u. On its own that update can move the prediction of u
// further than one reading can justify, so two bounds apply:
//
// * u lies in [least, greatest] (-inf/inf for none). The terms are computed
//   with variance capped at that of an even spread over this range,
//   (greatest - least)^2 / 12, so a prediction that is much wider than the
//   range does not make a clipped reading look uninformative;
// * a reading below the ceiling and more than kCensoredUnclippedSigmas noise
//   standard deviations above the cut-off and the floor is u + v. The step of
//   the prediction of u,
//   slope * variance / (slope^2 * variance + noise) * (reading - expected),
//   is then no longer than the unclipped Kalman step
//   variance / (variance + noise_variance) * (reading - mean): the returned
//   noise variance is raised until it is. If the step would point away from
//   the reading, expected is set to the reading and the prediction does not
//   move. An upward step is bounded in the same way for any reading below the
//   ceiling.
//
// Far from every limit the result is exactly {mean, 1.0, noise_variance};
// while no bound is active it is censored_measurement_terms unchanged.
CensoredTerms censored_measurement_update(double reading, double mean,
                                          double variance,
                                          double noise_variance, double lower,
                                          double floor, double ceiling,
                                          double least, double greatest);

struct TruncatedMoments {
  double expected;
  double variance;
};

// Mean and variance of u given u >= lower, for u ~ N(mean, variance). For a
// limit from above, negate mean and the limit, then the returned mean.
TruncatedMoments truncated_gaussian_moments(double mean, double variance,
                                            double lower);

// Mean and variance of u after a reading that did not arrive.
//
// The sensor reports only while u < lower; its silence says u >= lower and
// nothing else. u ~ N(mean, variance) is the prediction. The result is
// truncated_gaussian_moments, the fully censored case of the Tobit model
// (Allik et al., 2016), with one bound: a limit more than
// kCensoredSurpriseSigmas standard deviations above the mean says that the
// prediction was wrong, not that u sits exactly at the limit, so the standard
// deviation is first widened to (lower - mean) / kCensoredSurpriseSigmas. The
// returned variance can then exceed the given one.
//
// Returns {mean, variance} unchanged when there is nothing to use: the limit
// is more than kCensoredExactSigmas standard deviations below the mean
// (silence was certain) or the variance is not positive.
TruncatedMoments non_detection_moments(double mean, double variance,
                                       double lower);

} // namespace omni::hardware::estimator
