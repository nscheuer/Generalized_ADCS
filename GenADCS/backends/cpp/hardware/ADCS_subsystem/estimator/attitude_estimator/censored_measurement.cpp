#include "censored_measurement.hpp"

#include <algorithm>
#include <cmath>

namespace omni::hardware::estimator {
namespace {
constexpr double kInvSqrt2 = 0.7071067811865476;
constexpr double kInvSqrt2Pi = 0.3989422804014327;
// Positive nodes and weights of the 16-point Gauss-Legendre rule on [-1, 1].
constexpr double kGaussNodes[8] = {
    0.09501250983763744, 0.2816035507792589, 0.45801677765722737,
    0.6178762444026438,  0.755404408355003,  0.8656312023878318,
    0.9445750230732326,  0.9894009349916499};
constexpr double kGaussWeights[8] = {
    0.1894506104550685,  0.18260341504492358, 0.16915651939500254,
    0.14959598881657674, 0.12462897125553388, 0.09515851168249279,
    0.062253523938647894, 0.027152459411754096};
// Above this many standard deviations the hazard of the normal distribution
// is taken from its continued fraction, which does not cancel.
constexpr double kHazardSeriesSigmas = 3.0;
constexpr int kHazardSeriesTerms = 80;

struct HazardExcess {
  double excess; // h - a
  double spread; // 1 - h * (h - a)
};

// For the standard normal hazard h = pdf(a) / P(u > a): the mean (above a)
// and the variance of a standard normal variable known to exceed a.
HazardExcess hazard_excess(double a) {
  if (a > kHazardSeriesSigmas) {
    // h = a + 1 / (a + 2 / (a + 3 / (a + ...))), evaluated from the tail.
    double tail = 0.0;
    for (int k = kHazardSeriesTerms; k > 1; --k) {
      tail = k / (a + tail);
    }
    const double excess = 1.0 / (a + tail);
    return {excess, excess * (tail - excess)};
  }
  const double upper = 0.5 * std::erfc(a * kInvSqrt2);
  const double hazard = kInvSqrt2Pi * std::exp(-0.5 * a * a) / upper;
  const double excess = hazard - a;
  return {excess, 1.0 - hazard * excess};
}
} // namespace

CensoredMoments censored_gaussian_moments(double mean, double variance,
                                          double lower, double upper) {
  if (!(variance > 0.0)) {
    if (mean < lower) {
      return {lower, 0.0, 0.0, 1.0, 0.0};
    }
    if (mean > upper) {
      return {upper, 0.0, 0.0, 0.0, 1.0};
    }
    return {mean, 0.0, 1.0, 0.0, 0.0};
  }
  const double s = std::sqrt(variance);
  const double a = (lower - mean) / s;
  const double b = (upper - mean) / s;
  const double p_low = 0.5 * std::erfc(-a * kInvSqrt2);
  const double p_high = 0.5 * std::erfc(b * kInvSqrt2);
  // With both limits above the mean, take the difference of upper tails.
  double p_un = a > 0.0 ? 0.5 * std::erfc(a * kInvSqrt2) - p_high
                        : 0.5 * std::erfc(-b * kInvSqrt2) - p_low;
  p_un = std::min(std::max(p_un, 0.0), 1.0);
  const double pdf_a = kInvSqrt2Pi * std::exp(-0.5 * a * a);
  const double pdf_b = kInvSqrt2Pi * std::exp(-0.5 * b * b);
  const double a_pdf = pdf_a > 0.0 ? a * pdf_a : 0.0;
  const double b_pdf = pdf_b > 0.0 ? b * pdf_b : 0.0;

  double expected = mean * p_un + s * (pdf_a - pdf_b);
  if (p_low > 0.0) {
    expected += lower * p_low;
  }
  if (p_high > 0.0) {
    expected += upper * p_high;
  }

  // Second moment about the expected value, one region at a time.
  const double shift = mean - expected;
  double spread = variance * (p_un + a_pdf - b_pdf) +
                  2.0 * shift * s * (pdf_a - pdf_b) + shift * shift * p_un;
  if (p_low > 0.0) {
    spread += p_low * (lower - expected) * (lower - expected);
  }
  if (p_high > 0.0) {
    spread += p_high * (upper - expected) * (upper - expected);
  }
  return {expected, std::max(spread, 0.0), p_un, p_low, p_high};
}

namespace {
struct Shortfall {
  double probability, first, second;
};

// E[1(t > 0)], E[t] and E[t^2] over u > lower for the shortfall
// t = max(floor - u - v, 0) of the noisy reading below the floor. 16-point
// Gauss-Legendre on four panels over the part of u > lower where both the
// density of u and the shortfall are above rounding.
Shortfall shortfall_moments(double mean, double sigma, double noise_std,
                            double lower, double floor) {
  const double start = std::max(lower, mean - kCensoredExactSigmas * sigma);
  const double stop = std::min(floor + kCensoredExactSigmas * noise_std,
                               mean + kCensoredExactSigmas * sigma);
  Shortfall out{0.0, 0.0, 0.0};
  if (!(stop > start)) {
    return out;
  }
  const double half = 0.125 * (stop - start);
  for (int panel = 0; panel < 4; ++panel) {
    const double centre = start + (2 * panel + 1) * half;
    for (int k = 0; k < 8; ++k) {
      for (double sign : {-1.0, 1.0}) {
        const double u = centre + sign * half * kGaussNodes[k];
        const double z = (u - mean) / sigma;
        const double weight = half * kGaussWeights[k] * kInvSqrt2Pi *
                              std::exp(-0.5 * z * z) / sigma;
        const double t = (u - floor) / noise_std;
        const double tail = 0.5 * std::erfc(t * kInvSqrt2);
        const double pdf_t = kInvSqrt2Pi * std::exp(-0.5 * t * t);
        out.probability += weight * tail;
        out.first += weight * noise_std * (pdf_t - t * tail);
        out.second +=
            weight * noise_std * noise_std * ((1.0 + t * t) * tail - t * pdf_t);
      }
    }
  }
  return out;
}
} // namespace

CensoredTerms censored_measurement_terms(double mean, double variance,
                                         double noise_variance, double lower,
                                         double floor, double ceiling) {
  const double state_variance = std::max(variance, 0.0);
  noise_variance = std::max(noise_variance, 0.0);
  const double total_variance = state_variance + noise_variance;
  const double sigma = std::sqrt(state_variance);
  const double noise_std = std::sqrt(noise_variance);
  if (mean - kCensoredExactSigmas * sigma > lower ||
      lower + kCensoredExactSigmas * noise_std < floor) {
    const double reach = kCensoredExactSigmas * std::sqrt(total_variance);
    if (mean - reach > floor && mean + reach < ceiling) {
      return {mean, 1.0, noise_variance};
    }
    // The cut-off cannot be seen: noise inside a plain clip.
    const CensoredMoments m =
        censored_gaussian_moments(mean, total_variance, floor, ceiling);
    return {m.expected, m.p_unclipped,
            std::max(m.variance - m.p_unclipped * m.p_unclipped * state_variance,
                     kCensoredNoiseFloor * noise_variance)};
  }

  // Below the cut-off the sensor reads the cut-off value plus noise, clipped.
  const CensoredMoments held =
      censored_gaussian_moments(lower, noise_variance, floor, ceiling);
  if (!(sigma > 0.0)) {
    return {held.expected, 0.0,
            std::max(held.variance, kCensoredNoiseFloor * noise_variance)};
  }
  const double a = (lower - mean) / sigma;
  const double p_low = 0.5 * std::erfc(-a * kInvSqrt2);
  const double p_above = 0.5 * std::erfc(a * kInvSqrt2);
  const double pdf_a = kInvSqrt2Pi * std::exp(-0.5 * a * a);
  // First and second moments of y about c, the nearer of the two plateaus.
  const double c = mean < lower ? held.expected : mean;
  double first = p_low * (held.expected - c) + (mean - c) * p_above +
                 sigma * pdf_a;
  double second =
      p_low * (held.variance + (held.expected - c) * (held.expected - c)) +
      ((mean - c) * (mean - c) + total_variance) * p_above +
      sigma * (mean + lower - 2.0 * c) * pdf_a;
  double slope = p_above;
  if (noise_std > 0.0) {
    // Above the cut-off the noisy reading can still fall below the floor.
    const Shortfall t = shortfall_moments(mean, sigma, noise_std, lower, floor);
    first += t.first;
    second += 2.0 * (floor - c) * t.first - t.second;
    slope -= t.probability;
  }
  if (std::isfinite(ceiling)) {
    // ... or rise above the ceiling.
    const double total = std::sqrt(total_variance);
    const double b = (ceiling - mean) / total;
    const double tail = 0.5 * std::erfc(b * kInvSqrt2);
    const double pdf_b = kInvSqrt2Pi * std::exp(-0.5 * b * b);
    const double excess = total * (pdf_b - b * tail);
    first -= excess;
    second -= 2.0 * (ceiling - c) * excess +
              total_variance * ((1.0 + b * b) * tail - b * pdf_b);
    slope -= tail;
  }
  slope = std::min(std::max(slope, 0.0), 1.0);
  const double spread = second - first * first;
  return {std::min(std::max(c + first, floor), ceiling), slope,
          std::max(spread - slope * slope * state_variance,
                   kCensoredNoiseFloor * noise_variance)};
}

CensoredTerms censored_measurement_update(double reading, double mean,
                                          double variance,
                                          double noise_variance, double lower,
                                          double floor, double ceiling,
                                          double least, double greatest) {
  const double state_variance = std::max(variance, 0.0);
  noise_variance = std::max(noise_variance, 0.0);
  const double span = greatest - least;
  CensoredTerms terms = censored_measurement_terms(
      mean, std::min(state_variance, span * span / 12.0), noise_variance,
      lower, floor, ceiling);
  if (terms.slope == 1.0 && terms.expected == mean) {
    return terms;
  }
  const double gained = terms.slope * state_variance;
  if (!(gained > 0.0) || !(reading < ceiling)) {
    return terms;
  }
  const double innovation = terms.slope * gained + terms.noise;
  const double step = gained / innovation * (reading - terms.expected);
  const double kalman =
      state_variance / (state_variance + noise_variance) * (reading - mean);
  const bool unclipped =
      reading > std::max(lower, floor) +
                    kCensoredUnclippedSigmas * std::sqrt(noise_variance);
  if (!(unclipped || (step > 0.0 && kalman > 0.0))) {
    return terms;
  }
  if (!(step * kalman > 0.0)) {
    terms.expected = reading;
  } else if (std::abs(step) > std::abs(kalman)) {
    // Innovation variance at which the step equals the Kalman step.
    terms.noise =
        gained * (reading - terms.expected) / kalman - terms.slope * gained;
  }
  return terms;
}

TruncatedMoments truncated_gaussian_moments(double mean, double variance,
                                            double lower) {
  if (!(variance > 0.0)) {
    return {std::max(mean, lower), 0.0};
  }
  const double s = std::sqrt(variance);
  const double a = (lower - mean) / s;
  if (a < -kCensoredExactSigmas) {
    return {mean, variance};
  }
  const HazardExcess h = hazard_excess(a);
  return {lower + s * h.excess, variance * std::max(h.spread, 0.0)};
}

TruncatedMoments non_detection_moments(double mean, double variance,
                                       double lower) {
  if (!(variance > 0.0)) {
    return {mean, variance};
  }
  if (lower - mean > kCensoredSurpriseSigmas * std::sqrt(variance)) {
    const double widened = (lower - mean) / kCensoredSurpriseSigmas;
    variance = widened * widened;
  }
  return truncated_gaussian_moments(mean, variance, lower);
}

} // namespace omni::hardware::estimator
