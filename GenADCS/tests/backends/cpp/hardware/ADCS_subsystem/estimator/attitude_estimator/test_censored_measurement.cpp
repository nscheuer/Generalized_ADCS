// Closed-form checks of the censored (clipped) measurement moments.
//
// Expected values are independent of the code under test: textbook closed
// forms for the rectified and the symmetrically clipped Gaussian, the
// positive-quadrant moments of a bivariate normal, and 400-point
// Gauss-Legendre quadrature of the clipped density for the rest.
#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/censored_measurement.hpp"
#include <cmath>
#include <limits>
using namespace omni::hardware::estimator;

namespace {
const double kInf = std::numeric_limits<double>::infinity();
const double kPi = 3.14159265358979323846;

bool close(double value, double expected, double rel, double abs_tol = 0.0) {
  return std::abs(value - expected) <= abs_tol + rel * std::abs(expected);
}

// Change of the prediction of u in a Kalman update with these terms.
double step(const CensoredTerms &t, double variance, double reading) {
  return t.slope * variance / (t.slope * t.slope * variance + t.noise) *
         (reading - t.expected);
}

bool same(const CensoredTerms &a, const CensoredTerms &b) {
  return a.expected == b.expected && a.slope == b.slope && a.noise == b.noise;
}

struct Case {
  double mean, sigma, lower, upper;
  double expected, variance, p_unclipped, p_low, p_high;
};
} // namespace

int main() {
  // Rectified Gaussian, mean 0: E = s / sqrt(2 pi), Var = s^2 (1/2 - 1/(2 pi)).
  for (double s : {1e-3, 1.0, 40.0}) {
    const CensoredMoments m = censored_gaussian_moments(0.0, s * s, 0.0, kInf);
    CHECK(close(m.expected, s / std::sqrt(2.0 * kPi), 1e-14));
    CHECK(close(m.variance, s * s * (0.5 - 0.5 / kPi), 1e-13));
    CHECK(close(m.p_unclipped, 0.5, 1e-15));
    CHECK(close(m.p_low, 0.5, 1e-15));
    CHECK(m.p_high == 0.0);
  }

  const Case cases[] = {
      // Symmetric clip at +/-c, mean 0, x = c / s:
      // Var = s^2 (2 Phi(x) - 1 - 2 x phi(x)) + 2 c^2 (1 - Phi(x)),
      // with Phi and phi at 1 and 2 from tables.
      {0, 2, -2, 2, 0.0, 2.064234203846853, 0.6826894921370859,
       0.15865525393145707, 0.15865525393145707},
      {0, 1, -2, 2, 0.0, 0.9205369256364229, 0.9544997361036416,
       0.022750131948179195, 0.022750131948179195},
      // E[max(u, 0)] = m Phi(m/s) + s phi(m/s) at m = s = 1.
      {1, 1, 0, kInf, 1.0833154705876863, 0.7510878078415915,
       0.8413447460685429, 0.15865525393145707, 0.0},
      // Gauss-Legendre quadrature of the clipped density.
      {0.4, 0.5, 0, 0.9, 0.4184458816535295, 0.11216177189543061,
       0.6294893474851464, 0.2118553985833836, 0.15865525393144578},
      {-3, 1, 0, 2.5, 0.00038215106204086155, 0.0002032716789936705,
       0.0013498790420676265, 0.9986501019683929, 1.8989562465882245e-08},
      {0.7, 0.2, 0.1, 0.9, 0.6834133367458622, 0.0299461991820169,
       0.8399948480369133, 0.001349898031629865, 0.15865525393144572},
      {-12, 1, 0, 2.5, 1.4605201169845766e-34, 2.3857971696211347e-35,
       1.7764821120776284e-33, 1.0, 6.057494764411812e-48},
      {14, 1, 0, 2.5, 2.5, 9.617286211879163e-33, 6.595771446113442e-31,
       7.793536819188466e-45, 1.0},
  };
  for (const Case &c : cases) {
    const CensoredMoments m = censored_gaussian_moments(
        c.mean, c.sigma * c.sigma, c.lower, c.upper);
    CHECK(close(m.expected, c.expected, 1e-9, 1e-15));
    CHECK(close(m.variance, c.variance, 1e-8));
    CHECK(close(m.p_unclipped, c.p_unclipped, 1e-9));
    CHECK(close(m.p_low, c.p_low, 1e-9));
    CHECK(close(m.p_high, c.p_high, 1e-9));
    // Cauchy-Schwarz: Cov(u, clip(u))^2 = (p s^2)^2 <= s^2 Var[clip(u)].
    CHECK(m.variance >=
          m.p_unclipped * m.p_unclipped * c.sigma * c.sigma * (1.0 - 1e-12));
  }

  // No limits: the Gaussian itself. Zero variance: the plain clip.
  const CensoredMoments free = censored_gaussian_moments(0.3, 0.04, -kInf, kInf);
  CHECK(free.expected == 0.3 && free.variance == 0.04);
  CHECK(free.p_unclipped == 1.0 && free.p_low == 0.0 && free.p_high == 0.0);
  CHECK(censored_gaussian_moments(-1.0, 0.0, 0.0, 2.0).expected == 0.0);
  CHECK(censored_gaussian_moments(3.0, 0.0, 0.0, 2.0).expected == 2.0);
  const CensoredMoments point = censored_gaussian_moments(1.0, 0.0, 0.0, 2.0);
  CHECK(point.expected == 1.0 && point.p_unclipped == 1.0);

  // Update terms, y = clip(max(u, lower) + v, floor, ceiling).
  // Far from every limit: exactly the unclipped update.
  const CensoredTerms far =
      censored_measurement_terms(0.5, 1e-4, 6.25e-10, 0.0, 0.0, 2.5);
  CHECK(far.expected == 0.5 && far.slope == 1.0 && far.noise == 6.25e-10);
  CHECK(censored_measurement_terms(0.3, 0.04, 1e-4, -kInf, -kInf, kInf).slope ==
        1.0);
  // 8.5 standard deviations (state plus noise) is the boundary of the exact
  // branch; just inside it the terms differ only by rounding.
  CHECK(censored_measurement_terms(0.0851, 1e-4, 1e-8, 0.0, 0.0, 2.5).slope ==
        1.0);
  const CensoredTerms near =
      censored_measurement_terms(0.0849, 1e-4, 1e-8, 0.0, 0.0, 2.5);
  CHECK(near.slope <= 1.0 && close(near.slope, 1.0, 1e-15));
  CHECK(close(near.expected, 0.0849, 1e-15));
  CHECK(close(near.noise, 1e-8, 1e-6));

  // Mean on the cut-off, floor at the cut-off, no ceiling: y = max(0, w) for
  // u > 0 and max(0, v) for u < 0, with w = u + v. (u, w) is bivariate normal
  // with correlation rho = s / sw, so with the quadrant moments
  //   P(u>0, w>0) = 1/4 + asin(rho) / (2 pi),
  //   E[w; u>0, w>0] = sw (1 + rho) / (2 sqrt(2 pi)),
  //   E[w^2; u>0, w>0] = sw^2 (pi/2 + asin(rho) + rho sqrt(1 - rho^2)) / (2 pi):
  //   E[y] = (r + sw + s) / (2 sqrt(2 pi)),  slope = P(u>0, w>0),
  //   E[y^2] = r^2 / 4 + E[w^2; u>0, w>0].
  // Both a state-dominated and a noise-dominated case.
  const double pairs[][2] = {{0.05, 0.002}, {0.002, 0.05}, {0.01, 0.01}};
  for (const auto &pair : pairs) {
    const double s = pair[0], r = pair[1];
    const double sw = std::sqrt(s * s + r * r), rho = s / sw;
    const double mean_y = (r + sw + s) / (2.0 * std::sqrt(2.0 * kPi));
    const double slope = 0.25 + std::asin(rho) / (2.0 * kPi);
    const double second =
        0.25 * r * r + sw * sw *
                           (0.5 * kPi + std::asin(rho) +
                            rho * std::sqrt(1.0 - rho * rho)) /
                           (2.0 * kPi);
    const CensoredTerms edge =
        censored_measurement_terms(0.0, s * s, r * r, 0.0, 0.0, kInf);
    CHECK(close(edge.expected, mean_y, 1e-10));
    CHECK(close(edge.slope, slope, 1e-10));
    CHECK(close(edge.slope * edge.slope * s * s + edge.noise,
                second - mean_y * mean_y, 1e-9));
  }

  // Deep in the dark: no slope, and the reading is the dark reading max(0, v),
  // with mean r / sqrt(2 pi) and variance r^2 (1/2 - 1/(2 pi)).
  const double s = 0.05, r = 0.002;
  const CensoredTerms dark =
      censored_measurement_terms(-2.0, s * s, r * r, 0.0, 0.0, 2.5);
  CHECK(dark.slope == 0.0);
  CHECK(close(dark.expected, r / std::sqrt(2.0 * kPi), 1e-13));
  CHECK(close(dark.noise, r * r * (0.5 - 0.5 / kPi), 1e-12));

  // No cut-off (Tobit model): y = max(0, w), w ~ N(0, sw^2), a rectified
  // Gaussian with Cov(u, y) = s^2 / 2.
  const double sw = std::sqrt(s * s + r * r);
  const CensoredTerms tobit =
      censored_measurement_terms(0.0, s * s, r * r, -kInf, 0.0, kInf);
  CHECK(close(tobit.expected, sw / std::sqrt(2.0 * kPi), 1e-14));
  CHECK(close(tobit.slope, 0.5, 1e-15));
  CHECK(close(0.25 * s * s + tobit.noise, sw * sw * (0.5 - 0.5 / kPi), 1e-13));

  // Saturated side, cut-off out of reach: the upper clip of w = u + v at
  // b = (c - m) / sw = 0.5: E[min(w, c)] = m - sw (phi(b) - b (1 - Phi(b)))
  // and slope = Phi(b), with phi(0.5) and Phi(0.5) from tables.
  const double phi_half = 0.3520653267642995, cdf_half = 0.6914624612740131;
  const CensoredTerms sat =
      censored_measurement_terms(2.475, 0.0024, 0.0001, 0.0, 0.0, 2.5);
  CHECK(close(sat.expected,
              2.475 - 0.05 * (phi_half - 0.5 * (1.0 - cdf_half)), 1e-13));
  CHECK(close(sat.slope, cdf_half, 1e-13));

  // The update for one reading. Far from every limit: exactly the unclipped
  // update.
  const CensoredTerms plain = censored_measurement_update(
      0.52, 0.5, 1e-4, 6.25e-10, 0.0, 0.0, 2.5, -1.0, 1.0);
  CHECK(plain.expected == 0.5 && plain.slope == 1.0 && plain.noise == 6.25e-10);
  // Unchanged while no bound is active: {reading, mean, variance, noise
  // variance, ceiling}. 0.5 sigma dark with a reading 1 sigma lit; a reading
  // at the floor; a reading two noise sigma above the floor; a reading at the
  // ceiling.
  const double inactive[][5] = {{0.005, -0.0025, 2.5e-5, 6.25e-8, 2.5},
                                {0.0, 0.0025, 2.5e-5, 6.25e-8, 2.5},
                                {0.0005, 0.0025, 2.5e-5, 6.25e-8, 2.5},
                                {0.9, 0.88, 4e-4, 1e-6, 0.9}};
  for (const auto &c : inactive) {
    CHECK(same(censored_measurement_update(c[0], c[1], c[2], c[3], 0.0, 0.0,
                                           c[4], -1.0, 1.0),
               censored_measurement_terms(c[1], c[2], c[3], 0.0, 0.0, c[4])));
  }
  // An unclipped reading is u + v, so the posterior mean of u is the Kalman
  // one. The best linear update alone would pass the reading. Estimate
  // 1 sigma in the dark, then 1 sigma in saturation.
  const double active[][5] = {{0.3, -0.05, 2.5e-3, 2.5e-5, 2.5},
                              {0.8, 0.92, 4e-4, 2.5e-5, 0.9}};
  for (const auto &c : active) {
    const double kalman = c[2] / (c[2] + c[3]) * (c[0] - c[1]);
    const CensoredTerms free_terms =
        censored_measurement_terms(c[1], c[2], c[3], 0.0, 0.0, c[4]);
    CHECK(std::abs(step(free_terms, c[2], c[0])) > 1.5 * std::abs(kalman));
    const CensoredTerms bounded = censored_measurement_update(
        c[0], c[1], c[2], c[3], 0.0, 0.0, c[4], -1.0, 1.0);
    CHECK(close(step(bounded, c[2], c[0]), kalman, 1e-12));
    CHECK(bounded.expected == free_terms.expected &&
          bounded.slope == free_terms.slope && bounded.noise > free_terms.noise);
  }
  // Estimate 1 sigma in saturation, predicted reading (0.896) below the
  // reading (0.899) below the estimate (0.95): the linear update would move
  // the estimate away from the reading, so the step is dropped.
  {
    const CensoredTerms free_terms =
        censored_measurement_terms(0.95, 2.5e-3, 1e-6, 0.0, 0.0, 0.9);
    CHECK(step(free_terms, 2.5e-3, 0.899) > 0.0);
    const CensoredTerms dropped = censored_measurement_update(
        0.899, 0.95, 2.5e-3, 1e-6, 0.0, 0.0, 0.9, -1.0, 1.0);
    CHECK(step(dropped, 2.5e-3, 0.899) == 0.0);
    CHECK(dropped.slope == free_terms.slope &&
          dropped.noise == free_terms.noise);
  }
  // Range of width sqrt(12 * 0.24): the terms are those of variance 0.24
  // whatever the prediction variance. With noise variance 0.01 and no cut-off
  // that is the clipped Gaussian N(0.4, 0.5^2) on [0, 0.9] of the table above.
  const CensoredTerms capped = censored_measurement_update(
      0.0, 0.4, 100.0, 0.01, -kInf, 0.0, 0.9, -0.6, -0.6 + std::sqrt(2.88));
  CHECK(close(capped.expected, 0.4184458816535295, 1e-9));
  CHECK(close(capped.slope, 0.6294893474851464, 1e-9));
  CHECK(close(capped.slope * capped.slope * 0.24 + capped.noise,
              0.11216177189543061, 1e-8));
  const CensoredTerms wide = censored_measurement_update(
      0.0, 0.4, 100.0, 0.01, -kInf, 0.0, 0.9, -kInf, kInf);
  CHECK(same(wide,
             censored_measurement_terms(0.4, 100.0, 0.01, -kInf, 0.0, 0.9)));
  CHECK(wide.slope < 0.05);
  // Ceiling one noise sigma above the cut-off: outside the documented range
  // of the moments, but the predicted reading is still a possible reading.
  const CensoredTerms tight =
      censored_measurement_terms(-0.036, 2.8e-4, 0.084, 0.0, 0.0, 0.0102);
  CHECK(tight.expected >= 0.0 && tight.expected <= 0.0102);
  CHECK(tight.slope >= 0.0 && tight.slope <= 1.0 && tight.noise > 0.0);
  return 0;
}
