#include "coupled_dop853_propagator.hpp"
#include "_dop853_coefficients.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
namespace omni::propagation {
std::tuple<Vector, Vector, double>
dop853_attempt(const Vector &y, const Vector &f, double jd, double h,
               const Runtime &p, double rtol, const Vector &atol) {
  DOP853Workspace w;
  const double error = dop853_attempt(y, f, jd, h, p, rtol, atol, w);
  return {std::move(w.next), std::move(w.k[12]), error};
}
double dop853_attempt(const Vector &y, const Vector &f, double jd, double h,
                      const Runtime &p, double rtol, const Vector &atol,
                      DOP853Workspace &w) {
  auto &[k, trial, next] = w;
  k[0] = f;
  for (int stage = 1; stage < 12; ++stage) {
    trial = y;
    for (int prev = 0; prev < stage; ++prev) {
      if (A[stage][prev] != 0) {
        trial += h * A[stage][prev] * k[prev];
      }
    }
    derivative(trial, jd + C[stage] * h / 86400., p, k[stage]);
  }
  next = y;
  for (int i = 0; i < 12; ++i) {
    if (B[i] != 0) {
      next += h * B[i] * k[i];
    }
  }
  next.segment<4>(0).normalize();
  project(next, p);
  derivative(next, jd + h / 86400., p, k[12]);
  double n5 = 0, n3 = 0;
  for (Eigen::Index j = 0; j < y.size(); ++j) {
    double scale = atol[j] + rtol * std::max(std::abs(y[j]), std::abs(next[j])),
           e5 = 0, e3 = 0;
    for (int i = 0; i < 13; ++i) {
      e5 += E5[i] * k[i][j];
      e3 += E3[i] * k[i][j];
    }
    const double scaled5 = e5 / scale, scaled3 = e3 / scale;
    n5 += scaled5 * scaled5;
    n3 += scaled3 * scaled3;
  }
  double error =
      (n5 == 0 && n3 == 0)
          ? 0
          : std::abs(h) * n5 / std::sqrt((n5 + 0.01 * n3) * y.size());
  return error;
}
// The held-wheel switch in derivative() is a discontinuity, so no step may
// straddle it. A wheel driven outward and within its error scale
// atol + rtol * limit of the limit is set onto the limit, its momentum goes to
// the body rate so J w + sum a h is unchanged, and f is recomputed so the next
// step starts with the wheel held. Otherwise the step is limited to end just
// short of the predicted crossing (infinity if no wheel is near its limit).
double wheel_saturation_step(Vector &y, Vector &f, double jd,
                             const Runtime &p, double rtol,
                             const Vector &atol) {
  const Eigen::Index n_wheels = p.wheel_commands.size();
  bool changed = true;
  while (changed) {
    changed = false;
    for (Eigen::Index i = 0; i < n_wheels; ++i) {
      const double limit = p.wheel_max_momentum[i], rate = f[13 + i];
      const double gap = rate > 0 ? limit - y[13 + i] : limit + y[13 + i];
      if (rate != 0 && gap > 0 && gap <= atol[13 + i] + rtol * limit) {
        const double held = rate > 0 ? limit : -limit;
        const Eigen::Vector3d moved =
            p.wheel_axes.row(i).transpose() * (y[13 + i] - held);
        y.segment<3>(4) += p.inverse_inertia * moved;
        y[13 + i] = held;
        changed = true;
      }
    }
    if (changed) {
      derivative(y, jd, p, f);
    }
  }
  double step = std::numeric_limits<double>::infinity();
  for (Eigen::Index i = 0; i < n_wheels; ++i) {
    const double limit = p.wheel_max_momentum[i], rate = f[13 + i];
    const double gap = rate > 0 ? limit - y[13 + i] : limit + y[13 + i];
    if (rate != 0 && gap > 0) {
      const double band = atol[13 + i] + rtol * limit;
      step = std::min(step, (gap - 0.5 * band) / std::abs(rate));
    }
  }
  return step;
}
} // namespace omni::propagation
