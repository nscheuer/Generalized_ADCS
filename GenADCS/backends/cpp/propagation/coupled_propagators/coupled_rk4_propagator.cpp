#include "../../hardware/ADCS_subsystem/state_layout.hpp"

#include "coupled_rk4_propagator.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace omni::propagation {
namespace layout = omni::hardware::layout;
namespace {
// Shorten a crossing step using its integrated momentum change. A varying
// wheel rate can require another trial. Only snap an approaching wheel if
// the remaining gap is roundoff, transferring the difference to the body.
double wheel_fraction(const Vector &start, Vector &trial, const Runtime &p) {
  double fraction = 1.0;
  Eigen::Vector3d correction = Eigen::Vector3d::Zero();
  for (Eigen::Index i = 0; i < p.wheel_commands.size(); ++i) {
    const double limit = p.wheel_max_momentum[i];
    const double before = start[layout::BASE_SIZE + i], after = trial[layout::BASE_SIZE + i];
    if (!std::isfinite(after))
      throw std::invalid_argument("RK4 produced non-finite wheel momentum");
    if (!std::isfinite(limit))
      continue;
    const double tol =
        32.0 * std::numeric_limits<double>::epsilon() * std::max(limit, std::abs(after));
    const double stop = std::copysign(limit, after);
    const double excess = std::abs(after) - limit;
    if (excess > tol && (stop > 0.0 ? before < stop : before > stop)) {
      fraction = std::min(fraction, (stop - before) / (after - before));
    } else if (excess > 0.0 || (excess >= -tol && (stop > 0.0 ? after > before : after < before))) {
      correction += p.wheel_axes.row(i).transpose() * (after - stop);
      trial[layout::BASE_SIZE + i] = stop;
    }
  }
  if (!correction.isZero(0.0))
    trial.segment<3>(layout::RATES) += p.inverse_inertia * correction;
  return fraction;
}
} // namespace

Vector rk4_step(const Vector &y, double jd, double dt, const Runtime &p) {
  Vector out = y;
  RK4Workspace w;
  rk4_step(out, jd, dt, p, w);
  return out;
}
void rk4_step(Vector &y, double jd, double dt, const Runtime &p, RK4Workspace &w,
              const OrbitAt &orbit_at) {
  constexpr double day = 86400.;
  double elapsed = 0.0, h = dt;
  Vector partial;
  const Eigen::Index max_trials = 64 * (1 + p.wheel_commands.size());
  for (Eigen::Index attempt = 0; attempt < max_trials; ++attempt) {
    const Vector &start = elapsed == 0.0 ? y : partial;
    const double remaining = dt - elapsed;
    const double epoch = jd + elapsed / day;
    const double mid_jd = epoch + 0.5 * h / day;
    const double end = h == remaining ? dt : elapsed + h;
    if (!(end > elapsed) || !std::isfinite(end))
      throw std::invalid_argument("RK4 wheel saturation event made no progress");
    derivative(start, epoch, p, w.k1);
    OrbitSample midpoint = OrbitSample::Zero(), endpoint = OrbitSample::Zero();
    if (orbit_at) {
      midpoint = orbit_at(elapsed + 0.5 * h);
      endpoint = orbit_at(end);
    }
    w.trial = start + h * 0.5 * w.k1;
    if (orbit_at)
      w.trial.segment<6>(layout::POSITION) = midpoint;
    derivative(w.trial, mid_jd, p, w.k2, &start);
    w.trial = start + h * 0.5 * w.k2;
    if (orbit_at)
      w.trial.segment<6>(layout::POSITION) = midpoint;
    derivative(w.trial, mid_jd, p, w.k3, &start);
    w.trial = start + h * w.k3;
    if (orbit_at)
      w.trial.segment<6>(layout::POSITION) = endpoint;
    derivative(w.trial, epoch + h / day, p, w.k4, &start);
    w.trial = start + (h / 6.) * (w.k1 + 2 * w.k2 + 2 * w.k3 + w.k4);
    if (orbit_at)
      w.trial.segment<6>(layout::POSITION) = endpoint;

    const double fraction = p.wheel_commands.size() ? wheel_fraction(start, w.trial, p) : 1.0;
    if (fraction < 1.0) {
      const double shorter = h * fraction;
      if (!(shorter > 0.0 && shorter < h && elapsed + shorter > elapsed))
        throw std::invalid_argument("RK4 wheel saturation event made no progress");
      h = shorter;
      continue;
    }
    w.trial.segment<4>(0).normalize();
    if (end == dt) {
      if (orbit_at)
        w.trial.segment<6>(layout::POSITION) = y.segment<6>(layout::POSITION);
      y = w.trial;
      return;
    }
    partial = w.trial;
    elapsed = end;
    h = dt - elapsed;
  }
  throw std::invalid_argument("RK4 wheel saturation events did not converge within one step");
}
} // namespace omni::propagation
