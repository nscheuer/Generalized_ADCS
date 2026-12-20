#include "attitude_determination.hpp"
#include "../../sensor_layout.hpp"

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace omni::hardware::estimator {

namespace {

constexpr int QUEST_ITERATIONS = 100;
// Two directions count as parallel when the sine of the angle between them is
// below this, in either frame: the rotation about a common direction is then
// unobservable, and closer to it the eigenvector solve loses accuracy. The
// sensor noise enters through the covariance (sigma / sin(angle)).
constexpr double PARALLEL_SINE = 1e-3;
// Smallest angular standard deviation of one direction, in rad, so a
// noise-free sensor keeps a finite weight.
constexpr double SIGMA_FLOOR = 1e-6;
// A coarse Sun sensor counts as lit when its reading minus bias exceeds this
// many noise standard deviations (any positive signal when the noise is zero).
constexpr double CSS_LIT_SIGMAS = 3.0;
// Relative ridge on the coarse Sun least squares (minimum-norm Sun component
// along axes no lit normal sees).
constexpr double CSS_RIDGE = 1e-8;
// The fused Sun direction counts only when the lit sensors see at least this
// much of the unit Sun vector (beyond noise).
constexpr double CSS_MIN_SEEN = 0.7071067811865476;
constexpr double HALF_PI = 1.5707963267948966;
// A REQUEST attitude counts as resolved when tr(I^-1) n <= 1 /
// REQUEST_MIN_INFORMATION for both the body information I = F and the
// inertial information I = G: noise alone scatters n measurements of one
// direction enough to give tr(I^-1) n of about 1/2, so the information on the
// weakest axis must be well above what noise produces.
constexpr double REQUEST_MIN_INFORMATION = 25.0;

Eigen::Vector4d dcm_to_quat(const Eigen::Matrix3d &matrix) {
  Eigen::Quaterniond q(matrix);
  q.normalize();
  return {q.w(), q.x(), q.y(), q.z()};
}

Eigen::Vector3d rotate_back(const Eigen::Vector4d &ori,
                            const Eigen::Vector4d &mis,
                            const Eigen::Vector3d &v) {
  const Eigen::Quaterniond qm(mis[0], mis[1], mis[2], mis[3]);
  const Eigen::Quaterniond qo(ori[0], ori[1], ori[2], ori[3]);
  const Eigen::Quaterniond back = (qm * qo).normalized().conjugate();
  return back * v;
}

bool all_finite(const Eigen::Ref<const Eigen::MatrixXd> &m) {
  return m.allFinite();
}

// Inverse of a 3x3 matrix by its adjugate (the expression all backends use).
bool inverse3(const Eigen::Matrix3d &m, Eigen::Matrix3d &inverse) {
  Eigen::Matrix3d adj;
  adj(0, 0) = m(1, 1) * m(2, 2) - m(1, 2) * m(2, 1);
  adj(0, 1) = m(0, 2) * m(2, 1) - m(0, 1) * m(2, 2);
  adj(0, 2) = m(0, 1) * m(1, 2) - m(0, 2) * m(1, 1);
  adj(1, 0) = m(1, 2) * m(2, 0) - m(1, 0) * m(2, 2);
  adj(1, 1) = m(0, 0) * m(2, 2) - m(0, 2) * m(2, 0);
  adj(1, 2) = m(0, 2) * m(1, 0) - m(0, 0) * m(1, 2);
  adj(2, 0) = m(1, 0) * m(2, 1) - m(1, 1) * m(2, 0);
  adj(2, 1) = m(0, 1) * m(2, 0) - m(0, 0) * m(2, 1);
  adj(2, 2) = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
  const double det =
      m(0, 0) * adj(0, 0) + m(0, 1) * adj(1, 0) + m(0, 2) * adj(2, 0);
  if (!std::isfinite(det) || det == 0.0) {
    inverse.setZero();
    return false;
  }
  inverse = adj / det;
  return true;
}

// Sine of the angle between two directions.
double sine(const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
  return std::sqrt(a.cross(b).squaredNorm() /
                   (a.squaredNorm() * b.squaredNorm()));
}

// Whether two pairs fix a frame: non-parallel in both frames.
bool spans(const Eigen::Vector3d &b1, const Eigen::Vector3d &b2,
           const Eigen::Vector3d &r1, const Eigen::Vector3d &r2) {
  return sine(b1, b2) >= PARALLEL_SINE && sine(r1, r2) >= PARALLEL_SINE;
}

// Weight of a sensor by its index in the ADCS sensor list (1.0 when the
// weights do not cover it).
double sensor_weight(const Eigen::VectorXd &weights, const Sensor &s) {
  if (s.sensor_index < 0 || s.sensor_index >= weights.size()) {
    return 1.0;
  }
  return weights[s.sensor_index];
}

// Per-axis angular standard deviation of the direction of ``vector``:
// sqrt(0.5 tr(T C T)) / |v| with T = I - u u^T.
double angular_sigma(const Eigen::Vector3d &vector,
                     const Eigen::Matrix3d &covariance) {
  const double length2 = vector.squaredNorm();
  const Eigen::Vector3d unit = vector / std::sqrt(length2);
  const Eigen::Matrix3d tangent =
      Eigen::Matrix3d::Identity() - unit * unit.transpose();
  const double variance =
      0.5 * (tangent * covariance * tangent).trace() / length2;
  return std::sqrt(std::max(variance, 0.0));
}

struct Observation {
  Eigen::Vector3d body;
  Eigen::Vector3d reference;
  double sigma;
};

struct CssRow {
  Eigen::Vector3d axis;
  double cosine;
  double info;
  double gate;
  bool use;
  double bound;
};

// Ridge least-squares Sun direction over the used rows; see the Python
// ``_css_solve``.
bool css_solve(const std::vector<CssRow> &rows, Eigen::Vector3d &sun_out, Eigen::Vector3d &unit_out,
               double &sigma_out, Eigen::Matrix3d &noise_covariance) {
  Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
  Eigen::Vector3d right = Eigen::Vector3d::Zero();
  double gate = 0.0;
  for (const auto &row : rows) {
    if (!row.use) {
      continue;
    }
    information += row.info * (row.axis * row.axis.transpose());
    right += row.info * row.cosine * row.axis;
    gate = std::max(gate, row.gate);
  }
  const double ridge = CSS_RIDGE * information.trace();
  if (!std::isfinite(ridge) || ridge <= 0.0)
    return false;
  const Eigen::LLT<Eigen::Matrix3d> factor(information + ridge * Eigen::Matrix3d::Identity());
  if (factor.info() != Eigen::Success)
    return false;
  const Eigen::Vector3d sun = factor.solve(right);
  const double length = sun.norm();
  if (!std::isfinite(length) || length <= 0.0)
    return false;
  // Propagate each independent face through the same factorization.
  noise_covariance.setZero();
  for (const auto &row : rows) {
    if (row.use) {
      const Eigen::Vector3d response = factor.solve(std::sqrt(row.info) * row.axis);
      noise_covariance += response * response.transpose();
    }
  }
  const Eigen::Vector3d unit = sun / length;
  const double length_sigma =
      std::sqrt(std::max(unit.dot(noise_covariance * unit), 0.0));
  const double shortfall =
      std::max(0.0, 1.0 - length - CSS_LIT_SIGMAS * length_sigma);
  if (1.0 - shortfall < CSS_MIN_SEEN) {
    // Most of the Sun vector is unseen: no usable direction.
    return false;
  }
  const double unseen = gate * gate + shortfall * (2.0 - shortfall);
  const Eigen::Matrix3d covariance =
      noise_covariance + unseen * factor.solve(ridge * Eigen::Matrix3d::Identity());
  sun_out = sun;
  unit_out = unit;
  sigma_out = std::max(angular_sigma(sun, covariance), SIGMA_FLOOR);
  return true;
}

// A clipped reading only sets a lower bound. Two independent clean axes
// can leave two points on the unit sphere. Accept a unique feasible one,
// propagating noise through the selected branch of the sphere.
bool css_check_bounds(const std::vector<CssRow> &rows, const Eigen::Vector3d &sun,
                      Eigen::Vector3d &unit, double &sigma, const Eigen::Matrix3d &noise) {
  const Eigen::Vector3d *first = nullptr;
  Eigen::Vector3d perpendicular = Eigen::Vector3d::Zero();
  double span = 0.0;
  for (const auto &row : rows) {
    if (!row.use)
      continue;
    if (!first) {
      first = &row.axis;
      continue;
    }
    const Eigen::Vector3d cross = first->cross(row.axis);
    const double length = cross.norm();
    if (length > span) {
      span = length;
      perpendicular = cross / length;
    }
  }
  const auto allowed = [&](const Eigen::Vector3d &candidate, double margin) {
    return std::all_of(rows.begin(), rows.end(), [&](const CssRow &row) {
      return row.bound <= 0.0 || row.axis.dot(candidate) - row.bound >= -margin;
    });
  };
  const bool planar =
      span >= PARALLEL_SINE && std::all_of(rows.begin(), rows.end(), [&](const CssRow &row) {
        return !row.use || std::abs(row.axis.dot(perpendicular)) <= PARALLEL_SINE;
      });
  if (planar) {
    const Eigen::Vector3d in_plane = sun - sun.dot(perpendicular) * perpendicular;
    const double missing2 = 1.0 - in_plane.squaredNorm();
    // Enclose the clean three-sigma ellipse in a disk. At the rim
    // the two signs meet and the sphere derivative is singular.
    const double planar_trace =
        std::max(0.0, noise.trace() - perpendicular.dot(noise * perpendicular));
    const double radius = CSS_LIT_SIGMAS * std::sqrt(planar_trace);
    const double outer = in_plane.norm() + radius;
    if (outer >= 1.0 || missing2 <= CSS_LIT_SIGMAS * CSS_RIDGE)
      return false;
    const double h = std::sqrt(missing2);
    const Eigen::Vector3d offset = h * perpendicular;
    const Eigen::Vector3d plus = in_plane + offset, minus = in_plane - offset;
    // The largest change of height is at the outer edge. The
    // resulting displacement bounds the change along any unit axis.
    const double margin = std::hypot(radius, h - std::sqrt(1.0 - outer * outer));
    if (allowed(plus, 0.0) && !allowed(minus, margin))
      unit = plus;
    else if (allowed(minus, 0.0) && !allowed(plus, margin))
      unit = minus;
    else
      return false;
    // For height h above the clean plane, dh = -p.dp/h.
    const double trace = planar_trace + in_plane.dot(noise * in_plane) / missing2;
    sigma = std::max(SIGMA_FLOOR, std::sqrt(0.5 * std::max(0.0, trace)));
    return true;
  } else if (span < PARALLEL_SINE && sun.squaredNorm() < 1.0 - CSS_LIT_SIGMAS * CSS_RIDGE) {
    return false;
  }
  return allowed(unit, 0.0);
}

// One body-frame Sun direction from all lit coarse Sun sensors; see the
// Python ``coarse_sun_direction`` for the model. Sensors whose normal points
// away from the first solution are dropped and the least squares solved once
// more.
bool coarse_sun_direction(const Eigen::VectorXd &readings,
                          const std::vector<Sensor> &sensors,
                          const Eigen::VectorXd &weights,
                          Eigen::Vector3d &unit_out, double &sigma_out) {
  std::vector<CssRow> rows;
  bool clipped = false;
  for (const auto &s : sensors) {
    if (!s.enabled || s.code != SENSOR_COARSE_SUN_SENSOR) {
      continue;
    }
    if (s.offset >= readings.size()) {
      continue;
    }
    const double value = readings[s.offset];
    if (!std::isfinite(value) || s.sensitivity <= 0.0) {
      continue;
    }
    const Eigen::Vector3d panel =
        rotate_back(s.orientation, s.misalignment, s.normal);
    const double panel_norm = panel.norm();
    if (panel_norm <= 0.0) {
      continue;
    }
    const double signal = value - s.bias[0];
    if (!(signal > CSS_LIT_SIGMAS * s.noise_std)) {
      continue;
    }
    const double scale = s.sensitivity * panel_norm;
    const double sigma = std::max(s.noise_std / scale, SIGMA_FLOOR);
    const bool at_limit = s.saturation > 0.0 && value >= s.saturation;
    const double bound =
        at_limit ? (s.saturation - s.bias[0] - CSS_LIT_SIGMAS * s.noise_std) / scale : 0.0;
    clipped = clipped || at_limit;
    rows.push_back({panel / panel_norm, std::min(signal / scale, 1.0),
                    sensor_weight(weights, s) / (sigma * sigma),
                    CSS_LIT_SIGMAS * s.noise_std / scale, !at_limit, bound});
  }
  if (rows.empty()) {
    return false;
  }
  Eigen::Vector3d sun;
  Eigen::Matrix3d noise;
  if (!css_solve(rows, sun, unit_out, sigma_out, noise)) {
    return false;
  }
  bool dropped = false;
  for (auto &row : rows) {
    if (row.use && row.axis.dot(sun) <= 0.0) {
      row.use = false;
      dropped = true;
    }
  }
  if (dropped && !css_solve(rows, sun, unit_out, sigma_out, noise))
    return false;
  return !clipped || css_check_bounds(rows, sun, unit_out, sigma_out, noise);
}

// Body directions, reference directions and angular sigmas of one tick; see
// the Python ``determination_observations``.
std::vector<Observation>
determination_observations(const Eigen::VectorXd &readings,
                           const std::vector<Sensor> &sensors,
                           const Eigen::Vector3d &mag_ref,
                           const Eigen::Vector3d &sun_ref,
                           const Eigen::Vector3d &earth_ref,
                           const Eigen::VectorXd &weights, bool &has_rate,
                           Eigen::Vector3d &rate) {
  std::vector<Observation> out;
  out.reserve(sensors.size() + 1);
  has_rate = determination_rate(readings, sensors, rate);
  for (const auto &s : sensors) {
    if (!s.enabled) {
      continue;
    }
    if (s.code == SENSOR_MAGNETOMETER) {
      if (s.offset + 3 > readings.size()) {
        continue;
      }
      const auto raw = readings.segment<3>(s.offset);
      // A clipped axis is no longer parallel to the field; like the gyro,
      // test the raw reading before removing the bias.
      if (s.saturation > 0.0 && raw.cwiseAbs().maxCoeff() >= s.saturation) {
        continue;
      }
      const Eigen::Vector3d value = raw - s.bias;
      if (!value.allFinite()) {
        continue;
      }
      const double length = value.norm();
      const double ref_length = mag_ref.norm();
      if (length <= 0.0 || !(ref_length > 0.0)) {
        continue;
      }
      const Eigen::Matrix3d noise =
          s.noise_cholesky * s.noise_cholesky.transpose();
      const double sigma =
          std::max(angular_sigma(value, noise), SIGMA_FLOOR);
      out.push_back({rotate_back(s.orientation, s.misalignment, value / length),
                     mag_ref / ref_length,
                     sigma / std::sqrt(sensor_weight(weights, s))});
    } else if (s.code == SENSOR_FINE_SUN_SENSOR || s.code == SENSOR_FINE_EARTH_SENSOR) {
      if (s.offset + 2 > readings.size()) {
        continue;
      }
      const double a0 = readings[s.offset] - s.bias[0];
      const double a1 = readings[s.offset + 1] - s.bias[1];
      if (!std::isfinite(a0) || !std::isfinite(a1)) {
        continue;
      }
      if (std::abs(a0) >= HALF_PI || std::abs(a1) >= HALF_PI) {
        continue;
      }
      const Eigen::Vector3d &ref = (s.code == SENSOR_FINE_SUN_SENSOR) ? sun_ref : earth_ref;
      const double ref_length = ref.norm();
      if (!(ref_length > 0.0)) {
        continue;
      }
      const Eigen::Vector3d tangents(std::tan(a0), std::tan(a1), 1.0);
      const double length = tangents.norm();
      const Eigen::Vector3d direction = tangents / length;
      // d direction / d angles = (I - d d^T) diag(sec^2 a0, sec^2 a1) / |u|
      Eigen::Matrix<double, 3, 2> slope = Eigen::Matrix<double, 3, 2>::Zero();
      slope(0, 0) = 1.0 / (std::cos(a0) * std::cos(a0));
      slope(1, 1) = 1.0 / (std::cos(a1) * std::cos(a1));
      const Eigen::Matrix<double, 3, 2> jacobian =
          (Eigen::Matrix3d::Identity() - direction * direction.transpose()) *
          slope / length;
      Eigen::Matrix2d noise;
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
          double sum = 0.0;
          for (int k = 0; k < 2; ++k) {
            sum += s.noise_cholesky(i, k) * s.noise_cholesky(j, k);
          }
          noise(i, j) = sum;
        }
      }
      const Eigen::Matrix3d spread = jacobian * noise * jacobian.transpose();
      const double sigma = std::max(
          std::sqrt(std::max(0.5 * spread.trace(), 0.0)), SIGMA_FLOOR);
      out.push_back(
          {rotate_back(s.orientation, s.misalignment, direction),
           ref / ref_length, sigma / std::sqrt(sensor_weight(weights, s))});
    }
  }
  const double sun_length = sun_ref.norm();
  if (sun_length > 0.0) {
    Eigen::Vector3d sun;
    double sigma = 0.0;
    if (coarse_sun_direction(readings, sensors, weights, sun, sigma)) {
      out.push_back({sun, sun_ref / sun_length, sigma});
    }
  }
  return out;
}

// A full-scale component is a bound, even when calibration would bring
// that component below the limit. Use the same gyro for rate and noise.
const Sensor *determination_gyro(const Eigen::VectorXd &readings,
                                 const std::vector<Sensor> &sensors) {
  for (auto it = sensors.rbegin(); it != sensors.rend(); ++it) {
    if (!it->enabled || it->code != SENSOR_GYROSCOPE || it->offset + 3 > readings.size())
      continue;
    const auto raw = readings.segment<3>(it->offset);
    if (it->saturation > 0.0 && raw.cwiseAbs().maxCoeff() >= it->saturation)
      continue;
    if ((raw - it->bias).allFinite())
      return &*it;
  }
  return nullptr;
}

} // namespace

bool determination_rate(const Eigen::VectorXd &readings, const std::vector<Sensor> &sensors,
                        Eigen::Vector3d &rate) {
  const auto *s = determination_gyro(readings, sensors);
  if (!s)
    return false;
  rate = rotate_back(s->orientation, s->misalignment, readings.segment<3>(s->offset) - s->bias);
  return true;
}

namespace {

// Attitude quaternion of the profile matrix B = sum w_i b_i r_i^T, with
// z = sum w_i b_i x r_i its antisymmetric part: the unit eigenvector of the
// largest eigenvalue of Davenport's 4x4 matrix; see quest().
Eigen::Vector4d davenport_quaternion(const Eigen::Matrix3d &B,
                                     const Eigen::Vector3d &z) {
  const Eigen::Matrix3d S = B + B.transpose();
  const double sigma = B.trace();
  // Davenport's 4x4 matrix. The attitude is the unit eigenvector of its
  // largest eigenvalue, computed with the Jacobi eigenvalue algorithm, which
  // stays accurate at 180 degrees from the reference and for extreme weight
  // ratios, where the quartic-Newton root with closed-form eigenvector loses
  // precision.
  Eigen::Matrix4d A = Eigen::Matrix4d::Zero();
  A(0, 0) = sigma;
  A.block<1, 3>(0, 1) = z.transpose();
  A.block<3, 1>(1, 0) = z;
  A.block<3, 3>(1, 1) = S - sigma * Eigen::Matrix3d::Identity();
  Eigen::Matrix4d V = Eigen::Matrix4d::Identity();
  for (int sweep = 0; sweep < QUEST_ITERATIONS; ++sweep) {
    double off = 0.0;
    double scale = 0.0;
    for (int p = 0; p < 4; ++p) {
      for (int q = 0; q < 4; ++q) {
        scale = std::max(scale, std::abs(A(p, q)));
        if (q > p) {
          off = std::max(off, std::abs(A(p, q)));
        }
      }
    }
    if (off <= 1e-15 * std::max(1.0, scale)) {
      break;
    }
    // Largest off-diagonal entry first; the ascending scan makes the choice
    // deterministic under ties.
    int pi = 0;
    int pj = 1;
    double best = std::abs(A(0, 1));
    for (int p = 0; p < 4; ++p) {
      for (int q = p + 1; q < 4; ++q) {
        if (std::abs(A(p, q)) > best) {
          best = std::abs(A(p, q));
          pi = p;
          pj = q;
        }
      }
    }
    double theta;
    if (A(pi, pi) == A(pj, pj)) {
      theta = (A(pi, pj) > 0) ? (3.14159265358979323846 / 4.0)
                              : (-3.14159265358979323846 / 4.0);
    } else {
      theta = 0.5 * std::atan2(2.0 * A(pi, pj), A(pi, pi) - A(pj, pj));
    }
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    const double a_ii = A(pi, pi);
    const double a_jj = A(pj, pj);
    const double a_ij = A(pi, pj);
    const double new_ii = c * c * a_ii + s * s * a_jj + 2.0 * c * s * a_ij;
    const double new_jj = s * s * a_ii + c * c * a_jj - 2.0 * c * s * a_ij;
    for (int k = 0; k < 4; ++k) {
      if (k != pi && k != pj) {
        const double a_ki = A(k, pi);
        const double a_kj = A(k, pj);
        A(pi, k) = A(k, pi) = c * a_ki + s * a_kj;
        A(pj, k) = A(k, pj) = -s * a_ki + c * a_kj;
      }
    }
    A(pi, pi) = new_ii;
    A(pj, pj) = new_jj;
    A(pi, pj) = 0.0;
    A(pj, pi) = 0.0;
    for (int k = 0; k < 4; ++k) {
      const double v_ki = V(k, pi);
      const double v_kj = V(k, pj);
      V(k, pi) = c * v_ki + s * v_kj;
      V(k, pj) = -s * v_ki + c * v_kj;
    }
  }
  int best = 0;
  for (int k = 1; k < 4; ++k) {
    if (A(k, k) > A(best, best)) {
      best = k;
    }
  }
  const Eigen::Vector4d v = V.col(best);
  const double norm = v.norm();
  if (norm == 0.0 || !v.allFinite()) {
    throw std::invalid_argument(
        "quest found no attitude; observations are degenerate");
  }
  // The Davenport eigenvector is Shuster's attitude quaternion in the
  // (scalar, vector) frame that GenADCS's DCM conversion conjugates, so
  // return the conjugate to match ``body = quat_to_dcm(q) @ reference``.
  return Eigen::Vector4d(v[0] / norm, -v[1] / norm, -v[2] / norm,
                         -v[3] / norm);
}

} // namespace

Eigen::Vector4d quest(const Eigen::MatrixXd &bodies,
                      const Eigen::MatrixXd &references,
                      const Eigen::VectorXd &weights) {
  if (bodies.cols() != 3 || references.cols() != 3 ||
      bodies.rows() != references.rows() || bodies.rows() < 2) {
    throw std::invalid_argument(
        "bodies and references must be matching (n, 3) arrays with n >= 2");
  }
  if (weights.size() != bodies.rows()) {
    throw std::invalid_argument(
        "weights must have one entry per direction pair");
  }
  const Eigen::Index n = bodies.rows();
  Eigen::Matrix3d B = Eigen::Matrix3d::Zero();
  Eigen::Vector3d z = Eigen::Vector3d::Zero();
  double total = 0.0;
  for (Eigen::Index i = 0; i < n; ++i) {
    const Eigen::Vector3d bi = bodies.row(i).transpose().normalized();
    const Eigen::Vector3d ri = references.row(i).transpose().normalized();
    const double w = weights[i];
    B += w * (bi * ri.transpose());
    z += w * bi.cross(ri);
    total += w;
  }
  if (total <= 0.0) {
    throw std::invalid_argument("quest weights must sum to a positive value");
  }
  // Some pair must span a frame: not parallel in either frame (see
  // PARALLEL_SINE); a common direction leaves the roll about it unobservable.
  bool any_span = false;
  for (Eigen::Index i = 0; i < n; ++i) {
    for (Eigen::Index j = i + 1; j < n; ++j) {
      if (spans(bodies.row(i).transpose(), bodies.row(j).transpose(),
                references.row(i).transpose(),
                references.row(j).transpose())) {
        any_span = true;
      }
    }
  }
  if (!any_span) {
    throw std::invalid_argument(
        "quest found no attitude; observations are degenerate");
  }
  return davenport_quaternion(B, z);
}

Eigen::Matrix3d triad(const Eigen::Vector3d &b1, const Eigen::Vector3d &b2,
                      const Eigen::Vector3d &r1, const Eigen::Vector3d &r2) {
  const Eigen::Vector3d b1_u = b1.normalized();
  const Eigen::Vector3d r1_u = r1.normalized();
  const Eigen::Vector3d b_cross = b1_u.cross(b2);
  const Eigen::Vector3d r_cross = r1_u.cross(r2);
  const double b_norm = b_cross.norm();
  const double r_norm = r_cross.norm();
  if (b_norm <= 0.0 || r_norm <= 0.0 || sine(b1, b2) < PARALLEL_SINE ||
      sine(r1, r2) < PARALLEL_SINE) {
    throw std::invalid_argument(
        "triad needs two non-parallel directions in each frame");
  }
  const Eigen::Vector3d b_second = b_cross / b_norm;
  const Eigen::Vector3d r_second = r_cross / r_norm;
  Eigen::Matrix3d body_frame;
  body_frame.col(0) = b1_u;
  body_frame.col(1) = b_second;
  body_frame.col(2) = b1_u.cross(b_second);
  Eigen::Matrix3d ref_frame;
  ref_frame.col(0) = r1_u;
  ref_frame.col(1) = r_second;
  ref_frame.col(2) = r1_u.cross(r_second);
  return body_frame * ref_frame.transpose();
}

AttitudeQUEST::AttitudeQUEST(std::optional<Eigen::VectorXd> w,
                             std::set<std::string> rec)
    : AttitudeEstimator(Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
                        Eigen::Vector3d::Zero(), Eigen::MatrixXd::Zero(6, 6),
                        Eigen::Matrix3d::Zero(), std::move(rec)),
      weights(std::move(w)) {
  if (weights.has_value()) {
    if (weights->size() < 2 || !weights->allFinite() ||
        (weights->array() <= 0.0).any()) {
      throw std::invalid_argument(
          "weights must be a finite 1-D array of at least 2 positive values");
    }
  }
}

Eigen::Vector4d
AttitudeQUEST::resolve(const Eigen::MatrixXd &bodies,
                       const Eigen::MatrixXd &references) const {
  if (bodies.cols() != 3 || references.cols() != 3 ||
      bodies.rows() != references.rows() || bodies.rows() < 2) {
    throw std::invalid_argument(
        "bodies and references must be matching (n, 3) arrays with n >= 2");
  }
  if (!all_finite(bodies) || !all_finite(references)) {
    throw std::invalid_argument("directions must be finite");
  }
  for (Eigen::Index i = 0; i < bodies.rows(); ++i) {
    if (bodies.row(i).norm() == 0.0 || references.row(i).norm() == 0.0) {
      throw std::invalid_argument("directions must be nonzero");
    }
  }
  const Eigen::VectorXd w = weights.has_value()
                                ? *weights
                                : Eigen::VectorXd::Ones(bodies.rows());
  if (w.size() != bodies.rows()) {
    throw std::invalid_argument(
        "weights must have one entry per direction pair");
  }
  return quest(bodies, references, w);
}

AttitudeTRIAD::AttitudeTRIAD(std::set<std::string> rec)
    : AttitudeEstimator(Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
                        Eigen::Vector3d::Zero(), Eigen::MatrixXd::Zero(6, 6),
                        Eigen::Matrix3d::Zero(), std::move(rec)) {}

Eigen::Vector4d AttitudeTRIAD::resolve(const Eigen::Vector3d &b1,
                                       const Eigen::Vector3d &b2,
                                       const Eigen::Vector3d &r1,
                                       const Eigen::Vector3d &r2) const {
  for (const auto *v : {&b1, &b2, &r1, &r2}) {
    if (!v->allFinite()) {
      throw std::invalid_argument("TRIAD directions must be finite");
    }
    if (v->squaredNorm() == 0.0) {
      throw std::invalid_argument("TRIAD directions must be nonzero");
    }
  }
  return dcm_to_quat(triad(b1, b2, r1, r2));
}

AttitudeREQUEST::AttitudeREQUEST(double fading,
                                 std::optional<Eigen::VectorXd> w,
                                 std::set<std::string> rec)
    : AttitudeEstimator(Eigen::Vector4d(1.0, 0.0, 0.0, 0.0),
                        Eigen::Vector3d::Zero(), Eigen::MatrixXd::Zero(6, 6),
                        Eigen::Matrix3d::Zero(), std::move(rec)),
      rho(fading), weights(std::move(w)) {
  if (!std::isfinite(rho) || rho <= 0.0 || rho > 1.0) {
    throw std::invalid_argument("rho must be in (0, 1]");
  }
  if (weights.has_value()) {
    if (weights->size() < 2 || !weights->allFinite() ||
        (weights->array() <= 0.0).any()) {
      throw std::invalid_argument(
          "weights must be a finite 1-D array of at least 2 positive values");
    }
  }
}

namespace {

Eigen::Matrix3d wahba_covariance(const std::vector<Eigen::Vector3d> &bodies,
                                 const std::vector<double> &sigmas, bool &ok) {
  Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
  for (std::size_t i = 0; i < bodies.size(); ++i) {
    information += (Eigen::Matrix3d::Identity() -
                    bodies[i] * bodies[i].transpose()) /
                   (sigmas[i] * sigmas[i]);
  }
  Eigen::Matrix3d covariance;
  ok = inverse3(information, covariance);
  return 0.5 * (covariance + covariance.transpose());
}

Eigen::Matrix3d triad_covariance(const Eigen::Vector3d &b1,
                                 const Eigen::Vector3d &b2, double sigma1,
                                 double sigma2) {
  const double s2 = b1.cross(b2).squaredNorm();
  const double c = b1.dot(b2);
  const double v1 = sigma1 * sigma1;
  const double v2 = sigma2 * sigma2;
  const Eigen::Matrix3d covariance =
      v1 * Eigen::Matrix3d::Identity() +
      ((v2 - v1) * (b1 * b1.transpose()) +
       v1 * c * (b1 * b2.transpose() + b2 * b1.transpose())) /
          s2;
  return 0.5 * (covariance + covariance.transpose());
}

} // namespace

void step_determination(int kind, Eigen::Vector4d &q, Eigen::Vector3d &w,
                        Eigen::MatrixXd &covariance,
                        const Eigen::VectorXd &readings,
                        const std::vector<Sensor> &sensors,
                        const Eigen::Vector3d &mag_ref,
                        const Eigen::Vector3d &sun_ref,
                        const Eigen::Vector3d &earth_ref,
                        const Eigen::VectorXd &weights) {
  bool has_rate = false;
  Eigen::Vector3d rate = Eigen::Vector3d::Zero();
  const std::vector<Observation> obs = determination_observations(
      readings, sensors, mag_ref, sun_ref, earth_ref, weights, has_rate, rate);
  if (has_rate) {
    w = rate;
  }
  // No solution leaves a NaN attitude block, so covariance conditions cannot
  // fire on it; the attitude is held.
  covariance.block<3, 3>(0, 0).setConstant(
      std::numeric_limits<double>::quiet_NaN());
  const std::size_t n = obs.size();
  bool any_span = false;
  for (std::size_t a = 0; a + 1 < n; ++a) {
    for (std::size_t b = a + 1; b < n; ++b) {
      if (spans(obs[a].body, obs[b].body, obs[a].reference,
                obs[b].reference)) {
        any_span = true;
      }
    }
  }
  if (!any_span) {
    return;
  }
  Eigen::Vector4d q_new;
  Eigen::Matrix3d p_att;
  if (kind == EST_QUEST) {
    std::vector<Eigen::Vector3d> bodies;
    std::vector<double> sigmas;
    for (const auto &o : obs) {
      bodies.push_back(o.body);
      sigmas.push_back(o.sigma);
    }
    bool ok = false;
    p_att = wahba_covariance(bodies, sigmas, ok);
    if (!ok) {
      return;
    }
    double smallest = obs[0].sigma;
    for (std::size_t k = 1; k < n; ++k) {
      smallest = std::min(smallest, obs[k].sigma);
    }
    Eigen::MatrixXd b_mat(static_cast<Eigen::Index>(n), 3);
    Eigen::MatrixXd r_mat(static_cast<Eigen::Index>(n), 3);
    Eigen::VectorXd w_vec(static_cast<Eigen::Index>(n));
    for (std::size_t k = 0; k < n; ++k) {
      const auto row = static_cast<Eigen::Index>(k);
      b_mat.row(row) = obs[k].body.transpose();
      r_mat.row(row) = obs[k].reference.transpose();
      const double ratio = smallest / obs[k].sigma;
      w_vec[row] = ratio * ratio;
    }
    try {
      q_new = quest(b_mat, r_mat, w_vec);
    } catch (const std::exception &) {
      return;
    }
  } else {
    // TRIAD: the most precise direction is the primary, and the most precise
    // direction that spans a frame with it is the secondary.
    std::size_t first = 0;
    for (std::size_t k = 1; k < n; ++k) {
      if (obs[k].sigma < obs[first].sigma) {
        first = k;
      }
    }
    std::size_t second = n;
    for (std::size_t k = 0; k < n; ++k) {
      if (k == first || !spans(obs[first].body, obs[k].body,
                               obs[first].reference, obs[k].reference)) {
        continue;
      }
      if (second == n || obs[k].sigma < obs[second].sigma) {
        second = k;
      }
    }
    if (second == n) {
      return;
    }
    try {
      q_new = dcm_to_quat(triad(obs[first].body, obs[second].body,
                                obs[first].reference, obs[second].reference));
    } catch (const std::exception &) {
      return;
    }
    p_att = triad_covariance(obs[first].body, obs[second].body,
                             obs[first].sigma, obs[second].sigma);
  }
  if (!q_new.allFinite() || !p_att.allFinite()) {
    return;
  }
  q = q_new;
  covariance.block<3, 3>(0, 0) = p_att;
}

namespace {

// Rotation matrix exp([rotation]x) by Rodrigues' formula.
Eigen::Matrix3d body_turn(const Eigen::Vector3d &rotation) {
  const double angle2 = rotation.squaredNorm();
  Eigen::Matrix3d k = Eigen::Matrix3d::Zero();
  k(0, 1) = -rotation[2];
  k(0, 2) = rotation[1];
  k(1, 0) = rotation[2];
  k(1, 2) = -rotation[0];
  k(2, 0) = -rotation[1];
  k(2, 1) = rotation[0];
  if (angle2 < 1e-16) {
    return Eigen::Matrix3d::Identity() + k + 0.5 * (k * k);
  }
  const double angle = std::sqrt(angle2);
  return Eigen::Matrix3d::Identity() + (std::sin(angle) / angle) * k +
         ((1.0 - std::cos(angle)) / angle2) * (k * k);
}

// Body-frame noise covariance of the gyroscope that sets the rate.
Eigen::Matrix3d gyro_noise(const Eigen::VectorXd &readings,
                           const std::vector<Sensor> &sensors) {
  const auto *s = determination_gyro(readings, sensors);
  if (!s)
    return Eigen::Matrix3d::Zero();
  Eigen::Matrix3d factor;
  for (int k = 0; k < 3; ++k) {
    const Eigen::Vector3d column = s->noise_cholesky.block<3, 1>(0, k);
    factor.col(k) = rotate_back(s->orientation, s->misalignment, column);
  }
  return factor * factor.transpose();
}

// Each direction's projector has trace two. Normalize by the total weight
// so the numerical rank test is independent of the sensor weight scale.
// The reciprocal inverse trace bounds the weakest eigenvalue from below.
bool request_inverse(const Eigen::Matrix3d &info, double weight, double count,
                     Eigen::Matrix3d &inverse) {
  if (!inverse3(info / weight, inverse) || !(inverse.diagonal().minCoeff() > 0.0))
    return false;
  const double scatter = inverse.trace() * count;
  inverse /= weight;
  return scatter * (8.0 * std::numeric_limits<double>::epsilon()) < 1.0 &&
         scatter * REQUEST_MIN_INFORMATION <= weight;
}

} // namespace

void step_request(Eigen::Vector4d &q, Eigen::Vector3d &w,
                  Eigen::MatrixXd &covariance, Eigen::VectorXd &memory,
                  double rho, double dt, const Eigen::VectorXd &readings,
                  const std::vector<Sensor> &sensors,
                  const Eigen::Vector3d &mag_ref,
                  const Eigen::Vector3d &sun_ref,
                  const Eigen::Vector3d &earth_ref,
                  const Eigen::VectorXd &weights) {
  if (memory.size() != REQUEST_MEMORY_SIZE) {
    throw std::invalid_argument("REQUEST memory must hold 56 values");
  }
  bool has_rate = false;
  Eigen::Vector3d rate = Eigen::Vector3d::Zero();
  const std::vector<Observation> obs = determination_observations(
      readings, sensors, mag_ref, sun_ref, earth_ref, weights, has_rate, rate);
  using RowMatrix3 = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
  Eigen::Matrix3d profile = Eigen::Map<const RowMatrix3>(memory.data() + 2);
  Eigen::Matrix3d information = Eigen::Map<const RowMatrix3>(memory.data() + 11);
  Eigen::Matrix3d spread = Eigen::Map<const RowMatrix3>(memory.data() + 20);
  Eigen::Matrix3d inertial = Eigen::Map<const RowMatrix3>(memory.data() + 29);
  Eigen::Matrix3d rate_noise = Eigen::Map<const RowMatrix3>(memory.data() + 38);
  Eigen::Matrix3d cross = Eigen::Map<const RowMatrix3>(memory.data() + 47);
  if (memory[0] > 0.0 && dt > 0.0) {
    // The profile maps inertial to body, so a body rate w turns it by -w * dt.
    const Eigen::Matrix3d turn = body_turn(-w * dt);
    const Eigen::Matrix3d back = turn.transpose();
    profile = turn * profile;
    information = turn * information * back;
    // The weighted error becomes turn * error + gain * gyro_error.
    // The same held sample is correlated with every earlier use of it.
    const Eigen::Matrix3d gain = (information * turn) * dt;
    const Eigen::Matrix3d moved = turn * cross;
    const Eigen::Matrix3d added = gain * rate_noise;
    const Eigen::Matrix3d mixed = moved * gain.transpose();
    spread = turn * spread * back + added * gain.transpose() + mixed +
             mixed.transpose();
    cross = moved + added;
  }
  if (has_rate) {
    w = rate;
    rate_noise = gyro_noise(readings, sensors);
    cross.setZero();
  }
  if (!obs.empty()) {
    double added_weight = 0.0;
    Eigen::Matrix3d added_inertial = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d added_profile = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d added_information = Eigen::Matrix3d::Zero();
    for (const auto &o : obs) {
      const double weight = 1.0 / (o.sigma * o.sigma);
      added_weight += weight;
      added_profile += weight * (o.body * o.reference.transpose());
      added_information +=
          weight * (Eigen::Matrix3d::Identity() - o.body * o.body.transpose());
      added_inertial += weight * (Eigen::Matrix3d::Identity() -
                                  o.reference * o.reference.transpose());
    }
    const double faded = rho * memory[0];
    const double total = faded + added_weight;
    profile = (faded * profile + added_profile) / total;
    information = rho * information + added_information;
    spread = rho * rho * spread + added_information;
    cross *= rho;
    inertial = rho * inertial + added_inertial;
    memory[0] = total;
    memory[1] = rho * memory[1] + static_cast<double>(obs.size());
  }
  information = (0.5 * (information + information.transpose())).eval();
  spread = (0.5 * (spread + spread.transpose())).eval();
  inertial = (0.5 * (inertial + inertial.transpose())).eval();
  Eigen::Map<RowMatrix3>(memory.data() + 29) = inertial;
  Eigen::Map<RowMatrix3>(memory.data() + 38) = rate_noise;
  Eigen::Map<RowMatrix3>(memory.data() + 47) = cross;
  Eigen::Map<RowMatrix3>(memory.data() + 2) = profile;
  Eigen::Map<RowMatrix3>(memory.data() + 11) = information;
  Eigen::Map<RowMatrix3>(memory.data() + 20) = spread;
  covariance.block<3, 3>(0, 0).setConstant(
      std::numeric_limits<double>::quiet_NaN());
  if (!(memory[0] > 0.0)) {
    return;
  }
  // The gyro can turn copies of one direction apart. The inertial
  // information is never turned and must independently pass both tests.
  Eigen::Matrix3d inverse, inertial_inverse;
  if (!request_inverse(information, memory[0], memory[1], inverse) ||
      !request_inverse(inertial, memory[0], memory[1], inertial_inverse)) {
    return;
  }
  Eigen::Matrix3d p_att = inverse * spread * inverse;
  p_att = (0.5 * (p_att + p_att.transpose())).eval();
  const Eigen::Vector3d z(profile(1, 2) - profile(2, 1),
                          profile(2, 0) - profile(0, 2),
                          profile(0, 1) - profile(1, 0));
  Eigen::Vector4d q_new;
  try {
    q_new = davenport_quaternion(profile, z);
  } catch (const std::exception &) {
    return;
  }
  if (!q_new.allFinite() || !p_att.allFinite()) {
    return;
  }
  q = q_new;
  covariance.block<3, 3>(0, 0) = p_att;
}

} // namespace omni::hardware::estimator
