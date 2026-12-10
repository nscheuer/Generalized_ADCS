#include "attitude_determination.hpp"

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace omni::hardware::estimator {

namespace {

constexpr int QUEST_ITERATIONS = 30;
constexpr double DEGENERATE = 1e-12;
constexpr int MAX_PAIRS = 8;
constexpr double SUN_FACING_FRACTION = 0.5;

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
  const Eigen::Matrix3d S = B + B.transpose();
  const double sigma = B.trace();
  const double kappa = (S(0, 0) * S(1, 1) - S(0, 1) * S(0, 1)) +
                       (S(0, 0) * S(2, 2) - S(0, 2) * S(0, 2)) +
                       (S(1, 1) * S(2, 2) - S(1, 2) * S(1, 2));
  const double delta = S.determinant();
  const double a = sigma * sigma - kappa;
  const double b = sigma * sigma + z.squaredNorm();
  const double c = delta + z.dot(S * z);
  const double d = z.dot(S * S * z);
  double lam = total;
  for (int iter = 0; iter < QUEST_ITERATIONS; ++iter) {
    const double f = lam * lam * lam * lam - (a + b) * lam * lam - c * lam +
                     (a * b + c * sigma - d);
    const double df = 4.0 * lam * lam * lam - 2.0 * (a + b) * lam - c;
    if (df == 0.0) {
      break;
    }
    const double step = f / df;
    lam -= step;
    if (std::abs(step) <= 1e-14 * std::max(1.0, std::abs(lam))) {
      break;
    }
  }
  const double alpha = lam * lam - sigma * sigma + kappa;
  const double gamma = (lam + sigma) * alpha - delta;
  const Eigen::Vector3d x =
      (alpha * Eigen::Matrix3d::Identity() + (lam - sigma) * S + S * S) * z;
  const double norm = std::hypot(gamma, x.norm());
  if (norm == 0.0) {
    throw std::invalid_argument(
        "quest found no attitude; observations are degenerate");
  }
  const Eigen::Vector3d q_vec = x / norm;
  const double q_s = gamma / norm;
  Eigen::Matrix3d skew_q;
  skew_q << 0.0, -q_vec.z(), q_vec.y(), q_vec.z(), 0.0, -q_vec.x(), -q_vec.y(),
      q_vec.x(), 0.0;
  const Eigen::Matrix3d matrix =
      (q_s * q_s - q_vec.squaredNorm()) * Eigen::Matrix3d::Identity() +
      2.0 * (q_vec * q_vec.transpose()) - 2.0 * q_s * skew_q;
  return dcm_to_quat(matrix);
}

Eigen::Matrix3d triad(const Eigen::Vector3d &b1, const Eigen::Vector3d &b2,
                      const Eigen::Vector3d &r1, const Eigen::Vector3d &r2) {
  const Eigen::Vector3d b1_u = b1.normalized();
  const Eigen::Vector3d r1_u = r1.normalized();
  const Eigen::Vector3d b_cross = b1_u.cross(b2);
  const Eigen::Vector3d r_cross = r1_u.cross(r2);
  const double b_norm = b_cross.norm();
  const double r_norm = r_cross.norm();
  if (b_norm < DEGENERATE || r_norm < DEGENERATE) {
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

void step_determination(int kind, Eigen::Vector4d &q, Eigen::Vector3d &w,
                        const Eigen::VectorXd &readings,
                        const std::vector<Sensor> &sensors,
                        const Eigen::Vector3d &mag_ref,
                        const Eigen::Vector3d &sun_ref,
                        const Eigen::Vector3d &earth_ref) {
  std::array<Eigen::Vector3d, MAX_PAIRS> bodies;
  std::array<Eigen::Vector3d, MAX_PAIRS> refs_out;
  int n = 0;
  for (const auto &s : sensors) {
    if (!s.enabled) {
      continue;
    }
    if (s.code == 0) {
      if (s.offset + 3 <= readings.size()) {
        const Eigen::Vector3d val = readings.segment<3>(s.offset);
        if (val.allFinite()) {
          w = rotate_back(s.orientation, s.misalignment, val - s.bias);
        }
      }
      continue;
    }
    if (n >= MAX_PAIRS) {
      continue;
    }
    if (s.code == 1) {
      if (s.offset + 3 > readings.size()) {
        continue;
      }
      const Eigen::Vector3d val = readings.segment<3>(s.offset) - s.bias;
      if (!val.allFinite()) {
        continue;
      }
      const double norm = val.norm();
      if (norm <= 0.0 || mag_ref.squaredNorm() <= 0.0) {
        continue;
      }
      bodies[static_cast<std::size_t>(n)] =
          rotate_back(s.orientation, s.misalignment, val / norm);
      refs_out[static_cast<std::size_t>(n)] = mag_ref;
      ++n;
    } else if (s.code == 3) {
      if (s.offset >= readings.size()) {
        continue;
      }
      const double val = readings[s.offset] - s.bias[0];
      if (!std::isfinite(val)) {
        continue;
      }
      if (val <= SUN_FACING_FRACTION * s.sensitivity || s.sensitivity <= 0.0) {
        continue;
      }
      if (sun_ref.squaredNorm() <= 0.0) {
        continue;
      }
      bodies[static_cast<std::size_t>(n)] =
          rotate_back(s.orientation, s.misalignment, s.normal);
      refs_out[static_cast<std::size_t>(n)] = sun_ref;
      ++n;
    } else if (s.code == 4 || s.code == 5) {
      if (s.offset + 2 > readings.size()) {
        continue;
      }
      const Eigen::Vector2d val = readings.segment<2>(s.offset);
      if (!val.allFinite()) {
        continue;
      }
      const Eigen::Vector3d sensor_frame(std::tan(val[0] - s.bias[0]),
                                         std::tan(val[1] - s.bias[1]), 1.0);
      if (!sensor_frame.allFinite()) {
        continue;
      }
      const Eigen::Vector3d &ref = (s.code == 4) ? sun_ref : earth_ref;
      if (ref.squaredNorm() <= 0.0) {
        continue;
      }
      bodies[static_cast<std::size_t>(n)] =
          rotate_back(s.orientation, s.misalignment, sensor_frame);
      refs_out[static_cast<std::size_t>(n)] = ref;
      ++n;
    }
  }
  if (n < 2) {
    return;
  }
  if (kind == 9) {
    Eigen::MatrixXd b_mat(n, 3);
    Eigen::MatrixXd r_mat(n, 3);
    for (int i = 0; i < n; ++i) {
      b_mat.row(i) = bodies[static_cast<std::size_t>(i)].transpose();
      r_mat.row(i) = refs_out[static_cast<std::size_t>(i)].transpose();
    }
    try {
      const Eigen::Vector4d q_new =
          quest(b_mat, r_mat, Eigen::VectorXd::Ones(n));
      if (q_new.allFinite()) {
        q = q_new;
      }
    } catch (const std::exception &) {
      return;
    }
    return;
  }
  for (int a = 0; a < n - 1; ++a) {
    for (int b = a + 1; b < n; ++b) {
      const Eigen::Vector3d &ba = bodies[static_cast<std::size_t>(a)];
      const Eigen::Vector3d &bb = bodies[static_cast<std::size_t>(b)];
      const Eigen::Vector3d &ra = refs_out[static_cast<std::size_t>(a)];
      const Eigen::Vector3d &rb = refs_out[static_cast<std::size_t>(b)];
      if (ba.cross(bb).squaredNorm() < 1e-16 ||
          ra.cross(rb).squaredNorm() < 1e-16) {
        continue;
      }
      try {
        const Eigen::Vector4d q_new = dcm_to_quat(triad(ba, bb, ra, rb));
        if (q_new.allFinite()) {
          q = q_new;
        }
        return;
      } catch (const std::exception &) {
        continue;
      }
    }
  }
}

} // namespace omni::hardware::estimator
