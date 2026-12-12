#include "attitude_determination.hpp"

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace omni::hardware::estimator {

namespace {

constexpr int QUEST_ITERATIONS = 100;
constexpr double DEGENERATE = 1e-12;
constexpr int MAX_PAIRS = 8;
constexpr double SUN_FACING_FRACTION = 0.5;
// Tikhonov floor for the two small linear solves below (Sun-direction fit and
// Wahba covariance), so a rank-deficient stack still yields a deterministic
// minimum-norm answer instead of failing.
constexpr double SOLVE_EPSILON = 1e-10;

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
  // The references must span at least a plane; a common direction leaves the
  // roll about it unobservable.
  double span = 0.0;
  for (Eigen::Index i = 0; i < n; ++i) {
    const Eigen::Vector3d ri = references.row(i).transpose().normalized();
    for (Eigen::Index j = i + 1; j < n; ++j) {
      const Eigen::Vector3d rj = references.row(j).transpose().normalized();
      span = std::max(span, ri.cross(rj).norm());
    }
  }
  if (span < DEGENERATE) {
    throw std::invalid_argument(
        "quest found no attitude; observations are degenerate");
  }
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
                        Eigen::MatrixXd &covariance,
                        const Eigen::VectorXd &readings,
                        const std::vector<Sensor> &sensors,
                        const Eigen::Vector3d &mag_ref,
                        const Eigen::Vector3d &sun_ref,
                        const Eigen::Vector3d &earth_ref,
                        const Eigen::VectorXd &weights) {
  std::array<Eigen::Vector3d, MAX_PAIRS> bodies;
  std::array<Eigen::Vector3d, MAX_PAIRS> refs_out;
  std::array<double, MAX_PAIRS> pair_weights;
  std::array<Eigen::Vector3d, MAX_PAIRS> css_normals;
  std::array<double, MAX_PAIRS> css_cosines;
  int n_css = 0;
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
    if (s.code == 1) {
      if (n >= MAX_PAIRS) {
        continue;
      }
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
      pair_weights[static_cast<std::size_t>(n)] =
          weights[static_cast<Eigen::Index>(n)];
      ++n;
    } else if (s.code == 3) {
      if (n_css >= MAX_PAIRS) {
        continue;
      }
      if (s.offset >= readings.size()) {
        continue;
      }
      const double value = readings[s.offset] - s.bias[0];
      if (!std::isfinite(value)) {
        continue;
      }
      const double sensitivity = s.sensitivity;
      if (sensitivity <= 0.0) {
        continue;
      }
      const Eigen::Vector3d panel =
          rotate_back(s.orientation, s.misalignment, s.normal);
      const double panel_norm = panel.norm();
      if (panel_norm <= 0.0) {
        continue;
      }
      const double cosine = value / (sensitivity * panel_norm);
      if (cosine <= SUN_FACING_FRACTION) {
        continue;
      }
      css_normals[static_cast<std::size_t>(n_css)] = panel / panel_norm;
      css_cosines[static_cast<std::size_t>(n_css)] = std::min(cosine, 1.0);
      ++n_css;
    } else if (s.code == 4 || s.code == 5) {
      if (n >= MAX_PAIRS) {
        continue;
      }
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
      pair_weights[static_cast<std::size_t>(n)] =
          weights[static_cast<Eigen::Index>(n)];
      ++n;
    }
  }
  if (n_css > 0 && n < MAX_PAIRS && sun_ref.squaredNorm() > 0.0) {
    // Fuse all lit coarse Sun panels into one body-frame Sun direction by
    // least squares, so panels away from the boresight no longer masquerade
    // as boresight pointing.
    Eigen::Matrix3d gram = Eigen::Matrix3d::Identity() * SOLVE_EPSILON;
    Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
    for (int i = 0; i < n_css; ++i) {
      const Eigen::Vector3d &panel = css_normals[static_cast<std::size_t>(i)];
      gram += panel * panel.transpose();
      rhs += css_cosines[static_cast<std::size_t>(i)] * panel;
    }
    const Eigen::Vector3d sun_body = gram.lu().solve(rhs);
    const double norm = sun_body.norm();
    if (norm > 0.0) {
      bodies[static_cast<std::size_t>(n)] = sun_body / norm;
      refs_out[static_cast<std::size_t>(n)] = sun_ref;
      pair_weights[static_cast<std::size_t>(n)] =
          weights[static_cast<Eigen::Index>(n)];
      ++n;
    }
  }
  if (n < 2) {
    return;
  }
  if (kind == 9) {
    Eigen::MatrixXd b_mat(n, 3);
    Eigen::MatrixXd r_mat(n, 3);
    Eigen::VectorXd w_vec(n);
    for (int i = 0; i < n; ++i) {
      b_mat.row(i) = bodies[static_cast<std::size_t>(i)].transpose();
      r_mat.row(i) = refs_out[static_cast<std::size_t>(i)].transpose();
      w_vec[i] = pair_weights[static_cast<std::size_t>(i)];
    }
    try {
      const Eigen::Vector4d q_new = quest(b_mat, r_mat, w_vec);
      if (q_new.allFinite()) {
        q = q_new;
      }
    } catch (const std::exception &) {
      return;
    }
  } else {
    // TRIAD: the most precise pair (largest weight, earliest on ties) is the
    // primary; the first remaining pair that spans a frame in both coordinate
    // systems completes it.
    int primary = 0;
    for (int i = 1; i < n; ++i) {
      if (pair_weights[static_cast<std::size_t>(i)] >
          pair_weights[static_cast<std::size_t>(primary)]) {
        primary = i;
      }
    }
    for (int b = 0; b < n; ++b) {
      if (b == primary) {
        continue;
      }
      const Eigen::Vector3d &bp = bodies[static_cast<std::size_t>(primary)];
      const Eigen::Vector3d &bb = bodies[static_cast<std::size_t>(b)];
      const Eigen::Vector3d &rp = refs_out[static_cast<std::size_t>(primary)];
      const Eigen::Vector3d &rb = refs_out[static_cast<std::size_t>(b)];
      if (bp.cross(bb).squaredNorm() < 1e-16 ||
          rp.cross(rb).squaredNorm() < 1e-16) {
        continue;
      }
      try {
        const Eigen::Vector4d q_new = dcm_to_quat(triad(bp, bb, rp, rb));
        if (q_new.allFinite()) {
          q = q_new;
        }
        break;
      } catch (const std::exception &) {
        continue;
      }
    }
  }
  // Weighted least-squares (Wahba) attitude covariance from the collected
  // pairs; the rate block keeps its previous (zero) value.
  Eigen::Matrix3d information = Eigen::Matrix3d::Identity() * SOLVE_EPSILON;
  for (int i = 0; i < n; ++i) {
    const Eigen::Vector3d r_i =
        refs_out[static_cast<std::size_t>(i)].normalized();
    information += pair_weights[static_cast<std::size_t>(i)] *
                   (Eigen::Matrix3d::Identity() - r_i * r_i.transpose());
  }
  const Eigen::Matrix3d p_att = information.inverse();
  if (p_att.allFinite()) {
    covariance.block<3, 3>(0, 0) = p_att;
  }
}

} // namespace omni::hardware::estimator
