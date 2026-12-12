#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_determination.hpp"
#include <Eigen/Geometry>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace omni::hardware::estimator;

namespace {

double quat_error_rad(const Eigen::Vector4d &a, const Eigen::Vector4d &b) {
  const double d = std::min(1.0, std::abs(a.dot(b)));
  return 2.0 * std::acos(d);
}

Eigen::Matrix3d quat_to_dcm(const Eigen::Vector4d &q) {
  return Eigen::Quaterniond(q[0], q[1], q[2], q[3])
      .normalized()
      .toRotationMatrix();
}

} // namespace

int main() {
  // 1. QUEST resolves exact pairs with arbitrary norms and weights.
  {
    const Eigen::Vector4d q_true =
        Eigen::Vector4d(0.7, -0.3, 0.5, 0.4).normalized();
    const Eigen::Matrix3d A_true = quat_to_dcm(q_true);
    Eigen::MatrixXd refs(3, 3);
    refs << 1.0, 2.0, -1.0, -0.5, 1.5, 2.0, 0.2, -1.0, 0.8;
    Eigen::MatrixXd bodies(3, 3);
    for (int i = 0; i < 3; ++i) {
      bodies.row(i) = (A_true * refs.row(i).transpose()).transpose() * (i + 1.5);
    }
    Eigen::VectorXd w(3);
    w << 1.0, 3.0, 0.5;
    const AttitudeQUEST est(w);
    const Eigen::Vector4d q = est.resolve(bodies, refs);
    CHECK(quat_error_rad(q, q_true) < 1e-7);
    CHECK(std::abs(q.norm() - 1.0) < 1e-12);
  }

  // 2. QUEST weight dominance reproduces the dominant pair.
  {
    const Eigen::Vector4d q_a =
        Eigen::Vector4d(0.8, 0.2, -0.4, 0.3).normalized();
    const Eigen::Vector4d q_b =
        Eigen::Vector4d(0.5, -0.6, 0.1, 0.6).normalized();
    const Eigen::Vector3d r1(1.0, 0.0, 0.0);
    const Eigen::Vector3d r2(0.0, 1.0, 0.0);
    const Eigen::Vector3d b1 = quat_to_dcm(q_a) * r1;
    const Eigen::Vector3d b2 = quat_to_dcm(q_b) * r2;
    Eigen::MatrixXd bodies(2, 3), refs(2, 3);
    bodies.row(0) = b1.transpose();
    bodies.row(1) = b2.transpose();
    refs.row(0) = r1.transpose();
    refs.row(1) = r2.transpose();
    Eigen::VectorXd w(2);
    w << 1e6, 1.0;
    const AttitudeQUEST est(w);
    const Eigen::Vector4d q = est.resolve(bodies, refs);
    CHECK((quat_to_dcm(q) * r1 - b1).norm() < 1e-5);
  }

  // 3. TRIAD reproduces consistent pairs exactly and rejects parallel ones.
  {
    const Eigen::Vector4d q_true =
        Eigen::Vector4d(0.6, 0.4, -0.5, 0.45).normalized();
    const Eigen::Matrix3d A_true = quat_to_dcm(q_true);
    const Eigen::Vector3d r1(1.2, -0.4, 0.8);
    const Eigen::Vector3d r2(-0.3, 1.1, 0.5);
    const AttitudeTRIAD est;
    const Eigen::Vector4d q = est.resolve(A_true * r1, A_true * r2, r1, r2);
    CHECK(quat_error_rad(q, q_true) < 1e-7);

    try {
      est.resolve(Eigen::Vector3d(1, 0, 0), Eigen::Vector3d(2, 0, 0),
                  Eigen::Vector3d(0, 1, 0), Eigen::Vector3d(0, 2, 0));
      CHECK(false);
    } catch (const std::invalid_argument &) {
    }
  }

  // 4. QUEST and TRIAD input validation.
  {
    Eigen::VectorXd neg_w(2);
    neg_w << 1.0, -2.0;
    try {
      AttitudeQUEST bad(neg_w);
      CHECK(false);
    } catch (const std::invalid_argument &) {
    }
    const AttitudeQUEST est;
    Eigen::MatrixXd b(2, 3), r(2, 3);
    b << 1, 0, 0, 0, 1, 0;
    r << 0, 0, 1, 1, 0, 0;
    b(0, 0) = std::numeric_limits<double>::quiet_NaN();
    try {
      est.resolve(b, r);
      CHECK(false);
    } catch (const std::invalid_argument &) {
    }
  }

  // 5. QUEST rejects rank-deficient references (roll about the common
  // direction is unobservable).
  {
    const AttitudeQUEST est;
    Eigen::MatrixXd b(2, 3), r(2, 3);
    b << 1, 0, 0, 0, 1, 0;
    r << 1, 0, 0, 3, 0, 0;
    try {
      est.resolve(b, r);
      CHECK(false);
    } catch (const std::invalid_argument &) {
    }
  }

  // 6. step_determination resolves from gyro + mag + coarse sun, and holds when <2 pairs.
  {
    const Eigen::Vector4d q_true =
        Eigen::Vector4d(0.85, -0.25, 0.35, 0.3).normalized();
    const Eigen::Matrix3d A_true = quat_to_dcm(q_true);
    const Eigen::Vector3d mag_ref(0.3, -0.5, 0.8);
    const Eigen::Vector3d sun_ref = (A_true.transpose() * Eigen::Vector3d(0, 0, 1)).normalized();
    const Eigen::Vector3d mag_body = (A_true * mag_ref).normalized();

    Sensor gyro;
    gyro.code = 0;
    gyro.offset = 0;
    Sensor mag;
    mag.code = 1;
    mag.offset = 3;
    Sensor css;
    css.code = 3;
    css.offset = 6;
    css.normal = Eigen::Vector3d(0, 0, 1);
    css.sensitivity = 1.0;

    Eigen::VectorXd readings(7);
    // The Sun lies along the coarse Sun normal, so the reading is the full
    // sensitivity: a shorter reading would mean an unseen Sun component.
    readings << 0.01, -0.02, 0.03, mag_body[0], mag_body[1], mag_body[2], 1.0;

    Eigen::Vector4d q(1, 0, 0, 0);
    Eigen::Vector3d w = Eigen::Vector3d::Zero();
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(6, 6);
    const Eigen::VectorXd weights = Eigen::VectorXd::Ones(8);
    step_determination(9, q, w, covariance, readings, {gyro, mag, css}, mag_ref,
                       sun_ref, Eigen::Vector3d::Zero(), weights);
    CHECK(quat_error_rad(q, q_true) < 1e-7);
    CHECK((w - Eigen::Vector3d(0.01, -0.02, 0.03)).norm() < 1e-12);
    // The Wahba attitude covariance lands in the top-left 3x3 block.
    const Eigen::Matrix3d p_att = covariance.topLeftCorner<3, 3>();
    CHECK(p_att.allFinite());
    CHECK(p_att.isApprox(p_att.transpose(), 1e-12));

    // Eclipse (NaN coarse sun) holds previous q.
    const Eigen::Vector4d q_prev(1, 0, 0, 0);
    q = q_prev;
    readings[6] = std::numeric_limits<double>::quiet_NaN();
    step_determination(9, q, w, covariance, readings, {gyro, mag, css}, mag_ref,
                       sun_ref, Eigen::Vector3d::Zero(), weights);
    CHECK((q - q_prev).norm() < 1e-12);
  }

  // 7. REQUEST: a magnetometer alone resolves the attitude once its inertial
  // field has turned, and the covariance is the Shuster-Oh covariance of
  // every direction so far, turned into the current body frame.
  {
    for (double bad : {0.0, -0.5, 1.5}) {
      bool threw = false;
      try {
        const AttitudeREQUEST invalid(bad);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      CHECK(threw);
    }
    const AttitudeREQUEST request(0.9);
    CHECK(request.rho == 0.9);
    CHECK(!request.weights.has_value());

    const Eigen::Vector3d rate(0.02, -0.01, 0.015);
    const Eigen::Vector3d field_axis =
        Eigen::Vector3d(0.3, 0.9, -0.2).normalized();
    const Eigen::Vector3d field0(2.0e-5, -1.0e-5, 3.0e-5);
    const Eigen::Matrix3d initial =
        quat_to_dcm(Eigen::Vector4d(0.85, -0.25, 0.35, 0.3).normalized());
    Sensor gyro;
    gyro.code = 0;
    gyro.offset = 0;
    Sensor mag;
    mag.code = 1;
    mag.offset = 3;
    const double sigma = 1e-6; // the floor: the sensors are noise-free
    Eigen::Vector4d q(1, 0, 0, 0);
    Eigen::Vector3d w = Eigen::Vector3d::Zero();
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(6, 6);
    Eigen::VectorXd memory = Eigen::VectorXd::Zero(REQUEST_MEMORY_SIZE);
    std::vector<Eigen::Vector3d> fields;
    for (int tick = 0; tick < 20; ++tick) {
      // A(t + dt) = exp(-[w x] dt) A(t), and the field turns in inertial space.
      const Eigen::Matrix3d attitude =
          Eigen::AngleAxisd(-rate.norm() * tick, rate.normalized())
              .toRotationMatrix() *
          initial;
      const Eigen::Vector3d field =
          Eigen::AngleAxisd(4e-3 * tick, field_axis).toRotationMatrix() *
          field0;
      fields.push_back(field.normalized());
      Eigen::VectorXd readings(6);
      readings << rate, attitude * field;
      step_request(q, w, covariance, memory, 1.0, tick == 0 ? 0.0 : 1.0,
                   readings, {gyro, mag}, field, Eigen::Vector3d::Zero(),
                   Eigen::Vector3d::Zero(), Eigen::VectorXd());
      CHECK((w - rate).norm() < 1e-15);
      const Eigen::Matrix3d p_att = covariance.topLeftCorner<3, 3>();
      if (tick == 0) {
        // One direction: no solution, the attitude is held.
        CHECK(p_att.array().isNaN().all());
        CHECK((q - Eigen::Vector4d(1, 0, 0, 0)).norm() == 0.0);
        continue;
      }
      CHECK(p_att.allFinite());
      CHECK((quat_to_dcm(q) * attitude.transpose() -
             Eigen::Matrix3d::Identity())
                .norm() < 1e-7);
      Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
      for (const auto &r : fields) {
        const Eigen::Vector3d b = attitude * r;
        information +=
            (Eigen::Matrix3d::Identity() - b * b.transpose()) / (sigma * sigma);
      }
      const Eigen::Matrix3d expected = information.inverse();
      CHECK((p_att - expected).norm() < 1e-5 * expected.norm());
      // The rate block and the cross terms are not touched.
      CHECK(covariance.bottomRows(3).norm() == 0.0);
      CHECK(covariance.rightCols(3).norm() == 0.0);
    }
    CHECK(memory[1] == 20.0);
  }

  return 0;
}
