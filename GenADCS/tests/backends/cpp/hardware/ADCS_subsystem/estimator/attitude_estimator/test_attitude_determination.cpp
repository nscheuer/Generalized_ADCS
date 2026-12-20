#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_determination.hpp"
#include "hardware/ADCS_subsystem/runtime_codes.hpp"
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

  // 6b. A magnetometer reading with an axis at its limit is not a direction
  // (issue #1038). The raw reading is tested, before the bias is removed.
  {
    const Eigen::Vector4d q_true = Eigen::Vector4d(0.85, -0.25, 0.35, 0.3).normalized();
    const Eigen::Matrix3d A_true = quat_to_dcm(q_true);
    const Eigen::Vector3d mag_ref(0.3, -0.5, 0.8);
    const Eigen::Vector3d sun_ref = (A_true.transpose() * Eigen::Vector3d(0, 0, 1)).normalized();
    const Eigen::Vector3d mag_body = (A_true * mag_ref).normalized();
    const double largest = mag_body.cwiseAbs().maxCoeff();
    const Eigen::VectorXd weights = Eigen::VectorXd::Ones(8);
    Sensor gyro;
    gyro.code = 0;
    gyro.offset = 0;
    Sensor css;
    css.code = 3;
    css.normal = Eigen::Vector3d(0, 0, 1);
    css.sensitivity = 1.0;
    for (int kind : {omni::hardware::EST_QUEST, omni::hardware::EST_TRIAD}) {
      // One magnetometer and the Sun: at its limit only the Sun is left, so
      // there is no fix; just below it, and with no limit, the reading is used.
      for (double limit : {0.0, largest * (1.0 + 1e-9), largest, 0.5 * largest}) {
        Sensor mag;
        mag.code = 1;
        mag.offset = 3;
        mag.saturation = limit;
        css.offset = 6;
        Eigen::VectorXd readings(7);
        readings << 0.01, -0.02, 0.03, mag_body, 1.0;
        if (limit > 0.0) {
          readings.segment<3>(3) = mag_body.cwiseMax(-limit).cwiseMin(limit);
        }
        Eigen::Vector4d q(1, 0, 0, 0);
        Eigen::Vector3d w = Eigen::Vector3d::Zero();
        Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(6, 6);
        step_determination(kind, q, w, covariance, readings, {gyro, mag, css}, mag_ref, sun_ref,
                           Eigen::Vector3d::Zero(), weights);
        const Eigen::Matrix3d p_att = covariance.topLeftCorner<3, 3>();
        if (limit == 0.0 || limit > largest) {
          CHECK(quat_error_rad(q, q_true) < 1e-7);
          CHECK(p_att.allFinite());
        } else {
          CHECK((q - Eigen::Vector4d(1, 0, 0, 0)).norm() == 0.0);
          CHECK(p_att.array().isNaN().all());
        }
      }
      // A second, clipped magnetometer is skipped: the attitude comes from
      // the unlimited one and the Sun alone, so it is exact.
      Sensor mag;
      mag.code = 1;
      mag.offset = 3;
      Sensor clipped = mag;
      clipped.offset = 6;
      clipped.saturation = 0.5 * largest;
      css.offset = 9;
      Eigen::VectorXd readings(10);
      readings << 0.01, -0.02, 0.03, mag_body,
          mag_body.cwiseMax(-clipped.saturation).cwiseMin(clipped.saturation), 1.0;
      Eigen::Vector4d q(1, 0, 0, 0);
      Eigen::Vector3d w = Eigen::Vector3d::Zero();
      Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(6, 6);
      step_determination(kind, q, w, covariance, readings, {gyro, mag, clipped, css}, mag_ref,
                         sun_ref, Eigen::Vector3d::Zero(), weights);
      CHECK(quat_error_rad(q, q_true) < 1e-7);
    }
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

  // 8. REQUEST reviewer regressions: observability from the inertial
  // references, and the process noise of the rate that was actually used.
  // Stationary body, exact magnetometer along an inertial axis, 1 nT on
  // 30 uT, gyro noise 1e-3 rad/s.
  {
    const double b_field = 30e-6, b_std = 1e-9, g_std = 1e-3;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Sensor gyro;
    gyro.code = 0;
    gyro.offset = 0;
    gyro.noise_cholesky = g_std * Eigen::Matrix3d::Identity();
    Sensor mag;
    mag.code = 1;
    mag.offset = 3;
    mag.noise_cholesky = b_std * Eigen::Matrix3d::Identity();
    const Eigen::Vector3d x_field(b_field, 0, 0), y_field(0, b_field, 0);
    const Eigen::Vector3d no_gyro = Eigen::Vector3d::Constant(nan);
    const Eigen::Vector3d no_field = Eigen::Vector3d::Constant(nan);
    const double s2 = (b_std / b_field) * (b_std / b_field);

    struct Tick {
      Eigen::Vector3d gyro, field;
    };
    // The attitude block and quaternion after every tick of a stationary run.
    auto run = [&](const std::vector<Tick> &ticks,
                   std::vector<Eigen::Matrix3d> &blocks,
                   std::vector<Eigen::Vector4d> &quats) {
      Eigen::Vector4d q(1, 0, 0, 0);
      Eigen::Vector3d w = Eigen::Vector3d::Zero();
      Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(6, 6);
      Eigen::VectorXd memory = Eigen::VectorXd::Zero(REQUEST_MEMORY_SIZE);
      blocks.clear();
      quats.clear();
      for (std::size_t i = 0; i < ticks.size(); ++i) {
        Eigen::VectorXd readings(6);
        readings << ticks[i].gyro, ticks[i].field;
        const bool has_field = ticks[i].field.allFinite();
        step_request(q, w, covariance, memory, 1.0, i == 0 ? 0.0 : 1.0,
                     readings, {gyro, mag}, has_field ? ticks[i].field : x_field,
                     Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(),
                     Eigen::VectorXd());
        blocks.push_back(covariance.topLeftCorner<3, 3>());
        quats.push_back(q);
      }
    };
    std::vector<Eigen::Matrix3d> blocks;
    std::vector<Eigen::Vector4d> quats;

    // Regression 1: a fixed reference stays unresolved whatever the gyro says.
    for (double first_z : {0.0, 1e-3}) {
      run({{Eigen::Vector3d(0, 0, first_z), x_field},
           {Eigen::Vector3d::Zero(), x_field},
           {Eigen::Vector3d::Zero(), x_field}},
          blocks, quats);
      for (std::size_t i = 0; i < blocks.size(); ++i) {
        CHECK(blocks[i].array().isNaN().all());
        CHECK((quats[i] - Eigen::Vector4d(1, 0, 0, 0)).norm() == 0.0);
      }
    }

    // Regression 2: x then y references, then a tick without a direction. The
    // interval used the previous tick's valid zero rate and adds its noise,
    // 1e-6 rad^2 per axis, with a valid zero gyro or a missing one on arrival.
    // F_1 = diag(1, 1, 2) / s2, F_0 = diag(0, 1, 1) / s2 (first tick alone);
    // P_1 = F_1^-1 (F_1 + F_0 N F_0) F_1^-1.
    const Eigen::Vector3d f1 = Eigen::Vector3d(1, 1, 2) / s2;
    const Eigen::Vector3d f0 = Eigen::Vector3d(0, 1, 1) / s2;
    Eigen::Matrix3d expected_p1 = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d bare_p1 = Eigen::Matrix3d::Zero();
    for (int i = 0; i < 3; ++i) {
      expected_p1(i, i) = (f1[i] + f0[i] * g_std * g_std * f0[i]) / (f1[i] * f1[i]);
      bare_p1(i, i) = 1.0 / f1[i];
    }
    const Eigen::Matrix3d noise = g_std * g_std * Eigen::Matrix3d::Identity();
    const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
    for (const Eigen::Vector3d &arriving : {zero, no_gyro}) {
      run({{zero, x_field}, {zero, y_field}, {arriving, no_field}}, blocks,
          quats);
      CHECK(blocks[0].array().isNaN().all());
      CHECK(blocks[1].allFinite() && blocks[2].allFinite());
      CHECK((blocks[1] - expected_p1).norm() < 1e-9 * expected_p1.norm());
      CHECK(((blocks[2] - blocks[1]) - noise).norm() < 1e-6 * noise.norm());
    }
    // The same sample turns the first field for two ticks and the second
    // for one. The old error's share is diag(0, 1, 1/2) after the y field.
    run({{zero, x_field}, {no_gyro, y_field}, {no_gyro, no_field}}, blocks,
        quats);
    CHECK((blocks[1] - expected_p1).norm() < 1e-9 * expected_p1.norm());
    const Eigen::Matrix3d correlated =
        Eigen::Vector3d(1, 3, 2).asDiagonal() * (g_std * g_std);
    CHECK((blocks[2] - blocks[1] - correlated).norm() < 1e-9 * noise.norm());

    // Ten independent errors add ten variances, one held for 10 s adds 100.
    for (bool fresh : {false, true}) {
      std::vector<Tick> coast{{zero, x_field}, {zero, y_field}};
      coast.insert(coast.end(), 10, Tick{fresh ? zero : no_gyro, no_field});
      run(coast, blocks, quats);
      const double factor = fresh ? 10.0 : 100.0;
      CHECK((blocks.back() - blocks[1] - factor * noise).norm() <
            1e-9 * noise.norm());
    }

    // No gyro reading ever: no rate noise.
    run({{no_gyro, x_field}, {no_gyro, y_field}, {no_gyro, no_field}}, blocks,
        quats);
    CHECK((blocks[1] - bare_p1).norm() < 1e-9 * bare_p1.norm());
    CHECK((blocks[2] - bare_p1).norm() < 1e-9 * bare_p1.norm());

    // Even a large weight cannot turn one non-aligned field into two.
    {
      Sensor precise = mag;
      precise.sensor_index = 1;
      precise.noise_cholesky = 1e-12 * Eigen::Matrix3d::Identity();
      const Eigen::Vector3d field(2e-5, 1e-5, 2e-5);
      Eigen::Vector4d q(1, 0, 0, 0);
      Eigen::Vector3d w = zero;
      Eigen::MatrixXd p = Eigen::MatrixXd::Zero(6, 6);
      Eigen::VectorXd memory = Eigen::VectorXd::Zero(REQUEST_MEMORY_SIZE);
      for (const auto &ref : {field, field, y_field}) {
        Eigen::VectorXd readings(6);
        readings << zero, ref;
        step_request(q, w, p, memory, 1.0, 1.0, readings, {gyro, precise},
                     ref, zero, zero, Eigen::Vector2d(1.0, 1e6));
        const Eigen::Matrix3d block = p.topLeftCorner<3, 3>();
        CHECK(ref == y_field ? block.allFinite() : block.array().isNaN().all());
      }
    }

    // Positive control: a field turning 4e-3 rad per tick resolves, with the
    // first gyro sample 1 sigma off; the error is within a few sigma of the
    // recorded covariance.
    {
      const Eigen::Vector3d axis = Eigen::Vector3d(0.3, 0.9, -0.2).normalized();
      const Eigen::Matrix3d initial =
          quat_to_dcm(Eigen::Vector4d(0.85, -0.25, 0.35, 0.3).normalized());
      std::vector<Tick> ticks;
      for (int tick = 0; tick < 41; ++tick) {
        const Eigen::Vector3d field =
            Eigen::AngleAxisd(4e-3 * tick, axis).toRotationMatrix() * x_field;
        ticks.push_back({tick == 0 ? Eigen::Vector3d(0, 0, 1e-3) : zero,
                         initial * field});
      }
      // The reference differs from the body field here, so drive it directly.
      Eigen::Vector4d q(1, 0, 0, 0);
      Eigen::Vector3d w = Eigen::Vector3d::Zero();
      Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(6, 6);
      Eigen::VectorXd memory = Eigen::VectorXd::Zero(REQUEST_MEMORY_SIZE);
      for (int tick = 0; tick < 41; ++tick) {
        const Eigen::Vector3d field =
            Eigen::AngleAxisd(4e-3 * tick, axis).toRotationMatrix() * x_field;
        Eigen::VectorXd readings(6);
        readings << ticks[tick].gyro, ticks[tick].field;
        step_request(q, w, covariance, memory, 1.0, tick == 0 ? 0.0 : 1.0,
                     readings, {gyro, mag}, field, Eigen::Vector3d::Zero(),
                     Eigen::Vector3d::Zero(), Eigen::VectorXd());
      }
      const Eigen::Matrix3d p = covariance.topLeftCorner<3, 3>();
      CHECK(p.allFinite());
      const Eigen::Matrix3d t = initial * quat_to_dcm(q).transpose();
      const Eigen::Vector3d e(0.5 * (t(2, 1) - t(1, 2)),
                              0.5 * (t(0, 2) - t(2, 0)),
                              0.5 * (t(1, 0) - t(0, 1)));
      CHECK(e.dot(p.inverse() * e) < 25.0);
      CHECK(e.norm() < 5e-3);
    }
  }

  return 0;
}
