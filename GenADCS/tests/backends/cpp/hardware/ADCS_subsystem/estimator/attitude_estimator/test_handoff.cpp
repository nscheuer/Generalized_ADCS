#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_determination.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/handoff.hpp"
#include <cmath>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omni::hardware::estimator;

namespace {

using Names = std::vector<std::string>;

// Hamilton product, scalar first.
Eigen::Vector4d multiply(const Eigen::Vector4d &a, const Eigen::Vector4d &b) {
  Eigen::Vector4d out;
  out[0] = a[0] * b[0] - a.tail<3>().dot(b.tail<3>());
  out.tail<3>() = a[0] * b.tail<3>() + b[0] * a.tail<3>() +
                  a.tail<3>().cross(b.tail<3>());
  return out;
}

Eigen::Vector4d exp_map(const Eigen::Vector3d &v) {
  const double angle = v.norm();
  if (angle == 0.0) {
    return Eigen::Vector4d(1, 0, 0, 0);
  }
  Eigen::Vector4d q;
  q[0] = std::cos(0.5 * angle);
  q.tail<3>() = std::sin(0.5 * angle) * v / angle;
  return q;
}

Eigen::Vector3d log_map(Eigen::Vector4d q) {
  q.normalize();
  if (q[0] < 0.0) {
    q = -q;
  }
  const double s = q.tail<3>().norm();
  if (s == 0.0) {
    return Eigen::Vector3d::Zero();
  }
  return q.tail<3>() * (2.0 * std::atan2(s, q[0]) / s);
}

Eigen::MatrixXd random_spd(int n, unsigned seed, double scale) {
  std::mt19937 gen(seed);
  std::normal_distribution<double> normal(0.0, 1.0);
  Eigen::MatrixXd a(n, n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      a(i, j) = normal(gen);
  return scale * (a * a.transpose() / n + 0.1 * Eigen::MatrixXd::Identity(n, n));
}

double max_abs(const Eigen::MatrixXd &a) { return a.cwiseAbs().maxCoeff(); }

// d[q, w]/d[dtheta, w] of q = exp(dtheta) (x) q_hat, by central differences.
Eigen::MatrixXd numeric_lift(const Eigen::Vector4d &q_hat) {
  Eigen::MatrixXd lift = Eigen::MatrixXd::Zero(7, 6);
  const double step = 1e-6;
  for (int k = 0; k < 3; ++k) {
    Eigen::Vector3d e = Eigen::Vector3d::Zero();
    e[k] = step;
    lift.block<4, 1>(0, k) =
        (multiply(exp_map(e), q_hat) - multiply(exp_map(-e), q_hat)) / (2 * step);
  }
  lift.block<3, 3>(4, 3).setIdentity();
  return lift;
}

AttitudeEstimate plain_estimate(const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                                const Eigen::MatrixXd &p) {
  AttitudeEstimate e;
  e.quaternion = q;
  e.blocks = {EstimateBlock::from_name("attitude", 3),
              EstimateBlock::from_name("rate", 3)};
  e.mean = Eigen::VectorXd::Zero(6);
  e.mean.tail<3>() = w;
  e.covariance = p;
  return e;
}

template <class F> void expect_invalid(F &&action) {
  bool rejected = false;
  try {
    action();
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
}

// Sample covariance tolerance: 6 standard errors of a Gaussian sample
// covariance entry, sqrt((P_ii P_jj + P_ij^2) / N).
void check_sample_covariance(const Eigen::MatrixXd &sample,
                             const Eigen::MatrixXd &expected, double n) {
  for (Eigen::Index i = 0; i < expected.rows(); ++i) {
    for (Eigen::Index j = 0; j < expected.cols(); ++j) {
      const double se = std::sqrt((expected(i, i) * expected(j, j) +
                                   expected(i, j) * expected(i, j)) / n);
      CHECK(std::abs(sample(i, j) - expected(i, j)) <= 6.0 * se + 1e-15);
    }
  }
}

Sensor sensor(int code, bool estimate_bias) {
  Sensor s;
  s.code = code;
  s.estimate_bias = estimate_bias;
  return s;
}

// Settings an import must carry over unchanged (everything but the state).
void check_base_settings(const AttitudeEstimator &a, const AttitudeEstimator &b) {
  CHECK(a.acceleration_psd == b.acceleration_psd);
  CHECK(a.record == b.record);
}
template <class T> void check_ukf_settings(const T &a, const T &b) {
  check_base_settings(a, b);
  CHECK(a.alpha == b.alpha && a.beta == b.beta && a.kappa == b.kappa);
  CHECK(a.ukf_params == b.ukf_params);
}
template <class T> void check_augmented_settings(const T &a, const T &b) {
  check_base_settings(a, b);
  CHECK(a.sensor_bias_psd_is_scalar == b.sensor_bias_psd_is_scalar);
  CHECK(a.sensor_bias_psd_scalar == b.sensor_bias_psd_scalar);
  CHECK(a.sensor_bias_psd_vec == b.sensor_bias_psd_vec);
  CHECK(a.estimate_inertia == b.estimate_inertia);
  CHECK(a.inertia_psd == b.inertia_psd);
  CHECK(a.estimate_residual_dipole == b.estimate_residual_dipole);
  CHECK(a.residual_dipole_psd == b.residual_dipole_psd);
  CHECK(a.estimate_external_torque == b.estimate_external_torque);
  CHECK(a.external_torque_psd == b.external_torque_psd);
  CHECK(a.inertia.has_value() == b.inertia.has_value());
  CHECK(!a.inertia.has_value() || *a.inertia == *b.inertia);
}

// Run `ticks` steps of a plain filter from two estimators and require
// bit-identical states.
template <class Step>
void check_same_run(State a, State b, Step step, int ticks) {
  for (int k = 0; k < ticks; ++k) {
    a = step(a, k);
    b = step(b, k);
    CHECK((a.quaternion - b.quaternion).norm() == 0.0);
    CHECK((a.rate - b.rate).norm() == 0.0);
    CHECK(max_abs(a.covariance - b.covariance) == 0.0);
  }
}

} // namespace

int main() {
  const Eigen::Vector4d identity(1, 0, 0, 0);
  const Eigen::Matrix3d psd = Eigen::Matrix3d::Identity() * 1e-6;
  const Eigen::Vector4d q_hat =
      multiply(exp_map(Eigen::Vector3d(0.3, -0.7, 1.1)), identity);
  const Eigen::Vector3d w_hat(0.01, -0.02, 0.03);
  const Eigen::MatrixXd p6 = random_spd(6, 7, 1e-4);

  // Block names and sizes.
  CHECK(EstimateBlock::from_name("sensor_bias:4", 2).name() == "sensor_bias:4");
  CHECK(EstimateBlock::from_name("inertia", 6).kind == EstimateBlockKind::Inertia);
  expect_invalid([] { EstimateBlock::from_name("inertia", 3); });
  expect_invalid([] { EstimateBlock::from_name("sensor_bias:x", 3); });
  expect_invalid([] { EstimateBlock::from_name("wheel_momentum", 3); });

  // Validation.
  {
    AttitudeEstimate dup = plain_estimate(identity, w_hat, p6);
    dup.blocks[1] = EstimateBlock::from_name("attitude", 3);
    expect_invalid([&] { dup.validate(); });
    AttitudeEstimate no_rate = plain_estimate(identity, w_hat, p6);
    no_rate.blocks[1] = EstimateBlock::from_name("residual_dipole", 3);
    expect_invalid([&] { no_rate.validate(); });
    AttitudeEstimate negative = plain_estimate(identity, w_hat, p6);
    negative.covariance(0, 0) = -1.0;
    expect_invalid([&] { negative.validate(); });
    AttitudeEstimate attitude_mean = plain_estimate(identity, w_hat, p6);
    attitude_mean.mean[0] = 1e-3;
    expect_invalid([&] { attitude_mean.validate(); });
  }

  // Round trip on every runtime state: export -> import into a different
  // prior -> export is the identity.
  {
    State mekf{q_hat, w_hat, p6};
    const AttitudeEstimate e = export_estimate(mekf, false);
    CHECK((e.names() == Names{"attitude", "rate"}));
    CHECK(max_abs(e.covariance - p6) == 0.0);
    CHECK((e.mean.tail<3>() - w_hat).norm() == 0.0);
    State other{identity, Eigen::Vector3d::Zero(), Eigen::MatrixXd::Identity(6, 6)};
    const EstimateHandoffReport r = import_estimate(other, e, false);
    CHECK((r.copied == Names{"attitude", "rate"}) && r.kept.empty() && r.dropped.empty());
    CHECK((other.quaternion - q_hat).norm() < 1e-15);
    CHECK(max_abs(other.covariance - p6) == 0.0);
  }

  // EKF at q = identity: G = 1/2[0; I], so the quaternion block is P/4,
  // the quaternion-rate cross term is P/2 and the scalar row is zero.
  {
    Eigen::MatrixXd p(6, 6);
    p.setZero();
    p.diagonal() << 4e-4, 8e-4, 1.2e-3, 1e-6, 2e-6, 3e-6;
    p(0, 3) = p(3, 0) = 2e-6;
    State ekf{identity, Eigen::Vector3d::Zero(), Eigen::MatrixXd::Identity(7, 7)};
    import_estimate(ekf, plain_estimate(identity, w_hat, p), true);
    Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(7, 7);
    expected(1, 1) = 1e-4;
    expected(2, 2) = 2e-4;
    expected(3, 3) = 3e-4;
    expected(4, 4) = 1e-6;
    expected(5, 5) = 2e-6;
    expected(6, 6) = 3e-6;
    expected(1, 4) = expected(4, 1) = 1e-6;
    CHECK(max_abs(ekf.covariance - expected) < 1e-20);
    CHECK(max_abs(export_estimate(ekf, true).covariance - p) < 1e-19);
  }

  // EKF mapping against Monte Carlo. Import: sample [dtheta, domega] from
  // the 6x6 covariance, form q = Exp(dtheta) q_hat and compare the sample
  // covariance of [q, w] with the imported 7x7. Export: sample [dq, domega]
  // from the 7x7, normalize, and compare the rotation-vector errors with the
  // exported 6x6.
  {
    const int samples = 200000;
    Eigen::MatrixXd p_small = random_spd(6, 11, 1e-6);
    State ekf{identity, Eigen::Vector3d::Zero(), Eigen::MatrixXd::Identity(7, 7)};
    import_estimate(ekf, plain_estimate(q_hat, w_hat, p_small), true);
    std::mt19937 gen(42);
    std::normal_distribution<double> normal(0.0, 1.0);
    const Eigen::MatrixXd l6 = p_small.llt().matrixL();
    Eigen::MatrixXd sum7 = Eigen::MatrixXd::Zero(7, 7);
    for (int k = 0; k < samples; ++k) {
      Eigen::VectorXd z(6);
      for (int i = 0; i < 6; ++i) z[i] = normal(gen);
      const Eigen::VectorXd d = l6 * z;
      Eigen::VectorXd x(7);
      x.head<4>() = multiply(exp_map(d.head<3>()), q_hat) - q_hat;
      x.tail<3>() = d.tail<3>();
      sum7 += x * x.transpose();
    }
    check_sample_covariance(sum7 / samples, ekf.covariance, samples);

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(ekf.covariance);
    const Eigen::MatrixXd root =
        eig.eigenvectors() *
        eig.eigenvalues().cwiseMax(0.0).cwiseSqrt().asDiagonal();
    Eigen::MatrixXd sum6 = Eigen::MatrixXd::Zero(6, 6);
    for (int k = 0; k < samples; ++k) {
      Eigen::VectorXd z(7);
      for (int i = 0; i < 7; ++i) z[i] = normal(gen);
      const Eigen::VectorXd d = root * z;
      const Eigen::Vector4d q = (ekf.quaternion + d.head<4>()).normalized();
      Eigen::VectorXd e(6);
      e.head<3>() = log_map(multiply(q, Eigen::Vector4d(ekf.quaternion[0],
                                                       -ekf.quaternion[1],
                                                       -ekf.quaternion[2],
                                                       -ekf.quaternion[3])));
      e.tail<3>() = d.tail<3>();
      sum6 += e * e.transpose();
    }
    const AttitudeEstimate exported = export_estimate(ekf, true);
    check_sample_covariance(sum6 / samples, exported.covariance, samples);
    CHECK(max_abs(exported.covariance - p_small) < 1e-20);
  }

  // A raw EKF prior with a radial quaternion component loses it on export
  // (J q = 0); the tangent part survives.
  {
    State ekf{q_hat, w_hat, Eigen::MatrixXd::Identity(7, 7) * 1e-3};
    const AttitudeEstimate e = export_estimate(ekf, true);
    State back{identity, Eigen::Vector3d::Zero(), Eigen::MatrixXd::Identity(7, 7)};
    import_estimate(back, e, true);
    Eigen::MatrixXd projector = Eigen::MatrixXd::Identity(7, 7);
    projector.topLeftCorner<4, 4>() -= q_hat * q_hat.transpose();
    CHECK(max_abs(back.covariance - projector * ekf.covariance * projector) < 1e-18);
  }

  // Hand-built case. Source blocks [rate, attitude, inertia,
  // residual_dipole]; target estimates dipole and torque. Copied: attitude,
  // rate, dipole with their cross terms; kept: torque prior with zero cross
  // terms; dropped: inertia.
  {
    AttitudeEstimate source;
    source.quaternion = q_hat;
    source.blocks = {EstimateBlock::from_name("rate", 3),
                     EstimateBlock::from_name("attitude", 3),
                     EstimateBlock::from_name("inertia", 6),
                     EstimateBlock::from_name("residual_dipole", 3)};
    source.mean = Eigen::VectorXd::Zero(15);
    source.mean.head<3>() << 0.1, -0.2, 0.3;
    source.mean.segment<6>(6) << 0.1, 0.2, 0.3, 0.0, 0.0, 0.0;
    source.mean.tail<3>() << 0.01, 0.02, 0.03;
    source.covariance = Eigen::MatrixXd::Zero(15, 15);
    source.covariance.diagonal() << 4e-6, 4e-6, 4e-6, 1e-4, 1e-4, 1e-4, 1e-3,
        1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2;
    source.covariance(0, 3) = source.covariance(3, 0) = 1e-6;
    source.covariance(3, 12) = source.covariance(12, 3) = 2e-4;
    source.covariance(6, 12) = source.covariance(12, 6) = 1e-4;

    const AugmentedAttitudeMEKF target(
        identity, Eigen::Vector3d::Zero(), Eigen::MatrixXd::Identity(12, 12) * 0.5,
        psd, true, 0.0, Eigen::VectorXd(), std::nullopt, false, std::nullopt,
        Eigen::Matrix<double, 6, 1>::Zero(), true, Eigen::Vector3d(9, 9, 9),
        Eigen::Vector3d::Zero(), true, Eigen::Vector3d(1e-5, 2e-5, 3e-5));
    const auto [result, report] = import_estimate(target, source);
    CHECK((report.copied == Names{"attitude", "rate", "residual_dipole"}));
    CHECK((report.kept == Names{"external_torque"}));
    CHECK((report.dropped == Names{"inertia"}));
    CHECK((result.quaternion - q_hat).norm() < 1e-15);
    CHECK((result.rate - Eigen::Vector3d(0.1, -0.2, 0.3)).norm() == 0.0);
    CHECK((result.initial_residual_dipole - Eigen::Vector3d(0.01, 0.02, 0.03)).norm() == 0.0);
    CHECK((result.initial_external_torque - Eigen::Vector3d(1e-5, 2e-5, 3e-5)).norm() == 0.0);
    Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(12, 12);
    expected.diagonal() << 1e-4, 1e-4, 1e-4, 4e-6, 4e-6, 4e-6, 1e-2, 1e-2, 1e-2,
        0.5, 0.5, 0.5;
    expected(0, 3) = expected(3, 0) = 1e-6;
    expected(0, 6) = expected(6, 0) = 2e-4;
    CHECK(max_abs(result.covariance - expected) == 0.0);
  }

  // Augmented filters: round trip, augmented -> plain drop, plain ->
  // augmented keep, and equality with a directly constructed filter.
  {
    const std::vector<Sensor> sensors{sensor(0, true), sensor(2, false),
                                      sensor(4, true)};
    const Eigen::MatrixXd p_aug = random_spd(6 + 3 + 2 + 6 + 3 + 3, 3, 1e-3);
    Eigen::VectorXd bias0(5);
    bias0 << 1e-3, -2e-3, 3e-3, 4e-3, -5e-3;
    const Eigen::Matrix<double, 6, 1> j0 =
        (Eigen::Matrix<double, 6, 1>() << 0.2, 0.3, 0.4, 0.01, 0.0, -0.01).finished();
    auto make_ukf = [&](const Eigen::Vector4d &q, const Eigen::Vector3d &w,
                        const Eigen::MatrixXd &p, const Eigen::VectorXd &bias,
                        const Eigen::Matrix<double, 6, 1> &j,
                        const Eigen::Vector3d &d, const Eigen::Vector3d &t) {
      return AugmentedAttitudeUKF(q, w, p, psd, true, 1e-9, Eigen::VectorXd(),
                                  bias, true, j,
                                  Eigen::Matrix<double, 6, 1>::Constant(1e-8),
                                  true, d, Eigen::Vector3d::Constant(1e-7), true,
                                  t, Eigen::Vector3d::Constant(1e-12),
                                  std::nullopt, 0.5, 2.0, 0.0);
    };
    const AugmentedAttitudeUKF ukf =
        make_ukf(q_hat, w_hat, p_aug, bias0, j0, Eigen::Vector3d(0.01, 0.02, 0.03),
                 Eigen::Vector3d(1e-6, 2e-6, 3e-6));
    const AttitudeEstimate e = export_estimate(ukf, sensors);
    CHECK((e.names() == Names{"attitude", "rate", "sensor_bias:0", "sensor_bias:2",
                              "inertia", "residual_dipole", "external_torque"}));
    CHECK(max_abs(e.covariance - p_aug) == 0.0);

    const AugmentedAttitudeSRUKF blank(
        identity, Eigen::Vector3d::Zero(), Eigen::MatrixXd::Identity(23, 23),
        psd, true, 0.0, Eigen::VectorXd(), std::nullopt, true,
        Eigen::Matrix<double, 6, 1>::Ones(), Eigen::Matrix<double, 6, 1>::Zero(),
        true, std::nullopt, Eigen::Vector3d::Zero(), true, std::nullopt);
    const auto [srukf, r1] = import_estimate(blank, e, sensors);
    CHECK(r1.kept.empty() && r1.dropped.empty());
    CHECK(max_abs(export_estimate(srukf, sensors).covariance - p_aug) == 0.0);
    CHECK((export_estimate(srukf, sensors).mean - e.mean).norm() == 0.0);

    const auto [mekf, r2] = import_estimate(AttitudeMEKF(identity, Eigen::Vector3d::Zero(),
                                                         Eigen::MatrixXd::Identity(6, 6), psd),
                                            e);
    CHECK((r2.dropped == Names{"sensor_bias:0", "sensor_bias:2", "inertia",
                               "residual_dipole", "external_torque"}));
    CHECK(max_abs(mekf.covariance - p_aug.topLeftCorner(6, 6)) == 0.0);

    const auto [ukf2, r3] = import_estimate(ukf, export_estimate(mekf), sensors);
    CHECK((r3.kept == Names{"sensor_bias:0", "sensor_bias:2", "inertia",
                            "residual_dipole", "external_torque"}));
    CHECK(max_abs(ukf2.covariance.topRightCorner(6, 17)) == 0.0);
    CHECK(max_abs(ukf2.covariance.bottomRightCorner(17, 17) -
                  p_aug.bottomRightCorner(17, 17)) == 0.0);
    Eigen::MatrixXd p_direct = p_aug;
    p_direct.topRightCorner(6, 17).setZero();
    p_direct.bottomLeftCorner(17, 6).setZero();
    const AugmentedAttitudeUKF direct =
        make_ukf(q_hat, w_hat, p_direct, bias0, j0, Eigen::Vector3d(0.01, 0.02, 0.03),
                 Eigen::Vector3d(1e-6, 2e-6, 3e-6));
    const AugmentedConfig c_import = ukf2.build_augmented_config(sensors);
    const AugmentedConfig c_direct = direct.build_augmented_config(sensors);
    CHECK((ukf2.quaternion - direct.quaternion).norm() == 0.0);
    CHECK((ukf2.rate - direct.rate).norm() == 0.0);
    CHECK(max_abs(ukf2.covariance - direct.covariance) == 0.0);
    CHECK((c_import.aug_state - c_direct.aug_state).norm() == 0.0);
    CHECK((c_import.aug_psd - c_direct.aug_psd).norm() == 0.0);
    CHECK(ukf2.alpha == 0.5);
    check_augmented_settings(ukf2, ukf);
    CHECK(ukf2.alpha == ukf.alpha && ukf2.beta == ukf.beta && ukf2.kappa == ukf.kappa);
    check_augmented_settings(srukf, blank);

    // Five augmented UKF ticks (gyro, star tracker, a fine Sun sensor with no
    // reading) from the imported and the directly constructed filter.
    {
      std::vector<Sensor> tick_sensors = sensors;
      tick_sensors[0].noise_cholesky = Eigen::Matrix3d::Identity() * 1e-3;
      tick_sensors[1].noise_cholesky = Eigen::Matrix3d::Identity() * 1e-3;
      tick_sensors[1].offset = 3;
      tick_sensors[2].offset = 7;
      AugmentedState a{ukf2.quaternion, ukf2.rate, c_import.aug_state, ukf2.covariance};
      AugmentedState b{direct.quaternion, direct.rate, c_direct.aug_state,
                       direct.covariance};
      for (int k = 0; k < 5; ++k) {
        Eigen::VectorXd readings(9);
        readings << 0.01 + 1e-3 * k, -0.02, 0.03, std::cos(0.01 * k),
            std::sin(0.01 * k), 0.0, 0.0, std::nan(""), std::nan("");
        auto tick = [&](const AugmentedState &s) {
          return AugmentedAttitudeUKF::step_augmented_ukf(
              s.quaternion, s.rate, s.aug_state, s.covariance, psd,
              c_import.aug_psd, c_import.aug_meta, c_import.sensor_bias_map,
              c_import.nominal_inertia, Eigen::Vector3d::Zero(),
              Eigen::Vector3d::Zero(), 0.1, readings, tick_sensors, nullptr,
              0.5, 2.0, 0.0); // make_ukf's alpha, beta, kappa
        };
        a = tick(a);
        b = tick(b);
        CHECK((a.quaternion - b.quaternion).norm() == 0.0);
        CHECK((a.rate - b.rate).norm() == 0.0);
        CHECK((a.aug_state - b.aug_state).norm() == 0.0);
        CHECK(max_abs(a.covariance - b.covariance) == 0.0);
      }
      CHECK(a.covariance(0, 0) < direct.covariance(0, 0)); // the tracker updated
    }

    // A bias block of another width for the same sensor index is an error.
    AttitudeEstimate wrong = e;
    wrong.blocks[3] = EstimateBlock::from_name("sensor_bias:0", 2);
    wrong.blocks[2] = EstimateBlock::from_name("sensor_bias:2", 3);
    expect_invalid([&] { import_estimate(ukf, wrong, sensors); });
  }

  // MEKF -> UKF -> SRUKF -> batched UKF -> EKF -> MEKF keeps q, w and P.
  {
    const AttitudeMEKF mekf(q_hat, w_hat, p6, psd);
    const AttitudeEstimate e0 = export_estimate(mekf);
    const auto ukf = import_estimate(AttitudeSequentialUKF(identity, Eigen::Vector3d::Zero(),
                                                           Eigen::MatrixXd::Identity(6, 6), psd,
                                                           0.3, 2.0, 1.0, {}, false, true),
                                     e0).first;
    CHECK(ukf.alpha == 0.3 && ukf.kappa == 1.0);
    CHECK(!ukf.fine_sensor_underweighting);
    CHECK(ukf.fine_sensor_no_reading_update);
    const auto srukf = import_estimate(AttitudeSequentialSRUKF(identity, Eigen::Vector3d::Zero(),
                                                               Eigen::MatrixXd::Identity(6, 6), psd,
                                                               1.0, 2.0, 0.0, {}, false, true),
                                       export_estimate(ukf)).first;
    CHECK(!srukf.fine_sensor_underweighting);
    CHECK(srukf.fine_sensor_no_reading_update);
    const auto batched = import_estimate(AttitudeBatchedUKF(identity, Eigen::Vector3d::Zero(),
                                                            Eigen::MatrixXd::Identity(6, 6), psd),
                                         export_estimate(srukf)).first;
    const auto ekf = import_estimate(AttitudeEKF(identity, Eigen::Vector3d::Zero(),
                                                 Eigen::MatrixXd::Identity(7, 7), psd),
                                     export_estimate(batched)).first;
    const auto back = import_estimate(AttitudeMEKF(identity, Eigen::Vector3d::Zero(),
                                                   Eigen::MatrixXd::Identity(6, 6), psd),
                                      export_estimate(ekf)).first;
    CHECK(max_abs(batched.covariance - p6) == 0.0);
    CHECK((back.quaternion - q_hat).norm() < 1e-15);
    CHECK((back.rate - w_hat).norm() == 0.0);
    CHECK(max_abs(back.covariance - p6) < 1e-18);
  }

  // Every plain filter keeps its settings on import, and an imported filter
  // runs exactly like one constructed directly with the same values. Ticks:
  // gyro and star tracker readings.
  {
    std::set<std::string> record{"kalman_gain", "measurement_residual"};
    const Eigen::Matrix3d psd2 = Eigen::Vector3d(1e-7, 2e-7, 3e-7).asDiagonal();
    const AttitudeEstimate e = export_estimate(AttitudeMEKF(q_hat, w_hat, p6, psd));
    Sensor gyro = sensor(0, false);
    gyro.noise_cholesky = Eigen::Matrix3d::Identity() * 1e-3;
    Sensor tracker = sensor(2, false);
    tracker.noise_cholesky = Eigen::Matrix3d::Identity() * 1e-3;
    tracker.offset = 3;
    const std::vector<Sensor> tick_sensors{gyro, tracker};
    auto readings = [](int k) {
      Eigen::VectorXd r(7);
      r << 0.01 + 1e-3 * k, -0.02, 0.03, std::cos(0.01 * k), std::sin(0.01 * k),
          0.0, 0.0;
      return r;
    };
    const Eigen::MatrixXd blank6 = Eigen::MatrixXd::Identity(6, 6);

    const AttitudeMEKF mekf_src(identity, Eigen::Vector3d::Zero(), blank6, psd2, record);
    const AttitudeMEKF mekf = import_estimate(mekf_src, e).first;
    check_base_settings(mekf, mekf_src);
    check_same_run(mekf.prepare(), AttitudeMEKF(q_hat, w_hat, p6, psd2, record).prepare(),
                   [&](const State &s, int k) {
                     return AttitudeMEKF::step(s, psd2, 0.1, readings(k), tick_sensors);
                   },
                   5);

    const AttitudeEKF ekf_src(identity, Eigen::Vector3d::Zero(),
                              Eigen::MatrixXd::Identity(7, 7), psd2, record);
    const AttitudeEKF ekf = import_estimate(ekf_src, e).first;
    check_base_settings(ekf, ekf_src);
    // Directly constructed with the lifted covariance G P G^T, G written out.
    Eigen::Matrix<double, 7, 6> g = Eigen::Matrix<double, 7, 6>::Zero();
    const double s0 = q_hat[0], s1 = q_hat[1], s2 = q_hat[2], s3 = q_hat[3];
    g.block<4, 3>(0, 0) << -s1, -s2, -s3, s0, s3, -s2, -s3, s0, s1, s2, -s1, s0;
    g.block<4, 3>(0, 0) *= 0.5;
    g.block<3, 3>(4, 3).setIdentity();
    Eigen::MatrixXd p7 = g * p6 * g.transpose();
    p7 = (0.5 * (p7 + p7.transpose())).eval();
    CHECK(max_abs(ekf.covariance - p7) < 1e-19);
    check_same_run(ekf.prepare(), AttitudeEKF(q_hat, w_hat, ekf.covariance, psd2, record).prepare(),
                   [&](const State &s, int k) {
                     return AttitudeEKF::step(s, psd2, 0.1, readings(k), tick_sensors);
                   },
                   5);

    const AttitudeSequentialUKF ukf_src(identity, Eigen::Vector3d::Zero(), blank6,
                                        psd2, 0.3, 1.5, 0.5, record);
    const AttitudeSequentialUKF ukf = import_estimate(ukf_src, e).first;
    check_ukf_settings(ukf, ukf_src);
    check_same_run(ukf.prepare(),
                   AttitudeSequentialUKF(q_hat, w_hat, p6, psd2, 0.3, 1.5, 0.5, record).prepare(),
                   [&](const State &s, int k) {
                     return AttitudeSequentialUKF::step(s, psd2, 0.1, readings(k),
                                                        tick_sensors, 0.3, 1.5, 0.5);
                   },
                   5);

    const AttitudeBatchedUKF batched_src(identity, Eigen::Vector3d::Zero(), blank6,
                                         psd2, 0.3, 1.5, 0.5, record);
    const AttitudeBatchedUKF batched = import_estimate(batched_src, e).first;
    check_ukf_settings(batched, batched_src);
    check_same_run(batched.prepare(),
                   AttitudeBatchedUKF(q_hat, w_hat, p6, psd2, 0.3, 1.5, 0.5, record).prepare(),
                   [&](const State &s, int k) {
                     return AttitudeBatchedUKF::step(s, psd2, 0.1, readings(k),
                                                     tick_sensors, 0.3, 1.5, 0.5);
                   },
                   5);

    const AttitudeSequentialSRUKF srukf_src(identity, Eigen::Vector3d::Zero(), blank6,
                                            psd2, 0.3, 1.5, 0.5, record);
    const AttitudeSequentialSRUKF srukf = import_estimate(srukf_src, e).first;
    check_ukf_settings(srukf, srukf_src);
    check_same_run(srukf.prepare(),
                   AttitudeSequentialSRUKF(q_hat, w_hat, p6, psd2, 0.3, 1.5, 0.5, record).prepare(),
                   [&](const State &s, int k) {
                     return AttitudeSequentialSRUKF::step(s, psd2, 0.1, readings(k),
                                                          tick_sensors, 0.3, 1.5, 0.5);
                   },
                   5);
  }

  // Symmetry is relative: ||P - P^T||_F <= 1e-8 ||P||_F. A small covariance
  // with a relatively large asymmetry is rejected; rounding-level asymmetry
  // at a large scale is accepted.
  {
    AttitudeEstimate large = plain_estimate(identity, w_hat, Eigen::MatrixXd::Identity(6, 6) * 1e6);
    large.covariance(0, 1) = 1e-4;
    large.validate();
    AttitudeEstimate skew_small =
        plain_estimate(identity, w_hat, Eigen::MatrixXd::Identity(6, 6) * 1e-12);
    skew_small.covariance(0, 1) = 5e-9;
    expect_invalid([&] { skew_small.validate(); });
  }

  // Without sensors, a filter that estimates sensor biases says how to name
  // them; the wrong covariance size for the runtime flag is an error.
  {
    const AugmentedAttitudeMEKF biased(
        identity, Eigen::Vector3d::Zero(), Eigen::MatrixXd::Identity(9, 9), psd,
        true, 0.0, Eigen::VectorXd(), Eigen::VectorXd::Zero(3));
    std::string message;
    try {
      export_estimate(biased);
    } catch (const std::invalid_argument &error) {
      message = error.what();
    }
    CHECK(message.find("pass sensors=") != std::string::npos);
    State six{identity, Eigen::Vector3d::Zero(), Eigen::MatrixXd::Identity(6, 6)};
    expect_invalid([&] { export_estimate(six, true); });
    State seven{identity, Eigen::Vector3d::Zero(), Eigen::MatrixXd::Identity(7, 7)};
    expect_invalid([&] { export_estimate(seven, false); });
  }

  // QUEST and TRIAD have no rate covariance to export, even through the
  // base-class overload.
  {
    const AttitudeQUEST quest_filter;
    const AttitudeTRIAD triad_filter;
    const auto check_rejected = [](const AttitudeEstimator &filter) {
      expect_invalid([&] { export_estimate(filter); });
    };
    check_rejected(quest_filter);
    check_rejected(triad_filter);
  }

  // After an idle mode the EKF keeps its own tangent prior, including
  // attitude-rate correlations, but at the held quaternion.
  {
    const Eigen::Vector4d prior_q = exp_map(Eigen::Vector3d(-0.8, 0.4, 0.2));
    const Eigen::MatrixXd tangent = random_spd(6, 25, 1e-3);
    const Eigen::MatrixXd prior_lift = numeric_lift(prior_q);
    const Eigen::MatrixXd prior = prior_lift * tangent * prior_lift.transpose();
    AugmentedState ekf{prior_q, Eigen::Vector3d::Zero(), Eigen::VectorXd(), prior};
    set_held_mean(ekf, true, q_hat, w_hat);
    CHECK((ekf.quaternion - q_hat).norm() < 1e-15);
    CHECK((ekf.rate - w_hat).norm() < 1e-15);
    const Eigen::MatrixXd lift = numeric_lift(q_hat);
    const Eigen::MatrixXd expected = lift * tangent * lift.transpose();
    CHECK(ekf.covariance.allFinite());
    CHECK(max_abs(ekf.covariance - expected) < 1e-8 * max_abs(expected));
  }

  // The estimator switch (carry_estimate): MEKF -> EKF is the Jacobian lift
  // L P L^T, and EKF -> MEKF recovers P.
  {
    const Eigen::MatrixXd p_tangent = random_spd(6, 11, 1e-3);
    const Eigen::MatrixXd lift = numeric_lift(q_hat);
    const AugmentedState mekf{q_hat, w_hat, Eigen::VectorXd(), p_tangent};
    AugmentedState ekf{identity, Eigen::Vector3d::Zero(), Eigen::VectorXd(),
                       Eigen::MatrixXd::Identity(7, 7)};
    carry_estimate(mekf, false, nullptr, ekf, true, nullptr);
    CHECK(((ekf.quaternion - q_hat).norm() < 1e-15));
    CHECK(((ekf.rate - w_hat).norm() < 1e-15));
    const Eigen::MatrixXd expected = lift * p_tangent * lift.transpose();
    CHECK((max_abs(ekf.covariance - expected) <= 1e-8 * max_abs(expected)));
    AugmentedState back{identity, Eigen::Vector3d::Zero(), Eigen::VectorXd(),
                        Eigen::MatrixXd::Identity(6, 6)};
    const AugmentedState lifted{q_hat, w_hat, Eigen::VectorXd(), expected};
    carry_estimate(lifted, true, nullptr, back, false, nullptr);
    CHECK((max_abs(back.covariance - p_tangent) <= 1e-8 * max_abs(p_tangent)));
  }

  // A block whose covariance is not finite (a QUEST tick without a
  // solution) keeps the target's prior; the means still carry.
  {
    Eigen::MatrixXd quest = Eigen::MatrixXd::Constant(
        6, 6, std::numeric_limits<double>::quiet_NaN());
    quest.block<3, 3>(3, 3) = Eigen::Vector3d(1e-8, 2e-8, 3e-8).asDiagonal();
    quest.block<3, 3>(0, 3).setZero();
    quest.block<3, 3>(3, 0).setZero();
    const Eigen::MatrixXd prior = random_spd(6, 12, 1e-2);
    AugmentedState target{identity, Eigen::Vector3d::Zero(), Eigen::VectorXd(), prior};
    carry_estimate(AugmentedState{q_hat, w_hat, Eigen::VectorXd(), quest}, false,
                   nullptr, target, false, nullptr);
    CHECK(((target.quaternion - q_hat).norm() < 1e-15));
    CHECK(((target.rate - w_hat).norm() < 1e-15));
    CHECK((target.covariance.topLeftCorner<3, 3>() == prior.topLeftCorner<3, 3>()));
    CHECK((target.covariance.bottomRightCorner<3, 3>() ==
          quest.bottomRightCorner<3, 3>()));
    CHECK((target.covariance.topRightCorner<3, 3>().isZero(0.0)));
    CHECK((target.covariance.bottomLeftCorner<3, 3>().isZero(0.0)));
  }

  // Plain -> augmented keeps the bias prior (zero cross terms); augmented ->
  // plain drops it.
  {
    const Eigen::MatrixXd prior = random_spd(9, 13, 1e-3);
    const AugmentedAttitudeMEKF biased(
        identity, Eigen::Vector3d::Zero(), prior, psd, true, 1e-12,
        Eigen::VectorXd(), Eigen::Vector3d(1e-4, -2e-4, 3e-4));
    const std::vector<Sensor> devices{sensor(1, false), sensor(0, true)};
    const AugmentedConfig config = biased.build_augmented_config(devices);
    const Eigen::MatrixXd p_tangent = random_spd(6, 14, 1e-4);
    AugmentedState target{identity, Eigen::Vector3d::Zero(), config.aug_state, prior};
    carry_estimate(AugmentedState{identity, w_hat, Eigen::VectorXd(), p_tangent}, false,
                   nullptr, target, false, &config);
    CHECK(target.aug_state == config.aug_state);
    CHECK((target.covariance.topLeftCorner<6, 6>() == p_tangent));
    CHECK((target.covariance.bottomRightCorner<3, 3>() ==
          prior.bottomRightCorner<3, 3>()));
    CHECK((target.covariance.topRightCorner<6, 3>().isZero(0.0)));
    AugmentedState back{identity, Eigen::Vector3d::Zero(), Eigen::VectorXd(),
                        Eigen::MatrixXd::Identity(6, 6)};
    carry_estimate(target, false, &config, back, false, nullptr);
    CHECK((back.covariance == target.covariance.topLeftCorner<6, 6>()));
  }
  return 0;
}
