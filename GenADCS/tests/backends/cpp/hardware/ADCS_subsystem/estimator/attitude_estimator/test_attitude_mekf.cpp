#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_mekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/direction_correction.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace omni::hardware::estimator;

namespace {
// One tick with sensors listed gyro, star tracker, magnetometer and a prior
// 0.1 rad off. Expected values come from an independent numpy MEKF/EKF built
// from the textbook equations (analytic Jacobians, one Joseph update per
// sensor in list order). Applying the magnetometer first instead moves the
// estimate by 1.28e-3 rad, so the tolerances below separate the two orders.
// Readings are packed by sensor kind: gyro [0:3], magnetometer [3:6],
// tracker [6:10].
std::vector<Sensor> list_order_sensors() {
  Sensor gyro;
  gyro.code = 0;
  gyro.orientation = Eigen::Vector4d(std::cos(0.05), std::sin(0.05), 0, 0);
  gyro.bias = Eigen::Vector3d(0.001, -0.002, 0.0005);
  gyro.noise_cholesky = Eigen::Vector3d(1e-3, 1.5e-3, 2e-3).asDiagonal();
  gyro.offset = 0;
  Sensor tracker;
  tracker.code = 2;
  tracker.orientation = Eigen::Vector4d(std::cos(0.1), 0, std::sin(0.1), 0);
  tracker.noise_cholesky = Eigen::Vector3d(2e-3, 2e-3, 3e-3).asDiagonal();
  tracker.offset = 6;
  Sensor mag;
  mag.code = 1;
  mag.orientation = Eigen::Vector4d(std::cos(0.15), 0, 0, std::sin(0.15));
  mag.noise_cholesky = Eigen::Matrix3d::Identity() * 1e-3;
  mag.reference = Eigen::Vector3d(0.6, -0.3, 0.74);
  mag.saturation = 10.0;
  mag.offset = 3;
  return {gyro, tracker, mag};
}
Eigen::VectorXd list_order_readings() {
  Eigen::VectorXd readings(10);
  readings << 0.021, -0.03684179579068218, 0.04725520576449645,
      0.6238788249633964, -0.04992839233550095, 0.7783844598918224,
      0.9587113820413231, 0.17038712646171833, -0.00141304951309995,
      0.2276811726331547;
  return readings;
}
const Eigen::Vector4d kListOrderQ0(0.9376994914431197, 0.1815042670839172,
                                   -0.12176030238400204, 0.2700931201289684);
const Eigen::Vector3d kListOrderW0(0.022, -0.028, 0.052);
void check_list_order_first_tick() {
  Matrix6 p0 = Matrix6::Zero();
  p0.diagonal() << 0.01, 0.01, 0.01, 1e-4, 1e-4, 1e-4;
  const State state =
      AttitudeMEKF::step({kListOrderQ0, kListOrderW0, p0},
                         Eigen::Matrix3d::Identity() * 1e-6, 0.1,
                         list_order_readings(), list_order_sensors());
  const Eigen::Vector4d q(0.9537733885593509, 0.14681964920061444,
                          -0.09712381102807098, 0.24357191795444239);
  const Eigen::Vector3d w(0.020020532167276114, -0.02995319537412414,
                          0.05008175236837428);
  Eigen::Matrix<double, 6, 1> p_diag;
  p_diag << 2.1109162445422693e-06, 1.0145536881124518e-06,
      3.897561440027142e-06, 9.901078240346767e-07, 2.216935292532653e-06,
      3.829884101670028e-06;
  CHECK((state.quaternion - q).cwiseAbs().maxCoeff() < 1e-8);
  CHECK((state.rate - w).cwiseAbs().maxCoeff() < 1e-10);
  CHECK(((state.covariance.diagonal() - p_diag).array() / p_diag.array())
            .abs()
            .maxCoeff() < 1e-6);
}
} // namespace

int main() {
  check_list_order_first_tick();
  State state{Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
              Matrix6::Identity()};
  auto predicted =
      AttitudeMEKF::predict(state, Eigen::Matrix3d::Identity(), 2.0);
  CHECK((predicted.quaternion - state.quaternion).norm() < 1e-14);
  CHECK(std::abs(predicted.covariance(0, 0) - (1 + 4 + 8.0 / 3)) < 1e-12);
  CHECK(std::abs(predicted.covariance(0, 3) - (-2 - 2)) < 1e-12);
  CHECK(std::abs(predicted.covariance(3, 3) - 3) < 1e-12);
  auto corrected = AttitudeMEKF::correct_gyro(state, Eigen::Vector3d(1, 0, 0),
                                              Eigen::Matrix3d::Identity(),
                                              Eigen::Matrix3d::Identity());
  CHECK(std::abs(corrected.state.rate.x() - 0.5) < 1e-12);
  CHECK(std::abs(corrected.state.covariance(3, 3) - 0.5) < 1e-12);
  CHECK(std::abs(corrected.state.quaternion[0] - 1) < 1e-12);
  Eigen::Vector4d measured(std::cos(0.1), std::sin(0.1), 0, 0);
  auto tracker = AttitudeMEKF::correct_star_tracker(
      state, measured, Eigen::Vector4d(1, 0, 0, 0),
      Eigen::Matrix3d::Identity());
  CHECK(std::abs(tracker.state.quaternion[1] - std::sin(0.05)) < 1e-12);
  Sensor sensor;
  sensor.code = 0;
  sensor.noise_cholesky = Eigen::Matrix3d::Identity();
  Eigen::VectorXd readings(3);
  readings << 1, 0, 0;
  auto stepped =
      AttitudeMEKF::step(state, Eigen::Matrix3d::Zero(), 0, readings, {sensor});
  CHECK(std::abs(stepped.rate.x() - 0.5) < 1e-12);
  readings[0] = std::numeric_limits<double>::quiet_NaN();
  stepped =
      AttitudeMEKF::step(state, Eigen::Matrix3d::Zero(), 0, readings, {sensor});
  CHECK(stepped.rate.norm() == 0);
  bool rejected = false;
  try {
    (void)AttitudeMEKF::predict(state, Eigen::Matrix3d::Zero(), -1);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  AttitudeMEKF estimator(state.quaternion, state.rate, state.covariance,
                         Eigen::Matrix3d::Zero(), {"estimated_covariance"});
  Eigen::VectorXd times(3);
  times << 0, 0.5, 1;
  Eigen::MatrixXd truth = Eigen::MatrixXd::Zero(3, 7);
  truth.col(0).setOnes();
  Eigen::MatrixXd samples = Eigen::MatrixXd::Zero(3, 3);
  samples(0, 0) = 1;
  samples.row(2).setConstant(std::numeric_limits<double>::quiet_NaN());
  // Standalone sampling uses its explicit fields. The constructor selection
  // is for simulate(). With unit gyro noise and prior variance, Pww = I/2.
  const auto full = AttitudeMEKF::sample(
      estimator, times, truth, samples, {sensor}, 1, {"estimated_covariance"});
  CHECK(full.size() == 1);
  CHECK(full.at("estimated_covariance").cols() == 36);
  CHECK(std::abs(full.at("estimated_covariance")(0, 3 * 6 + 3) - 0.5) < 1e-12);
  auto result = AttitudeMEKF::sample(
      estimator, times, truth, samples, {sensor}, 1,
      {"estimated_rate", "measurement_innovation_covariance",
       "normalized_innovation_squared", "measurement_residual", "kalman_gain",
       "normalized_estimation_error_squared"});
  CHECK(result.count("estimated_covariance") == 0);
  CHECK(std::abs(result.at("estimated_rate")(0, 0) - 0.5) < 1e-12);
  CHECK(std::abs(result.at("measurement_innovation_covariance")(0, 0) - 2) <
        1e-12);
  CHECK(std::abs(result.at("normalized_innovation_squared")(0, 0) - 0.5) <
        1e-12);
  CHECK(std::abs(result.at("normalized_estimation_error_squared")(0, 0) - 0.5) <
        1e-12);
  CHECK(std::abs(result.at("measurement_residual")(0, 0) - 0.5) < 1e-12);
  CHECK(std::abs(result.at("kalman_gain")(0, 9) - 0.5) < 1e-12);
  CHECK(std::isnan(result.at("estimated_rate")(1, 0)));
  CHECK(std::isnan(result.at("measurement_residual")(2, 0)));
  CHECK(std::abs(result.at("estimated_rate")(2, 0) - 0.5) < 1e-12);

  // At 10 Hz the sample just before 300 ms must not update the estimate.
  times << 0.0, 0.3 - 1e-11, 0.3;
  const auto decimal = AttitudeMEKF::sample(
      estimator, times, truth, samples, {sensor}, 0.1, {"estimated_rate"});
  CHECK(std::isnan(decimal.at("estimated_rate")(1, 0)));
  CHECK(std::abs(decimal.at("estimated_rate")(2, 0) - 0.5) < 1e-12);

  rejected = false;
  try {
    (void)AttitudeMEKF::sample(estimator, times, truth, samples, {sensor}, 0,
                               {});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);

  // Constructor normalization, prepare() independence, and validation
  AttitudeMEKF normalized(Eigen::Vector4d(2, 0, 0, 0),
                          Eigen::Vector3d(0.1, -0.2, 0.3),
                          Matrix6::Identity() * 0.25,
                          Eigen::Matrix3d::Identity() * 1e-4,
                          {"estimated_attitude"});
  CHECK((normalized.quaternion - Eigen::Vector4d(1, 0, 0, 0)).norm() < 1e-14);
  CHECK(normalized.record.count("estimated_attitude") == 1);
  auto prep = normalized.prepare();
  CHECK((prep.quaternion - normalized.quaternion).norm() < 1e-14);
  CHECK((prep.rate - normalized.rate).norm() < 1e-14);

  auto expect_invalid = [](auto &&fn) {
    bool threw = false;
    try {
      fn();
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw);
  };
  expect_invalid([&]() {
    AttitudeMEKF(Eigen::Vector4d::Zero(), Eigen::Vector3d::Zero(),
                 Matrix6::Identity(), Eigen::Matrix3d::Identity());
  });
  expect_invalid([&]() {
    AttitudeMEKF(Eigen::Vector4d(1, 0, 0, 0),
                 Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0, 0),
                 Matrix6::Identity(), Eigen::Matrix3d::Identity());
  });
  Matrix6 asym = Matrix6::Identity();
  asym(0, 1) = 0.5;
  expect_invalid([&]() {
    AttitudeMEKF(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(), asym,
                 Eigen::Matrix3d::Identity());
  });
  expect_invalid([&]() {
    AttitudeMEKF(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
                 -Matrix6::Identity(), Eigen::Matrix3d::Identity());
  });
  expect_invalid([&]() {
    AttitudeMEKF(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
                 Eigen::MatrixXd::Identity(7, 7), Eigen::Matrix3d::Identity());
  });
  expect_invalid([&]() {
    AttitudeMEKF(Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
                 Matrix6::Identity(), Eigen::Matrix3d::Identity(),
                 {"unknown_field"});
  });

  // predict with non-zero angular rate and dt = 0
  State turning_state{Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d(0, 0, 0.2),
                      Matrix6::Identity() * 0.2};
  auto pred_zero = AttitudeMEKF::predict(
      turning_state, Eigen::Matrix3d::Identity() * 1e-3, 0.0);
  CHECK((pred_zero.quaternion - turning_state.quaternion).norm() < 1e-14);
  CHECK((pred_zero.rate - turning_state.rate).norm() < 1e-14);
  CHECK((pred_zero.covariance - turning_state.covariance).norm() < 1e-14);
  auto pred_turn = AttitudeMEKF::predict(
      turning_state, Eigen::Matrix3d::Identity() * 1e-3, 1.0);
  CHECK(std::abs(pred_turn.quaternion[0] - std::cos(0.1)) < 1e-12);
  CHECK(std::abs(pred_turn.quaternion[3] + std::sin(0.1)) < 1e-12);

  // direct correct() and singular innovation rejection
  Eigen::Matrix<double, 3, 6> h_direct = Eigen::Matrix<double, 3, 6>::Zero();
  h_direct.leftCols<3>() = Eigen::Matrix3d::Identity();
  auto direct = AttitudeMEKF::correct(
      state, Eigen::Vector3d(0.02, -0.01, 0.03), h_direct,
      Eigen::Matrix3d::Identity() * 1e-3);
  CHECK(direct.state.quaternion.tail<3>().norm() > 0.0);
  CHECK(std::abs(direct.state.quaternion.norm() - 1.0) < 1e-14);
  CHECK((direct.state.covariance - direct.state.covariance.transpose()).norm() <
        1e-14);
  expect_invalid([&]() {
    State zero_cov{Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
                   Matrix6::Zero()};
    (void)AttitudeMEKF::correct(zero_cov, Eigen::Vector3d::Zero(), h_direct,
                                Eigen::Matrix3d::Zero());
  });

  // non-identity mounting in correct_gyro and correct_star_tracker
  Eigen::Matrix3d mount_rot;
  mount_rot << 0, -1, 0, 1, 0, 0, 0, 0, 1;
  auto gyro_mounted = AttitudeMEKF::correct_gyro(
      state, Eigen::Vector3d(0, 0.4, 0), mount_rot,
      Eigen::Matrix3d::Identity() * 1e-4);
  CHECK(std::abs(gyro_mounted.state.rate.x() - 0.4) < 1e-3);
  CHECK(std::abs(gyro_mounted.state.rate.y()) < 1e-12);

  Eigen::Vector4d mount_q(std::cos(0.2), 0, 0, std::sin(0.2));
  auto tracker_mounted = AttitudeMEKF::correct_star_tracker(
      state, mount_q, mount_q, Eigen::Matrix3d::Identity() * 1e-5);
  CHECK(tracker_mounted.state.quaternion.tail<3>().norm() < 1e-12);

  // step with disabled sensor, star tracker, mixed order, and direction sensors
  Sensor disabled_gyro;
  disabled_gyro.code = 0;
  disabled_gyro.enabled = false;
  disabled_gyro.noise_cholesky = Eigen::Matrix3d::Identity() * 1e-3;
  State nz_rate{Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d(0.2, 0, 0),
                Matrix6::Identity() * 0.1};
  auto skipped = AttitudeMEKF::step(nz_rate, Eigen::Matrix3d::Zero(), 0.0,
                                    Eigen::Vector3d::Zero(), {disabled_gyro});
  CHECK((skipped.rate - nz_rate.rate).norm() < 1e-14);

  Sensor mag_sensor;
  mag_sensor.code = 1;
  mag_sensor.offset = 0;
  mag_sensor.reference = Eigen::Vector3d(1, 0, 0);
  mag_sensor.saturation = 10.0;
  mag_sensor.noise_cholesky = Eigen::Matrix3d::Identity() * 1e-3;

  Sensor css_sensor;
  css_sensor.code = 3;
  css_sensor.offset = 3;
  css_sensor.reference = Eigen::Vector3d(0, 0, 1);
  css_sensor.normal = Eigen::Vector3d(0, 0, 1);
  css_sensor.sensitivity = 1.0;
  css_sensor.saturation = 10.0;
  css_sensor.noise_std = 1e-3;

  Sensor fss_sensor;
  fss_sensor.code = 4;
  fss_sensor.offset = 4;
  fss_sensor.reference = Eigen::Vector3d(0, 0, 1);
  fss_sensor.fov = Eigen::Vector2d(1.0, 1.0);
  fss_sensor.noise_cholesky = Eigen::Matrix3d::Identity() * 1e-3;

  State tilted{Eigen::Vector4d(std::cos(0.05), std::sin(0.05), 0, 0),
               Eigen::Vector3d::Zero(), Matrix6::Identity() * 0.1};
  Eigen::VectorXd dir_readings(6);
  dir_readings << 1, 0, 0, 1, 0, 0;
  auto dir_stepped = AttitudeMEKF::step(
      tilted, Eigen::Matrix3d::Zero(), 0.0, dir_readings,
      {mag_sensor, css_sensor, fss_sensor});
  CHECK(dir_stepped.quaternion.tail<3>().norm() <
        tilted.quaternion.tail<3>().norm());

  // The filters predict the CSS reading from the satellite-to-Sun vector in
  // metres. Expected k * cos(theta) by hand: k = 2, Sun direction (.6, 0, .8).
  // A 180 deg turn about (1, 1, 0) has matrix 2 a a^T - I in either quaternion
  // convention and takes the Sun to (0, .6, -.8) in body axes.
  const double au = 1.495978707e11; // IAU 2012 Resolution B2, metres
  const Eigen::Vector4d turned(0, std::sqrt(.5), std::sqrt(.5), 0);
  Sensor css_m;
  css_m.code = 3;
  css_m.reference = Eigen::Vector3d(.6 * au, 0, .8 * au);
  css_m.sensitivity = 2.0;
  css_m.saturation = 10.0;
  css_m.noise_std = 1e-3;
  const struct {
    Eigen::Vector4d q;
    Eigen::Vector3d normal;
    double expected;
  } css_cases[] = {
      {Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d(1, 0, 0), 1.2},
      {Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d(0, 0, 1), 1.6},
      {Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d(-1, 0, 0), 0.0},
      {turned, Eigen::Vector3d(0, 1, 0), 1.2},
      {turned, Eigen::Vector3d(0, 0, -1), 1.6},
  };
  for (const auto &c : css_cases) {
    css_m.normal = c.normal;
    const Eigen::VectorXd css_predicted = direction_prediction(css_m, c.q);
    CHECK(css_predicted.size() == 1);
    CHECK(std::abs(css_predicted[0] - c.expected) < 1e-12);
  }

  // A 0.1 rad correction about x mixes unequal y and z variances on reset.
  State prior{Eigen::Vector4d(1, 0, 0, 0), Eigen::Vector3d::Zero(),
              Matrix6::Zero()};
  prior.covariance.diagonal() << 0.04, 0.02, 0.08, 0.01, 0.02, 0.03;
  Eigen::Matrix<double, 3, 6> h = Eigen::Matrix<double, 3, 6>::Zero();
  h(0, 0) = 1.0;
  const auto reset = AttitudeMEKF::correct(prior, Eigen::Vector3d(0.2, 0, 0), h,
                                           0.04 * Eigen::Matrix3d::Identity());
  const auto &p = reset.state.covariance;
  CHECK(std::abs(p(0, 0) - 0.02) < 1e-15);
  CHECK(std::abs(p(1, 2) + 0.003) < 1e-15);
  CHECK(std::abs(p(2, 1) + 0.003) < 1e-15);

  // At zero spin, a rate impulse s seconds before the end maps to [-s I, I].
  // Two Gauss points integrate the quadratic covariance exactly.
  const double dt = 0.75;
  Eigen::Matrix3d psd;
  psd << 3e-6, 1e-6, 0, 1e-6, 2e-6, 0, 0, 0, 1e-6;
  prior.covariance.setZero();
  const auto predicted_noise = AttitudeMEKF::predict(prior, psd, dt);
  Matrix6 expected = Matrix6::Zero();
  for (double sign : {-1.0, 1.0}) {
    const double s = 0.5 * dt * (1.0 + sign / std::sqrt(3.0));
    Eigen::Matrix<double, 6, 3> g;
    g.topRows<3>() = -s * Eigen::Matrix3d::Identity();
    g.bottomRows<3>().setIdentity();
    expected += 0.5 * dt * g * psd * g.transpose();
  }
  CHECK((predicted_noise.covariance - expected).norm() < 1e-19);
  return 0;
}
