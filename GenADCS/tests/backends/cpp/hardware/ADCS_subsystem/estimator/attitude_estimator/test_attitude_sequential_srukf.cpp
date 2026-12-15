#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_srukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_ukf.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

using namespace omni::hardware::estimator;

namespace {

void check_state_parity(const State &a, const State &b, double q_tol = 1e-11,
                        double w_tol = 1e-11, double p_tol = 1e-10) {
  const double q_sign = a.quaternion.dot(b.quaternion) >= 0.0 ? 1.0 : -1.0;
  CHECK((a.quaternion - q_sign * b.quaternion).norm() < q_tol);
  CHECK((a.rate - b.rate).norm() < w_tol);
  CHECK((a.covariance - b.covariance).norm() < p_tol);
  CHECK((a.covariance - a.covariance.transpose()).norm() < 1e-13);
}

} // namespace

int main() {
  const Eigen::Vector4d identity(1, 0, 0, 0);
  const Eigen::Vector3d zero = Eigen::Vector3d::Zero();
  const Eigen::Matrix3d psd = Eigen::Matrix3d::Identity() * 1e-4;
  const double nan = std::numeric_limits<double>::quiet_NaN();

  // 1. Constructor, COVARIANCE_SIZE, ukf_params, normalization, and validation.
  CHECK(AttitudeSequentialSRUKF::COVARIANCE_SIZE == 6);
  const AttitudeSequentialSRUKF srukf(Eigen::Vector4d(2, 0, 0, 0),
                                      Eigen::Vector3d(0.1, -0.2, 0.3),
                                      Matrix6::Identity() * 0.25, psd, 0.5, 2.0,
                                      1.0, {"estimated_attitude"});
  CHECK((srukf.quaternion - identity).norm() < 1e-14);
  CHECK(std::abs(srukf.alpha - 0.5) < 1e-14);
  CHECK(std::abs(srukf.beta - 2.0) < 1e-14);
  CHECK(std::abs(srukf.kappa - 1.0) < 1e-14);
  CHECK((srukf.ukf_params - Eigen::Vector3d(0.5, 2.0, 1.0)).norm() < 1e-14);
  CHECK(srukf.record.count("estimated_attitude") == 1);

  const State prepared = srukf.prepare();
  CHECK((prepared.quaternion - srukf.quaternion).norm() < 1e-14);
  CHECK((prepared.rate - srukf.rate).norm() < 1e-14);
  CHECK((prepared.covariance - srukf.covariance).norm() < 1e-14);

  auto expect_invalid = [](auto &&fn) {
    bool threw = false;
    try {
      (void)fn();
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    CHECK(threw);
  };

  expect_invalid([&]() {
    return AttitudeSequentialSRUKF(identity, zero,
                                   Eigen::MatrixXd::Identity(7, 7), psd);
  });
  expect_invalid([&]() {
    return AttitudeSequentialSRUKF(identity, zero, Matrix6::Identity(), psd,
                                   0.0, 2.0, 0.0);
  });
  expect_invalid([&]() {
    return AttitudeSequentialSRUKF(identity, zero, Matrix6::Identity(), psd,
                                   -0.5, 2.0, 0.0);
  });
  expect_invalid([&]() {
    return AttitudeSequentialSRUKF(identity, zero, Matrix6::Identity(), psd,
                                   nan, 2.0, 0.0);
  });
  expect_invalid([&]() {
    return AttitudeSequentialSRUKF(identity, zero, Matrix6::Identity(), psd,
                                   1.0, nan, 0.0);
  });
  expect_invalid([&]() {
    return AttitudeSequentialSRUKF(identity, zero, Matrix6::Identity(), psd,
                                   1.0, 2.0, nan);
  });
  expect_invalid([&]() {
    return AttitudeSequentialSRUKF(identity, zero, Matrix6::Identity(), psd,
                                   1.0, 2.0, -6.0);
  });
  expect_invalid([&]() {
    return AttitudeSequentialSRUKF(identity, zero, Matrix6::Identity(), psd,
                                   1.0, 2.0, 0.0, {"unknown_field"});
  });

  // 2. Prediction checks and parity with UKF for alpha=1.0 and alpha=0.5.
  const State state{identity, zero, Matrix6::Identity()};
  const State small_state{identity, zero, Matrix6::Identity() * 1e-4};
  const double dt_small = 0.1;
  const State pred_zero = AttitudeSequentialSRUKF::predict(
      small_state, Eigen::Matrix3d::Identity(), dt_small);
  CHECK((pred_zero.quaternion - small_state.quaternion).norm() < 1e-13);
  CHECK(std::abs(pred_zero.covariance(0, 0) -
                 (1e-4 + 1e-4 * dt_small * dt_small +
                  dt_small * dt_small * dt_small / 3.0)) < 1e-10);
  CHECK(std::abs(pred_zero.covariance(0, 3) -
                 (-1e-4 * dt_small - dt_small * dt_small / 2.0)) < 1e-10);
  CHECK(std::abs(pred_zero.covariance(3, 3) - (1e-4 + dt_small)) < 1e-10);
  CHECK((pred_zero.covariance - pred_zero.covariance.transpose()).norm() <
        1e-13);

  const State rotating{identity, Eigen::Vector3d(0.2, -0.1, 0.05),
                       Matrix6::Identity() * 0.01};
  for (double alpha_val : {1.0, 0.5}) {
    const State srukf_pred = AttitudeSequentialSRUKF::predict(
        rotating, Eigen::Matrix3d::Identity() * 1e-4, 0.5, alpha_val, 2.0, 1.0);
    const State ukf_pred = AttitudeSequentialUKF::predict(
        rotating, Eigen::Matrix3d::Identity() * 1e-4, 0.5, alpha_val, 2.0, 1.0);
    check_state_parity(srukf_pred, ukf_pred);
  }

  expect_invalid([&]() {
    return AttitudeSequentialSRUKF::predict(state, Eigen::Matrix3d::Zero(),
                                            -0.1);
  });

  // 2b. Wide attitude priors (sigma above the 58.6 deg sigma-spread limit at
  // alpha = 1), correlated 0.5 with the x rate. With dt = 0 and no process
  // noise the exact prediction is the prior itself. A star tracker reads the
  // rotation-vector error directly, so a reading equal to the estimate gives
  // the linear Kalman update with H = [I 0] and no reset.
  auto wide_prior = [](double variance) {
    Matrix6 wide = Matrix6::Zero();
    wide.diagonal() << variance, variance, variance, 1e-2, 1e-2, 1e-2;
    wide(0, 3) = wide(3, 0) = 0.05 * std::sqrt(variance);
    return wide;
  };
  for (const double variance : {2.0, 4.0, 9.0}) {
    const Matrix6 wide = wide_prior(variance);
    for (const double alpha_val : {1.0, 0.5}) {
      const State kept = AttitudeSequentialSRUKF::predict(
          {identity, zero, wide}, Eigen::Matrix3d::Zero(), 0.0, alpha_val);
      CHECK((kept.quaternion - identity).norm() < 1e-12);
      CHECK(kept.rate.norm() < 1e-12);
      CHECK((kept.covariance - wide).cwiseAbs().maxCoeff() < 1e-10 * variance);
    }
  }
  {
    const double sigma = 1e-2;
    const Matrix6 wide = wide_prior(4.0);
    Sensor wide_tracker;
    wide_tracker.code = 2;
    wide_tracker.noise_cholesky = Eigen::Matrix3d::Identity() * sigma;
    Eigen::VectorXd wide_reading(4);
    wide_reading << 1.0, 0.0, 0.0, 0.0;
    const State updated = AttitudeSequentialSRUKF::step(
        {identity, zero, wide}, Eigen::Matrix3d::Zero(), 0.0, wide_reading,
        {wide_tracker});
    const Eigen::Matrix<double, 6, 3> cross = wide.leftCols<3>();
    Eigen::Matrix3d innovation = wide.topLeftCorner<3, 3>();
    innovation.diagonal().array() += sigma * sigma;
    const Matrix6 expected =
        wide - cross * innovation.inverse() * cross.transpose();
    CHECK((updated.quaternion - identity).norm() < 1e-12);
    CHECK((updated.covariance - expected).cwiseAbs().maxCoeff() < 1e-12);
  }

  // 3. Gyroscope (code 0) and NaN skipping.
  Sensor gyro;
  gyro.code = 0;
  gyro.noise_cholesky = Eigen::Matrix3d::Identity();
  Eigen::VectorXd gyro_readings(3);
  gyro_readings << 1.0, 0.0, 0.0;
  for (double alpha_val : {1.0, 0.5}) {
    const State srukf_gyro = AttitudeSequentialSRUKF::step(
        state, Eigen::Matrix3d::Zero(), 0.0, gyro_readings, {gyro}, alpha_val);
    const State ukf_gyro = AttitudeSequentialUKF::step(
        state, Eigen::Matrix3d::Zero(), 0.0, gyro_readings, {gyro}, alpha_val);
    check_state_parity(srukf_gyro, ukf_gyro);
    CHECK(std::abs(srukf_gyro.rate.x() - 0.5) < 1e-11);
    CHECK(std::abs(srukf_gyro.covariance(3, 3) - 0.5) < 1e-11);
  }

  gyro_readings[0] = nan;
  const State nan_skipped = AttitudeSequentialSRUKF::step(
      state, Eigen::Matrix3d::Zero(), 0.0, gyro_readings, {gyro});
  CHECK(nan_skipped.rate.norm() < 1e-14);

  // 4. Star tracker (code 2).
  Sensor tracker;
  tracker.code = 2;
  tracker.noise_cholesky = Eigen::Matrix3d::Identity() * 1e-2;
  Eigen::VectorXd tracker_readings(4);
  tracker_readings << std::cos(0.1), std::sin(0.1), 0.0, 0.0;
  for (double alpha_val : {1.0, 0.5}) {
    const State srukf_tracker = AttitudeSequentialSRUKF::step(
        {identity, zero, Matrix6::Identity() * 0.1}, Eigen::Matrix3d::Zero(),
        0.0, tracker_readings, {tracker}, alpha_val);
    const State ukf_tracker = AttitudeSequentialUKF::step(
        {identity, zero, Matrix6::Identity() * 0.1}, Eigen::Matrix3d::Zero(),
        0.0, tracker_readings, {tracker}, alpha_val);
    check_state_parity(srukf_tracker, ukf_tracker);
    CHECK(srukf_tracker.quaternion[1] > 0.09);
    CHECK(srukf_tracker.covariance(0, 0) < 0.01);
  }

  // 5. Magnetometer (code 1).
  Sensor mag;
  mag.code = 1;
  mag.reference = Eigen::Vector3d(0.0, 0.0, 1.0);
  mag.saturation = 10.0;
  mag.noise_cholesky = Eigen::Matrix3d::Identity() * 1e-2;
  Eigen::VectorXd mag_readings(3);
  mag_readings << 0.1, 0.0, 0.995;
  for (double alpha_val : {1.0, 0.5}) {
    const State srukf_mag = AttitudeSequentialSRUKF::step(
        {identity, zero, Matrix6::Identity() * 0.1}, Eigen::Matrix3d::Zero(),
        0.0, mag_readings, {mag}, alpha_val);
    const State ukf_mag = AttitudeSequentialUKF::step(
        {identity, zero, Matrix6::Identity() * 0.1}, Eigen::Matrix3d::Zero(),
        0.0, mag_readings, {mag}, alpha_val);
    check_state_parity(srukf_mag, ukf_mag);
    CHECK(srukf_mag.covariance(0, 0) < 0.1);
    CHECK(srukf_mag.covariance(1, 1) < 0.1);
  }

  // 6. Coarse sun sensor (code 3).
  Sensor css;
  css.code = 3;
  css.reference = Eigen::Vector3d(0.0, 0.0, 1.0);
  css.normal = Eigen::Vector3d(1.0, 0.0, 0.0);
  css.sensitivity = 1.0;
  css.saturation = 5.0;
  css.noise_std = 0.05;
  Eigen::VectorXd css_readings(1);
  css_readings << 0.2;
  for (double alpha_val : {1.0, 0.5}) {
    const State srukf_css = AttitudeSequentialSRUKF::step(
        {identity, zero, Matrix6::Identity() * 0.1}, Eigen::Matrix3d::Zero(),
        0.0, css_readings, {css}, alpha_val);
    const State ukf_css = AttitudeSequentialUKF::step(
        {identity, zero, Matrix6::Identity() * 0.1}, Eigen::Matrix3d::Zero(),
        0.0, css_readings, {css}, alpha_val);
    check_state_parity(srukf_css, ukf_css);
    CHECK(srukf_css.covariance(1, 1) < 0.1);
  }

  // CSS prediction from the satellite-to-Sun vector in metres. With a 1e-12
  // prior the predicted mean is k cos(theta) = 2 * .8 to O(1e-12), so a 1.0
  // reading has innovation 1.0 - 1.6 (worked by hand).
  const double au = 1.495978707e11; // IAU 2012 Resolution B2, metres
  Sensor css_m = css;
  css_m.reference = Eigen::Vector3d(.6 * au, 0.0, .8 * au);
  css_m.normal = Eigen::Vector3d(0.0, 0.0, 1.0);
  css_m.sensitivity = 2.0;
  css_m.saturation = 10.0;
  auto css_out =
      AttitudeSequentialSRUKF::allocate_samples(1, {"measurement_innovation"});
  State css_state{identity, zero, Matrix6::Identity() * 1e-12};
  Eigen::VectorXd css_truth(7);
  css_truth << 1, 0, 0, 0, 0, 0, 0;
  Eigen::VectorXd css_one(1);
  css_one << 1.0;
  AttitudeSequentialSRUKF::update_sample(css_state, Eigen::Matrix3d::Zero(),
                                         0.0, css_truth, css_one, {css_m},
                                         css_out, 0);
  CHECK(std::abs(css_out.at("measurement_innovation")(0, 0) - (1.0 - 1.6)) <
        1e-9);

  // 7. Fine sun sensor (code 4) and fine earth sensor (code 5).
  Sensor fss;
  fss.code = 4;
  fss.reference = Eigen::Vector3d(0.0, 0.0, 1.0);
  fss.fov = Eigen::Vector2d(0.8, 0.8);
  fss.noise_cholesky = Eigen::Matrix3d::Identity() * 1e-2;
  Eigen::VectorXd fss_readings(2);
  fss_readings << 0.05, -0.04;
  for (double alpha_val : {1.0, 0.5}) {
    const State srukf_fss = AttitudeSequentialSRUKF::step(
        {identity, zero, Matrix6::Identity() * 0.01}, Eigen::Matrix3d::Zero(),
        0.0, fss_readings, {fss}, alpha_val);
    const State ukf_fss = AttitudeSequentialUKF::step(
        {identity, zero, Matrix6::Identity() * 0.01}, Eigen::Matrix3d::Zero(),
        0.0, fss_readings, {fss}, alpha_val);
    check_state_parity(srukf_fss, ukf_fss);
    CHECK(srukf_fss.covariance(0, 0) < 0.01);
    CHECK(srukf_fss.covariance(1, 1) < 0.01);
  }

  // Wide prior: sigma points reach 118 deg (Sun) and 77 deg (Earth) off
  // boresight, outside the +-60 deg fields of view. Both readings exist, so
  // both must be fused. Expected values come from an independent numpy UKF
  // (textbook scaled unscented transform on the plain atan2 angle model), not
  // from any GenADCS backend.
  const double fov60 = 1.0471975511965976;
  Sensor wide_fss;
  wide_fss.code = 4;
  wide_fss.reference =
      Eigen::Vector3d(0.282216260515, 0.188144173677, 0.940720868384);
  wide_fss.fov = Eigen::Vector2d(fov60, fov60);
  wide_fss.bias = Eigen::Vector3d(0.002, -0.001, 0.0);
  wide_fss.noise_cholesky = Eigen::Matrix3d::Identity() * 1e-3;
  Sensor wide_fes;
  wide_fes.code = 5;
  wide_fes.orientation =
      Eigen::Vector4d(0.7071067811865476, 0.0, -0.7071067811865475, 0.0);
  wide_fes.reference =
      Eigen::Vector3d(0.960030721475, -0.240007680369, 0.144004608221);
  wide_fes.fov = Eigen::Vector2d(fov60, fov60);
  wide_fes.noise_cholesky = Eigen::Matrix3d::Identity() * 2e-3;
  wide_fes.offset = 2;
  Eigen::VectorXd wide_readings(4);
  wide_readings << 0.201171, 0.157416, -0.215663, -0.196876;
  Matrix6 wide_p = Matrix6::Zero();
  wide_p.diagonal() << 0.25, 0.25, 0.25, 1e-4, 1e-4, 1e-4;
  const State wide_fov_prior{
      Eigen::Vector4d(0.986159102054, -0.124427058713, 0.0867680470827,
                      -0.0669286074935),
      Eigen::Vector3d(0.01, -0.02, 0.005), wide_p};
  const Eigen::Matrix3d wide_psd = Eigen::Matrix3d::Identity() * 1e-8;
  const State wide_fused = AttitudeSequentialSRUKF::step(
      wide_fov_prior, wide_psd, 1.0, wide_readings, {wide_fss, wide_fes}, 1.0,
      2.0, 0.0, false); // pinned for alpha = 1, beta = 2, kappa = 0, no underweighting
  Matrix6 wide_p_ref;
  wide_p_ref <<
      0.0659937892881, -0.00140022725783, 0.0134183954085,
      -2.67375697591e-05, 2.11528106564e-06, -3.15470644055e-06,
      -0.00140022725783, 0.0151397991706, -0.0070067173922,
      3.81628595038e-07, -5.84354144042e-06, 3.26487955263e-06,
      0.0134183954085, -0.0070067173922, 0.0144963389347,
      -5.67013023573e-06, 2.72849984422e-06, -5.56000061599e-06,
      -2.67375697591e-05, 3.81628595038e-07, -5.67013023573e-06,
      9.99808598879e-05, -7.74957803288e-10, 1.36462149663e-09,
      2.11528106564e-06, -5.84354144042e-06, 2.72849984422e-06,
      -7.74957803288e-10, 9.99723145224e-05, -1.2160182754e-09,
      -3.15470644055e-06, 3.26487955263e-06, -5.56000061599e-06,
      1.36462149663e-09, -1.2160182754e-09, 9.99722336156e-05;
  const Eigen::Vector4d wide_q_ref(0.999245334269, -0.0388094642009,
                                   -0.0013624890341, 0.000855017320248);
  const Eigen::Vector3d wide_w_ref(0.00992688176811, -0.0199234265256,
                                   0.0049407856705);
  CHECK((wide_fused.quaternion - wide_q_ref).norm() < 1e-9);
  CHECK((wide_fused.rate - wide_w_ref).norm() < 1e-9);
  CHECK((wide_fused.covariance - wide_p_ref).norm() < 1e-9);

  // Underweighting on (last argument): the computed second-order covariance
  // is added to R. A numpy filter adds to each fine sensor's R the cross terms
  // of (1/2) tr(H_a P H_b P), from second differences of the atan2 angles
  // half-way between its own sigma points; here tr(R + B) / tr(R) is 2.2e4
  // (Sun) and 1.8e3 (Earth).
  const State wide_under = AttitudeSequentialSRUKF::step(
      wide_fov_prior, wide_psd, 1.0, wide_readings, {wide_fss, wide_fes}, 1.0,
      2.0, 0.0, true);
  Matrix6 wide_under_p_ref;
  wide_under_p_ref <<
      0.0785543632304, 0.0023690442545, 0.0173683569197,
      -3.19838743723e-05, 8.25529551221e-07, -4.19748684181e-06,
      0.0023690442545, 0.0235476658829, -0.00540934835285,
      -1.39751125472e-06, -9.14900974804e-06, 2.98435423719e-06,
      0.0173683569197, -0.00540934835285, 0.0179562887824,
      -7.41120087255e-06, 2.12844578656e-06, -6.7410813146e-06,
      -3.19838743723e-05, -1.39751125472e-06, -7.41120087255e-06,
      9.99830597977e-05, -1.53011126288e-10, 1.8303821711e-09,
      8.25529551221e-07, -9.14900974804e-06, 2.12844578656e-06,
      -1.53011126288e-10, 9.9973617019e-05, -1.11100219079e-09,
      -4.19748684181e-06, 2.98435423719e-06, -6.7410813146e-06,
      1.8303821711e-09, -1.11100219079e-09, 9.99726529924e-05;
  const Eigen::Vector4d wide_under_q_ref(0.998970939247, -0.0453125246459,
                                         -0.000841656883151, -0.00176897269525);
  const Eigen::Vector3d wide_under_w_ref(0.0099322390671, -0.0199239779408,
                                         0.00494249291224);
  CHECK((wide_under.quaternion - wide_under_q_ref).norm() < 1e-9);
  CHECK((wide_under.rate - wide_under_w_ref).norm() < 1e-9);
  CHECK((wide_under.covariance - wide_under_p_ref).norm() < 1e-9);

  // Small prior (1 mrad attitude, 10 mrad after the prediction): the added
  // term equals the Hessian form of the second-order covariance, which the
  // numpy filter computes from a numerical Hessian of the angles at the
  // estimate. Without underweighting the quaternion is 9e-6 away.
  Matrix6 small_p = Matrix6::Zero();
  small_p.diagonal() << 1e-6, 1e-6, 1e-6, 1e-4, 1e-4, 1e-4;
  const State small_prior{wide_fov_prior.quaternion, wide_fov_prior.rate,
                          small_p};
  const State small_under = AttitudeSequentialSRUKF::step(
      small_prior, wide_psd, 1.0, wide_readings, {wide_fss, wide_fes}, 1.0, 2.0,
      0.0, true);
  const State small_plain = AttitudeSequentialSRUKF::step(
      small_prior, wide_psd, 1.0, wide_readings, {wide_fss, wide_fes}, 1.0, 2.0,
      0.0, false);
  Matrix6 small_under_p_ref;
  small_under_p_ref <<
      1.32042408631e-06, 4.12128421959e-07, 1.28899741611e-06,
      -1.48899244869e-06, -4.49039001054e-07, -1.0606398107e-06,
      4.12128421959e-07, 9.21981265524e-07, 6.53532954376e-07,
      -5.58518788122e-07, -9.50270713875e-07, -4.67929468077e-07,
      1.28899741611e-06, 6.53532954376e-07, 3.4276882374e-06,
      -1.73630496113e-06, -9.60998093073e-07, -3.12754269031e-06,
      -1.48899244869e-06, -5.58518788122e-07, -1.73630496113e-06,
      2.71430906722e-06, 6.3436490234e-07, 1.46030923412e-06,
      -4.49039001054e-07, -9.50270713875e-07, -9.60998093073e-07,
      6.3436490234e-07, 2.00731159363e-06, 7.61379154414e-07,
      -1.0606398107e-06, -4.67929468077e-07, -3.12754269031e-06,
      1.46030923412e-06, 7.61379154414e-07, 3.87767803028e-06;
  const Eigen::Vector4d small_under_q_ref(0.999449586312, 0.0154173703082,
                                          -0.0262229585777, 0.0132357680574);
  const Eigen::Vector3d small_under_w_ref(-0.277511166945, 0.223745064578,
                                          -0.163204739101);
  CHECK((small_under.quaternion - small_under_q_ref).norm() < 2e-8);
  CHECK((small_under.rate - small_under_w_ref).norm() < 2e-8);
  CHECK((small_under.covariance - small_under_p_ref).norm() < 1e-11);
  CHECK((small_plain.quaternion - small_under_q_ref).norm() > 1e-6);

  // The switch is on by default and stored on the estimator.
  CHECK(AttitudeSequentialSRUKF(identity, zero, Matrix6::Identity(),
               Eigen::Matrix3d::Identity())
             .fine_sensor_underweighting);
  CHECK(!AttitudeSequentialSRUKF(identity, zero, Matrix6::Identity(),
              Eigen::Matrix3d::Identity(), 1.0, 2.0, 0.0, {}, false)
            .fine_sensor_underweighting);

  // The reading is the gate: without fine readings the step is a prediction.
  const State wide_missing = AttitudeSequentialSRUKF::step(
      wide_fov_prior, wide_psd, 1.0, Eigen::VectorXd::Constant(4, nan),
      {wide_fss, wide_fes});
  const State wide_predicted =
      AttitudeSequentialSRUKF::predict(wide_fov_prior, wide_psd, 1.0);
  CHECK((wide_missing.quaternion - wide_predicted.quaternion).norm() < 1e-13);
  CHECK((wide_missing.covariance - wide_predicted.covariance).norm() < 1e-13);

  // Out-of-range reading offset throws.
  expect_invalid([&]() {
    Sensor bad = gyro;
    bad.offset = 1;
    return AttitudeSequentialSRUKF::step(state, Eigen::Matrix3d::Zero(), 0.0,
                                         gyro_readings, {bad});
  });

  // 8. Trajectory sampling & all diagnostic fields, plus parity with UKF.
  for (double alpha_val : {1.0, 0.5}) {
    const AttitudeSequentialSRUKF estimator(
        identity, zero, Matrix6::Identity(), Eigen::Matrix3d::Zero(),
        alpha_val, 2.0, 0.0);
    const AttitudeSequentialUKF ukf_estimator(
        identity, zero, Matrix6::Identity(), Eigen::Matrix3d::Zero(),
        alpha_val, 2.0, 0.0);
    Eigen::VectorXd times(3);
    times << 0.0, 0.5, 1.0;
    Eigen::MatrixXd truth = Eigen::MatrixXd::Zero(3, 7);
    truth.col(0).setOnes();
    Eigen::MatrixXd samples = Eigen::MatrixXd::Zero(3, 3);
    samples(0, 0) = 1.0;
    samples.row(2).setConstant(nan);

    const std::set<std::string> fields{
        "estimated_attitude", "estimated_rate", "estimated_covariance",
        "estimated_attitude_covariance", "estimated_rate_covariance",
        "measurement_innovation", "measurement_innovation_covariance",
        "normalized_innovation_squared", "normalized_estimation_error_squared",
        "measurement_residual", "kalman_gain"};
    const auto diag = AttitudeSequentialSRUKF::sample(
        estimator, times, truth, samples, {gyro}, 1.0, fields);
    const auto ukf_diag = AttitudeSequentialUKF::sample(
        ukf_estimator, times, truth, samples, {gyro}, 1.0, fields);
    CHECK(diag.at("estimated_attitude").cols() == 4);
    CHECK(diag.at("estimated_covariance").cols() == 36);
    CHECK(std::abs(diag.at("estimated_rate")(0, 0) - 0.5) < 1e-11);
    CHECK(std::abs(diag.at("measurement_innovation_covariance")(0, 0) - 2.0) <
          1e-11);
    CHECK(std::abs(diag.at("normalized_innovation_squared")(0, 0) - 0.5) <
          1e-11);
    CHECK(std::abs(diag.at("normalized_estimation_error_squared")(0, 0) - 0.5) <
          1e-11);
    CHECK(std::abs(diag.at("measurement_residual")(0, 0) - 0.5) < 1e-11);
    CHECK(std::abs(diag.at("kalman_gain")(0, 9) - 0.5) < 1e-11);
    CHECK(std::isnan(diag.at("estimated_rate")(1, 0)));
    CHECK(std::isnan(diag.at("measurement_residual")(2, 0)));
    CHECK(std::abs(diag.at("estimated_rate")(2, 0) - 0.5) < 1e-11);
    CHECK((diag.at("estimated_covariance").row(0) -
           ukf_diag.at("estimated_covariance").row(0))
              .norm() < 1e-10);
    CHECK((diag.at("estimated_covariance").row(2) -
           ukf_diag.at("estimated_covariance").row(2))
              .norm() < 1e-10);
  }

  return 0;
}
