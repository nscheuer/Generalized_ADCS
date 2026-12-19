#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_mekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_srukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_ukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_process.hpp"
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>

using namespace omni::hardware::estimator;

namespace {

template <typename Fn> void expect_invalid_arg(Fn &&fn) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
}

} // namespace

int main() {
  const Eigen::Vector4d q(1.0, 0.0, 0.0, 0.0);
  const Eigen::Vector3d w = Eigen::Vector3d::Zero();
  const Eigen::Matrix3d accel_psd = Eigen::Matrix3d::Identity() * 1e-5;
  const Eigen::Matrix3d nom_j = Eigen::Matrix3d::Identity();
  const Eigen::Vector3d zero3 = Eigen::Vector3d::Zero();
  const Eigen::Vector3d nan3 = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());

  const AugmentedLayout::Packed wire{3, 1, 3, 1, 9, 1, 12, 15};
  const AugmentedLayout decoded(wire);
  CHECK(decoded.n_bias == 3 && decoded.n_aug == 15);
  CHECK(decoded.estimate_inertia && decoded.idx_inertia == 3);
  CHECK(decoded.estimate_residual_dipole && decoded.idx_dipole == 9);
  CHECK(decoded.estimate_external_torque && decoded.idx_torque == 12);
  CHECK(decoded.packed() == wire);

  const Eigen::VectorXd aug0(0);
  const Eigen::VectorXd aug_psd0(0);
  const std::array<Eigen::Index, 8> meta0{0, 0, 0, 0, 0, 0, 0, 0};
  const Eigen::MatrixXd p6 = Eigen::MatrixXd::Identity(6, 6) * 0.1;

  Sensor gyro;
  gyro.code = 0;
  gyro.offset = 0;
  gyro.enabled = true;
  gyro.noise_cholesky = Eigen::Matrix3d::Identity() * 1e-3;
  const std::vector<Sensor> sensors{gyro};
  const Eigen::VectorXd readings = Eigen::VectorXd::Zero(3);
  const Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2> empty_map(0, 2);

  // 1. Non-square covariance p, p < 6x6, p != 6 + n_aug
  const Eigen::MatrixXd p_nonsquare = Eigen::MatrixXd::Identity(6, 7);
  const Eigen::MatrixXd p_small = Eigen::MatrixXd::Identity(5, 5);
  const Eigen::MatrixXd p_mismatch = Eigen::MatrixXd::Identity(9, 9);
  const Eigen::VectorXd aug3 = Eigen::VectorXd::Zero(3);
  const Eigen::VectorXd aug_psd3 = Eigen::VectorXd::Zero(3);
  const std::array<Eigen::Index, 8> meta3{3, 0, 3, 0, 3, 0, 3, 3};

  for (const Eigen::MatrixXd &bad_p : {p_nonsquare, p_small, p_mismatch}) {
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeMEKF::predict_augmented(q, w, aug0, bad_p, accel_psd, aug_psd0, meta0,
                                                     nom_j, zero3, zero3, nan3, 0.1);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeMEKF::predict_augmented(q, w, aug0, bad_p, accel_psd, aug_psd0, meta0,
                                                     nom_j, zero3, zero3, nan3, 0.0);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeUKF::predict_augmented_ukf(q, w, aug0, bad_p, accel_psd, aug_psd0,
                                                        meta0, nom_j, zero3, zero3, nan3, 0.1);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeUKF::predict_augmented_ukf(q, w, aug0, bad_p, accel_psd, aug_psd0,
                                                        meta0, nom_j, zero3, zero3, nan3, 0.0);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeSRUKF::predict_augmented_srukf(q, w, aug0, bad_p, accel_psd, aug_psd0,
                                                            meta0, nom_j, zero3, zero3, nan3, 0.1);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeSRUKF::predict_augmented_srukf(q, w, aug0, bad_p, accel_psd, aug_psd0,
                                                            meta0, nom_j, zero3, zero3, nan3, 0.0);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeMEKF::step_augmented(q, w, aug0, bad_p, accel_psd, aug_psd0, meta0,
                                                  empty_map, nom_j, zero3, zero3, 0.1, readings,
                                                  sensors);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeUKF::step_augmented_ukf(q, w, aug0, bad_p, accel_psd, aug_psd0, meta0,
                                                     empty_map, nom_j, zero3, zero3, 0.1, readings,
                                                     sensors);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeSRUKF::step_augmented_srukf(q, w, aug0, bad_p, accel_psd, aug_psd0,
                                                         meta0, empty_map, nom_j, zero3, zero3, 0.1,
                                                         readings, sensors);
    });
  }

  // 2. aug_psd size mismatch and negative values
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::predict_augmented(q, w, aug0, p6, accel_psd, aug_psd3, meta0,
                                                   nom_j, zero3, zero3, nan3, 0.1);
  });
  expect_invalid_arg([&] {
    Eigen::VectorXd neg_psd = Eigen::VectorXd::Constant(3, -1e-6);
    (void)AugmentedAttitudeUKF::predict_augmented_ukf(q, w, aug3, Eigen::MatrixXd::Identity(9, 9),
                                                      accel_psd, neg_psd, meta3, nom_j, zero3,
                                                      zero3, nan3, 0.1);
  });

  // 3. Out-of-bounds aug_meta indices / invalid flags / aug_meta[7] mismatch
  const std::array<Eigen::Index, 8> bad_inertia_meta{0, 1, 0, 0, 0, 0, 0, 0};
  const std::array<Eigen::Index, 8> bad_dipole_meta{0, 0, 0, 1, 0, 0, 0, 0};
  const std::array<Eigen::Index, 8> bad_torque_meta{0, 0, 0, 0, 0, 1, 0, 0};
  const std::array<Eigen::Index, 8> bad_flag_meta{0, 2, 0, 0, 0, 0, 0, 0};
  const std::array<Eigen::Index, 8> bad_total_meta{0, 0, 0, 0, 0, 0, 0, 3};
  for (const auto &bad_meta :
       {bad_inertia_meta, bad_dipole_meta, bad_torque_meta, bad_flag_meta, bad_total_meta}) {
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeMEKF::predict_augmented(q, w, aug0, p6, accel_psd, aug_psd0, bad_meta,
                                                     nom_j, zero3, zero3, nan3, 0.1);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeUKF::predict_augmented_ukf(q, w, aug0, p6, accel_psd, aug_psd0,
                                                        bad_meta, nom_j, zero3, zero3, nan3, 0.1);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeSRUKF::predict_augmented_srukf(
          q, w, aug0, p6, accel_psd, aug_psd0, bad_meta, nom_j, zero3, zero3, nan3, 0.1);
    });
  }

  // All offsets are in range, but the physical state blocks overlap.
  const Eigen::VectorXd aug9 = Eigen::VectorXd::Zero(9);
  const Eigen::MatrixXd p15 = Eigen::MatrixXd::Identity(15, 15);
  for (const std::array<Eigen::Index, 8> &overlap :
       {std::array<Eigen::Index, 8>{3, 0, 3, 0, 3, 1, 0, 9},
        std::array<Eigen::Index, 8>{0, 1, 0, 1, 5, 0, 8, 9},
        std::array<Eigen::Index, 8>{0, 1, 3, 0, 0, 1, 1, 9}}) {
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeMEKF::predict_augmented(q, w, aug9, p15, accel_psd, aug9, overlap,
                                                     nom_j, zero3, zero3, nan3, 0.0);
    });
  }

  // 4. correct_augmented dimension mismatches (residual, h, r_cov, p)
  const Eigen::VectorXd res3 = Eigen::VectorXd::Zero(3);
  const Eigen::MatrixXd h36 = Eigen::MatrixXd::Identity(3, 6);
  const Eigen::MatrixXd r33 = Eigen::MatrixXd::Identity(3, 3) * 1e-4;

  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(q, w, aug0, p_nonsquare, res3, h36, r33);
  });
  expect_invalid_arg(
      [&] { (void)AugmentedAttitudeMEKF::correct_augmented(q, w, aug0, p_small, res3, h36, r33); });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(q, w, aug0, p_mismatch, res3, h36, r33);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(q, w, aug0, p6, Eigen::VectorXd(0),
                                                   Eigen::MatrixXd(0, 6), Eigen::MatrixXd(0, 0));
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(q, w, aug0, p6, res3,
                                                   Eigen::MatrixXd::Identity(2, 6), r33);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(q, w, aug0, p6, res3,
                                                   Eigen::MatrixXd::Identity(3, 9), r33);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(q, w, aug0, p6, res3, h36,
                                                   Eigen::MatrixXd::Identity(2, 2));
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(q, w, aug0, p6, res3, h36,
                                                   Eigen::MatrixXd::Identity(3, 4));
  });

  // 5. Out-of-bounds sensor_bias_map in step_augmented*
  Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2> bad_bias_map(1, 2);
  bad_bias_map << 0, 3;
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::step_augmented(q, w, aug0, p6, accel_psd, aug_psd0, meta0,
                                                bad_bias_map, nom_j, zero3, zero3, 0.1, readings,
                                                sensors);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeUKF::step_augmented_ukf(q, w, aug0, p6, accel_psd, aug_psd0, meta0,
                                                   bad_bias_map, nom_j, zero3, zero3, 0.1, readings,
                                                   sensors);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeSRUKF::step_augmented_srukf(q, w, aug0, p6, accel_psd, aug_psd0, meta0,
                                                       bad_bias_map, nom_j, zero3, zero3, 0.1,
                                                       readings, sensors);
  });

  // 6. Invalid quaternion / non-finite rate / invalid UKF params
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::predict_augmented(Eigen::Vector4d::Zero(), w, aug0, p6, accel_psd,
                                                   aug_psd0, meta0, nom_j, zero3, zero3, nan3, 0.0);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeUKF::predict_augmented_ukf(
        q, w, aug0, p6, accel_psd, aug_psd0, meta0, nom_j, zero3, zero3, nan3, 0.0, 0.0, 2.0, 0.0);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeSRUKF::predict_augmented_srukf(
        q, w, aug0, p6, accel_psd, aug_psd0, meta0, nom_j, zero3, zero3, nan3, 0.0, 1.0, 2.0, -6.0);
  });

  // 7. The standalone samplers record the whole augmented covariance. The
  // t = 0 sample has no time step and no reading, so it must equal P0.
  {
    Eigen::MatrixXd p9 = Eigen::MatrixXd::Zero(9, 9);
    for (int i = 0; i < 9; ++i) {
      p9(i, i) = 0.01 * (i + 1);
    }
    p9(0, 8) = 0.001;
    p9(8, 0) = 0.001;
    const Eigen::VectorXd times = Eigen::VectorXd::Zero(1);
    Eigen::MatrixXd truth = Eigen::MatrixXd::Zero(1, 7);
    truth(0, 0) = 1.0;
    const Eigen::MatrixXd no_readings(1, 0);
    const std::vector<Sensor> no_sensors;
    const std::set<std::string> fields{"estimated_covariance"};
    const Eigen::Matrix<double, 6, 1> zero6 = Eigen::Matrix<double, 6, 1>::Zero();
    const Eigen::Vector3d torque_psd = Eigen::Vector3d::Constant(1e-9);
    auto check_p0 = [&](const std::map<std::string, Eigen::MatrixXd> &out) {
      const Eigen::MatrixXd &cov = out.at("estimated_covariance");
      CHECK(cov.rows() == 1);
      CHECK(cov.cols() == 81);
      if (cov.cols() == 81) {
        for (int i = 0; i < 9; ++i) {
          for (int j = 0; j < 9; ++j) {
            CHECK(std::abs(cov(0, 9 * i + j) - p9(i, j)) < 1e-15);
          }
        }
      }
    };
    const AugmentedAttitudeMEKF mekf(q, w, p9, accel_psd, true, 0.0, Eigen::VectorXd(),
                                     std::nullopt, false, std::nullopt, zero6, false, std::nullopt,
                                     zero3, true, std::nullopt, torque_psd, nom_j);
    check_p0(AugmentedAttitudeMEKF::sample_augmented_mekf(mekf, times, truth, no_readings,
                                                          no_sensors, 1.0, fields));
    const AugmentedAttitudeUKF ukf(q, w, p9, accel_psd, true, 0.0, Eigen::VectorXd(), std::nullopt,
                                   false, std::nullopt, zero6, false, std::nullopt, zero3, true,
                                   std::nullopt, torque_psd, nom_j);
    check_p0(AugmentedAttitudeUKF::sample_augmented_ukf(ukf, times, truth, no_readings, no_sensors,
                                                        1.0, fields));
    const AugmentedAttitudeSRUKF srukf(q, w, p9, accel_psd, true, 0.0, Eigen::VectorXd(),
                                       std::nullopt, false, std::nullopt, zero6, false,
                                       std::nullopt, zero3, true, std::nullopt, torque_psd, nom_j);
    check_p0(AugmentedAttitudeSRUKF::sample_augmented_srukf(srukf, times, truth, no_readings,
                                                            no_sensors, 1.0, fields));
  }

  // With torque along a principal axis, the x rate after 0.25 s at
  // 4 N m from rest is 1/Jxx. Test fixed and estimated inertia separately.
  {
    const Eigen::Vector3d torque(4.0, 0.0, 0.0);
    const Eigen::Matrix3d fixed = 4.0 * nom_j;
    const std::array<Eigen::Index, 8> torque_meta{0, 0, 0, 0, 0, 1, 0, 3};
    const std::array<Eigen::Index, 8> inertia_meta{0, 1, 0, 0, 6, 0, 6, 6};
    Eigen::VectorXd inertia(6);
    inertia << 2.0, 3.0, 3.0, 0.0, 0.0, 0.0;
    Eigen::MatrixXd p = Eigen::MatrixXd::Identity(12, 12) * 1e-16;
    p(6, 6) = 1.0 / 12.0;
    // Default sigma spread sqrt(3) gives Jxx = 2 +/- 0.5. Each displaced
    // point has weight 1/6. All other points have combined weight 2/3.
    const double expected = (1.0 / 1.5 + 1.0 / 2.5) / 6.0 + (2.0 / 3.0) / 2.0;
    for (auto predict : {&AugmentedAttitudeUKF::predict_augmented_ukf,
                         &AugmentedAttitudeSRUKF::predict_augmented_srukf}) {
      const auto known =
          predict(q, w, aug3, Eigen::MatrixXd::Identity(9, 9) * 1e-16, accel_psd, aug_psd3,
                  torque_meta, fixed, torque, zero3, nan3, 0.25, 1.0, 2.0, std::nullopt, nullptr);
      CHECK(std::abs(known.rate[0] - 0.25) < 1e-12);
      const auto estimated =
          predict(q, w, inertia, p, accel_psd, Eigen::VectorXd::Zero(6), inertia_meta, fixed,
                  torque, zero3, nan3, 0.25, 1.0, 2.0, std::nullopt, nullptr);
      CHECK(std::abs(estimated.rate[0] - expected) < 1e-12);
    }
  }

  // 8. A star tracker has no bias states, so estimate_bias on it is rejected
  // instead of being ignored. A gyroscope still gets its three states.
  {
    Sensor tracker;
    tracker.code = 2;
    tracker.estimate_bias = true;
    Sensor biased_gyro = gyro;
    biased_gyro.estimate_bias = true;
    const AugmentedAttitudeMEKF mekf(q, w, p6, accel_psd);
    const AugmentedAttitudeUKF ukf(q, w, p6, accel_psd);
    const AugmentedAttitudeSRUKF srukf(q, w, p6, accel_psd);
    expect_invalid_arg([&] { (void)mekf.build_augmented_config({tracker}); });
    expect_invalid_arg([&] { (void)ukf.build_augmented_config({tracker}); });
    expect_invalid_arg([&] { (void)srukf.build_augmented_config({tracker}); });
    const Eigen::MatrixXd p9 = Eigen::MatrixXd::Identity(9, 9) * 0.1;
    const AugmentedAttitudeMEKF mekf9(q, w, p9, accel_psd);
    const AugmentedAttitudeUKF ukf9(q, w, p9, accel_psd);
    const AugmentedAttitudeSRUKF srukf9(q, w, p9, accel_psd);
    CHECK(mekf9.build_augmented_config({biased_gyro}).aug_meta.n_bias == 3);
    CHECK(ukf9.build_augmented_config({biased_gyro}).aug_meta.n_bias == 3);
    CHECK(srukf9.build_augmented_config({biased_gyro}).aug_meta.n_bias == 3);
  }

  // 9. With estimate_inertia=true, raw motor commands subtract rotor spin-axis
  // inertia while observed impulse with zeroed wheel_inertias matches.
  {
    Eigen::VectorXd state(6);
    state << 0.05, 0.06, 0.07, 0.0, 0.0, 0.0;
    const AugmentedProcess::Layout layout{AugmentedLayout::Packed{0, 1, 0, 0, 0, 0, 0}};
    Eigen::MatrixXd wheel_axes(1, 3);
    wheel_axes << 1.0, 0.0, 0.0;
    ProcessEnvironment env = ProcessEnvironment::Constant(std::numeric_limits<double>::quiet_NaN());
    env.segment<3>(14).setZero();
    const double expected = 0.001 / (0.05 - 0.003);

    ProcessModel model_raw(0, Eigen::Matrix3d::Identity(), wheel_axes,
                           (Eigen::VectorXd(1) << 0.003).finished(), Eigen::MatrixXd(0, 3),
                           Eigen::VectorXd::Zero(1));
    ProcessInputs inputs_raw{(Eigen::VectorXd(1) << 0.001).finished(), Eigen::VectorXd::Zero(1),
                             env, env};
    AugmentedProcess proc_raw(model_raw, inputs_raw, layout);
    const Eigen::Vector3d w_raw = proc_raw.predict(q, Eigen::Vector3d::Zero(), state, 1.0).second;
    CHECK(std::abs(w_raw[0] - expected) < 1e-13);
    CHECK(std::abs(w_raw[1]) < 1e-13);
    CHECK(std::abs(w_raw[2]) < 1e-13);

    ProcessModel model_imp(0, Eigen::Matrix3d::Identity(), wheel_axes, Eigen::VectorXd::Zero(1),
                           Eigen::MatrixXd(0, 3), Eigen::VectorXd::Zero(1));
    ProcessInputs inputs_imp{(Eigen::VectorXd(1) << 0.001 * 50.0 / 47.0).finished(),
                             Eigen::VectorXd::Zero(1), env, env};
    AugmentedProcess proc_imp(model_imp, inputs_imp, layout);
    const Eigen::Vector3d w_imp = proc_imp.predict(q, Eigen::Vector3d::Zero(), state, 1.0).second;
    CHECK(std::abs(w_imp[0] - expected) < 1e-13);
  }

  return 0;
}
