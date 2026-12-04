#include "../../check.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_mekf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_srukf.hpp"
#include "hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_ukf.hpp"
#include <array>
#include <limits>
#include <stdexcept>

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
  const Eigen::Vector3d nan3 =
      Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());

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
      (void)AugmentedAttitudeMEKF::predict_augmented(
          q, w, aug0, bad_p, accel_psd, aug_psd0, meta0, nom_j, zero3, zero3,
          nan3, 0.1);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeMEKF::predict_augmented(
          q, w, aug0, bad_p, accel_psd, aug_psd0, meta0, nom_j, zero3, zero3,
          nan3, 0.0);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeUKF::predict_augmented_ukf(
          q, w, aug0, bad_p, accel_psd, aug_psd0, meta0, nom_j, zero3, zero3,
          nan3, 0.1);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeUKF::predict_augmented_ukf(
          q, w, aug0, bad_p, accel_psd, aug_psd0, meta0, nom_j, zero3, zero3,
          nan3, 0.0);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeSRUKF::predict_augmented_srukf(
          q, w, aug0, bad_p, accel_psd, aug_psd0, meta0, nom_j, zero3, zero3,
          nan3, 0.1);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeSRUKF::predict_augmented_srukf(
          q, w, aug0, bad_p, accel_psd, aug_psd0, meta0, nom_j, zero3, zero3,
          nan3, 0.0);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeMEKF::step_augmented(
          q, w, aug0, bad_p, accel_psd, aug_psd0, meta0, empty_map, nom_j,
          zero3, zero3, 0.1, readings, sensors);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeUKF::step_augmented_ukf(
          q, w, aug0, bad_p, accel_psd, aug_psd0, meta0, empty_map, nom_j,
          zero3, zero3, 0.1, readings, sensors);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeSRUKF::step_augmented_srukf(
          q, w, aug0, bad_p, accel_psd, aug_psd0, meta0, empty_map, nom_j,
          zero3, zero3, 0.1, readings, sensors);
    });
  }

  // 2. aug_psd size mismatch and negative values
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::predict_augmented(
        q, w, aug0, p6, accel_psd, aug_psd3, meta0, nom_j, zero3, zero3, nan3,
        0.1);
  });
  expect_invalid_arg([&] {
    Eigen::VectorXd neg_psd = Eigen::VectorXd::Constant(3, -1e-6);
    (void)AugmentedAttitudeUKF::predict_augmented_ukf(
        q, w, aug3, Eigen::MatrixXd::Identity(9, 9), accel_psd, neg_psd, meta3,
        nom_j, zero3, zero3, nan3, 0.1);
  });

  // 3. Out-of-bounds aug_meta indices / invalid flags / aug_meta[7] mismatch
  const std::array<Eigen::Index, 8> bad_inertia_meta{0, 1, 0, 0, 0, 0, 0, 0};
  const std::array<Eigen::Index, 8> bad_dipole_meta{0, 0, 0, 1, 0, 0, 0, 0};
  const std::array<Eigen::Index, 8> bad_torque_meta{0, 0, 0, 0, 0, 1, 0, 0};
  const std::array<Eigen::Index, 8> bad_flag_meta{0, 2, 0, 0, 0, 0, 0, 0};
  const std::array<Eigen::Index, 8> bad_total_meta{0, 0, 0, 0, 0, 0, 0, 3};
  for (const auto &bad_meta : {bad_inertia_meta, bad_dipole_meta,
                               bad_torque_meta, bad_flag_meta, bad_total_meta}) {
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeMEKF::predict_augmented(
          q, w, aug0, p6, accel_psd, aug_psd0, bad_meta, nom_j, zero3, zero3,
          nan3, 0.1);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeUKF::predict_augmented_ukf(
          q, w, aug0, p6, accel_psd, aug_psd0, bad_meta, nom_j, zero3, zero3,
          nan3, 0.1);
    });
    expect_invalid_arg([&] {
      (void)AugmentedAttitudeSRUKF::predict_augmented_srukf(
          q, w, aug0, p6, accel_psd, aug_psd0, bad_meta, nom_j, zero3, zero3,
          nan3, 0.1);
    });
  }

  // 4. correct_augmented dimension mismatches (residual, h, r_cov, p)
  const Eigen::VectorXd res3 = Eigen::VectorXd::Zero(3);
  const Eigen::MatrixXd h36 = Eigen::MatrixXd::Identity(3, 6);
  const Eigen::MatrixXd r33 = Eigen::MatrixXd::Identity(3, 3) * 1e-4;

  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(q, w, aug0, p_nonsquare,
                                                   res3, h36, r33);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(q, w, aug0, p_small, res3,
                                                   h36, r33);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(q, w, aug0, p_mismatch, res3,
                                                   h36, r33);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(
        q, w, aug0, p6, Eigen::VectorXd(0), Eigen::MatrixXd(0, 6),
        Eigen::MatrixXd(0, 0));
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(
        q, w, aug0, p6, res3, Eigen::MatrixXd::Identity(2, 6), r33);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(
        q, w, aug0, p6, res3, Eigen::MatrixXd::Identity(3, 9), r33);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(
        q, w, aug0, p6, res3, h36, Eigen::MatrixXd::Identity(2, 2));
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::correct_augmented(
        q, w, aug0, p6, res3, h36, Eigen::MatrixXd::Identity(3, 4));
  });

  // 5. Out-of-bounds sensor_bias_map in step_augmented*
  Eigen::Matrix<Eigen::Index, Eigen::Dynamic, 2> bad_bias_map(1, 2);
  bad_bias_map << 0, 3;
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::step_augmented(
        q, w, aug0, p6, accel_psd, aug_psd0, meta0, bad_bias_map, nom_j, zero3,
        zero3, 0.1, readings, sensors);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeUKF::step_augmented_ukf(
        q, w, aug0, p6, accel_psd, aug_psd0, meta0, bad_bias_map, nom_j, zero3,
        zero3, 0.1, readings, sensors);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeSRUKF::step_augmented_srukf(
        q, w, aug0, p6, accel_psd, aug_psd0, meta0, bad_bias_map, nom_j, zero3,
        zero3, 0.1, readings, sensors);
  });

  // 6. Invalid quaternion / non-finite rate / invalid UKF params
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeMEKF::predict_augmented(
        Eigen::Vector4d::Zero(), w, aug0, p6, accel_psd, aug_psd0, meta0,
        nom_j, zero3, zero3, nan3, 0.0);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeUKF::predict_augmented_ukf(
        q, w, aug0, p6, accel_psd, aug_psd0, meta0, nom_j, zero3, zero3, nan3,
        0.0, 0.0, 2.0, 0.0);
  });
  expect_invalid_arg([&] {
    (void)AugmentedAttitudeSRUKF::predict_augmented_srukf(
        q, w, aug0, p6, accel_psd, aug_psd0, meta0, nom_j, zero3, zero3, nan3,
        0.0, 1.0, 2.0, -6.0);
  });

  return 0;
}
