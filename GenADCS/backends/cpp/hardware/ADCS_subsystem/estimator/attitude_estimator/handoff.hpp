#pragma once
// Hand an attitude estimate from one estimator to another.
//
// AttitudeEstimate holds a quaternion (scalar-first Hamilton, inertial to
// body) and an ordered list of named blocks with their means and one joint
// covariance, including cross terms. The attitude block is the left
// (body-frame) rotation-vector error of the multiplicative EKF (Markley 2003):
//   q_true = Exp(dtheta) (x) q_hat,  Exp(v) = [cos(|v|/2), sin(|v|/2) v/|v|].
// AttitudeEKF converts its 7x7 quaternion covariance at the mean with
// J(q) = 2[-q_v, q0 I + [q_v]x] (export) and G(q) = 1/2[-q_v^T; q0 I - [q_v]x]
// (import), J G = I.
//
// Import rules: blocks in both are copied with their cross terms; blocks only
// the target has keep the target's mean and covariance with zero
// cross-covariance to the copied blocks; blocks only the estimate has are
// dropped.
#include "attitude_batched_ukf.hpp"
#include "attitude_ekf.hpp"
#include "attitude_sequential_srukf.hpp"
#include "attitude_sequential_ukf.hpp"
#include "augmented_attitude_mekf.hpp"
#include "augmented_attitude_srukf.hpp"
#include "augmented_attitude_ukf.hpp"
#include <string>
#include <utility>
#include <vector>

namespace omni::hardware::estimator {

// Codes 6 and above are reserved for future blocks (wheel momentum, orbit).
enum class EstimateBlockKind : int {
  Attitude = 0,
  Rate = 1,
  SensorBias = 2,
  Inertia = 3,
  ResidualDipole = 4,
  ExternalTorque = 5,
};

struct EstimateBlock {
  EstimateBlockKind kind = EstimateBlockKind::Attitude;
  // Position of the sensor in the ADCS sensor list for SensorBias, else -1.
  int id = -1;
  Eigen::Index size = 3;

  // "attitude", "rate", "sensor_bias:<i>", "inertia", "residual_dipole",
  // "external_torque".
  std::string name() const;
  static EstimateBlock from_name(const std::string &name, Eigen::Index size);
};

struct AttitudeEstimate {
  Eigen::Vector4d quaternion = Eigen::Vector4d(1.0, 0.0, 0.0, 0.0);
  std::vector<EstimateBlock> blocks;
  Eigen::VectorXd mean;
  Eigen::MatrixXd covariance;

  // Throws std::invalid_argument unless the blocks are unique with their
  // kind's size, attitude and rate are present, the attitude mean is zero,
  // and the covariance is finite, symmetric (||P - P^T||_F <= 1e-8 ||P||_F)
  // and positive semidefinite (smallest eigenvalue >= -1e-12, the rule of the
  // estimator constructors).
  void validate() const;
  Eigen::Index dimension() const;
  Eigen::Index offset(std::size_t block) const;
  std::vector<std::string> names() const;
  // Block index, or -1 when absent.
  int find(EstimateBlockKind kind, int id = -1) const;
};

struct EstimateHandoffReport {
  std::vector<std::string> copied;
  std::vector<std::string> kept;
  std::vector<std::string> dropped;
};

// Runtime-state level, used by the native loops. full_quaternion is true for
// AttitudeEKF (7x7 quaternion-and-rate covariance) and false for MEKF,
// sequential/batched UKF and SRUKF (6x6, all store P); a covariance of the
// other size throws.
AttitudeEstimate export_estimate(const State &state, bool full_quaternion);

// Keep the incoming filter's body-frame covariance at a held attitude.
void set_held_mean(AugmentedState &target, bool full_quaternion,
                   const Eigen::Vector4d &q, const Eigen::Vector3d &rate);

EstimateHandoffReport import_estimate(State &state,
                                      const AttitudeEstimate &estimate,
                                      bool full_quaternion);
AttitudeEstimate export_estimate(const AugmentedState &state,
                                 const AugmentedConfig &config);
EstimateHandoffReport import_estimate(AugmentedState &state,
                                      const AugmentedConfig &config,
                                      const AttitudeEstimate &estimate);

// The estimator switch of the simulation loops. Carries the live state
// `source` of one filter into `target`, which holds the new filter's prior,
// with the import rules above. `*_full` marks AttitudeEKF (7x7 quaternion
// covariance); `*_config` is the augmented configuration, or nullptr for a
// plain filter (empty aug_state). A source block with a non-finite
// covariance entry (a QUEST or TRIAD attitude without a solution, or their
// rate block, which the switch marks as unknown) does not carry its
// covariance: the target keeps its prior there. The quaternion and the shared block means always carry.
void carry_estimate(const AugmentedState &source, bool source_full,
                    const AugmentedConfig *source_config,
                    AugmentedState &target, bool target_full,
                    const AugmentedConfig *target_config);

// Object level: the configured initial estimate, and a new estimator with the
// same settings started from an estimate. `sensors` names the sensor bias
// blocks of augmented filters.
AttitudeEstimate export_estimate(const AttitudeEstimator &estimator);
AttitudeEstimate export_estimate(const AugmentedAttitudeMEKF &estimator,
                                 const std::vector<Sensor> &sensors = {});
AttitudeEstimate export_estimate(const AugmentedAttitudeUKF &estimator,
                                 const std::vector<Sensor> &sensors = {});
AttitudeEstimate export_estimate(const AugmentedAttitudeSRUKF &estimator,
                                 const std::vector<Sensor> &sensors = {});

std::pair<AttitudeMEKF, EstimateHandoffReport>
import_estimate(const AttitudeMEKF &estimator, const AttitudeEstimate &estimate);
std::pair<AttitudeEKF, EstimateHandoffReport>
import_estimate(const AttitudeEKF &estimator, const AttitudeEstimate &estimate);
std::pair<AttitudeSequentialUKF, EstimateHandoffReport>
import_estimate(const AttitudeSequentialUKF &estimator,
                const AttitudeEstimate &estimate);
std::pair<AttitudeBatchedUKF, EstimateHandoffReport>
import_estimate(const AttitudeBatchedUKF &estimator,
                const AttitudeEstimate &estimate);
std::pair<AttitudeSequentialSRUKF, EstimateHandoffReport>
import_estimate(const AttitudeSequentialSRUKF &estimator,
                const AttitudeEstimate &estimate);
std::pair<AugmentedAttitudeMEKF, EstimateHandoffReport>
import_estimate(const AugmentedAttitudeMEKF &estimator,
                const AttitudeEstimate &estimate,
                const std::vector<Sensor> &sensors = {});
std::pair<AugmentedAttitudeUKF, EstimateHandoffReport>
import_estimate(const AugmentedAttitudeUKF &estimator,
                const AttitudeEstimate &estimate,
                const std::vector<Sensor> &sensors = {});
std::pair<AugmentedAttitudeSRUKF, EstimateHandoffReport>
import_estimate(const AugmentedAttitudeSRUKF &estimator,
                const AttitudeEstimate &estimate,
                const std::vector<Sensor> &sensors = {});

} // namespace omni::hardware::estimator
