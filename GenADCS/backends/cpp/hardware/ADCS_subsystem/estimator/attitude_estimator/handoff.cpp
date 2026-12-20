#include "handoff.hpp"
#include "../../../../helpers/math/vector.hpp"
#include <Eigen/Eigenvalues>
#include <cmath>
#include <set>
#include <stdexcept>
#include <type_traits>

namespace omni::hardware::estimator {
namespace {

using omni::math::skew;

Eigen::Index fixed_size(EstimateBlockKind kind) {
  switch (kind) {
  case EstimateBlockKind::Inertia:
    return 6;
  case EstimateBlockKind::SensorBias:
    return -1;
  default:
    return 3;
  }
}

struct LayoutBlock {
  EstimateBlock block;
  Eigen::Index offset; // in [attitude error, rate, augmented state]
};

// Blocks of a filter state in state order.
std::vector<LayoutBlock> layout(const AugmentedConfig *config) {
  std::vector<LayoutBlock> out{
      {{EstimateBlockKind::Attitude, -1, 3}, 0},
      {{EstimateBlockKind::Rate, -1, 3}, 3}};
  if (config == nullptr) {
    return out;
  }
  const auto &map = config->sensor_bias_map;
  for (Eigen::Index i = 0; i < map.rows(); ++i) {
    if (map(i, 0) >= 0) {
      out.push_back({{EstimateBlockKind::SensorBias, static_cast<int>(i),
                      map(i, 1)},
                     6 + map(i, 0)});
    }
  }
  const auto &meta = config->aug_meta;
  if (meta.estimate_inertia != 0) {
    out.push_back({{EstimateBlockKind::Inertia, -1, 6}, 6 + meta.idx_inertia});
  }
  if (meta.estimate_residual_dipole != 0) {
    out.push_back({{EstimateBlockKind::ResidualDipole, -1, 3}, 6 + meta.idx_dipole});
  }
  if (meta.estimate_external_torque != 0) {
    out.push_back({{EstimateBlockKind::ExternalTorque, -1, 3}, 6 + meta.idx_torque});
  }
  return out;
}

// [attitude error, rate] from [quaternion, rate] at q: J(q) = 2[-qv, q0 I + [qv]x].
Eigen::Matrix<double, 6, 7> error_jacobian(const Eigen::Vector4d &q) {
  Eigen::Matrix<double, 6, 7> j = Eigen::Matrix<double, 6, 7>::Zero();
  const Eigen::Vector3d qv = q.tail<3>();
  j.block<3, 1>(0, 0) = -2.0 * qv;
  j.block<3, 3>(0, 1) = 2.0 * (q[0] * Eigen::Matrix3d::Identity() + skew(qv));
  j.block<3, 3>(3, 4).setIdentity();
  return j;
}

// [quaternion, rate] from [attitude error, rate] at q: G(q) = 1/2[-qv^T; q0 I - [qv]x].
Eigen::Matrix<double, 7, 6> lift_jacobian(const Eigen::Vector4d &q) {
  Eigen::Matrix<double, 7, 6> g = Eigen::Matrix<double, 7, 6>::Zero();
  const Eigen::Vector3d qv = q.tail<3>();
  g.block<1, 3>(0, 0) = -0.5 * qv.transpose();
  g.block<3, 3>(1, 0) = 0.5 * (q[0] * Eigen::Matrix3d::Identity() - skew(qv));
  g.block<3, 3>(4, 3).setIdentity();
  return g;
}

AttitudeEstimate export_tangent(const Eigen::Vector4d &q,
                                const Eigen::VectorXd &mean,
                                const Eigen::MatrixXd &cov,
                                const std::vector<LayoutBlock> &blocks) {
  AttitudeEstimate out;
  out.quaternion = q.normalized();
  std::vector<Eigen::Index> index;
  for (const auto &b : blocks) {
    out.blocks.push_back(b.block);
    for (Eigen::Index k = 0; k < b.block.size; ++k) {
      index.push_back(b.offset + k);
    }
  }
  const auto n = static_cast<Eigen::Index>(index.size());
  if (n != mean.size()) {
    throw std::invalid_argument("filter state does not match its layout");
  }
  out.mean.resize(n);
  out.covariance.resize(n, n);
  for (Eigen::Index i = 0; i < n; ++i) {
    out.mean[i] = mean[index[i]];
    for (Eigen::Index j = 0; j < n; ++j) {
      out.covariance(i, j) = cov(index[i], index[j]);
    }
  }
  return out;
}

// Assemble the new tangent mean and covariance of the target in place.
EstimateHandoffReport import_tangent(Eigen::VectorXd &mean,
                                     Eigen::MatrixXd &cov,
                                     const std::vector<LayoutBlock> &blocks,
                                     const AttitudeEstimate &estimate) {
  estimate.validate();
  const Eigen::Index n = mean.size();
  Eigen::VectorXi source = Eigen::VectorXi::Constant(n, -1);
  std::vector<bool> used(estimate.blocks.size(), false);
  EstimateHandoffReport report;
  for (const auto &b : blocks) {
    const int j = estimate.find(b.block.kind, b.block.id);
    if (j < 0) {
      report.kept.push_back(b.block.name());
      continue;
    }
    if (estimate.blocks[static_cast<std::size_t>(j)].size != b.block.size) {
      throw std::invalid_argument(
          "estimate block size differs from the target block size: " +
          b.block.name());
    }
    const Eigen::Index start = estimate.offset(static_cast<std::size_t>(j));
    for (Eigen::Index k = 0; k < b.block.size; ++k) {
      source[b.offset + k] = static_cast<int>(start + k);
    }
    used[static_cast<std::size_t>(j)] = true;
    report.copied.push_back(b.block.name());
  }
  for (std::size_t j = 0; j < estimate.blocks.size(); ++j) {
    if (!used[j]) {
      report.dropped.push_back(estimate.blocks[j].name());
    }
  }
  Eigen::VectorXd new_mean(n);
  Eigen::MatrixXd new_cov = Eigen::MatrixXd::Zero(n, n);
  for (Eigen::Index i = 0; i < n; ++i) {
    new_mean[i] = source[i] >= 0 ? estimate.mean[source[i]] : mean[i];
    for (Eigen::Index j = 0; j < n; ++j) {
      if (source[i] >= 0 && source[j] >= 0) {
        new_cov(i, j) = estimate.covariance(source[i], source[j]);
      } else if (source[i] < 0 && source[j] < 0) {
        new_cov(i, j) = cov(i, j);
      }
    }
  }
  mean = new_mean;
  cov = new_cov;
  return report;
}

Eigen::VectorXd plain_mean(const Eigen::Vector3d &w) {
  Eigen::VectorXd mean = Eigen::VectorXd::Zero(6);
  mean.segment<3>(3) = w;
  return mean;
}

template <class T>
T rebuild_augmented(const T &src, const AugmentedState &s,
                    const AugmentedConfig &config) {
  const auto &meta = config.aug_meta;
  // Built in place: GCC 13 reports copy-then-assign of this optional as
  // -Wmaybe-uninitialized (a false positive, fatal under -Werror).
  std::optional<Eigen::VectorXd> bias;
  if (meta.n_bias > 0) {
    bias.emplace(s.aug_state.head(meta.n_bias));
  } else if (src.initial_sensor_bias) {
    bias.emplace(*src.initial_sensor_bias);
  }
  std::optional<Eigen::Matrix<double, 6, 1>> inertia0;
  if (src.estimate_inertia) {
    inertia0 = Eigen::Matrix<double, 6, 1>(s.aug_state.segment<6>(meta.idx_inertia));
  }
  std::optional<Eigen::Vector3d> dipole0;
  if (src.estimate_residual_dipole) {
    dipole0 = Eigen::Vector3d(s.aug_state.segment<3>(meta.idx_dipole));
  }
  std::optional<Eigen::Vector3d> torque0;
  if (src.estimate_external_torque) {
    torque0 = Eigen::Vector3d(s.aug_state.segment<3>(meta.idx_torque));
  }
  if constexpr (std::is_same_v<T, AugmentedAttitudeMEKF>) {
    return T(s.quaternion, s.rate, s.covariance, src.acceleration_psd,
             src.sensor_bias_psd_is_scalar, src.sensor_bias_psd_scalar,
             src.sensor_bias_psd_vec, bias, src.estimate_inertia, inertia0,
             src.inertia_psd, src.estimate_residual_dipole, dipole0,
             src.residual_dipole_psd, src.estimate_external_torque, torque0,
             src.external_torque_psd, src.inertia, src.record,
             src.options.propagation_name(), src.options.disturbance_torques,
             src.options.control_noise);
  } else {
    return T(s.quaternion, s.rate, s.covariance, src.acceleration_psd,
             src.sensor_bias_psd_is_scalar, src.sensor_bias_psd_scalar, src.sensor_bias_psd_vec,
             bias, src.estimate_inertia, inertia0, src.inertia_psd, src.estimate_residual_dipole,
             dipole0, src.residual_dipole_psd, src.estimate_external_torque, torque0,
             src.external_torque_psd, src.inertia, src.alpha, src.beta, src.kappa, src.record,
             src.options.propagation_name(), src.options.disturbance_torques,
             src.options.control_noise, src.fine_sensor_underweighting);
  }
}

// The augmented configuration for `sensors`. Without sensors, a filter that
// estimates sensor biases cannot name its bias blocks: say so.
template <class T>
AugmentedConfig augmented_config(const T &estimator,
                                 const std::vector<Sensor> &sensors) {
  try {
    return estimator.build_augmented_config(sensors);
  } catch (const std::invalid_argument &error) {
    if (!sensors.empty()) {
      throw;
    }
    throw std::invalid_argument(
        std::string(error.what()) +
        "; pass sensors= to name the estimated sensor bias blocks");
  }
}

template <class T>
AttitudeEstimate export_augmented(const T &estimator,
                                  const std::vector<Sensor> &sensors) {
  const AugmentedConfig config = augmented_config(estimator, sensors);
  const State base = estimator.prepare();
  return export_estimate(
      AugmentedState{base.quaternion, base.rate, config.aug_state,
                     base.covariance},
      config);
}

template <class T>
std::pair<T, EstimateHandoffReport>
import_augmented(const T &estimator, const AttitudeEstimate &estimate,
                 const std::vector<Sensor> &sensors) {
  const AugmentedConfig config = augmented_config(estimator, sensors);
  const State base = estimator.prepare();
  AugmentedState state{base.quaternion, base.rate, config.aug_state,
                       base.covariance};
  EstimateHandoffReport report = import_estimate(state, config, estimate);
  auto rebuilt = rebuild_augmented(estimator, state, config);
  rebuilt.saturation = estimator.saturation;
  return {std::move(rebuilt), report};
}

template <class T, class Make>
std::pair<T, EstimateHandoffReport> import_plain(const T &estimator,
                                                 const AttitudeEstimate &estimate,
                                                 Make make) {
  State state = estimator.prepare();
  EstimateHandoffReport report =
      import_estimate(state, estimate, std::is_same_v<T, AttitudeEKF>);
  auto rebuilt = make(state);
  rebuilt.saturation = estimator.saturation;
  return {std::move(rebuilt), report};
}

} // namespace

std::string EstimateBlock::name() const {
  switch (kind) {
  case EstimateBlockKind::Attitude:
    return "attitude";
  case EstimateBlockKind::Rate:
    return "rate";
  case EstimateBlockKind::SensorBias:
    return "sensor_bias:" + std::to_string(id);
  case EstimateBlockKind::Inertia:
    return "inertia";
  case EstimateBlockKind::ResidualDipole:
    return "residual_dipole";
  case EstimateBlockKind::ExternalTorque:
    return "external_torque";
  }
  throw std::invalid_argument("unknown estimate block kind");
}

EstimateBlock EstimateBlock::from_name(const std::string &name,
                                       Eigen::Index size) {
  static const std::string bias_prefix = "sensor_bias:";
  EstimateBlock block;
  block.size = size;
  if (name.rfind(bias_prefix, 0) == 0) {
    const std::string index = name.substr(bias_prefix.size());
    if (index.empty() ||
        index.find_first_not_of("0123456789") != std::string::npos) {
      throw std::invalid_argument("invalid sensor bias block name '" + name +
                                  "'");
    }
    block.kind = EstimateBlockKind::SensorBias;
    block.id = std::stoi(index);
  } else if (name == "attitude") {
    block.kind = EstimateBlockKind::Attitude;
  } else if (name == "rate") {
    block.kind = EstimateBlockKind::Rate;
  } else if (name == "inertia") {
    block.kind = EstimateBlockKind::Inertia;
  } else if (name == "residual_dipole") {
    block.kind = EstimateBlockKind::ResidualDipole;
  } else if (name == "external_torque") {
    block.kind = EstimateBlockKind::ExternalTorque;
  } else {
    throw std::invalid_argument("unknown estimate block '" + name + "'");
  }
  const Eigen::Index expected = fixed_size(block.kind);
  if (size <= 0 || (expected > 0 && size != expected)) {
    throw std::invalid_argument("block '" + name + "' has size " +
                                std::to_string(size) + ", expected " +
                                std::to_string(expected));
  }
  return block;
}

void AttitudeEstimate::validate() const {
  if (!quaternion.allFinite() || quaternion.norm() == 0.0) {
    throw std::invalid_argument(
        "quaternion must be a finite nonzero Hamilton 4-vector");
  }
  std::set<std::string> seen;
  for (const auto &b : blocks) {
    const Eigen::Index expected = fixed_size(b.kind);
    if (b.size <= 0 || (expected > 0 && b.size != expected) ||
        (b.kind == EstimateBlockKind::SensorBias && b.id < 0)) {
      throw std::invalid_argument("block '" + b.name() + "' has size " +
                                  std::to_string(b.size) + ", expected " +
                                  std::to_string(expected));
    }
    if (!seen.insert(b.name()).second) {
      throw std::invalid_argument("block names must be unique");
    }
  }
  const int attitude = find(EstimateBlockKind::Attitude);
  if (attitude < 0 || find(EstimateBlockKind::Rate) < 0) {
    throw std::invalid_argument("an estimate needs an attitude and a rate block");
  }
  const Eigen::Index n = dimension();
  if (mean.size() != n || !mean.allFinite()) {
    throw std::invalid_argument("mean must be a finite " + std::to_string(n) +
                                "-vector");
  }
  if (covariance.rows() != n || covariance.cols() != n ||
      !covariance.allFinite() ||
      // ||P - P^T||_F <= 1e-8 ||P||_F, as in the Python and Rust backends.
      !covariance.isApprox(covariance.transpose(), 1e-8)) {
    throw std::invalid_argument("covariance must be a finite symmetric " +
                                std::to_string(n) + "x" + std::to_string(n) +
                                " matrix");
  }
  if (n > 0 && Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(covariance)
                       .eigenvalues()
                       .minCoeff() < -1e-12) {
    throw std::invalid_argument("covariance must be positive semidefinite");
  }
  if (!mean.segment(offset(static_cast<std::size_t>(attitude)), 3).isZero(0.0)) {
    throw std::invalid_argument(
        "attitude block mean must be zero; the quaternion carries the attitude");
  }
}

Eigen::Index AttitudeEstimate::dimension() const {
  Eigen::Index n = 0;
  for (const auto &b : blocks) {
    n += b.size;
  }
  return n;
}

Eigen::Index AttitudeEstimate::offset(std::size_t block) const {
  Eigen::Index start = 0;
  for (std::size_t i = 0; i < block; ++i) {
    start += blocks.at(i).size;
  }
  return start;
}

std::vector<std::string> AttitudeEstimate::names() const {
  std::vector<std::string> out;
  for (const auto &b : blocks) {
    out.push_back(b.name());
  }
  return out;
}

int AttitudeEstimate::find(EstimateBlockKind kind, int id) const {
  for (std::size_t i = 0; i < blocks.size(); ++i) {
    if (blocks[i].kind == kind && blocks[i].id == id) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

static void check_plain_size(const State &state, bool full_quaternion) {
  const Eigen::Index n = full_quaternion ? 7 : 6;
  if (state.covariance.rows() != n || state.covariance.cols() != n) {
    throw std::invalid_argument(full_quaternion
                                    ? "AttitudeEKF covariance must be 7x7"
                                    : "covariance must be 6x6");
  }
}

AttitudeEstimate export_estimate(const State &state, bool full_quaternion) {
  check_plain_size(state, full_quaternion);
  const auto blocks = layout(nullptr);
  if (full_quaternion) {
    const Eigen::Matrix<double, 6, 7> j = error_jacobian(state.quaternion);
    Eigen::MatrixXd cov = j * state.covariance * j.transpose();
    cov = 0.5 * (cov + cov.transpose()).eval();
    return export_tangent(state.quaternion, plain_mean(state.rate), cov, blocks);
  }
  return export_tangent(state.quaternion, plain_mean(state.rate),
                        state.covariance, blocks);
}

EstimateHandoffReport import_estimate(State &state,
                                      const AttitudeEstimate &estimate,
                                      bool full_quaternion) {
  check_plain_size(state, full_quaternion);
  Eigen::VectorXd mean = plain_mean(state.rate);
  Eigen::MatrixXd cov;
  if (full_quaternion) {
    const Eigen::Matrix<double, 6, 7> j = error_jacobian(state.quaternion);
    cov = j * state.covariance * j.transpose();
  } else {
    cov = state.covariance;
  }
  EstimateHandoffReport report = import_tangent(mean, cov, layout(nullptr), estimate);
  state.quaternion = estimate.quaternion.normalized();
  state.rate = mean.segment<3>(3);
  if (full_quaternion) {
    const Eigen::Matrix<double, 7, 6> g = lift_jacobian(state.quaternion);
    Eigen::MatrixXd lifted = g * cov * g.transpose();
    state.covariance = 0.5 * (lifted + lifted.transpose());
  } else {
    state.covariance = cov;
  }
  return report;
}

AttitudeEstimate export_estimate(const AugmentedState &state,
                                 const AugmentedConfig &config) {
  const Eigen::Index n = 6 + state.aug_state.size();
  if (state.covariance.rows() != n || state.covariance.cols() != n) {
    throw std::invalid_argument("covariance size does not match the filter state");
  }
  Eigen::VectorXd mean = Eigen::VectorXd::Zero(n);
  mean.segment<3>(3) = state.rate;
  mean.tail(state.aug_state.size()) = state.aug_state;
  return export_tangent(state.quaternion, mean, state.covariance,
                        layout(&config));
}

EstimateHandoffReport import_estimate(AugmentedState &state,
                                      const AugmentedConfig &config,
                                      const AttitudeEstimate &estimate) {
  const Eigen::Index n = 6 + state.aug_state.size();
  if (state.covariance.rows() != n || state.covariance.cols() != n) {
    throw std::invalid_argument("covariance size does not match the filter state");
  }
  Eigen::VectorXd mean = Eigen::VectorXd::Zero(n);
  mean.segment<3>(3) = state.rate;
  mean.tail(state.aug_state.size()) = state.aug_state;
  Eigen::MatrixXd cov = state.covariance;
  EstimateHandoffReport report = import_tangent(mean, cov, layout(&config), estimate);
  state.quaternion = estimate.quaternion.normalized();
  state.rate = mean.segment<3>(3);
  state.aug_state = mean.tail(state.aug_state.size());
  state.covariance = cov;
  return report;
}

namespace {
// [attitude error, rate, augmented state] mean and covariance of a filter.
void tangent_state(const AugmentedState &state, bool full,
                   Eigen::VectorXd &mean, Eigen::MatrixXd &cov) {
  const Eigen::Index n = 6 + state.aug_state.size();
  mean = Eigen::VectorXd::Zero(n);
  mean.segment<3>(3) = state.rate;
  mean.tail(state.aug_state.size()) = state.aug_state;
  if (full) {
    if (state.covariance.rows() != 7 || state.covariance.cols() != 7) {
      throw std::invalid_argument("AttitudeEKF covariance must be 7x7");
    }
    const Eigen::Matrix<double, 6, 7> j = error_jacobian(state.quaternion);
    cov = j * state.covariance * j.transpose();
    cov = 0.5 * (cov + cov.transpose()).eval();
  } else {
    if (state.covariance.rows() != n || state.covariance.cols() != n) {
      throw std::invalid_argument("covariance size does not match the filter state");
    }
    cov = state.covariance;
  }
}
} // namespace

void set_held_mean(AugmentedState &target, bool full_quaternion,
                   const Eigen::Vector4d &q, const Eigen::Vector3d &rate) {
  if (full_quaternion) {
    Eigen::VectorXd mean;
    Eigen::MatrixXd cov;
    tangent_state(target, true, mean, cov);
    const auto g = lift_jacobian(q);
    const Eigen::MatrixXd lifted = g * cov * g.transpose();
    target.covariance = 0.5 * (lifted + lifted.transpose());
  }
  target.quaternion = q;
  target.rate = rate;
}

void carry_estimate(const AugmentedState &source, bool source_full,
                    const AugmentedConfig *source_config,
                    AugmentedState &target, bool target_full,
                    const AugmentedConfig *target_config) {
  Eigen::VectorXd source_mean, target_mean;
  Eigen::MatrixXd source_cov, target_cov;
  tangent_state(source, source_full, source_mean, source_cov);
  tangent_state(target, target_full, target_mean, target_cov);
  const auto source_blocks = layout(source_config);
  const auto target_blocks = layout(target_config);
  const Eigen::Index n = target_mean.size();
  Eigen::VectorXi from = Eigen::VectorXi::Constant(n, -1);
  std::vector<bool> carried(static_cast<std::size_t>(n), false);
  for (const auto &b : target_blocks) {
    for (const auto &s : source_blocks) {
      if (s.block.kind != b.block.kind || s.block.id != b.block.id) {
        continue;
      }
      if (s.block.size != b.block.size) {
        throw std::invalid_argument(
            "estimate block size differs from the target block size: " +
            b.block.name());
      }
      const bool valid =
          source_cov.block(s.offset, s.offset, s.block.size, s.block.size)
              .allFinite();
      for (Eigen::Index k = 0; k < b.block.size; ++k) {
        from[b.offset + k] = static_cast<int>(s.offset + k);
        carried[static_cast<std::size_t>(b.offset + k)] = valid;
      }
      break;
    }
  }
  Eigen::VectorXd mean(n);
  Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(n, n);
  for (Eigen::Index i = 0; i < n; ++i) {
    const bool ci = carried[static_cast<std::size_t>(i)];
    mean[i] = from[i] >= 0 ? source_mean[from[i]] : target_mean[i];
    for (Eigen::Index j = 0; j < n; ++j) {
      const bool cj = carried[static_cast<std::size_t>(j)];
      if (ci && cj) {
        const double value = source_cov(from[i], from[j]);
        cov(i, j) = std::isfinite(value) ? value : 0.0;
      } else if (!ci && !cj) {
        cov(i, j) = target_cov(i, j);
      }
    }
  }
  target.quaternion = source.quaternion.normalized();
  target.rate = mean.segment<3>(3);
  target.aug_state = mean.tail(target.aug_state.size());
  if (target_full) {
    const Eigen::Matrix<double, 7, 6> g = lift_jacobian(target.quaternion);
    const Eigen::MatrixXd lifted = g * cov * g.transpose();
    target.covariance = 0.5 * (lifted + lifted.transpose());
  } else {
    target.covariance = cov;
  }
}

AttitudeEstimate export_estimate(const AttitudeEstimator &estimator) {
  if (!dynamic_cast<const AttitudeMEKF *>(&estimator) &&
      !dynamic_cast<const AttitudeEKF *>(&estimator) &&
      !dynamic_cast<const AttitudeSequentialUKF *>(&estimator) &&
      !dynamic_cast<const AttitudeBatchedUKF *>(&estimator) &&
      !dynamic_cast<const AttitudeSequentialSRUKF *>(&estimator)) {
    throw std::invalid_argument(
        "Manual estimate handoff requires a filter and its block layout");
  }
  return export_estimate(estimator.prepare(),
                         dynamic_cast<const AttitudeEKF *>(&estimator) != nullptr);
}
AttitudeEstimate export_estimate(const AugmentedAttitudeMEKF &estimator,
                                 const std::vector<Sensor> &sensors) {
  return export_augmented(estimator, sensors);
}
AttitudeEstimate export_estimate(const AugmentedAttitudeUKF &estimator,
                                 const std::vector<Sensor> &sensors) {
  return export_augmented(estimator, sensors);
}
AttitudeEstimate export_estimate(const AugmentedAttitudeSRUKF &estimator,
                                 const std::vector<Sensor> &sensors) {
  return export_augmented(estimator, sensors);
}

std::pair<AttitudeMEKF, EstimateHandoffReport>
import_estimate(const AttitudeMEKF &e, const AttitudeEstimate &estimate) {
  return import_plain(e, estimate, [&](const State &s) {
    return AttitudeMEKF(s.quaternion, s.rate, s.covariance, e.acceleration_psd,
                        e.record, e.options);
  });
}
std::pair<AttitudeEKF, EstimateHandoffReport>
import_estimate(const AttitudeEKF &e, const AttitudeEstimate &estimate) {
  return import_plain(e, estimate, [&](const State &s) {
    return AttitudeEKF(s.quaternion, s.rate, s.covariance, e.acceleration_psd,
                       e.record, e.options);
  });
}
std::pair<AttitudeSequentialUKF, EstimateHandoffReport>
import_estimate(const AttitudeSequentialUKF &e,
                const AttitudeEstimate &estimate) {
  return import_plain(e, estimate, [&](const State &s) {
    return AttitudeSequentialUKF(s.quaternion, s.rate, s.covariance,
                                 e.acceleration_psd, e.alpha, e.beta, e.kappa,
                                 e.record, e.fine_sensor_underweighting,
                                 e.fine_sensor_no_reading_update, e.options);
  });
}
std::pair<AttitudeBatchedUKF, EstimateHandoffReport>
import_estimate(const AttitudeBatchedUKF &e, const AttitudeEstimate &estimate) {
  return import_plain(e, estimate, [&](const State &s) {
    return AttitudeBatchedUKF(s.quaternion, s.rate, s.covariance,
                              e.acceleration_psd, e.alpha, e.beta, e.kappa,
                              e.record, e.options);
  });
}
std::pair<AttitudeSequentialSRUKF, EstimateHandoffReport>
import_estimate(const AttitudeSequentialSRUKF &e,
                const AttitudeEstimate &estimate) {
  return import_plain(e, estimate, [&](const State &s) {
    return AttitudeSequentialSRUKF(s.quaternion, s.rate, s.covariance,
                                   e.acceleration_psd, e.alpha, e.beta,
                                   e.kappa, e.record, e.fine_sensor_underweighting,
                                   e.fine_sensor_no_reading_update, e.options);
  });
}
std::pair<AugmentedAttitudeMEKF, EstimateHandoffReport>
import_estimate(const AugmentedAttitudeMEKF &e, const AttitudeEstimate &estimate,
                const std::vector<Sensor> &sensors) {
  return import_augmented(e, estimate, sensors);
}
std::pair<AugmentedAttitudeUKF, EstimateHandoffReport>
import_estimate(const AugmentedAttitudeUKF &e, const AttitudeEstimate &estimate,
                const std::vector<Sensor> &sensors) {
  return import_augmented(e, estimate, sensors);
}
std::pair<AugmentedAttitudeSRUKF, EstimateHandoffReport>
import_estimate(const AugmentedAttitudeSRUKF &e,
                const AttitudeEstimate &estimate,
                const std::vector<Sensor> &sensors) {
  return import_augmented(e, estimate, sensors);
}

} // namespace omni::hardware::estimator
