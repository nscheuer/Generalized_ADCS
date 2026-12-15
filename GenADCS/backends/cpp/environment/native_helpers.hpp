#pragma once
#include "magnetic_field_model/_spherical_harmonics.hpp"
#include "native_models.hpp"
#include <Eigen/Dense>
#include <filesystem>
#include <stdexcept>
#include <vector>
namespace omni::environment {
// Keep the native out_of_range contract while distinguishing invalid
// model epochs from array index errors in Python.
struct ModelCoverageError : std::out_of_range {
  using std::out_of_range::out_of_range;
};
struct HarmonicData {
  std::vector<double> times;
  std::vector<Eigen::MatrixXd> g, h;
};
uint32_t read_u32(const std::vector<unsigned char> &raw, std::size_t offset,
                  bool little);
double read_f64(const std::vector<unsigned char> &raw, std::size_t offset,
                bool little);
HarmonicData read_shc(const std::filesystem::path &path, int nmin, int nmax);
} // namespace omni::environment
