#ifndef GENADCS_ENVIRONMENT_KERNEL_DIRECTORY_HPP
#define GENADCS_ENVIRONMENT_KERNEL_DIRECTORY_HPP

#include <filesystem>

namespace omni::environment {

// Each extension links its own native code. Its binding supplies the imported
// package directory at module initialization, before constructing any models.
// Standalone C++ callers keep the source-tree default. Freeze the path on first
// use so it cannot change under an active simulation.
inline const std::filesystem::path &
package_kernel_directory(const std::filesystem::path &package = {}) {
  static const std::filesystem::path directory =
      package.empty() ? package : package / "kernels/environment";
  return directory;
}

} // namespace omni::environment

#endif
