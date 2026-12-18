#ifndef GENADCS_ENVIRONMENT_KERNEL_DIRECTORY_PY_HPP
#define GENADCS_ENVIRONMENT_KERNEL_DIRECTORY_PY_HPP

#include "kernel_directory.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl/filesystem.h>

namespace omni::environment::python {

inline void use_package_kernels() {
  const auto file = pybind11::module_::import("GenADCS")
                        .attr("__file__")
                        .cast<std::filesystem::path>();
  package_kernel_directory(std::filesystem::absolute(file).parent_path());
}

} // namespace omni::environment::python

#endif
