#pragma once

#include <pybind11/pybind11.h>

namespace omni::hardware {
/// Return the altitude given as `alt`, the old name of `alt_km`, and warn.
inline double renamed_alt(double alt) {
  if (PyErr_WarnEx(PyExc_DeprecationWarning,
                   "alt is now called alt_km (still in kilometres); alt will "
                   "be removed later",
                   1) < 0) {
    throw pybind11::error_already_set();
  }
  return alt;
}
} // namespace omni::hardware
