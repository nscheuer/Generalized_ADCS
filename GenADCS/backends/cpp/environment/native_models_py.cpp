#include "atmosphere/atmospheric_model.hpp"
#include "environment.hpp"
#include "gravity/j_gravity_model.hpp"
#include "native_models.hpp"
#include "planetary_body/planetary_body.hpp"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <array>
#include <string>
#include <utility>

namespace py = pybind11;
namespace env = omni::environment;

void bind_native_models(py::module_ &module) {
  module.def("magnetic_field_inertial_tesla", &env::magnetic_field_with_coefficients,
             py::arg("position_inertial_m"), py::arg("epoch_jd"), py::arg("g"), py::arg("h"),
             py::arg("nmax"),
             "Return the magnetic field in GCRF axes (tesla) at a GCRF position (m) and a Julian "
             "date (UTC) for one set of internal Gauss coefficients. g and h are 2-D arrays in nT "
             "indexed (n, m) with at least nmax + 1 rows and columns and with the Schmidt factors "
             "folded in, as read_shc returns them.");
  module.def("_schmidt_table", &env::schmidt_table, py::arg("nmax"),
             "Return the Schmidt semi-normalization factors as an array of shape (nmax + 1, nmax "
             "+ 1) indexed (n, m).");
  module.def(
      "read_shc",
      [](const std::filesystem::path &path, int nmin, int nmax) {
        auto [epochs, g, h] = env::load_shc(path, nmin, nmax);
        const py::ssize_t count = static_cast<py::ssize_t>(epochs.size()),
                          width = static_cast<py::ssize_t>(nmax + 1);
        py::array_t<double> ga({count, width, width}),
            ha({count, width, width});
        auto *gp = static_cast<double *>(ga.request().ptr);
        auto *hp = static_cast<double *>(ha.request().ptr);
        for (py::ssize_t t = 0; t < count; ++t) {
          for (py::ssize_t n = 0; n < width; ++n) {
            for (py::ssize_t m = 0; m < width; ++m) {
              const std::size_t index =
                  static_cast<std::size_t>((t * width + n) * width + m);
              gp[index] = g[static_cast<std::size_t>(t)](n, m);
              hp[index] = h[static_cast<std::size_t>(t)](n, m);
            }
          }
        }
        return py::make_tuple(epochs, ga, ha);
      },
      py::arg("path"), py::arg("nmin"), py::arg("nmax"),
      "Read an SHC spherical-harmonic coefficient file that holds degrees nmin to nmax. "
      "Return the epochs of the file and the Gauss coefficient arrays g and h in nT with "
      "the Schmidt factors folded in. g and h have shape (epochs, nmax + 1, nmax + 1) and "
      "are indexed (epoch, n, m).");
}
