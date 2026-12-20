#include "thruster.hpp"

#include <cmath>
#include <optional>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace hardware = omni::hardware;

namespace {
struct BoundThruster {
  hardware::Thruster native;
  std::optional<std::string> name;

  explicit BoundThruster(hardware::Thruster value,
                         std::optional<std::string> n = std::nullopt)
      : native(std::move(value)), name(std::move(n)) {}
};

template <std::size_t N>
std::array<double, N> read_fixed(py::handle value, const char *name) {
  auto array =
      py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(
          value);
  if (!array || array.ndim() != 1 ||
      array.shape(0) != static_cast<py::ssize_t>(N)) {
    throw py::value_error(std::string(name) + " has an invalid shape");
  }
  std::array<double, N> result{};
  auto input = array.unchecked<1>();
  for (std::size_t i = 0; i < N; ++i) {
    result[i] = input(static_cast<py::ssize_t>(i));
  }
  return result;
}
} // namespace

void bind_thruster(py::module_ &module) {
  py::class_<BoundThruster>(module, "Thruster",
                            "Thruster that applies a force along a direction fixed in the body.")
      .def(py::init([](py::object position, py::object orientation, double thrust, double isp,
                       py::object misalignment, double noise, double bias, bool enabled,
                       std::optional<std::string> name) {
             if (misalignment.is_none()) {
               misalignment = py::make_tuple(0.0, 0.0, 0.0);
             }
             return BoundThruster(
                 hardware::Thruster(
                     read_fixed<3>(position, "position"),
                     read_fixed<3>(orientation, "orientation"), thrust, isp,
                     read_fixed<3>(misalignment, "misalignment"), noise, bias,
                     enabled),
                 std::move(name));
           }),
           py::arg("position"), py::arg("orientation"), py::arg("thrust"), py::arg("isp"),
           py::arg("misalignment") = py::none(), py::arg("noise") = 0.0, py::arg("bias") = 0.0,
           py::arg("enabled") = false, py::arg("name") = std::nullopt,
           "Create a thruster at body-frame position (m). orientation is the nominal thrust "
           "direction in body axes. thrust is the magnitude in N and isp the specific impulse in "
           "s. The thruster starts off unless enabled=True. misalignment holds small Euler angles "
           "(rx, ry, rz) in rad. bias is a constant "
           "thrust offset in N and noise a thrust noise level in N.")
      .def_readwrite("name", &BoundThruster::name)
      .def_property(
          "position",
          [](const BoundThruster &self) {
            return py::make_tuple(self.native.position[0],
                                  self.native.position[1],
                                  self.native.position[2]);
          },
          [](BoundThruster &self, py::handle value) {
            self.native.position = read_fixed<3>(value, "position");
          })
      .def_property(
          "orientation",
          [](const BoundThruster &self) {
            return py::make_tuple(self.native.orientation[0],
                                  self.native.orientation[1],
                                  self.native.orientation[2]);
          },
          [](BoundThruster &self, py::handle value) {
            self.native.orientation = read_fixed<3>(value, "orientation");
          })
      .def_property(
          "thrust", [](const BoundThruster &self) { return self.native.thrust; },
          [](BoundThruster &self, double value) {
            if (!std::isfinite(value) || value < 0.0) {
              throw py::value_error("thrust must be finite and nonnegative");
            }
            self.native.thrust = value;
          })
      .def_property(
          "isp", [](const BoundThruster &self) { return self.native.isp; },
          [](BoundThruster &self, double value) {
            if (!std::isfinite(value) || value <= 0.0) {
              throw py::value_error("isp must be finite and positive");
            }
            self.native.isp = value;
          })
      .def_property(
          "misalignment",
          [](const BoundThruster &self) {
            return py::make_tuple(self.native.misalignment[0],
                                  self.native.misalignment[1],
                                  self.native.misalignment[2]);
          },
          [](BoundThruster &self, py::handle value) {
            self.native.misalignment = read_fixed<3>(value, "misalignment");
          })
      .def_property(
          "noise", [](const BoundThruster &self) { return self.native.noise; },
          [](BoundThruster &self, double value) {
            if (!std::isfinite(value) || value < 0.0) {
              throw py::value_error("noise must be finite and nonnegative");
            }
            self.native.noise = value;
          })
      .def_property(
          "bias", [](const BoundThruster &self) { return self.native.bias; },
          [](BoundThruster &self, double value) {
            if (!std::isfinite(value)) {
              throw py::value_error("bias must be finite");
            }
            self.native.bias = value;
          })
      .def_property(
          "enabled", [](const BoundThruster &self) { return self.native.enabled; },
          [](BoundThruster &self, bool value) { self.native.enabled = value; })
      .def("__eq__", [](const BoundThruster &left, const BoundThruster &right) {
        return left.native.position == right.native.position &&
               left.native.orientation == right.native.orientation &&
               (left.native.thrust == right.native.thrust) &&
               (left.native.isp == right.native.isp) &&
               left.native.misalignment == right.native.misalignment &&
               (left.native.noise == right.native.noise) &&
               (left.native.bias == right.native.bias) &&
               (left.native.enabled == right.native.enabled);
      });
}
