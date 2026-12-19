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

void bind_gravity_j_gravity_model(py::module_ &module) {
  py::class_<env::JGravityModel, std::shared_ptr<env::JGravityModel>>(
      module, "JGravityModel",
      "Earth gravity model: the central term plus a selectable subset of the zonal harmonics J2 to "
      "J6.")
      .def(py::init<std::vector<int>, const Eigen::VectorXd &>(),
           py::arg("degrees") = std::vector<int>{2, 3, 4, 5, 6},
           py::arg("coefficients") = Eigen::VectorXd(),
           "Create a model with the listed degrees (2 to 6; all five by default). coefficients, "
           "when given, holds five values ordered J2, J3, J4, J5, J6; otherwise the EGM2008 "
           "values are used. The model evaluates with the EGM2008 gravitational parameter and "
           "reference radius.")
      .def("evaluate", &env::JGravityModel::evaluate, py::arg("position_inertial_m"),
           py::arg("epoch_jd") = 0.0,
           "Return the central plus zonal gravitational acceleration in inertial coordinates "
           "(m/s^2) at an Earth-centered inertial position (m). epoch_jd is not used.")
      .def("acceleration", &env::JGravityModel::acceleration, py::arg("position_inertial_m"),
           py::arg("epoch_jd") = 0.0,
           "Return the central plus zonal gravitational acceleration in inertial coordinates "
           "(m/s^2) at an Earth-centered inertial position (m). Same as evaluate.")
      .def_property_readonly("degrees",
                             [](const env::JGravityModel &self) {
                               py::tuple t(self.degrees().size());
                               for (std::size_t i = 0;
                                    i < self.degrees().size(); ++i) {
                                 t[i] = self.degrees()[i];
                               }
                               return t;
                             })
      .def_property_readonly("zonal_coefficients",
                             &env::JGravityModel::zonal_coefficients)
      .def_property_readonly("uses_default_coefficients",
                             &env::JGravityModel::uses_default_coefficients)
      .def_property_readonly("degree", &env::JGravityModel::degree)
      .def_static("acceleration_inertial_m_s2", &env::gravity_acceleration_inertial_m_s2,
                  py::arg("position_inertial_m"), py::arg("epoch_jd"),
                  py::arg("gravitational_parameter_m3_s2"), py::arg("reference_radius_m"),
                  py::arg("zonal_coefficients"),
                  "Return the central plus zonal (J2 to J6) gravitational acceleration in "
                  "inertial coordinates (m/s^2). position_inertial_m is the position from the "
                  "center of the body (m), with the inertial z axis as the symmetry axis. "
                  "gravitational_parameter_m3_s2 is in m^3/s^2 and reference_radius_m in m. "
                  "zonal_coefficients holds the five values J2, J3, J4, J5, J6; a zero omits that "
                  "term. epoch_jd is not used.");
  module.attr("JGravityModel").attr("degree") = py::none();
  module.attr("EARTH_ZONAL_COEFFICIENTS") = py::module_::import("numpy").attr(
      "array")(py::make_tuple(
      env::kEarthZonalCoefficients[0], env::kEarthZonalCoefficients[1],
      env::kEarthZonalCoefficients[2], env::kEarthZonalCoefficients[3],
      env::kEarthZonalCoefficients[4]));
  module.attr("EARTH_MU_M3_S2") = env::kEarthGravityMuM3S2;
  module.attr("EARTH_REFERENCE_RADIUS_M") = env::kEarthGravityReferenceRadiusM;
  module.def("gravity_acceleration_inertial_m_s2", &env::gravity_acceleration_inertial_m_s2,
             py::arg("position_inertial_m"), py::arg("epoch_jd"),
             py::arg("gravitational_parameter_m3_s2"), py::arg("reference_radius_m"),
             py::arg("zonal_coefficients"),
             "Return the central plus zonal (J2 to J6) gravitational acceleration in inertial "
             "coordinates (m/s^2). position_inertial_m is the position from the center of the "
             "body (m), with the inertial z axis as the symmetry axis. "
             "gravitational_parameter_m3_s2 is in m^3/s^2 and reference_radius_m in m. "
             "zonal_coefficients holds the five values J2, J3, J4, J5, J6; a zero omits that "
             "term. epoch_jd is not used.");
}
