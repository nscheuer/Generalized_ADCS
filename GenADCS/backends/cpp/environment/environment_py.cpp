#include "environment.hpp"
#include "star_catalogue/star_catalogue_py.hpp"

#include <memory>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace env = omni::environment;

namespace {
std::shared_ptr<const env::StarCatalogue> catalogue(const py::object &value) {
  return value.is_none() ? nullptr : env::python::star_catalogue_from_python(value);
}
} // namespace

void bind_environment(py::module_ &module) {
  py::class_<env::Environment>(module, "Environment",
                               "Container of the environment models used by a simulation.")
      .def(py::init([](std::shared_ptr<env::PlanetaryBody> body,
                       std::shared_ptr<env::AtmosphericModel> atmosphere,
                       std::shared_ptr<env::MagneticFieldModel> magnetic,
                       std::shared_ptr<env::JGravityModel> gravity,
                       std::shared_ptr<env::DE421> ephemeris,
                       const py::object &stars) {
             return env::Environment(body, atmosphere, magnetic, gravity,
                                     ephemeris, catalogue(stars));
           }),
           py::arg("planetary_body") = nullptr, py::arg("atmosphere") = nullptr,
           py::arg("magnetic_field") = nullptr, py::arg("j_gravity") = nullptr,
           py::arg("ephemeris") = nullptr, py::arg("star_catalogue") = py::none(),
           "Create the container. planetary_body defaults to Earth. atmosphere, magnetic_field "
           "and ephemeris are optional models. j_gravity holds zonal coefficients that take "
           "effect only through a ZonalForceModel in the dynamics. star_catalogue is the default "
           "sky for star trackers that require a minimum star count.")
      .def_readwrite("planetary_body", &env::Environment::planetary_body)
      .def_readwrite("atmosphere", &env::Environment::atmosphere)
      .def_readwrite("magnetic_field", &env::Environment::magnetic_field)
      .def_property("star_catalogue",
                    [](const env::Environment &e) {
                      return env::python::star_catalogue_to_python(e.star_catalogue);
                    },
                    [](env::Environment &e, const py::object &value) {
                      e.star_catalogue = catalogue(value);
                    })
      .def_readwrite(
          "j_gravity", &env::Environment::j_gravity,
          "Zonal coefficients (J2 to J6) for a ZonalForceModel. Setting it has "
          "no effect on its own: zonal gravity is applied only by a "
          "ZonalForceModel(geometry, environment) in DynamicsConfig.forces. "
          "simulate warns when it is set without one.")
      .def_readwrite("ephemeris", &env::Environment::ephemeris);
}
