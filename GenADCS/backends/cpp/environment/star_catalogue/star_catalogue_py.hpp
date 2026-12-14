// Python-boundary conversion of a star catalogue, shared by the bindings of
// the catalogue and of the sensors that hold one. Binding code only.
#ifndef GENADCS_ENVIRONMENT_STAR_CATALOGUE_PY_HPP
#define GENADCS_ENVIRONMENT_STAR_CATALOGUE_PY_HPP

#include "star_catalogue.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace omni::environment::python {
namespace py = pybind11;

/// Native catalogue from a C++ StarCatalogue (shared, not copied) or from
/// any object with `directions`, `vmag` and `ids` arrays, such as another
/// backend's StarCatalogue (copied).
inline std::shared_ptr<const StarCatalogue>
star_catalogue_from_python(const py::handle &value) {
  py::module_::import("GenADCS.backends.cpp.environment._environment");
  if (py::isinstance<StarCatalogue>(value)) {
    return py::cast<std::shared_ptr<StarCatalogue>>(value);
  }
  const auto numpy = py::module_::import("numpy");
  const auto rows = py::cast<std::vector<std::vector<double>>>(
      numpy.attr("asarray")(value.attr("directions"), "float64")
          .attr("reshape")(-1, 3)
          .attr("tolist")());
  std::vector<StarCatalogue::V> directions;
  directions.reserve(rows.size());
  for (const auto &row : rows) {
    directions.push_back({row[0], row[1], row[2]});
  }
  const auto vmag = py::cast<std::vector<double>>(
      numpy.attr("asarray")(value.attr("vmag"), "float64").attr("ravel")());
  const auto ids = py::cast<std::vector<std::int64_t>>(
      numpy.attr("asarray")(value.attr("ids"), "int64").attr("ravel")());
  auto catalogue = std::make_shared<StarCatalogue>(std::move(directions), vmag, ids);
  const py::object source = py::getattr(value, "source", py::none());
  if (!source.is_none()) {
    catalogue->source_kind = py::cast<std::string>(source["kind"]);
    if (catalogue->source_kind == "bright_star") {
      const py::object limit = source["max_vmag"];
      catalogue->source_max_vmag =
          limit.is_none() ? std::nan("") : py::cast<double>(limit);
    }
  }
  return catalogue;
}

/// The Python object for a native catalogue held by a sensor.
inline py::object
star_catalogue_to_python(const std::shared_ptr<const StarCatalogue> &value) {
  if (!value) {
    return py::none();
  }
  py::module_::import("GenADCS.backends.cpp.environment._environment");
  return py::cast(std::const_pointer_cast<StarCatalogue>(value));
}
} // namespace omni::environment::python
#endif
