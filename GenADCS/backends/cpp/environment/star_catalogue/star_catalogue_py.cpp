#include "star_catalogue.hpp"
#include "star_catalogue_py.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <cmath>
#include <memory>

namespace py = pybind11;
namespace env = omni::environment;

namespace {
using V = env::StarCatalogue::V;

V vector3(const py::handle &value, const char *name) {
  const auto array = py::array_t<double, py::array::c_style |
                                             py::array::forcecast>::ensure(value);
  if (!array || array.ndim() != 1 || array.shape(0) != 3) {
    throw py::value_error(std::string(name) + " must be a finite 3-vector");
  }
  const auto view = array.unchecked<1>();
  return {view(0), view(1), view(2)};
}
V optional_vector(const py::object &value, const char *name) {
  return value.is_none() ? V{} : vector3(value, name);
}
std::vector<double> doubles(const py::handle &value) {
  return py::cast<std::vector<double>>(
      py::module_::import("numpy").attr("ravel")(
          py::module_::import("numpy").attr("asarray")(value, "float64")));
}
py::array_t<std::int64_t> indices(const std::vector<std::size_t> &values) {
  py::array_t<std::int64_t> result(static_cast<py::ssize_t>(values.size()));
  auto out = result.mutable_unchecked<1>();
  for (std::size_t k = 0; k < values.size(); ++k) {
    out(static_cast<py::ssize_t>(k)) = static_cast<std::int64_t>(values[k]);
  }
  return result;
}
py::array_t<double> column(const std::vector<double> &values) {
  py::array_t<double> result(static_cast<py::ssize_t>(values.size()));
  auto out = result.mutable_unchecked<1>();
  for (std::size_t k = 0; k < values.size(); ++k) {
    out(static_cast<py::ssize_t>(k)) = values[k];
  }
  return result;
}
std::optional<double> optional_double(const py::object &value) {
  if (value.is_none()) {
    return std::nullopt;
  }
  return py::cast<double>(value);
}
std::vector<std::string> optional_names(const py::object &names) {
  return names.is_none() ? std::vector<std::string>{}
                         : py::cast<std::vector<std::string>>(names);
}
std::vector<std::int64_t> optional_ids(const py::object &ids) {
  if (ids.is_none()) {
    return {};
  }
  return py::cast<std::vector<std::int64_t>>(
      py::module_::import("numpy").attr("ravel")(
          py::module_::import("numpy").attr("asarray")(ids, "int64")));
}
} // namespace

void bind_star_catalogue_star_catalogue(py::module_ &module) {
  module.attr("MOON_RADIUS_M") = env::MOON_RADIUS_M;
  py::class_<env::StarCatalogue, std::shared_ptr<env::StarCatalogue>>(
      module, "StarCatalogue",
      "Catalogue of fixed inertial star directions with visual magnitudes, sorted brightest first.")
      .def(py::init([](const py::object &directions, const py::object &vmag, const py::object &ids,
                       const py::object &names) {
             const auto raw = py::module_::import("numpy")
                                  .attr("asarray")(directions, "float64")
                                  .attr("reshape")(-1, 3)
                                  .attr("tolist")();
             std::vector<V> rows;
             for (const auto row : raw) {
               const auto values = py::cast<std::vector<double>>(row);
               rows.push_back({values[0], values[1], values[2]});
             }
             return std::make_shared<env::StarCatalogue>(
                 std::move(rows), doubles(vmag), optional_ids(ids),
                 optional_names(names));
           }),
           py::arg("directions"), py::arg("vmag"), py::arg("ids") = py::none(),
           py::arg("names") = py::none(),
           "Create a catalogue from directions of shape (n, 3) in inertial axes (each row is "
           "normalized) and n apparent visual magnitudes vmag. ids are optional integer "
           "identifiers (0 to n - 1 by default) and names optional star names.")
      .def_static(
          "from_ra_dec",
          [](const py::object &ra, const py::object &dec, const py::object &vmag,
             const py::object &ids, const py::object &names) {
            return std::make_shared<env::StarCatalogue>(
                env::StarCatalogue::from_ra_dec(doubles(ra), doubles(dec),
                                                doubles(vmag), optional_ids(ids),
                                                optional_names(names)));
          },
          py::arg("ra"), py::arg("dec"), py::arg("vmag"), py::arg("ids") = py::none(),
          py::arg("names") = py::none(),
          "Create a catalogue from right ascension and declination arrays (rad) with "
          "visual magnitudes, optional identifiers and optional names.")
      .def_static(
          "default",
          []() {
            return std::make_shared<env::StarCatalogue>(env::StarCatalogue::default_catalogue());
          },
          "Return the catalogue of 30 bright navigation stars (HIP identifiers).")
      .def_static(
          "bright_star",
          [](const py::object &max_vmag, const py::object &path) {
            return std::make_shared<env::StarCatalogue>(
                env::StarCatalogue::bright_star(
                    optional_double(max_vmag),
                    path.is_none() ? std::filesystem::path{}
                                   : py::cast<std::filesystem::path>(path)));
          },
          py::arg("max_vmag") = 6.5, py::arg("path") = py::none(),
          "Return the Yale Bright Star Catalogue (HR identifiers), limited to stars with "
          "a visual magnitude up to max_vmag; None keeps all stars. path selects a "
          "catalogue file in the CDS V/50 format instead of the bundled one.")
      .def_static("bright_star_path", &env::StarCatalogue::bright_star_path,
                  "Return the path of the bundled Bright Star Catalogue file.")
      .def("__len__", &env::StarCatalogue::size)
      .def_property_readonly(
          "directions",
          [](const env::StarCatalogue &c) {
            py::array_t<double> result(
                {static_cast<py::ssize_t>(c.size()), py::ssize_t{3}});
            auto out = result.mutable_unchecked<2>();
            for (std::size_t k = 0; k < c.size(); ++k) {
              for (py::ssize_t j = 0; j < 3; ++j) {
                out(static_cast<py::ssize_t>(k), j) =
                    c.directions()[k][static_cast<std::size_t>(j)];
              }
            }
            return result;
          })
      .def_property_readonly(
          "vmag", [](const env::StarCatalogue &c) { return column(c.vmag()); })
      .def_property_readonly("ids",
                             [](const env::StarCatalogue &c) {
                               py::array_t<std::int64_t> result(
                                   static_cast<py::ssize_t>(c.size()));
                               auto out = result.mutable_unchecked<1>();
                               for (std::size_t k = 0; k < c.size(); ++k) {
                                 out(static_cast<py::ssize_t>(k)) = c.ids()[k];
                               }
                               return result;
                             })
      .def_property_readonly("names",
                             [](const env::StarCatalogue &c) -> py::object {
                               if (c.names().empty() && c.size() > 0) {
                                 return py::none();
                               }
                               return py::cast(c.names());
                             })
      .def_property_readonly(
          "ra", [](const env::StarCatalogue &c) { return column(c.ra()); })
      .def_property_readonly(
          "dec", [](const env::StarCatalogue &c) { return column(c.dec()); })
      .def_property_readonly("source",
                             [](const env::StarCatalogue &c) -> py::object {
                               if (c.source_kind.empty()) {
                                 return py::none();
                               }
                               py::dict source;
                               source["kind"] = c.source_kind;
                               if (c.source_kind == "bright_star") {
                                 source["max_vmag"] =
                                     std::isnan(c.source_max_vmag)
                                         ? py::object(py::none())
                                         : py::object(py::float_(
                                               c.source_max_vmag));
                               }
                               return source;
                             })
      .def(
          "stars_in_cone",
          [](const env::StarCatalogue &c, const py::object &direction,
             double radius, const py::object &max_vmag) {
            return indices(c.stars_in_cone(vector3(direction, "direction"),
                                           radius, optional_double(max_vmag)));
          },
          py::arg("direction"), py::arg("radius"), py::arg("max_vmag") = py::none(),
          "Return the indices of the stars within radius (rad) of direction, an inertial vector, "
          "brightest first. max_vmag limits the visual magnitude.")
      .def(
          "stars_in_region",
          [](const env::StarCatalogue &c, double ra_min, double ra_max,
             double dec_min, double dec_max, const py::object &max_vmag) {
            return indices(c.stars_in_region(ra_min, ra_max, dec_min, dec_max,
                                             optional_double(max_vmag)));
          },
          py::arg("ra_min"), py::arg("ra_max"), py::arg("dec_min"), py::arg("dec_max"),
          py::arg("max_vmag") = py::none(),
          "Return the indices of the stars inside a box of right ascension and declination "
          "(rad). The box wraps in right ascension when ra_min is greater than ra_max. max_vmag "
          "limits the visual magnitude.")
      .def(
          "load_sky_swath",
          [](const env::StarCatalogue &c, double ra_min, double ra_max,
             double dec_min, double dec_max, const py::object &max_vmag) {
            return indices(c.stars_in_region(ra_min, ra_max, dec_min, dec_max,
                                             optional_double(max_vmag)));
          },
          py::arg("ra_min"), py::arg("ra_max"), py::arg("dec_min"), py::arg("dec_max"),
          py::arg("max_vmag") = py::none(),
          "Return the indices of the stars inside a box of right ascension and declination "
          "(rad). Same as stars_in_region.")
      .def(
          "visible_stars",
          [](const env::StarCatalogue &c, const py::object &boresight,
             double fov, const py::object &position, const py::object &moon,
             double earth_radius) {
            return indices(c.visible_stars(
                vector3(boresight, "boresight"), fov,
                optional_vector(position, "position"), earth_radius,
                optional_vector(moon, "moon")));
          },
          py::arg("boresight"), py::arg("fov_half_angle"), py::arg("position") = py::none(),
          py::arg("moon") = py::none(), py::arg("earth_radius") = env::STAR_EARTH_RADIUS_M,
          "Return the indices of the stars within fov_half_angle (rad) of boresight, an inertial "
          "vector, that are not behind the Earth or the Moon. position is the Earth-centered "
          "spacecraft position (m); None skips the Earth test. moon is the Moon position "
          "relative to the spacecraft (m); None skips the Moon test. earth_radius is in m.")
      .def(
          "count_visible_stars",
          [](const env::StarCatalogue &c, const py::object &boresight,
             double fov, const py::object &position, const py::object &moon,
             double earth_radius) {
            return c
                .visible_stars(vector3(boresight, "boresight"), fov,
                               optional_vector(position, "position"),
                               earth_radius, optional_vector(moon, "moon"))
                .size();
          },
          py::arg("boresight"), py::arg("fov_half_angle"), py::arg("position") = py::none(),
          py::arg("moon") = py::none(), py::arg("earth_radius") = env::STAR_EARTH_RADIUS_M,
          "Return the number of stars that visible_stars returns for the same arguments.");
}
