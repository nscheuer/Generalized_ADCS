#include "handoff.hpp"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>

namespace py = pybind11;
using namespace omni::hardware::estimator;

namespace {

int sensor_code(const std::string &name) {
  if (name == "Gyroscope") return 0;
  if (name == "Magnetometer") return 1;
  if (name == "AutonomousStarTracker") return 2;
  if (name == "CoarseSunSensor") return 3;
  if (name == "FineSunSensor") return 4;
  if (name == "FineEarthSensor") return 5;
  return -1;
}

// A sensor list, an ADCS subsystem (its .sensors), or None. Native Sensor
// records are used as they are; other sensor objects give their class and
// estimate_bias flag.
std::vector<Sensor> to_sensors(const py::object &value) {
  std::vector<Sensor> out;
  if (value.is_none()) {
    return out;
  }
  py::object items = py::hasattr(value, "sensors") ? value.attr("sensors") : value;
  int index = 0;
  for (py::handle item : items) {
    Sensor sensor;
    if (py::isinstance<Sensor>(item)) {
      sensor = item.cast<Sensor>();
    } else {
      sensor.code = sensor_code(
          py::str(py::type::handle_of(item).attr("__name__")).cast<std::string>());
      sensor.estimate_bias =
          py::bool_(py::getattr(item, "estimate_bias", py::bool_(false)));
    }
    sensor.sensor_index = index++;
    out.push_back(sensor);
  }
  return out;
}

AttitudeEstimate make_estimate(const Eigen::Vector4d &quaternion,
                               const py::object &blocks,
                               const Eigen::VectorXd &mean,
                               const Eigen::MatrixXd &covariance) {
  AttitudeEstimate estimate;
  estimate.quaternion = quaternion;
  for (py::handle item : blocks) {
    auto pair = item.cast<py::sequence>();
    if (pair.size() != 2) {
      throw std::invalid_argument("blocks must be (name, size) pairs");
    }
    estimate.blocks.push_back(EstimateBlock::from_name(
        pair[0].cast<std::string>(), pair[1].cast<Eigen::Index>()));
  }
  estimate.mean = mean;
  estimate.covariance = covariance;
  estimate.validate();
  estimate.quaternion.normalize();
  return estimate;
}

// Accept an estimate from any backend: it only needs quaternion, blocks,
// mean and covariance.
AttitudeEstimate to_estimate(const py::object &value) {
  if (py::isinstance<AttitudeEstimate>(value)) {
    return value.cast<AttitudeEstimate>();
  }
  return make_estimate(value.attr("quaternion").cast<Eigen::Vector4d>(),
                       value.attr("blocks"),
                       value.attr("mean").cast<Eigen::VectorXd>(),
                       value.attr("covariance").cast<Eigen::MatrixXd>());
}

py::tuple string_tuple(const std::vector<std::string> &values) {
  py::tuple out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    out[i] = py::str(values[i]);
  }
  return out;
}

py::tuple blocks_tuple(const AttitudeEstimate &estimate) {
  py::tuple out(estimate.blocks.size());
  for (std::size_t i = 0; i < estimate.blocks.size(); ++i) {
    out[i] = py::make_tuple(estimate.blocks[i].name(), estimate.blocks[i].size);
  }
  return out;
}

Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1>
block_column(const AttitudeEstimate &estimate, int column) {
  Eigen::Matrix<std::int64_t, Eigen::Dynamic, 1> out(estimate.blocks.size());
  for (std::size_t i = 0; i < estimate.blocks.size(); ++i) {
    const auto &b = estimate.blocks[i];
    const auto row = static_cast<Eigen::Index>(i);
    out[row] = column == 0   ? static_cast<int>(b.kind)
               : column == 1 ? b.id
               : column == 2 ? b.size
                             : estimate.offset(i);
  }
  return out;
}

std::size_t block_index(const AttitudeEstimate &estimate, const std::string &name) {
  const auto names = estimate.names();
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (names[i] == name) {
      return i;
    }
  }
  throw py::key_error(name);
}

const char *export_doc =
    "Return the configured initial estimate as an AttitudeEstimate. "
    "sensors (a sensor list or an ADCSSubsystem) names the sensor_bias "
    "blocks of augmented filters.";
const char *import_doc =
    "Return (estimator, report): a copy started from estimate. Blocks in "
    "both are copied with their cross-covariance; blocks only this estimator "
    "has keep its prior with zero cross-covariance; the rest are dropped.";

template <class T> void add_plain_methods() {
  py::object cls = py::type::of<T>();
  cls.attr("export_estimate") = py::cpp_function(
      [](const T &self, const py::object &) {
        return export_estimate(static_cast<const AttitudeEstimator &>(self));
      },
      py::name("export_estimate"), py::is_method(cls),
      py::arg("sensors") = py::none(), export_doc);
  cls.attr("import_estimate") = py::cpp_function(
      [](const T &self, const py::object &estimate, const py::object &) {
        auto result = import_estimate(self, to_estimate(estimate));
        return py::make_tuple(py::cast(std::move(result.first)),
                              py::cast(std::move(result.second)));
      },
      py::name("import_estimate"), py::is_method(cls), py::arg("estimate"),
      py::arg("sensors") = py::none(), import_doc);
}

template <class T> void add_augmented_methods() {
  py::object cls = py::type::of<T>();
  cls.attr("export_estimate") = py::cpp_function(
      [](const T &self, const py::object &sensors) {
        return export_estimate(self, to_sensors(sensors));
      },
      py::name("export_estimate"), py::is_method(cls),
      py::arg("sensors") = py::none(), export_doc);
  cls.attr("import_estimate") = py::cpp_function(
      [](const T &self, const py::object &estimate, const py::object &sensors) {
        auto result = import_estimate(self, to_estimate(estimate), to_sensors(sensors));
        return py::make_tuple(py::cast(std::move(result.first)),
                              py::cast(std::move(result.second)));
      },
      py::name("import_estimate"), py::is_method(cls), py::arg("estimate"),
      py::arg("sensors") = py::none(), import_doc);
}

} // namespace

// Registered after the estimator classes; adds export_estimate and
// import_estimate to each of them.
void bind_estimator_handoff(py::module_ &m) {
  py::class_<AttitudeEstimate>(m, "AttitudeEstimate",
                               "Quaternion, named blocks, block means and one joint covariance.")
      .def(py::init(&make_estimate), py::arg("quaternion"), py::arg("blocks"), py::arg("mean"),
           py::arg("covariance"),
           "Create an estimate. quaternion is the scalar-first Hamilton quaternion (w, x, y, z) "
           "from GCRF to body axes and is normalized. blocks is a sequence of (name, size) pairs "
           "in state order and must include attitude and rate. mean and covariance cover all "
           "blocks; the attitude mean must be zero because quaternion carries the attitude.")
      .def_property_readonly("quaternion",
                             [](const AttitudeEstimate &e) { return e.quaternion; })
      .def_property_readonly("blocks", &blocks_tuple)
      .def_property_readonly("names", [](const AttitudeEstimate &e) {
        return string_tuple(e.names());
      })
      .def_property_readonly("mean", [](const AttitudeEstimate &e) { return e.mean; })
      .def_property_readonly("covariance",
                             [](const AttitudeEstimate &e) { return e.covariance; })
      .def_property_readonly("kinds", [](const AttitudeEstimate &e) { return block_column(e, 0); })
      .def_property_readonly("ids", [](const AttitudeEstimate &e) { return block_column(e, 1); })
      .def_property_readonly("sizes", [](const AttitudeEstimate &e) { return block_column(e, 2); })
      .def_property_readonly("offsets", [](const AttitudeEstimate &e) { return block_column(e, 3); })
      .def_property_readonly("dimension", &AttitudeEstimate::dimension)
      .def(
          "slice",
          [](const AttitudeEstimate &e, const std::string &name) {
            const auto i = block_index(e, name);
            const auto start = static_cast<py::ssize_t>(e.offset(i));
            return py::slice(start, start + static_cast<py::ssize_t>(e.blocks[i].size), 1);
          },
          py::arg("name"),
          "Return the index range of the block called name in mean and covariance.")
      .def(
          "block",
          [](const AttitudeEstimate &e, const std::string &name) {
            const auto i = block_index(e, name);
            const auto start = e.offset(i);
            const auto size = e.blocks[i].size;
            return py::make_tuple(Eigen::VectorXd(e.mean.segment(start, size)),
                                  Eigen::MatrixXd(e.covariance.block(start, start, size, size)));
          },
          py::arg("name"), "Return the mean and covariance of the block called name.")
      .def(py::pickle(
          [](const AttitudeEstimate &e) {
            return py::make_tuple(e.quaternion, blocks_tuple(e), e.mean, e.covariance);
          },
          [](const py::tuple &t) {
            return make_estimate(t[0].cast<Eigen::Vector4d>(), t[1],
                                 t[2].cast<Eigen::VectorXd>(),
                                 t[3].cast<Eigen::MatrixXd>());
          }))
      .def("__repr__", [](const AttitudeEstimate &e) {
        return "AttitudeEstimate(blocks=" + py::repr(string_tuple(e.names())).cast<std::string>() + ")";
      });
  py::class_<EstimateHandoffReport>(m, "EstimateHandoffReport",
                                    "Block names copied from the estimate, kept from the target, "
                                    "and dropped.")
      .def_property_readonly("copied", [](const EstimateHandoffReport &r) { return string_tuple(r.copied); })
      .def_property_readonly("kept", [](const EstimateHandoffReport &r) { return string_tuple(r.kept); })
      .def_property_readonly("dropped", [](const EstimateHandoffReport &r) { return string_tuple(r.dropped); })
      .def("__repr__", [](const EstimateHandoffReport &r) {
        return "EstimateHandoffReport(copied=" + py::repr(string_tuple(r.copied)).cast<std::string>() +
               ", kept=" + py::repr(string_tuple(r.kept)).cast<std::string>() +
               ", dropped=" + py::repr(string_tuple(r.dropped)).cast<std::string>() + ")";
      });
  add_plain_methods<AttitudeMEKF>();
  add_plain_methods<AttitudeEKF>();
  add_plain_methods<AttitudeSequentialUKF>();
  add_plain_methods<AttitudeBatchedUKF>();
  add_plain_methods<AttitudeSequentialSRUKF>();
  add_augmented_methods<AugmentedAttitudeMEKF>();
  add_augmented_methods<AugmentedAttitudeUKF>();
  add_augmented_methods<AugmentedAttitudeSRUKF>();
}
