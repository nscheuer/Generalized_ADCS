#include "../../../environment/star_catalogue/star_catalogue_py.hpp"
#include "../../../helpers/math/rotations/sensor_kernels_py.hpp"
#include "autonomous_star_tracker.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace sensors = omni::hardware::sensors;

namespace {
// Tracker outputs include both 3-vectors and scalar-first 4-vector quaternions.
template <std::size_t N>
py::array_t<double> vector_array(const std::array<double, N> &values) {
  py::array_t<double> result(static_cast<py::ssize_t>(N));
  auto out = result.mutable_unchecked<1>();
  for (std::size_t i = 0; i < N; ++i) {
    out(static_cast<py::ssize_t>(i)) = values[i];
  }
  return result;
}
} // namespace

void bind_sensors_autonomous_star_tracker(py::module_ &module) {
  py::class_<sensors::AutonomousStarTracker>(
      module, "AutonomousStarTracker",
      "Scalar-first quaternion from inertial to tracker axes.\n\n"
      "Position is in body-frame metres. The scalar-first quaternions orientation "
      "and misalignment map body axes to sensor axes in that order. Angles are in "
      "radians. The Sun exclusion uses fov_half_angle (default pi/6). The star "
      "count uses star_fov_half_angle. Supply noise as a 3 x 3 rotation-vector "
      "covariance in rad^2. The tracker ignores a constant bias.")
      .def(py::init([](py::handle p, py::handle o, py::handle m,
                       double saturation, py::handle noise, py::handle bias,
                       double fov, bool estimate_bias,
                       double earth_limb_margin, int min_stars,
                       double star_fov, const py::object &catalogue,
                       double moon_angle) {
             // The tracker applies no bias: a model it would ignore is an
             // error, a constant vector is stored and ignored as before.
             const bool model = py::hasattr(bias, "std_bias");
             if (model && PyObject_IsTrue(bias.ptr()) == 1) {
               throw py::value_error("AutonomousStarTracker applies no bias "
                                     "and cannot take a bias model");
             }
             if (min_stars < 0) {
               throw py::value_error("min_stars must be a nonnegative integer");
             }
             sensors::AutonomousStarTracker tracker(
                 sensors::kernels::read_vector3(p, "position"),
                 sensors::kernels::read_quaternion(o, "orientation"),
                 sensors::kernels::read_quaternion(m, "misalignment"),
                 saturation, sensors::kernels::read_matrix(noise, "noise"),
                 model ? sensors::AutonomousStarTracker::V{}
                       : sensors::kernels::read_vector3(bias, "bias"),
                 fov, estimate_bias, earth_limb_margin);
             tracker.set_star_gates(
                 static_cast<std::size_t>(min_stars), star_fov,
                 catalogue.is_none()
                     ? nullptr
                     : omni::environment::python::star_catalogue_from_python(
                           catalogue),
                 moon_angle);
             return tracker;
           }),
           py::arg("position"), py::arg("orientation"), py::arg("misalignment"),
           py::arg("saturation_value"), py::arg("noise"), py::arg("bias"),
           py::arg("fov_half_angle") = sensors::AutonomousStarTracker::kDefaultSunExclusionRad,
           py::arg("estimate_bias") = false,
           py::arg("earth_limb_margin") = 0.0, py::kw_only(),
           py::arg("min_stars") = 0,
           py::arg("star_fov_half_angle") = 0.17453292519943295,
           py::arg("star_catalogue") = py::none(),
           py::arg("moon_exclusion_half_angle") = 0.0,
           "Create a tracker with body-frame position (m) and field angles in radians.")
      .def_property_readonly("position",
                             [](const sensors::AutonomousStarTracker &s) {
                               return vector_array(s.position);
                             })
      .def_property_readonly("orientation",
                             [](const sensors::AutonomousStarTracker &s) {
                               return vector_array(s.orientation);
                             })
      .def_property_readonly("misalignment",
                             [](const sensors::AutonomousStarTracker &s) {
                               return vector_array(s.misalignment);
                             })
      .def_property_readonly("noise",
                             [](const sensors::AutonomousStarTracker &s) {
                               return sensors::kernels::array_matrix(s.noise);
                             })
      .def_property_readonly("noise_cholesky",
                             [](const sensors::AutonomousStarTracker &s) {
                               return sensors::kernels::array_matrix(
                                   s.noise_cholesky);
                             })
      .def_property_readonly("bias",
                             [](const sensors::AutonomousStarTracker &s) {
                               return vector_array(s.bias);
                             })
      .def_readonly("saturation_value",
                    &sensors::AutonomousStarTracker::saturation_value)
      .def_readonly("fov_half_angle",
                    &sensors::AutonomousStarTracker::fov_half_angle)
      .def_readonly("earth_limb_margin",
                    &sensors::AutonomousStarTracker::earth_limb_margin)
      .def_readonly("min_stars", &sensors::AutonomousStarTracker::min_stars)
      .def_readonly("star_fov_half_angle",
                    &sensors::AutonomousStarTracker::star_fov_half_angle)
      .def_readonly("moon_exclusion_half_angle",
                    &sensors::AutonomousStarTracker::moon_exclusion_half_angle)
      .def_readonly("use_environment_catalogue",
                    &sensors::AutonomousStarTracker::use_environment_catalogue)
      .def_property_readonly("star_catalogue",
                             [](const sensors::AutonomousStarTracker &s) {
                               return omni::environment::python::
                                   star_catalogue_to_python(s.star_catalogue);
                             })
      .def_readwrite("enabled", &sensors::AutonomousStarTracker::enabled)
      .def_readwrite("estimate_bias", &sensors::AutonomousStarTracker::estimate_bias)
      .def_readwrite("seed", &sensors::AutonomousStarTracker::seed)
      .def("noiseless_biasfree_measurement",
           [](const sensors::AutonomousStarTracker &s, py::handle q) {
             return vector_array(s.noiseless_biasfree_measurement(
                 sensors::kernels::read_quaternion(q, "attitude")));
           },
           py::arg("attitude"),
           "Return the inertial-to-tracker quaternion (scalar first) without noise.")
      .def("noiseless_biased_measurement",
           [](const sensors::AutonomousStarTracker &s, py::handle q) {
             return vector_array(s.noiseless_biased_measurement(
                 sensors::kernels::read_quaternion(q, "attitude")));
           },
           py::arg("attitude"),
           "Return the inertial-to-tracker quaternion (scalar first) without noise.")
      .def("noisy_biasfree_measurement",
           [](sensors::AutonomousStarTracker &s, py::handle q) {
             return vector_array(s.noisy_biasfree_measurement(
                 sensors::kernels::read_quaternion(q, "attitude")));
           },
           py::arg("attitude"),
           "Return the inertial-to-tracker quaternion (scalar first) with noise.")
      .def("noisy_biased_measurement",
           [](sensors::AutonomousStarTracker &s, py::handle q) {
             return vector_array(s.noisy_biased_measurement(
                 sensors::kernels::read_quaternion(q, "attitude")));
           },
           py::arg("attitude"),
           "Return the inertial-to-tracker quaternion (scalar first) with noise.")
      .def("residual",
           [](const sensors::AutonomousStarTracker &s, py::handle m,
              py::handle e) {
             return vector_array(s.residual(
                 sensors::kernels::read_quaternion(m, "measured_attitude"),
                 sensors::kernels::read_quaternion(e, "estimated_attitude")));
           },
           py::arg("measured_attitude"), py::arg("estimated_attitude"),
           "Return twice the vector part of measured times conjugate(estimated), shortest arc.")
      .def("jacobian_relative_quaternion",
           [](const sensors::AutonomousStarTracker &s) {
             return sensors::kernels::array_matrix(
                 s.jacobian_relative_quaternion());
           },
           "Return the measurement Jacobian for the attitude error quaternion vector part.")
      .def("jacobian_relative_mrp",
           [](const sensors::AutonomousStarTracker &s, py::handle d) {
             return sensors::kernels::array_matrix(s.jacobian_relative_mrp(
                 sensors::kernels::read_vector3(d, "delta_mrp")));
           },
           py::arg("delta_mrp"),
           "Return the measurement Jacobian for a body attitude error in MRPs.")
      .def("jacobian_relative_angle_vector",
           [](const sensors::AutonomousStarTracker &s, py::handle d) {
             return sensors::kernels::array_matrix(
                 s.jacobian_relative_angle_vector(
                     sensors::kernels::read_vector3(d, "delta_angle")));
           },
           py::arg("delta_angle"),
           "Return the measurement Jacobian for a body rotation vector (rad).")
      .def(
          "availability",
          [](const sensors::AutonomousStarTracker &s, py::object q,
             py::object earth, py::object sun, py::object moon,
             py::object position, double earth_radius) {
            std::optional<sensors::AutonomousStarTracker::QuatArray> attitude;
            std::optional<sensors::AutonomousStarTracker::V> e, so, mo, r;
            if (!moon.is_none()) {
              mo = sensors::kernels::read_vector3(moon, "moon_inertial");
            }
            if (!position.is_none()) {
              r = sensors::kernels::read_vector3(position, "position");
            }
            if (!q.is_none()) {
              attitude = sensors::kernels::read_quaternion(q, "attitude");
            }
            if (!earth.is_none()) {
              e = sensors::kernels::read_vector3(earth, "earth_inertial");
            }
            if (!sun.is_none()) {
              so = sensors::kernels::read_vector3(sun, "sun_inertial");
            }
            return s.availability(attitude, e, so, mo, r, earth_radius);
          },
          py::arg("attitude") = py::none(),
          py::arg("earth_inertial") = py::none(),
          py::arg("sun_inertial") = py::none(),
          py::arg("moon_inertial") = py::none(),
          py::arg("position") = py::none(),
          py::arg("earth_radius") = omni::environment::STAR_EARTH_RADIUS_M,
          "Check sensor enablement and any applicable visibility limits.")
      .def("fisher_information_matrix",
           [](const sensors::AutonomousStarTracker &s) {
             return sensors::kernels::array_matrix(
                 s.fisher_information_matrix());
           },
           "Return the Fisher information matrix for the body attitude error.");
}
