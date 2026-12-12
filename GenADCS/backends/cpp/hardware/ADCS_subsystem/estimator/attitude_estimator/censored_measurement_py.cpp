#include "censored_measurement.hpp"
#include <pybind11/pybind11.h>
namespace py = pybind11;
using namespace omni::hardware::estimator;
void bind_estimator_censored_measurement(py::module_ &m) {
  m.def(
      "censored_gaussian_moments",
      [](double mean, double variance, double lower, double upper) {
        const CensoredMoments r =
            censored_gaussian_moments(mean, variance, lower, upper);
        return py::make_tuple(r.expected, r.variance, r.p_unclipped, r.p_low,
                              r.p_high);
      },
      py::arg("mean"), py::arg("variance"), py::arg("lower"), py::arg("upper"));
  m.def(
      "censored_measurement_terms",
      [](double mean, double variance, double noise_variance, double lower,
         double floor, double ceiling) {
        const CensoredTerms r = censored_measurement_terms(
            mean, variance, noise_variance, lower, floor, ceiling);
        return py::make_tuple(r.expected, r.slope, r.noise);
      },
      py::arg("mean"), py::arg("variance"), py::arg("noise_variance"),
      py::arg("lower"), py::arg("floor"), py::arg("ceiling"));
  m.def(
      "censored_measurement_update",
      [](double reading, double mean, double variance, double noise_variance,
         double lower, double floor, double ceiling, double least,
         double greatest) {
        const CensoredTerms r = censored_measurement_update(
            reading, mean, variance, noise_variance, lower, floor, ceiling,
            least, greatest);
        return py::make_tuple(r.expected, r.slope, r.noise);
      },
      py::arg("reading"), py::arg("mean"), py::arg("variance"),
      py::arg("noise_variance"), py::arg("lower"), py::arg("floor"),
      py::arg("ceiling"), py::arg("least"), py::arg("greatest"));
  m.def(
      "truncated_gaussian_moments",
      [](double mean, double variance, double lower) {
        const TruncatedMoments r =
            truncated_gaussian_moments(mean, variance, lower);
        return py::make_tuple(r.expected, r.variance);
      },
      py::arg("mean"), py::arg("variance"), py::arg("lower"));
  m.def(
      "non_detection_moments",
      [](double mean, double variance, double lower) {
        const TruncatedMoments r = non_detection_moments(mean, variance, lower);
        return py::make_tuple(r.expected, r.variance);
      },
      py::arg("mean"), py::arg("variance"), py::arg("lower"));
}
