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
      py::arg("mean"), py::arg("variance"), py::arg("lower"), py::arg("upper"),
      "Return (expected, variance, p_unclipped, p_low, p_high) of clip(u, lower, upper) for a "
      "normal u with the given mean and variance. A limit may be infinite.");
  m.def(
      "censored_measurement_terms",
      [](double mean, double variance, double noise_variance, double lower,
         double floor, double ceiling) {
        const CensoredTerms r = censored_measurement_terms(
            mean, variance, noise_variance, lower, floor, ceiling);
        return py::make_tuple(r.expected, r.slope, r.noise);
      },
      py::arg("mean"), py::arg("variance"), py::arg("noise_variance"), py::arg("lower"),
      py::arg("floor"), py::arg("ceiling"),
      "Return the Kalman update terms (expected, slope, noise) for the reading y = clip(max(u, "
      "lower) + v, floor, ceiling), where u is normal with the given mean and variance and v is "
      "sensor noise with noise_variance. expected is the predicted reading, slope scales the "
      "measurement Jacobian (between 0 and 1) and noise replaces the sensor noise variance. A "
      "limit may be infinite.");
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
      py::arg("reading"), py::arg("mean"), py::arg("variance"), py::arg("noise_variance"),
      py::arg("lower"), py::arg("floor"), py::arg("ceiling"), py::arg("least"), py::arg("greatest"),
      "Return (expected, slope, noise) as censored_measurement_terms for one reading, with the "
      "step of the prediction bounded. u lies between least and greatest, and a reading well "
      "inside the limits moves the prediction no further than the unclipped Kalman step.");
  m.def(
      "truncated_gaussian_moments",
      [](double mean, double variance, double lower) {
        const TruncatedMoments r =
            truncated_gaussian_moments(mean, variance, lower);
        return py::make_tuple(r.expected, r.variance);
      },
      py::arg("mean"), py::arg("variance"), py::arg("lower"),
      "Return the mean and variance of u given that u is at least lower, for a normal u with "
      "the given mean and variance.");
  m.def(
      "non_detection_moments",
      [](double mean, double variance, double lower) {
        const TruncatedMoments r = non_detection_moments(mean, variance, lower);
        return py::make_tuple(r.expected, r.variance);
      },
      py::arg("mean"), py::arg("variance"), py::arg("lower"),
      "Return the mean and variance of u after a reading that did not arrive, when the sensor "
      "reports only while u is below lower. u is normal with the given mean and variance; the "
      "returned variance can exceed the input when lower is far above the mean.");
}
