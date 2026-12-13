#include <pybind11/pybind11.h>
void bind_estimator_base(pybind11::module_ &);
void bind_estimator_censored_measurement(pybind11::module_ &);
void bind_estimator_mekf(pybind11::module_ &);
void bind_estimator_ekf(pybind11::module_ &);
void bind_estimator_sequential_ukf(pybind11::module_ &);
void bind_estimator_batched_ukf(pybind11::module_ &);
void bind_estimator_sequential_srukf(pybind11::module_ &);
void bind_estimator_augmented_mekf(pybind11::module_ &);
void bind_estimator_augmented_ukf(pybind11::module_ &);
void bind_estimator_augmented_srukf(pybind11::module_ &);
void bind_estimator_determination(pybind11::module_ &);
void bind_estimator_handoff(pybind11::module_ &);
PYBIND11_MODULE(_attitude_estimator, m) {
  bind_estimator_base(m);
  bind_estimator_censored_measurement(m);
  bind_estimator_mekf(m);
  bind_estimator_ekf(m);
  bind_estimator_sequential_ukf(m);
  bind_estimator_batched_ukf(m);
  bind_estimator_sequential_srukf(m);
  bind_estimator_augmented_mekf(m);
  bind_estimator_augmented_ukf(m);
  bind_estimator_augmented_srukf(m);
  bind_estimator_determination(m);
  bind_estimator_handoff(m);
}
