#ifndef GENADCS_HARDWARE_SENSORS_FINE_EARTH_SENSOR_HPP
#define GENADCS_HARDWARE_SENSORS_FINE_EARTH_SENSOR_HPP

#include "fine_sun_sensor.hpp"

namespace omni::hardware::sensors {
// Earth and Sun use the same two-axis direction measurement model.
struct FineEarthSensor : FineSunSensor {
  FineEarthSensor(V position, QuatArray orientation, QuatArray misalignment, M2 noise, V2 bias,
                  V2 fov_half_angles, bool estimate_bias = false)
      : FineSunSensor(position, orientation, misalignment, noise, bias,
                      fov_half_angles, estimate_bias) {
    random_stream = standalone::fine_earth_sensor;
  }

  void set_bias_model(const omni::bias::Bias &model) {
    FineSunSensor::set_bias_model(model, "FineEarthSensor");
  }
};
} // namespace omni::hardware::sensors

#endif
