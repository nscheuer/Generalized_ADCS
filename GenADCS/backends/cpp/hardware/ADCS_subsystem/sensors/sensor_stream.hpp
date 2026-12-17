#ifndef GENADCS_HARDWARE_SENSORS_SENSOR_STREAM_HPP
#define GENADCS_HARDWARE_SENSORS_SENSOR_STREAM_HPP

#include <cstdint>

namespace omni::hardware::sensors::standalone {
// Stable Philox stream IDs for direct reads. The simulation sampler replaces
// the stream with the list index. The upper bit selects a bias walk.
inline constexpr std::uint32_t gyroscope = 0x40000100U;
inline constexpr std::uint32_t magnetometer = 0x40000101U;
inline constexpr std::uint32_t autonomous_star_tracker = 0x40000102U;
inline constexpr std::uint32_t coarse_sun_sensor = 0x40000103U;
inline constexpr std::uint32_t fine_sun_sensor = 0x40000104U;
inline constexpr std::uint32_t fine_earth_sensor = 0x40000105U;
inline constexpr std::uint32_t gnss = 0x40000106U;
inline constexpr std::uint32_t accelerometer = 0x40000107U;
} // namespace omni::hardware::sensors::standalone
#endif
