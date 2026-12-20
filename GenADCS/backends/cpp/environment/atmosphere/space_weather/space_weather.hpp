#ifndef ADCS_OMNI_ENVIRONMENT_SPACE_WEATHER_HPP
#define ADCS_OMNI_ENVIRONMENT_SPACE_WEATHER_HPP
// Recorded solar and geomagnetic indices for NRLMSISE-00 (CelesTrak
// SW-All.csv, pymsis 0.13 conventions). Row i holds the previous day's F10.7,
// the centred 81-day mean F10.7 and the daily Ap of the UTC day starting at
// start_jd + i. estimated[i] marks a day whose F10.7 (the previous day's) was
// interpolated, predicted or replaced by the 81-day mean. Sources: Matzka et al. (2021) doi:10.1029/2020SW002641 (Kp/Ap);
// Tapping (2013) doi:10.1002/swe.20064 (F10.7).
#include <array>
#include <filesystem>
#include <limits>
#include <memory>
#include <vector>

namespace omni::environment {

/// @brief F10.7 [sfu], 81-day mean F10.7 [sfu] and daily Ap at one epoch.
struct SpaceWeatherValues {
  double f107 = 150.0;
  double f107a = 150.0;
  double ap = 4.0;
};

/// @brief Daily F10.7, F10.7A and Ap record covering [start_jd, end_jd).
class SpaceWeather {
public:
  /// @brief Store already-aligned daily indices; throws on bad input. An
  /// empty estimated means every day was observed.
  SpaceWeather(double start_jd, std::vector<double> f107,
               std::vector<double> f107a, std::vector<double> ap,
               std::vector<bool> estimated = {});
  /// @brief Read a CelesTrak SW-All.csv style file (columns found by name).
  static SpaceWeather from_csv(const std::filesystem::path &path);

  double start_jd() const { return start_jd_; }
  /// @brief UTC Julian date just after the last recorded day.
  double end_jd() const;
  std::size_t size() const { return f107_.size(); }
  const std::vector<double> &f107() const { return f107_; }
  const std::vector<double> &f107a() const { return f107a_; }
  const std::vector<double> &ap() const { return ap_; }
  /// @brief Whether each day's F10.7 was interpolated or predicted.
  const std::vector<bool> &estimated() const { return estimated_; }
  /// @brief Whether the UTC day containing epoch_jd is recorded.
  bool covers(double epoch_jd) const;
  /// @brief Recorded indices; throws std::invalid_argument outside the record.
  SpaceWeatherValues indices(double epoch_jd) const;

private:
  double start_jd_;
  std::vector<double> f107_, f107a_, ap_;
  std::vector<bool> estimated_;
};

/// @brief How NRLMSISE-00 finds its indices: pinned, then recorded, then
/// fallback. A NaN pinned entry is not pinned. The default (no record, no
/// pins) gives the fixed F10.7 = F10.7A = 150 sfu and Ap = 4.
struct SpaceWeatherIndices {
  static constexpr double unpinned = std::numeric_limits<double>::quiet_NaN();
  std::shared_ptr<const SpaceWeather> record;
  std::array<double, 3> pinned{unpinned, unpinned, unpinned};
  std::array<double, 3> fallback{150.0, 150.0, 4.0};
  /// @brief Indices used at a UTC epoch.
  SpaceWeatherValues at(double epoch_jd) const;
};

/// @brief Step-function lookup shared by the classes above.
SpaceWeatherValues space_weather_indices(double epoch_jd, double start_jd,
                                         const std::vector<double> &f107,
                                         const std::vector<double> &f107a,
                                         const std::vector<double> &ap,
                                         const std::array<double, 3> &pinned,
                                         const std::array<double, 3> &fallback);

} // namespace omni::environment
#endif
