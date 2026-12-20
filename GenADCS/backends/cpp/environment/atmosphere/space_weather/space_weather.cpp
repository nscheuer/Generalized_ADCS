#include "space_weather.hpp"
#include "../../../helpers/math/time/conversions.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace omni::environment {
namespace {

constexpr double solar_radio_burst_sfu = 400.0;

std::string trim(const std::string &text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return {};
  }
  const auto last = text.find_last_not_of(" \t\r\n");
  return text.substr(first, last - first + 1);
}

std::vector<std::string> split_csv(const std::string &line) {
  std::vector<std::string> fields;
  std::string field;
  std::istringstream stream(line);
  while (std::getline(stream, field, ',')) {
    fields.push_back(trim(field));
  }
  if (!line.empty() && line.back() == ',') {
    fields.emplace_back();
  }
  return fields;
}

double parse_number(const std::string &text, const std::string &name) {
  std::size_t used = 0;
  double value = 0.0;
  try {
    value = std::stod(text, &used);
  } catch (const std::exception &) {
    throw std::invalid_argument("invalid " + name + " value '" + text + "'");
  }
  if (used != text.size()) {
    throw std::invalid_argument("invalid " + name + " value '" + text + "'");
  }
  return value;
}

double parse_date(const std::string &text) {
  int year = 0, month = 0, day = 0;
  char dash1 = 0, dash2 = 0;
  std::istringstream stream(text);
  if (!(stream >> year >> dash1 >> month >> dash2 >> day) || dash1 != '-' ||
      dash2 != '-') {
    throw std::invalid_argument("invalid DATE '" + text +
                                "'; expected YYYY-MM-DD");
  }
  return omni::time::calendar_to_jd(year, month, day);
}

} // namespace

SpaceWeatherValues space_weather_indices(double epoch_jd, double start_jd,
                                         const std::vector<double> &f107,
                                         const std::vector<double> &f107a,
                                         const std::vector<double> &ap,
                                         const std::array<double, 3> &pinned,
                                         const std::array<double, 3> &fallback) {
  SpaceWeatherValues out{fallback[0], fallback[1], fallback[2]};
  const double day = std::floor(epoch_jd - start_jd);
  if (!f107.empty() && day >= 0.0 &&
      day < static_cast<double>(f107.size())) {
    const auto i = static_cast<std::size_t>(day);
    out = {f107[i], f107a[i], ap[i]};
  }
  if (std::isfinite(pinned[0])) {
    out.f107 = pinned[0];
  }
  if (std::isfinite(pinned[1])) {
    out.f107a = pinned[1];
  }
  if (std::isfinite(pinned[2])) {
    out.ap = pinned[2];
  }
  return out;
}

SpaceWeather::SpaceWeather(double start_jd, std::vector<double> f107,
                           std::vector<double> f107a, std::vector<double> ap,
                           std::vector<bool> estimated)
    : start_jd_(start_jd), f107_(std::move(f107)), f107a_(std::move(f107a)),
      ap_(std::move(ap)), estimated_(std::move(estimated)) {
  if (!std::isfinite(start_jd_) ||
      std::abs((start_jd_ - 0.5) - std::round(start_jd_ - 0.5)) > 1e-9) {
    throw std::invalid_argument(
        "start_jd must be a finite Julian date at 00:00 UTC");
  }
  if (f107_.empty() || f107a_.size() != f107_.size() ||
      ap_.size() != f107_.size()) {
    throw std::invalid_argument(
        "f107, f107a and ap must be non-empty and equally long");
  }
  for (const auto *values : {&f107_, &f107a_, &ap_}) {
    if (!std::all_of(values->begin(), values->end(),
                     [](double v) { return std::isfinite(v); })) {
      throw std::invalid_argument("space-weather indices must be finite");
    }
  }
  if (estimated_.empty()) {
    estimated_.assign(f107_.size(), false);
  } else if (estimated_.size() != f107_.size()) {
    throw std::invalid_argument("estimated must be as long as f107");
  }
}

SpaceWeather SpaceWeather::from_csv(const std::filesystem::path &path) {
  std::ifstream stream(path);
  if (!stream) {
    throw std::runtime_error("cannot open space-weather file " +
                             path.string());
  }
  std::string line;
  if (!std::getline(stream, line)) {
    throw std::invalid_argument(path.string() + ": empty file");
  }
  const auto header = split_csv(line);
  const std::array<std::string, 5> names{"DATE", "AP_AVG", "F10.7_OBS",
                                         "F10.7_DATA_TYPE",
                                         "F10.7_OBS_CENTER81"};
  std::map<std::string, std::size_t> column;
  std::size_t widest = 0;
  for (const auto &name : names) {
    const auto found = std::find(header.begin(), header.end(), name);
    if (found == header.end()) {
      throw std::invalid_argument(path.string() + ": missing column " + name);
    }
    column[name] = static_cast<std::size_t>(found - header.begin());
    widest = std::max(widest, column[name]);
  }
  std::vector<double> dates, observed, centred, daily_ap;
  std::vector<bool> flagged;
  while (std::getline(stream, line)) {
    if (trim(line).empty()) {
      continue;
    }
    const auto row = split_csv(line);
    if (row.size() <= widest) {
      break;
    }
    const std::string &data_type = row[column["F10.7_DATA_TYPE"]];
    if (data_type == "PRM") {
      continue;
    }
    const std::string &ap_text = row[column["AP_AVG"]];
    const std::string &obs_text = row[column["F10.7_OBS"]];
    const std::string &mean_text = row[column["F10.7_OBS_CENTER81"]];
    if (ap_text.empty() || obs_text.empty() || mean_text.empty()) {
      break;
    }
    const double jd = parse_date(row[column["DATE"]]);
    if (!dates.empty() && std::abs(jd - dates.back() - 1.0) > 1e-9) {
      throw std::invalid_argument(path.string() +
                                  ": dates must be consecutive days");
    }
    double obs = parse_number(obs_text, "F10.7_OBS");
    const double mean = parse_number(mean_text, "F10.7_OBS_CENTER81");
    bool estimated = data_type == "INT" || data_type == "PRD";
    if (obs <= 0.0 || obs > solar_radio_burst_sfu) {
      obs = mean;
      estimated = true;
    }
    dates.push_back(jd);
    observed.push_back(obs);
    centred.push_back(mean);
    daily_ap.push_back(parse_number(ap_text, "AP_AVG"));
    flagged.push_back(estimated);
  }
  if (dates.size() < 2) {
    throw std::invalid_argument(path.string() +
                                ": needs at least two complete days");
  }
  // Day d uses day d - 1's F10.7, so its flag moves with it.
  observed.pop_back();
  flagged.pop_back();
  return SpaceWeather(dates[1], std::move(observed),
                      std::vector<double>(centred.begin() + 1, centred.end()),
                      std::vector<double>(daily_ap.begin() + 1,
                                          daily_ap.end()),
                      std::move(flagged));
}

double SpaceWeather::end_jd() const {
  return start_jd_ + static_cast<double>(f107_.size());
}

bool SpaceWeather::covers(double epoch_jd) const {
  return start_jd_ <= epoch_jd && epoch_jd < end_jd();
}

SpaceWeatherValues SpaceWeather::indices(double epoch_jd) const {
  if (!covers(epoch_jd)) {
    throw std::invalid_argument("epoch is outside the space-weather record");
  }
  const std::array<double, 3> none{SpaceWeatherIndices::unpinned,
                                   SpaceWeatherIndices::unpinned,
                                   SpaceWeatherIndices::unpinned};
  return space_weather_indices(epoch_jd, start_jd_, f107_, f107a_, ap_, none,
                               none);
}

SpaceWeatherValues SpaceWeatherIndices::at(double epoch_jd) const {
  static const std::vector<double> empty;
  if (!record) {
    return space_weather_indices(epoch_jd, 0.0, empty, empty, empty, pinned,
                                 fallback);
  }
  return space_weather_indices(epoch_jd, record->start_jd(), record->f107(),
                               record->f107a(), record->ap(), pinned,
                               fallback);
}

} // namespace omni::environment
