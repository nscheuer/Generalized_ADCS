#include "star_catalogue.hpp"
#include "../kernel_directory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace omni::environment {
namespace {
using V = StarCatalogue::V;
constexpr double PI = 3.14159265358979323846;
constexpr double DEG = PI / 180.0;

double dot(const V &a, const V &b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
double norm(const V &a) { return std::sqrt(dot(a, a)); }

struct DefaultStar {
  std::int64_t hip;
  const char *name;
  double ra_deg, dec_deg, vmag;
};
// GenADCS 0.2.2 StarCatalog: HIP id, name, RA [deg], Dec [deg], Vmag.
constexpr DefaultStar DEFAULT_STARS[] = {
    {32349, "Sirius", 101.287, -16.716, -1.46},
    {30438, "Canopus", 95.988, -52.696, -0.72},
    {71683, "Alpha Centauri", 219.902, -60.834, -0.27},
    {69673, "Arcturus", 213.915, 19.182, -0.05},
    {91262, "Vega", 279.235, 38.784, 0.03},
    {24608, "Capella", 79.172, 45.998, 0.08},
    {24436, "Rigel", 78.634, -8.202, 0.13},
    {37279, "Procyon", 114.826, 5.225, 0.34},
    {27989, "Betelgeuse", 88.793, 7.407, 0.42},
    {7588, "Achernar", 24.429, -57.237, 0.46},
    {68702, "Hadar", 210.956, -60.373, 0.61},
    {97649, "Altair", 297.696, 8.868, 0.76},
    {21421, "Aldebaran", 68.980, 16.509, 0.85},
    {65474, "Spica", 201.298, -11.161, 0.97},
    {80763, "Antares", 247.352, -26.432, 1.09},
    {37826, "Pollux", 116.329, 28.026, 1.14},
    {113368, "Fomalhaut", 344.413, -29.622, 1.16},
    {102098, "Deneb", 310.358, 45.280, 1.25},
    {62434, "Mimosa", 191.930, -59.689, 1.25},
    {60718, "Acrux", 186.650, -63.099, 1.33},
    {25336, "Bellatrix", 81.283, 6.350, 1.64},
    {26311, "Alnilam", 84.053, -1.202, 1.69},
    {26727, "Alnitak", 85.190, -1.943, 1.77},
    {15863, "Mirfak", 51.081, 49.861, 1.79},
    {11767, "Polaris", 37.954, 89.264, 2.02},
    {5447, "Mirach", 17.433, 35.621, 2.05},
    {677, "Alpheratz", 2.097, 29.091, 2.06},
    {27366, "Saiph", 86.939, -9.670, 2.07},
    {3179, "Schedar", 10.127, 56.537, 2.23},
    {746, "Caph", 2.295, 59.150, 2.27},
};

std::string trim(const std::string &text) {
  const auto first = text.find_first_not_of(" \t");
  if (first == std::string::npos) {
    return {};
  }
  const auto last = text.find_last_not_of(" \t");
  return text.substr(first, last - first + 1);
}
// Whole-field integer and float parses that fail like Python int()/float().
bool parse_int(const std::string &field, long &value) {
  const std::string text = trim(field);
  if (text.empty()) {
    return false;
  }
  char *end = nullptr;
  value = std::strtol(text.c_str(), &end, 10);
  return end == text.c_str() + text.size();
}
bool parse_double(const std::string &field, double &value) {
  const std::string text = trim(field);
  if (text.empty()) {
    return false;
  }
  char *end = nullptr;
  value = std::strtod(text.c_str(), &end);
  return end == text.c_str() + text.size();
}

struct Visibility {
  V nadir{};
  double cos_earth = 2.0;
  V moon_dir{};
  double cos_moon = 2.0;
  double cos_fov = 1.0;
  Visibility(double fov, const V &position, double earth_radius,
             const V &moon) {
    const double r = norm(position);
    if (r > 0.0) {
      for (int i = 0; i < 3; ++i) {
        nadir[i] = -position[i] / r;
      }
      cos_earth = disc_cosine(earth_radius, r);
    }
    const double d = norm(moon);
    if (d > 0.0) {
      for (int i = 0; i < 3; ++i) {
        moon_dir[i] = moon[i] / d;
      }
      cos_moon = disc_cosine(MOON_RADIUS_M, d);
    }
    cos_fov = std::cos(fov);
  }
  bool operator()(const V &s, const V &boresight) const {
    return dot(s, boresight) >= cos_fov && dot(s, nadir) <= cos_earth &&
           dot(s, moon_dir) <= cos_moon;
  }
};

V unit(const V &v, const char *name) {
  for (double x : v) {
    if (!std::isfinite(x)) {
      throw std::invalid_argument(std::string(name) +
                                  " must be a finite 3-vector");
    }
  }
  const double n = norm(v);
  if (n == 0.0) {
    throw std::invalid_argument(std::string(name) + " must be nonzero");
  }
  return {v[0] / n, v[1] / n, v[2] / n};
}
void check_visibility(double fov, const V &position, double earth_radius,
                      const V &moon) {
  if (!std::isfinite(fov) || fov < 0.0 || fov > PI) {
    throw std::invalid_argument("fov_half_angle must be in [0, pi]");
  }
  if (!std::isfinite(earth_radius) || earth_radius <= 0.0) {
    throw std::invalid_argument("earth_radius must be positive");
  }
  for (double x : position) {
    if (!std::isfinite(x)) {
      throw std::invalid_argument("position must be a finite 3-vector");
    }
  }
  for (double x : moon) {
    if (!std::isfinite(x)) {
      throw std::invalid_argument("moon must be a finite 3-vector");
    }
  }
}
} // namespace

double disc_cosine(double body_radius, double distance) {
  const double ratio = std::min(body_radius / distance, 1.0);
  return std::sqrt(1.0 - ratio * ratio);
}

StarCatalogue::StarCatalogue(std::vector<V> directions,
                             std::vector<double> vmag,
                             std::vector<std::int64_t> ids,
                             std::vector<std::string> names) {
  const std::size_t n = directions.size();
  if (vmag.size() != n) {
    throw std::invalid_argument("directions must be (n, 3) and vmag (n,)");
  }
  if (ids.empty()) {
    ids.resize(n);
    std::iota(ids.begin(), ids.end(), std::int64_t{0});
  }
  if (ids.size() != n) {
    throw std::invalid_argument("ids must have one entry per star");
  }
  if (!names.empty() && names.size() != n) {
    throw std::invalid_argument("names must have one entry per star");
  }
  for (std::size_t k = 0; k < n; ++k) {
    if (!std::isfinite(vmag[k]) || !std::isfinite(directions[k][0]) ||
        !std::isfinite(directions[k][1]) || !std::isfinite(directions[k][2])) {
      throw std::invalid_argument(
          "star directions and magnitudes must be finite");
    }
    const double length = norm(directions[k]);
    if (length == 0.0) {
      throw std::invalid_argument("star directions must be nonzero");
    }
    for (double &x : directions[k]) {
      x /= length;
    }
  }
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) {
                     return std::make_pair(vmag[a], ids[a]) <
                            std::make_pair(vmag[b], ids[b]);
                   });
  directions_.reserve(n);
  vmag_.reserve(n);
  ids_.reserve(n);
  for (std::size_t k : order) {
    directions_.push_back(directions[k]);
    vmag_.push_back(vmag[k]);
    ids_.push_back(ids[k]);
    if (!names.empty()) {
      names_.push_back(names[k]);
    }
  }
}

StarCatalogue StarCatalogue::from_ra_dec(const std::vector<double> &ra,
                                         const std::vector<double> &dec,
                                         std::vector<double> vmag,
                                         std::vector<std::int64_t> ids,
                                         std::vector<std::string> names) {
  if (ra.size() != dec.size()) {
    throw std::invalid_argument("ra and dec must have the same length");
  }
  std::vector<V> directions(ra.size());
  for (std::size_t k = 0; k < ra.size(); ++k) {
    directions[k] = {std::cos(dec[k]) * std::cos(ra[k]),
                     std::cos(dec[k]) * std::sin(ra[k]), std::sin(dec[k])};
  }
  return StarCatalogue(std::move(directions), std::move(vmag), std::move(ids),
                       std::move(names));
}

StarCatalogue StarCatalogue::default_catalogue() {
  std::vector<double> ra, dec, vmag;
  std::vector<std::int64_t> ids;
  std::vector<std::string> names;
  for (const auto &star : DEFAULT_STARS) {
    ra.push_back(star.ra_deg * DEG);
    dec.push_back(star.dec_deg * DEG);
    vmag.push_back(star.vmag);
    ids.push_back(star.hip);
    names.emplace_back(star.name);
  }
  StarCatalogue catalogue =
      from_ra_dec(ra, dec, std::move(vmag), std::move(ids), std::move(names));
  catalogue.source_kind = "default";
  return catalogue;
}

std::filesystem::path StarCatalogue::bright_star_path() {
  const auto &bundled = package_kernel_directory();
  if (!bundled.empty()) {
    return bundled / "star_catalogue/bsc5/bsc5_catalog.dat";
  }
  // GenADCS/backends/cpp/environment/star_catalogue -> GenADCS/kernels.
  return std::filesystem::path(__FILE__)
             .parent_path()
             .parent_path()
             .parent_path()
             .parent_path()
             .parent_path() /
         "kernels/environment/star_catalogue/bsc5/bsc5_catalog.dat";
}

StarCatalogue StarCatalogue::bright_star(std::optional<double> max_vmag,
                                         const std::filesystem::path &path) {
  const std::filesystem::path file = path.empty() ? bright_star_path() : path;
  std::ifstream source(file);
  if (!source) {
    throw std::runtime_error("cannot open Bright Star Catalogue " +
                             file.string());
  }
  // CDS V/50 fixed-width columns as GenADCS 0.2.2: HR 1-4, RA h/m/s 76-83,
  // Dec sign/d/m/s 84-90, Vmag 103-107 (1-based).
  std::vector<double> ra, dec, vmag;
  std::vector<std::int64_t> ids;
  std::vector<std::string> names;
  std::string line;
  while (std::getline(source, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.size() < 107) {
      continue;
    }
    long hr = 0, ra_hour = 0, ra_minute = 0, dec_degree = 0, dec_minute = 0,
         dec_second = 0;
    double ra_second = 0.0, magnitude = 0.0;
    if (!parse_int(line.substr(0, 4), hr) ||
        !parse_int(line.substr(75, 2), ra_hour) ||
        !parse_int(line.substr(77, 2), ra_minute) ||
        !parse_double(line.substr(79, 4), ra_second) ||
        !parse_int(line.substr(84, 2), dec_degree) ||
        !parse_int(line.substr(86, 2), dec_minute) ||
        !parse_int(line.substr(88, 2), dec_second) ||
        !parse_double(line.substr(102, 5), magnitude)) {
      continue;
    }
    const char sign = line[83];
    if ((sign != '+' && sign != '-') || ra_hour < 0 || ra_hour >= 24 ||
        ra_minute < 0 || ra_minute >= 60 || !(ra_second >= 0.0) ||
        ra_second >= 60.0 || dec_degree < 0 || dec_degree > 90 ||
        dec_minute < 0 || dec_minute >= 60 || dec_second < 0 ||
        dec_second >= 60 || !std::isfinite(magnitude)) {
      continue;
    }
    if (max_vmag && magnitude > *max_vmag) {
      continue;
    }
    const double dec_abs = static_cast<double>(dec_degree) +
                           static_cast<double>(dec_minute) / 60.0 +
                           static_cast<double>(dec_second) / 3600.0;
    ids.push_back(hr);
    ra.push_back(15.0 *
                 (static_cast<double>(ra_hour) +
                  static_cast<double>(ra_minute) / 60.0 + ra_second / 3600.0) *
                 DEG);
    dec.push_back((sign == '+' ? dec_abs : -dec_abs) * DEG);
    vmag.push_back(magnitude);
    std::string name = trim(line.substr(4, 10));
    names.push_back(name.empty() ? "HR " + std::to_string(hr) : name);
  }
  if (ids.empty()) {
    throw std::invalid_argument("no usable Bright Star Catalogue entries");
  }
  StarCatalogue catalogue =
      from_ra_dec(ra, dec, std::move(vmag), std::move(ids), std::move(names));
  if (path.empty()) {
    catalogue.source_kind = "bright_star";
    catalogue.source_max_vmag = max_vmag ? *max_vmag : std::nan("");
  }
  return catalogue;
}

std::vector<double> StarCatalogue::ra() const {
  std::vector<double> result;
  result.reserve(size());
  for (const auto &s : directions_) {
    double value = std::fmod(std::atan2(s[1], s[0]), 2.0 * PI);
    if (value < 0.0) {
      value += 2.0 * PI;
    }
    result.push_back(value);
  }
  return result;
}

std::vector<double> StarCatalogue::dec() const {
  std::vector<double> result;
  result.reserve(size());
  for (const auto &s : directions_) {
    result.push_back(std::asin(std::clamp(s[2], -1.0, 1.0)));
  }
  return result;
}

std::vector<std::size_t>
StarCatalogue::stars_in_cone(const V &direction, double radius,
                             std::optional<double> max_vmag) const {
  if (!(radius >= 0.0 && radius <= PI)) {
    throw std::invalid_argument("radius must be between 0 and pi");
  }
  const V axis = unit(direction, "direction");
  const double threshold = std::cos(radius) - 1e-14;
  std::vector<std::size_t> result;
  for (std::size_t k = 0; k < size(); ++k) {
    if (dot(directions_[k], axis) >= threshold &&
        (!max_vmag || vmag_[k] <= *max_vmag)) {
      result.push_back(k);
    }
  }
  return result;
}

std::vector<std::size_t>
StarCatalogue::stars_in_region(double ra_min, double ra_max, double dec_min,
                               double dec_max,
                               std::optional<double> max_vmag) const {
  if (!std::isfinite(ra_min) || !std::isfinite(ra_max) ||
      !std::isfinite(dec_min) || !std::isfinite(dec_max)) {
    throw std::invalid_argument("sky-region angles must be finite");
  }
  if (!(-PI / 2 <= dec_min && dec_min <= dec_max && dec_max <= PI / 2)) {
    throw std::invalid_argument(
        "declination bounds must be ordered and within [-pi/2, pi/2]");
  }
  auto wrap = [](double x) {
    double value = std::fmod(x, 2.0 * PI);
    return value < 0.0 ? value + 2.0 * PI : value;
  };
  const bool full = std::abs(ra_max - ra_min) >= 2.0 * PI;
  const double lo = wrap(ra_min), hi = wrap(ra_max);
  const auto ras = ra();
  const auto decs = dec();
  std::vector<std::size_t> result;
  for (std::size_t k = 0; k < size(); ++k) {
    const bool in_ra = full || (lo <= hi ? (ras[k] >= lo && ras[k] <= hi)
                                         : (ras[k] >= lo || ras[k] <= hi));
    if (in_ra && decs[k] >= dec_min && decs[k] <= dec_max &&
        (!max_vmag || vmag_[k] <= *max_vmag)) {
      result.push_back(k);
    }
  }
  return result;
}

std::vector<std::size_t>
StarCatalogue::visible_stars(const V &boresight, double fov_half_angle,
                             const V &position, double earth_radius,
                             const V &moon) const {
  check_visibility(fov_half_angle, position, earth_radius, moon);
  const V b = unit(boresight, "boresight");
  const Visibility visible(fov_half_angle, position, earth_radius, moon);
  std::vector<std::size_t> result;
  for (std::size_t k = 0; k < size(); ++k) {
    if (visible(directions_[k], b)) {
      result.push_back(k);
    }
  }
  return result;
}

std::size_t StarCatalogue::count_visible_stars(const V &boresight,
                                               double fov_half_angle,
                                               const V &position,
                                               double earth_radius,
                                               const V &moon,
                                               std::size_t stop_at) const {
  const Visibility visible(fov_half_angle, position, earth_radius, moon);
  std::size_t count = 0;
  for (const auto &s : directions_) {
    if (visible(s, boresight)) {
      ++count;
      if (stop_at > 0 && count >= stop_at) {
        break;
      }
    }
  }
  return count;
}
} // namespace omni::environment
