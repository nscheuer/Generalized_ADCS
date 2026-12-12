// Space-weather record and NRLMSISE-00 density with recorded indices.
//
// Expected indices are read by hand from the CelesTrak rows in
// tests/fixtures/space_weather; densities are pymsis 0.13 (NRLMSISE-00
// Fortran, version=0) values from generate_space_weather_literals.py.
#include "check.hpp"
#include "environment/atmosphere/NRMLSISE00/nrlmsise00.hpp"
#include "environment/atmosphere/space_weather/space_weather.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace omni::environment;

namespace {

std::filesystem::path fixture(const std::string &name) {
  return std::filesystem::path(GENADCS_SPACE_WEATHER_FIXTURES) / name;
}

struct Reference {
  double jd;
  int doy;
  double seconds, lat, lon, f107, f107a, ap;
  std::array<double, 3> density; // 300, 400, 550 km
};

const std::array<Reference, 7> pymsis{{
    {2460373.5, 64, 0.0, 10.0, -60.0, 145.5, 156.7, 9.0,
     {2.6784000364821203e-11, 4.381049776430723e-12, 4.179348111078146e-13}},
    {2460441.0, 131, 43200.0, 45.0, 7.0, 233.2, 176.2, 105.0,
     {6.214549708172257e-11, 1.381878812767301e-11, 2.1353006168789435e-12}},
    {2460441.5, 132, 0.0, -30.0, 150.0, 223.4, 177.1, 271.0,
     {6.324731710583009e-11, 1.4198618843164201e-11, 2.1148165683937403e-12}},
    {2460442.2708333335, 132, 66600.0, 60.0, -100.0, 223.4, 177.1, 271.0,
     {7.892747566629055e-11, 1.8131728757309062e-11, 2.9744078294119403e-12}},
    {2460442.75, 133, 21600.0, 0.0, 0.0, 213.7, 178.0, 53.0,
     {4.138067319359173e-11, 6.797019544424465e-12, 6.269882616566358e-13}},
    {2460522.625, 213, 10800.0, -51.6, 20.0, 221.6, 221.7, 15.0,
     {3.017830429996593e-11, 4.550046537460384e-12, 3.8190999841758444e-13}},
    {2460528.4583333335, 218, 82800.0, 51.6, 200.0, 240.8, 221.6, 8.0,
     {4.844879358811838e-11, 1.0458616611641602e-11, 1.552341805446944e-12}},
}};

bool same(const SpaceWeatherValues &v, double f107, double f107a, double ap) {
  return v.f107 == f107 && v.f107a == f107a && v.ap == ap;
}

template <class F> bool throws(F &&function) {
  try {
    function();
  } catch (const std::exception &) {
    return true;
  }
  return false;
}

} // namespace

int main() {
  const auto record = SpaceWeather::from_csv(fixture("SW-2024-03_2024-08.csv"));
  // The first row (2024-03-01) has no previous-day F10.7, so the record
  // starts on 2024-03-02 (JD 2460371.5) and ends at 2024-08-06T00:00.
  CHECK(record.start_jd() == 2460371.5);
  CHECK(record.end_jd() == 2460528.5);
  CHECK(record.size() == 157U);
  // 2024-05-11: F10.7_OBS of 05-10 = 223.4, CENTER81 177.1, AP_AVG 271.
  CHECK(same(record.indices(2460441.5), 223.4, 177.1, 271.0));
  // One second earlier is still 2024-05-10.
  CHECK(same(record.indices(2460441.5 - 1.0 / 86400.0), 233.2, 176.2, 105.0));
  // 2024-07-30 observed 400.7 sfu (a burst); 07-31 uses that day's CENTER81.
  CHECK(record.indices(2460522.625).f107 == 221.6);
  // Only 07-31 uses a non-observed F10.7 (07-30's burst, replaced by the mean).
  CHECK(record.estimated().size() == 157U);
  CHECK(std::count(record.estimated().begin(), record.estimated().end(),
                   true) == 1);
  // Both Julian dates end in .5 at midnight, so the day offset is integral.
  constexpr std::size_t july31 = 2460522U - 2460371U;
  CHECK(record.estimated()[july31]);
  CHECK(throws([&] { (void)record.indices(2460371.4); }));
  CHECK(throws([&] { (void)record.indices(2460528.5); }));
  for (const auto &row : pymsis) {
    CHECK(same(record.indices(row.jd), row.f107, row.f107a, row.ap));
  }

  // Density with the looked-up indices against pymsis (C port vs Fortran
  // differ by about 2e-6 at fixed inputs).
  const std::array<double, 7> no_history{-1, -1, -1, -1, -1, -1, -1};
  double worst = 0.0;
  for (const auto &row : pymsis) {
    const auto v = record.indices(row.jd);
    const std::array<double, 3> altitudes{300.0, 400.0, 550.0};
    for (std::size_t k = 0; k < 3; ++k) {
      const double density = nrlmsise_density_geodetic(
          row.doy, row.seconds, altitudes[k], row.lat, row.lon, v.f107,
          v.f107a, v.ap, true, no_history);
      worst = std::max(worst, std::abs(density / row.density[k] - 1.0));
    }
  }
  CHECK(worst < 1e-5);

  // Synthetic file: PRM rows skipped, record ends at the first row without
  // Ap, and the 450 and 0 sfu observations take their own day's CENTER81.
  const auto synthetic = std::make_shared<const SpaceWeather>(
      SpaceWeather::from_csv(fixture("SW-synthetic.csv")));
  CHECK(synthetic->start_jd() == 2462503.5);
  CHECK(synthetic->end_jd() == 2462506.5);
  CHECK((synthetic->f107() == std::vector<double>{100.0, 120.0, 130.0}));
  CHECK((synthetic->f107a() == std::vector<double>{120.0, 130.0, 115.0}));
  CHECK((synthetic->ap() == std::vector<double>{7.0, 9.0, 11.0}));
  // Flags follow the previous day: 01-01 observed, 01-02 burst, 01-03 0 sfu
  // (the 01-04 PRD flag would belong to 01-05, which is not recorded).
  CHECK((synthetic->estimated() == std::vector<bool>{false, true, true}));
  {
    // An INT row flags the next day.
    const auto path = std::filesystem::temp_directory_path() /
                      "genadcs_space_weather_int.csv";
    std::ofstream(path) << "DATE,AP_AVG,F10.7_OBS,F10.7_DATA_TYPE,"
                           "F10.7_OBS_CENTER81\n"
                           "2030-01-01,5,100.0,OBS,110.0\n"
                           "2030-01-02,6,101.0,INT,111.0\n"
                           "2030-01-03,7,102.0,OBS,112.0\n";
    const auto interpolated = SpaceWeather::from_csv(path);
    std::filesystem::remove(path);
    CHECK((interpolated.f107() == std::vector<double>{100.0, 101.0}));
    CHECK((interpolated.estimated() == std::vector<bool>{false, true}));
  }
  CHECK((SpaceWeather(2462503.5, {1.0, 2.0}, {1.0, 2.0}, {1.0, 2.0})
             .estimated() == std::vector<bool>{false, false}));

  // Pinned, then recorded, then fallback.
  CHECK(same(SpaceWeatherIndices{}.at(2462504.0), 150.0, 150.0, 4.0));
  SpaceWeatherIndices settings;
  settings.record = synthetic;
  settings.pinned[2] = 20.0;
  CHECK(same(settings.at(2462505.0), 120.0, 130.0, 20.0));
  CHECK(same(settings.at(2462503.4), 150.0, 150.0, 20.0));
  CHECK(same(settings.at(2462506.5), 150.0, 150.0, 20.0));

  // The model's density uses its indices; the default matches the fixed case.
  const Eigen::Vector3d position(6'778'137.0, 0.0, 0.0);
  const double jd = 2460441.5;
  const double fixed =
      nrlmsise_density(position, jd, 150.0, 150.0, 4.0, true, no_history);
  CHECK(Nrlmsise00().density(position, jd) == fixed);
  SpaceWeatherIndices storm;
  storm.record = std::make_shared<const SpaceWeather>(record);
  const Nrlmsise00 model(storm);
  CHECK(same(model.indices(jd), 223.4, 177.1, 271.0));
  CHECK(model.density(position, jd) ==
        nrlmsise_density(position, jd, 223.4, 177.1, 271.0, true, no_history));
  CHECK(model.density(position, jd) > fixed);

  // Invalid inputs.
  CHECK(throws([] { SpaceWeather(2462503.0, {1.0}, {1.0}, {1.0}); }));
  CHECK(throws([] { SpaceWeather(2462503.5, {}, {}, {}); }));
  CHECK(throws([] { SpaceWeather(2462503.5, {1.0}, {1.0, 2.0}, {1.0}); }));
  CHECK(throws([] { SpaceWeather(2462503.5, {NAN}, {1.0}, {1.0}); }));
  CHECK(throws([] {
    SpaceWeather(2462503.5, {1.0}, {1.0}, {1.0}, std::vector<bool>{true, false});
  }));
  CHECK(throws([] { (void)SpaceWeather::from_csv(fixture("missing.csv")); }));
  return 0;
}
