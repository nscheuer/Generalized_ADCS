// Native tests of the C++ SGP4/SDP4 kernel, TLE I/O and TLE fit.
//
// Reference numbers (independent of GenADCS): TEME rows are sgp4 2.27
// Satrec (the Vallado et al. 2006 C++ code, WGS-72, opsmode 'i') on cases of
// the SGP4-VER.TLE verification set, checked against the published
// tcppver.out; GCRF rows are Skyfield 1.55 EarthSatellite.at GCRS vectors.
// Generator: GenADCS/tests/conformance/propagation/generate_sgp4_reference.py.
#include "propagation/orbital_propagators/sgp4_orbit_propagator.hpp"
#include "propagation/orbital_propagators/tle.hpp"
#include "propagation/uncoupled.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
int failures = 0;
#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond     \
                << '\n';                                                       \
      ++failures;                                                              \
    }                                                                          \
  } while (0)

const double kNaN = std::numeric_limits<double>::quiet_NaN();

struct TemeCase {
  const char *line1;
  const char *line2;
  double tsince;
  int error;
  double r[3];
  double v[3];
};

struct GcrfCase {
  const char *line1;
  const char *line2;
  double jd;
  double r[3];
  double v[3];
};

const TemeCase kTeme[] = {
    {"1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
     "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
     0.0, 0, {7022.465292664, -1400.082967554, 0.039951554}, {1.893841014513, 6.40589375921, 4.534807250355}},
    {"1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
     "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
     2160.0, 0, {190.197969879, 7746.966536135, 5110.006754119}, {-6.112325142014, 1.52700818352, -0.139152357883}},
    {"1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
     "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
     4320.0, 0, {-9060.473735694, 4658.709525023, 813.686731534}, {-2.232832782743, -4.110453489937, -3.157345433457}},
    {"1 04632U 70093B   04031.91070959 -.00000084  00000-0  10000-3 0  9955",
     "2 04632  11.4628 273.1101 1450506 207.6000 143.9350  1.20231981 44145",
     -5064.0, 0, {-32982.568701013, -11125.549966088, -6803.284727715}, {0.617446995613, -3.379240040601, 0.085954706659}},
    {"1 04632U 70093B   04031.91070959 -.00000084  00000-0  10000-3 0  9955",
     "2 04632  11.4628 273.1101 1450506 207.6000 143.9350  1.20231981 44145",
     -4896.0, 0, {-15129.946945449, -36907.745262214, -3487.562567009}, {2.581167186918, -1.524204736894, 0.504805762626}},
    {"1 04632U 70093B   04031.91070959 -.00000084  00000-0  10000-3 0  9955",
     "2 04632  11.4628 273.1101 1450506 207.6000 143.9350  1.20231981 44145",
     0.0, 0, {2334.114500848, -41920.44035349, -0.038674374}, {2.82632103201, -0.065091663997, 0.570936053055}},
    {"1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985",
     "2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774",
     0.0, 0, {3988.310226994, 5498.966572352, 0.900558787}, {-3.290032737939, 2.357652819635, 6.496623474957}},
    {"1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985",
     "2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774",
     1440.0, 0, {-2777.146823355, -5663.160317077, -2462.548891232}, {4.915493146039, 0.123328992091, -5.896495090702}},
    {"1 06251U 62025E   06176.82412014  .00008885  00000-0  12808-3 0  3985",
     "2 06251  58.0579  54.0425 0030035 139.1568 221.1854 15.56387291  6774",
     2880.0, 0, {1159.278028972, 5056.601754954, 4353.494185789}, {-5.968060340911, -2.314790405868, 4.23072266909}},
    {"1 11801U          80230.29629788  .01431103  00000-0  14311-1      13",
     "2 11801  46.7916 230.4354 7318036  47.4722  10.4117  2.28537848    13",
     0.0, 0, {7473.371024914, 428.947483124, 5828.748467827}, {5.107155390863, 6.444680304626, -0.186133297342}},
    {"1 11801U          80230.29629788  .01431103  00000-0  14311-1      13",
     "2 11801  46.7916 230.4354 7318036  47.4722  10.4117  2.28537848    13",
     720.0, 0, {14271.290838582, 24110.443090094, -4725.763201432}, {-0.320504528102, 2.679841539187, -2.084054354533}},
    {"1 11801U          80230.29629788  .01431103  00000-0  14311-1      13",
     "2 11801  46.7916 230.4354 7318036  47.4722  10.4117  2.28537848    13",
     1440.0, 0, {9787.878362555, 33753.322496668, -15030.798746254}, {-1.094251552849, 0.923589905617, -1.522311007671}},
    {"1 14128U 83058A   06176.02844893 -.00000158  00000-0  10000-3 0  9627",
     "2 14128  11.4384  35.2134 0011562  26.4582 333.5652  0.98870114 46093",
     0.0, 0, {34747.579326962, 24502.371140789, -1.328329858}, {-1.731642661907, 2.452772615436, 0.608510080692}},
    {"1 14128U 83058A   06176.02844893 -.00000158  00000-0  10000-3 0  9627",
     "2 14128  11.4384  35.2134 0011562  26.4582 333.5652  0.98870114 46093",
     1440.0, 0, {36366.591473955, 22023.542457205, -601.471218211}, {-1.549681545806, 2.571788981157, 0.607057417735}},
    {"1 14128U 83058A   06176.02844893 -.00000158  00000-0  10000-3 0  9627",
     "2 14128  11.4384  35.2134 0011562  26.4582 333.5652  0.98870114 46093",
     2880.0, 0, {37802.253930452, 19433.573300194, -1198.666342264}, {-1.359930579954, 2.677830902827, 0.60250746614}},
    {"1 20413U 83020D   05363.79166667  .00000000  00000-0  00000+0 0  7041",
     "2 20413  12.3514 187.4253 7864447 196.3027 356.5478  0.24690082  7978",
     0.0, 0, {25123.292907415, -13225.499662865, 3249.403518694}, {0.488683419061, 4.79789759346, -0.961119692763}},
    {"1 20413U 83020D   05363.79166667  .00000000  00000-0  00000+0 0  7041",
     "2 20413  12.3514 187.4253 7864447 196.3027 356.5478  0.24690082  7978",
     2880.0, 0, {-175268.652990729, -74319.776254627, 11246.141771595}, {0.217631369875, -0.633731090595, 0.132212490876}},
    {"1 20413U 83020D   05363.79166667  .00000000  00000-0  00000+0 0  7041",
     "2 20413  12.3514 187.4253 7864447 196.3027 356.5478  0.24690082  7978",
     4320.0, 0, {-119384.693964541, -108254.711153716, 19306.395818916}, {1.091093313277, -0.076447478538, 0.038319281603}},
    {"1 23599U 95029B   06171.76535463  .00085586  12891-6  12956-2 0  2905",
     "2 23599   6.9327   0.2849 5782022 274.4436  25.2425  4.47796565123555",
     0.0, 0, {9892.637943407, 35.761449691, -1.082288376}, {3.556643236715, 6.456009375102, 0.78361088985}},
    {"1 23599U 95029B   06171.76535463  .00085586  12891-6  12956-2 0  2905",
     "2 23599   6.9327   0.2849 5782022 274.4436  25.2425  4.47796565123555",
     360.0, 0, {11376.239416781, 12858.971213661, 1563.406601721}, {-1.087665694862, 4.374693346994, 0.532207051063}},
    {"1 23599U 95029B   06171.76535463  .00085586  12891-6  12956-2 0  2905",
     "2 23599   6.9327   0.2849 5782022 274.4436  25.2425  4.47796565123555",
     720.0, 0, {7140.419458837, 20539.254853365, 2501.214693678}, {-2.293173683869, 2.333507911861, 0.282716310797}},
    {"1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
     "2 28057  98.4283 247.6961 0000884  88.1964 271.9322 14.35478080140550",
     0.0, 0, {-2715.282374856, -6619.264368891, -0.01341443}, {-1.008587273275, 0.422782002783, 7.385272941602}},
    {"1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
     "2 28057  98.4283 247.6961 0000884  88.1964 271.9322 14.35478080140550",
     1440.0, 0, {688.160565937, 4124.876189636, 5794.55994449}, {2.810973664728, 5.479585562882, -4.224866315922}},
    {"1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
     "2 28057  98.4283 247.6961 0000884  88.1964 271.9322 14.35478080140550",
     2880.0, 0, {1788.423345804, 1990.50530957, -6640.593377252}, {-2.074169090639, -6.683381288034, -2.562777775602}},
    {"1 28350U 04020A   06167.21788666  .16154492  76267-5  18678-3 0  8894",
     "2 28350  64.9977 345.6130 0024870 260.7578  99.9590 16.47856722116490",
     0.0, 0, {6333.081231282, -1580.828523259, 90.693557204}, {0.714634423442, 3.224246549563, 7.083128132289}},
    {"1 28350U 04020A   06167.21788666  .16154492  76267-5  18678-3 0  8894",
     "2 28350  64.9977 345.6130 0024870 260.7578  99.9590 16.47856722116490",
     840.0, 0, {-3713.795818306, -1382.661251301, -5122.451311359}, {6.090931625542, -3.512629732827, -3.467571745776}},
    {"1 28350U 04020A   06167.21788666  .16154492  76267-5  18678-3 0  8894",
     "2 28350  64.9977 345.6130 0024870 260.7578  99.9590 16.47856722116490",
     1560.0, 1, {kNaN, kNaN, kNaN}, {kNaN, kNaN, kNaN}},
    {"1 29141U 85108AA  06170.26783845  .99999999  00000-0  13519-0 0   718",
     "2 29141  82.4288 273.4882 0015848 277.2124  83.9133 15.93343074  6828",
     0.0, 0, {423.992955239, -6658.122561488, 136.130403564}, {1.00637361288, 0.217309983262, 7.66258789224}},
    {"1 29141U 85108AA  06170.26783845  .99999999  00000-0  13519-0 0   718",
     "2 29141  82.4288 273.4882 0015848 277.2124  83.9133 15.93343074  6828",
     220.0, 0, {-104.0249097, 6304.318214051, 1960.087398815}, {-1.108873823088, 2.259522809253, -7.351147709905}},
    {"1 29141U 85108AA  06170.26783845  .99999999  00000-0  13519-0 0   718",
     "2 29141  82.4288 273.4882 0015848 277.2124  83.9133 15.93343074  6828",
     440.0, 6, {244.634773977, -6304.05892752, -758.413743329}, {1.086463031328, -0.900073376949, 7.797367365636}},
    {"1 33334U 78066F   06174.85818871  .00000620  00000-0  10000-3 0  6809",
     "2 33334  68.4714 236.1303 5602877 123.7484 302.5767  0.00001000 67521",
     0.0, 3, {kNaN, kNaN, kNaN}, {kNaN, kNaN, kNaN}},
    {"1 20413U 83020D   05363.79166667  .00000000  00000-0  00000+0 0  7041",
     "2 20413  12.3514 187.4253 7864447 196.3027 356.5478  0.24690082  7978",
     0.0, 0, {25123.292907415, -13225.499662865, 3249.403518694}, {0.488683419061, 4.79789759346, -0.961119692763}},
    {"1 20413U 83020D   05363.79166667  .00000000  00000-0  00000+0 0  7041",
     "2 20413  12.3514 187.4253 7864447 196.3027 356.5478  0.24690082  7978",
     1844170.0, 0, {-17163.940508328, -48981.47771614, 7620.370848805}, {2.013607876513, 2.625684709679, -0.728516169181}},
    {"1 20413U 83020D   05363.79166667  .00000000  00000-0  00000+0 0  7041",
     "2 20413  12.3514 187.4253 7864447 196.3027 356.5478  0.24690082  7978",
     1844345.0, 6, {4839.047058098, -1699.509948832, -1325.237740224}, {-2.31761417565, 11.889862728838, 0.044723196134}},
};

const GcrfCase kGcrf[] = {
    {"1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
     "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
     2451723.28495062, {7022312.4694, -1400849.3105, -110.8066}, {1894.6178898, 6405.5890353, 4534.9131717}},
    {"1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753",
     "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667",
     2451724.53495062, {-9680250.9748, 2803538.8775, 124338.3823}, {-906.4429534, -4659.297977, -3227.433226}},
    {"1 11801U          80230.29629788  .01431103  00000-0  14311-1      13",
     "2 11801  46.7916 230.4354 7318036  47.4722  10.4117  2.28537848    13",
     2444468.79629788, {7460339.6748, 461101.079, 5842969.7178}, {5079.5336281, 6466.7509856, -176.2289342}},
    {"1 11801U          80230.29629788  .01431103  00000-0  14311-1      13",
     "2 11801  46.7916 230.4354 7318036  47.4722  10.4117  2.28537848    13",
     2444470.04629788, {-12732333.1307, 5032127.1508, -13869683.9909}, {564.3499362, -3828.373591, 3067.5646896}},
    {"1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
     "2 28057  98.4283 247.6961 0000884  88.1964 271.9322 14.35478080140550",
     2453913.28615833, {-2724876.4922, -6615320.3527, 1974.1516}, {-1003.3125715, 424.5432158, 7385.8903505}},
    {"1 28057U 03049A   06177.78615833  .00000060  00000-0  35940-4 0  1836",
     "2 28057  98.4283 247.6961 0000884  88.1964 271.9322 14.35478080140550",
     2453914.53615833, {-1962327.5594, -6248999.5974, -2885460.9752}, {-2023.4614472, -2472.0002988, 6742.9177519}},
};

using omni::propagation::Sgp4Record;
namespace prop = omni::propagation;

void test_teme_reference() {
  // Tolerance: the TEME table is printed to 1e-9 km and 1e-12 km/s; a straight
  // port agrees with the reference C++ to well under 1e-6 km.
  for (const auto &c : kTeme) {
    const Sgp4Record record = prop::tle_record(c.line1, c.line2, false);
    Eigen::Vector3d r, v;
    const int code = prop::sgp4_teme(record, c.tsince, r, v);
    CHECK(code == c.error);
    if (std::isnan(c.r[0])) continue;
    for (int i = 0; i < 3; ++i) {
      CHECK(std::abs(r[i] - c.r[i]) < 1e-6);
      CHECK(std::abs(v[i] - c.v[i]) < 1e-9);
    }
  }
}

void test_gcrf_against_skyfield() {
  // The package frame model agrees with Skyfield's IAU 2000A path to
  // 0.17 arcsec, so allow 0.17 arcsec of arc plus 1 m (and 1 mm/s).
  constexpr double arcsec = 3.14159265358979323846 / 180.0 / 3600.0;
  for (const auto &c : kGcrf) {
    const Sgp4Record record = prop::tle_record(c.line1, c.line2);
    Eigen::Vector3d r, v;
    CHECK(prop::sgp4_gcrf(record, c.jd, r, v) == 0);
    const Eigen::Vector3d r_ref(c.r[0], c.r[1], c.r[2]);
    const Eigen::Vector3d v_ref(c.v[0], c.v[1], c.v[2]);
    CHECK((r - r_ref).norm() < 0.17 * arcsec * r_ref.norm() + 1.0);
    CHECK((v - v_ref).norm() < 0.17 * arcsec * v_ref.norm() + 1e-3);
  }
}

void test_checksum_and_parse() {
  // Published TLE lines with their published column-69 checksums.
  const std::string l1 = "1 00005U 58002B   00179.78495062  .00000023  00000-0  28098-4 0  4753";
  const std::string l2 = "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157413667";
  CHECK(prop::tle_checksum(l1) == 3);
  CHECK(prop::tle_checksum(l2) == 7);
  const auto t = prop::parse_tle(l1, l2);
  CHECK(t.satnum == 5);
  CHECK(t.classification == 'U');
  constexpr double deg = 3.14159265358979323846 / 180.0;
  CHECK(std::abs(t.elements.inclo - 34.2682 * deg) < 1e-15);
  CHECK(std::abs(t.elements.ecco - 0.1859667) < 1e-15);
  CHECK(std::abs(t.elements.bstar - 0.28098e-4) < 1e-18);
  // 2000 day 179.78495062 = JD 2451543.5 + 179.78495062.
  CHECK(std::abs(t.elements.epoch_jd - 2451723.28495062) < 1e-9);
  CHECK(std::abs(t.elements.no_kozai - 10.82419157 * 2.0 * 3.14159265358979323846 / 1440.0) < 1e-15);
  std::string bad = l1;
  bad[68] = '4';
  bool threw = false;
  try {
    prop::parse_tle(bad, l2);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
  // Alpha-5 catalogue numbers: A0000 is 100000, Z9999 is 339999.
  std::string a5l1 = l1, a5l2 = l2;
  a5l1.replace(2, 5, "A0005");
  a5l2.replace(2, 5, "A0005");
  CHECK(prop::parse_tle(a5l1, a5l2, false).satnum == 100005);
}

void test_bstar_field_and_format() {
  CHECK(prop::tle_bstar_field(0.0) == " 00000-0");
  CHECK(prop::tle_bstar_field(0.28098e-4) == " 28098-4");
  CHECK(prop::tle_bstar_field(-0.11606e-3) == "-11606-3");
  // 0.999996e-3 rounds up to 100000 and carries into the exponent.
  CHECK(prop::tle_bstar_field(0.999996e-3) == " 10000-2");
  CHECK(prop::tle_bstar_field(0.5) == " 50000+0");
  bool threw = false;
  try {
    prop::tle_bstar_field(1e12);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
  // Formatting then parsing returns the same lines (TLE precision values).
  constexpr double deg = 3.14159265358979323846 / 180.0;
  const auto lines = prop::format_tle(2451723.28495062, 34.2682 * deg,
                                      348.7242 * deg, 0.1859667, 331.7664 * deg,
                                      19.3264 * deg, 10.82419157, 0.28098e-4, 5, 'U');
  CHECK(lines.first == "1 00005U 00000A   00179.78495062  .00000000  00000-0  28098-4 0  9994");
  CHECK(lines.second == "2 00005  34.2682 348.7242 1859667 331.7664  19.3264 10.82419157000007");
  CHECK(lines.first.size() == 69 && lines.second.size() == 69);
  const auto t = prop::parse_tle(lines.first, lines.second);
  const auto again = prop::format_tle(t.elements.epoch_jd, t.elements.inclo,
                                      t.elements.nodeo, t.elements.ecco,
                                      t.elements.argpo, t.elements.mo,
                                      t.elements.no_kozai * 1440.0 / (2.0 * 3.14159265358979323846),
                                      t.elements.bstar, t.satnum, t.classification);
  CHECK(again == lines);
}

void test_average_bstar() {
  // 1 kg cube, six 0.01 m^2 faces with Cd 2.2: sum Cd A / 4 = 0.033 m^2 and
  // B* = 0.5 * 0.15696615 * 0.033 / 1 = 0.002589941475 by hand.
  Eigen::VectorXd areas = Eigen::VectorXd::Constant(6, 0.01);
  Eigen::VectorXd cds = Eigen::VectorXd::Constant(6, 2.2);
  CHECK(std::abs(prop::average_bstar(areas, cds, 1.0) - 0.002589941475) < 1e-15);
  bool threw = false;
  try {
    prop::average_bstar(areas, cds, 0.0);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
}

void test_fit_recovers_tle() {
  // Sample SGP4 at the TLE epoch and fit; the original TLE is the reference.
  // The fit stops once the position matches within the TLE rounding floor,
  // so the elements agree to a few units of their last printed digit.
  constexpr double deg = 3.14159265358979323846 / 180.0;
  const char *cases[][2] = {
      {kTeme[0].line1, kTeme[0].line2},    // 00005, e = 0.186
      {kTeme[21].line1, kTeme[21].line2},  // 28057, near-circular polar LEO
      {kTeme[9].line1, kTeme[9].line2},    // 11801, deep space, e = 0.73
  };
  for (const auto &c : cases) {
    const auto original = prop::parse_tle(c[0], c[1]);
    const Sgp4Record record = sgp4_init(original.elements);
    Eigen::Vector3d r, v;
    CHECK(prop::sgp4_gcrf(record, original.elements.epoch_jd, r, v) == 0);
    const auto fit = prop::fit_tle(r, v, original.elements.epoch_jd,
                                   original.elements.bstar);
    CHECK(fit.residual_m <= std::max(20.0, r.norm() * 1e-4 * deg));
    const auto fitted = prop::parse_tle(fit.lines.first, fit.lines.second);
    CHECK(std::abs(fitted.elements.inclo - original.elements.inclo) <= 2e-4 * deg);
    CHECK(std::abs(fitted.elements.ecco - original.elements.ecco) <= 5e-7);
    CHECK(std::abs(fitted.elements.no_kozai - original.elements.no_kozai) * 1440.0 /
              (2.0 * 3.14159265358979323846) <= 2e-6);
  }
  // Circular equatorial LEO: equinoctial elements keep the fit regular.
  const double mu = prop::kTleEarthMu, radius = 7.0e6;
  const Eigen::Vector3d r0(radius, 0.0, 0.0), v0(0.0, std::sqrt(mu / radius), 0.0);
  const auto fit = prop::fit_tle(r0, v0, 2461000.5);
  CHECK(fit.residual_m <= 20.0);
}

void test_errors_and_propagator() {
  // 33334 has mean motion 1e-5 rev/day: SGP4 error 3 already at epoch.
  const TemeCase &bad = kTeme[30];
  const Sgp4Record record = prop::tle_record(bad.line1, bad.line2, false);
  CHECK(record.init_error == bad.error);
  bool threw = false;
  try {
    prop::SGP4OrbitPropagator p(10.0, record);
  } catch (const std::domain_error &error) {
    threw = std::string(error.what()).find("SGP4 error 3") == 0;
  }
  CHECK(threw);
  // The propagator evaluates at absolute time: a 10 s grid lands on the
  // reference rows of 28057 at tsince 0 and 1440 min.
  const TemeCase &c0 = kTeme[21];
  const Sgp4Record leo = prop::tle_record(c0.line1, c0.line2);
  const prop::SGP4OrbitPropagator p(60.0, leo);
  Eigen::VectorXd y = Eigen::VectorXd::Zero(13);
  y[0] = 1.0;
  const auto [times, rows] = p.integrate(y, leo.elements.epoch_jd, 86400.0, 1440);
  CHECK(times.size() == 2 && times.back() == 86400.0);
  // Two 10 us steps fit within one Julian-date tick. Distances from
  // Satrec.sgp4_tsince (sgp4 2.27) at 10 and 20 us for 28057.
  const prop::SGP4OrbitPropagator fine(1e-5, leo);
  const auto step = fine.step(y, leo.elements.epoch_jd, 1e-5);
  const auto resumed = fine.integrate(y, leo.elements.epoch_jd, 1e-5, 1, {}, 1e-5);
  const Eigen::Vector3d start = rows.row(0).segment<3>(7).transpose();
  CHECK(std::abs((step.segment<3>(7) - start).norm() - 0.149316217) < 1e-6);
  CHECK(std::abs((resumed.second.row(0).segment<3>(7).transpose() - start).norm()
                 - 0.074658118) < 1e-6);
  CHECK((resumed.second.row(1).transpose() - step).norm() < 1e-6);
  Eigen::Vector3d r, v;
  prop::sgp4_gcrf_tsince(leo, 1440.0, leo.elements.epoch_jd + 1.0, r, v);
  CHECK((rows.row(1).segment<3>(7).transpose() - r).norm() < 1e-3);
  threw = false;
  try {
    prop::SGP4OrbitPropagator zero(0.0, leo);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  CHECK(threw);
}
void test_split_loop() {
  // integrate_uncoupled flies SGP4 at absolute time: every recorded row
  // equals SGP4 evaluated directly at that time; attitude still integrates.
  const Sgp4Record leo = prop::tle_record(kTeme[21].line1, kTeme[21].line2);
  const double jd = leo.elements.epoch_jd + 0.25;
  prop::Runtime runtime;
  runtime.mu = 3.986004415e14;
  runtime.radius = 6378137.0;
  runtime.mass = 10.0;
  runtime.zonals = Eigen::VectorXd::Zero(5);
  runtime.wheel_commands.resize(0);
  Eigen::VectorXd y = Eigen::VectorXd::Zero(13);
  y << 1, 0, 0, 0, 0, 0, 0.1, 7.0e6, 0, 0, 0, 7500, 0;
  const auto [times, rows] = prop::integrate_uncoupled(
      y, runtime.mu, jd, 10.0, 95.0, 3, "rk4", {}, &runtime, nullptr, 1,
      nullptr, false, &leo, {}, 1e-5);
  CHECK(times.size() == 5 && times.back() == 95.0);
  for (std::size_t k = 0; k < times.size(); ++k) {
    Eigen::Vector3d r, v;
    const double elapsed = 1e-5 + times[k];
    prop::sgp4_gcrf_tsince(leo, (jd - leo.elements.epoch_jd) * 1440.0 + elapsed / 60.0,
                           jd + elapsed / 86400.0, r, v);
    const auto row = static_cast<Eigen::Index>(k);
    CHECK((rows.row(row).segment<3>(7).transpose() - r).norm() < 1e-6);
    CHECK((rows.row(row).segment<3>(10).transpose() - v).norm() < 1e-9);
  }
  CHECK(std::abs(rows.row(4).head<4>().norm() - 1.0) < 1e-12);
  // Zonal terms are rejected; a drag force is accepted as the B* source.
  prop::Runtime zonal;
  zonal.mu = runtime.mu;
  zonal.radius = runtime.radius;
  zonal.zonals = Eigen::VectorXd::Zero(5);
  zonal.zonals[2] = 1.08262668e-3;
  bool threw = false;
  try {
    prop::integrate_uncoupled(y, zonal.mu, jd, 10.0, 20.0, 1, "rk4", {}, &zonal,
                              nullptr, 1, nullptr, false, &leo);
  } catch (const std::invalid_argument &error) {
    threw = std::string(error.what()).find("cannot apply zonal gravity terms") !=
            std::string::npos;
  }
  CHECK(threw);
  prop::Runtime drag;
  drag.mu = runtime.mu;
  drag.radius = runtime.radius;
  drag.mass = 10.0;
  drag.zonals = Eigen::VectorXd::Zero(5);
  drag.drag_force = true;
  drag.wheel_commands.resize(0);
  const auto with_drag = prop::integrate_uncoupled(
      y, drag.mu, jd, 10.0, 20.0, 1, "rk4", {}, &drag, nullptr, 1, nullptr, false, &leo);
  CHECK(with_drag.first.size() == 3);
}
} // namespace

int main() {
  test_teme_reference();
  test_gcrf_against_skyfield();
  test_checksum_and_parse();
  test_bstar_field_and_format();
  test_average_bstar();
  test_fit_recovers_tle();
  test_errors_and_propagator();
  test_split_loop();
  if (failures) {
    std::cerr << failures << " SGP4 checks failed\n";
    return 1;
  }
  std::cout << "SGP4 propagation passed\n";
  return 0;
}
