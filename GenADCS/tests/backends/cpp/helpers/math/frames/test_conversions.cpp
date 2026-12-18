#include "conversions.hpp"
#include <Eigen/LU>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x))                                                                  \
      throw std::runtime_error("failed: " #x);                                 \
  } while (false)
using namespace omni::frames;

namespace {
constexpr double kArcsecond = 3.14159265358979323846 / (180.0 * 3600.0);

struct EarthOrientationReference {
  double jd_ut1;
  double jd_tt;
  double gcrf_to_itrs[9];
  double gcrf_to_teme[9];
};

// Row-major GCRF->ITRS and GCRF->TEME from skyfield 1.55, computed offline
// with its built-in timescale: t = ts.tt_jd(jd_tt), jd_ut1 = t.ut1,
// skyfield.framelib.itrs.rotation_at(t) (no polar-motion table) and
// skyfield.sgp4lib.TEME.rotation_at(t). Epochs: 2000-01-01T12, 2020-01-01T00
// and 2026-12-02T06 TT. skyfield uses IAU 2000A/2006 and this library uses
// IAU-76/80 with four nutation terms; the two differ by at most 0.17 arcsec
// over 1990-2031.
const EarthOrientationReference kSkyfieldEarthOrientation[] = {
    {2451544.999261239,
     2451545.0,
     {0.176980589721, -0.984214341667, -0.000022793665, 0.984214341562,
      0.176980588974, 0.000031477293, -0.000026946367, -0.000028004722,
      0.999999999245},
     {0.999999999637, 0.000000010210, 0.000026946367, -0.000000010964,
      0.999999999608, 0.000028004722, -0.000026946367, -0.000028004722,
      0.999999999245}},
    {2458849.499197209,
     2458849.5,
     {-0.166351627745, 0.986066441408, 0.000330266197, -0.986064644616,
      -0.166351955121, 0.001882462611, 0.001911173636, -0.000012513101,
      0.999998173628},
     {0.999988172929, -0.004472278729, -0.001911210485, 0.004472294476,
      0.999989999233, 0.000003965652, 0.001911173636, -0.000012513101,
      0.999998173628}},
    {2461376.7492002402,
     2461376.75,
     {-0.942437252261, 0.334373911254, 0.002472453014, -0.334372686583,
      -0.942440495081, 0.000905372172, 0.002632872677, 0.000026535705,
      0.999996533633},
     {0.999978415592, -0.006019752732, -0.002632665236, 0.006019662006,
      0.999981880772, -0.000042384375, 0.002632872677, 0.000026535705,
      0.999996533633}},
};

Matrix3 row_major(const double (&values)[9]) {
  Matrix3 result;
  result << values[0], values[1], values[2], values[3], values[4], values[5],
      values[6], values[7], values[8];
  return result;
}

double rotation_angle_arcsec(const Matrix3 &actual, const Matrix3 &expected) {
  const Matrix3 error = actual * expected.transpose();
  const Vector3 axial(error(2, 1) - error(1, 2), error(0, 2) - error(2, 0),
                      error(1, 0) - error(0, 1));
  return std::atan2(0.5 * axial.norm(), 0.5 * (error.trace() - 1.0)) /
         kArcsecond;
}
} // namespace

int main() {
  constexpr double jd = 2451545.0;
  FrameContext context;
  context.jd_ut1 = jd;
  context.jd_tt = jd;
  context.position_gcrf = Vector3(7e6, 0, 0);
  context.velocity_gcrf = Vector3(0, 7500, 0);
  context.quaternion_body_from_gcrf = Quaternion(1, 0, 0, 0);
  for (Frame target :
       {Frame::Gcrf, Frame::Ecef, Frame::Teme, Frame::Lvlh, Frame::Body}) {
    const auto matrix = frame_rotation(Frame::Gcrf, target, context);
    CHECK((matrix * matrix.transpose()).isApprox(Matrix3::Identity(), 2e-12));
    CHECK(std::abs(matrix.determinant() - 1.0) < 2e-12);
  }
  CHECK(frame_rotation(Frame::Gcrf, Frame::Gcrf).isApprox(Matrix3::Identity()));
  CHECK(ecef_to_gcrf_matrix(jd, jd).isApprox(
      gcrf_to_ecef_matrix(jd, jd).transpose(), 1e-14));
  CHECK(teme_to_gcrf_matrix(jd).isApprox(gcrf_to_teme_matrix(jd).transpose(),
                                         1e-14));
  CHECK(ecef_to_teme_matrix(jd).isApprox(teme_to_ecef_matrix(jd).transpose(),
                                         1e-14));

  for (const auto &reference : kSkyfieldEarthOrientation) {
    CHECK(rotation_angle_arcsec(
              gcrf_to_ecef_matrix(reference.jd_ut1, reference.jd_tt),
              row_major(reference.gcrf_to_itrs)) < 0.5);
    CHECK(rotation_angle_arcsec(gcrf_to_teme_matrix(reference.jd_tt),
                                row_major(reference.gcrf_to_teme)) < 0.5);
  }
  // IERS Conventions (2010), ch. 5: (xp, yp) locate the CIP in the terrestrial
  // frame, with y towards 90 deg W, so the TEME/PEF pole maps to (xp, -yp) to
  // first order.
  const double xp = 0.3 * kArcsecond;
  const double yp = 0.4 * kArcsecond;
  const Vector3 celestial_pole =
      teme_to_ecef_matrix(jd, xp, yp) * Vector3::UnitZ();
  CHECK(std::abs(celestial_pole.x() - xp) < 1e-13);
  CHECK(std::abs(celestial_pole.y() + yp) < 1e-13);

  // The exact matrix rate against Richardson-extrapolated central
  // differences over power-of-two day steps (exact Julian dates). Near J2000
  // the reference is good to 1e-13; at current epochs the rounding of the
  // 8e8 s GMST argument limits it to a few parts in 1e10.
  for (const auto &[jd_ut1, tolerance] : {std::pair<double, double>{2451545.25, 1e-11},
                                          std::pair<double, double>{2460800.375, 1e-8}}) {
    const double jd_tt = jd_ut1 + 69.184 / 86400.0;
    const auto [matrix, rate] = gcrf_to_ecef_matrix_and_rate(jd_ut1, jd_tt, xp, yp);
    CHECK((matrix - gcrf_to_ecef_matrix(jd_ut1, jd_tt, xp, yp)).norm() < 1e-15);
    CHECK((rate - gcrf_to_ecef_matrix_rate(jd_ut1, jd_tt, xp, yp)).norm() == 0.0);
    Matrix3 numeric = Matrix3::Zero();
    {
      // Richardson table over steps 2^-6 .. 2^-10 day.
      constexpr int levels = 5;
      std::vector<std::vector<Matrix3>> rows(levels);
      for (int i = 0; i < levels; ++i) {
        const double h = std::ldexp(1.0, -6 - i);
        rows[i].push_back((gcrf_to_ecef_matrix(jd_ut1 + h, jd_tt + h, xp, yp) -
                           gcrf_to_ecef_matrix(jd_ut1 - h, jd_tt - h, xp, yp)) /
                          (2.0 * h * 86400.0));
        double factor = 4.0;
        for (int k = 1; k <= i; ++k, factor *= 4.0) {
          rows[i].push_back(rows[i][k - 1] +
                            (rows[i][k - 1] - rows[i - 1][k - 1]) / (factor - 1.0));
        }
      }
      numeric = rows.back().back();
    }
    CHECK((rate - numeric).cwiseAbs().maxCoeff() < tolerance * rate.cwiseAbs().maxCoeff());
    // Dominated by the Earth's spin about the pole.
    CHECK(std::abs(std::abs((rate * matrix.transpose())(1, 0)) - 7.2921e-5) < 1e-8);
  }

  const auto lvlh =
      gcrf_to_lvlh_matrix(*context.position_gcrf, *context.velocity_gcrf);
  CHECK(lvlh.isApprox(Matrix3::Identity(), 1e-14));
  Vector3 zero = Vector3::Zero();
  bool rejected = false;
  try {
    (void)gcrf_to_lvlh_matrix(zero, *context.velocity_gcrf);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    (void)frame_rotation(Frame::Gcrf, Frame::Ecef);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    (void)parse_frame("invalid");
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    FrameContext missing;
    missing.jd_ut1 = jd;
    (void)frame_rotation(Frame::Gcrf, Frame::Teme, missing);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    FrameContext missing;
    (void)frame_rotation(Frame::Gcrf, Frame::Lvlh, missing);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    FrameContext missing;
    (void)frame_rotation(Frame::Gcrf, Frame::Body, missing);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  rejected = false;
  try {
    (void)gcrf_to_ecef_matrix(std::numeric_limits<double>::quiet_NaN(), jd);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
  Vector3 parallel;
  parallel << 2, 0, 0;
  rejected = false;
  try {
    (void)gcrf_to_lvlh_matrix(*context.position_gcrf, parallel);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);

  Vector3 x;
  x << 1, -2, 3;
  const auto converted = convert_vector(x, Frame::Gcrf, Frame::Ecef, context);
  CHECK(convert_vector(converted, Frame::Ecef, Frame::Gcrf, context)
            .isApprox(x, 2e-12));
  const auto equator = ecef_to_geodetic(Vector3(6378137.0, 0, 0));
  CHECK(std::abs(equator[0]) < 1e-10 && std::abs(equator[1]) < 1e-10 &&
        std::abs(equator[2]) < 1e-9);
  const auto pole = ecef_to_geodetic(Vector3(0, 0, 6356752.314245));
  CHECK(std::abs(pole[0] - 90.0) < 1e-8);
  CHECK(std::abs(pole[2]) < 1e-6);
  const auto south_pole = ecef_to_geodetic(Vector3(0, 0, -6356752.314245));
  CHECK(std::abs(south_pole[0] + 90.0) < 1e-8);
  CHECK(std::abs(ecef_to_geodetic(Vector3(0, -6378137.0, 0))[1] + 90.0) <
        1e-10);
  CHECK(std::abs(ecef_to_geodetic(Vector3(-6378137.0, 0, 0))[1] - 180.0) <
        1e-10);
  rejected = false;
  Vector3 nonfinite = Vector3::Zero();
  nonfinite[0] = std::numeric_limits<double>::infinity();
  try {
    (void)ecef_to_geodetic(nonfinite);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  CHECK(rejected);
}
