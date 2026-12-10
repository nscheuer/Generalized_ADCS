use super::*;

// NOAA WMM2025 test values (WMM2025_TEST_VALUES.txt, published with the
// WMM2025 report): decimal year, height above the WGS84 ellipsoid [km],
// geodetic latitude and longitude [deg], X north, Y east, Z down [nT].
const NOAA: [[f64; 7]; 12] = [
    [2025.0, 0.0, 80.0, 0.0, 6521.6, 145.9, 54791.5],
    [2025.0, 0.0, 0.0, 120.0, 39677.8, -109.6, -10580.2],
    [2025.0, 0.0, -80.0, 240.0, 6117.5, 15751.9, -52022.5],
    [2025.0, 100.0, 80.0, 0.0, 6216.0, 92.4, 52598.8],
    [2025.0, 100.0, 0.0, 120.0, 37688.6, -96.2, -10152.1],
    [2025.0, 100.0, -80.0, 240.0, 5907.6, 14780.3, -49540.7],
    [2027.5, 0.0, 80.0, 0.0, 6500.8, 294.5, 54869.4],
    [2027.5, 0.0, 0.0, 120.0, 39701.6, -167.4, -10381.8],
    [2027.5, 0.0, -80.0, 240.0, 6200.7, 15730.3, -51783.7],
    [2027.5, 100.0, 80.0, 0.0, 6196.7, 233.8, 52670.5],
    [2027.5, 100.0, 0.0, 120.0, 37711.5, -148.7, -9969.8],
    [2027.5, 100.0, -80.0, 240.0, 5984.0, 14760.1, -49317.7],
];

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[test]
fn wmm2025_matches_noaa_test_values() {
    let model = NativeMagneticField::wmm().unwrap();
    let (a, f) = (6378.137, 1.0 / 298.257223563);
    let e2 = f * (2.0 - f);
    for [year, height, lat_deg, lon_deg, x, y, z] in NOAA {
        let (lat, lon) = (lat_deg.to_radians(), lon_deg.to_radians());
        let n = a / (1.0 - e2 * lat.sin() * lat.sin()).sqrt();
        let ecef = [
            1000.0 * (n + height) * lat.cos() * lon.cos(),
            1000.0 * (n + height) * lat.cos() * lon.sin(),
            1000.0 * (n * (1.0 - e2) + height) * lat.sin(),
        ];
        // UTC Julian dates of 2025.0 and 2027.5 (2027-07-02T12:00).
        let jd = if year == 2025.0 { 2460676.5 } else { 2461589.0 };
        // The model rotates GCRF to ECEF internally; the same rotation
        // round-trips the test point, so only the field model is compared.
        let rot = native_rotation(jd).unwrap();
        let inertial: [f64; 3] = std::array::from_fn(|j| (0..3).map(|i| rot[i][j] * ecef[i]).sum());
        let field = model.field_inertial_tesla(inertial, jd).unwrap();
        let b: [f64; 3] = std::array::from_fn(|i| 1e9 * dot(rot[i], field));
        let north = [-lat.sin() * lon.cos(), -lat.sin() * lon.sin(), lat.cos()];
        let east = [-lon.sin(), lon.cos(), 0.0];
        let down = [-lat.cos() * lon.cos(), -lat.cos() * lon.sin(), -lat.sin()];
        // Published values are rounded to 0.1 nT.
        for (got, expected) in [(dot(b, north), x), (dot(b, east), y), (dot(b, down), z)] {
            assert!((got - expected).abs() < 0.06, "{year} {lat_deg} {lon_deg}: {got} vs {expected}");
        }
    }
}

#[test]
fn wmm2025_rejects_dates_outside_2025_to_2029() {
    let model = NativeMagneticField::wmm().unwrap();
    let position = [6_778_137.0, 0.0, 0.0];
    assert!(model.field_inertial_tesla(position, 2460676.0).is_err()); // 2024-12-31T12
    assert!(model.field_inertial_tesla(position, 2462502.5).is_err()); // 2030-01-01
    assert!(model.field_inertial_tesla(position, 2462502.4).is_ok());
    assert!(model.field_inertial_tesla([0.0; 3], 2460676.5).is_err());
}
