//! Space-weather record and NRLMSISE-00 density with recorded indices.
//!
//! Expected indices are read by hand from the CelesTrak rows in
//! tests/fixtures/space_weather; densities are pymsis 0.13 (NRLMSISE-00
//! Fortran, version=0) values from generate_space_weather_literals.py.
use super::*;

fn fixture(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../tests/fixtures/space_weather")
        .join(name)
}

// UTC JD, day of year, seconds of day, lat, lon, F10.7, F10.7A, Ap,
// pymsis density [kg/m^3] at 300, 400 and 550 km.
type PymsisRow = (f64, i32, f64, f64, f64, f64, f64, f64, [f64; 3]);
const PYMSIS: [PymsisRow; 7] = [
    (
        2460373.5,
        64,
        0.0,
        10.0,
        -60.0,
        145.5,
        156.7,
        9.0,
        [
            2.6784000364821203e-11,
            4.381049776430723e-12,
            4.179348111078146e-13,
        ],
    ),
    (
        2460441.0,
        131,
        43200.0,
        45.0,
        7.0,
        233.2,
        176.2,
        105.0,
        [
            6.214549708172257e-11,
            1.381878812767301e-11,
            2.1353006168789435e-12,
        ],
    ),
    (
        2460441.5,
        132,
        0.0,
        -30.0,
        150.0,
        223.4,
        177.1,
        271.0,
        [
            6.324731710583009e-11,
            1.4198618843164201e-11,
            2.1148165683937403e-12,
        ],
    ),
    (
        2460442.2708333335,
        132,
        66600.0,
        60.0,
        -100.0,
        223.4,
        177.1,
        271.0,
        [
            7.892747566629055e-11,
            1.8131728757309062e-11,
            2.9744078294119403e-12,
        ],
    ),
    (
        2460442.75,
        133,
        21600.0,
        0.0,
        0.0,
        213.7,
        178.0,
        53.0,
        [
            4.138067319359173e-11,
            6.797019544424465e-12,
            6.269882616566358e-13,
        ],
    ),
    (
        2460522.625,
        213,
        10800.0,
        -51.6,
        20.0,
        221.6,
        221.7,
        15.0,
        [
            3.017830429996593e-11,
            4.550046537460384e-12,
            3.8190999841758444e-13,
        ],
    ),
    (
        2460528.4583333335,
        218,
        82800.0,
        51.6,
        200.0,
        240.8,
        221.6,
        8.0,
        [
            4.844879358811838e-11,
            1.0458616611641602e-11,
            1.552341805446944e-12,
        ],
    ),
];

#[test]
fn celestrak_fixture_starts_on_its_second_day() {
    let record = SpaceWeather::from_csv(&fixture("SW-2024-03_2024-08.csv")).unwrap();
    // First row 2024-03-01 has no previous-day F10.7; 2024-03-02 is JD 2460371.5.
    assert_eq!(record.start_jd(), 2460371.5);
    // Last row 2024-08-05; the record ends at 2024-08-06T00:00.
    assert_eq!(record.end_jd(), 2460528.5);
    assert_eq!(record.f107().len(), 157);
}

#[test]
fn hand_read_rows_follow_pymsis_conventions() {
    let record = SpaceWeather::from_csv(&fixture("SW-2024-03_2024-08.csv")).unwrap();
    // 2024-05-11: F10.7_OBS of 05-10 = 223.4, CENTER81 = 177.1, AP_AVG = 271.
    assert_eq!(record.indices(2460441.5).unwrap(), [223.4, 177.1, 271.0]);
    // One second earlier is still 2024-05-10: OBS(05-09) 233.2, 176.2, Ap 105.
    assert_eq!(
        record.indices(2460441.5 - 1.0 / 86400.0).unwrap(),
        [233.2, 176.2, 105.0]
    );
    // 2024-07-30 observed 400.7 sfu (a burst), so 07-31 uses that day's
    // CENTER81 of 221.6 instead.
    assert_eq!(record.indices(2460522.625).unwrap()[0], 221.6);
    assert!(record.indices(2460371.4).is_err());
    assert!(record.indices(2460528.5).is_err());
    for row in PYMSIS {
        assert_eq!(record.indices(row.0).unwrap(), [row.5, row.6, row.7]);
    }
}

#[test]
fn synthetic_file_skips_monthly_rows_and_ends_at_missing_ap() {
    let record = SpaceWeather::from_csv(&fixture("SW-synthetic.csv")).unwrap();
    // 2030-01-02 is JD 2462503.5; 01-05 has no Ap, so the record ends there.
    assert_eq!(record.start_jd(), 2462503.5);
    assert_eq!(record.end_jd(), 2462506.5);
    // 450 sfu (burst) and 0 sfu observations take their own day's CENTER81.
    assert_eq!(record.f107(), &[100.0, 120.0, 130.0]);
    assert_eq!(record.f107a(), &[120.0, 130.0, 115.0]);
    assert_eq!(record.ap(), &[7.0, 9.0, 11.0]);
    // Flags follow the previous day: 01-01 observed, 01-02 burst, 01-03 0 sfu
    // (the 01-04 PRD flag would belong to 01-05, which is not recorded).
    assert_eq!(record.estimated(), &[false, true, true]);
}

#[test]
fn estimated_flags_follow_the_previous_day() {
    let record = SpaceWeather::from_csv(&fixture("SW-2024-03_2024-08.csv")).unwrap();
    // Only 07-31 uses a non-observed F10.7 (07-30's burst, replaced by the mean).
    assert_eq!(record.estimated().len(), 157);
    assert_eq!(record.estimated().iter().filter(|&&f| f).count(), 1);
    assert!(record.estimated()[(2460522.5 - 2460371.5) as usize]);
    // An INT row flags the next day.
    let path = std::env::temp_dir().join("genadcs_space_weather_int_rs.csv");
    std::fs::write(
        &path,
        "DATE,AP_AVG,F10.7_OBS,F10.7_DATA_TYPE,F10.7_OBS_CENTER81\n\
         2030-01-01,5,100.0,OBS,110.0\n\
         2030-01-02,6,101.0,INT,111.0\n\
         2030-01-03,7,102.0,OBS,112.0\n",
    )
    .unwrap();
    let interpolated = SpaceWeather::from_csv(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(interpolated.f107(), &[100.0, 101.0]);
    assert_eq!(interpolated.estimated(), &[false, true]);
    let plain =
        SpaceWeather::new(2462503.5, vec![1.0, 2.0], vec![1.0, 2.0], vec![1.0, 2.0]).unwrap();
    assert_eq!(plain.estimated(), &[false, false]);
    assert!(plain.with_estimated(vec![true]).is_err());
}

#[test]
fn pinned_then_recorded_then_fallback() {
    let record = std::sync::Arc::new(SpaceWeather::from_csv(&fixture("SW-synthetic.csv")).unwrap());
    let default = SpaceWeatherIndices::default();
    assert_eq!(default.at(2462504.0), [150.0, 150.0, 4.0]);
    let indices = SpaceWeatherIndices {
        record: Some(record),
        pinned: [f64::NAN, f64::NAN, 20.0],
        ..SpaceWeatherIndices::default()
    };
    assert_eq!(indices.at(2462505.0), [120.0, 130.0, 20.0]);
    assert_eq!(indices.at(2462503.4), [150.0, 150.0, 20.0]);
    assert_eq!(indices.at(2462506.5), [150.0, 150.0, 20.0]);
}

#[test]
fn bad_inputs_are_rejected() {
    assert!(SpaceWeather::new(2462503.0, vec![1.0], vec![1.0], vec![1.0]).is_err());
    assert!(SpaceWeather::new(2462503.5, vec![], vec![], vec![]).is_err());
    assert!(SpaceWeather::new(2462503.5, vec![1.0], vec![1.0, 2.0], vec![1.0]).is_err());
    assert!(SpaceWeather::new(2462503.5, vec![f64::NAN], vec![1.0], vec![1.0]).is_err());
    assert!(SpaceWeather::from_csv(&fixture("missing.csv")).is_err());
}

#[test]
fn density_with_recorded_indices_matches_pymsis() {
    let record = SpaceWeather::from_csv(&fixture("SW-2024-03_2024-08.csv")).unwrap();
    // The C port differs from pymsis's Fortran by about 2e-6 at fixed inputs.
    for (jd, doy, seconds, lat, lon, _, _, _, expected) in PYMSIS {
        let [f107, f107a, ap] = record.indices(jd).unwrap();
        for (altitude, reference) in [300.0, 400.0, 550.0].into_iter().zip(expected) {
            let density = density_geodetic(doy, seconds, altitude, lat, lon, f107, f107a, ap, true);
            assert!(
                (density / reference - 1.0).abs() < 1e-5,
                "JD {jd}, {altitude} km: {density} vs {reference}"
            );
        }
    }
}

#[test]
fn indexed_density_uses_the_configured_indices() {
    let position = [6_778_137.0, 0.0, 0.0];
    let jd = 2460441.5;
    let fixed = native_density(position, jd).unwrap();
    assert_eq!(
        fixed,
        native_density_with(position, jd, 150.0, 150.0, 4.0, [-1.0; 7], true).unwrap()
    );
    assert_eq!(
        native_density_indexed(position, jd, &SpaceWeatherIndices::default()).unwrap(),
        fixed
    );
    let record =
        std::sync::Arc::new(SpaceWeather::from_csv(&fixture("SW-2024-03_2024-08.csv")).unwrap());
    let indices = SpaceWeatherIndices {
        record: Some(record),
        ..SpaceWeatherIndices::default()
    };
    let storm = native_density_indexed(position, jd, &indices).unwrap();
    let explicit = native_density_with(position, jd, 223.4, 177.1, 271.0, [-1.0; 7], true).unwrap();
    assert_eq!(storm, explicit);
    assert!(storm > fixed);
}
