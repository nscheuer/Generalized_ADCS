use super::*;

fn norm(v: [f64; 3]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[test]
fn igrf14_loads_bundled_coefficients_and_returns_realistic_field() {
    let model = NativeMagneticField::igrf14().unwrap();
    let field = model
        .field_inertial_tesla([6_778_137.0, 0.0, 0.0], calendar_jd(2020, 1, 1))
        .unwrap();
    assert!(field.iter().all(|x| x.is_finite()));
    assert!(1e-5 < norm(field) && norm(field) < 7e-5, "field={field:?}");
    for year in [1899, 2031] {
        assert!(model
            .field_inertial_tesla([6_778_137.0, 0.0, 0.0], calendar_jd(year, 1, 1))
            .is_err());
    }
    assert!(model
        .field_inertial_tesla([0.0; 3], calendar_jd(2020, 1, 1))
        .is_err());
}

#[test]
fn chaos8_core_and_static_fields_are_realistic_and_distinct() {
    let position = [6_778_137.0, 0.0, 0.0];
    let epoch = calendar_jd(2020, 1, 1);
    let core = NativeMagneticField::chaos8(false)
        .unwrap()
        .field_inertial_tesla(position, epoch)
        .unwrap();
    let full = NativeMagneticField::chaos8(true)
        .unwrap()
        .field_inertial_tesla(position, epoch)
        .unwrap();
    assert!(core.iter().all(|x| x.is_finite()));
    assert!(1e-5 < norm(core) && norm(core) < 7e-5);
    assert!(full.iter().all(|x| x.is_finite()));
    assert!(norm([full[0] - core[0], full[1] - core[1], full[2] - core[2]]) > 0.0);
    assert!(NativeMagneticField::chaos8(false)
        .unwrap()
        .field_inertial_tesla(position, calendar_jd(1800, 1, 1))
        .is_err());
}

#[test]
fn shc_parser_accepts_bundled_data_and_rejects_malformed_rows() {
    let parsed = parse_shc(
        include_str!("../../../../../kernels/environment/magnetic_field_model/igrf14/IGRF14.shc"),
        1,
        13,
    )
    .unwrap();
    assert!(!parsed.epochs.is_empty());
    for text in [
        "1 2 1 0 0\n2020\n1 0\n",
        "1 1 2 0 0\n2020\n1 0 1\n",
        "1 1 1 0 0\n2020\n1 0\n",
    ] {
        assert!(parse_shc(text, 1, 1).is_err());
    }
}

#[test]
fn base_model_reports_unimplemented_model() {
    Python::with_gil(|py| {
        let module = PyModule::new(py, "_magnetic_field_model").unwrap();
        _magnetic_field_model(py, module).unwrap();
        let model = module.getattr("MagneticFieldModel").unwrap().call0().unwrap();
        let error = model
            .call_method1("field", (vec![6_778_137.0, 0.0, 0.0], 2_458_849.5))
            .unwrap_err();
        assert!(error.to_string().contains("Choose a magnetic field model"));
    });
}

#[test]
fn gcrf_to_earth_fixed_rotation_matches_skyfield_reference() {
    // (jd_ut1, jd_tt, row-major GCRF->ITRS) from skyfield 1.55, computed
    // offline with its built-in timescale: t = ts.tt_jd(jd_tt), jd_ut1 = t.ut1,
    // skyfield.framelib.itrs.rotation_at(t) (no polar-motion table). Epochs:
    // 2000-01-01T12 and 2026-12-02T06 TT. skyfield uses IAU 2000A/2006 and this
    // copy uses IAU-76/80 with four nutation terms; the two differ by at most
    // 0.17 arcsec over 1990-2031.
    let references: [(f64, f64, [[f64; 3]; 3]); 2] = [
        (
            2451544.999261239,
            2451545.0,
            [
                [0.176980589721, -0.984214341667, -0.000022793665],
                [0.984214341562, 0.176980588974, 0.000031477293],
                [-0.000026946367, -0.000028004722, 0.999999999245],
            ],
        ),
        (
            2461376.7492002402,
            2461376.75,
            [
                [-0.942437252261, 0.334373911254, 0.002472453014],
                [-0.334372686583, -0.942440495081, 0.000905372172],
                [0.002632872677, 0.000026535705, 0.999996533633],
            ],
        ),
    ];
    for (jd_ut1, jd_tt, expected) in references {
        let actual = gcrf_ecef(jd_ut1, jd_tt);
        let mut error = [[0.; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                error[i][j] = (0..3).map(|k| actual[i][k] * expected[j][k]).sum();
            }
        }
        let axial = (error[2][1] - error[1][2])
            .hypot(error[0][2] - error[2][0])
            .hypot(error[1][0] - error[0][1]);
        let trace = error[0][0] + error[1][1] + error[2][2];
        let angle = (0.5 * axial).atan2(0.5 * (trace - 1.)).to_degrees() * 3600.;
        assert!(angle < 0.5, "angle={angle} arcsec");
    }
}

#[test]
fn igrf14_inertial_field_matches_outside_reference() {
    // Computed offline: skyfield 1.55 itrs.rotation_at(ts.ut1_jd(utc_jd))
    // rotates the position to ITRS (the models use the UTC date as UT1),
    // ppigrf 2.1.0 igrf_gc (IGRF-14) evaluates the field there, and the same
    // rotation takes it back to GCRF [nT]. Epoch 2026-12-02T06 UTC.
    let expected = [18992.435161, -29922.189906, -13493.188221];
    let field = NativeMagneticField::igrf14()
        .unwrap()
        .field_inertial_tesla([-2_100_000.0, 4_300_000.0, 5_000_000.0], 2461376.75)
        .unwrap();
    for i in 0..3 {
        assert!(
            (field[i] * 1e9 - expected[i]).abs() < 1.0,
            "field={field:?}"
        );
    }
}

#[test]
fn native_tdb_uses_the_circular_179_sin_2g_coefficient() {
    // USNO Circular 179 eq. 2.6, terms 1 and 3: 0.001657 sin g + 0.000014 sin 2g
    // seconds. A present-day Julian date resolves only 40 microseconds, so the
    // sin 2g coefficient is recovered as a projection over 20000 epochs from
    // 1990 to 2050, where the rounding averages to about 0.3 microsecond.
    let n = 20_000;
    let mut projection = 0.0;
    for i in 0..n {
        let utc = 2447892.5 + 21915.0 * i as f64 / n as f64;
        let tt = tt_jd(utc).unwrap();
        let g = (357.53 + 0.9856003 * (tt - 2451545.0)).to_radians();
        let correction = (native_tdb_jd(utc).unwrap() - tt) * 86400.0;
        projection += (correction - 0.001657 * g.sin()) * (2.0 * g).sin();
    }
    let coefficient = 2.0 * projection / n as f64;
    assert!((coefficient - 0.000014).abs() < 2e-6, "coefficient={coefficient}");
}

#[test]
fn axial_dipole_is_continuous_at_both_poles_for_fixed_and_dynamic_storage() {
    // A single g10 term gives 2 g10 (a/r)^3 along Earth's spin axis at
    // either pole. Its transverse component is O(distance from the axis).
    let jd = 2461000.5;
    let ecef = native_rotation(jd).unwrap();
    let radius = 7_000_000.0;
    let g10 = -30_000.0;
    let axial_nt = 2.0 * g10 * (6_371_200.0_f64 / radius).powi(3);
    for degree in [12, 13] {
        let side = degree + 1;
        let mut g = vec![0.0; side * side];
        let h = vec![0.0; side * side];
        g[side] = g10;
        for z in [-radius, radius] {
            for offset_m in [-1.0, 0.0, 1.0] {
                let p = std::array::from_fn(|j| ecef[0][j] * offset_m + ecef[2][j] * z);
                let field = evaluate(p, jd, &g, &h, degree).unwrap();
                // Within one metre of the axis, the transverse field is
                // bounded by 3 |g10| (a/r)^3 / r < 0.01 nT.
                for i in 0..3 {
                    assert!((1e9 * field[i] - axial_nt * ecef[2][i]).abs() < 0.01);
                }
            }
        }
    }
}

/// Richardson-extrapolated central difference of `function` at 0 with steps
/// halving from `step`. A power-of-two step in days keeps `jd + s` exact.
fn richardson_derivative(function: impl Fn(f64) -> [f64; 3], step: f64, levels: i32) -> [f64; 3] {
    let mut table: Vec<Vec<[f64; 3]>> = Vec::new();
    for i in 0..levels {
        let h = step * 2f64.powi(-i);
        let (plus, minus) = (function(h), function(-h));
        let mut row = vec![std::array::from_fn(|k| (plus[k] - minus[k]) / (2.0 * h))];
        let mut factor = 4.0;
        for j in 1..=i as usize {
            let (left, above) = (row[j - 1], table[i as usize - 1][j - 1]);
            row.push(std::array::from_fn(|k| {
                left[k] + (left[k] - above[k]) / (factor - 1.0)
            }));
            factor *= 4.0;
        }
        table.push(row);
    }
    *table.last().unwrap().last().unwrap()
}

#[test]
fn field_and_rate_match_richardson_differences() {
    // Position part along the motion plus the (exact Julian date) time part.
    let r = [5_100_000.0, -3_900_000.0, 2_700_000.0];
    let v = [4_100.0, 3_800.0, -5_200.0];
    let cases = [
        (
            NativeMagneticField::igrf14().unwrap(),
            2458849.8125,
            4.0,
            -8,
        ),
        (NativeMagneticField::wmm().unwrap(), 2461000.6875, 4.0, -8),
        (
            NativeMagneticField::chaos8(false).unwrap(),
            2458849.8125,
            2.0,
            -12,
        ),
        (
            NativeMagneticField::chaos8(true).unwrap(),
            2458849.8125,
            0.25,
            -14,
        ),
    ];
    for (model, jd, space_step, time_log2) in cases {
        let (b, b_dot) = model.field_and_rate_inertial_tesla(r, v, jd).unwrap();
        let direct = model.field_inertial_tesla(r, jd).unwrap();
        assert!(norm(std::array::from_fn(|k| b[k] - direct[k])) <= 1e-15 * norm(b));
        let along = richardson_derivative(
            |s| {
                model
                    .field_inertial_tesla(std::array::from_fn(|k| r[k] + v[k] * s), jd)
                    .unwrap()
            },
            space_step,
            6,
        );
        let in_time = richardson_derivative(
            |days| model.field_inertial_tesla(r, jd + days).unwrap(),
            2f64.powi(time_log2),
            5,
        );
        let error = norm(std::array::from_fn(|k| {
            b_dot[k] - along[k] - in_time[k] / 86400.0
        }));
        assert!(error < 1e-8 * norm(b_dot), "error={error:e} rate={b_dot:?}");
        assert!(model
            .field_and_rate_inertial_tesla(r, [f64::NAN, 0.0, 0.0], jd)
            .is_err());
    }
}
