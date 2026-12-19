// Matrices map source columns to target axes. LVLH uses RSW axis order.
// See docs/source/CONVENTIONS.md.

pub fn cross(a: V, b: V) -> V {
    let value = SVector::<f64, 3>::from_row_slice(&a).cross(&SVector::from_row_slice(&b));
    [value[0], value[1], value[2]]
}
pub fn dot(a: V, b: V) -> f64 {
    SVector::<f64, 3>::from_row_slice(&a).dot(&SVector::from_row_slice(&b))
}
pub fn scale(a: V, s: f64) -> V {
    (SVector::<f64, 3>::from_row_slice(&a) * s).into()
}
pub fn mm(a: M, b: M) -> M {
    a * b
}
pub fn mv(a: M, b: V) -> V {
    let out = a * SVector::<f64, 3>::from_row_slice(&b);
    [out[0], out[1], out[2]]
}
pub fn tr(a: M) -> M {
    a.transpose()
}
pub fn qmat(q: [f64; 4]) -> M {
    let [w, x, y, z] = q;
    M::from_row_slice(&[
        w * w + x * x - y * y - z * z,
        2. * (x * y - w * z),
        2. * (x * z + w * y),
        2. * (x * y + w * z),
        w * w - x * x + y * y - z * z,
        2. * (y * z - w * x),
        2. * (x * z - w * y),
        2. * (y * z + w * x),
        w * w - x * x - y * y + z * z,
    ])
}
pub fn r1(a: f64) -> M {
    let (c, s) = (a.cos(), a.sin());
    M::from_row_slice(&[1., 0., 0., 0., c, -s, 0., s, c])
}
pub fn r2(a: f64) -> M {
    let (c, s) = (a.cos(), a.sin());
    M::from_row_slice(&[c, 0., s, 0., 1., 0., -s, 0., c])
}
pub fn r3(a: f64) -> M {
    let (c, s) = (a.cos(), a.sin());
    M::from_row_slice(&[c, -s, 0., s, c, 0., 0., 0., 1.])
}
/// Time derivatives of `r1`, `r2`, `r3` for `d(angle)/dt = rate`.
pub fn r1_rate(a: f64, rate: f64) -> M {
    let (c, s) = (a.cos() * rate, a.sin() * rate);
    M::from_row_slice(&[0., 0., 0., 0., -s, -c, 0., c, -s])
}
pub fn r2_rate(a: f64, rate: f64) -> M {
    let (c, s) = (a.cos() * rate, a.sin() * rate);
    M::from_row_slice(&[-s, 0., c, 0., 0., 0., -c, 0., -s])
}
pub fn r3_rate(a: f64, rate: f64) -> M {
    let (c, s) = (a.cos() * rate, a.sin() * rate);
    M::from_row_slice(&[-s, -c, 0., c, -s, 0., 0., 0., 0.])
}
// References for the Earth-orientation model below (full entries in
// docs/source/contributing/citations.rst):
// Precession: Lieske, Lederle, Fricke and Morando, Astron. Astrophys. 58, 1-16,
// 1977 (IAU 1976). Nutation: leading terms of the 1980 IAU theory, Seidelmann,
// Celest. Mech. 27, 79-106, 1982, doi:10.1007/BF01228952. GMST82: Aoki et al.,
// Astron. Astrophys. 105, 359-361, 1982. WGS 84 ellipsoid: NIMA TR8350.2, 3rd ed.
pub fn precession(jd: f64) -> M {
    let t = (jd - 2451545.) / 36525.;
    let zeta = (2306.2181 * t + 0.30188 * t * t + 0.017998 * t * t * t) * PI / (180. * 3600.);
    let z = (2306.2181 * t + 1.09468 * t * t + 0.018203 * t * t * t) * PI / (180. * 3600.);
    let th = (2004.3109 * t - 0.42665 * t * t - 0.041833 * t * t * t) * PI / (180. * 3600.);
    mm(mm(r3(z), r2(-th)), r3(zeta))
}
pub fn gcrf_teme(jd: f64) -> M {
    let t = (jd - 2451545.) / 36525.;
    let om = (125.04452 - 1934.136261 * t).to_radians();
    let ms = (280.4665 + 36000.7698 * t).to_radians();
    let mmn = (218.3165 + 481267.8813 * t).to_radians();
    let dpsi = (-17.20 * om.sin() - 1.32 * (2. * ms).sin() - 0.23 * (2. * mmn).sin()
        + 0.21 * (2. * om).sin())
        * PI
        / (180. * 3600.);
    let deps = (9.20 * om.cos() + 0.57 * (2. * ms).cos() + 0.10 * (2. * mmn).cos()
        - 0.09 * (2. * om).cos())
        * PI
        / (180. * 3600.);
    let eps = (23.43929111 - 0.013004167 * t - 1.64e-7 * t * t + 5.04e-7 * t * t * t).to_radians();
    let nut = mm(mm(r1(eps + deps), r3(dpsi)), r1(-eps));
    mm(mm(r3(-dpsi * eps.cos()), nut), precession(jd))
}
pub fn gmst(jd: f64) -> f64 {
    let t = (jd - 2451545.) / 36525.;
    let sec = 67310.54841 + ((876600. * 3600.) + 8640184.812866) * t + 0.093104 * t * t
        - 6.2e-6 * t * t * t;
    (sec / 86400. - (sec / 86400.).floor()) * 2. * PI
}
/// GCRF-to-ECEF matrix and its exact time derivative [1/s].
///
/// Differentiates the IAU 1976 precession angles, the four-term nutation and
/// the obliquity, the equation of the equinoxes and GMST82, with both Julian
/// dates advancing at one day per day; polar motion is constant.
pub fn gcrf_ecef_and_rate(jd_ut1: f64, jd_tt: f64, xp: f64, yp: f64) -> (M, M) {
    let century = 36525.;
    let t = (jd_tt - 2451545.) / century;
    let t_dot = 1. / (century * 86400.);
    let arcsec = PI / (180. * 3600.);
    let zeta = (2306.2181 * t + 0.30188 * t * t + 0.017998 * t * t * t) * arcsec;
    let zeta_dot = (2306.2181 + 2. * 0.30188 * t + 3. * 0.017998 * t * t) * arcsec * t_dot;
    let z = (2306.2181 * t + 1.09468 * t * t + 0.018203 * t * t * t) * arcsec;
    let z_dot = (2306.2181 + 2. * 1.09468 * t + 3. * 0.018203 * t * t) * arcsec * t_dot;
    let th = (2004.3109 * t - 0.42665 * t * t - 0.041833 * t * t * t) * arcsec;
    let th_dot = (2004.3109 - 2. * 0.42665 * t - 3. * 0.041833 * t * t) * arcsec * t_dot;
    let (p3z, p2, p3zeta) = (r3(z), r2(-th), r3(zeta));
    let precession = p3z * p2 * p3zeta;
    let precession_dot = r3_rate(z, z_dot) * p2 * p3zeta
        + p3z * r2_rate(-th, -th_dot) * p3zeta
        + p3z * p2 * r3_rate(zeta, zeta_dot);

    let deg = PI / 180.;
    let om = (125.04452 - 1934.136261 * t) * deg;
    let om_dot = -1934.136261 * deg * t_dot;
    let ms = (280.4665 + 36000.7698 * t) * deg;
    let ms_dot = 36000.7698 * deg * t_dot;
    let mmn = (218.3165 + 481267.8813 * t) * deg;
    let mmn_dot = 481267.8813 * deg * t_dot;
    let dpsi = (-17.20 * om.sin() - 1.32 * (2. * ms).sin() - 0.23 * (2. * mmn).sin()
        + 0.21 * (2. * om).sin())
        * arcsec;
    let dpsi_dot = (-17.20 * om.cos() * om_dot
        - 2.64 * (2. * ms).cos() * ms_dot
        - 0.46 * (2. * mmn).cos() * mmn_dot
        + 0.42 * (2. * om).cos() * om_dot)
        * arcsec;
    let deps = (9.20 * om.cos() + 0.57 * (2. * ms).cos() + 0.10 * (2. * mmn).cos()
        - 0.09 * (2. * om).cos())
        * arcsec;
    let deps_dot = (-9.20 * om.sin() * om_dot
        - 1.14 * (2. * ms).sin() * ms_dot
        - 0.20 * (2. * mmn).sin() * mmn_dot
        + 0.18 * (2. * om).sin() * om_dot)
        * arcsec;
    let eps = (23.43929111 - 0.013004167 * t - 1.64e-7 * t * t + 5.04e-7 * t * t * t) * deg;
    let eps_dot = (-0.013004167 - 2. * 1.64e-7 * t + 3. * 5.04e-7 * t * t) * deg * t_dot;
    let (n1, n3, n1m) = (r1(eps + deps), r3(dpsi), r1(-eps));
    let nutation = n1 * n3 * n1m;
    let nutation_dot = r1_rate(eps + deps, eps_dot + deps_dot) * n3 * n1m
        + n1 * r3_rate(dpsi, dpsi_dot) * n1m
        + n1 * n3 * r1_rate(-eps, -eps_dot);
    let equation_equinoxes = dpsi * eps.cos();
    let equation_equinoxes_dot = dpsi_dot * eps.cos() - dpsi * eps.sin() * eps_dot;
    let equinox = r3(-equation_equinoxes);
    let equinox_dot = r3_rate(-equation_equinoxes, -equation_equinoxes_dot);
    let teme = equinox * nutation * precession;
    let teme_dot = equinox_dot * nutation * precession
        + equinox * nutation_dot * precession
        + equinox * nutation * precession_dot;

    let t_ut1 = (jd_ut1 - 2451545.) / century;
    let g = gmst(jd_ut1);
    let g_dot = ((876600. * 3600.) + 8640184.812866 + 2. * 0.093104 * t_ut1
        - 3. * 6.2e-6 * t_ut1 * t_ut1)
        * (2. * PI / 86400.)
        * t_dot;
    let polar = r2(xp) * r1(yp);
    let spin = r3(-g);
    let spin_dot = r3_rate(-g, -g_dot);
    (
        polar * spin * teme,
        polar * (spin_dot * teme + spin * teme_dot),
    )
}
pub fn teme_ecef(jd: f64, xp: f64, yp: f64) -> M {
    // Polar motion is the passive ROT2(-xp) ROT1(-yp) in active-matrix form.
    mm(mm(r2(xp), r1(yp)), r3(-gmst(jd)))
}
pub fn lvlh(p: V, v: V) -> Result<M, &'static str> {
    let pn = dot(p, p).sqrt();
    let h = cross(p, v);
    let hn = dot(h, h).sqrt();
    if pn == 0. || hn == 0. {
        return Err("LVLH requires nonzero position and angular momentum");
    }
    let x = scale(p, 1. / pn);
    let z = scale(h, 1. / hn);
    let y0 = cross(z, x);
    let yn = dot(y0, y0).sqrt();
    if yn == 0. {
        return Err("LVLH axes are degenerate");
    }
    let y = scale(y0, 1. / yn);
    Ok(M::from_row_slice(&[
        x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2],
    ]))
}
pub fn ecef_geo(p: V) -> V {
    let a = crate::earth_constants::EARTH_EQUATORIAL_RADIUS_M;
    let e2: f64 = 6.6943799901413165e-3;
    let rho = p[0].hypot(p[1]);
    let lon = p[1].atan2(p[0]);
    let (lat, alt) = if rho == 0. {
        (
            if p[2] >= 0. { PI / 2. } else { -PI / 2. },
            p[2].abs() - a * (1. - e2).sqrt(),
        )
    } else {
        let mut lat = p[2].atan2(rho * (1. - e2));
        for _ in 0..8 {
            let s = lat.sin();
            let n = a / (1. - e2 * s * s).sqrt();
            lat = (p[2] + e2 * n * s).atan2(rho)
        }
        let s = lat.sin();
        // Project onto the ellipsoid normal to avoid division by cos(lat) near either pole.
        let height = rho * lat.cos() + p[2] * s - a * (1. - e2 * s * s).sqrt();
        (lat, height)
    };
    [lat.to_degrees(), lon.to_degrees(), alt / 1000.]
}
