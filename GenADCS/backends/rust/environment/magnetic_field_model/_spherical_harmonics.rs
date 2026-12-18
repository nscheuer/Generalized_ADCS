//! Rust-native spherical-harmonic coefficient parsing and field evaluation.

const RE_KM: f64 = 6371.2;
const PI: f64 = std::f64::consts::PI;

/// Return the Schmidt semi-normalization table through degree `nmax`.
pub fn schmidt_table(nmax: usize) -> Vec<Vec<f64>> {
    let side = nmax + 1;
    let mut values = vec![vec![0.0; side]; side];
    values[0][0] = 1.0;
    for n in 1..=nmax {
        values[n][0] = values[n - 1][0] * (2.0 * n as f64 - 1.0) / n as f64;
        for m in 1..=n {
            values[n][m] = values[n][m - 1]
                * (((n - m + 1) as f64 * if m == 1 { 2.0 } else { 1.0 }) / (n + m) as f64).sqrt();
        }
    }
    values
}

#[derive(Clone)]
pub struct Coefficients {
    pub epochs: Vec<f64>,
    pub nmax: usize,
    pub g: Vec<f64>,
    pub h: Vec<f64>,
}

impl Coefficients {
    pub(super) fn idx(&self, epoch: usize, n: usize, m: usize) -> usize {
        (epoch * (self.nmax + 1) + n) * (self.nmax + 1) + m
    }
}

pub fn parse_shc(
    text: &str,
    expected_min: usize,
    expected_max: usize,
) -> Result<Coefficients, String> {
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('#'));
    let header: Vec<usize> = lines
        .next()
        .ok_or_else(|| "empty SHC file".to_owned())?
        .split_whitespace()
        .take(5)
        .map(|x| x.parse().map_err(|_| "invalid SHC header".to_owned()))
        .collect::<Result<_, String>>()?;
    if header.len() != 5 || header[0] != expected_min || header[1] != expected_max {
        return Err("unexpected SHC harmonic degree range".to_owned());
    }
    let (nmin, nmax, count) = (header[0], header[1], header[2]);
    let epochs: Vec<f64> = lines
        .next()
        .ok_or_else(|| "missing SHC epochs".to_owned())?
        .split_whitespace()
        .map(|x| x.parse().map_err(|_| "invalid SHC epoch".to_owned()))
        .collect::<Result<_, String>>()?;
    if epochs.len() != count || epochs.windows(2).any(|w| w[1] <= w[0]) {
        return Err("invalid SHC epochs".to_owned());
    }
    let side = nmax + 1;
    let mut g = vec![0.; count * side * side];
    let mut h = vec![0.; count * side * side];
    let mut seen_g = vec![false; side * side];
    let mut seen_h = vec![false; side * side];
    let mut row_count = 0usize;
    for line in lines {
        let row: Vec<f64> = line
            .split_whitespace()
            .map(|x| x.parse().map_err(|_| "invalid SHC coefficient".to_owned()))
            .collect::<Result<_, String>>()?;
        if row.len() != count + 2 || row[0].fract() != 0. || row[1].fract() != 0. {
            return Err("malformed SHC coefficient row".to_owned());
        }
        let n = row[0] as usize;
        let signed_m = row[1] as isize;
        let m = signed_m.unsigned_abs();
        if n < nmin || n > nmax || m > n {
            return Err("invalid SHC coefficient".to_owned());
        }
        let seen = if signed_m >= 0 {
            &mut seen_g
        } else {
            &mut seen_h
        };
        if seen[n * side + m] {
            return Err("duplicate SHC coefficient".to_owned());
        }
        seen[n * side + m] = true;
        row_count += 1;
        for (i, value) in row[2..].iter().enumerate() {
            let index = (i * side + n) * side + m;
            if signed_m >= 0 {
                g[index] = *value;
            } else {
                h[index] = *value;
            }
        }
    }
    let expected_rows = (nmax + 1).pow(2) - nmin.pow(2);
    if row_count != expected_rows {
        return Err("incomplete SHC coefficient set".to_owned());
    }
    for n in nmin..=nmax {
        for m in 0..=n {
            let i = n * side + m;
            if !seen_g[i] || (m > 0 && !seen_h[i]) {
                return Err("incomplete SHC coefficient set".to_owned());
            }
        }
    }
    let mut schmidt = vec![0.; side * side];
    schmidt[0] = 1.;
    for n in 1..=nmax {
        schmidt[n * side] = schmidt[(n - 1) * side] * (2. * n as f64 - 1.) / n as f64;
        for m in 1..=n {
            schmidt[n * side + m] = schmidt[n * side + m - 1]
                * (((n - m + 1) as f64 * if m == 1 { 2. } else { 1. }) / (n + m) as f64).sqrt();
        }
    }
    for epoch in 0..count {
        for n in nmin..=nmax {
            for m in 0..=n {
                let ix = (epoch * side + n) * side + m;
                g[ix] *= schmidt[n * side + m];
                h[ix] *= schmidt[n * side + m];
            }
        }
    }
    Ok(Coefficients { epochs, nmax, g, h })
}

pub fn calendar_jd(year: i32, month: i32, day: i32) -> f64 {
    let (mut y, mut m) = (year, month);
    if m <= 2 {
        y -= 1;
        m += 12;
    }
    let a = y.div_euclid(100);
    let b = 2 - a + a.div_euclid(4);
    (365.25 * (y + 4716) as f64).floor()
        + (30.6001 * (m + 1) as f64).floor()
        + day as f64
        + b as f64
        - 1524.5
}

pub fn tt_jd(utc: f64) -> Result<f64, String> {
    let offset = math_native::tai_offset_native(utc)
        .map_err(|_| "UTC/TT conversion is supported from 1972-01-01".to_owned())?;
    Ok(utc + (offset + 32.184) / 86400.)
}

type Mat = [[f64; 3]; 3];
fn mm(a: Mat, b: Mat) -> Mat {
    let mut o = [[0.; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                o[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    o
}
fn r1(a: f64) -> Mat {
    let (c, s) = (a.cos(), a.sin());
    [[1., 0., 0.], [0., c, -s], [0., s, c]]
}
fn r2(a: f64) -> Mat {
    let (c, s) = (a.cos(), a.sin());
    [[c, 0., s], [0., 1., 0.], [-s, 0., c]]
}
fn r3(a: f64) -> Mat {
    let (c, s) = (a.cos(), a.sin());
    [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]
}
fn precession(jd: f64) -> Mat {
    let t = (jd - 2451545.) / 36525.;
    let q = PI / (180. * 3600.);
    let zeta = (2306.2181 * t + 0.30188 * t * t + 0.017998 * t * t * t) * q;
    let z = (2306.2181 * t + 1.09468 * t * t + 0.018203 * t * t * t) * q;
    let th = (2004.3109 * t - 0.42665 * t * t - 0.041833 * t * t * t) * q;
    mm(mm(r3(z), r2(-th)), r3(zeta))
}
fn gcrf_teme(jd: f64) -> Mat {
    let t = (jd - 2451545.) / 36525.;
    let om = (125.04452 - 1934.136261 * t).to_radians();
    let ms = (280.4665 + 36000.7698 * t).to_radians();
    let mn = (218.3165 + 481267.8813 * t).to_radians();
    let q = PI / (180. * 3600.);
    let dp = (-17.20 * om.sin() - 1.32 * (2. * ms).sin() - 0.23 * (2. * mn).sin()
        + 0.21 * (2. * om).sin())
        * q;
    let de = (9.20 * om.cos() + 0.57 * (2. * ms).cos() + 0.10 * (2. * mn).cos()
        - 0.09 * (2. * om).cos())
        * q;
    let eps = (23.43929111 - 0.013004167 * t - 1.64e-7 * t * t + 5.04e-7 * t * t * t).to_radians();
    let nut = mm(mm(r1(eps + de), r3(dp)), r1(-eps));
    mm(mm(r3(-dp * eps.cos()), nut), precession(jd))
}
pub(super) fn gcrf_ecef(utc: f64, tt: f64) -> Mat {
    let t = (utc - 2451545.) / 36525.;
    let sec = 67310.54841 + ((876600. * 3600.) + 8640184.812866) * t + 0.093104 * t * t
        - 6.2e-6 * t * t * t;
    let angle = (sec / 86400. - (sec / 86400.).floor()) * 2. * PI;
    mm(r3(-angle), gcrf_teme(tt))
}

// Below sin(theta) = 1e-4 both acos(z/r) and the spherical derivatives lose precision.
const POLAR_SIN_SQUARED: f64 = 1e-8;

fn near_axis(x: f64, y: f64, radius: f64) -> bool {
    x * x + y * y < POLAR_SIN_SQUARED * radius * radius
}

/// On the unit sphere write w = x + i y. The angular terms of degree n
/// sum to H = sum_m F_nm(z) Re[(g_nm - i h_nm) w^m]. Removing sin(theta)^m
/// from P_nm leaves F_nn = 1 and the same off-diagonal Legendre recurrence.
/// Return the ECEF field [T] and its time derivative [T/s] without longitude.
fn polar_field_and_rate(
    fixed: nalgebra::Vector3<f64>,
    velocity: nalgebra::Vector3<f64>,
    radius: f64,
    g: &[f64],
    h: &[f64],
    nmax: usize,
    rates: Option<(&[f64], &[f64])>,
) -> (nalgebra::Vector3<f64>, nalgebra::Vector3<f64>) {
    use nalgebra::{Complex, Vector3};
    let u = fixed / radius;
    let dilation = u.dot(&velocity) / radius;
    let du = velocity / radius - dilation * u;
    let (z, dz) = (u.z, du.z);
    let (w, dw) = (Complex::new(u.x, u.y), Complex::new(du.x, du.y));
    // F and its first two derivatives with respect to z.
    let mut previous = vec![[0.; 3]; nmax + 1];
    let mut current = previous.clone();
    current[0][0] = 1.;
    let (mut field, mut rate) = (Vector3::zeros(), Vector3::zeros());
    let ar = RE_KM / (radius / 1000.);
    let mut weight = ar * ar * 1e-9;
    for n in 1..=nmax {
        weight *= ar;
        let nf = n as f64;
        let (mut angular, mut d_angular, mut grad_z, mut d_grad_z) = (0., 0., 0., 0.);
        // The complex gradient stores dH/dx - i dH/dy.
        let zero = Complex::new(0., 0.);
        let (mut grad_xy, mut d_grad_xy) = (zero, zero);
        let (mut power, mut first, mut second) = (Complex::new(1., 0.), zero, zero);
        for m in 0..=n {
            let [f, fp, fpp] = if m == n {
                [1., 0., 0.]
            } else {
                let k = ((nf - 1.).powi(2) - (m * m) as f64) / ((2. * nf - 1.) * (2. * nf - 3.));
                let a = current[m];
                let b = previous[m];
                [
                    z * a[0] - k * b[0],
                    z * a[1] + a[0] - k * b[1],
                    z * a[2] + 2. * a[1] - k * b[2],
                ]
            };
            previous[m] = [f, fp, fpp];
            let ix = n * (nmax + 1) + m;
            let c = Complex::new(g[ix], -h[ix]);
            let dc = rates.map_or(zero, |(dg, dh)| Complex::new(dg[ix], -dh[ix]));
            let value = (c * power).re;
            let change = (dc * power + c * first * dw).re;
            angular += f * value;
            d_angular += fp * dz * value + f * change;
            grad_z += fp * value;
            d_grad_z += fpp * dz * value + fp * change;
            grad_xy += f * c * first;
            d_grad_xy += (fp * dz * c + f * dc) * first + f * c * second * dw;
            // w^(m+1) and its first two derivatives with respect to w.
            second = w * second + 2. * first;
            first = w * first + power;
            power *= w;
        }
        std::mem::swap(&mut previous, &mut current);
        let grad = Vector3::new(grad_xy.re, -grad_xy.im, grad_z);
        let d_grad = Vector3::new(d_grad_xy.re, -d_grad_xy.im, d_grad_z);
        let radial = (nf + 1.) * angular + u.dot(&grad);
        let d_radial = (nf + 1.) * d_angular + du.dot(&grad) + u.dot(&d_grad);
        let term = radial * u - grad;
        field += weight * term;
        rate += weight * (d_radial * u + radial * du - d_grad - (nf + 2.) * dilation * term);
    }
    (field, rate)
}

/// Evaluate an inertial magnetic field from flattened Schmidt-normalized coefficients.
pub fn evaluate(
    position: [f64; 3],
    jd: f64,
    g: &[f64],
    h: &[f64],
    nmax: usize,
) -> Result<[f64; 3], String> {
    if position.iter().any(|value| !value.is_finite()) || !jd.is_finite() {
        return Err("position and epoch must be finite".to_owned());
    }
    if g.len() < (nmax + 1) * (nmax + 1) || h.len() < (nmax + 1) * (nmax + 1) {
        return Err("coefficient arrays are too small".to_owned());
    }
    // WMM2025 has fixed degree. Keep its eight scratch rows on the stack
    // and leave higher degrees (including CHAOS-8) dynamically sized.
    const DEGREE: usize = super::wmm::DEGREE;
    if nmax == DEGREE {
        evaluate_with_rows(position, jd, g, h, DEGREE, [[0.; DEGREE + 2]; 8])
    } else {
        let rows = std::array::from_fn(|_| vec![0.; nmax + 2]);
        evaluate_with_rows(position, jd, g, h, nmax, rows)
    }
}

fn evaluate_with_rows(
    position: [f64; 3],
    jd: f64,
    g: &[f64],
    h: &[f64],
    nmax: usize,
    mut rows: [impl std::ops::IndexMut<usize, Output = f64>; 8],
) -> Result<[f64; 3], String> {
    let tt = if jd >= 2441317.5 { tt_jd(jd)? } else { jd };
    let rot = gcrf_ecef(jd, tt);
    let p = [
        (0..3).map(|j| rot[0][j] * position[j]).sum::<f64>(),
        (0..3).map(|j| rot[1][j] * position[j]).sum::<f64>(),
        (0..3).map(|j| rot[2][j] * position[j]).sum::<f64>(),
    ];
    let radius = p.iter().map(|x| x * x).sum::<f64>().sqrt();
    if radius <= 0. {
        return Err("position must have positive radius".to_owned());
    }
    if near_axis(p[0], p[1], radius) {
        let (fixed, _) = polar_field_and_rate(
            nalgebra_vector(p),
            nalgebra::Vector3::zeros(),
            radius,
            g,
            h,
            nmax,
            None,
        );
        return Ok(std::array::from_fn(|j| {
            (0..3).map(|i| rot[i][j] * fixed[i]).sum()
        }));
    }
    let theta = (p[2] / radius).clamp(-1., 1.).acos();
    let phi = p[1].atan2(p[0]);
    let safe_theta = if theta == 0. {
        1e-7
    } else if theta == PI {
        PI - 1e-7
    } else {
        theta
    };
    let (st, ct) = (theta.sin(), theta.cos());
    let (sp, cp) = (phi.sin(), phi.cos());
    let side = nmax + 1;
    // Rotate row references between degrees instead of copying polynomials
    // and their derivatives. The extra column holds the n + 1 sentinel.
    let [mut p1, mut p2, mut pc, mut d1, mut d2, mut dc, cm, sm] = rows.each_mut();
    cm[0] = 1.;
    for m in 1..=nmax {
        cm[m] = cm[m - 1] * cp - sm[m - 1] * sp;
        sm[m] = sm[m - 1] * cp + cm[m - 1] * sp;
    }
    p1[0] = 1.;
    let ar = RE_KM / (radius / 1000.);
    let mut arn = ar * ar;
    let (mut br, mut bt, mut bp) = (0., 0., 0.);
    for n in 1..=nmax {
        arn *= ar;
        for m in 0..=n {
            if n == m {
                pc[n] = safe_theta.sin() * p1[m - 1];
                dc[n] = safe_theta.sin() * d1[m - 1] + safe_theta.cos() * p1[n - 1];
            } else if n == 1 {
                pc[m] = safe_theta.cos() * p1[m];
                dc[m] = safe_theta.cos() * d1[m] - safe_theta.sin() * p1[m];
            } else {
                let k = (((n - 1) * (n - 1)) as f64 - (m * m) as f64)
                    / ((2 * n - 1) * (2 * n - 3)) as f64;
                pc[m] = safe_theta.cos() * p1[m] - k * p2[m];
                dc[m] = safe_theta.cos() * d1[m] - safe_theta.sin() * p1[m] - k * d2[m];
            }
        }
        pc[n + 1] = 0.;
        dc[n + 1] = 0.;
        for m in 0..=n {
            let ix = n * side + m;
            let cc = g[ix] * cm[m] + h[ix] * sm[m];
            br += arn * (n + 1) as f64 * cc * pc[m];
            bt -= arn * cc * dc[m];
            bp -= arn * m as f64 * (h[ix] * cm[m] - g[ix] * sm[m]) * pc[m];
        }
        std::mem::swap(&mut p2, &mut p1);
        std::mem::swap(&mut p1, &mut pc);
        std::mem::swap(&mut d2, &mut d1);
        std::mem::swap(&mut d1, &mut dc);
    }
    bp /= safe_theta.sin();
    let fixed = [
        (br * st * cp + bt * ct * cp - bp * sp) * 1e-9,
        (br * st * sp + bt * ct * sp + bp * cp) * 1e-9,
        (br * ct - bt * st) * 1e-9,
    ];
    Ok([
        (0..3).map(|i| rot[i][0] * fixed[i]).sum(),
        (0..3).map(|i| rot[i][1] * fixed[i]).sum(),
        (0..3).map(|i| rot[i][2] * fixed[i]).sum(),
    ])
}

/// Inertial field [T] and its exact time derivative [T/s] for a spacecraft at
/// `position` moving at `velocity`. `g_dot` and `h_dot` are the coefficient
/// rates [nT/s]. With `R` the GCRF-to-ECEF matrix and `f` the Earth-fixed
/// field, `dB/dt = dR^T/dt f + R^T (grad f (dR/dt r + R v) + f(g_dot, h_dot))`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_with_rate(
    position: [f64; 3],
    velocity: [f64; 3],
    jd: f64,
    g: &[f64],
    h: &[f64],
    g_dot: &[f64],
    h_dot: &[f64],
    nmax: usize,
) -> Result<([f64; 3], [f64; 3]), String> {
    if position
        .iter()
        .chain(velocity.iter())
        .any(|value| !value.is_finite())
        || !jd.is_finite()
    {
        return Err("position, velocity and epoch must be finite".to_owned());
    }
    let side = nmax + 1;
    if [g.len(), h.len(), g_dot.len(), h_dot.len()]
        .iter()
        .any(|len| *len < side * side)
    {
        return Err("coefficient arrays are too small".to_owned());
    }
    let tt = if jd >= 2441317.5 { tt_jd(jd)? } else { jd };
    let (rot, rot_rate) = frames_native::gcrf_to_ecef_matrix_and_rate_native(jd, tt, 0.0, 0.0);
    let pos = nalgebra_vector(position);
    let vel = nalgebra_vector(velocity);
    let fixed = rot * pos;
    let fixed_velocity = rot_rate * pos + rot * vel;
    let radius = fixed.norm();
    if radius <= 0. {
        return Err("position must have positive radius".to_owned());
    }
    if near_axis(fixed.x, fixed.y, radius) {
        let (field, rate) = polar_field_and_rate(
            fixed,
            fixed_velocity,
            radius,
            g,
            h,
            nmax,
            Some((g_dot, h_dot)),
        );
        return Ok((
            (rot.transpose() * field).into(),
            (rot_rate.transpose() * field + rot.transpose() * rate).into(),
        ));
    }
    let theta = (fixed[2] / radius).clamp(-1., 1.).acos();
    let phi = fixed[1].atan2(fixed[0]);
    // The Legendre functions use the same tiny offset at the poles as
    // `evaluate`.
    let safe_theta = if theta == 0. {
        1e-7_f64.to_radians()
    } else if theta == PI {
        PI - 1e-7_f64.to_radians()
    } else {
        theta
    };
    let (sinth, costh) = (safe_theta.sin(), safe_theta.cos());
    let (sp, cp) = (phi.sin(), phi.cos());
    let mut cm = vec![0.; nmax + 1];
    let mut sm = vec![0.; nmax + 1];
    cm[0] = 1.;
    for m in 1..=nmax {
        cm[m] = cm[m - 1] * cp - sm[m - 1] * sp;
        sm[m] = sm[m - 1] * cp + cm[m - 1] * sp;
    }
    let mut p1 = vec![0.; nmax + 2];
    let mut p2 = p1.clone();
    let mut pc = p1.clone();
    let mut d1 = p1.clone();
    let mut d2 = p1.clone();
    let mut dc = p1.clone();
    let mut e1 = p1.clone();
    let mut e2 = p1.clone();
    let mut ec = p1.clone();
    p1[0] = 1.;
    let ri = radius / 1000.;
    let ar = RE_KM / ri;
    let mut arn = ar * ar;
    let (mut br, mut bt, mut q) = (0., 0., 0.);
    let (mut br_r, mut br_t, mut br_p) = (0., 0., 0.);
    let (mut bt_r, mut bt_t, mut bt_p) = (0., 0., 0.);
    let (mut q_r, mut q_t, mut q_p) = (0., 0., 0.);
    let (mut br_c, mut bt_c, mut q_c) = (0., 0., 0.);
    for n in 1..=nmax {
        arn *= ar;
        for m in 0..=n {
            if n == m {
                pc[n] = sinth * p1[m - 1];
                dc[n] = sinth * d1[m - 1] + costh * p1[m - 1];
                ec[n] = sinth * e1[m - 1] + 2. * costh * d1[m - 1] - sinth * p1[m - 1];
            } else if n == 1 {
                pc[m] = costh * p1[m];
                dc[m] = costh * d1[m] - sinth * p1[m];
                ec[m] = costh * e1[m] - 2. * sinth * d1[m] - costh * p1[m];
            } else {
                let k = (((n - 1) * (n - 1)) as f64 - (m * m) as f64)
                    / ((2 * n - 1) * (2 * n - 3)) as f64;
                pc[m] = costh * p1[m] - k * p2[m];
                dc[m] = costh * d1[m] - sinth * p1[m] - k * d2[m];
                ec[m] = costh * e1[m] - 2. * sinth * d1[m] - costh * p1[m] - k * e2[m];
            }
        }
        pc[n + 1] = 0.;
        dc[n + 1] = 0.;
        ec[n + 1] = 0.;
        let radial = -(n as f64 + 2.) / ri;
        let nf = n as f64;
        for m in 0..=n {
            let ix = n * side + m;
            let mf = m as f64;
            let cc = g[ix] * cm[m] + h[ix] * sm[m];
            let ss = h[ix] * cm[m] - g[ix] * sm[m];
            let cc_c = g_dot[ix] * cm[m] + h_dot[ix] * sm[m];
            let ss_c = h_dot[ix] * cm[m] - g_dot[ix] * sm[m];
            let term_r = arn * (nf + 1.) * cc * pc[m];
            let term_t = -arn * cc * dc[m];
            let term_q = -arn * mf * ss * pc[m];
            br += term_r;
            bt += term_t;
            q += term_q;
            br_r += radial * term_r;
            bt_r += radial * term_t;
            q_r += radial * term_q;
            br_t += arn * (nf + 1.) * cc * dc[m];
            bt_t -= arn * cc * ec[m];
            q_t -= arn * mf * ss * dc[m];
            br_p += arn * (nf + 1.) * mf * ss * pc[m];
            bt_p -= arn * mf * ss * dc[m];
            q_p += arn * mf * mf * cc * pc[m];
            br_c += arn * (nf + 1.) * cc_c * pc[m];
            bt_c -= arn * cc_c * dc[m];
            q_c -= arn * mf * ss_c * pc[m];
        }
        std::mem::swap(&mut p2, &mut p1);
        std::mem::swap(&mut p1, &mut pc);
        std::mem::swap(&mut d2, &mut d1);
        std::mem::swap(&mut d1, &mut dc);
        std::mem::swap(&mut e2, &mut e1);
        std::mem::swap(&mut e1, &mut ec);
    }
    let bp = q / sinth;
    let bp_r = q_r / sinth;
    let bp_t = q_t / sinth - q * costh / (sinth * sinth);
    let bp_p = q_p / sinth;
    let bp_c = q_c / sinth;

    let (st, ct) = (theta.sin(), theta.cos());
    let e_r = nalgebra_vector([st * cp, st * sp, ct]);
    let e_t = nalgebra_vector([ct * cp, ct * sp, -st]);
    let e_p = nalgebra_vector([-sp, cp, 0.]);
    let fixed_field = (e_r * br + e_t * bt + e_p * bp) * 1e-9;
    // Partials of the Earth-fixed field by radius [m], colatitude, longitude.
    let by_radius = (e_r * br_r + e_t * bt_r + e_p * bp_r) * 1e-12;
    let by_colatitude = (e_r * (br_t - bt) + e_t * (bt_t + br) + e_p * bp_t) * 1e-9;
    let by_longitude =
        (e_r * (br_p - bp * st) + e_t * (bt_p - bp * ct) + e_p * (bp_p + br * st + bt * ct)) * 1e-9;
    let radius_rate = e_r.dot(&fixed_velocity);
    let colatitude_rate = e_t.dot(&fixed_velocity) / radius;
    let longitude_rate = e_p.dot(&fixed_velocity) / (radius * st);
    let fixed_rate = by_radius * radius_rate
        + by_colatitude * colatitude_rate
        + by_longitude * longitude_rate
        + (e_r * br_c + e_t * bt_c + e_p * bp_c) * 1e-9;
    let field = rot.transpose() * fixed_field;
    let field_rate = rot_rate.transpose() * fixed_field + rot.transpose() * fixed_rate;
    Ok((
        [field[0], field[1], field[2]],
        [field_rate[0], field_rate[1], field_rate[2]],
    ))
}

fn nalgebra_vector(value: [f64; 3]) -> nalgebra::Vector3<f64> {
    nalgebra::Vector3::new(value[0], value[1], value[2])
}

pub fn padded(source: &Coefficients, epoch: usize, nmax: usize) -> (Vec<f64>, Vec<f64>) {
    let side = nmax + 1;
    let mut g = vec![0.; side * side];
    let mut h = vec![0.; side * side];
    for n in 0..=source.nmax {
        for m in 0..=n {
            let a = source.idx(epoch, n, m);
            let b = n * side + m;
            g[b] = source.g[a];
            h[b] = source.h[a];
        }
    }
    (g, h)
}
