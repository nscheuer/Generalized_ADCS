//! Independent references for the native orbit-estimator tests: the IAU 2000
//! Earth rotation angle, a Keplerian truth from Kepler's equation (Newton on
//! E), a fixed-step RK4 on the repository's J-gravity kernel and seeded
//! Philox normals.
#![allow(dead_code)]
use super::base::{Mat6, Vec6};

pub const MU: f64 = 3.986004415e14;
pub const RE: f64 = 6_378_137.0;
pub const J2: f64 = 1.082626173852222e-3;

pub fn accel(r: [f64; 3], j2: bool) -> [f64; 3] {
    let zonals = [if j2 { J2 } else { 0.0 }, 0.0, 0.0, 0.0, 0.0];
    gravity_native::native_acceleration(r, MU, RE, &zonals).unwrap()
}

pub fn rk4_reference(x: &Vec6, h: f64, j2: bool) -> Vec6 {
    let f = |s: &Vec6| -> Vec6 {
        let a = accel([s[0], s[1], s[2]], j2);
        [s[3], s[4], s[5], a[0], a[1], a[2]]
    };
    let add = |a: &Vec6, k: f64, b: &Vec6| -> Vec6 { std::array::from_fn(|i| a[i] + k * b[i]) };
    let k1 = f(x);
    let k2 = f(&add(x, 0.5 * h, &k1));
    let k3 = f(&add(x, 0.5 * h, &k2));
    let k4 = f(&add(x, h, &k3));
    std::array::from_fn(|i| x[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
}

pub fn era(jd_ut1: f64) -> f64 {
    let turns = 0.7790572732640 + 1.00273781191135448 * (jd_ut1 - 2451545.0);
    2.0 * std::f64::consts::PI * (turns - turns.floor())
}

pub fn rz(a: f64) -> [[f64; 3]; 3] {
    [
        [a.cos(), -a.sin(), 0.0],
        [a.sin(), a.cos(), 0.0],
        [0.0, 0.0, 1.0],
    ]
}

fn mat3(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

pub fn kepler_state(t: f64) -> Vec6 {
    let (a, e, inc, raan, argp, m0) = (6.878e6, 0.01, 51.6_f64.to_radians(), 0.3, 1.1, 0.2);
    let n = (MU / (a * a * a)).sqrt();
    let mean = m0 + n * t;
    let mut ecc: f64 = mean;
    for _ in 0..30 {
        ecc -= (ecc - e * ecc.sin() - mean) / (1.0 - e * ecc.cos());
    }
    let root = (1.0 - e * e).sqrt();
    let r_pf = [a * (ecc.cos() - e), a * root * ecc.sin(), 0.0];
    let scale = (MU * a).sqrt() / (a * (1.0 - e * ecc.cos()));
    let v_pf = [-scale * ecc.sin(), scale * root * ecc.cos(), 0.0];
    let rx = [
        [1.0, 0.0, 0.0],
        [0.0, inc.cos(), -inc.sin()],
        [0.0, inc.sin(), inc.cos()],
    ];
    let rot = mat3(&mat3(&rz(raan), &rx), &rz(argp));
    let mut x = [0.0; 6];
    for i in 0..3 {
        x[i] = (0..3).map(|k| rot[i][k] * r_pf[k]).sum();
        x[i + 3] = (0..3).map(|k| rot[i][k] * v_pf[k]).sum();
    }
    x
}

/// Lower Cholesky factor of a symmetric positive-definite 6x6 matrix.
pub fn cholesky(a: &Mat6) -> Mat6 {
    let mut l = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            l[i][j] = if i == j {
                (a[i][i] - s).sqrt()
            } else {
                (a[i][j] - s) / l[j][j]
            };
        }
    }
    l
}

/// x^T A^-1 x for a symmetric positive-definite 6x6 A.
pub fn quadratic(a: &Mat6, x: &Vec6) -> f64 {
    let l = cholesky(a);
    let mut y = [0.0; 6];
    for i in 0..6 {
        let s: f64 = (0..i).map(|k| l[i][k] * y[k]).sum();
        y[i] = (x[i] - s) / l[i][i];
    }
    y.iter().map(|v| v * v).sum()
}

/// Correlated draw L z with seeded Philox normals keyed (seed, tick, stream).
pub fn draw(l: &Mat6, seed: u64, tick: u64, stream: u32) -> Vec6 {
    let z = philox_native::philox::standard_normals(seed, tick, stream, 6);
    std::array::from_fn(|i| (0..6).map(|k| l[i][k] * z[k]).sum())
}

pub fn diag(values: [f64; 6]) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { values[i] } else { 0.0 }))
}
