//! Sentman free-molecular drag force and torque.
//!
//! Sentman (1961, doi:10.21236/AD0265409) one-sided flat-plate coefficients
//! with diffuse re-emission, in the form of Moe & Moe (2005,
//! doi:10.1016/j.pss.2005.03.005) and Doornbos (2012, ch. 3,
//! doi:10.1007/978-3-642-25129-0_3). The equations are in
//! `docs/source/backends/dynamics/drag_model.md`.

pub type Vector3 = [f64; 3];
pub type Quaternion = [f64; 4];

const BOLTZMANN_J_K: f64 = 1.380649e-23;
const ATOMIC_MASS_KG: f64 = 1.66053906660e-27;

/// Gas-surface parameters of the Sentman model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SentmanParameters {
    /// Free-stream gas temperature [K].
    pub gas_temperature: f64,
    /// Panel temperature [K].
    pub wall_temperature: f64,
    /// Energy accommodation coefficient [-].
    pub accommodation: f64,
    /// Mean molecular mass [amu].
    pub molecular_mass_amu: f64,
}

impl Default for SentmanParameters {
    fn default() -> Self {
        Self {
            gas_temperature: 900.0,
            wall_temperature: 300.0,
            accommodation: 0.93,
            molecular_mass_amu: 16.0,
        }
    }
}

impl SentmanParameters {
    /// Check that the values are finite, the gas temperature and molecular
    /// mass positive, the wall temperature non-negative and the accommodation
    /// in [0, 1].
    pub fn validate(&self) -> Result<(), &'static str> {
        // Written so that NaN fails every test.
        if self.gas_temperature > 0.0
            && self.wall_temperature >= 0.0
            && self.accommodation >= 0.0
            && self.accommodation <= 1.0
            && self.molecular_mass_amu > 0.0
            && self.gas_temperature.is_finite()
            && self.wall_temperature.is_finite()
            && self.molecular_mass_amu.is_finite()
        {
            Ok(())
        } else {
            Err("invalid Sentman gas-surface parameters")
        }
    }
}

// Rational Chebyshev approximations for erf and erfc from W. J. Cody,
// "Rational Chebyshev approximations for the error function," Math. Comp.
// 23(107):631-637, 1969, doi:10.1090/S0025-5718-1969-0247736-4, with the
// double-precision coefficients of Cody's CALERF routine in SPECFUN
// (ACM TOMS Algorithm 715, 19(1):22-30, 1993, doi:10.1145/151271.151273).
// Used because `f64::erf` is not stable Rust and the workspace has no libm.
// The coefficients keep Cody's published digits; each rounds to the same f64
// as Clippy's shorter form, so allow excessive_precision on them.
#[allow(clippy::excessive_precision)]
const ERF_A: [f64; 5] = [
    3.16112374387056560e00,
    1.13864154151050156e02,
    3.77485237685302021e02,
    3.20937758913846947e03,
    1.85777706184603153e-1,
];
#[allow(clippy::excessive_precision)]
const ERF_B: [f64; 4] = [
    2.36012909523441209e01,
    2.44024637934444173e02,
    1.28261652607737228e03,
    2.84423683343917062e03,
];
#[allow(clippy::excessive_precision)]
const ERF_C: [f64; 9] = [
    5.64188496988670089e-1,
    8.88314979438837594e00,
    6.61191906371416295e01,
    2.98635138197400131e02,
    8.81952221241769090e02,
    1.71204761263407058e03,
    2.05107837782607147e03,
    1.23033935479799725e03,
    2.15311535474403846e-8,
];
#[allow(clippy::excessive_precision)]
const ERF_D: [f64; 8] = [
    1.57449261107098347e01,
    1.17693950891312499e02,
    5.37181101862009858e02,
    1.62138957456669019e03,
    3.29079923573345963e03,
    4.36261909014324716e03,
    3.43936767414372164e03,
    1.23033935480374942e03,
];
#[allow(clippy::excessive_precision)]
const ERF_P: [f64; 6] = [
    3.05326634961232344e-1,
    3.60344899949804439e-1,
    1.25781726111229246e-1,
    1.60837851487422766e-2,
    6.58749161529837803e-4,
    1.63153871373020978e-2,
];
#[allow(clippy::excessive_precision)]
const ERF_Q: [f64; 5] = [
    2.56852019228982242e00,
    1.87295284992346725e00,
    5.27905102951428412e-1,
    6.05183413124413191e-2,
    2.33520497626869185e-3,
];
#[allow(clippy::excessive_precision)]
const ONE_OVER_SQRT_PI: f64 = 5.6418958354775628695e-1;
const ERF_THRESHOLD: f64 = 0.46875;
const ERF_XSMALL: f64 = 1.11e-16;
const ERFC_XBIG: f64 = 26.543;

/// erf(x) for |x| <= 0.46875.
fn erf_small(x: f64) -> f64 {
    let y = x.abs();
    let ysq = if y > ERF_XSMALL { y * y } else { 0.0 };
    let mut num = ERF_A[4] * ysq;
    let mut den = ysq;
    for i in 0..3 {
        num = (num + ERF_A[i]) * ysq;
        den = (den + ERF_B[i]) * ysq;
    }
    x * (num + ERF_A[3]) / (den + ERF_B[3])
}

/// erfc(y) for y > 0.46875, with exp(-y^2) split to keep its accuracy.
fn erfc_positive(y: f64) -> f64 {
    let ratio = if y <= 4.0 {
        let mut num = ERF_C[8] * y;
        let mut den = y;
        for i in 0..7 {
            num = (num + ERF_C[i]) * y;
            den = (den + ERF_D[i]) * y;
        }
        (num + ERF_C[7]) / (den + ERF_D[7])
    } else {
        if y >= ERFC_XBIG {
            return 0.0;
        }
        let z = 1.0 / (y * y);
        let mut num = ERF_P[5] * z;
        let mut den = z;
        for i in 0..4 {
            num = (num + ERF_P[i]) * z;
            den = (den + ERF_Q[i]) * z;
        }
        let r = z * (num + ERF_P[4]) / (den + ERF_Q[4]);
        (ONE_OVER_SQRT_PI - r) / y
    };
    let ysq = (y * 16.0).trunc() / 16.0;
    let del = (y - ysq) * (y + ysq);
    (-ysq * ysq).exp() * (-del).exp() * ratio
}

/// Error function erf(x).
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let y = x.abs();
    if y <= ERF_THRESHOLD {
        return erf_small(x);
    }
    let result = 0.5 - erfc_positive(y) + 0.5;
    if x < 0.0 {
        -result
    } else {
        result
    }
}

/// Complementary error function erfc(x) = 1 - erf(x).
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let y = x.abs();
    if y <= ERF_THRESHOLD {
        return 1.0 - erf_small(x);
    }
    let tail = erfc_positive(y);
    if x < 0.0 {
        2.0 - tail
    } else {
        tail
    }
}

/// Speed ratio S = V / sqrt(2 k T_inf / m).
pub fn sentman_speed_ratio(speed: f64, gas_temperature: f64, molecular_mass_amu: f64) -> f64 {
    let mass = molecular_mass_amu * ATOMIC_MASS_KG;
    speed / (2.0 * BOLTZMANN_J_K * gas_temperature / mass).sqrt()
}

fn reemission_ratio_unchecked(
    speed: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> f64 {
    let mass = molecular_mass_amu * ATOMIC_MASS_KG;
    let thermal = 4.0 * BOLTZMANN_J_K * wall_temperature / (mass * speed * speed);
    (0.5 * (1.0 + accommodation * (thermal - 1.0))).sqrt()
}

/// Re-emission speed over flow speed, v_re / V (Koppenwallner form).
pub fn sentman_reemission_ratio(
    speed: f64,
    wall_temperature: f64,
    accommodation: f64,
    molecular_mass_amu: f64,
) -> Result<f64, &'static str> {
    if !speed.is_finite() || speed <= 0.0 {
        return Err("speed must be positive and finite");
    }
    Ok(reemission_ratio_unchecked(
        speed,
        wall_temperature,
        accommodation,
        molecular_mass_amu,
    ))
}

/// Per-panel drag and lift coefficients (C_D, C_L).
///
/// `velocity_b` is the velocity relative to the atmosphere in body
/// coordinates [m/s]; `normals_b` are unit outward panel normals.
pub fn sentman_coefficients(
    velocity_b: Vector3,
    normals_b: &[Vector3],
    p: &SentmanParameters,
) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    p.validate()?;
    let count = normals_b.len();
    let mut drag = vec![0.0; count];
    let mut lift = vec![0.0; count];
    let speed = (velocity_b[0] * velocity_b[0]
        + velocity_b[1] * velocity_b[1]
        + velocity_b[2] * velocity_b[2])
        .sqrt();
    if speed == 0.0 {
        return Ok((drag, lift));
    }
    let sqrt_pi = std::f64::consts::PI.sqrt();
    let s = sentman_speed_ratio(speed, p.gas_temperature, p.molecular_mass_amu);
    let reemission = reemission_ratio_unchecked(
        speed,
        p.wall_temperature,
        p.accommodation,
        p.molecular_mass_amu,
    );
    let g = 1.0 / (2.0 * s * s);
    let q = 1.0 + g;
    for k in 0..count {
        let n = normals_b[k];
        let gamma = (n[0] * velocity_b[0] + n[1] * velocity_b[1] + n[2] * velocity_b[2]) / speed;
        let ell = (1.0 - gamma * gamma).max(0.0).sqrt();
        let pk = (-(gamma * s) * (gamma * s)).exp() / s;
        // erfc(-x) = 1 + erf(x) without cancellation on back faces.
        let z = erfc(-gamma * s);
        let reemit = 0.5 * reemission * (sqrt_pi * gamma * z + pk);
        drag[k] = pk / sqrt_pi + gamma * q * z + gamma * reemit;
        lift[k] = ell * g * z + ell * reemit;
    }
    Ok((drag, lift))
}

/// Force on every panel in body coordinates [N].
pub fn sentman_face_forces(
    velocity_b: Vector3,
    density_kg_m3: f64,
    normals_b: &[Vector3],
    areas_m2: &[f64],
    p: &SentmanParameters,
) -> Result<Vec<Vector3>, &'static str> {
    if normals_b.len() != areas_m2.len() {
        return Err("panel arrays must have matching row counts");
    }
    p.validate()?;
    let count = areas_m2.len();
    let mut forces = vec![[0.0; 3]; count];
    let speed = (velocity_b[0] * velocity_b[0]
        + velocity_b[1] * velocity_b[1]
        + velocity_b[2] * velocity_b[2])
        .sqrt();
    if density_kg_m3 <= 0.0 || speed == 0.0 {
        return Ok(forces);
    }
    let (drag, lift) = sentman_coefficients(velocity_b, normals_b, p)?;
    let vhat = [
        velocity_b[0] / speed,
        velocity_b[1] / speed,
        velocity_b[2] / speed,
    ];
    for k in 0..count {
        let n = normals_b[k];
        let gamma = n[0] * vhat[0] + n[1] * vhat[1] + n[2] * vhat[2];
        let ell = (1.0 - gamma * gamma).max(0.0).sqrt();
        // Where ell == 0 the lift coefficient is zero too; any direction will do.
        let safe_ell = if ell > 0.0 { ell } else { 1.0 };
        let pressure = 0.5 * density_kg_m3 * speed * speed * areas_m2[k];
        for j in 0..3 {
            let lift_direction = (gamma * vhat[j] - n[j]) / safe_ell;
            forces[k][j] = pressure * (-drag[k] * vhat[j] + lift[k] * lift_direction);
        }
    }
    Ok(forces)
}

fn rotation([w, x, y, z]: Quaternion) -> [[f64; 3]; 3] {
    [
        [
            w * w + x * x - y * y - z * z,
            2. * (x * y - w * z),
            2. * (x * z + w * y),
        ],
        [
            2. * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2. * (y * z - w * x),
        ],
        [
            2. * (x * z - w * y),
            2. * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ]
}

/// Compute the inertial-frame Sentman force [N] and the body-frame torque
/// about the center of mass [N m].
///
/// `arms_b` is required only for the torque; without it the torque is zero.
/// Compute Sentman drag force in inertial frame and torque in body frame using a precomputed DCM.
pub fn sentman_drag_with_rot(
    relative_velocity_i: Vector3,
    rot: [[f64; 3]; 3],
    density_kg_m3: f64,
    normals_b: &[Vector3],
    arms_b: Option<&[Vector3]>,
    areas_m2: &[f64],
    p: &SentmanParameters,
) -> Result<(Vector3, Vector3), &'static str> {
    if arms_b.is_some_and(|arms| arms.len() != areas_m2.len()) {
        return Err("panel arrays must have matching row counts");
    }
    let v = relative_velocity_i;
    let velocity_b = [
        rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
        rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
        rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
    ];
    let forces = sentman_face_forces(velocity_b, density_kg_m3, normals_b, areas_m2, p)?;
    let mut force_b = [0.0; 3];
    let mut torque_b = [0.0; 3];
    for (k, f) in forces.iter().enumerate() {
        force_b = [force_b[0] + f[0], force_b[1] + f[1], force_b[2] + f[2]];
        if let Some(arms) = arms_b {
            let a = arms[k];
            let t = [
                a[1] * f[2] - a[2] * f[1],
                a[2] * f[0] - a[0] * f[2],
                a[0] * f[1] - a[1] * f[0],
            ];
            torque_b = [torque_b[0] + t[0], torque_b[1] + t[1], torque_b[2] + t[2]];
        }
    }
    let force_i = [
        rot[0][0] * force_b[0] + rot[1][0] * force_b[1] + rot[2][0] * force_b[2],
        rot[0][1] * force_b[0] + rot[1][1] * force_b[1] + rot[2][1] * force_b[2],
        rot[0][2] * force_b[0] + rot[1][2] * force_b[1] + rot[2][2] * force_b[2],
    ];
    Ok((force_i, torque_b))
}

pub fn sentman_drag(
    relative_velocity_i: Vector3,
    q_b_from_i: Quaternion,
    density_kg_m3: f64,
    normals_b: &[Vector3],
    arms_b: Option<&[Vector3]>,
    areas_m2: &[f64],
    p: &SentmanParameters,
) -> Result<(Vector3, Vector3), &'static str> {
    sentman_drag_with_rot(
        relative_velocity_i,
        rotation(q_b_from_i),
        density_kg_m3,
        normals_b,
        arms_b,
        areas_m2,
        p,
    )
}
