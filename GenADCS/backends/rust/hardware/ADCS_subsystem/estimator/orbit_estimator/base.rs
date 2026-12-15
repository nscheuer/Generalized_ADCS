//! Orbit estimators on GNSS readings: shared contract and kernels.
//!
//! The estimate is x = [r, v] in GCRF (m, m/s) with a 6x6 covariance.
//! References: Montenbruck & Gill, Satellite Orbits (2000), chs. 3, 7, 8;
//! Tapley, Schutz & Born, Statistical Orbit Determination (2004), ch. 4.

pub type Vec6 = [f64; 6];
pub type Mat6 = [[f64; 6]; 6];
pub type Mat3 = [[f64; 3]; 3];

/// Earth constants of the GenADCS J-gravity model (environment/gravity).
pub const EARTH_MU: f64 = gravity_native::EARTH_MU_M3_S2;
pub const EARTH_RADIUS: f64 = gravity_native::EARTH_REFERENCE_RADIUS_M;
pub const EARTH_J2: f64 = gravity_native::EARTH_ZONAL_COEFFICIENTS[0];

pub const ORBIT_NONE: i32 = 0;
pub const ORBIT_GNSS: i32 = 1;
pub const ORBIT_EKF: i32 = 2;
pub const ORBIT_RECORD_WIDTH: usize = 42;
pub const ORBIT_FIELDS: [&str; 3] = [
    "estimated_position",
    "estimated_velocity",
    "estimated_orbit_covariance",
];

/// Run-time orbit estimate. `valid` is false before a pass-through has seen a
/// reading; `predicted` is set once the estimate has been used, after which
/// an update predicts over dt first.
#[derive(Clone, Debug, PartialEq)]
pub struct OrbitEstimate {
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    pub covariance: Mat6,
    pub julian_date: f64,
    pub valid: bool,
    pub predicted: bool,
}

impl OrbitEstimate {
    pub fn state(&self) -> Vec6 {
        let mut x = [0.0; 6];
        x[..3].copy_from_slice(&self.position);
        x[3..].copy_from_slice(&self.velocity);
        x
    }
}

/// One GNSS reading [r, v] (GCRF) and its 6x6 sensor-frame covariance.
#[derive(Clone, Debug, PartialEq)]
pub struct OrbitMeasurement {
    pub value: Vec6,
    pub noise: Mat6,
}

pub fn identity6() -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }))
}
pub fn matmul6(a: &Mat6, b: &Mat6) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..6).map(|k| a[i][k] * b[k][j]).sum()))
}
pub fn transpose6(a: &Mat6) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}
fn add6(a: &Mat6, b: &Mat6) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}
fn scale6(a: &Mat6, s: f64) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] * s))
}
fn symmetrize6(a: &Mat6) -> Mat6 {
    std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (a[i][j] + a[j][i])))
}
fn matvec6(a: &Mat6, v: &Vec6) -> Vec6 {
    std::array::from_fn(|i| (0..6).map(|k| a[i][k] * v[k]).sum())
}
fn axpy6(x: &Vec6, a: f64, y: &Vec6) -> Vec6 {
    std::array::from_fn(|i| x[i] + a * y[i])
}

/// Solve A X = B for a 6x6 A by Gaussian elimination with partial pivoting.
pub fn solve6(a: &Mat6, b: &Mat6) -> Result<Mat6, &'static str> {
    let mut m = *a;
    let mut x = *b;
    for col in 0..6 {
        let pivot = (col..6)
            .max_by(|&i, &j| m[i][col].abs().total_cmp(&m[j][col].abs()))
            .unwrap_or(col);
        if m[pivot][col] == 0.0 || !m[pivot][col].is_finite() {
            return Err("singular innovation covariance");
        }
        m.swap(col, pivot);
        x.swap(col, pivot);
        for row in col + 1..6 {
            let f = m[row][col] / m[col][col];
            for k in col..6 {
                m[row][k] -= f * m[col][k];
            }
            for k in 0..6 {
                x[row][k] -= f * x[col][k];
            }
        }
    }
    for col in (0..6).rev() {
        for k in 0..6 {
            let mut s = x[col][k];
            for j in col + 1..6 {
                s -= m[col][j] * x[j][k];
            }
            x[col][k] = s / m[col][col];
        }
    }
    Ok(x)
}

/// Time derivative of [r, v] for point-mass gravity plus J2 when degree >= 2.
pub fn two_body_derivative(x: &Vec6, gravity_degree: i32) -> Vec6 {
    let (rx, ry, rz) = (x[0], x[1], x[2]);
    let r2 = rx * rx + ry * ry + rz * rz;
    let r = r2.sqrt();
    let mu_r3 = EARTH_MU / (r2 * r);
    let mut out = [x[3], x[4], x[5], -mu_r3 * rx, -mu_r3 * ry, -mu_r3 * rz];
    if gravity_degree >= 2 {
        let k = 1.5 * EARTH_J2 * EARTH_MU * EARTH_RADIUS * EARTH_RADIUS / (r2 * r2 * r);
        let u = 5.0 * rz * rz / r2;
        out[3] += k * rx * (u - 1.0);
        out[4] += k * ry * (u - 1.0);
        out[5] += k * rz * (u - 3.0);
    }
    out
}

/// Gravity gradient da/dr of `two_body_derivative`.
pub fn two_body_gradient(position: &[f64; 3], gravity_degree: i32) -> Mat3 {
    let r2: f64 = position.iter().map(|v| v * v).sum();
    let r = r2.sqrt();
    let mu_r3 = EARTH_MU / (r2 * r);
    let mut g: Mat3 = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            3.0 * mu_r3 * position[i] * position[j] / r2 - if i == j { mu_r3 } else { 0.0 }
        })
    });
    if gravity_degree >= 2 {
        let rz = position[2];
        let k = 1.5 * EARTH_J2 * EARTH_MU * EARTH_RADIUS * EARTH_RADIUS / (r2 * r2 * r);
        let u = 5.0 * rz * rz / r2;
        let c = [1.0, 1.0, 3.0];
        for i in 0..3 {
            for j in 0..3 {
                let mut value = -5.0 / r2 * (u - c[i]) * position[i] * position[j];
                value -= 10.0 * rz * rz / (r2 * r2) * position[i] * position[j];
                if j == 2 {
                    value += 10.0 * rz / r2 * position[i];
                }
                if i == j {
                    value += u - c[i];
                }
                g[i][j] += k * value;
            }
        }
    }
    g
}

fn dynamics_jacobian(x: &Vec6, gravity_degree: i32) -> Mat6 {
    let g = two_body_gradient(&[x[0], x[1], x[2]], gravity_degree);
    let mut a = [[0.0; 6]; 6];
    for i in 0..3 {
        a[i][i + 3] = 1.0;
        for j in 0..3 {
            a[i + 3][j] = g[i][j];
        }
    }
    a
}

/// One RK4 step of `two_body_derivative` and the exact Jacobian of that step,
/// chained through the stage Jacobians.
pub fn rk4_state_and_stm(x: &Vec6, dt: f64, gravity_degree: i32) -> (Vec6, Mat6) {
    let eye = identity6();
    let k1 = two_body_derivative(x, gravity_degree);
    let x2 = axpy6(x, 0.5 * dt, &k1);
    let k2 = two_body_derivative(&x2, gravity_degree);
    let x3 = axpy6(x, 0.5 * dt, &k2);
    let k3 = two_body_derivative(&x3, gravity_degree);
    let x4 = axpy6(x, dt, &k3);
    let k4 = two_body_derivative(&x4, gravity_degree);
    let d1 = dynamics_jacobian(x, gravity_degree);
    let d2 = matmul6(
        &dynamics_jacobian(&x2, gravity_degree),
        &add6(&eye, &scale6(&d1, 0.5 * dt)),
    );
    let d3 = matmul6(
        &dynamics_jacobian(&x3, gravity_degree),
        &add6(&eye, &scale6(&d2, 0.5 * dt)),
    );
    let d4 = matmul6(
        &dynamics_jacobian(&x4, gravity_degree),
        &add6(&eye, &scale6(&d3, dt)),
    );
    let x_next =
        std::array::from_fn(|i| x[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
    let phi = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            eye[i][j] + dt / 6.0 * (d1[i][j] + 2.0 * d2[i][j] + 2.0 * d3[i][j] + d4[i][j])
        })
    });
    (x_next, phi)
}

/// GCRF covariance of one reading. With `ecef_axes` the diagonal of each 3x3
/// block is a per-axis ECEF variance rotated into GCRF at `julian_date`.
pub fn measurement_covariance(noise: &Mat6, ecef_axes: bool, julian_date: f64) -> Mat6 {
    if !ecef_axes {
        return *noise;
    }
    let c = frames_native::ecef_to_gcrf_matrix_native(julian_date, julian_date, 0.0, 0.0);
    let mut out = [[0.0; 6]; 6];
    for start in [0usize, 3] {
        let d = [
            noise[start][start],
            noise[start + 1][start + 1],
            noise[start + 2][start + 2],
        ];
        let rotated: Mat3 = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| c[(i, k)] * d[k] * c[(j, k)]).sum())
        });
        for i in 0..3 {
            for j in 0..3 {
                out[start + i][start + j] = 0.5 * (rotated[i][j] + rotated[j][i]);
            }
        }
    }
    out
}

/// Advance an estimate in place: kind 1 copies the first finite reading,
/// kind 2 predicts (RK4 + STM, then adds Q) and applies each finite reading
/// with a Joseph-form update.
#[allow(clippy::too_many_arguments)]
pub fn orbit_update(
    kind: i32,
    estimate: &mut OrbitEstimate,
    process_noise: &Mat6,
    gravity_degree: i32,
    ecef_axes: bool,
    dt: f64,
    measurements: &[OrbitMeasurement],
    julian_date: f64,
) -> Result<(), &'static str> {
    estimate.julian_date = julian_date;
    if kind == ORBIT_GNSS {
        if let Some(m) = measurements
            .iter()
            .find(|m| m.value.iter().all(|v| v.is_finite()))
        {
            estimate.position.copy_from_slice(&m.value[..3]);
            estimate.velocity.copy_from_slice(&m.value[3..]);
            estimate.covariance = measurement_covariance(&m.noise, ecef_axes, julian_date);
            estimate.valid = true;
        }
        estimate.predicted = true;
        return Ok(());
    }
    if kind != ORBIT_EKF {
        return Ok(());
    }
    let mut x = estimate.state();
    let mut p = estimate.covariance;
    if estimate.predicted && dt > 0.0 {
        let (x_next, phi) = rk4_state_and_stm(&x, dt, gravity_degree);
        x = x_next;
        p = symmetrize6(&add6(
            &matmul6(&matmul6(&phi, &p), &transpose6(&phi)),
            process_noise,
        ));
    }
    estimate.predicted = true;
    let eye = identity6();
    for m in measurements {
        if !m.value.iter().all(|v| v.is_finite()) {
            continue;
        }
        let r = measurement_covariance(&m.noise, ecef_axes, julian_date);
        let s = add6(&p, &r);
        // K = P S^-1 with S and P symmetric.
        let gain = transpose6(&solve6(&s, &p)?);
        let innovation: Vec6 = std::array::from_fn(|i| m.value[i] - x[i]);
        let correction = matvec6(&gain, &innovation);
        x = std::array::from_fn(|i| x[i] + correction[i]);
        let joseph = add6(&eye, &scale6(&gain, -1.0));
        let updated = add6(
            &matmul6(&matmul6(&joseph, &p), &transpose6(&joseph)),
            &matmul6(&matmul6(&gain, &r), &transpose6(&gain)),
        );
        p = symmetrize6(&updated);
    }
    estimate.position.copy_from_slice(&x[..3]);
    estimate.velocity.copy_from_slice(&x[3..]);
    estimate.covariance = p;
    Ok(())
}

fn validate_matrix(value: &Mat6, name: &str) -> Result<(), String> {
    let finite = value.iter().flatten().all(|v| v.is_finite());
    let scale = value.iter().flatten().fold(1.0_f64, |m, v| m.max(v.abs()));
    let symmetric =
        (0..6).all(|i| (0..6).all(|j| (value[i][j] - value[j][i]).abs() <= 1e-8 * scale));
    if !finite || !symmetric {
        return Err(format!("{name} must be a finite symmetric 6x6 matrix"));
    }
    // Positive semidefinite: an LDL^T factorisation with a small tolerance.
    let mut a = symmetrize6(value);
    let tol = 1e-12 * scale;
    for k in 0..6 {
        let pivot = a[k][k];
        if pivot < -tol {
            return Err(format!("{name} must be positive semidefinite"));
        }
        if pivot.abs() <= tol {
            if (k + 1..6).any(|i| a[i][k].abs() > 1e-6 * scale) {
                return Err(format!("{name} must be positive semidefinite"));
            }
            continue;
        }
        for i in k + 1..6 {
            let f = a[i][k] / pivot;
            for j in k..6 {
                a[i][j] -= f * a[k][j];
            }
        }
    }
    Ok(())
}

/// Validated configuration shared by OrbitGNSS and OrbitEKF.
#[derive(Clone, Debug, PartialEq)]
pub struct OrbitEstimator {
    pub kind: i32,
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    pub covariance: Mat6,
    pub process_noise: Mat6,
    pub gravity_degree: i32,
    pub measurement_noise_frame: String,
    pub record: Vec<String>,
}

impl OrbitEstimator {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kind: i32,
        position: [f64; 3],
        velocity: [f64; 3],
        covariance: Mat6,
        process_noise: Mat6,
        gravity_degree: i32,
        measurement_noise_frame: &str,
        record: Vec<String>,
        require_finite: bool,
    ) -> Result<Self, String> {
        if require_finite {
            if !position.iter().chain(&velocity).all(|v| v.is_finite()) {
                return Err("position and velocity must be finite".into());
            }
            if position.iter().all(|v| *v == 0.0) {
                return Err("position must be nonzero".into());
            }
            validate_matrix(&covariance, "covariance")?;
        }
        validate_matrix(&process_noise, "process_noise")?;
        if gravity_degree != 0 && gravity_degree != 2 {
            return Err("gravity_degree must be 0 (point mass) or 2 (with J2)".into());
        }
        if measurement_noise_frame != "sensor" && measurement_noise_frame != "ecef" {
            return Err("measurement_noise_frame must be 'sensor' or 'ecef'".into());
        }
        for field in &record {
            if !ORBIT_FIELDS.contains(&field.as_str()) {
                return Err(format!("unknown orbit estimator diagnostic field: {field}"));
            }
        }
        Ok(Self {
            kind,
            position,
            velocity,
            covariance,
            process_noise,
            gravity_degree,
            measurement_noise_frame: measurement_noise_frame.to_owned(),
            record,
        })
    }

    pub fn ecef_axes(&self) -> bool {
        self.measurement_noise_frame == "ecef"
    }

    pub fn prepare(&self) -> OrbitEstimate {
        OrbitEstimate {
            position: self.position,
            velocity: self.velocity,
            covariance: self.covariance,
            julian_date: f64::NAN,
            valid: self
                .position
                .iter()
                .chain(&self.velocity)
                .all(|v| v.is_finite()),
            predicted: false,
        }
    }

    pub fn update(
        &self,
        estimate: &OrbitEstimate,
        measurements: &[OrbitMeasurement],
        dt: f64,
        julian_date: f64,
    ) -> Result<OrbitEstimate, String> {
        if !dt.is_finite() || dt < 0.0 {
            return Err("dt must be finite and nonnegative seconds".into());
        }
        let mut result = estimate.clone();
        orbit_update(
            self.kind,
            &mut result,
            &self.process_noise,
            self.gravity_degree,
            self.ecef_axes(),
            dt,
            measurements,
            julian_date,
        )?;
        Ok(result)
    }
}
