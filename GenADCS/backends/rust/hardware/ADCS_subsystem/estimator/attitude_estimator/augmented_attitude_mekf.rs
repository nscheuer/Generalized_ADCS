//! Augmented multiplicative EKF with optional sensor bias, inertia, dipole, and torque estimation.

use crate::runtime_codes::{
    sensor_width, SENSOR_AUTONOMOUS_STAR_TRACKER, SENSOR_COARSE_SUN_SENSOR,
    SENSOR_FINE_EARTH_SENSOR, SENSOR_FINE_SUN_SENSOR, SENSOR_GYROSCOPE, SENSOR_MAGNETOMETER,
};
use std::f64::consts::PI;

use super::attitude_mekf::{tracker_jacobian, tracker_residual, SensorConfig};
use super::base::{close, is_psd, symmetric3, Mat3, DIAGNOSTIC_FIELDS};
use super::direction_correction::{
    direction_bias_jacobian, direction_prediction, magnetic_projection, measurement_jacobian,
    raw_magnetic_prediction,
};
use super::innovation::innovation_solve;
use math_native::qnorm as norm4;
use math_native::{
    cross3 as cross, dot3, matmul3, quat_to_mat3 as dcm,
    quaternion_derivative_native as quaternion_derivative, rotvec_to_quat as rotation_to_q,
    skew3 as skew, so3_left_jacobian,
};
pub(crate) use math_native::{mv3 as mul3v, qmul as mul, qnormalize_or_identity as normalize};

use super::saturation::{mask_diagnostics, Saturation};

// kg m^2. Keep estimated diagonal moments away from zero in the rate
// dynamics. The floor alone cannot ensure a positive definite tensor.
const INERTIA_FLOOR: f64 = 1e-5;

#[inline]
pub(crate) fn clamp_inertia_augmented(state: &mut [f64], meta: &AugmentedMeta) {
    if meta.estimate_inertia {
        for moment in &mut state[meta.idx_inertia..meta.idx_inertia + 3] {
            if *moment < INERTIA_FLOOR {
                *moment = INERTIA_FLOOR;
            }
        }
    }
}

pub const AUGMENTED_DIAGNOSTIC_FIELDS: [&str; 4] = [
    "estimated_sensor_biases",
    "estimated_inertia",
    "estimated_residual_dipole",
    "estimated_external_torque",
];

#[derive(Clone, Debug, PartialEq)]
pub enum PsdSpec {
    Scalar(f64),
    Vector(Vec<f64>),
    Matrix(Vec<Vec<f64>>),
}

impl PsdSpec {
    pub fn to_psd_vector(&self, size: usize, name: &str) -> Result<Vec<f64>, String> {
        match self {
            PsdSpec::Scalar(v) => {
                if !v.is_finite() || *v < 0.0 {
                    return Err(format!("{name} must be finite and nonnegative"));
                }
                Ok(vec![*v; size])
            }
            PsdSpec::Vector(arr) => {
                if arr.len() != size || arr.iter().any(|x| !x.is_finite() || *x < 0.0) {
                    return Err(format!("{name} must be finite and nonnegative"));
                }
                Ok(arr.clone())
            }
            PsdSpec::Matrix(mat) => {
                if mat.len() != size || mat.iter().any(|r| r.len() != size) {
                    return Err(format!(
                        "{name} must be a scalar, {size}-vector, or {size}x{size} matrix"
                    ));
                }
                if mat.iter().flatten().any(|x| !x.is_finite()) {
                    return Err(format!("{name} must be finite and symmetric"));
                }
                for i in 0..size {
                    for j in 0..size {
                        if !close(mat[i][j], mat[j][i]) {
                            return Err(format!("{name} must be finite and symmetric"));
                        }
                    }
                }
                let diag: Vec<f64> = (0..size).map(|i| mat[i][i]).collect();
                if diag.iter().any(|x| *x < 0.0) {
                    return Err(format!("{name} must be positive semidefinite"));
                }
                Ok(diag)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AugmentedMeta {
    pub n_bias: usize,
    pub estimate_inertia: bool,
    pub idx_inertia: usize,
    pub estimate_residual_dipole: bool,
    pub idx_dipole: usize,
    pub estimate_external_torque: bool,
    pub idx_torque: usize,
    pub n_aug: usize,
}

impl AugmentedMeta {
    pub fn as_i64_array(&self) -> [i64; 8] {
        [
            self.n_bias as i64,
            if self.estimate_inertia { 1 } else { 0 },
            self.idx_inertia as i64,
            if self.estimate_residual_dipole { 1 } else { 0 },
            self.idx_dipole as i64,
            if self.estimate_external_torque { 1 } else { 0 },
            self.idx_torque as i64,
            self.n_aug as i64,
        ]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AugmentedAttitudeMEKF {
    pub quaternion: [f64; 4],
    pub rate: [f64; 3],
    pub covariance: Vec<Vec<f64>>,
    pub acceleration_psd: Mat3,
    pub record: Vec<String>,
    pub sensor_bias_psd: PsdSpec,
    pub initial_sensor_bias: Option<Vec<f64>>,
    pub estimate_inertia: bool,
    pub initial_inertia: [f64; 6],
    pub inertia_psd: [f64; 6],
    pub estimate_residual_dipole: bool,
    pub initial_residual_dipole: [f64; 3],
    pub residual_dipole_psd: [f64; 3],
    pub estimate_external_torque: bool,
    pub initial_external_torque: [f64; 3],
    pub external_torque_psd: [f64; 3],
    pub inertia: Option<Mat3>,
}

#[derive(Clone, Debug)]
pub struct AugmentedRuntimeState {
    pub quaternion: [f64; 4],
    pub rate: [f64; 3],
    pub aug_state: Vec<f64>,
    pub covariance: Vec<f64>,
    pub n_total: usize,
    pub acceleration_psd: Mat3,
    pub aug_psd: Vec<f64>,
    pub aug_meta: AugmentedMeta,
    pub sensor_bias_map: Vec<[isize; 2]>,
    pub nominal_inertia: Mat3,
}

pub fn to_inertia_vec6_from_matrix(mat: Mat3) -> Result<[f64; 6], String> {
    if mat.iter().flatten().any(|x| !x.is_finite()) || !symmetric3(mat) {
        return Err("inertia matrix must be finite and symmetric 3x3".to_owned());
    }
    Ok([
        mat[0][0], mat[1][1], mat[2][2], mat[0][1], mat[0][2], mat[1][2],
    ])
}

impl AugmentedAttitudeMEKF {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        quaternion: [f64; 4],
        rate: [f64; 3],
        covariance: Vec<Vec<f64>>,
        acceleration_psd: Mat3,
        sensor_bias_psd: PsdSpec,
        initial_sensor_bias: Option<Vec<f64>>,
        estimate_inertia: bool,
        initial_inertia: Option<[f64; 6]>,
        inertia_psd: PsdSpec,
        estimate_residual_dipole: bool,
        initial_residual_dipole: Option<[f64; 3]>,
        residual_dipole_psd: PsdSpec,
        estimate_external_torque: bool,
        initial_external_torque: Option<[f64; 3]>,
        external_torque_psd: PsdSpec,
        inertia: Option<Mat3>,
        record: Vec<String>,
    ) -> Result<Self, String> {
        if !quaternion.iter().all(|x| x.is_finite()) {
            return Err("quaternion must be a finite nonzero Hamilton 4-vector".to_owned());
        }
        let qnorm = norm4(quaternion);
        if qnorm == 0.0 {
            return Err("quaternion must be a finite nonzero Hamilton 4-vector".to_owned());
        }
        if !rate.iter().all(|x| x.is_finite()) {
            return Err("rate must be a finite 3-vector".to_owned());
        }
        let cov_dim = covariance.len();
        if cov_dim == 0 || covariance.iter().any(|r| r.len() != cov_dim) {
            return Err("covariance must be a finite symmetric square matrix".to_owned());
        }
        if !is_psd(&covariance) {
            return Err("covariance must be finite, symmetric and positive semidefinite".to_owned());
        }
        if !is_psd(&acceleration_psd) {
            return Err("acceleration_psd must be finite, symmetric and positive semidefinite".to_owned());
        }
        if record.iter().any(|name| {
            !DIAGNOSTIC_FIELDS.contains(&name.as_str())
                && !AUGMENTED_DIAGNOSTIC_FIELDS.contains(&name.as_str())
        }) {
            return Err("unknown estimator diagnostic field".to_owned());
        }

        let (init_j, j_psd) = if estimate_inertia {
            let j0 = initial_inertia
                .ok_or_else(|| "initial_inertia is required when estimate_inertia=True".to_owned())?;
            if j0.iter().any(|x| !x.is_finite()) {
                return Err("inertia 6-vector must be finite".to_owned());
            }
            let pv = inertia_psd.to_psd_vector(6, "inertia_psd")?;
            (j0, [pv[0], pv[1], pv[2], pv[3], pv[4], pv[5]])
        } else {
            ([0.0; 6], [0.0; 6])
        };

        let (init_d, d_psd) = if estimate_residual_dipole {
            let d0 = initial_residual_dipole.unwrap_or([0.0; 3]);
            if d0.iter().any(|x| !x.is_finite()) {
                return Err("initial_residual_dipole must be a finite 3-vector".to_owned());
            }
            let pv = residual_dipole_psd.to_psd_vector(3, "residual_dipole_psd")?;
            (d0, [pv[0], pv[1], pv[2]])
        } else {
            ([0.0; 3], [0.0; 3])
        };

        let (init_t, t_psd) = if estimate_external_torque {
            let t0 = initial_external_torque.unwrap_or([0.0; 3]);
            if t0.iter().any(|x| !x.is_finite()) {
                return Err("initial_external_torque must be a finite 3-vector".to_owned());
            }
            let pv = external_torque_psd.to_psd_vector(3, "external_torque_psd")?;
            (t0, [pv[0], pv[1], pv[2]])
        } else {
            ([0.0; 3], [0.0; 3])
        };

        if let Some(j) = inertia {
            if j.iter().flatten().any(|x| !x.is_finite()) || !symmetric3(j) {
                return Err("inertia must be a finite symmetric 3x3 matrix".to_owned());
            }
        }

        let min_aug = (if estimate_inertia { 6 } else { 0 })
            + (if estimate_residual_dipole { 3 } else { 0 })
            + (if estimate_external_torque { 3 } else { 0 });
        if cov_dim < 6 + min_aug {
            return Err(format!(
                "covariance must be at least {}x{} for configured augmented blocks",
                6 + min_aug,
                6 + min_aug
            ));
        }

        Ok(Self {
            quaternion: quaternion.map(|x| x / qnorm),
            rate,
            covariance,
            acceleration_psd,
            record,
            sensor_bias_psd,
            initial_sensor_bias,
            estimate_inertia,
            initial_inertia: init_j,
            inertia_psd: j_psd,
            estimate_residual_dipole,
            initial_residual_dipole: init_d,
            residual_dipole_psd: d_psd,
            estimate_external_torque,
            initial_external_torque: init_t,
            external_torque_psd: t_psd,
            inertia,
        })
    }

    /// Build numeric augmented state, PSDs, metadata, sensor bias map, and nominal inertia.
    ///
    /// `sensors` is a slice of `(sensor_class_name, estimate_bias)`.
    pub fn build_augmented_config(
        &self,
        sensors: &[(&str, bool)],
        satellite_inertia: Option<Mat3>,
    ) -> Result<(Vec<f64>, Vec<f64>, AugmentedMeta, Vec<[isize; 2]>, Mat3), String> {
        let mut sensor_bias_map = vec![[-1isize, -1isize]; sensors.len()];
        let mut n_bias = 0usize;
        for (idx, (name, est_bias)) in sensors.iter().enumerate() {
            if *est_bias {
                let w = match *name {
                    "Gyroscope" => 3,
                    "Magnetometer" => 3,
                    "CoarseSunSensor" => 1,
                    "FineSunSensor" => 2,
                    "FineEarthSensor" => 2,
                    "AutonomousStarTracker" => {
                        return Err(
                            "AutonomousStarTracker has no bias states; set estimate_bias=False"
                                .to_string(),
                        )
                    }
                    _ => 0,
                };
                if w > 0 {
                    sensor_bias_map[idx] = [n_bias as isize, w as isize];
                    n_bias += w;
                }
            }
        }

        let bias0 = if let Some(ref init_b) = self.initial_sensor_bias {
            if init_b.len() != n_bias || init_b.iter().any(|x| !x.is_finite()) {
                return Err(format!("initial_sensor_bias must have shape ({n_bias},)"));
            }
            init_b.clone()
        } else {
            vec![0.0; n_bias]
        };

        let bias_psd = if n_bias > 0 {
            self.sensor_bias_psd
                .to_psd_vector(n_bias, "sensor_bias_psd")?
        } else {
            Vec::new()
        };

        let idx_inertia = n_bias;
        let n_inertia = if self.estimate_inertia { 6 } else { 0 };
        let idx_dipole = idx_inertia + n_inertia;
        let n_dipole = if self.estimate_residual_dipole { 3 } else { 0 };
        let idx_torque = idx_dipole + n_dipole;
        let n_torque = if self.estimate_external_torque { 3 } else { 0 };
        let n_aug = n_bias + n_inertia + n_dipole + n_torque;

        let expected_dim = 6 + n_aug;
        if self.covariance.len() != expected_dim {
            return Err(format!(
                "covariance must be {expected_dim}x{expected_dim} (6 physical + {n_aug} augmented), got ({}, {})",
                self.covariance.len(),
                self.covariance.first().map(|r| r.len()).unwrap_or(0)
            ));
        }

        let mut aug_state = vec![0.0; n_aug];
        let mut aug_psd = vec![0.0; n_aug];
        if n_bias > 0 {
            aug_state[..n_bias].copy_from_slice(&bias0);
            aug_psd[..n_bias].copy_from_slice(&bias_psd);
        }
        if n_inertia > 0 {
            aug_state[idx_inertia..idx_inertia + 6].copy_from_slice(&self.initial_inertia);
            aug_psd[idx_inertia..idx_inertia + 6].copy_from_slice(&self.inertia_psd);
        }
        if n_dipole > 0 {
            aug_state[idx_dipole..idx_dipole + 3].copy_from_slice(&self.initial_residual_dipole);
            aug_psd[idx_dipole..idx_dipole + 3].copy_from_slice(&self.residual_dipole_psd);
        }
        if n_torque > 0 {
            aug_state[idx_torque..idx_torque + 3].copy_from_slice(&self.initial_external_torque);
            aug_psd[idx_torque..idx_torque + 3].copy_from_slice(&self.external_torque_psd);
        }

        let aug_meta = AugmentedMeta {
            n_bias,
            estimate_inertia: self.estimate_inertia,
            idx_inertia,
            estimate_residual_dipole: self.estimate_residual_dipole,
            idx_dipole,
            estimate_external_torque: self.estimate_external_torque,
            idx_torque,
            n_aug,
        };

        let nom_inertia = self
            .inertia
            .or(satellite_inertia)
            .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

        Ok((
            aug_state,
            aug_psd,
            aug_meta,
            sensor_bias_map,
            nom_inertia,
        ))
    }

    pub fn into_runtime_state(
        &self,
        sensors: &[(&str, bool)],
        satellite_inertia: Option<Mat3>,
    ) -> Result<AugmentedRuntimeState, String> {
        let (aug_state, aug_psd, aug_meta, sensor_bias_map, nominal_inertia) =
            self.build_augmented_config(sensors, satellite_inertia)?;
        let n_total = self.covariance.len();
        let mut flat_cov = Vec::with_capacity(n_total * n_total);
        for row in &self.covariance {
            flat_cov.extend_from_slice(row);
        }
        Ok(AugmentedRuntimeState {
            quaternion: self.quaternion,
            rate: self.rate,
            aug_state,
            covariance: flat_cov,
            n_total,
            acceleration_psd: self.acceleration_psd,
            aug_psd,
            aug_meta,
            sensor_bias_map,
            nominal_inertia,
        })
    }
}

pub fn build_inertia(j6: &[f64]) -> Mat3 {
    [
        [j6[0], j6[3], j6[4]],
        [j6[3], j6[1], j6[5]],
        [j6[4], j6[5], j6[2]],
    ]
}

/// Angular acceleration of the standalone augmented prediction:
/// `J^-1 (applied + m x B_b + tau_aug - w x (J w + h))`, with the estimated
/// inertia, dipole and torque when they are states.
#[allow(clippy::too_many_arguments)]
pub fn omega_dot(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    aug_meta: &AugmentedMeta,
    nominal_inertia: Mat3,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
) -> Result<[f64; 3], &'static str> {
    let factor = InertiaSolve::new(aug_state, aug_meta, nominal_inertia)?;
    Ok(stage_acceleration(
        q,
        w,
        aug_state,
        aug_meta,
        &factor,
        applied_torque,
        wheel_momentum,
        mag_field_i,
    ))
}

#[allow(clippy::too_many_arguments)]
fn stage_acceleration(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    aug_meta: &AugmentedMeta,
    factor: &InertiaSolve,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
) -> [f64; 3] {
    let j = factor.matrix;
    let mut torque = applied_torque;
    if aug_meta.estimate_residual_dipole && mag_field_i.iter().all(|x| x.is_finite()) {
        let idx_d = aug_meta.idx_dipole;
        let dipole_b = [aug_state[idx_d], aug_state[idx_d + 1], aug_state[idx_d + 2]];
        let r_bi = dcm(q);
        let b_body = mul3v(r_bi, mag_field_i);
        let mag_t = cross(dipole_b, b_body);
        torque[0] += mag_t[0];
        torque[1] += mag_t[1];
        torque[2] += mag_t[2];
    }
    if aug_meta.estimate_external_torque {
        let idx_t = aug_meta.idx_torque;
        torque[0] += aug_state[idx_t];
        torque[1] += aug_state[idx_t + 1];
        torque[2] += aug_state[idx_t + 2];
    }

    let jw = mul3v(j, w);
    let h_total = [
        jw[0] + wheel_momentum[0],
        jw[1] + wheel_momentum[1],
        jw[2] + wheel_momentum[2],
    ];
    let wx_h = cross(w, h_total);
    let rhs = [
        torque[0] - wx_h[0],
        torque[1] - wx_h[1],
        torque[2] - wx_h[2],
    ];
    factor.solve(rhs)
}

/// `d omega_dot / d [dtheta, w, aug_state]`, 3 x (6 + n) row-major, in the
/// left attitude error: attitude `-J^-1 [m]x [B_b]x`; rate
/// `J^-1 ([J w + h]x - [w]x J)`; inertia `J^-1 (-E_k omega_dot - w x E_k w)`;
/// dipole `-J^-1 [B_b]x`; torque `J^-1`; sensor biases zero.
#[allow(clippy::too_many_arguments)]
pub fn omega_dot_jacobian(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    aug_meta: &AugmentedMeta,
    nominal_inertia: Mat3,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
) -> Result<Vec<f64>, &'static str> {
    let factor = InertiaSolve::new(aug_state, aug_meta, nominal_inertia)?;
    let wdot = if aug_meta.estimate_inertia {
        stage_acceleration(
            q,
            w,
            aug_state,
            aug_meta,
            &factor,
            applied_torque,
            wheel_momentum,
            mag_field_i,
        )
    } else {
        [0.0; 3]
    };
    Ok(stage_jacobian(
        q,
        w,
        aug_state,
        aug_meta,
        &factor,
        wdot,
        wheel_momentum,
        mag_field_i,
    ))
}

#[allow(clippy::too_many_arguments)]
fn stage_jacobian(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    aug_meta: &AugmentedMeta,
    factor: &InertiaSolve,
    wdot: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
) -> Vec<f64> {
    let j = factor.matrix;
    let cols = 6 + aug_state.len();
    // Columns of the right-hand side, solved against J below.
    let mut rhs = vec![[0.0; 3]; cols];
    if aug_meta.estimate_residual_dipole && mag_field_i.iter().all(|x| x.is_finite()) {
        let idx_d = aug_meta.idx_dipole;
        let dipole_b = [aug_state[idx_d], aug_state[idx_d + 1], aug_state[idx_d + 2]];
        let field_cross = skew(mul3v(dcm(q), mag_field_i));
        let attitude = matmul3(skew(dipole_b), field_cross);
        for k in 0..3 {
            rhs[k] = std::array::from_fn(|i| -attitude[i][k]);
            rhs[6 + idx_d + k] = std::array::from_fn(|i| -field_cross[i][k]);
        }
    }
    let jw = mul3v(j, w);
    let momentum = skew([
        jw[0] + wheel_momentum[0],
        jw[1] + wheel_momentum[1],
        jw[2] + wheel_momentum[2],
    ]);
    let gyro = matmul3(skew(w), j);
    for k in 0..3 {
        rhs[3 + k] = std::array::from_fn(|i| momentum[i][k] - gyro[i][k]);
    }
    if aug_meta.estimate_inertia {
        for k in 0..6 {
            let mut unit = [0.0; 6];
            unit[k] = 1.0;
            let e = build_inertia(&unit);
            let ew = mul3v(e, wdot);
            let turn = cross(w, mul3v(e, w));
            rhs[6 + aug_meta.idx_inertia + k] = std::array::from_fn(|i| -ew[i] - turn[i]);
        }
    }
    if aug_meta.estimate_external_torque {
        for k in 0..3 {
            rhs[6 + aug_meta.idx_torque + k][k] = 1.0;
        }
    }
    let mut jacobian = vec![0.0; 3 * cols];
    for (c, column) in rhs.iter().enumerate() {
        let solved = factor.solve(*column);
        for i in 0..3 {
            jacobian[i * cols + c] = solved[i];
        }
    }
    jacobian
}

pub(crate) fn rk4_propagate_state(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    aug_meta: &AugmentedMeta,
    factor: &InertiaSolve,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
    dt: f64,
) -> Result<([f64; 4], [f64; 3]), &'static str> {
    let k1_q = quaternion_derivative(q, w);
    let k1_w = stage_acceleration(
        q,
        w,
        aug_state,
        aug_meta,
        factor,
        applied_torque,
        wheel_momentum,
        mag_field_i,
    );

    let q2 = normalize([
        q[0] + 0.5 * dt * k1_q[0],
        q[1] + 0.5 * dt * k1_q[1],
        q[2] + 0.5 * dt * k1_q[2],
        q[3] + 0.5 * dt * k1_q[3],
    ]);
    let w2 = [
        w[0] + 0.5 * dt * k1_w[0],
        w[1] + 0.5 * dt * k1_w[1],
        w[2] + 0.5 * dt * k1_w[2],
    ];
    let k2_q = quaternion_derivative(q2, w2);
    let k2_w = stage_acceleration(
        q2,
        w2,
        aug_state,
        aug_meta,
        factor,
        applied_torque,
        wheel_momentum,
        mag_field_i,
    );

    let q3 = normalize([
        q[0] + 0.5 * dt * k2_q[0],
        q[1] + 0.5 * dt * k2_q[1],
        q[2] + 0.5 * dt * k2_q[2],
        q[3] + 0.5 * dt * k2_q[3],
    ]);
    let w3 = [
        w[0] + 0.5 * dt * k2_w[0],
        w[1] + 0.5 * dt * k2_w[1],
        w[2] + 0.5 * dt * k2_w[2],
    ];
    let k3_q = quaternion_derivative(q3, w3);
    let k3_w = stage_acceleration(
        q3,
        w3,
        aug_state,
        aug_meta,
        factor,
        applied_torque,
        wheel_momentum,
        mag_field_i,
    );

    let q4 = normalize([
        q[0] + dt * k3_q[0],
        q[1] + dt * k3_q[1],
        q[2] + dt * k3_q[2],
        q[3] + dt * k3_q[3],
    ]);
    let w4 = [
        w[0] + dt * k3_w[0],
        w[1] + dt * k3_w[1],
        w[2] + dt * k3_w[2],
    ];
    let k4_q = quaternion_derivative(q4, w4);
    let k4_w = stage_acceleration(
        q4,
        w4,
        aug_state,
        aug_meta,
        factor,
        applied_torque,
        wheel_momentum,
        mag_field_i,
    );

    let q_next = normalize([
        q[0] + (dt / 6.0) * (k1_q[0] + 2.0 * k2_q[0] + 2.0 * k3_q[0] + k4_q[0]),
        q[1] + (dt / 6.0) * (k1_q[1] + 2.0 * k2_q[1] + 2.0 * k3_q[1] + k4_q[1]),
        q[2] + (dt / 6.0) * (k1_q[2] + 2.0 * k2_q[2] + 2.0 * k3_q[2] + k4_q[2]),
        q[3] + (dt / 6.0) * (k1_q[3] + 2.0 * k2_q[3] + 2.0 * k3_q[3] + k4_q[3]),
    ]);
    let w_next = [
        w[0] + (dt / 6.0) * (k1_w[0] + 2.0 * k2_w[0] + 2.0 * k3_w[0] + k4_w[0]),
        w[1] + (dt / 6.0) * (k1_w[1] + 2.0 * k2_w[1] + 2.0 * k3_w[1] + k4_w[1]),
        w[2] + (dt / 6.0) * (k1_w[2] + 2.0 * k2_w[2] + 2.0 * k3_w[2] + k4_w[2]),
    ];
    Ok((q_next, w_next))
}

/// Rates of one standalone stage and their derivative along the
/// column-wise sensitivity `(tq, tw)`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn standalone_stage(
    q: [f64; 4],
    w: [f64; 3],
    tq: &[[f64; 4]],
    tw: &[[f64; 3]],
    aug_state: &[f64],
    aug_meta: &AugmentedMeta,
    factor: &InertiaSolve,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
) -> Result<([f64; 4], [f64; 3], Vec<[f64; 4]>, Vec<[f64; 3]>), &'static str> {
    let k_q = quaternion_derivative(q, w);
    let k_w = stage_acceleration(
        q,
        w,
        aug_state,
        aug_meta,
        factor,
        applied_torque,
        wheel_momentum,
        mag_field_i,
    );
    let jacobian = stage_jacobian(
        q,
        w,
        aug_state,
        aug_meta,
        factor,
        k_w,
        wheel_momentum,
        mag_field_i,
    );
    let cols = tq.len();
    let basis = super::process_model::quaternion_error_basis(q);
    let mut d_q = Vec::with_capacity(cols);
    let mut d_w = Vec::with_capacity(cols);
    for c in 0..cols {
        let (a, b) = (tq[c], tw[c]);
        // q_dot = 0.5 [0; w] (x) ... is bilinear in (q, w).
        let from_q = quaternion_derivative(a, w);
        let from_w = quaternion_derivative(q, b);
        d_q.push(std::array::from_fn(|i| from_q[i] + from_w[i]));
        // The attitude columns are in the left error: dtheta = 4 G(q)^T dq.
        let theta: [f64; 3] =
            std::array::from_fn(|k| 4.0 * (0..4).map(|r| basis[r][k] * a[r]).sum::<f64>());
        d_w.push(std::array::from_fn(|i| {
            let row = &jacobian[i * cols..(i + 1) * cols];
            let mut value = (0..3)
                .map(|k| row[k] * theta[k] + row[3 + k] * b[k])
                .sum::<f64>();
            if c >= 6 {
                value += row[c];
            }
            value
        }));
    }
    Ok((k_q, k_w, d_q, d_w))
}

/// `(q+, w+, Phi)` of [`rk4_transition_state`], `Phi` 6 x (6 + n) row-major.
pub type StandaloneTransition = ([f64; 4], [f64; 3], Vec<f64>);

/// `(q+, w+, Phi)`: the one-step RK4 of the standalone prediction and
/// `Phi = d[dtheta+, w+] / d[dtheta, w, aug_state]` (6 x (6 + n),
/// row-major) in the left error, chained through the four stages with the
/// renormalisation of each stage quaternion: `dq = G(q) dtheta` at the start,
/// `dtheta+ = 4 G(q+)^T dq+` at the end. The mean is bit-for-bit
/// [`rk4_propagate_state`].
#[allow(clippy::too_many_arguments)]
pub fn rk4_transition_state(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    aug_meta: &AugmentedMeta,
    nominal_inertia: Mat3,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
    dt: f64,
) -> Result<StandaloneTransition, &'static str> {
    use super::process_model::{normalization_jacobian, quaternion_error_basis};
    let n = 6 + aug_state.len();
    let start = quaternion_error_basis(q);
    let tq: Vec<[f64; 4]> = (0..n)
        .map(|c| std::array::from_fn(|r| if c < 3 { start[r][c] } else { 0.0 }))
        .collect();
    let tw: Vec<[f64; 3]> = (0..n)
        .map(|c| std::array::from_fn(|r| if c == 3 + r { 1.0 } else { 0.0 }))
        .collect();
    let factor = InertiaSolve::new(aug_state, aug_meta, nominal_inertia)?;
    let stage = |q: [f64; 4], w: [f64; 3], a: &[[f64; 4]], b: &[[f64; 3]]| {
        standalone_stage(
            q,
            w,
            a,
            b,
            aug_state,
            aug_meta,
            &factor,
            applied_torque,
            wheel_momentum,
            mag_field_i,
        )
    };
    // The sensitivity of the stage state y + c d, normalised along v.
    let advance = |c: f64, dq: &[[f64; 4]], dw: &[[f64; 3]], v: [f64; 4]| {
        let jacobian = normalization_jacobian(v);
        let a: Vec<[f64; 4]> = (0..n)
            .map(|k| {
                let raw: [f64; 4] = std::array::from_fn(|i| tq[k][i] + c * dq[k][i]);
                std::array::from_fn(|i| (0..4).map(|j| jacobian[i][j] * raw[j]).sum())
            })
            .collect();
        let b: Vec<[f64; 3]> = (0..n)
            .map(|k| std::array::from_fn(|i| tw[k][i] + c * dw[k][i]))
            .collect();
        (a, b)
    };
    let lin4 =
        |a: [f64; 4], b: [f64; 4], c: f64| -> [f64; 4] { std::array::from_fn(|i| a[i] + c * b[i]) };
    let lin3 =
        |a: [f64; 3], b: [f64; 3], c: f64| -> [f64; 3] { std::array::from_fn(|i| a[i] + c * b[i]) };
    let (k1_q, k1_w, d1_q, d1_w) = stage(q, w, &tq, &tw)?;
    let v2 = lin4(q, k1_q, 0.5 * dt);
    let (a2, b2) = advance(0.5 * dt, &d1_q, &d1_w, v2);
    let (k2_q, k2_w, d2_q, d2_w) = stage(normalize(v2), lin3(w, k1_w, 0.5 * dt), &a2, &b2)?;
    let v3 = lin4(q, k2_q, 0.5 * dt);
    let (a3, b3) = advance(0.5 * dt, &d2_q, &d2_w, v3);
    let (k3_q, k3_w, d3_q, d3_w) = stage(normalize(v3), lin3(w, k2_w, 0.5 * dt), &a3, &b3)?;
    let v4 = lin4(q, k3_q, dt);
    let (a4, b4) = advance(dt, &d3_q, &d3_w, v4);
    let (k4_q, k4_w, d4_q, d4_w) = stage(normalize(v4), lin3(w, k3_w, dt), &a4, &b4)?;
    let v_next: [f64; 4] = std::array::from_fn(|i| {
        q[i] + (dt / 6.0) * (k1_q[i] + 2.0 * k2_q[i] + 2.0 * k3_q[i] + k4_q[i])
    });
    let q_next = normalize(v_next);
    let w_next: [f64; 3] = std::array::from_fn(|i| {
        w[i] + (dt / 6.0) * (k1_w[i] + 2.0 * k2_w[i] + 2.0 * k3_w[i] + k4_w[i])
    });
    let sum_q: Vec<[f64; 4]> = (0..n)
        .map(|k| {
            std::array::from_fn(|i| d1_q[k][i] + 2.0 * d2_q[k][i] + 2.0 * d3_q[k][i] + d4_q[k][i])
        })
        .collect();
    let sum_w: Vec<[f64; 3]> = (0..n)
        .map(|k| {
            std::array::from_fn(|i| d1_w[k][i] + 2.0 * d2_w[k][i] + 2.0 * d3_w[k][i] + d4_w[k][i])
        })
        .collect();
    let (sq, sw) = advance(dt / 6.0, &sum_q, &sum_w, v_next);
    let end = quaternion_error_basis(q_next);
    let mut phi = vec![0.0; 6 * n];
    for k in 0..n {
        for r in 0..3 {
            phi[r * n + k] = 4.0 * (0..4).map(|i| end[i][r] * sq[k][i]).sum::<f64>();
            phi[(3 + r) * n + k] = sw[k][r];
        }
    }
    Ok((q_next, w_next, phi))
}

#[allow(clippy::too_many_arguments)]
pub fn predict_augmented(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    p: &[f64],
    n_total: usize,
    acceleration_psd: Mat3,
    aug_psd: &[f64],
    aug_meta: &AugmentedMeta,
    nominal_inertia: Mat3,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
    dt: f64,
) -> Result<([f64; 4], [f64; 3], Vec<f64>, Vec<f64>), &'static str> {
    if !dt.is_finite() || dt < 0.0 {
        return Err("dt must be finite and nonnegative");
    }
    let n_aug = aug_state.len();
    if dt == 0.0 {
        return Ok((q, w, aug_state.to_vec(), sym_dyn(p, n_total)));
    }

    let dynamic_mode = aug_meta.estimate_inertia
        || aug_meta.estimate_residual_dipole
        || aug_meta.estimate_external_torque;

    let (q_next, w_next, phi) = if !dynamic_mode {
        let rotation = [-w[0] * dt, -w[1] * dt, -w[2] * dt];
        let increment = rotation_to_q(rotation);
        let qn = normalize(mul(increment, q));
        let mut phi = identity_dyn(n_total);
        let rot = dcm(increment);
        let jl = so3_left_jacobian(rotation);
        for i in 0..3 {
            for j in 0..3 {
                phi[i * n_total + j] = rot[i][j];
                phi[i * n_total + 3 + j] = -jl[i][j] * dt;
            }
        }
        (qn, w, phi)
    } else {
        let (qn, wn, rows) = rk4_transition_state(
            q,
            w,
            aug_state,
            aug_meta,
            nominal_inertia,
            applied_torque,
            wheel_momentum,
            mag_field_i,
            dt,
        )?;
        let mut phi = identity_dyn(n_total);
        phi[..6 * n_total].copy_from_slice(&rows);
        (qn, wn, phi)
    };

    let mut noise = vec![0.0; n_total * n_total];
    let dt3_3 = dt.powi(3) / 3.0;
    let dt2_2 = dt.powi(2) / 2.0;
    for i in 0..3 {
        for j in 0..3 {
            noise[i * n_total + j] = acceleration_psd[i][j] * dt3_3;
            let cross_val = -acceleration_psd[i][j] * dt2_2;
            noise[i * n_total + 3 + j] = cross_val;
            noise[(3 + i) * n_total + j] = cross_val;
            noise[(3 + i) * n_total + 3 + j] = acceleration_psd[i][j] * dt;
        }
    }
    for j in 0..n_aug {
        noise[(6 + j) * n_total + 6 + j] = aug_psd[j] * dt;
    }

    let phi_p = matmul_dyn(&phi, n_total, n_total, p, n_total);
    let mut p_next = matmul_nt_dyn(&phi_p, n_total, n_total, &phi, n_total);
    for k in 0..(n_total * n_total) {
        p_next[k] += noise[k];
    }
    Ok((
        q_next,
        w_next,
        aug_state.to_vec(),
        sym_dyn(&p_next, n_total),
    ))
}

/// Use the accepted innovation solve's convention. A failed diagnostic never
/// changes an accepted measurement or its posterior.
pub(crate) fn diagnostic_nis(covariance: &[f64], residual: &[f64]) -> f64 {
    let m = residual.len();
    let mut solved = [0.0; 3];
    solved[..m].copy_from_slice(residual);
    if innovation_solve(covariance, m, &mut solved[..m], 1).is_none() {
        return f64::NAN;
    }
    (0..m).map(|j| residual[j] * solved[j]).sum()
}

/// Natural augmented row. Keep NEES at 56 and replace all measurement
/// columns, even when a scalar update follows a wider one in the same tick.
pub(crate) fn record_augmented_measurement(
    out: &mut [f64],
    residual: &[f64],
    covariance: &[f64],
    nis: f64,
    post: &[f64],
    gain: &[f64],
) {
    let m = residual.len();
    out[43..55].fill(f64::NAN);
    out[57..78].fill(f64::NAN);
    out[43..43 + m].copy_from_slice(residual);
    out[55] = if nis.is_finite() { nis } else { f64::NAN };
    out[57..57 + m].copy_from_slice(&post[..m]);
    for i in 0..m {
        let start = 46 + 3 * i;
        out[start..start + m].copy_from_slice(&covariance[i * m..(i + 1) * m]);
    }
    for i in 0..6 {
        let start = 60 + 3 * i;
        out[start..start + m].copy_from_slice(&gain[i * m..(i + 1) * m]);
    }
}

struct Correction {
    next: ([f64; 4], [f64; 3], Vec<f64>, Vec<f64>),
    innovation: Vec<f64>,
    gain: Vec<f64>,
    delta: Vec<f64>,
}

impl Correction {
    fn record(&self, out: &mut [f64], residual: &[f64], h: &[f64]) {
        let post = self.post_fit(residual, h);
        let nis = diagnostic_nis(&self.innovation, residual);
        record_augmented_measurement(out, residual, &self.innovation, nis, &post, &self.gain);
    }

    fn post_fit(&self, residual: &[f64], h: &[f64]) -> [f64; 3] {
        // Include all augmented columns (in particular, estimated sensor biases).
        let mut post = [f64::NAN; 3];
        for (i, row) in h.chunks_exact(self.delta.len()).enumerate() {
            let change: f64 = row.iter().zip(&self.delta).map(|(a, b)| a * b).sum();
            post[i] = residual[i] - change;
        }
        post
    }
}

pub fn correct_augmented(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    p: &[f64],
    n_total: usize,
    residual: &[f64],
    h: &[f64],
    r_cov: &[f64],
) -> Result<([f64; 4], [f64; 3], Vec<f64>, Vec<f64>), &'static str> {
    Ok(correct_detail(q, w, aug_state, p, n_total, residual, h, r_cov)?.next)
}

#[allow(clippy::too_many_arguments)]
fn correct_detail(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    p: &[f64],
    n_total: usize,
    residual: &[f64],
    h: &[f64],
    r_cov: &[f64],
) -> Result<Correction, &'static str> {
    let m = residual.len();
    if n_total != 6 + aug_state.len() || m == 0 || n_total.checked_mul(n_total) != Some(p.len())
        || m.checked_mul(n_total) != Some(h.len()) || m.checked_mul(m) != Some(r_cov.len()) {
        return Err("inconsistent augmented correction dimensions");
    }
    let hp = matmul_dyn(h, m, n_total, p, n_total);
    let mut innovation = matmul_nt_dyn(&hp, m, n_total, h, m);
    for k in 0..(m * m) {
        innovation[k] += r_cov[k];
    }

    // Solve innovation * X = H * P  =>  gain = X^T (n_total x m)
    let mut x = hp.clone();
    innovation_solve(&innovation, m, &mut x, n_total).ok_or("innovation covariance is singular")?;
    let mut gain = vec![0.0; n_total * m];
    for i in 0..m {
        for j in 0..n_total {
            gain[j * m + i] = x[i * n_total + j];
        }
    }

    let mut delta = vec![0.0; n_total];
    for i in 0..n_total {
        delta[i] = (0..m).map(|j| gain[i * m + j] * residual[j]).sum();
    }

    let q_next = normalize(mul(rotation_to_q([delta[0], delta[1], delta[2]]), q));
    let w_next = [w[0] + delta[3], w[1] + delta[4], w[2] + delta[5]];
    let mut aug_next = aug_state.to_vec();
    for i in 0..aug_next.len() {
        aug_next[i] += delta[6 + i];
    }

    let kh = matmul_dyn(&gain, n_total, m, h, n_total);
    let mut remainder = identity_dyn(n_total);
    for k in 0..(n_total * n_total) {
        remainder[k] -= kh[k];
    }
    let rp = matmul_dyn(&remainder, n_total, n_total, p, n_total);
    let joseph1 = matmul_nt_dyn(&rp, n_total, n_total, &remainder, n_total);
    let kr = matmul_dyn(&gain, n_total, m, r_cov, m);
    let joseph2 = matmul_nt_dyn(&kr, n_total, m, &gain, n_total);
    let mut updated = vec![0.0; n_total * n_total];
    for k in 0..(n_total * n_total) {
        updated[k] = joseph1[k] + joseph2[k];
    }

    let mut reset = identity_dyn(n_total);
    let sk = skew([delta[0], delta[1], delta[2]]);
    for i in 0..3 {
        for j in 0..3 {
            reset[i * n_total + j] += 0.5 * sk[i][j];
        }
    }
    let ru = matmul_dyn(&reset, n_total, n_total, &updated, n_total);
    let reset_u = matmul_nt_dyn(&ru, n_total, n_total, &reset, n_total);
    Ok(Correction {
        next: (q_next, w_next, aug_next, sym_dyn(&reset_u, n_total)),
        innovation,
        gain,
        delta,
    })
}

pub(crate) fn direction_measurement_with_bias(
    q: [f64; 4],
    index: usize,
    config: &SensorConfig,
    bias_override: &[f64],
    use_override: bool,
) -> Result<(usize, [f64; 3]), &'static str> {
    if !use_override {
        return direction_prediction(config, index, q);
    }
    let mut cfg_copy = config.clone();
    for j in 0..bias_override.len().min(6) {
        cfg_copy.bias[index][j] = bias_override[j];
    }
    direction_prediction(&cfg_copy, index, q)
}

#[allow(clippy::too_many_arguments)]
pub fn step_augmented(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    p: &[f64],
    n_total: usize,
    acceleration_psd: Mat3,
    aug_psd: &[f64],
    aug_meta: &AugmentedMeta,
    sensor_bias_map: &[[isize; 2]],
    nominal_inertia: Mat3,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    dt: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
) -> Result<([f64; 4], [f64; 3], Vec<f64>, Vec<f64>), &'static str> {
    step_impl(
        q, w, aug_state, p, n_total, acceleration_psd, aug_psd, aug_meta, sensor_bias_map,
        nominal_inertia, applied_torque, wheel_momentum, None, dt, readings, sensor_config, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn step_impl(
    q: [f64; 4],
    w: [f64; 3],
    aug_state: &[f64],
    p: &[f64],
    n_total: usize,
    acceleration_psd: Mat3,
    aug_psd: &[f64],
    aug_meta: &AugmentedMeta,
    sensor_bias_map: &[[isize; 2]],
    nominal_inertia: Mat3,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    inertial_field: Option<[f64; 3]>,
    dt: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    mut diagnostics: Option<&mut [f64]>,
) -> Result<([f64; 4], [f64; 3], Vec<f64>, Vec<f64>), &'static str> {
    let mag_field_i = sensor_config
        .code
        .iter()
        .position(|&c| c == 1)
        .and_then(|idx| sensor_config.reference.get(idx).copied())
        .or(inertial_field)
        .or_else(|| sensor_config.reference.first().copied())
        .unwrap_or([f64::NAN; 3]);

    let (mut q, mut w, mut aug_state, mut p) = predict_augmented(
        q,
        w,
        aug_state,
        p,
        n_total,
        acceleration_psd,
        aug_psd,
        aug_meta,
        nominal_inertia,
        applied_torque,
        wheel_momentum,
        mag_field_i,
        dt,
    )?;

    // 1. Direction sensors (magnetometer=1, coarse_sun=3, fine_sun=4, fine_earth=5)
    for i in 0..sensor_config.code.len() {
        let kind = sensor_config.code[i];
        if !sensor_config.enabled[i]
            || ![
                SENSOR_MAGNETOMETER,
                SENSOR_COARSE_SUN_SENSOR,
                SENSOR_FINE_SUN_SENSOR,
                SENSOR_FINE_EARTH_SENSOR,
            ]
            .contains(&kind)
        {
            continue;
        }
        let width = sensor_width(kind);
        let off = sensor_config.offsets[i];
        if off + width > readings.len() {
            continue;
        }
        let observed = &readings[off..off + width];
        if observed.iter().any(|x| !x.is_finite()) {
            continue;
        }
        if sensor_config.reference.get(i).is_none() {
            continue;
        }

        let b_off = sensor_bias_map.get(i).map(|m| m[0]).unwrap_or(-1);
        let use_override = b_off >= 0;
        let b_est: Vec<f64> = if use_override {
            let u = b_off as usize;
            aug_state[u..u + width].to_vec()
        } else {
            vec![0.0; width]
        };

        let mut saturation = Saturation::new(sensor_config, i, observed);
        let prediction = if saturation.latent_field {
            raw_magnetic_prediction(sensor_config, i, q, if use_override { &b_est } else { &[] })
        } else {
            direction_measurement_with_bias(q, i, sensor_config, &b_est, use_override)
        };
        let Ok((_, expected)) = prediction else {
            continue;
        };
        if expected[..width].iter().any(|x| !x.is_finite()) {
            sensor_config.report_skipped(
                i,
                "augmented MEKF direction",
                "non-finite direction prediction",
            );
            continue;
        }

        let mut h = vec![0.0; width * n_total];
        let Ok((_, attitude)) = measurement_jacobian(
            sensor_config,
            i,
            q,
            &expected,
            !saturation.latent_field,
            false,
        ) else {
            continue;
        };
        if attitude[..width]
            .iter()
            .flat_map(|row| row[..3].iter())
            .any(|x| !x.is_finite())
        {
            continue;
        }
        for row in 0..width {
            h[row * n_total..row * n_total + 3].copy_from_slice(&attitude[row][..3]);
        }

        if use_override {
            let Ok((_, columns)) = direction_bias_jacobian(sensor_config, i, &expected) else {
                continue;
            };
            let u = b_off as usize;
            for j in 0..width {
                h[j * n_total + 6 + u + j] = if saturation.latent_field {
                    1.0
                } else {
                    columns[j]
                };
            }
        }

        let mut r_cov = vec![0.0; width * width];
        if kind == SENSOR_COARSE_SUN_SENSOR {
            let std = sensor_config.scalars.get(i).map(|s| s[2]).unwrap_or(0.0);
            r_cov[0] = std * std;
        } else {
            let chol = &sensor_config.noise_cholesky[i];
            for a in 0..width {
                for b in 0..width {
                    r_cov[a * width + b] = (0..width).map(|k| chol[a][k] * chol[b][k]).sum();
                }
            }
        }

        let mut residual = vec![0.0; width];
        for j in 0..width {
            let mut r = observed[j] - expected[j];
            if kind == SENSOR_FINE_SUN_SENSOR || kind == SENSOR_FINE_EARTH_SENSOR {
                r = (r + PI).rem_euclid(2.0 * PI) - PI;
            }
            residual[j] = r;
        }

        if !saturation.linear(&p, &mut h, &mut residual, &mut r_cov) {
            continue;
        }
        let mut projected = None;
        // A fitted bias makes the radial observation informative about the state.
        if !use_override {
            if let Some(proj) = magnetic_projection(sensor_config, i, expected, observed) {
                let e = [residual[0], residual[1], residual[2]];
                residual = proj.transform.map(|row| dot3(row, e)).to_vec();
                let mut h2 = vec![0.0; 2 * n_total];
                for a in 0..2 {
                    for j in 0..n_total {
                        h2[a * n_total + j] = (0..3)
                            .map(|k| proj.basis[a][k] * h[k * n_total + j])
                            .sum();
                    }
                }
                let noise = proj.noise.into_iter().flatten().collect();
                if diagnostics.is_some() {
                    projected = Some((proj, e, h, r_cov));
                }
                h = h2;
                r_cov = noise;
            }
        }
        if let Ok(corr) = correct_detail(q, w, &aug_state, &p, n_total, &residual, &h, &r_cov) {
            if let Some(out) = diagnostics.as_deref_mut() {
                if let Some((proj, raw, raw_h, noise)) = projected {
                    // Report in sensor coordinates. Only the correction and its
                    // transverse NIS use the conditioned two-component system.
                    let hp = matmul_dyn(&raw_h, 3, n_total, &p, n_total);
                    let mut s = matmul_nt_dyn(&hp, 3, n_total, &raw_h, 3);
                    for (v, r) in s.iter_mut().zip(noise) {
                        *v += r;
                    }
                    let gain: [f64; 18] = std::array::from_fn(|k| {
                        let row = 2 * (k / 3);
                        corr.gain[row] * proj.transform[0][k % 3]
                            + corr.gain[row + 1] * proj.transform[1][k % 3]
                    });
                    let nis = diagnostic_nis(&corr.innovation, &residual) + proj.radial_nis(raw);
                    let post = corr.post_fit(&raw, &raw_h);
                    record_augmented_measurement(out, &raw, &s, nis, &post, &gain);
                } else {
                    corr.record(out, &residual, &h);
                }
                mask_diagnostics(out, 43, saturation.discarded());
            }
            let (qn, wn, an, pn) = corr.next;
            q = qn;
            w = wn;
            aug_state = an;
            p = pn;
        } else {
            sensor_config.report_skipped(
                i,
                "augmented MEKF measurement",
                "innovation covariance is singular",
            );
        }
    }

    // 2. Gyroscope (0) and AutonomousStarTracker (2)
    for i in 0..sensor_config.code.len() {
        if !sensor_config.enabled[i] {
            continue;
        }
        let kind = sensor_config.code[i];
        if kind != SENSOR_GYROSCOPE && kind != SENSOR_AUTONOMOUS_STAR_TRACKER {
            continue;
        }
        let width = sensor_width(kind);
        let off = sensor_config.offsets[i];
        if off + width > readings.len() {
            continue;
        }
        let value = &readings[off..off + width];
        if kind == SENSOR_AUTONOMOUS_STAR_TRACKER && value == [0.0; 4] {
            continue;
        }
        if value.iter().any(|x| !x.is_finite()) {
            continue;
        }

        let mounting_q = normalize(mul(
            sensor_config.misalignment[i],
            sensor_config.orientation[i],
        ));
        let mount = dcm(mounting_q);
        let chol = &sensor_config.noise_cholesky[i];
        let mut noise = vec![0.0; 9];
        for a in 0..3 {
            for b in 0..3 {
                noise[a * 3 + b] = (0..3).map(|k| chol[a][k] * chol[b][k]).sum();
            }
        }

        let mut h = vec![0.0; 3 * n_total];
        let mut residual = if kind == SENSOR_GYROSCOPE {
            for a in 0..3 {
                for b in 0..3 {
                    h[a * n_total + 3 + b] = mount[a][b];
                }
            }
            let b_off = sensor_bias_map.get(i).map(|m| m[0]).unwrap_or(-1);
            let b_est = if b_off >= 0 {
                let u = b_off as usize;
                for a in 0..3 {
                    h[a * n_total + 6 + u + a] = 1.0;
                }
                [aug_state[u], aug_state[u + 1], aug_state[u + 2]]
            } else {
                [
                    sensor_config.bias[i][0],
                    sensor_config.bias[i][1],
                    sensor_config.bias[i][2],
                ]
            };
            let mw = mul3v(mount, w);
            [
                value[0] - (mw[0] + b_est[0]),
                value[1] - (mw[1] + b_est[1]),
                value[2] - (mw[2] + b_est[2]),
            ]
        } else {
            let q_meas = [value[0], value[1], value[2], value[3]];
            let residual = tracker_residual(q, q_meas, mounting_q);
            let jacobian = tracker_jacobian(residual, mounting_q);
            for a in 0..3 {
                h[a * n_total..a * n_total + 3].copy_from_slice(&jacobian[a]);
            }
            residual
        };

        let mut saturation = Saturation::new(sensor_config, i, value);
        if !saturation.linear(&p, &mut h, &mut residual, &mut noise) {
            continue;
        }
        if let Ok(corr) = correct_detail(q, w, &aug_state, &p, n_total, &residual, &h, &noise) {
            if let Some(out) = diagnostics.as_deref_mut() {
                corr.record(out, &residual, &h);
                mask_diagnostics(out, 43, saturation.discarded());
            }
            let (qn, wn, mut an, pn) = corr.next;
            clamp_inertia_augmented(&mut an, aug_meta);
            q = qn;
            w = wn;
            aug_state = an;
            p = pn;
        } else {
            sensor_config.report_skipped(
                i,
                "augmented MEKF measurement",
                "innovation covariance is singular",
            );
        }
    }

    Ok((q, w, aug_state, p))
}

pub fn step_diagnostics(
    state: &mut AugmentedRuntimeState,
    dt: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    applied_torque: [f64; 3],
    wheel_momentum: [f64; 3],
    mag_field_i: [f64; 3],
) -> Result<Vec<f64>, &'static str> {
    let n_aug = state.aug_state.len();
    let n_total = state.n_total;
    let cov_len = n_total * n_total;
    let mut out = vec![f64::NAN; 96 + n_aug + cov_len];
    let (qn, wn, an, pn) = step_impl(
        state.quaternion,
        state.rate,
        &state.aug_state,
        &state.covariance,
        state.n_total,
        state.acceleration_psd,
        &state.aug_psd,
        &state.aug_meta,
        &state.sensor_bias_map,
        state.nominal_inertia,
        applied_torque,
        wheel_momentum,
        // A sensor's own reference stays untouched: without a magnetometer
        // the first row belongs to the Sun, Earth or star sensor.
        Some(mag_field_i),
        dt,
        readings,
        sensor_config,
        Some(&mut out),
    )?;
    state.quaternion = qn;
    state.rate = wn;
    state.aug_state = an;
    state.covariance = pn;

    out[..4].copy_from_slice(&state.quaternion);
    out[4..7].copy_from_slice(&state.rate);
    for a in 0..6 {
        for b in 0..6 {
            out[7 + a * 6 + b] = state.covariance[a * n_total + b];
        }
    }
    for a in 0..3 {
        for b in 0..3 {
            out[78 + a * 3 + b] = state.covariance[a * n_total + b];
            out[87 + a * 3 + b] = state.covariance[(a + 3) * n_total + (b + 3)];
        }
    }
    if n_aug > 0 {
        out[96..96 + n_aug].copy_from_slice(&state.aug_state);
    }
    out[96 + n_aug..96 + n_aug + cov_len].copy_from_slice(&state.covariance);
    Ok(out)
}

// --- Math helpers ---

// Keep the same partial pivoting and singularity threshold as the standalone
// solve. The parameters do not evolve between RK stages.
pub(crate) struct InertiaSolve {
    matrix: Mat3,
    lu: Mat3,
    rows: [usize; 3],
}

impl InertiaSolve {
    pub(crate) fn new(
        state: &[f64],
        meta: &AugmentedMeta,
        nominal: Mat3,
    ) -> Result<Self, &'static str> {
        let matrix = if meta.estimate_inertia {
            build_inertia(&state[meta.idx_inertia..meta.idx_inertia + 6])
        } else {
            nominal
        };
        let mut lu = matrix;
        let mut rows = [0, 1, 2];
        for col in 0..3 {
            let mut pivot = col;
            for row in (col + 1)..3 {
                if lu[row][col].abs() > lu[pivot][col].abs() {
                    pivot = row;
                }
            }
            if lu[pivot][col].abs() < 1e-18 || !lu[pivot][col].is_finite() {
                return Err("inertia matrix is singular");
            }
            lu.swap(col, pivot);
            rows.swap(col, pivot);
            let diagonal = lu[col];
            for row in lu.iter_mut().skip(col + 1) {
                row[col] /= diagonal[col];
                for k in (col + 1)..3 {
                    row[k] -= row[col] * diagonal[k];
                }
            }
        }
        Ok(Self { matrix, lu, rows })
    }

    fn solve(&self, rhs: [f64; 3]) -> [f64; 3] {
        let mut x = self.rows.map(|row| rhs[row]);
        for i in 0..3 {
            for j in 0..i {
                x[i] -= self.lu[i][j] * x[j];
            }
        }
        for i in (0..3).rev() {
            for j in (i + 1)..3 {
                x[i] -= self.lu[i][j] * x[j];
            }
            x[i] /= self.lu[i][i];
        }
        x
    }
}

pub(crate) fn identity_dyn(n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        m[i * n + i] = 1.0;
    }
    m
}

pub(crate) fn sym_dyn(a: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            out[i * n + j] = 0.5 * (a[i * n + j] + a[j * n + i]);
        }
    }
    out
}

pub(crate) fn matmul_dyn(a: &[f64], rows_a: usize, cols_a: usize, b: &[f64], cols_b: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows_a * cols_b];
    for i in 0..rows_a {
        for k in 0..cols_a {
            let aik = a[i * cols_a + k];
            for j in 0..cols_b {
                out[i * cols_b + j] += aik * b[k * cols_b + j];
            }
        }
    }
    out
}

pub(crate) fn matmul_nt_dyn(a: &[f64], rows_a: usize, cols_a: usize, b: &[f64], rows_b: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows_a * rows_b];
    for i in 0..rows_a {
        for j in 0..rows_b {
            let mut sum = 0.0;
            for k in 0..cols_a {
                sum += a[i * cols_a + k] * b[j * cols_a + k];
            }
            out[i * rows_b + j] = sum;
        }
    }
    out
}
