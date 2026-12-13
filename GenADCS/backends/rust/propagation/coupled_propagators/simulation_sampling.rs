//! Pure-Rust in-loop sensor sampling and attitude estimation.

use super::{sensor_kernels as k, Runtime};

pub const SENSOR_NAMES: [&str; 8] = [
    "gyroscope",
    "magnetometer",
    "autonomous_star_tracker",
    "coarse_sun_sensor",
    "fine_sun_sensor",
    "fine_earth_sensor",
    "gnss",
    "accelerometer",
];

pub const SENSOR_CLASSES: [&str; 8] = [
    "Gyroscope",
    "Magnetometer",
    "AutonomousStarTracker",
    "CoarseSunSensor",
    "FineSunSensor",
    "FineEarthSensor",
    "GNSS",
    "Accelerometer",
];

pub const SENSOR_WIDTH: [usize; 8] = [3, 3, 4, 1, 2, 2, 6, 3];

/// A fine Sun or Earth sensor reading is expected when the estimate puts the
/// target inside the field of view by this many predicted standard deviations.
pub const EXPECTED_READING_MARGIN_SIGMA: f64 = 3.0;

#[derive(Clone, Debug)]
pub struct SensorSpec {
    pub kind: usize,
    pub offset: usize,
    pub enabled: bool,
    pub ori: [f64; 4],
    pub mis: [f64; 4],
    /// Current truth bias; the estimator keeps the value it had at construction.
    pub bias: [f64; 6],
    /// Truth bias model: drift rate, random-walk rate, bounds and scale-factor error.
    pub bias_drift: [f64; 6],
    pub bias_std: [f64; 6],
    pub bias_lower: [f64; 6],
    pub bias_upper: [f64; 6],
    pub bias_scale: [f64; 6],
    pub chol: [[f64; 6]; 6],
    pub normal: [f64; 3],
    pub fov: [f64; 2],
    pub saturation: f64,
    pub sensitivity: f64,
    pub std: f64,
}

impl SensorSpec {
    pub(super) fn tracker_available(&self, earth: [f64; 3], sun: [f64; 3], q: [f64; 4]) -> bool {
        // For trackers fov[0] is the Sun cone and fov[1] the Earth limb margin.
        k::star_tracker_available(
            Some(earth),
            Some(sun),
            q,
            self.ori,
            self.mis,
            self.fov[0],
            self.fov[1],
        )
    }
}

/// Advance each sensor's truth bias by `dt` seconds of drift and random walk.
/// The draw for sensor i is keyed (seed, tick, BIAS_STREAM + i), as in Python
/// and C++. Sensors without drift or random walk are left alone.
pub(super) fn advance_biases(
    specs: &mut [SensorSpec],
    seed: u64,
    tick: u64,
    dt: f64,
) -> Result<(), String> {
    for (index, s) in specs.iter_mut().enumerate() {
        if s.bias_drift.iter().chain(&s.bias_std).all(|x| *x == 0.0) {
            continue;
        }
        let draw = philox_native::philox::standard_normals(
            seed,
            tick,
            bias_native::bias::BIAS_STREAM + index as u32,
            6,
        );
        let advanced = bias_native::bias::advance_bias(
            &s.bias,
            &s.bias_drift,
            &s.bias_std,
            &s.bias_lower,
            &s.bias_upper,
            dt,
            &draw,
        )?;
        s.bias.copy_from_slice(&advanced);
    }
    Ok(())
}

/// Current truth bias plus the scale-factor error of the unsaturated,
/// bias-free ideal value h, so that the reading is (1 + f) h + b.
#[allow(clippy::too_many_arguments)]
pub(super) fn scaled_bias(
    s: &SensorSpec,
    w: [f64; 3],
    q: [f64; 4],
    field: [f64; 3],
    specific: [f64; 3],
    sun_dir: [f64; 3],
    sun: [f64; 3],
    earth: [f64; 3],
    pos: [f64; 3],
    vel: [f64; 3],
) -> [f64; 6] {
    let mut bias = s.bias;
    if s.bias_scale.iter().all(|f| *f == 0.0) {
        return bias;
    }
    let (kind, ori, mis) = (s.kind, s.ori, s.mis);
    let l = std::array::from_fn(|i| std::array::from_fn(|j| s.chol[i][j]));
    let mut ideal = [0.0; 6];
    match kind {
        0 => ideal[..3].copy_from_slice(&k::rate_measurement(
            w,
            ori,
            mis,
            [0.0; 3],
            l,
            f64::INFINITY,
            false,
            false,
            None,
        )),
        1 | 7 => ideal[..3].copy_from_slice(&k::vector_measurement(
            if kind == 1 { field } else { specific },
            q,
            ori,
            mis,
            [0.0; 3],
            l,
            f64::INFINITY,
            false,
            false,
            None,
        )),
        3 => {
            ideal[0] = k::scalar_sun_measurement(
                sun_dir,
                q,
                ori,
                mis,
                s.normal,
                s.sensitivity,
                0.0,
                s.std,
                f64::INFINITY,
                false,
                false,
                None,
            )
        }
        4 | 5 => ideal[..2].copy_from_slice(&k::fine_direction_measurement(
            if kind == 4 { sun } else { earth },
            q,
            ori,
            mis,
            [0.0; 2],
            [[s.chol[0][0], s.chol[0][1]], [s.chol[1][0], s.chol[1][1]]],
            false,
            false,
            None,
        )),
        6 => {
            ideal[..3].copy_from_slice(&pos);
            ideal[3..].copy_from_slice(&vel);
        }
        _ => {}
    }
    for i in 0..6 {
        bias[i] += s.bias_scale[i] * ideal[i];
    }
    bias
}

#[derive(Clone, Debug)]
pub enum EstimateState {
    Mekf(super::base::AttitudeEstimator),
    Ekf(super::attitude_ekf::AttitudeEKF),
    Ukf(super::attitude_sequential_ukf::AttitudeSequentialUKF),
    BatchedUkf(super::attitude_batched_ukf::AttitudeBatchedUKF),
    Srukf(super::attitude_sequential_srukf::AttitudeSequentialSRUKF),
    Quest(super::attitude_determination::AttitudeQUEST),
    Triad(super::base::AttitudeEstimator),
    AugmentedMekf(super::augmented_attitude_mekf::AugmentedRuntimeState),
    AugmentedUkf(super::augmented_attitude_ukf::AugmentedUkfRuntimeState),
    AugmentedSrukf(super::augmented_attitude_srukf::AugmentedSrukfRuntimeState),
}

impl EstimateState {
    pub fn aug_meta(&self) -> Option<&super::augmented_attitude_mekf::AugmentedMeta> {
        match self {
            EstimateState::AugmentedMekf(aug) => Some(&aug.aug_meta),
            EstimateState::AugmentedUkf(aug) => Some(&aug.base.aug_meta),
            EstimateState::AugmentedSrukf(aug) => Some(&aug.base.aug_meta),
            _ => None,
        }
    }

    pub fn aug_state_len(&self) -> Option<usize> {
        match self {
            EstimateState::AugmentedMekf(aug) => Some(aug.aug_state.len()),
            EstimateState::AugmentedUkf(aug) => Some(aug.base.aug_state.len()),
            EstimateState::AugmentedSrukf(aug) => Some(aug.base.aug_state.len()),
            _ => None,
        }
    }

    pub fn covariance_size(&self) -> usize {
        match self {
            EstimateState::Ekf(_) => 7,
            EstimateState::AugmentedMekf(aug) => aug.covariance.len(),
            EstimateState::AugmentedUkf(aug) => aug.base.covariance.len(),
            EstimateState::AugmentedSrukf(aug) => aug.base.covariance.len(),
            _ => 6,
        }
    }

    pub fn quaternion_and_rate(&self) -> ([f64; 4], [f64; 3]) {
        match self {
            EstimateState::Mekf(b) | EstimateState::Triad(b) => (b.quaternion, b.rate),
            EstimateState::Quest(q) => (q.base.quaternion, q.base.rate),
            EstimateState::Ekf(e) => (e.quaternion, e.rate),
            EstimateState::Ukf(u) => (u.base.quaternion, u.base.rate),
            EstimateState::BatchedUkf(u) => (u.base.quaternion, u.base.rate),
            EstimateState::Srukf(u) => (u.base.quaternion, u.base.rate),
            EstimateState::AugmentedMekf(a) => (a.quaternion, a.rate),
            EstimateState::AugmentedUkf(a) => (a.base.quaternion, a.base.rate),
            EstimateState::AugmentedSrukf(a) => (a.base.quaternion, a.base.rate),
        }
    }

    pub fn set_quaternion_and_rate(&mut self, q: [f64; 4], w: [f64; 3]) {
        match self {
            EstimateState::Mekf(b) | EstimateState::Triad(b) => {
                b.quaternion = q;
                b.rate = w;
            }
            EstimateState::Quest(est) => {
                est.base.quaternion = q;
                est.base.rate = w;
            }
            EstimateState::Ekf(e) => {
                e.quaternion = q;
                e.rate = w;
            }
            EstimateState::Ukf(u) => {
                u.base.quaternion = q;
                u.base.rate = w;
            }
            EstimateState::BatchedUkf(u) => {
                u.base.quaternion = q;
                u.base.rate = w;
            }
            EstimateState::Srukf(u) => {
                u.base.quaternion = q;
                u.base.rate = w;
            }
            EstimateState::AugmentedMekf(a) => {
                a.quaternion = q;
                a.rate = w;
            }
            EstimateState::AugmentedUkf(a) => {
                a.base.quaternion = q;
                a.base.rate = w;
            }
            EstimateState::AugmentedSrukf(a) => {
                a.base.quaternion = q;
                a.base.rate = w;
            }
        }
    }

    pub fn quaternion(&self) -> [f64; 4] {
        match self {
            EstimateState::Mekf(base) | EstimateState::Triad(base) => base.quaternion,
            EstimateState::Quest(q) => q.base.quaternion,
            EstimateState::Ekf(ekf) => ekf.quaternion,
            EstimateState::Ukf(ukf) => ukf.base.quaternion,
            EstimateState::Srukf(srukf) => srukf.base.quaternion,
            EstimateState::BatchedUkf(batched) => batched.base.quaternion,
            EstimateState::AugmentedMekf(aug) => aug.quaternion,
            EstimateState::AugmentedUkf(aug) => aug.base.quaternion,
            EstimateState::AugmentedSrukf(aug) => aug.base.quaternion,
        }
    }

    pub fn rate(&self) -> [f64; 3] {
        match self {
            EstimateState::Mekf(base) | EstimateState::Triad(base) => base.rate,
            EstimateState::Quest(q) => q.base.rate,
            EstimateState::Ekf(ekf) => ekf.rate,
            EstimateState::Ukf(ukf) => ukf.base.rate,
            EstimateState::Srukf(srukf) => srukf.base.rate,
            EstimateState::BatchedUkf(batched) => batched.base.rate,
            EstimateState::AugmentedMekf(aug) => aug.rate,
            EstimateState::AugmentedUkf(aug) => aug.base.rate,
            EstimateState::AugmentedSrukf(aug) => aug.base.rate,
        }
    }

    /// Write the seed quaternion, rate and top-left covariance block into the
    /// flat estimate row at the standard offsets, so the OBC condition inputs
    /// (``est_valid``, ``cov_trace``) read the initial estimate instead of NaN
    /// before the first sensor update. The augmented filters also get their
    /// augmented state and full covariance, which ``covariance_trace`` sums.
    /// The diagnostic columns stay NaN.
    pub fn seed_estimate_row(&self, row: &mut [f64]) {
        row[0..4].copy_from_slice(&self.quaternion());
        row[4..7].copy_from_slice(&self.rate());
        match self {
            EstimateState::Mekf(base) | EstimateState::Triad(base) => {
                seed_fixed_cov::<6>(&base.covariance, row)
            }
            EstimateState::Quest(q) => seed_fixed_cov::<6>(&q.base.covariance, row),
            EstimateState::Ekf(ekf) => seed_fixed_cov::<7>(&ekf.covariance, row),
            EstimateState::Ukf(ukf) => seed_fixed_cov::<6>(&ukf.base.covariance, row),
            EstimateState::Srukf(srukf) => seed_fixed_cov::<6>(&srukf.base.covariance, row),
            EstimateState::BatchedUkf(batched) => {
                seed_fixed_cov::<6>(&batched.base.covariance, row)
            }
            EstimateState::AugmentedMekf(aug) => {
                seed_augmented_cov(&aug.covariance, &aug.aug_state, row)
            }
            EstimateState::AugmentedUkf(aug) => {
                seed_augmented_cov(&aug.base.covariance, &aug.base.aug_state, row)
            }
            EstimateState::AugmentedSrukf(aug) => {
                seed_augmented_cov(&aug.base.covariance, &aug.base.aug_state, row)
            }
        }
    }
}

/// Copy an ``N x N`` covariance into the flat estimate row starting at offset 7.
fn seed_fixed_cov<const N: usize>(cov: &[[f64; N]; N], row: &mut [f64]) {
    for a in 0..N {
        for b in 0..N {
            row[7 + a * N + b] = cov[a][b];
        }
    }
}

/// Copy the top-left 6x6 block of a flattened ``n_total x n_total`` augmented
/// covariance into the flat estimate row starting at offset 7, the augmented
/// state at offset 96 and the full covariance right after it (offset
/// ``96 + n_aug``), where the sampler writes them after an update.
fn seed_augmented_cov(cov: &[f64], aug_state: &[f64], row: &mut [f64]) {
    let n_aug = aug_state.len();
    let n_total = 6 + n_aug;
    for a in 0..6 {
        for b in 0..6 {
            row[7 + a * 6 + b] = cov[a * n_total + b];
        }
    }
    let cov_start = 96 + n_aug;
    if row.len() >= cov_start + n_total * n_total && cov.len() >= n_total * n_total {
        row[96..cov_start].copy_from_slice(aug_state);
        row[cov_start..cov_start + n_total * n_total]
            .copy_from_slice(&cov[..n_total * n_total]);
    }
}

fn compute_augmented_torques(
    r: &Runtime,
    y: &[f64],
    q_est: [f64; 4],
    field: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let mut applied_torque = [0.0; 3];
    let mut wheel_momentum = [0.0; 3];
    for (w_i, &cmd) in r.wheel_commands.iter().enumerate() {
        let ax = r.wheel_axes[w_i];
        for k_i in 0..3 {
            applied_torque[k_i] += ax[k_i] * cmd;
            wheel_momentum[k_i] += ax[k_i] * y[13 + w_i];
        }
    }
    if !r.dipole_commands.is_empty() && field.iter().all(|x| x.is_finite()) {
        let mut mtq_dipole = [0.0; 3];
        for (m_i, &cmd) in r.dipole_commands.iter().enumerate() {
            let ax = r.mtq_axes[m_i];
            for k_i in 0..3 {
                mtq_dipole[k_i] += ax[k_i] * cmd;
            }
        }
        let (qw, qx, qy, qz) = (q_est[0], q_est[1], q_est[2], q_est[3]);
        let r_bi = [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qw * qz),
                2.0 * (qx * qz + qw * qy),
            ],
            [
                2.0 * (qx * qy + qw * qz),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qw * qx),
            ],
            [
                2.0 * (qx * qz - qw * qy),
                2.0 * (qy * qz + qw * qx),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ];
        let b_body = [
            r_bi[0][0] * field[0] + r_bi[0][1] * field[1] + r_bi[0][2] * field[2],
            r_bi[1][0] * field[0] + r_bi[1][1] * field[1] + r_bi[1][2] * field[2],
            r_bi[2][0] * field[0] + r_bi[2][1] * field[1] + r_bi[2][2] * field[2],
        ];
        applied_torque[0] += mtq_dipole[1] * b_body[2] - mtq_dipole[2] * b_body[1];
        applied_torque[1] += mtq_dipole[2] * b_body[0] - mtq_dipole[0] * b_body[2];
        applied_torque[2] += mtq_dipole[0] * b_body[1] - mtq_dipole[1] * b_body[0];
    }
    (applied_torque, wheel_momentum)
}

pub struct SimulationSampler {
    pub specs: Vec<SensorSpec>,
    pub counts: [usize; 8],
    pub estimator_config: super::attitude_mekf::SensorConfig,
    pub estimate: Option<EstimateState>,
    pub is_ekf: bool,
    pub est_width: usize,
    pub epoch_jd: f64,
    pub seed: u64,
    pub nees: bool,
    pub previous_time: f64,
    bias_time: Option<f64>,
    pub sun_needed: bool,
    pub recorded_clean: [Vec<f64>; 8],
    pub recorded_reading: [Vec<f64>; 8],
    pub recorded_estimates: Vec<f64>,
    /// Consecutive ticks on which each fine Sun or Earth sensor, in sensor
    /// order, gave no reading although the estimate, after that tick's
    /// update, expected one. The estimate itself is not changed.
    pub recorded_expected_missing: Vec<f64>,
    pub expected_width: usize,
    /// The estimator whose layout the recorded estimate columns follow: the
    /// subsystem estimator, or the first mode estimator loaded. It stays set
    /// through modes without an estimator, whose rows are NaN.
    pub layout_estimate: Option<EstimateState>,
    /// Covariance size every runtime-switched estimator must share: the
    /// subsystem estimator's, or 6 without one.
    pub table_covariance_size: usize,
    /// Attitude and rate held through modes without an estimator, so the
    /// next estimator warm-starts from them.
    held_quaternion_and_rate: Option<([f64; 4], [f64; 3])>,
    pub recorded_rows: usize,
    scratch_clean: [Vec<f64>; 8],
    scratch_reading: [Vec<f64>; 8],
    scratch_estimate: Vec<f64>,
    scratch_readings_flat: Vec<f64>,
    expected_missing: Vec<f64>,
}

impl SimulationSampler {
    pub fn new(
        specs: Vec<SensorSpec>,
        counts: [usize; 8],
        estimate: Option<EstimateState>,
        epoch_jd: f64,
        seed: u64,
        nees: bool,
    ) -> Self {
        let is_ekf = matches!(estimate, Some(EstimateState::Ekf(_)));
        let mut estimator_config = super::attitude_mekf::SensorConfig::default();
        let mut total_width = 0;
        for s in &specs {
            estimator_config.code.push(s.kind as i64);
            estimator_config.orientation.push(s.ori);
            estimator_config.misalignment.push(s.mis);
            estimator_config.bias.push(s.bias);
            estimator_config.noise_cholesky.push(s.chol);
            estimator_config.normal.push(s.normal);
            estimator_config.fov.push(s.fov);
            estimator_config
                .scalars
                .push([s.saturation, s.sensitivity, s.std]);
            estimator_config.reference.push([0.0; 3]);
            estimator_config.enabled.push(s.enabled);
            estimator_config.offsets.push(total_width);
            total_width += SENSOR_WIDTH[s.kind];
        }
        let sun_needed = counts[2] + counts[3] + counts[4] > 0;
        let scratch_clean = std::array::from_fn(|k| vec![f64::NAN; counts[k]]);
        let scratch_reading = std::array::from_fn(|k| vec![f64::NAN; counts[k]]);
        let est_width = match &estimate {
            Some(EstimateState::Ekf(_)) => 109,
            Some(est) => {
                let n_aug = est.aug_state_len().unwrap_or(0);
                if est.aug_meta().is_some() {
                    let n_total = 6 + n_aug;
                    96 + n_aug + n_total * n_total
                } else {
                    96 + n_aug
                }
            }
            None => 0,
        };
        let mut scratch_estimate = if estimate.is_some() {
            vec![f64::NAN; est_width]
        } else {
            Vec::new()
        };
        if let Some(est) = &estimate {
            est.seed_estimate_row(&mut scratch_estimate);
        }
        let scratch_readings_flat = vec![f64::NAN; total_width];
        let expected_width = if estimate.is_some() {
            specs.iter().filter(|s| s.kind == 4 || s.kind == 5).count()
        } else {
            0
        };
        let table_covariance_size = estimate.as_ref().map_or(6, |e| e.covariance_size());
        let layout_estimate = estimate.clone();
        Self {
            specs,
            counts,
            estimator_config,
            estimate,
            is_ekf,
            est_width,
            epoch_jd,
            seed,
            nees,
            previous_time: 0.0,
            bias_time: None,
            sun_needed,
            recorded_clean: std::array::from_fn(|_| Vec::new()),
            recorded_reading: std::array::from_fn(|_| Vec::new()),
            recorded_estimates: Vec::new(),
            recorded_expected_missing: Vec::new(),
            expected_width,
            layout_estimate,
            table_covariance_size,
            held_quaternion_and_rate: None,
            recorded_rows: 0,
            scratch_clean,
            scratch_reading,
            scratch_estimate,
            scratch_readings_flat,
            expected_missing: vec![0.0; expected_width],
        }
    }

    pub fn sample(
        &mut self,
        y: &[f64],
        time: f64,
        tick: u64,
        r: &Runtime,
    ) -> Result<(), String> {
        for k in 0..8 {
            self.scratch_clean[k].fill(f64::NAN);
            self.scratch_reading[k].fill(f64::NAN);
        }
        // Truth bias models advance once per sample, also while a sensor is
        // disabled or occulted. The first sample keeps the initial bias. The
        // draw for sensor i is keyed (seed, tick, BIAS_STREAM + i), as in
        // Python and C++.
        match self.bias_time {
            None => self.bias_time = Some(time),
            Some(previous) if time > previous => {
                advance_biases(&mut self.specs, self.seed, tick, time - previous)?;
                self.bias_time = Some(time);
            }
            Some(_) => {}
        }
        let jd = self.epoch_jd + time / 86400.0;
        let q = [y[0], y[1], y[2], y[3]];
        let w = super::vec3(&y[4..]);
        let pos = super::vec3(&y[7..]);
        let vel = super::vec3(&y[10..]);
        let earth = pos.map(|x| -x);
        let mut sun = [0.0; 3];
        let mut sun_dir = [0.0; 3];
        let mut visible = false;
        if self.sun_needed {
            let eph = r
                .ephemeris
                .as_ref()
                .ok_or_else(|| "Sun and star tracker sensors require an ephemeris".to_owned())?;
            let tdb = magnetic_native::native_tdb_jd(jd).map_err(|e| e.to_string())?;
            let sp = super::scale3(eph.position_km(0, tdb).map_err(|e| e.to_string())?, 1000.0);
            sun = super::sub3(sp, pos);
            let sun_norm = (sun[0] * sun[0] + sun[1] * sun[1] + sun[2] * sun[2]).sqrt();
            if sun_norm > 0.0 {
                let inv = 1.0 / sun_norm;
                sun_dir = [sun[0] * inv, sun[1] * inv, sun[2] * inv];
            }
            visible = ephemeris_native::native_eclipse(pos, sp, r.radius, 696340000.0).0 > 0.0;
        }
        let need_aug_mag = self
            .estimate
            .as_ref()
            .and_then(|e| e.aug_meta())
            .is_some_and(|m| m.estimate_residual_dipole);
        let field = if self.counts[1] > 0 {
            r.magnetic
                .as_ref()
                .ok_or_else(|| "magnetometer requires a magnetic model".to_owned())?
                .field_inertial_tesla(pos, jd)
                .map_err(|e| e.to_string())?
        } else if need_aug_mag {
            if let Some(mag) = r.magnetic.as_ref() {
                mag.field_inertial_tesla(pos, jd)
                    .map_err(|e| e.to_string())?
            } else {
                [f64::NAN; 3]
            }
        } else if self.estimate.as_ref().and_then(|e| e.aug_meta()).is_some() {
            [f64::NAN; 3]
        } else {
            [0.0; 3]
        };
        let specific = if self.counts[7] > 0 {
            let d = super::derivative_vec(y, jd, r)?;
            let g = gravity_native::native_acceleration(pos, r.mu, r.radius, &r.zonals)
                .map_err(|e| e.to_string())?;
            super::sub3(super::vec3(&d[10..]), g)
        } else {
            [0.0; 3]
        };

        for (index, s) in self.specs.iter().enumerate() {
            if !s.enabled {
                continue;
            }
            let kind = s.kind;
            let ori = s.ori;
            let mis = s.mis;
            if kind == 3 && !visible {
                continue;
            }
            if (kind == 4 || kind == 5)
                && !k::fine_direction_available(
                    if kind == 4 { sun } else { earth },
                    q,
                    ori,
                    mis,
                    s.fov,
                    true,
                    kind == 5 || visible,
                )
            {
                continue;
            }
            if kind == 2 && !s.tracker_available(earth, sun, q) {
                continue;
            }
            let draw = philox_native::philox::standard_normals(self.seed, tick, index as u32, 6);
            let l = std::array::from_fn(|i| std::array::from_fn(|j| s.chol[i][j]));
            // Scale-factor error acts on the unsaturated ideal value h, so
            // the reading is (1 + f) h + b.
            let bias = scaled_bias(s, w, q, field, specific, sun_dir, sun, earth, pos, vel);
            let b = [bias[0], bias[1], bias[2]];
            let z = Some([draw[0], draw[1], draw[2]]);
            for noisy in [false, true] {
                let dest = if noisy {
                    &mut self.scratch_reading[kind]
                } else {
                    &mut self.scratch_clean[kind]
                };
                match kind {
                    0 => {
                        let v = k::rate_measurement(
                            w, ori, mis, b, l, s.saturation, noisy, noisy, z,
                        );
                        dest[s.offset..s.offset + 3].copy_from_slice(&v);
                    }
                    1 | 7 => {
                        let v = k::vector_measurement(
                            if kind == 1 { field } else { specific },
                            q,
                            ori,
                            mis,
                            b,
                            l,
                            s.saturation,
                            noisy,
                            noisy,
                            z,
                        );
                        dest[s.offset..s.offset + 3].copy_from_slice(&v);
                    }
                    2 => {
                        let v = k::star_tracker_measurement(q, ori, mis, l, noisy, z);
                        dest[s.offset..s.offset + 4].copy_from_slice(&v);
                    }
                    3 => {
                        let v = k::scalar_sun_measurement(
                            sun_dir,
                            q,
                            ori,
                            mis,
                            s.normal,
                            s.sensitivity,
                            bias[0],
                            s.std,
                            s.saturation,
                            noisy,
                            noisy,
                            Some(draw[0]),
                        );
                        dest[s.offset] = v;
                    }
                    4 | 5 => {
                        let v = k::fine_direction_measurement(
                            if kind == 4 { sun } else { earth },
                            q,
                            ori,
                            mis,
                            [bias[0], bias[1]],
                            [[s.chol[0][0], s.chol[0][1]], [s.chol[1][0], s.chol[1][1]]],
                            noisy,
                            noisy,
                            Some([draw[0], draw[1]]),
                        );
                        dest[s.offset..s.offset + 2].copy_from_slice(&v);
                    }
                    _ => {
                        for i in 0..6 {
                            let base = if i < 3 { pos[i] } else { vel[i - 3] };
                            dest[s.offset + i] = if noisy {
                                base + bias[i] + (0..6).map(|j| s.chol[i][j] * draw[j]).sum::<f64>()
                            } else {
                                base
                            };
                        }
                    }
                }
            }
        }

        self.scratch_readings_flat.fill(f64::NAN);
        for (i, s) in self.specs.iter().enumerate() {
            self.estimator_config.reference[i] = match s.kind {
                1 => field,
                3 | 4 => sun,
                5 => earth,
                _ => [0.0; 3],
            };
            let off = self.estimator_config.offsets[i];
            let w_len = SENSOR_WIDTH[s.kind];
            self.scratch_readings_flat[off..off + w_len]
                .copy_from_slice(&self.scratch_reading[s.kind][s.offset..s.offset + w_len]);
        }

        // A mode without an estimator still advances the clock, so the next
        // estimator predicts over one sensor interval, as in Python.
        let dt = time - self.previous_time;
        self.previous_time = time;
        if let Some(est) = self.estimate.as_mut() {
            match est {
                EstimateState::Mekf(mekf) => {
                    let values = super::attitude_mekf::step_diagnostics(
                        mekf,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        y,
                        self.nees,
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                }
                EstimateState::Ekf(ekf) => {
                    let values = super::attitude_ekf::step_diagnostics(
                        ekf,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        y,
                        self.nees,
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                }
                EstimateState::Ukf(ukf) => {
                    let values = super::attitude_sequential_ukf::step_diagnostics_sun(
                        ukf,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        y,
                        self.nees,
                        visible,
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                }
                EstimateState::BatchedUkf(batched_ukf) => {
                    let values = super::attitude_batched_ukf::step_diagnostics(
                        batched_ukf,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        y,
                        self.nees,
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                }
                EstimateState::Srukf(srukf) => {
                    let values = super::attitude_sequential_srukf::step_diagnostics_sun(
                        srukf,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        y,
                        self.nees,
                        visible,
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                }
                EstimateState::Quest(est) => {
                    // One weight per sensor, validated in switch_estimator;
                    // none means 1.0 for every sensor.
                    let det_weights: &[f64] = est.weights.as_deref().unwrap_or(&[]);
                    super::attitude_determination::step_determination(
                        true,
                        &mut est.base.quaternion,
                        &mut est.base.rate,
                        &mut est.base.covariance,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        field,
                        sun,
                        earth,
                        det_weights,
                    );
                    self.scratch_estimate.fill(f64::NAN);
                    self.scratch_estimate[0..4].copy_from_slice(&est.base.quaternion);
                    self.scratch_estimate[4..7].copy_from_slice(&est.base.rate);
                    for i in 0..6 {
                        for j in 0..6 {
                            self.scratch_estimate[7 + 6 * i + j] = est.base.covariance[i][j];
                        }
                    }
                    // The attitude and rate blocks, as the filters record them.
                    for i in 0..3 {
                        for j in 0..3 {
                            self.scratch_estimate[78 + 3 * i + j] = est.base.covariance[i][j];
                            self.scratch_estimate[87 + 3 * i + j] = est.base.covariance[3 + i][3 + j];
                        }
                    }
                }
                EstimateState::Triad(base) => {
                    super::attitude_determination::step_determination(
                        false,
                        &mut base.quaternion,
                        &mut base.rate,
                        &mut base.covariance,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        field,
                        sun,
                        earth,
                        &[],
                    );
                    self.scratch_estimate.fill(f64::NAN);
                    self.scratch_estimate[0..4].copy_from_slice(&base.quaternion);
                    self.scratch_estimate[4..7].copy_from_slice(&base.rate);
                    for i in 0..6 {
                        for j in 0..6 {
                            self.scratch_estimate[7 + 6 * i + j] = base.covariance[i][j];
                        }
                    }
                    // The attitude and rate blocks, as the filters record them.
                    for i in 0..3 {
                        for j in 0..3 {
                            self.scratch_estimate[78 + 3 * i + j] = base.covariance[i][j];
                            self.scratch_estimate[87 + 3 * i + j] = base.covariance[3 + i][3 + j];
                        }
                    }
                }
                EstimateState::AugmentedMekf(aug) => {
                    let (applied_torque, wheel_momentum) =
                        compute_augmented_torques(r, y, aug.quaternion, field);
                    let values = super::augmented_attitude_mekf::step_diagnostics(
                        aug,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        applied_torque,
                        wheel_momentum,
                        field,
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                }
                EstimateState::AugmentedUkf(aug) => {
                    let (applied_torque, wheel_momentum) =
                        compute_augmented_torques(r, y, aug.base.quaternion, field);
                    let values = super::augmented_attitude_ukf::step_diagnostics(
                        aug,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        applied_torque,
                        wheel_momentum,
                        field,
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                }
                EstimateState::AugmentedSrukf(aug) => {
                    let (applied_torque, wheel_momentum) =
                        compute_augmented_torques(r, y, aug.base.quaternion, field);
                    let values = super::augmented_attitude_srukf::step_diagnostics(
                        aug,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        applied_torque,
                        wheel_momentum,
                        field,
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                }
            }
        }
        if self.expected_width > 0 && self.estimate.is_some() {
            // The step above leaves the updated quaternion and its 3x3
            // rotation-error covariance in the estimate row.
            let e = &self.scratch_estimate;
            let q_est = [e[0], e[1], e[2], e[3]];
            let start = if self.is_ekf { 91 } else { 78 };
            let covariance: k::Mat3 =
                std::array::from_fn(|a| std::array::from_fn(|b| e[start + a * 3 + b]));
            let mut column = 0;
            for (i, s) in self.specs.iter().enumerate() {
                if s.kind != 4 && s.kind != 5 {
                    continue;
                }
                let expected = k::fine_direction_expected(
                    if s.kind == 4 { sun } else { earth },
                    q_est,
                    s.ori,
                    s.mis,
                    s.fov,
                    covariance,
                    EXPECTED_READING_MARGIN_SIGMA,
                    s.enabled,
                    s.kind == 5 || visible,
                );
                let off = self.estimator_config.offsets[i];
                let arrived = self.scratch_readings_flat[off..off + 2]
                    .iter()
                    .all(|x| x.is_finite());
                self.expected_missing[column] = if expected && !arrived {
                    self.expected_missing[column] + 1.0
                } else {
                    0.0
                };
                column += 1;
            }
        }
        Ok(())
    }

    pub fn set_sensor_enabled(&mut self, index: usize, enabled: bool) {
        if index < self.specs.len() {
            self.specs[index].enabled = enabled;
        }
        if index < self.estimator_config.enabled.len() {
            self.estimator_config.enabled[index] = enabled;
        }
    }

    pub fn readings_flat(&self) -> &[f64] {
        &self.scratch_readings_flat
    }

    /// Check that ``next`` can run in this simulation: it shares the table's
    /// covariance size, and an ``AttitudeQUEST`` with weights has one per
    /// sensor.
    pub fn validate_estimator(&self, next: &EstimateState) -> Result<(), String> {
        if next.covariance_size() != self.table_covariance_size {
            return Err(
                "estimators switched at runtime must all share one covariance size".into(),
            );
        }
        if let EstimateState::Quest(est) = next {
            if let Some(ref w) = est.weights {
                if w.len() != self.specs.len() {
                    return Err(format!(
                        "AttitudeQUEST weights in a simulation need one weight per ADCS sensor ({}), got {}",
                        self.specs.len(),
                        w.len()
                    ));
                }
            }
        }
        Ok(())
    }

    /// Allocate the estimate columns for ``layout`` when none are allocated
    /// yet (no subsystem estimator), before the first row is recorded.
    pub fn reserve_estimates(&mut self, layout: &EstimateState) {
        if self.est_width > 0 {
            return;
        }
        let is_ekf = matches!(layout, EstimateState::Ekf(_));
        self.est_width = if is_ekf { 109 } else { 96 };
        self.is_ekf = is_ekf;
        self.scratch_estimate = vec![f64::NAN; self.est_width];
        self.expected_width = self.specs.iter().filter(|s| s.kind == 4 || s.kind == 5).count();
        self.expected_missing = vec![0.0; self.expected_width];
        self.layout_estimate = Some(layout.clone());
    }

    /// Load ``next`` (``None`` for a mode without an estimator). Unless
    /// ``reset``, it warm-starts from the live attitude and rate, or from the
    /// ones held since the last estimator, as the Python runtime table does;
    /// with ``reset`` (and on the initial load) it keeps its own initial state.
    pub fn switch_estimator(
        &mut self,
        next: Option<EstimateState>,
        reset: bool,
    ) -> Result<(), String> {
        let Some(mut next_est) = next else {
            if let Some(ref prev) = self.estimate {
                self.held_quaternion_and_rate = Some(prev.quaternion_and_rate());
            }
            self.estimate = None;
            return Ok(());
        };
        self.validate_estimator(&next_est)?;
        if !reset {
            let held = match self.estimate {
                Some(ref prev) => Some(prev.quaternion_and_rate()),
                None => self.held_quaternion_and_rate,
            };
            if let Some((q, w)) = held {
                next_est.set_quaternion_and_rate(q, w);
            }
        }
        self.reserve_estimates(&next_est);
        self.is_ekf = matches!(next_est, EstimateState::Ekf(_));
        self.estimate = Some(next_est);
        Ok(())
    }

    pub fn has_estimator(&self) -> bool {
        self.estimate.is_some()
    }

    pub fn estimate_slice(&self) -> &[f64] {
        &self.scratch_estimate
    }

    pub fn covariance_trace(&self) -> f64 {
        let Some(ref est) = self.estimate else {
            return f64::NAN;
        };
        if self.scratch_estimate.len() < 43 || !self.scratch_estimate[7].is_finite() {
            return f64::NAN;
        }
        // The augmented estimators carry a full (6 + n_aug)^2 covariance that
        // the OBC covariance-trace condition sums in its entirety, matching the
        // Python and C++ backends; the flattened matrix follows aug_state.
        if let Some(n_aug) = est.aug_state_len() {
            let n_total = 6 + n_aug;
            let base = 96 + n_aug;
            if self.scratch_estimate.len() < base + n_total * n_total {
                return f64::NAN;
            }
            return (0..n_total)
                .map(|i| self.scratch_estimate[base + i * n_total + i])
                .sum();
        }
        let dim = match est {
            EstimateState::Ekf(_) => 7,
            _ => 6,
        };
        if self.scratch_estimate.len() < 7 + dim * dim {
            return f64::NAN;
        }
        (0..dim)
            .map(|i| self.scratch_estimate[7 + i * dim + i])
            .sum()
    }

    pub fn record(&mut self, sampled_this_step: bool) {
        self.recorded_rows += 1;
        if sampled_this_step {
            for k in 0..8 {
                self.recorded_clean[k].extend_from_slice(&self.scratch_clean[k]);
                self.recorded_reading[k].extend_from_slice(&self.scratch_reading[k]);
            }
            if self.estimate.is_some() {
                self.recorded_estimates
                    .extend_from_slice(&self.scratch_estimate);
                self.recorded_expected_missing
                    .extend_from_slice(&self.expected_missing);
            } else if self.est_width > 0 {
                // A mode without an estimator: no estimate this tick.
                self.recorded_estimates
                    .resize(self.recorded_estimates.len() + self.est_width, f64::NAN);
                self.recorded_expected_missing.resize(
                    self.recorded_expected_missing.len() + self.expected_width,
                    f64::NAN,
                );
            }
        } else {
            for k in 0..8 {
                self.recorded_clean[k]
                    .resize(self.recorded_clean[k].len() + self.counts[k], f64::NAN);
                self.recorded_reading[k]
                    .resize(self.recorded_reading[k].len() + self.counts[k], f64::NAN);
            }
            if self.est_width > 0 {
                let w = self.est_width;
                self.recorded_estimates
                    .resize(self.recorded_estimates.len() + w, f64::NAN);
                self.recorded_expected_missing.resize(
                    self.recorded_expected_missing.len() + self.expected_width,
                    f64::NAN,
                );
            }
        }
    }
}
