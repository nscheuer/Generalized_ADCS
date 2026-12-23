//! Pure-Rust in-loop sensor sampling and attitude estimation.

use adcs_subsystem::state_layout::{BASE_SIZE, POSITION, QUATERNION, RATES, VELOCITY};

use std::cell::Cell;

use super::estimator_health::Health;
use super::wheel_speed::WheelSpeedSampler;
use obc_subsystem::EstimatorFailure;

use super::augmented_process::AugmentedProcess;
use super::process_model::{
    ProcessInputs, ProcessModel, DRAG, ENVIRONMENT_SIZE, RESIDUAL_DIPOLE, SRP, THRUSTER,
};
use super::{sensor_kernels as k, Runtime};
use adcs_subsystem::estimator::orbit_estimator::base::{
    orbit_update, Mat6, OrbitEstimate, OrbitEstimator, OrbitMeasurement, ORBIT_RECORD_WIDTH,
};

include!("sensor_layout.rs");

/// Number of sensor kinds in the generated table.
pub const SENSOR_KIND_COUNT: usize = SENSOR_WIDTH.len();

/// Star-field gates of one autonomous star tracker: a Moon exclusion cone
/// and at least `min_stars` catalogue stars within `star_fov_half_angle`
/// of +Z, outside the Earth and Moon discs.
#[derive(Clone, Debug)]
pub struct StarGate {
    pub min_stars: usize,
    pub star_fov_half_angle: f64,
    pub moon_exclusion_half_angle: f64,
    pub directions: std::sync::Arc<Vec<[f64; 3]>>,
}

impl StarGate {
    /// Whether the tracker may report: `moon` points from the spacecraft
    /// to the Moon [m].
    pub fn open(
        &self,
        q: [f64; 4],
        ori: [f64; 4],
        mis: [f64; 4],
        pos: [f64; 3],
        moon: [f64; 3],
    ) -> bool {
        if self.moon_exclusion_half_angle > 0.0
            && adcs_subsystem::sensors::in_forward_cone(
                k::rotate_inertial_to_sensor(moon, q, ori, mis),
                self.moon_exclusion_half_angle,
            )
        {
            return false;
        }
        if self.min_stars > 0 {
            let boresight =
                adcs_subsystem::sensors::boresight_inertial(q, ori, mis);
            let count = star_catalogue_native::star_catalogue::count_visible(
                &self.directions,
                boresight,
                self.star_fov_half_angle,
                pos,
                star_catalogue_native::STAR_EARTH_RADIUS_M,
                moon,
                self.min_stars,
            );
            if count < self.min_stars {
                return false;
            }
        }
        true
    }
}

/// The Moon relative to the spacecraft [m] when a gate needs it, else zero.
pub fn gate_moon(
    gates: &[Option<StarGate>],
    r: &Runtime,
    jd: f64,
    pos: [f64; 3],
) -> Result<[f64; 3], String> {
    if !gates.iter().flatten().any(|g| g.min_stars > 0 || g.moon_exclusion_half_angle > 0.0) {
        return Ok([0.0; 3]);
    }
    let eph = r
        .ephemeris
        .as_ref()
        .ok_or_else(|| "Sun and star tracker sensors require an ephemeris".to_owned())?;
    let tdb = magnetic_native::native_tdb_jd(jd).map_err(|e| e.to_string())?;
    let mp = super::scale3(eph.position_km(2, tdb).map_err(|e| e.to_string())?, 1000.0);
    Ok(super::sub3(mp, pos))
}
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
    /// Coarse Sun sensor earthshine: Bond albedo (0 turns it off) and Earth
    /// radius in metres.
    pub albedo: f64,
    pub earth_radius: f64,
}

/// Earthshine seen by a coarse Sun sensor (zero without an albedo). `sun`
/// is the satellite-to-Sun vector, so the Sun from the Earth's centre is
/// `sun + pos`.
pub(super) fn earthshine(s: &SensorSpec, q: [f64; 4], sun: [f64; 3], pos: [f64; 3]) -> f64 {
    if s.kind != SENSOR_COARSE_SUN_SENSOR || s.albedo <= 0.0 {
        return 0.0;
    }
    k::earthshine_measurement_in_cone(
        [sun[0] + pos[0], sun[1] + pos[1], sun[2] + pos[2]],
        pos,
        q,
        s.ori,
        s.mis,
        s.normal,
        s.sensitivity,
        s.albedo,
        s.earth_radius,
        s.fov[0],
    )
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
        let mut draw = [0.0; 6];
        philox_native::philox::standard_normals_into(
            seed,
            tick,
            bias_native::bias::BIAS_STREAM + index as u32,
            &mut draw,
        );
        bias_native::bias::advance_bias(
            &mut s.bias,
            &s.bias_drift,
            &s.bias_std,
            &s.bias_lower,
            &s.bias_upper,
            dt,
            &draw,
        )?;
    }
    Ok(())
}

/// Current truth bias plus the scale-factor error of the unsaturated,
/// bias-free ideal value h, so that the reading is (1 + f) h + b.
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
        SENSOR_GYROSCOPE => ideal[..3].copy_from_slice(&k::rate_measurement(
            w,
            ori,
            mis,
            [0.0; 3],
            l,
            f64::INFINITY,
            false,
            k::MeasurementNoise::Off,
        )),
        SENSOR_MAGNETOMETER | SENSOR_ACCELEROMETER => {
            ideal[..3].copy_from_slice(&k::vector_measurement(
                if kind == SENSOR_MAGNETOMETER {
                    field
                } else {
                    specific
                },
                q,
                ori,
                mis,
                [0.0; 3],
                l,
                f64::INFINITY,
                false,
                k::MeasurementNoise::Off,
            ))
        }
        SENSOR_COARSE_SUN_SENSOR => {
            ideal[0] = k::scalar_sun_measurement_with_earthshine_in_cone(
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
                k::MeasurementNoise::Off,
                earthshine(s, q, sun, pos),
                s.fov[0],
            )
        }
        SENSOR_FINE_SUN_SENSOR | SENSOR_FINE_EARTH_SENSOR => {
            ideal[..2].copy_from_slice(&k::fine_direction_measurement(
                if kind == SENSOR_FINE_SUN_SENSOR {
                    sun
                } else {
                    earth
                },
                q,
                ori,
                mis,
                [0.0; 2],
                [[s.chol[0][0], s.chol[0][1]], [s.chol[1][0], s.chol[1][1]]],
                false,
                k::MeasurementNoise::Off,
            ))
        }
        SENSOR_GNSS => {
            ideal[..3].copy_from_slice(&pos);
            ideal[3..].copy_from_slice(&vel);
        }
        // A star tracker has no scale-factor error.
        SENSOR_AUTONOMOUS_STAR_TRACKER => {}
        // sensor_specs accepts only the kinds of the generated table.
        _ => unreachable!("unknown sensor kind"),
    }
    for i in 0..6 {
        bias[i] += s.bias_scale[i] * ideal[i];
    }
    bias
}

/// Hardware the flight software assumes when it differs from the plant (a
/// "model satellite"). It lists the same devices as the plant, in the same
/// order; only their parameters and the inertia may differ.
#[derive(Clone, Debug)]
pub struct ModelSatellite {
    /// One per plant sensor: mounting, misalignment, bias, noise and limits.
    pub specs: Vec<SensorSpec>,
    /// Total inertia, rotors included (kg m^2).
    pub inertia: [[f64; 3]; 3],
    /// Wheel spin axes, rotor inertias, torque and momentum limits.
    pub wheel_axes: Vec<[f64; 3]>,
    pub wheel_inertias: Vec<f64>,
    pub wheel_max_torque: Vec<f64>,
    pub wheel_max_momentum: Vec<f64>,
    /// Magnetorquer axes and dipole limits.
    pub mtq_axes: Vec<[f64; 3]>,
    pub mtq_max_dipole: Vec<f64>,
    pub disturbances: ModelDisturbances,
}

/// Panel geometry and thruster parameters known to the selected estimator.
#[derive(Clone, Debug, Default)]
pub struct ModelDisturbances {
    pub normals: Vec<[f64; 3]>,
    pub arms: Vec<[f64; 3]>,
    pub areas: Vec<f64>,
    pub drag_coefficients: Vec<f64>,
    pub optical_coefficients: Vec<[f64; 3]>,
    pub residual_dipole: Option<[f64; 3]>,
    pub thruster_axes: Vec<[f64; 3]>,
    pub thruster_arms: Vec<[f64; 3]>,
    pub thruster_thrust: Vec<f64>,
}

impl ModelSatellite {
    /// Inertia without the wheel rotors' spin-axis inertia.
    pub fn bus_inertia(&self) -> [[f64; 3]; 3] {
        let mut bus = self.inertia;
        for (axis, &rotor) in self.wheel_axes.iter().zip(self.wheel_inertias.iter()) {
            for r in 0..3 {
                for c in 0..3 {
                    bus[r][c] -= rotor * axis[r] * axis[c];
                }
            }
        }
        bus
    }
}

/// The measurement models an estimator uses, one per sensor in `specs`.
pub(super) fn set_saturation(
    config: &mut super::attitude_mekf::SensorConfig,
    settings: super::process_model::SaturationSettings,
) {
    for (&code, row) in config.code.iter().zip(&mut config.scalars) {
        if matches!(code as usize, SENSOR_GYROSCOPE | SENSOR_MAGNETOMETER) {
            row[1] = f64::from(settings.code);
            row[2] = settings.inflation.unwrap_or(1.);
        }
    }
}

pub(super) fn estimator_config(specs: &[SensorSpec]) -> super::attitude_mekf::SensorConfig {
    let mut config = super::attitude_mekf::SensorConfig::default();
    let mut total_width = 0;
    for s in specs {
        config.code.push(s.kind as i64);
        config.orientation.push(s.ori);
        config.misalignment.push(s.mis);
        config.bias.push(s.bias);
        config.noise_cholesky.push(s.chol);
        config.normal.push(s.normal);
        config.fov.push(s.fov);
        config.scalars.push([s.saturation, s.sensitivity, s.std]);
        config.reference.push([0.0; 3]);
        config.enabled.push(s.enabled);
        config.offsets.push(total_width);
        total_width += SENSOR_WIDTH[s.kind];
    }
    config
}

// One state per simulation, so the size difference costs little; boxing
// would add an allocation and indirection on every estimator step.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum EstimateState {
    Mekf(super::base::AttitudeEstimator),
    Ekf(super::attitude_ekf::AttitudeEKF),
    Ukf(super::attitude_sequential_ukf::AttitudeSequentialUKF),
    BatchedUkf(super::attitude_batched_ukf::AttitudeBatchedUKF),
    Srukf(super::attitude_sequential_srukf::AttitudeSequentialSRUKF),
    Quest(super::attitude_determination::AttitudeQUEST),
    Triad(super::base::AttitudeEstimator),
    Request(super::attitude_determination::AttitudeREQUEST),
    AugmentedMekf(super::augmented_attitude_mekf::AugmentedRuntimeState),
    AugmentedUkf(super::augmented_attitude_ukf::AugmentedUkfRuntimeState),
    AugmentedSrukf(super::augmented_attitude_srukf::AugmentedSrukfRuntimeState),
}

impl EstimateState {
    /// Advance a prior without consuming measurements or reporting a row.
    fn predict_interval(
        &mut self,
        dt: f64,
        model: &ProcessModel,
        mut inputs: ProcessInputs,
        y: &[f64],
        previous_wheels: &mut Vec<f64>,
        srukf_factor: &mut Vec<f64>,
    ) -> Result<(), &'static str> {
        if let Some(&meta) = self.aug_meta() {
            let count = model.wheel_axes.len();
            if meta.n_bias < meta.n_aug && count > 0 {
                // The measured wheel change includes rotor acceleration, so
                // this model has zero rotor inertias. Starting at h0 with
                // u = (h0 - h1) / dt gives the body the delivered impulse
                // and lets RK4 sample h throughout this span, even at a stop.
                let momenta = y
                    .get(BASE_SIZE..BASE_SIZE + count)
                    .ok_or("missing wheel momenta in estimator state")?;
                if dt > 0. && !previous_wheels.is_empty() {
                    inputs.momentum.copy_from_slice(previous_wheels);
                    for i in 0..count {
                        inputs.commands[i] = (previous_wheels[i] - momenta[i]) / dt;
                    }
                } else {
                    inputs.momentum.copy_from_slice(momenta);
                    inputs.commands[..count].fill(0.);
                }
                previous_wheels.clear();
                previous_wheels.extend_from_slice(momenta);
            }
            if dt == 0. {
                return Ok(());
            }
            let process = AugmentedProcess::new(model, inputs, meta);
            return match self {
                Self::AugmentedMekf(s) => process.predict_mekf(s, dt),
                Self::AugmentedUkf(s) => {
                    process.predict_ukf(&mut s.base, dt, [s.alpha, s.beta, s.kappa], false)
                }
                Self::AugmentedSrukf(s) => process.predict_with_factor(
                    &mut s.base,
                    dt,
                    [s.alpha, s.beta, s.kappa],
                    Some(srukf_factor),
                ),
                _ => unreachable!(),
            };
        }
        // Plain filters keep their own prediction, including square-root noise.
        macro_rules! predict {
            ($module:ident, $state:expr $(, $parameter:expr)*) => {{
                let state = &mut $state;
                (state.quaternion, state.rate, state.covariance) = super::$module::predict_dynamics(
                    state.quaternion, state.rate, state.covariance, state.acceleration_psd,
                    dt, $($parameter,)* model, &inputs,
                )?;
            }};
        }
        match self {
            Self::Mekf(s) => predict!(attitude_mekf, *s),
            Self::Ekf(s) => predict!(attitude_ekf, *s),
            Self::Ukf(s) => predict!(attitude_sequential_ukf, s.base, s.alpha, s.beta, s.kappa),
            Self::BatchedUkf(s) => predict!(attitude_batched_ukf, s.base, s.alpha, s.beta, s.kappa),
            Self::Srukf(s) => predict!(attitude_sequential_srukf, s.base, s.alpha, s.beta, s.kappa),
            _ => return Err("a dynamics process model requires an attitude filter"),
        }
        Ok(())
    }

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

    /// Rows of the covariance (6, 7 for the EKF, 6 + augmented length).
    pub fn covariance_size(&self) -> usize {
        match self {
            EstimateState::Ekf(_) => 7,
            _ => 6 + self.aug_state_len().unwrap_or(0),
        }
    }

    /// The live state in the carrier format of the estimator switch.
    pub fn to_carry(&self) -> super::handoff::CarryState {
        let plain = |b: &super::base::AttitudeEstimator| super::handoff::CarryState {
            quaternion: b.quaternion,
            rate: b.rate,
            aug_state: Vec::new(),
            covariance: b.covariance.iter().flatten().copied().collect(),
            full_quaternion: false,
            layout: None,
        };
        let augmented = |a: &super::augmented_attitude_mekf::AugmentedRuntimeState| {
            super::handoff::CarryState {
                quaternion: a.quaternion,
                rate: a.rate,
                aug_state: a.aug_state.clone(),
                covariance: a.covariance.clone(),
                full_quaternion: false,
                layout: Some((a.aug_meta, a.sensor_bias_map.clone())),
            }
        };
        match self {
            EstimateState::Mekf(b) | EstimateState::Triad(b) => plain(b),
            EstimateState::Quest(q) => plain(&q.base),
            EstimateState::Request(r) => plain(&r.base),
            EstimateState::Ukf(u) => plain(&u.base),
            EstimateState::BatchedUkf(u) => plain(&u.base),
            EstimateState::Srukf(u) => plain(&u.base),
            EstimateState::Ekf(e) => super::handoff::CarryState {
                quaternion: e.quaternion,
                rate: e.rate,
                aug_state: Vec::new(),
                covariance: e.covariance.iter().flatten().copied().collect(),
                full_quaternion: true,
                layout: None,
            },
            EstimateState::AugmentedMekf(a) => augmented(a),
            EstimateState::AugmentedUkf(a) => augmented(&a.base),
            EstimateState::AugmentedSrukf(a) => augmented(&a.base),
        }
    }

    /// Overwrite the live state from the carrier format (same layout).
    pub fn set_from_carry(&mut self, c: &super::handoff::CarryState) {
        let set_plain = |b: &mut super::base::AttitudeEstimator| {
            b.quaternion = c.quaternion;
            b.rate = c.rate;
            b.covariance =
                std::array::from_fn(|i| std::array::from_fn(|j| c.covariance[6 * i + j]));
        };
        let set_augmented = |a: &mut super::augmented_attitude_mekf::AugmentedRuntimeState| {
            a.quaternion = c.quaternion;
            a.rate = c.rate;
            a.aug_state = c.aug_state.clone();
            a.covariance = c.covariance.clone();
        };
        match self {
            EstimateState::Mekf(b) | EstimateState::Triad(b) => set_plain(b),
            EstimateState::Quest(q) => set_plain(&mut q.base),
            EstimateState::Request(r) => set_plain(&mut r.base),
            EstimateState::Ukf(u) => set_plain(&mut u.base),
            EstimateState::BatchedUkf(u) => set_plain(&mut u.base),
            EstimateState::Srukf(u) => set_plain(&mut u.base),
            EstimateState::Ekf(e) => {
                e.quaternion = c.quaternion;
                e.rate = c.rate;
                e.covariance =
                    std::array::from_fn(|i| std::array::from_fn(|j| c.covariance[7 * i + j]));
            }
            EstimateState::AugmentedMekf(a) => set_augmented(a),
            EstimateState::AugmentedUkf(a) => set_augmented(&mut a.base),
            EstimateState::AugmentedSrukf(a) => set_augmented(&mut a.base),
        }
    }

    pub fn quaternion(&self) -> [f64; 4] {
        match self {
            EstimateState::Mekf(base) | EstimateState::Triad(base) => base.quaternion,
            EstimateState::Quest(q) => q.base.quaternion,
            EstimateState::Request(r) => r.base.quaternion,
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
            EstimateState::Request(r) => r.base.rate,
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
            EstimateState::Request(r) => seed_fixed_cov::<6>(&r.base.covariance, row),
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

impl EstimateState {
    /// Sum the live diagonal in state order, without copying the filter for a handoff.
    pub fn covariance_trace(&self) -> f64 {
        fn fixed<const N: usize>(cov: &[[f64; N]; N]) -> f64 {
            (0..N).map(|i| cov[i][i]).sum()
        }
        fn augmented(state: &super::augmented_attitude_mekf::AugmentedRuntimeState) -> f64 {
            let n = state.n_total;
            (0..n).map(|i| state.covariance[i * n + i]).sum()
        }
        match self {
            Self::Mekf(b) | Self::Triad(b) => fixed(&b.covariance),
            Self::Quest(q) => fixed(&q.base.covariance),
            Self::Request(r) => fixed(&r.base.covariance),
            Self::Ukf(u) => fixed(&u.base.covariance),
            Self::BatchedUkf(u) => fixed(&u.base.covariance),
            Self::Srukf(u) => fixed(&u.base.covariance),
            Self::Ekf(e) => fixed(&e.covariance),
            Self::AugmentedMekf(a) => augmented(a),
            Self::AugmentedUkf(a) => augmented(&a.base),
            Self::AugmentedSrukf(a) => augmented(&a.base),
        }
    }

    /// Width of the row this estimator's step writes.
    fn natural_width(&self) -> usize {
        match self {
            EstimateState::Ekf(_) => 109,
            _ => match self.aug_state_len() {
                Some(n_aug) if self.aug_meta().is_some() => {
                    let n = 6 + n_aug;
                    96 + n_aug + n * n
                }
                _ => 96,
            },
        }
    }
}

/// NEES of the attitude and rate block of an augmented estimate row,
/// ``e' P6^-1 e`` with ``e`` the rotation vector of ``q_true q_est^-1`` and
/// ``w_true - w_est``; NaN when ``P6`` is not positive definite. The row holds
/// the estimate in `[0:7]` and the 6x6 block in `[7:43]`.
fn augmented_nees(row: &[f64], truth: &[f64]) -> f64 {
    use math_native::{qconj, qmul, quat_to_rotvec};

    let q = [row[0], row[1], row[2], row[3]];
    let rotation = quat_to_rotvec(qmul(
        [truth[0], truth[1], truth[2], truth[3]],
        qconj(q),
    ));
    let error = [
        rotation[0],
        rotation[1],
        rotation[2],
        truth[4] - row[4],
        truth[5] - row[5],
        truth[6] - row[6],
    ];
    let p = std::array::from_fn(|i| std::array::from_fn(|j| row[7 + 6 * i + j]));
    super::innovation::attitude_nees(&p, &error)
}

/// Project the relative wheel momenta and their loss per second through
/// the active estimator's axes. With full inertia the body receives -delta h,
/// including the part delivered before a wheel reaches its momentum limit.
fn augmented_wheel_inputs(
    axes: &[[f64; 3]],
    momenta: &[f64],
    previous: &mut Vec<f64>,
    dt: f64,
) -> ([f64; 3], [f64; 3]) {
    let mut torque = [0.0; 3];
    let mut momentum = [0.0; 3];
    for (i, &axis) in axes.iter().enumerate() {
        // The prediction without a process model holds one momentum
        // throughout the span. Use the mean for a linear wheel ramp.
        let held = if dt > 0.0 && !previous.is_empty() {
            let rate = (previous[i] - momenta[i]) / dt;
            torque = super::add3(torque, super::scale3(axis, rate));
            0.5 * (previous[i] + momenta[i])
        } else {
            momenta[i]
        };
        momentum = super::add3(momentum, super::scale3(axis, held));
    }
    // Keep per-wheel values so an estimator switch projects both endpoints
    // through the new axes. The first sample only seeds the interval.
    previous.clear();
    previous.extend_from_slice(momenta);
    (torque, momentum)
}

/// In-loop orbit estimator: its configuration, run-time estimate and the
/// recorded rows (position, velocity, row-major covariance).
pub struct OrbitSampler {
    pub estimator: OrbitEstimator,
    pub estimate: OrbitEstimate,
    pub use_estimated: bool,
    previous_time: f64,
    scratch: Vec<f64>,
    measurements: Vec<OrbitMeasurement>,
    pub recorded: Vec<f64>,
}

impl OrbitSampler {
    fn new(estimator: OrbitEstimator, use_estimated: bool, specs: &[SensorSpec]) -> Self {
        let estimate = estimator.prepare();
        // Receiver order and assumed noise stay fixed. Readings and masks
        // come from the plant at each sample.
        let measurements = specs
            .iter()
            .filter(|s| s.kind == SENSOR_GNSS)
            .map(|s| {
                let noise: Mat6 = std::array::from_fn(|i| {
                    std::array::from_fn(|j| (0..6).map(|k| s.chol[i][k] * s.chol[j][k]).sum())
                });
                OrbitMeasurement { value: [f64::NAN; 6], noise }
            })
            .collect();
        Self {
            estimator,
            estimate,
            use_estimated,
            previous_time: 0.0,
            scratch: vec![f64::NAN; ORBIT_RECORD_WIDTH],
            measurements,
            recorded: Vec::new(),
        }
    }

    /// The orbit the attitude references and the goal use.
    pub fn reference(&self, truth_pos: [f64; 3], truth_vel: [f64; 3]) -> ([f64; 3], [f64; 3]) {
        if self.use_estimated && self.estimate.valid {
            (self.estimate.position, self.estimate.velocity)
        } else {
            (truth_pos, truth_vel)
        }
    }
}

/// Columns of a recorded estimate row, shared by every estimator a run may
/// switch to (as in the Python backend): `[q 0:4, w 4:7, 6x6 covariance
/// 7:43, diagnostics 43:78, attitude covariance 78:87, rate covariance
/// 87:96, augmented state 96:96+a_max, covariance]`. A run whose
/// estimators are all six-state keeps the covariance in 7:43; otherwise it
/// follows the augmented state with `p_max^2` columns, a smaller covariance
/// filling the first `n^2` (row-major) and leaving NaN after them.
#[derive(Clone, Debug, Default)]
pub struct RecordLayout {
    pub width: usize,
    pub cov_start: usize,
    pub cov_width: usize,
    /// The shared augmented layout, when an augmented filter is in the run.
    pub aug_meta: Option<super::augmented_attitude_mekf::AugmentedMeta>,
}

impl RecordLayout {
    pub fn for_estimates<'a>(
        states: impl Iterator<Item = &'a EstimateState>,
    ) -> Result<Self, String> {
        let mut any = false;
        let mut p_max = 6;
        let mut a_max = 0;
        let mut shared: Option<(super::augmented_attitude_mekf::AugmentedMeta, Vec<[isize; 2]>)> =
            None;
        for state in states {
            any = true;
            p_max = p_max.max(state.covariance_size());
            a_max = a_max.max(state.aug_state_len().unwrap_or(0));
            if let Some(layout) = state.to_carry().layout {
                if shared.as_ref().is_some_and(|s| *s != layout) {
                    return Err("augmented estimators switched at runtime must share one augmented layout (the same estimated blocks and sensor biases)".into());
                }
                shared = Some(layout);
            }
        }
        if !any {
            return Ok(Self::default());
        }
        let cov_start = if p_max == 6 { 7 } else { 96 + a_max };
        let cov_width = p_max * p_max;
        Ok(Self {
            width: 96 + a_max + if cov_start == 7 { 0 } else { cov_width },
            cov_start,
            cov_width,
            aug_meta: shared.map(|(meta, _)| meta),
        })
    }

    /// Copy an estimator's own row (`natural`) into this layout.
    fn canonical_row(&self, state: &EstimateState, natural: &[f64], out: &mut [f64]) {
        out.fill(f64::NAN);
        match state {
            EstimateState::Ekf(_) => {
                out[..7].copy_from_slice(&natural[..7]);
                out[self.cov_start..self.cov_start + 49].copy_from_slice(&natural[7..56]);
                out[43..96].copy_from_slice(&natural[56..109]);
            }
            _ => {
                out[..96].copy_from_slice(&natural[..96]);
                if let Some(n_aug) = state.aug_state_len().filter(|_| state.aug_meta().is_some()) {
                    let n = 6 + n_aug;
                    out[96..96 + n_aug].copy_from_slice(&natural[96..96 + n_aug]);
                    out[self.cov_start..self.cov_start + n * n]
                        .copy_from_slice(&natural[96 + n_aug..96 + n_aug + n * n]);
                } else if self.cov_start != 7 {
                    out[self.cov_start..self.cov_start + 36].copy_from_slice(&natural[7..43]);
                }
                if self.cov_start != 7 {
                    out[7..43].fill(f64::NAN);
                }
            }
        }
    }
}

/// Environment of the filters' process model at one tick, in the
/// layout documented in `process_model.rs`.
pub(super) fn estimator_environment(
    r: &Runtime,
    magnetic: Option<&magnetic_native::NativeMagneticField>,
    (pos, vel): ([f64; 3], [f64; 3]),
    jd: f64,
    flags: u32,
) -> Result<[f64; ENVIRONMENT_SIZE], String> {
    let mut env = [0.0; ENVIRONMENT_SIZE];
    env[0..3].copy_from_slice(&pos);
    env[3..6].copy_from_slice(&vel);
    if flags & DRAG != 0 {
        let relative = super::sub3(vel, atmosphere_native::native_corotation(pos));
        env[3..6].copy_from_slice(&relative);
        env[12] = match r.atmosphere {
            atmosphere_native::NativeAtmosphere::Nrlmsise => {
                atmosphere_native::native_density_indexed(pos, jd, &r.space_weather)?
            }
            _ => r.atmosphere.density(pos, jd)?,
        };
    }
    if flags & SRP != 0 {
        let eph = r
            .ephemeris
            .as_ref()
            .ok_or_else(|| "the srp disturbance torque requires an ephemeris".to_owned())?;
        let tdb = magnetic_native::native_tdb_jd(jd).map_err(|e| e.to_string())?;
        let sun = super::scale3(eph.position_km(0, tdb).map_err(|e| e.to_string())?, 1000.0);
        env[9..12].copy_from_slice(&sun);
        env[13] =
            ephemeris_native::native_eclipse(pos, sun, r.radius, ephemeris_native::SUN_RADIUS_M).0;
    }
    env[6..9].copy_from_slice(&[f64::NAN; 3]);
    if !r.mtq_axes.is_empty() || flags & RESIDUAL_DIPOLE != 0 {
        if let Some(magnetic) = magnetic {
            let field = magnetic
                .field_inertial_tesla(pos, jd)
                .map_err(|e| e.to_string())?;
            env[6..9].copy_from_slice(&field);
        }
    }
    Ok(env)
}

fn thruster_torque(r: &Runtime, hardware: Option<&ModelSatellite>, enabled: &[bool]) -> [f64; 3] {
    let (axes, arms, thrust) = match hardware {
        Some(model) => {
            let d = &model.disturbances;
            (&d.thruster_axes, &d.thruster_arms, &d.thruster_thrust)
        }
        None => (&r.thruster_axes, &r.thruster_arms, &r.thruster_thrust),
    };
    let mut torque = [0.0; 3];
    for (i, &magnitude) in thrust.iter().enumerate() {
        if enabled[i] && magnitude > 0.0 {
            let force = super::scale3(axes[i], magnitude);
            torque = super::add3(torque, super::cross3(arms[i], force));
        }
    }
    torque
}

fn held_commands((wheels, dipoles): (&[f64], &[f64])) -> Vec<f64> {
    let mut commands = Vec::with_capacity(wheels.len() + dipoles.len());
    commands.extend_from_slice(wheels);
    commands.extend_from_slice(dipoles);
    commands
}

/// End state and inputs held up to a mask change since the previous sample.
struct CommandInterval {
    time: f64,
    state: Vec<f64>,
    enabled: Vec<bool>,
    commands: Vec<f64>,
    cutoff: bool,
}

impl CommandInterval {
    fn applies_to(&self, model: &ProcessModel) -> bool {
        self.cutoff || model.flags & THRUSTER != 0
    }
}

/// A paused estimate has its own epoch. Retain one set of held inputs,
/// however long navigation is unavailable.
struct PredictionGap {
    start: f64,
    commands: Vec<f64>,
    thrusters: Vec<bool>,
    wheel_momenta: Vec<f64>,
    history_lost: bool,
}

/// Advance the process model to this tick: commands held since the last
/// control update, the selected wheel telemetry and the environment.
fn process_inputs(
    model: &mut ProcessModel,
    hardware: Option<&ModelSatellite>,
    r: &Runtime,
    magnetic: Option<&magnetic_native::NativeMagneticField>,
    y: &[f64],
    jd: f64,
    interval: Option<CommandInterval>,
    requests: (&[f64], &[f64]),
    navigation: Option<&OrbitSampler>,
    wheel_speed: Option<&[f64]>,
) -> Result<ProcessInputs, String> {
    let pos = super::vec3(&y[POSITION..]);
    let vel = super::vec3(&y[VELOCITY..]);
    let orbit = navigation.map_or((pos, vel), |nav| nav.reference(pos, vel));
    let mut env = estimator_environment(r, magnetic, orbit, jd, model.flags)?;
    if model.flags & THRUSTER != 0 {
        let enabled = interval
            .as_ref()
            .map_or(&r.thruster_enabled, |i| &i.enabled);
        env[14..17].copy_from_slice(&thruster_torque(r, hardware, enabled));
    }
    let commands = if let Some(interval) = interval {
        interval.commands
    } else {
        held_commands(requests)
    };
    let momentum = match wheel_speed {
        Some(speed) => speed
            .iter()
            .zip(&model.wheel_inertias)
            .map(|(omega, inertia)| omega * inertia)
            .collect(),
        None => y[BASE_SIZE..BASE_SIZE + r.wheel_commands.len()].to_vec(),
    };
    Ok(model.advance(env, commands, momentum))
}

#[derive(Clone, Copy)]
pub(super) struct OnboardInputs {
    pub ideal_attitude: bool,
    pub ideal_rate: bool,
    pub ideal_orbit: bool,
    pub strict: bool,
    pub member: usize,
}

pub struct SimulationSampler {
    pub(super) ignore_thruster_force: bool,
    pub(super) onboard: Option<OnboardInputs>,
    pub(super) onboard_mode: i64,
    pub(super) wheel_speeds: Option<WheelSpeedSampler>,
    pub specs: Vec<SensorSpec>,
    pub counts: [usize; SENSOR_KIND_COUNT],
    /// Measurement models of the live estimator: its own model satellite's
    /// sensors, or the plant's. The enable flags always follow the plant.
    pub estimator_config: super::attitude_mekf::SensorConfig,
    pub(super) saturation: super::process_model::SaturationSettings,
    /// The plant's sensors as an estimator without a model sees them.
    plant_config: super::attitude_mekf::SensorConfig,
    /// The model satellite of the live estimator (`None`: the plant). Each
    /// estimator owns its model; see [`SimulationSampler::set_estimator_model`].
    pub estimator_model: Option<ModelSatellite>,
    /// What the controllers assume, when it differs from the plant.
    pub controller_model: Option<ModelSatellite>,
    pub estimate: Option<EstimateState>,
    /// Dynamics model of the live filter, set with the estimator by
    /// [`SimulationSampler::switch_estimator`]; `None` keeps constant-rate
    /// prediction.
    pub process: Option<ProcessModel>,
    pub(super) estimator_failure: EstimatorFailure,
    pub(super) health: Health,
    pub(super) gyro_valid: bool,
    srukf_factor: Vec<f64>,
    command_intervals: Vec<CommandInterval>,
    prediction_gap: Option<PredictionGap>,
    attitude_started: bool, // Run-wide, including across mode switches.
    pub is_ekf: bool,
    /// Recorded estimate columns, for every estimator the run may switch to.
    pub layout: RecordLayout,
    pub epoch_jd: f64,
    pub seed: u64,
    pub nees: bool,
    pub previous_time: f64,
    previous_wheel_momenta: Vec<f64>,
    bias_time: Option<f64>,
    pub sun_needed: bool,
    /// Owned here only when the plant has no magnetic torque model to reuse.
    pub(super) sampling_magnetic: Option<magnetic_native::NativeMagneticField>,
    /// Star-tracker gates by sensor index; missing or `None` = no gate.
    pub star_gates: Vec<Option<StarGate>>,
    pub recorded_clean: [Vec<f64>; SENSOR_KIND_COUNT],
    pub recorded_reading: [Vec<f64>; SENSOR_KIND_COUNT],
    pub recorded_estimates: Vec<f64>,
    /// Consecutive ticks on which each fine Sun or Earth sensor, in sensor
    /// order, gave no reading although the estimate, after that tick's
    /// update, expected one. The estimate itself is not changed.
    pub recorded_expected_missing: Vec<f64>,
    /// Running count of skipped updates, one column per sensor.
    pub recorded_skipped: Vec<f64>,
    pub expected_width: usize,
    /// Attitude and rate held through modes without an estimator, so the
    /// next estimator warm-starts from them.
    held_quaternion_and_rate: Option<([f64; 4], Option<[f64; 3]>)>,
    pub recorded_rows: usize,
    batched_workspace: Option<Box<super::attitude_batched_ukf::BatchedWorkspace>>,
    scratch_clean: [Vec<f64>; SENSOR_KIND_COUNT],
    scratch_reading: [Vec<f64>; SENSOR_KIND_COUNT],
    scratch_estimate: Vec<f64>,
    scratch_readings_flat: Vec<f64>,
    sensor_chol3: Vec<[[f64; 3]; 3]>,
    expected_missing: Vec<f64>,
    pub orbit: Option<OrbitSampler>,
    /// Called at the first reading a filter could not use in the run, with
    /// the sensor index and the time. Python sets it to raise a warning.
    pub report_first_skip: Option<FirstSkipHook>,
}

/// See [`SimulationSampler::report_first_skip`].
pub type FirstSkipHook = Box<dyn Fn(usize, f64) -> Result<(), String> + Send + Sync>;

impl SimulationSampler {
    /// A sampler without a process model (constant-rate prediction). The
    /// simulation loops build theirs with [`SimulationSampler::with_process`];
    /// the native tests use this one.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn new(
        specs: Vec<SensorSpec>,
        counts: [usize; SENSOR_KIND_COUNT],
        estimate: Option<EstimateState>,
        epoch_jd: f64,
        seed: u64,
        nees: bool,
    ) -> Self {
        Self::with_process(specs, counts, estimate, None, epoch_jd, seed, nees)
    }

    /// [`SimulationSampler::new`] with the estimator's own dynamics process model.
    pub fn with_process(
        specs: Vec<SensorSpec>,
        counts: [usize; SENSOR_KIND_COUNT],
        estimate: Option<EstimateState>,
        process: Option<ProcessModel>,
        epoch_jd: f64,
        seed: u64,
        nees: bool,
    ) -> Self {
        let is_ekf = matches!(estimate, Some(EstimateState::Ekf(_)));
        let mut estimator_config = estimator_config(&specs);
        let plant_config = estimator_config.clone();
        estimator_config.skipped = vec![Cell::new(0.0); specs.len()];
        let total_width: usize = specs.iter().map(|s| SENSOR_WIDTH[s.kind]).sum();
        let sun_needed = counts[SENSOR_AUTONOMOUS_STAR_TRACKER]
            + counts[SENSOR_COARSE_SUN_SENSOR]
            + counts[SENSOR_FINE_SUN_SENSOR]
            > 0;
        let scratch_clean = std::array::from_fn(|k| vec![f64::NAN; counts[k]]);
        let scratch_reading = std::array::from_fn(|k| vec![f64::NAN; counts[k]]);
        let layout = RecordLayout::for_estimates(estimate.iter())
            .expect("one estimator has one augmented layout");
        let mut scratch_estimate = match &estimate {
            Some(est) => vec![f64::NAN; est.natural_width()],
            None => Vec::new(),
        };
        if let Some(est) = &estimate {
            est.seed_estimate_row(&mut scratch_estimate);
        }
        let scratch_readings_flat = vec![f64::NAN; total_width];
        let expected_width = if estimate.is_some() {
            specs
                .iter()
                .filter(|s| s.kind == SENSOR_FINE_SUN_SENSOR || s.kind == SENSOR_FINE_EARTH_SENSOR)
                .count()
        } else {
            0
        };
        // Vector and star-tracker kernels take the leading 3x3 block by value.
        let sensor_chol3 = specs
            .iter()
            .map(|s| std::array::from_fn(|i| std::array::from_fn(|j| s.chol[i][j])))
            .collect();
        Self {
            specs,
            ignore_thruster_force: false,
            sensor_chol3,
            counts,
            estimator_config,
            saturation: super::process_model::SaturationSettings::default(),
            plant_config,
            estimator_model: None,
            controller_model: None,
            onboard: None,
            onboard_mode: -1,
            wheel_speeds: None,
            gyro_valid: false,
            health: if estimate
                .as_ref()
                .is_some_and(EstimateState::is_determination)
            {
                Health::Acquiring
            } else {
                Health::Valid
            },
            estimator_failure: EstimatorFailure::Raise,
            estimate,
            process,
            batched_workspace: None,
            srukf_factor: Vec::new(),
            command_intervals: Vec::new(),
            prediction_gap: None,
            attitude_started: false,
            is_ekf,
            layout,
            epoch_jd,
            seed,
            nees,
            previous_time: 0.0,
            previous_wheel_momenta: Vec::new(),
            bias_time: None,
            sun_needed,
            sampling_magnetic: None,
            star_gates: Vec::new(),
            recorded_clean: std::array::from_fn(|_| Vec::new()),
            recorded_reading: std::array::from_fn(|_| Vec::new()),
            recorded_estimates: Vec::new(),
            recorded_expected_missing: Vec::new(),
            recorded_skipped: Vec::new(),
            expected_width,
            held_quaternion_and_rate: None,
            recorded_rows: 0,
            scratch_clean,
            scratch_reading,
            scratch_estimate,
            scratch_readings_flat,
            expected_missing: vec![0.0; expected_width],
            orbit: None,
            report_first_skip: None,
        }
    }

    /// Attach an orbit estimator; it runs on the GNSS readings at every
    /// sample and, with `use_estimated`, feeds the attitude references.
    pub fn set_orbit_estimator(&mut self, estimator: OrbitEstimator, use_estimated: bool) -> Result<(), String> {
        if self.counts[SENSOR_GNSS] == 0 {
            return Err("an orbit estimator requires at least one GNSS sensor".to_owned());
        }
        // Orbit estimation uses the shared onboard model independently of
        // attitude-filter overrides and mode changes.
        let specs = self
            .controller_model
            .as_ref()
            .map_or(&self.specs, |model| &model.specs);
        let use_estimated = self.onboard.map_or(use_estimated, |p| !p.ideal_orbit);
        self.orbit = Some(OrbitSampler::new(estimator, use_estimated, specs));
        Ok(())
    }

    /// The controller and OBC use the same mechanical model. Before the
    /// first encoder sample wheel conditions are unavailable.
    pub(super) fn controller_momenta<'a>(&'a self, y: &'a [f64]) -> &'a [f64] {
        match &self.wheel_speeds {
            Some(encoders) => &encoders.controller_momentum,
            None => y.get(13..).unwrap_or_default(),
        }
    }

    /// Substitute onboard wheel and orbit inputs in a scratch state only.
    pub fn goal_state_into(&self, y: &[f64], out: &mut Vec<f64>) {
        y.clone_into(out);
        if let Some(encoders) = &self.wheel_speeds {
            if encoders.controller_momentum.iter().all(|h| h.is_finite()) {
                out[13..].copy_from_slice(&encoders.controller_momentum);
            } else {
                // No aggregate FDIR or wheel comparison on a partial reading.
                out[13..].fill(f64::NAN);
            }
        }
        if self.missing_orbit() {
            out[POSITION..BASE_SIZE].fill(f64::NAN);
        } else if let Some(orbit) = self.orbit.as_ref() {
            let (r, v) = orbit.reference(super::vec3(&y[POSITION..]), super::vec3(&y[VELOCITY..]));
            out[POSITION..VELOCITY].copy_from_slice(&r);
            out[VELOCITY..BASE_SIZE].copy_from_slice(&v);
        }
    }

    /// Whether an orbit estimate currently replaces the true orbit.
    pub fn uses_estimated_orbit(&self) -> bool {
        self.orbit
            .as_ref()
            .is_some_and(|o| o.use_estimated && o.estimate.valid)
    }

    pub(super) fn missing_orbit(&self) -> bool {
        self.onboard.is_some_and(|p| !p.ideal_orbit) && !self.uses_estimated_orbit()
    }

    fn filter_needs_orbit(&self, magnetic_prediction: bool) -> bool {
        self.estimate.is_some()
            && (magnetic_prediction
                || self.process.as_ref().is_some_and(|model| {
                    model.flags & !THRUSTER != 0 || !model.mtq_axes.is_empty()
                })
                || self.specs.iter().any(|s| {
                    s.enabled
                        && matches!(
                            SENSOR_NAMES[s.kind],
                            "magnetometer"
                                | "coarse_sun_sensor"
                                | "fine_sun_sensor"
                                | "fine_earth_sensor"
                        )
                }))
    }

    fn update_orbit(&mut self, time: f64, jd: f64) -> Result<(), String> {
        let Some(orbit) = self.orbit.as_mut() else {
            return Ok(());
        };
        let gnss = self.specs.iter().filter(|s| s.kind == SENSOR_GNSS);
        for (sensor, measurement) in gnss.zip(&mut orbit.measurements) {
            if sensor.enabled {
                measurement.value.copy_from_slice(
                    &self.scratch_reading[6][sensor.offset..sensor.offset + 6],
                );
            } else {
                measurement.value.fill(f64::NAN);
            }
        }
        let dt = if orbit.estimate.predicted { time - orbit.previous_time } else { 0.0 };
        orbit_update(
            orbit.estimator.kind,
            &mut orbit.estimate,
            &orbit.estimator.process_noise,
            orbit.estimator.gravity_degree,
            orbit.estimator.ecef_axes(),
            dt,
            &orbit.measurements,
            jd,
        )
        .map_err(str::to_owned)?;
        orbit.previous_time = time;
        orbit.scratch.fill(f64::NAN);
        if orbit.estimate.valid {
            orbit.scratch[..3].copy_from_slice(&orbit.estimate.position);
            orbit.scratch[3..6].copy_from_slice(&orbit.estimate.velocity);
            for i in 0..6 {
                orbit.scratch[6 + 6 * i..12 + 6 * i].copy_from_slice(&orbit.estimate.covariance[i]);
            }
        }
        Ok(())
    }

    fn magnetic_model<'a>(
        &'a self,
        r: &'a Runtime,
    ) -> Option<&'a magnetic_native::NativeMagneticField> {
        r.magnetic.as_ref().or(self.sampling_magnetic.as_ref())
    }

    pub(super) fn end_command_interval(
        &mut self,
        time: f64,
        y: &[f64],
        r: &Runtime,
        cutoff: bool,
        requests: Option<(&[f64], &[f64])>,
    ) {
        // The selected filter replays these commands with its own model.
        // A future navigation fix cannot supply this boundary's orbit.
        let mut state = Vec::new();
        self.goal_state_into(y, &mut state);
        self.command_intervals.push(CommandInterval {
            cutoff,
            time,
            state,
            enabled: r.thruster_enabled.clone(),
            commands: held_commands(requests.unwrap_or((&r.wheel_commands, &r.dipole_commands))),
        });
    }

    /// Keep the prior at its last prediction epoch during an inhibited tick.
    /// A later GNSS fix cannot recover the orbit at an earlier command change.
    fn prediction_inhibited(
        &mut self,
        time: f64,
        r: &Runtime,
        requests: (&[f64], &[f64]),
        magnetic_prediction: bool,
    ) -> bool {
        if self.health == Health::Blocked || self.estimate.is_none() {
            return false;
        }
        let missing_orbit = self.missing_orbit();
        let missing = missing_orbit && self.filter_needs_orbit(magnetic_prediction);
        let model = self.process.as_ref();
        let boundary = model.and_then(|model| {
            self.command_intervals
                .iter()
                .find(|span| span.applies_to(model))
        });
        let interior = boundary.is_some_and(|span| !super::time_reached(span.time, time));
        let missing_boundary = interior
            && self.onboard.is_some_and(|p| !p.ideal_orbit)
            && model.is_some_and(|m| m.flags & !THRUSTER != 0 || !m.mtq_axes.is_empty())
            && boundary.is_some_and(|span| !span.state[POSITION].is_finite());
        if !missing && !missing_boundary && self.prediction_gap.is_none() {
            return false;
        }
        if time <= self.previous_time {
            return missing;
        }
        // Use commands held up to this tick, including a coincident cutoff.
        let gap = self.prediction_gap.get_or_insert_with(|| PredictionGap {
            start: self.previous_time,
            commands: boundary
                .map_or_else(|| held_commands(requests), |span| span.commands.clone()),
            thrusters: boundary
                .map_or(&r.thruster_enabled, |span| &span.enabled)
                .clone(),
            wheel_momenta: self.previous_wheel_momenta.clone(),
            history_lost: false,
        });
        if let Some(model) = model {
            let changed = match boundary {
                Some(span) => span.commands != gap.commands,
                None => requests.0.iter().chain(requests.1).ne(&gap.commands),
            };
            let mask = boundary.map_or(&r.thruster_enabled, |span| &span.enabled);
            gap.history_lost |= missing_boundary
                || (missing && interior)
                || changed
                || (model.flags & THRUSTER != 0 && gap.thrusters != *mask);
        }
        let determination = self
            .estimate
            .as_ref()
            .is_some_and(EstimateState::is_determination);
        if gap.history_lost
            && !determination
            && !self.attitude_started
            && !self.health.failed()
            && self.onboard.is_some()
            && !missing_orbit
        {
            // First fix after changing commands. Correct the untouched prior at
            // dt=0 rather than replaying earlier inputs with today's orbit.
            self.command_intervals.clear();
            self.prediction_gap = None;
            self.previous_time = time;
            return false;
        }
        // A determination can acquire a fresh solution. REQUEST starts
        // each mode with empty memory.
        missing || (gap.history_lost && !determination)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn sample(
        &mut self,
        y: &[f64],
        time: f64,
        tick: u64,
        r: &Runtime,
    ) -> Result<(), String> {
        self.sample_with_requests(y, time, tick, r, None)
    }

    /// Physical parameter estimators use the measured wheel impulse.
    /// Other filters use wheel requests, including those the plant clips.
    pub(super) fn sample_with_requests(
        &mut self,
        y: &[f64],
        time: f64,
        tick: u64,
        r: &Runtime,
        requests: Option<(&[f64], &[f64])>,
    ) -> Result<(), String> {
        let requests = requests.unwrap_or((&r.wheel_commands, &r.dipole_commands));
        if let Some(encoders) = &mut self.wheel_speeds {
            let inertia = self
                .controller_model
                .as_ref()
                .map_or(&r.wheel_inertias, |model| &model.wheel_inertias);
            encoders.sample(&y[13..], inertia, self.seed, tick)?;
        }
        for k in 0..SENSOR_KIND_COUNT {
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
        let q = [
            y[QUATERNION],
            y[QUATERNION + 1],
            y[QUATERNION + 2],
            y[QUATERNION + 3],
        ];
        let w = super::vec3(&y[RATES..]);
        let pos = super::vec3(&y[POSITION..]);
        let vel = super::vec3(&y[VELOCITY..]);
        let earth = pos.map(|x| -x);
        let mut sun = [0.0; 3];
        let mut sun_dir = [0.0; 3];
        let sunlit = |position, sun_position| {
            ephemeris_native::native_eclipse(position, sun_position, r.radius, ephemeris_native::SUN_RADIUS_M).0 > 0.0
        };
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
            visible = sunlit(pos, sp);
        }
        let moon = gate_moon(&self.star_gates, r, jd, pos)?;
        let augmented = self.estimate.as_ref().and_then(|e| e.aug_meta()).copied();
        // A process model evaluates its own field during prediction. Only
        // the standalone torque path needs it here without a magnetometer.
        let need_aug_mag = self.process.is_none() && augmented.is_some_and(|m| {
            m.estimate_residual_dipole || requests.1.iter().any(|&cmd| cmd != 0.0)
        });
        let field = if self.counts[SENSOR_MAGNETOMETER] > 0 {
            self.magnetic_model(r)
                .ok_or_else(|| "magnetometer requires a magnetic model".to_owned())?
                .field_inertial_tesla(pos, jd)
                .map_err(|e| e.to_string())?
        } else if need_aug_mag {
            if let Some(mag) = self.magnetic_model(r) {
                mag.field_inertial_tesla(pos, jd)
                    .map_err(|e| e.to_string())?
            } else {
                [f64::NAN; 3]
            }
        } else if augmented.is_some() {
            [f64::NAN; 3]
        } else {
            [0.0; 3]
        };
        let specific = if self.counts[SENSOR_ACCELEROMETER] > 0 {
            let mut d = vec![0.; y.len()];
            super::derivative_with_force_policy(y, jd, r, &mut d, y, self.ignore_thruster_force)?;
            let g = gravity_native::native_acceleration(pos, r.mu, r.radius, &r.zonals)
                .map_err(|e| e.to_string())?;
            super::sub3(
                super::vec3(&d[VELOCITY..]),
                super::add3(g, super::third_body_acceleration(pos, jd, r)?),
            )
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
            if kind == SENSOR_COARSE_SUN_SENSOR && !visible {
                continue;
            }
            if (kind == SENSOR_FINE_SUN_SENSOR || kind == SENSOR_FINE_EARTH_SENSOR)
                && !k::fine_direction_available(
                    if kind == SENSOR_FINE_SUN_SENSOR {
                        sun
                    } else {
                        earth
                    },
                    q,
                    ori,
                    mis,
                    s.fov,
                    true,
                    kind == SENSOR_FINE_EARTH_SENSOR || visible,
                )
            {
                continue;
            }
            if kind == SENSOR_AUTONOMOUS_STAR_TRACKER && !s.tracker_available(earth, sun, q) {
                continue;
            }
            if let Some(Some(gate)) = self.star_gates.get(index) {
                if !gate.open(q, ori, mis, pos, moon) {
                    continue;
                }
            }
            let mut draw = [0.0; 6];
            philox_native::philox::standard_normals_into(self.seed, tick, index as u32, &mut draw);
            let l = self.sensor_chol3[index];
            // Scale-factor error acts on the unsaturated ideal value h, so
            // the reading is (1 + f) h + b.
            let bias = scaled_bias(s, w, q, field, specific, sun_dir, sun, earth, pos, vel);
            let b = [bias[0], bias[1], bias[2]];
            for noisy in [false, true] {
                let z = k::MeasurementNoise::when(noisy, [draw[0], draw[1], draw[2]]);
                let dest = if noisy {
                    &mut self.scratch_reading[kind]
                } else {
                    &mut self.scratch_clean[kind]
                };
                match kind {
                    SENSOR_GYROSCOPE => {
                        let v = k::rate_measurement(
                            w, ori, mis, b, l, s.saturation, noisy, z,
                        );
                        dest[s.offset..s.offset + 3].copy_from_slice(&v);
                    }
                    SENSOR_MAGNETOMETER | SENSOR_ACCELEROMETER => {
                        let v = k::vector_measurement(
                            if kind == SENSOR_MAGNETOMETER {
                                field
                            } else {
                                specific
                            },
                            q,
                            ori,
                            mis,
                            b,
                            l,
                            s.saturation,
                            noisy,
                            z,
                        );
                        dest[s.offset..s.offset + 3].copy_from_slice(&v);
                    }
                    SENSOR_AUTONOMOUS_STAR_TRACKER => {
                        let v = k::star_tracker_measurement(q, ori, mis, l, z);
                        dest[s.offset..s.offset + 4].copy_from_slice(&v);
                    }
                    SENSOR_COARSE_SUN_SENSOR => {
                        let v = k::scalar_sun_measurement_with_earthshine_in_cone(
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
                            k::MeasurementNoise::when(noisy, draw[0]),
                            earthshine(s, q, sun, pos),
                            s.fov[0],
                        );
                        dest[s.offset] = v;
                    }
                    SENSOR_FINE_SUN_SENSOR | SENSOR_FINE_EARTH_SENSOR => {
                        let v = k::fine_direction_measurement(
                            if kind == SENSOR_FINE_SUN_SENSOR {
                                sun
                            } else {
                                earth
                            },
                            q,
                            ori,
                            mis,
                            [bias[0], bias[1]],
                            [[s.chol[0][0], s.chol[0][1]], [s.chol[1][0], s.chol[1][1]]],
                            noisy,
                            k::MeasurementNoise::when(noisy, [draw[0], draw[1]]),
                        );
                        dest[s.offset..s.offset + 2].copy_from_slice(&v);
                    }
                    SENSOR_GNSS => {
                        for i in 0..6 {
                            let base = if i < 3 { pos[i] } else { vel[i - 3] };
                            dest[s.offset + i] = if noisy {
                                base + bias[i] + (0..6).map(|j| s.chol[i][j] * draw[j]).sum::<f64>()
                            } else {
                                base
                            };
                        }
                    }
                    _ => return Err("unknown sensor kind".to_owned()),
                }
            }
        }

        self.update_orbit(time, jd)?;
        let inhibit = self.prediction_inhibited(time, r, requests, need_aug_mag);
        if inhibit {
            let waiting = self.orbit.is_some() && self.missing_orbit() && !self.attitude_started;
            if let Some(policy) = self.onboard.filter(|p| p.strict && !waiting) {
                return Err(format!(
                    "satellite sat_{:03}, t={time} s, ADCS mode {}: attitude estimator needs orbit",
                    policy.member, self.onboard_mode
                ));
            }
        }
        // The attitude references follow the orbit estimate when one exists
        // and is selected; the sensor readings above always use the truth.
        let (field, sun, earth) = if self.missing_orbit() {
            visible = false;
            ([f64::NAN; 3], [f64::NAN; 3], [f64::NAN; 3])
        } else if self.uses_estimated_orbit() {
            let orbit = self.orbit.as_ref().expect("orbit estimate in use");
            let ref_pos = orbit.estimate.position;
            let ref_sun = if self.sun_needed {
                let eph = r.ephemeris.as_ref().ok_or_else(|| {
                    "Sun and star tracker sensors require an ephemeris".to_owned()
                })?;
                let tdb = magnetic_native::native_tdb_jd(jd).map_err(|e| e.to_string())?;
                let sp = super::scale3(eph.position_km(0, tdb).map_err(|e| e.to_string())?, 1000.0);
                // The sensor used true illumination. Missing-reading updates and
                // counters use the illumination predicted by the selected orbit.
                visible = sunlit(ref_pos, sp);
                super::sub3(sp, ref_pos)
            } else {
                sun
            };
            let ref_field = if field.iter().all(|v| v.is_finite()) && field != [0.0; 3] {
                match self.magnetic_model(r) {
                    Some(mag) => mag.field_inertial_tesla(ref_pos, jd).map_err(|e| e.to_string())?,
                    None => field,
                }
            } else {
                field
            };
            (ref_field, ref_sun, ref_pos.map(|x| -x))
        } else {
            (field, sun, earth)
        };
        self.scratch_readings_flat.fill(f64::NAN);
        for (i, s) in self.specs.iter().enumerate() {
            self.estimator_config.reference[i] = match s.kind {
                SENSOR_MAGNETOMETER => field,
                SENSOR_COARSE_SUN_SENSOR | SENSOR_FINE_SUN_SENSOR => sun,
                SENSOR_FINE_EARTH_SENSOR => earth,
                _ => [0.0; 3],
            };
            let off = self.estimator_config.offsets[i];
            let w_len = SENSOR_WIDTH[s.kind];
            self.scratch_readings_flat[off..off + w_len]
                .copy_from_slice(&self.scratch_reading[s.kind][s.offset..s.offset + w_len]);
        }

        let determination = self
            .estimate
            .as_ref()
            .is_some_and(EstimateState::is_determination);
        if determination {
            self.gyro_valid = super::attitude_determination::determination_rate(
                &self.scratch_readings_flat,
                &self.estimator_config,
            )
            .is_some();
        }
        // Continue sampling during recovery, but never update a corrupted
        // filter. A mode switch or reset installs a fresh prior.
        if inhibit {
            self.gyro_valid = false;
            if !self.health.failed() {
                self.health = Health::Acquiring;
            }
        } else if self.health != Health::Blocked {
            let skipped_before = self.first_skipped().is_some();
            self.attitude_started |= self.estimate.is_some();
            let update = self.update_attitude(y, time, r, requests, jd, field, sun, earth, visible);
            if let Some(est) = self.estimate.as_ref() {
                self.health =
                    self.health
                        .after_step(est, update, self.estimator_failure, time, tick)?;
            } else {
                update?;
            }
            if !skipped_before {
                // Once per run; the counts hold the rest.
                if let (Some(sensor), Some(report)) =
                    (self.first_skipped(), self.report_first_skip.as_ref())
                {
                    report(sensor, time)?;
                }
            }
        }
        if determination && !self.gyro_valid {
            self.scratch_estimate[4..7].fill(f64::NAN);
        }
        self.command_intervals.clear();
        if self.health == Health::Valid || self.health == Health::Blocked {
            self.prediction_gap = None;
        } else if !inhibit && matches!(self.estimate, Some(EstimateState::Request(_))) {
            // REQUEST advanced its memory even if it is still acquiring.
            if let Some(gap) = &mut self.prediction_gap {
                gap.start = time;
            }
        }
        if inhibit || self.health == Health::Blocked {
            self.previous_time = time;
            self.scratch_estimate.fill(f64::NAN);
            // Missing references block the attitude solve, not the independent gyro.
            if inhibit && self.health == Health::Acquiring {
                let base = match self.estimate.as_mut() {
                    Some(EstimateState::Quest(est)) => Some(&mut est.base),
                    Some(EstimateState::Triad(base)) => Some(base),
                    Some(EstimateState::Request(est)) => Some(&mut est.base),
                    _ => None,
                };
                if let Some(base) = base {
                    if let Some(rate) = super::attitude_determination::determination_rate(
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                    ) {
                        base.rate = rate;
                        self.scratch_estimate[4..7].copy_from_slice(&rate);
                        self.gyro_valid = true;
                    }
                }
            }
            // A restarted filter must see just the next wheel impulse,
            // including when the failed update stopped between samples.
            if self.wheel_speeds.is_none()
                && self.layout.aug_meta.is_some()
                && !r.wheel_axes.is_empty()
            {
                let momenta = y
                    .get(BASE_SIZE..BASE_SIZE + r.wheel_axes.len())
                    .ok_or("missing wheel momenta in estimator state")?;
                self.previous_wheel_momenta.clear();
                self.previous_wheel_momenta.extend_from_slice(momenta);
            }
        }
        if self.health == Health::Valid && self.estimate.is_some() && self.expected_width > 0 {
            self.update_expected_missing(sun, earth, visible);
        } else {
            self.expected_missing.fill(0.0);
        }
        Ok(())
    }

    fn update_attitude(
        &mut self,
        y: &[f64],
        time: f64,
        r: &Runtime,
        requests: (&[f64], &[f64]),
        jd: f64,
        field: [f64; 3],
        sun: [f64; 3],
        earth: [f64; 3],
        visible: bool,
    ) -> Result<(), String> {
        let augmented = self.estimate.as_ref().and_then(|e| e.aug_meta()).copied();
        debug_assert!(augmented.is_none() || self.layout.aug_meta.is_some());
        // A mode without an estimator still advances the clock, so the next
        // estimator predicts over one sensor interval, as in Python.
        let mut start = self
            .prediction_gap
            .as_ref()
            .map_or(self.previous_time, |gap| gap.start);
        self.previous_time = time;
        if let Some(gap) = &self.prediction_gap {
            self.previous_wheel_momenta.clone_from(&gap.wheel_momenta);
        }
        // Keep wheel samples across mode switches. A physical parameter
        // filter consumes the impulse span by span in predict_interval.
        let uses_impulse = self.process.is_some()
            && augmented.is_some_and(|m| m.n_bias < m.n_aug);
        // An encoder reading is a speed, not a delivered impulse. Physical
        // parameter filters need a separate noise model for differencing it.
        if self.wheel_speeds.is_some() && uses_impulse {
            return Err("wheel speed measurements cannot supply an augmented wheel impulse".into());
        }
        let (mut applied_torque, wheel_momentum) = if !uses_impulse
            && self.wheel_speeds.is_none()
            && self.layout.aug_meta.is_some()
            && !r.wheel_axes.is_empty()
        {
            let axes = self
                .estimator_model
                .as_ref()
                .map_or(&r.wheel_axes, |m| &m.wheel_axes);
            let momenta = y
                .get(BASE_SIZE..BASE_SIZE + axes.len())
                .ok_or("missing wheel momenta in estimator state")?;
            augmented_wheel_inputs(
                axes,
                momenta,
                &mut self.previous_wheel_momenta,
                time - start,
            )
        } else {
            ([0.0; 3], [0.0; 3])
        };
        // Replay after mode selection, so intermediate OBC monitors saw
        // the last sampled estimate and the selected filter owns the prior.
        let inputs = match (self.process.as_mut(), self.estimate.as_mut()) {
            (Some(model), Some(est)) => {
                let magnetic = r.magnetic.as_ref().or(self.sampling_magnetic.as_ref());
                let hardware = self.estimator_model.as_ref();
                let mut last = None;
                if !self.command_intervals.is_empty() {
                    for mut interval in self.command_intervals.drain(..) {
                        if !interval.applies_to(model) {
                            continue;
                        }
                        let end = interval.time;
                        if super::time_reached(end, time) {
                            // A coincident change ends the normal measurement step.
                            last = Some(interval);
                            break;
                        }
                        let state = std::mem::take(&mut interval.state);
                        let end_jd = self.epoch_jd + end / 86400.0;
                        let inputs = process_inputs(
                            model,
                            hardware,
                            r,
                            magnetic,
                            &state,
                            end_jd,
                            Some(interval),
                            requests,
                            None,
                            self.wheel_speeds
                                .as_ref()
                                .map(|s| s.previous_speed.as_slice()),
                        )?;
                        // The boundary holds the previous reading, not a new
                        // sample. Carry the predicted momentum on instead.
                        let carried = self.wheel_speeds.is_some().then(|| inputs.clone());
                        let rate = est.rate();
                        est.predict_interval(
                            end - start,
                            model,
                            inputs,
                            &state,
                            &mut self.previous_wheel_momenta,
                            &mut self.srukf_factor,
                        )?;
                        if let Some(inputs) = carried {
                            let change = super::sub3(est.rate(), rate);
                            model.carry_momentum(&inputs, end - start, change);
                        }
                        start = end;
                    }
                }
                let inputs = process_inputs(
                    model,
                    hardware,
                    r,
                    magnetic,
                    y,
                    jd,
                    last,
                    requests,
                    self.orbit.as_ref(),
                    self.wheel_speeds.as_ref().map(|s| s.speed.as_slice()),
                )?;
                if est.aug_meta().is_some() {
                    // Consume the final span before the single measurement
                    // update. The update sees dt = 0, preventing a second prediction.
                    est.predict_interval(
                        time - start, model, inputs, y, &mut self.previous_wheel_momenta,
                        &mut self.srukf_factor,
                    )?;
                    start = time;
                    None
                } else {
                    Some(inputs)
                }
            }
            _ => None,
        };
        let dt = time - start;
        let process = self.process.as_ref().zip(inputs.as_ref());
        if let Some(est) = self.estimate.as_mut() {
            if self.process.is_none()
                && est.aug_meta().is_some()
                && !requests.1.is_empty()
                && field.iter().all(|x| x.is_finite())
            {
                let axes = self
                    .estimator_model
                    .as_ref()
                    .map_or(&r.mtq_axes, |m| &m.mtq_axes);
                let mut dipole = [0.0; 3];
                for (&axis, &cmd) in axes.iter().zip(requests.1) {
                    dipole = super::add3(dipole, super::scale3(axis, cmd));
                }
                let body_field = k::rotate(est.quaternion(), field);
                applied_torque = super::add3(applied_torque, super::cross3(dipole, body_field));
            }
            match est {
                EstimateState::Mekf(mekf) => {
                    let values = super::attitude_mekf::step_diagnostics_process(
                        mekf,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        y,
                        self.nees,
                        process,
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                }
                EstimateState::Ekf(ekf) => {
                    let values = super::attitude_ekf::step_diagnostics_process(
                        ekf,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        y,
                        self.nees,
                        process,
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                }
                EstimateState::Ukf(ukf) => {
                    let values = super::attitude_sequential_ukf::step_diagnostics_process(
                        ukf,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        y,
                        self.nees,
                        visible,
                        process,
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                }
                EstimateState::BatchedUkf(batched_ukf) => {
                    let values = super::attitude_batched_ukf::step_diagnostics_with_workspace(
                        batched_ukf,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        y,
                        self.nees,
                        process,
                        self.batched_workspace.get_or_insert_with(Default::default),
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                }
                EstimateState::Srukf(srukf) => {
                    let values = super::attitude_sequential_srukf::step_diagnostics_process(
                        srukf,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        y,
                        self.nees,
                        visible,
                        process,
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
                EstimateState::Request(est) => {
                    // One weight per sensor, validated in switch_estimator;
                    // none means 1.0 for every sensor.
                    let det_weights: &[f64] = est.weights.as_deref().unwrap_or(&[]);
                    super::attitude_determination::step_request(
                        &mut est.base.quaternion,
                        &mut est.base.rate,
                        &mut est.base.covariance,
                        &mut est.memory,
                        est.rho,
                        dt,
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
                    if self.nees {
                        self.scratch_estimate[56] = augmented_nees(&values, y);
                    }
                }
                EstimateState::AugmentedUkf(aug) => {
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
                    if self.nees {
                        self.scratch_estimate[56] = augmented_nees(&values, y);
                    }
                }
                EstimateState::AugmentedSrukf(aug) => {
                    let values = super::augmented_attitude_srukf::step_with_factor(
                        aug,
                        dt,
                        &self.scratch_readings_flat,
                        &self.estimator_config,
                        applied_torque,
                        wheel_momentum,
                        field,
                        Some(&mut self.srukf_factor),
                    )
                    .map_err(str::to_owned)?;
                    self.scratch_estimate.copy_from_slice(&values);
                    if self.nees {
                        self.scratch_estimate[56] = augmented_nees(&values, y);
                    }
                }
            }
        }
        Ok(())
    }

    fn update_expected_missing(&mut self, sun: [f64; 3], earth: [f64; 3], visible: bool) {
        // The step above leaves the updated quaternion and its 3x3
        // rotation-error covariance in the estimate row.
        let e = &self.scratch_estimate;
        let q_est = [e[0], e[1], e[2], e[3]];
        let start = if self.is_ekf { 91 } else { 78 };
        let covariance: k::Mat3 =
            std::array::from_fn(|a| std::array::from_fn(|b| e[start + a * 3 + b]));
        let mut column = 0;
        for (i, s) in self.specs.iter().enumerate() {
            if s.kind != SENSOR_FINE_SUN_SENSOR && s.kind != SENSOR_FINE_EARTH_SENSOR {
                continue;
            }
            // The estimate expects a reading through the estimator's
            // own model of the sensor.
            let expected = k::fine_direction_expected(
                if s.kind == SENSOR_FINE_SUN_SENSOR {
                    sun
                } else {
                    earth
                },
                q_est,
                self.estimator_config.orientation[i],
                self.estimator_config.misalignment[i],
                self.estimator_config.fov[i],
                covariance,
                EXPECTED_READING_MARGIN_SIGMA,
                s.enabled,
                s.kind == SENSOR_FINE_EARTH_SENSOR || visible,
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

    /// Check that `model` lists the plant's sensors and the actuators of `r`.
    pub fn check_model(&self, model: &ModelSatellite, r: &Runtime) -> Result<(), String> {
        let same_sensors = model.specs.len() == self.specs.len()
            && model
                .specs
                .iter()
                .zip(self.specs.iter())
                .all(|(m, s)| m.kind == s.kind);
        if !same_sensors {
            return Err("model satellite must list the same sensors as the satellite".to_owned());
        }
        if model.wheel_axes.len() != r.wheel_commands.len()
            || model.wheel_inertias.len() != r.wheel_commands.len()
            || model.wheel_max_torque.len() != r.wheel_commands.len()
            || model.wheel_max_momentum.len() != r.wheel_commands.len()
            || model.mtq_axes.len() != r.dipole_commands.len()
            || model.mtq_max_dipole.len() != r.dipole_commands.len()
        {
            return Err("model satellite must list the same actuators as the satellite".to_owned());
        }
        Ok(())
    }

    /// The sensor models `model` describes (the plant's for `None`), with
    /// the plant sensors' current enable flags.
    pub fn sensor_config_of(
        &self,
        model: Option<&ModelSatellite>,
    ) -> super::attitude_mekf::SensorConfig {
        let mut config = match model {
            Some(m) => estimator_config(&m.specs),
            None => self.plant_config.clone(),
        };
        for (flag, plant) in config.enabled.iter_mut().zip(self.specs.iter()) {
            *flag = plant.enabled;
        }
        config
    }

    pub(super) fn set_saturation(&mut self, settings: super::process_model::SaturationSettings) {
        self.saturation = settings;
        set_saturation(&mut self.estimator_config, settings);
    }

    /// Give the live estimator its own sensor models and actuator axes.
    /// The plant sensors keep sampling the truth. `None` is the plant.
    /// Call it with the estimator's model whenever the estimator changes.
    pub fn set_estimator_model(&mut self, model: Option<ModelSatellite>) {
        let mut config = self.sensor_config_of(model.as_ref());
        // The counts belong to the physical sensors, not to the estimator.
        config.skipped = std::mem::take(&mut self.estimator_config.skipped);
        self.estimator_config = config;
        self.estimator_model = model;
    }

    /// One model satellite for the controllers and the live estimator: the
    /// single-estimator case. The model must list the plant's devices. The
    /// simulation loops set the two models on their own; the native tests
    /// use this one.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn with_model(mut self, model: ModelSatellite, r: &Runtime) -> Result<Self, String> {
        self.check_model(&model, r)?;
        self.controller_model = Some(model.clone());
        self.set_estimator_model(Some(model));
        Ok(self)
    }

    pub fn set_sensor_enabled(&mut self, index: usize, enabled: bool) {
        if index < self.specs.len() {
            self.specs[index].enabled = enabled;
        }
        if index < self.estimator_config.enabled.len() {
            self.estimator_config.enabled[index] = enabled;
        }
    }

    fn first_skipped(&self) -> Option<usize> {
        self.estimator_config
            .skipped
            .iter()
            .position(|count| count.get() > 0.0)
    }

    pub fn readings_flat(&self) -> &[f64] {
        &self.scratch_readings_flat
    }

    /// Check that ``next`` can run in this simulation: an ``AttitudeQUEST``
    /// with weights has one per sensor.
    pub fn validate_estimator(&self, next: &EstimateState) -> Result<(), String> {
        let (name, weights) = match next {
            EstimateState::Quest(est) => ("AttitudeQUEST", est.weights.as_ref()),
            EstimateState::Request(est) => ("AttitudeREQUEST", est.weights.as_ref()),
            _ => ("", None),
        };
        if let Some(w) = weights {
            if w.len() != self.specs.len() {
                return Err(format!(
                    "{} weights in a simulation need one weight per ADCS sensor ({}), got {}",
                    name,
                    self.specs.len(),
                    w.len()
                ));
            }
        }
        Ok(())
    }

    /// Size the recorded estimate columns for every estimator the run may
    /// switch to (the current one included). Call before the first record.
    pub fn reserve_estimators(&mut self, others: &[EstimateState]) -> Result<(), String> {
        self.layout = RecordLayout::for_estimates(self.estimate.iter().chain(others.iter()))?;
        self.expected_width = if self.layout.width > 0 {
            self.specs
                .iter()
                .filter(|s| s.kind == SENSOR_FINE_SUN_SENSOR || s.kind == SENSOR_FINE_EARTH_SENSOR)
                .count()
        } else {
            0
        };
        self.expected_missing = vec![0.0; self.expected_width];
        Ok(())
    }

    /// Make `next` the live estimator (`None` for a mode without one, which
    /// holds the attitude and rate). With `reset`, or when no estimator ran
    /// before, it starts from its prior. Otherwise the live estimate is
    /// carried into the prior through named blocks
    /// (`handoff::carry_estimate`); a block whose covariance is not finite
    /// keeps the prior covariance, and so does the rate block when leaving
    /// QUEST or TRIAD, which know no rate covariance. After a mode without
    /// an estimator, and into QUEST, TRIAD or REQUEST, only the attitude and
    /// rate carry; REQUEST counts as QUEST on leaving it, and its memory
    /// starts empty (the slots hold empty memories). `process` is the new
    /// estimator's dynamics model (`None` predicts at constant rate).
    pub fn switch_estimator(
        &mut self,
        next: Option<EstimateState>,
        process: Option<ProcessModel>,
        reset: bool,
    ) -> Result<(), String> {
        // Each estimator brings its own process model; a fresh clone of the
        // slot's model remembers no inputs.
        self.srukf_factor.clear(); // A reset or handoff supplies a new prior.
        self.process = process;
        let carry_rate = self.gyro_valid
            || !self
                .estimate
                .as_ref()
                .is_some_and(EstimateState::is_determination);
        self.gyro_valid = false;
        let Some(mut next_est) = next else {
            if self.prediction_gap.take().is_some() || self.health.failed() {
                self.held_quaternion_and_rate = None;
            } else if let Some(ref prev) = self.estimate {
                let c = prev.to_carry();
                self.held_quaternion_and_rate = Some((c.quaternion, carry_rate.then_some(c.rate)));
            }
            self.estimate = None;
            self.health = self.health.switched(false);
            self.is_ekf = false;
            return Ok(());
        };
        self.validate_estimator(&next_est)?;
        if reset || self.health.failed() {
            self.prediction_gap = None;
        }
        // Acquiring determinations still carry their held mean. Only an
        // actual loss or a corrupted state invalidates the handoff.
        if !reset && !self.health.failed() {
            let to_determination = next_est.is_determination();
            match self.estimate.as_ref() {
                Some(prev) if !to_determination => {
                    let mut source = prev.to_carry();
                    if matches!(
                        prev,
                        EstimateState::Quest(_)
                            | EstimateState::Triad(_)
                            | EstimateState::Request(_)
                    ) {
                        for i in 3..6 {
                            for j in 0..6 {
                                source.covariance[6 * i + j] = f64::NAN;
                                source.covariance[6 * j + i] = f64::NAN;
                            }
                        }
                    }
                    let mut target = next_est.to_carry();
                    if !carry_rate {
                        source.rate = target.rate;
                    }
                    super::handoff::carry_estimate(&source, &mut target)?;
                    next_est.set_from_carry(&target);
                }
                prev => {
                    let held = match prev {
                        Some(p) => {
                            let c = p.to_carry();
                            Some((c.quaternion, carry_rate.then_some(c.rate)))
                        }
                        None => self.held_quaternion_and_rate,
                    };
                    if let Some((q, w)) = held {
                        let mut target = next_est.to_carry();
                        target.set_held_mean(q, w.unwrap_or(target.rate))?;
                        next_est.set_from_carry(&target);
                    }
                }
            }
        }
        self.is_ekf = matches!(next_est, EstimateState::Ekf(_));
        self.scratch_estimate = vec![f64::NAN; next_est.natural_width()];
        self.health = self.health.switched(next_est.is_determination());
        self.estimate = Some(next_est);
        Ok(())
    }

    pub fn has_estimator(&self) -> bool {
        self.estimate.is_some()
    }

    pub fn estimate_slice(&self) -> &[f64] {
        &self.scratch_estimate
    }

    /// Trace of the live covariance; NaN with no estimator or before its
    /// first sample.
    pub fn covariance_trace(&self) -> f64 {
        let Some(ref est) = self.estimate else {
            return f64::NAN;
        };
        if self.health != Health::Valid
            || self.scratch_estimate.is_empty()
            || !self.scratch_estimate[0].is_finite()
        {
            return f64::NAN;
        }
        est.covariance_trace()
    }

    pub fn record(&mut self, sampled_this_step: bool) {
        self.recorded_rows += 1;
        if let Some(orbit) = self.orbit.as_mut() {
            if sampled_this_step {
                orbit.recorded.extend_from_slice(&orbit.scratch);
            } else {
                orbit.recorded.resize(orbit.recorded.len() + ORBIT_RECORD_WIDTH, f64::NAN);
            }
        }
        let width = self.layout.width;
        if sampled_this_step {
            for k in 0..SENSOR_KIND_COUNT {
                self.recorded_clean[k].extend_from_slice(&self.scratch_clean[k]);
                self.recorded_reading[k].extend_from_slice(&self.scratch_reading[k]);
            }
            if width > 0 {
                let start = self.recorded_estimates.len();
                self.recorded_estimates.resize(start + width, f64::NAN);
                // No estimator in this mode: the row stays NaN.
                if let Some(est) = self.estimate.as_ref() {
                    self.layout.canonical_row(
                        est,
                        &self.scratch_estimate,
                        &mut self.recorded_estimates[start..],
                    );
                    self.recorded_expected_missing
                        .extend_from_slice(&self.expected_missing);
                } else {
                    self.recorded_expected_missing.resize(
                        self.recorded_expected_missing.len() + self.expected_width,
                        f64::NAN,
                    );
                }
                if self.estimate.is_some() && self.health != Health::Blocked {
                    self.recorded_skipped
                        .extend(self.estimator_config.skipped.iter().map(Cell::get));
                } else {
                    self.record_no_skip_counts();
                }
            }
        } else {
            for k in 0..SENSOR_KIND_COUNT {
                self.recorded_clean[k]
                    .resize(self.recorded_clean[k].len() + self.counts[k], f64::NAN);
                self.recorded_reading[k]
                    .resize(self.recorded_reading[k].len() + self.counts[k], f64::NAN);
            }
            if width > 0 {
                self.recorded_estimates
                    .resize(self.recorded_estimates.len() + width, f64::NAN);
                self.recorded_expected_missing.resize(
                    self.recorded_expected_missing.len() + self.expected_width,
                    f64::NAN,
                );
                self.record_no_skip_counts();
            }
        }
    }

    fn record_no_skip_counts(&mut self) {
        self.recorded_skipped
            .resize(self.recorded_skipped.len() + self.specs.len(), f64::NAN);
    }
}
