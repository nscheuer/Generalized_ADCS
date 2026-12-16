//! Hand an attitude estimate from one estimator to another.
//!
//! `AttitudeEstimate` holds a quaternion (scalar-first Hamilton, inertial to
//! body) and an ordered list of named blocks with their means and one joint
//! covariance, including cross terms. The attitude block is the left
//! (body-frame) rotation-vector error of the multiplicative EKF (Markley
//! 2003): `q_true = Exp(dtheta) ⊗ q_hat`, `Exp(v) = [cos(|v|/2), sin(|v|/2) v/|v|]`.
//! `AttitudeEKF` converts its 7x7 quaternion covariance at the mean with
//! `J(q) = 2[-q_v, q0 I + [q_v]x]` (export) and
//! `G(q) = 1/2[-q_v^T; q0 I - [q_v]x]` (import), `J G = I`.
//!
//! Import rules: blocks in both are copied with their cross terms; blocks
//! only the target has keep the target's mean and covariance with zero
//! cross-covariance to the copied blocks; blocks only the estimate has are
//! dropped.

use super::attitude_batched_ukf::AttitudeBatchedUKF;
use super::attitude_ekf::{AttitudeEKF, Mat7};
use super::attitude_mekf::AttitudeMEKF;
use super::attitude_sequential_srukf::AttitudeSequentialSRUKF;
use super::attitude_sequential_ukf::AttitudeSequentialUKF;
use super::augmented_attitude_mekf::{
    AugmentedAttitudeMEKF, AugmentedMeta, AugmentedRuntimeState, PsdSpec,
};
use super::augmented_attitude_srukf::{AugmentedAttitudeSRUKF, AugmentedSrukfRuntimeState};
use super::augmented_attitude_ukf::{AugmentedAttitudeUKF, AugmentedUkfRuntimeState};
use super::base::{is_psd, min_eigenvalue, AttitudeEstimator, Mat6};

/// Block kinds. Codes 6 and above are reserved for future blocks (wheel
/// momentum, orbit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    Attitude = 0,
    Rate = 1,
    SensorBias = 2,
    Inertia = 3,
    ResidualDipole = 4,
    ExternalTorque = 5,
}

impl BlockKind {
    fn fixed_size(self) -> Option<usize> {
        match self {
            BlockKind::SensorBias => None,
            BlockKind::Inertia => Some(6),
            _ => Some(3),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EstimateBlock {
    pub kind: BlockKind,
    /// Position of the sensor in the ADCS sensor list for `SensorBias`, else -1.
    pub id: i64,
    pub size: usize,
}

impl EstimateBlock {
    /// "attitude", "rate", "sensor_bias:<i>", "inertia", "residual_dipole",
    /// "external_torque".
    pub fn name(&self) -> String {
        match self.kind {
            BlockKind::Attitude => "attitude".to_owned(),
            BlockKind::Rate => "rate".to_owned(),
            BlockKind::SensorBias => format!("sensor_bias:{}", self.id),
            BlockKind::Inertia => "inertia".to_owned(),
            BlockKind::ResidualDipole => "residual_dipole".to_owned(),
            BlockKind::ExternalTorque => "external_torque".to_owned(),
        }
    }

    pub fn from_name(name: &str, size: usize) -> Result<Self, String> {
        let (kind, id) = if let Some(index) = name.strip_prefix("sensor_bias:") {
            if index.is_empty() || !index.chars().all(|c| c.is_ascii_digit()) {
                return Err(format!("invalid sensor bias block name '{name}'"));
            }
            let id = index
                .parse::<i64>()
                .map_err(|_| format!("invalid sensor bias block name '{name}'"))?;
            (BlockKind::SensorBias, id)
        } else {
            let kind = match name {
                "attitude" => BlockKind::Attitude,
                "rate" => BlockKind::Rate,
                "inertia" => BlockKind::Inertia,
                "residual_dipole" => BlockKind::ResidualDipole,
                "external_torque" => BlockKind::ExternalTorque,
                _ => return Err(format!("unknown estimate block '{name}'")),
            };
            (kind, -1)
        };
        let block = Self { kind, id, size };
        block.check_size()?;
        Ok(block)
    }

    fn check_size(&self) -> Result<(), String> {
        let expected = self.kind.fixed_size();
        if self.size == 0 || expected.is_some_and(|n| n != self.size) {
            return Err(format!(
                "block '{}' has size {}, expected {}",
                self.name(),
                self.size,
                expected.map_or("a positive size".to_owned(), |n| n.to_string())
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AttitudeEstimate {
    pub quaternion: [f64; 4],
    pub blocks: Vec<EstimateBlock>,
    pub mean: Vec<f64>,
    /// Row-major `n x n`.
    pub covariance: Vec<f64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EstimateHandoffReport {
    pub copied: Vec<String>,
    pub kept: Vec<String>,
    pub dropped: Vec<String>,
}

impl AttitudeEstimate {
    /// Validated estimate with a normalized quaternion.
    pub fn new(
        quaternion: [f64; 4],
        blocks: Vec<EstimateBlock>,
        mean: Vec<f64>,
        covariance: Vec<f64>,
    ) -> Result<Self, String> {
        let mut estimate = Self {
            quaternion,
            blocks,
            mean,
            covariance,
        };
        estimate.validate()?;
        let norm = estimate
            .quaternion
            .iter()
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        estimate.quaternion = estimate.quaternion.map(|x| x / norm);
        Ok(estimate)
    }

    /// Errors unless the blocks are unique with their kind's size, attitude
    /// and rate are present, the attitude mean is zero, and the covariance is
    /// finite, symmetric (`||P - P^T||_F <= 1e-8 ||P||_F`) and positive
    /// semidefinite.
    pub fn validate(&self) -> Result<(), String> {
        let qnorm = self.quaternion.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !self.quaternion.iter().all(|x| x.is_finite()) || qnorm == 0.0 {
            return Err("quaternion must be a finite nonzero Hamilton 4-vector".to_owned());
        }
        let mut names: Vec<String> = Vec::new();
        for block in &self.blocks {
            block.check_size()?;
            if block.kind == BlockKind::SensorBias && block.id < 0 {
                return Err("sensor bias blocks need a sensor index".to_owned());
            }
            let name = block.name();
            if names.contains(&name) {
                return Err("block names must be unique".to_owned());
            }
            names.push(name);
        }
        let attitude = self.find(BlockKind::Attitude, -1);
        if attitude.is_none() || self.find(BlockKind::Rate, -1).is_none() {
            return Err("an estimate needs an attitude and a rate block".to_owned());
        }
        let n = self.dimension();
        if self.mean.len() != n || !self.mean.iter().all(|x| x.is_finite()) {
            return Err(format!("mean must be a finite {n}-vector"));
        }
        // Relative symmetry, ||P - P^T||_F <= 1e-8 ||P||_F, as in the C++ and
        // Python backends.
        let asymmetry = || {
            (0..n)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .map(|(i, j)| (self.cov(i, j) - self.cov(j, i)).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let scale = || self.covariance.iter().map(|x| x * x).sum::<f64>().sqrt();
        if self.covariance.len() != n * n
            || !self.covariance.iter().all(|x| x.is_finite())
            || asymmetry() > 1e-8 * scale()
        {
            return Err(format!(
                "covariance must be a finite symmetric {n}x{n} matrix"
            ));
        }
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|i| (0..n).map(|j| self.cov(i, j)).collect())
            .collect();
        if n > 0 && min_eigenvalue(rows) < -1e-12 {
            return Err("covariance must be positive semidefinite".to_owned());
        }
        let start = self.offset(attitude.unwrap_or(0));
        if self.mean[start..start + 3].iter().any(|x| *x != 0.0) {
            return Err(
                "attitude block mean must be zero; the quaternion carries the attitude".to_owned(),
            );
        }
        Ok(())
    }

    pub fn dimension(&self) -> usize {
        self.blocks.iter().map(|b| b.size).sum()
    }

    pub fn offset(&self, block: usize) -> usize {
        self.blocks[..block].iter().map(|b| b.size).sum()
    }

    pub fn names(&self) -> Vec<String> {
        self.blocks.iter().map(EstimateBlock::name).collect()
    }

    /// Block index, or `None` when absent.
    pub fn find(&self, kind: BlockKind, id: i64) -> Option<usize> {
        self.blocks
            .iter()
            .position(|b| b.kind == kind && b.id == id)
    }

    pub fn cov(&self, i: usize, j: usize) -> f64 {
        self.covariance[i * self.dimension() + j]
    }
}

/// Runtime-state export and in-place import, used by the native loops.
pub trait EstimateHandoff {
    fn export_estimate(&self) -> AttitudeEstimate;
    fn import_estimate(
        &mut self,
        estimate: &AttitudeEstimate,
    ) -> Result<EstimateHandoffReport, String>;
}

struct LayoutBlock {
    block: EstimateBlock,
    offset: usize,
}

fn plain_layout() -> Vec<LayoutBlock> {
    vec![
        LayoutBlock {
            block: EstimateBlock {
                kind: BlockKind::Attitude,
                id: -1,
                size: 3,
            },
            offset: 0,
        },
        LayoutBlock {
            block: EstimateBlock {
                kind: BlockKind::Rate,
                id: -1,
                size: 3,
            },
            offset: 3,
        },
    ]
}

fn augmented_layout(meta: &AugmentedMeta, sensor_bias_map: &[[isize; 2]]) -> Vec<LayoutBlock> {
    let mut out = plain_layout();
    for (i, row) in sensor_bias_map.iter().enumerate() {
        if row[0] >= 0 {
            out.push(LayoutBlock {
                block: EstimateBlock {
                    kind: BlockKind::SensorBias,
                    id: i as i64,
                    size: row[1] as usize,
                },
                offset: 6 + row[0] as usize,
            });
        }
    }
    let mut push = |flag: bool, kind: BlockKind, size: usize, index: usize| {
        if flag {
            out.push(LayoutBlock {
                block: EstimateBlock { kind, id: -1, size },
                offset: 6 + index,
            });
        }
    };
    push(
        meta.estimate_inertia,
        BlockKind::Inertia,
        6,
        meta.idx_inertia,
    );
    push(
        meta.estimate_residual_dipole,
        BlockKind::ResidualDipole,
        3,
        meta.idx_dipole,
    );
    push(
        meta.estimate_external_torque,
        BlockKind::ExternalTorque,
        3,
        meta.idx_torque,
    );
    out
}

fn export_tangent(
    q: [f64; 4],
    mean: &[f64],
    cov: &[f64],
    layout: &[LayoutBlock],
) -> AttitudeEstimate {
    let n = mean.len();
    let index: Vec<usize> = layout
        .iter()
        .flat_map(|b| (0..b.block.size).map(move |k| b.offset + k))
        .collect();
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    AttitudeEstimate {
        quaternion: q.map(|x| x / norm),
        blocks: layout.iter().map(|b| b.block).collect(),
        mean: index.iter().map(|&i| mean[i]).collect(),
        covariance: index
            .iter()
            .flat_map(|&i| index.iter().map(move |&j| cov[i * n + j]))
            .collect(),
    }
}

/// Replace `mean` and `cov` (row-major, n x n) by the imported values.
fn import_tangent(
    mean: &mut Vec<f64>,
    cov: &mut Vec<f64>,
    layout: &[LayoutBlock],
    estimate: &AttitudeEstimate,
) -> Result<EstimateHandoffReport, String> {
    estimate.validate()?;
    let n = mean.len();
    let mut source: Vec<Option<usize>> = vec![None; n];
    let mut used = vec![false; estimate.blocks.len()];
    let mut report = EstimateHandoffReport::default();
    for b in layout {
        match estimate.find(b.block.kind, b.block.id) {
            None => report.kept.push(b.block.name()),
            Some(j) => {
                if estimate.blocks[j].size != b.block.size {
                    return Err(format!(
                        "estimate block size differs from the target block size: {}",
                        b.block.name()
                    ));
                }
                let start = estimate.offset(j);
                for k in 0..b.block.size {
                    source[b.offset + k] = Some(start + k);
                }
                used[j] = true;
                report.copied.push(b.block.name());
            }
        }
    }
    report.dropped = estimate
        .blocks
        .iter()
        .zip(&used)
        .filter(|(_, u)| !**u)
        .map(|(b, _)| b.name())
        .collect();
    let mut new_mean = vec![0.0; n];
    let mut new_cov = vec![0.0; n * n];
    for i in 0..n {
        new_mean[i] = source[i].map_or(mean[i], |s| estimate.mean[s]);
        for j in 0..n {
            new_cov[i * n + j] = match (source[i], source[j]) {
                (Some(a), Some(b)) => estimate.cov(a, b),
                (None, None) => cov[i * n + j],
                _ => 0.0,
            };
        }
    }
    *mean = new_mean;
    *cov = new_cov;
    Ok(report)
}

fn skew(v: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
}

/// [attitude error, rate] from [quaternion, rate] at q: J(q) = 2[-qv, q0 I + [qv]x].
fn error_jacobian(q: [f64; 4]) -> [[f64; 7]; 6] {
    let mut j = [[0.0; 7]; 6];
    let s = skew([q[1], q[2], q[3]]);
    for r in 0..3 {
        j[r][0] = -2.0 * q[r + 1];
        for c in 0..3 {
            j[r][c + 1] = 2.0 * (if r == c { q[0] } else { 0.0 } + s[r][c]);
        }
        j[r + 3][r + 4] = 1.0;
    }
    j
}

/// [quaternion, rate] from [attitude error, rate] at q: G(q) = 1/2[-qv^T; q0 I - [qv]x].
fn lift_jacobian(q: [f64; 4]) -> [[f64; 6]; 7] {
    let mut g = [[0.0; 6]; 7];
    let s = skew([q[1], q[2], q[3]]);
    for c in 0..3 {
        g[0][c] = -0.5 * q[c + 1];
        for r in 0..3 {
            g[r + 1][c] = 0.5 * (if r == c { q[0] } else { 0.0 } - s[r][c]);
        }
        g[c + 4][c + 3] = 1.0;
    }
    g
}

/// a p a^T, symmetrized, for row-major p (k x k) and a (m x k).
fn sandwich<const M: usize, const K: usize>(a: &[[f64; K]; M], p: &[f64]) -> Vec<f64> {
    let mut ap = [[0.0; K]; M];
    for i in 0..M {
        for j in 0..K {
            ap[i][j] = (0..K).map(|k| a[i][k] * p[k * K + j]).sum();
        }
    }
    let mut out = vec![0.0; M * M];
    for i in 0..M {
        for j in 0..M {
            out[i * M + j] = (0..K).map(|k| ap[i][k] * a[j][k]).sum();
        }
    }
    for i in 0..M {
        for j in i + 1..M {
            let s = 0.5 * (out[i * M + j] + out[j * M + i]);
            out[i * M + j] = s;
            out[j * M + i] = s;
        }
    }
    out
}

fn plain_mean(w: [f64; 3]) -> Vec<f64> {
    vec![0.0, 0.0, 0.0, w[0], w[1], w[2]]
}

fn flat6(p: &Mat6) -> Vec<f64> {
    p.iter().flatten().copied().collect()
}

// Plain imports update the estimator in place. Apply the constructor's
// correlation-scaled check to the final covariance before changing any state.
fn checked_plain_covariance<const N: usize>(cov: &[f64]) -> Result<[[f64; N]; N], String> {
    let matrix = std::array::from_fn(|i| std::array::from_fn(|j| cov[i * N + j]));
    if !is_psd(&matrix) {
        return Err("covariance must be finite, symmetric and positive semidefinite".to_owned());
    }
    Ok(matrix)
}

impl EstimateHandoff for AttitudeEstimator {
    fn export_estimate(&self) -> AttitudeEstimate {
        export_tangent(
            self.quaternion,
            &plain_mean(self.rate),
            &flat6(&self.covariance),
            &plain_layout(),
        )
    }

    fn import_estimate(
        &mut self,
        estimate: &AttitudeEstimate,
    ) -> Result<EstimateHandoffReport, String> {
        let mut mean = plain_mean(self.rate);
        let mut cov = flat6(&self.covariance);
        let report = import_tangent(&mut mean, &mut cov, &plain_layout(), estimate)?;
        let covariance = checked_plain_covariance(&cov)?;
        self.quaternion = estimate.quaternion.map(|x| x / norm(estimate.quaternion));
        self.rate = [mean[3], mean[4], mean[5]];
        self.covariance = covariance;
        Ok(report)
    }
}

fn norm(q: [f64; 4]) -> f64 {
    q.iter().map(|x| x * x).sum::<f64>().sqrt()
}

impl EstimateHandoff for AttitudeEKF {
    fn export_estimate(&self) -> AttitudeEstimate {
        let p: Vec<f64> = self.covariance.iter().flatten().copied().collect();
        let cov = sandwich(&error_jacobian(self.quaternion), &p);
        export_tangent(
            self.quaternion,
            &plain_mean(self.rate),
            &cov,
            &plain_layout(),
        )
    }

    fn import_estimate(
        &mut self,
        estimate: &AttitudeEstimate,
    ) -> Result<EstimateHandoffReport, String> {
        let p: Vec<f64> = self.covariance.iter().flatten().copied().collect();
        let mut cov = sandwich(&error_jacobian(self.quaternion), &p);
        let mut mean = plain_mean(self.rate);
        let report = import_tangent(&mut mean, &mut cov, &plain_layout(), estimate)?;
        let quaternion = estimate.quaternion.map(|x| x / norm(estimate.quaternion));
        let lifted = sandwich(&lift_jacobian(quaternion), &cov);
        let p7: Mat7 = checked_plain_covariance(&lifted)?;
        self.quaternion = quaternion;
        self.rate = [mean[3], mean[4], mean[5]];
        self.covariance = p7;
        Ok(report)
    }
}

macro_rules! plain_handoff {
    ($t:ty) => {
        impl EstimateHandoff for $t {
            fn export_estimate(&self) -> AttitudeEstimate {
                self.base.export_estimate()
            }
            fn import_estimate(
                &mut self,
                estimate: &AttitudeEstimate,
            ) -> Result<EstimateHandoffReport, String> {
                self.base.import_estimate(estimate)
            }
        }
    };
}
plain_handoff!(AttitudeMEKF);
plain_handoff!(AttitudeSequentialUKF);
plain_handoff!(AttitudeBatchedUKF);
plain_handoff!(AttitudeSequentialSRUKF);
plain_handoff!(AugmentedUkfRuntimeState);
plain_handoff!(AugmentedSrukfRuntimeState);

fn augmented_mean(state: &AugmentedRuntimeState) -> Vec<f64> {
    let mut mean = plain_mean(state.rate);
    mean.extend_from_slice(&state.aug_state);
    mean
}

impl EstimateHandoff for AugmentedRuntimeState {
    fn export_estimate(&self) -> AttitudeEstimate {
        export_tangent(
            self.quaternion,
            &augmented_mean(self),
            &self.covariance,
            &augmented_layout(&self.aug_meta, &self.sensor_bias_map),
        )
    }

    fn import_estimate(
        &mut self,
        estimate: &AttitudeEstimate,
    ) -> Result<EstimateHandoffReport, String> {
        let n = 6 + self.aug_state.len();
        if self.n_total != n || self.covariance.len() != n * n {
            return Err("covariance size does not match the filter state".to_owned());
        }
        let mut mean = augmented_mean(self);
        let mut cov = self.covariance.clone();
        let layout = augmented_layout(&self.aug_meta, &self.sensor_bias_map);
        let report = import_tangent(&mut mean, &mut cov, &layout, estimate)?;
        self.quaternion = estimate.quaternion.map(|x| x / norm(estimate.quaternion));
        self.rate = [mean[3], mean[4], mean[5]];
        self.aug_state = mean[6..].to_vec();
        self.covariance = cov;
        Ok(report)
    }
}

/// Object-level handoff for augmented filter configurations. `sensors` is a
/// slice of `(sensor_class_name, estimate_bias)` in ADCS sensor order and
/// names the sensor bias blocks.
pub trait AugmentedEstimateHandoff: Sized {
    fn export_estimate(&self, sensors: &[(&str, bool)]) -> Result<AttitudeEstimate, String>;
    /// A new filter with the same settings started from `estimate`.
    fn import_estimate(
        &self,
        estimate: &AttitudeEstimate,
        sensors: &[(&str, bool)],
    ) -> Result<(Self, EstimateHandoffReport), String>;
}

fn rebuild_augmented(
    config: &AugmentedAttitudeMEKF,
    state: &AugmentedRuntimeState,
) -> Result<AugmentedAttitudeMEKF, String> {
    let meta = &state.aug_meta;
    let aug = &state.aug_state;
    let n = state.n_total;
    let initial_sensor_bias = if meta.n_bias > 0 {
        Some(aug[..meta.n_bias].to_vec())
    } else {
        config.initial_sensor_bias.clone()
    };
    let take3 = |i: usize| [aug[i], aug[i + 1], aug[i + 2]];
    // The constructor validates the new state with the source settings ...
    let checked = AugmentedAttitudeMEKF::new(
        state.quaternion,
        state.rate,
        (0..n)
            .map(|i| state.covariance[i * n..(i + 1) * n].to_vec())
            .collect(),
        config.acceleration_psd,
        config.sensor_bias_psd.clone(),
        initial_sensor_bias,
        config.estimate_inertia,
        if meta.estimate_inertia {
            Some(std::array::from_fn(|k| aug[meta.idx_inertia + k]))
        } else {
            Some(config.initial_inertia)
        },
        PsdSpec::Vector(config.inertia_psd.to_vec()),
        config.estimate_residual_dipole,
        Some(if meta.estimate_residual_dipole {
            take3(meta.idx_dipole)
        } else {
            config.initial_residual_dipole
        }),
        PsdSpec::Vector(config.residual_dipole_psd.to_vec()),
        config.estimate_external_torque,
        Some(if meta.estimate_external_torque {
            take3(meta.idx_torque)
        } else {
            config.initial_external_torque
        }),
        PsdSpec::Vector(config.external_torque_psd.to_vec()),
        config.inertia,
        config.record.clone(),
    )?;
    // ... and only the state fields are taken from it, so every other field
    // of the source, including any added later, carries over unchanged.
    Ok(AugmentedAttitudeMEKF {
        quaternion: checked.quaternion,
        rate: checked.rate,
        covariance: checked.covariance,
        initial_sensor_bias: checked.initial_sensor_bias,
        initial_inertia: checked.initial_inertia,
        initial_residual_dipole: checked.initial_residual_dipole,
        initial_external_torque: checked.initial_external_torque,
        ..config.clone()
    })
}

/// The runtime state of an augmented filter for `sensors`. Without sensors, a
/// filter that estimates sensor biases cannot name its bias blocks: say so.
fn augmented_runtime(
    estimator: &AugmentedAttitudeMEKF,
    sensors: &[(&str, bool)],
) -> Result<AugmentedRuntimeState, String> {
    estimator
        .into_runtime_state(sensors, None)
        .map_err(|error| {
            if sensors.is_empty() {
                format!("{error}; pass sensors= to name the estimated sensor bias blocks")
            } else {
                error
            }
        })
}

impl AugmentedEstimateHandoff for AugmentedAttitudeMEKF {
    fn export_estimate(&self, sensors: &[(&str, bool)]) -> Result<AttitudeEstimate, String> {
        Ok(augmented_runtime(self, sensors)?.export_estimate())
    }

    fn import_estimate(
        &self,
        estimate: &AttitudeEstimate,
        sensors: &[(&str, bool)],
    ) -> Result<(Self, EstimateHandoffReport), String> {
        let mut state = augmented_runtime(self, sensors)?;
        let report = state.import_estimate(estimate)?;
        Ok((rebuild_augmented(self, &state)?, report))
    }
}

macro_rules! augmented_ukf_handoff {
    ($t:ty) => {
        impl AugmentedEstimateHandoff for $t {
            fn export_estimate(
                &self,
                sensors: &[(&str, bool)],
            ) -> Result<AttitudeEstimate, String> {
                AugmentedEstimateHandoff::export_estimate(&self.base, sensors)
            }

            fn import_estimate(
                &self,
                estimate: &AttitudeEstimate,
                sensors: &[(&str, bool)],
            ) -> Result<(Self, EstimateHandoffReport), String> {
                let (base, report) =
                    AugmentedEstimateHandoff::import_estimate(&self.base, estimate, sensors)?;
                // Every field but the base state carries over, including any
                // added later.
                Ok((
                    Self {
                        base,
                        ..self.clone()
                    },
                    report,
                ))
            }
        }
    };
}
augmented_ukf_handoff!(AugmentedAttitudeUKF);
augmented_ukf_handoff!(AugmentedAttitudeSRUKF);

/// A filter state in the carrier format of the estimator switch: quaternion,
/// rate, augmented state, row-major covariance, whether that covariance is
/// the EKF's 7x7 quaternion covariance, and the augmented layout (`None`:
/// a plain filter with an empty augmented state).
#[derive(Clone, Debug)]
pub struct CarryState {
    pub quaternion: [f64; 4],
    pub rate: [f64; 3],
    pub aug_state: Vec<f64>,
    pub covariance: Vec<f64>,
    pub full_quaternion: bool,
    pub layout: Option<(AugmentedMeta, Vec<[isize; 2]>)>,
}

impl CarryState {
    /// Keep the incoming filter's body-frame covariance at a held attitude.
    pub fn set_held_mean(&mut self, q: [f64; 4], rate: [f64; 3]) -> Result<(), String> {
        if self.full_quaternion {
            let (_, cov) = self.tangent()?;
            self.covariance = sandwich(&lift_jacobian(q), &cov);
        }
        self.quaternion = q;
        self.rate = rate;
        Ok(())
    }

    fn tangent(&self) -> Result<(Vec<f64>, Vec<f64>), String> {
        let n = 6 + self.aug_state.len();
        let mut mean = plain_mean(self.rate);
        mean.extend_from_slice(&self.aug_state);
        let cov = if self.full_quaternion {
            if self.covariance.len() != 49 {
                return Err("AttitudeEKF covariance must be 7x7".to_owned());
            }
            sandwich(&error_jacobian(self.quaternion), &self.covariance)
        } else {
            if self.covariance.len() != n * n {
                return Err("covariance size does not match the filter state".to_owned());
            }
            self.covariance.clone()
        };
        Ok((mean, cov))
    }

    fn blocks(&self) -> Vec<LayoutBlock> {
        match &self.layout {
            Some((meta, map)) => augmented_layout(meta, map),
            None => plain_layout(),
        }
    }
}

/// The estimator switch of the simulation loops: carry the live state
/// `source` of one filter into `target`, which holds the new filter's prior,
/// with the import rules above. A source block with a non-finite covariance
/// entry (a QUEST or TRIAD attitude without a solution, or their rate
/// block, which the switch marks as unknown) does not carry its covariance:
/// the target keeps its prior there.
/// The quaternion and the shared block means always carry.
pub fn carry_estimate(source: &CarryState, target: &mut CarryState) -> Result<(), String> {
    let (source_mean, source_cov) = source.tangent()?;
    let (target_mean, target_cov) = target.tangent()?;
    let source_blocks = source.blocks();
    let target_blocks = target.blocks();
    let n = target_mean.len();
    let ns = source_mean.len();
    let mut from: Vec<Option<usize>> = vec![None; n];
    let mut carried = vec![false; n];
    for b in &target_blocks {
        let Some(s) = source_blocks
            .iter()
            .find(|s| s.block.kind == b.block.kind && s.block.id == b.block.id)
        else {
            continue;
        };
        if s.block.size != b.block.size {
            return Err(format!(
                "estimate block size differs from the target block size: {}",
                b.block.name()
            ));
        }
        let valid = (0..s.block.size).all(|i| {
            (0..s.block.size).all(|j| source_cov[(s.offset + i) * ns + s.offset + j].is_finite())
        });
        for k in 0..b.block.size {
            from[b.offset + k] = Some(s.offset + k);
            carried[b.offset + k] = valid;
        }
    }
    let mut mean = vec![0.0; n];
    let mut cov = vec![0.0; n * n];
    for i in 0..n {
        mean[i] = from[i].map_or(target_mean[i], |s| source_mean[s]);
        for j in 0..n {
            cov[i * n + j] = match (carried[i], carried[j]) {
                (true, true) => {
                    let value = source_cov[from[i].unwrap() * ns + from[j].unwrap()];
                    if value.is_finite() {
                        value
                    } else {
                        0.0
                    }
                }
                (false, false) => target_cov[i * n + j],
                _ => 0.0,
            };
        }
    }
    target.quaternion = source.quaternion.map(|x| x / norm(source.quaternion));
    target.rate = [mean[3], mean[4], mean[5]];
    target.aug_state = mean[6..].to_vec();
    target.covariance = if target.full_quaternion {
        sandwich(&lift_jacobian(target.quaternion), &cov)
    } else {
        cov
    };
    Ok(())
}
