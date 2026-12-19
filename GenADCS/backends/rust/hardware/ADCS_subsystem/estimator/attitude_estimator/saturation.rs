//! Gyroscope and magnetometer limits apply to the biased, noisy reading
//! in sensor coordinates, before rotating or projecting any axes.
use super::attitude_mekf::SensorConfig;
use super::attitude_sequential_srukf::qr_to_lower;
use super::base::Mat3;
use super::censored_measurement::truncated_gaussian_moments;
use super::innovation::innovation_solve;
use crate::runtime_codes::{
    SATURATION_AS_REPORTED, SATURATION_CENSORED, SATURATION_INFLATE, SENSOR_GYROSCOPE,
    SENSOR_MAGNETOMETER,
};

#[derive(Default)]
pub(super) struct Saturation {
    pub active: bool,
    // An interior reading also constrains a prediction beyond the limit.
    pub latent_field: bool,
    clipped: [bool; 3],
    observed: [f64; 3],
    limit: f64,
    policy: f64,
    inflation: f64,
    discarded: [bool; 3],
    // Added to observed - posterior_prediction for the effective post-fit residual.
    pub shift: [f64; 3],
}

impl Saturation {
    pub fn new(config: &SensorConfig, index: usize, observed: &[f64]) -> Self {
        if !matches!(config.code[index], SENSOR_GYROSCOPE | SENSOR_MAGNETOMETER) {
            return Self::default();
        }
        let [limit, policy, inflation] = config.scalars.get(index).copied().unwrap_or_default();
        if policy == f64::from(SATURATION_AS_REPORTED) {
            return Self::default();
        }
        let observed = [observed[0], observed[1], observed[2]];
        let clipped = observed.map(|v| limit > 0.0 && v.abs() >= limit);
        Self {
            active: clipped.contains(&true),
            latent_field: config.code[index] == SENSOR_MAGNETOMETER,
            clipped,
            observed,
            limit,
            policy,
            inflation,
            ..Self::default()
        }
    }

    /// Apply the same rule to all EKFs, including estimated bias columns.
    pub fn linear(
        &mut self,
        p: &[f64],
        h: &mut [f64],
        residual: &mut [f64],
        r: &mut [f64],
    ) -> bool {
        if !self.active {
            return true;
        }
        let n = h.len() / 3;
        let mut s = [[0.0; 3]; 3];
        if self.policy == f64::from(SATURATION_CENSORED) {
            for a in 0..3 {
                for j in 0..n {
                    let hp: f64 = (0..n).map(|k| h[a * n + k] * p[k * n + j]).sum();
                    for b in 0..3 {
                        s[a][b] += hp * h[b * n + j];
                    }
                }
            }
        }
        let keep = self.condition(s, residual, r);
        for i in 0..3 {
            if self.discarded[i] {
                h[i * n..(i + 1) * n].fill(0.0);
            }
        }
        keep
    }

    /// Each row of dz is one sigma point. Zero discarded components for
    /// both the state cross-covariance and the Joseph update.
    // Index loops follow the matrix formulas of the other backends.
    #[allow(clippy::needless_range_loop)]
    pub fn unscented(
        &mut self,
        dz: &mut [[f64; 3]],
        weights: &[f64],
        residual: &mut [f64],
        r: &mut [f64],
    ) -> bool {
        if !self.active {
            return true;
        }
        let mut s = [[0.0; 3]; 3];
        if self.policy == f64::from(SATURATION_CENSORED) {
            for (point, &weight) in dz.iter().zip(weights) {
                for a in 0..3 {
                    for b in 0..3 {
                        s[a][b] += weight * point[a] * point[b];
                    }
                }
            }
        }
        let keep = self.condition(s, residual, r);
        for point in dz {
            for i in 0..3 {
                if self.discarded[i] {
                    point[i] = 0.0;
                }
            }
        }
        keep
    }

    /// Preserve the factor form. QR of [D L, sqrt(extra)]^T handles
    /// correlated noise and exact zero-noise axes without adding jitter.
    pub fn square_root(
        &mut self,
        dz: &mut [[f64; 3]],
        weights: &[f64],
        residual: &mut [f64],
        factor: &mut [f64],
    ) -> bool {
        if !self.active {
            return true;
        }
        let mut r: Mat3 = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| factor[3 * i + k] * factor[3 * j + k]).sum())
        });
        let original = r;
        if !self.unscented(dz, weights, residual, r.as_flattened_mut()) {
            return false;
        }
        let mut rows = [[0.0; 3]; 6];
        for i in 0..3 {
            if self.discarded[i] {
                rows[i + 3][i] = 1.0;
                continue;
            }
            for k in 0..3 {
                rows[k][i] = self.scale(i) * factor[3 * i + k];
            }
            if self.policy == f64::from(SATURATION_CENSORED) {
                rows[i + 3][i] = (r[i][i] - original[i][i]).sqrt();
            }
        }
        factor.copy_from_slice(qr_to_lower(rows, 6).as_flattened());
        true
    }

    fn scale(&self, i: usize) -> f64 {
        if self.policy == f64::from(SATURATION_INFLATE) && self.clipped[i] {
            self.inflation.sqrt()
        } else {
            1.0
        }
    }

    /// Match the conditional mean and covariance by changing the residual
    /// and noise of the ordinary Kalman update. One bound is exact under
    /// the Gaussian model. Further bounds use the updated Gaussian in turn.
    fn condition(&mut self, mut s: Mat3, residual: &mut [f64], noise: &mut [f64]) -> bool {
        if self.policy == f64::from(SATURATION_INFLATE) {
            for i in 0..3 {
                for j in 0..3 {
                    noise[3 * i + j] *= self.scale(i) * self.scale(j);
                }
            }
            return true;
        }
        self.discarded = self.clipped;
        if self.policy == f64::from(SATURATION_CENSORED) {
            for i in 0..3 {
                for j in 0..3 {
                    s[i][j] += noise[3 * i + j];
                }
            }
            // Condition first on every interior measurement, then on any
            // previously accepted bounds, in x, y, z order.
            for i in 0..3 {
                if !self.clipped[i] {
                    continue;
                }
                let Some((offset, variance)) = conditional(&s, residual, self.discarded, i) else {
                    continue;
                };
                let sign = self.observed[i].signum();
                let bound = sign * (residual[i] - offset) + (self.limit - self.observed[i].abs());
                let moments = truncated_gaussian_moments(0.0, variance, bound);
                let reduction = 1.0 - moments.variance / variance;
                if reduction <= 1.0e-14 {
                    continue;
                }
                let extra = variance * (1.0 / reduction - 1.0);
                let effective = offset + sign * moments.expected / reduction;
                self.shift[i] = effective - residual[i];
                residual[i] = effective;
                noise[3 * i + i] += extra;
                s[i][i] += extra;
                self.discarded[i] = false;
            }
        }
        for i in 0..3 {
            if self.discarded[i] {
                // Unit variance isolates the row without a singular solve.
                for j in 0..3 {
                    noise[3 * i + j] = 0.0;
                    noise[3 * j + i] = 0.0;
                }
                noise[3 * i + i] = 1.0;
                residual[i] = 0.0;
            }
        }
        self.discarded.contains(&false)
    }

    // Index loops follow the matrix formulas of the other backends.
    #[allow(clippy::needless_range_loop)]
    pub fn mask_mount(&self, mount: &mut Mat3) {
        for i in 0..3 {
            if self.discarded[i] {
                mount[i] = [0.0; 3];
            }
        }
    }

    pub fn discarded(&self) -> [bool; 3] {
        self.discarded
    }
}

/// Return the conditional offset and variance of axis i given at most two
/// accepted components. The solve uses the regular innovation pivot test.
fn conditional(s: &Mat3, residual: &[f64], discarded: [bool; 3], i: usize) -> Option<(f64, f64)> {
    let mut indices = [0; 2];
    let mut n = 0;
    for (j, &skip) in discarded.iter().enumerate() {
        if !skip {
            indices[n] = j;
            n += 1;
        }
    }
    let mut sub = [0.0; 4];
    let mut weights = [0.0; 2];
    for a in 0..n {
        weights[a] = s[indices[a]][i];
        for b in 0..n {
            sub[a * n + b] = s[indices[a]][indices[b]];
        }
    }
    innovation_solve(&sub, n, &mut weights, 1)?;
    let mut offset = 0.0;
    let mut variance = s[i][i];
    for j in 0..n {
        offset += weights[j] * residual[indices[j]];
        variance -= weights[j] * s[indices[j]][i];
    }
    (variance > 0.0).then_some((offset, variance))
}

/// Hide dummy slots after computing NIS. The seven-state EKF has a longer
/// state prefix, but the diagnostic offsets relative to innovation agree.
pub(super) fn mask_diagnostics(out: &mut [f64], start: usize, discarded: [bool; 3]) {
    for i in 0..3 {
        if discarded[i] {
            out[start + i] = f64::NAN;
            out[start + 14 + i] = f64::NAN;
            for j in 0..3 {
                out[start + 3 + 3 * i + j] = f64::NAN;
                out[start + 3 + 3 * j + i] = f64::NAN;
            }
            for j in 0..6 {
                out[start + 17 + 3 * j + i] = 0.0;
            }
        }
    }
}
