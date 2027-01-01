//! Rust-native covariance noise model.

/// Gaussian covariance noise model with Cholesky factorization.
///
/// `apply` adds `n = clip(mean + L z, lower, upper)` with `z ~ N(0, I)`. The
/// mean and bounds are optional (zero mean, no clipping) and clip the noise
/// sample, not the output.
#[derive(Clone, Debug, PartialEq)]
pub struct Noise {
    /// Configured covariance matrix, if any.
    pub covariance: Option<Vec<Vec<f64>>>,
    /// Lower-triangular Cholesky factor of the covariance matrix, if configured.
    pub cholesky_factor: Option<Vec<Vec<f64>>>,
    /// Constant noise offset, if configured.
    pub mean: Option<Vec<f64>>,
    /// Per-axis `(lower, upper)` limits on the noise sample, if configured.
    pub bounds: Option<(Vec<f64>, Vec<f64>)>,
    /// Seed of this object's standalone draws, zero by default as in Python and C++.
    pub seed: u64,
    /// Number of standalone draws taken since the seed was set.
    pub tick: u64,
}

fn broadcast(
    value: Vec<f64>,
    size: usize,
    message: &'static str,
) -> Result<Vec<f64>, &'static str> {
    if value.len() == 1 {
        return Ok(vec![value[0]; size]);
    }
    if value.len() != size {
        return Err(message);
    }
    Ok(value)
}

impl Noise {
    /// Construct a `Noise` model from an optional positive-definite covariance matrix.
    pub fn new(covariance: Option<Vec<Vec<f64>>>) -> Result<Self, &'static str> {
        let Some(cov) = covariance else {
            return Ok(Self {
                covariance: None,
                cholesky_factor: None,
                mean: None,
                bounds: None,
                seed: 0,
                tick: 0,
            });
        };
        let n = cov.len();
        if n == 0
            || cov.iter().any(|r| r.len() != n)
            || cov.iter().flatten().any(|x| !x.is_finite())
        {
            return Err("covariance must be a finite non-empty square matrix");
        }
        if cov.iter().enumerate().any(|(i, row)| row[i] <= 0.0) {
            return Err("covariance must be positive definite");
        }
        // Check symmetry in correlation units, independent of other axes.
        let sigma: Vec<_> = (0..n).map(|i| cov[i][i].sqrt()).collect();
        for i in 0..n {
            for j in 0..i {
                if (cov[i][j] - cov[j][i]).abs() > 1e-12 * (sigma[i] * sigma[j]) {
                    return Err("covariance must be symmetric");
                }
            }
        }
        let mut l = vec![vec![0.; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let mut x = cov[i][j];
                for (&lik, &ljk) in l[i].iter().zip(&l[j]).take(j) {
                    x -= lik * ljk;
                }
                if i == j {
                    if x <= 0. {
                        return Err("covariance must be positive definite");
                    }
                    l[i][j] = x.sqrt();
                } else {
                    l[i][j] = x / l[j][j];
                }
            }
        }
        Ok(Self {
            covariance: Some(cov),
            cholesky_factor: Some(l),
            mean: None,
            bounds: None,
            seed: 0,
            tick: 0,
        })
    }
    /// Set the seed and restart this object's standalone draws at tick zero.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.tick = 0;
    }
    /// Set a constant noise offset `mean` and `(lower, upper)` sample `bounds`.
    ///
    /// Each vector is one value per axis or a single value that broadcasts;
    /// bounds may be infinite. `None` keeps zero mean or no clipping.
    pub fn with_mean_and_bounds(
        mut self,
        mean: Option<Vec<f64>>,
        bounds: Option<(Vec<f64>, Vec<f64>)>,
    ) -> Result<Self, &'static str> {
        if mean.is_none() && bounds.is_none() {
            return Ok(self);
        }
        let size = self
            .cholesky_factor
            .as_ref()
            .ok_or("mean and bounds require a covariance")?
            .len();
        if let Some(m) = mean {
            let m = broadcast(
                m,
                size,
                "mean must be a scalar or match the covariance dimension",
            )?;
            if m.iter().any(|x| !x.is_finite()) {
                return Err("mean must be finite");
            }
            self.mean = Some(m);
        }
        if let Some((lo, hi)) = bounds {
            let lo = broadcast(
                lo,
                size,
                "lower bound must be a scalar or match the covariance dimension",
            )?;
            let hi = broadcast(
                hi,
                size,
                "upper bound must be a scalar or match the covariance dimension",
            )?;
            if lo.iter().chain(hi.iter()).any(|x| x.is_nan()) {
                return Err("bounds must not be NaN");
            }
            if lo.iter().zip(&hi).any(|(l, h)| l > h) {
                return Err("each lower bound must be <= the upper bound");
            }
            self.bounds = Some((lo, hi));
        }
        Ok(self)
    }
    /// Apply the mean offset and bounds to a zero-mean sample `L z`.
    pub fn shape(&self, mut sample: Vec<f64>) -> Vec<f64> {
        if let Some(m) = &self.mean {
            for (s, m) in sample.iter_mut().zip(m) {
                *s += m;
            }
        }
        if let Some((lo, hi)) = &self.bounds {
            for ((s, l), h) in sample.iter_mut().zip(lo).zip(hi) {
                *s = s.max(*l).min(*h);
            }
        }
        sample
    }
    /// Draw a correlated zero-mean Gaussian noise sample for a given `seed` and `tick`.
    pub fn gaussian_sample(&self, seed: u64, tick: u64) -> Result<Vec<f64>, &'static str> {
        let l = self
            .cholesky_factor
            .as_ref()
            .ok_or("configure a covariance or use a concrete noise model")?;
        // Match Python's standalone covariance stream. Each tick starts
        // a new counter, even when one draw spans multiple Philox blocks.
        let z = philox_native::philox::standard_normals(seed, tick, 0x4000_0000, l.len());
        Ok((0..l.len())
            .map(|i| (0..=i).map(|j| l[i][j] * z[j]).sum())
            .collect())
    }
    /// Apply correlated Gaussian noise to `value` using an explicit standard normal `draw`.
    pub fn apply_with_draw(&self, value: &[f64], draw: &[f64]) -> Result<Vec<f64>, &'static str> {
        let l = self
            .cholesky_factor
            .as_ref()
            .ok_or("configure a covariance or use a concrete noise model")?;
        if value.len() != l.len() || draw.len() != l.len() {
            return Err("value length must match noise covariance");
        }
        let sample: Vec<f64> = (0..l.len())
            .map(|i| (0..=i).map(|j| l[i][j] * draw[j]).sum::<f64>())
            .collect();
        Ok(value
            .iter()
            .zip(self.shape(sample))
            .map(|(v, n)| v + n)
            .collect())
    }
    /// Reject invalid values before consuming either a native or caller-owned draw.
    pub(crate) fn check_value(&self, value: &[f64]) -> Result<(), &'static str> {
        let factor = self
            .cholesky_factor
            .as_ref()
            .ok_or("configure a covariance or use a concrete noise model")?;
        if value.len() != factor.len() {
            return Err("value length must match noise covariance");
        }
        Ok(())
    }

    /// Apply additive correlated Gaussian noise to `value` and advance this object's draw counter.
    pub fn apply(&mut self, value: &[f64], _dt: f64) -> Result<Vec<f64>, &'static str> {
        self.check_value(value)?;
        let sample = self.gaussian_sample(self.seed, self.tick)?;
        self.tick += 1;
        Ok(value
            .iter()
            .zip(self.shape(sample))
            .map(|(v, n)| v + n)
            .collect())
    }
}
