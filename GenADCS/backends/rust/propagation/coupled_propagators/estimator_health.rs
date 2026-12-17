//! Attitude-estimate health at ADCS ticks. A determination can lose the
//! geometry for a solution and reacquire it without restarting the filter.
use super::simulation_sampling::EstimateState;
use obc_subsystem::obc_subsystem::EstimatorFailure;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Health {
    // Also a deliberate mode without an estimator, if no failure was latched.
    #[default]
    Valid,
    Acquiring,
    Lost,
    // A numerical failure poisons the state. Only a fresh prior may run again.
    Blocked,
}

impl Health {
    pub fn failed(self) -> bool {
        matches!(self, Self::Lost | Self::Blocked)
    }

    pub fn switched(self, determination: bool) -> Self {
        if self.failed() {
            // Preserve the failure indication until a new solution is checked.
            Self::Lost
        } else if determination {
            Self::Acquiring
        } else {
            Self::Valid
        }
    }

    pub fn after_step(
        self,
        estimator: &EstimateState,
        update: Result<(), String>,
        policy: EstimatorFailure,
        time: f64,
        tick: u64,
    ) -> Result<Self, String> {
        let reason = match update {
            Ok(()) => match estimator.solution() {
                Ok(true) => return Ok(Self::Valid),
                Ok(false) if self == Self::Acquiring => return Ok(Self::Acquiring),
                Ok(false) => return Ok(Self::Lost),
                Err(reason) => reason,
            },
            // Only known numerical errors in the filter are recoverable.
            // Configuration, environment and programming errors still abort.
            Err(ref msg)
                if matches!(
                    msg.as_str(),
                    "UKF covariance must be finite"
                        | "covariance matrix is not positive definite"
                        | "EKF quaternion correction is invalid"
                        | "innovation covariance is singular"
                        | "inertia matrix is singular"
                        | "singular estimated inertia during prediction"
                ) =>
            {
                msg.as_str()
            }
            Err(other) => return Err(other),
        };
        if policy == EstimatorFailure::Raise {
            return Err(format!(
                "Rust {} estimator failure at t={time} s (tick {tick}): {reason}",
                estimator.name()
            ));
        }
        Ok(Self::Blocked)
    }
}

impl EstimateState {
    fn name(&self) -> &'static str {
        match self {
            Self::Mekf(_) => "AttitudeMEKF",
            Self::Ekf(_) => "AttitudeEKF",
            Self::Ukf(_) => "AttitudeSequentialUKF",
            Self::BatchedUkf(_) => "AttitudeBatchedUKF",
            Self::Srukf(_) => "AttitudeSequentialSRUKF",
            Self::Quest(_) => "AttitudeQUEST",
            Self::Triad(_) => "AttitudeTRIAD",
            Self::Request(_) => "AttitudeREQUEST",
            Self::AugmentedMekf(_) => "AugmentedAttitudeMEKF",
            Self::AugmentedUkf(_) => "AugmentedAttitudeUKF",
            Self::AugmentedSrukf(_) => "AugmentedAttitudeSRUKF",
        }
    }

    pub(super) fn is_determination(&self) -> bool {
        matches!(self, Self::Quest(_) | Self::Triad(_) | Self::Request(_))
    }

    /// Ok(false) means a missing determination. Check the live matrices,
    /// including augmented states, without allocating a handoff copy.
    fn solution(&self) -> Result<bool, &'static str> {
        let q = self.quaternion();
        if !q.iter().all(|v| v.is_finite()) || q.iter().all(|v| *v == 0.0) {
            return Err("invalid quaternion");
        }
        if !self.rate().iter().all(|v| v.is_finite()) {
            return Err("non-finite angular rate");
        }
        let augmented = |a: &super::augmented_attitude_mekf::AugmentedRuntimeState| {
            if !a.aug_state.iter().all(|v| v.is_finite()) {
                return Err("non-finite augmented state");
            }
            check_covariance(&a.covariance, 6 + a.aug_state.len(), false)
        };
        let covariance = match self {
            Self::Mekf(a) | Self::Triad(a) => a.covariance.as_flattened(),
            Self::Ekf(a) => a.covariance.as_flattened(),
            Self::Quest(a) => a.base.covariance.as_flattened(),
            Self::Request(a) => a.base.covariance.as_flattened(),
            Self::Ukf(a) => a.base.covariance.as_flattened(),
            Self::BatchedUkf(a) => a.base.covariance.as_flattened(),
            Self::Srukf(a) => a.base.covariance.as_flattened(),
            Self::AugmentedMekf(a) => return augmented(a),
            Self::AugmentedUkf(a) => return augmented(&a.base),
            Self::AugmentedSrukf(a) => return augmented(&a.base),
        };
        check_covariance(covariance, self.covariance_size(), self.is_determination())
    }
}

fn check_covariance(p: &[f64], n: usize, determination: bool) -> Result<bool, &'static str> {
    // Determinations provide only the attitude block. All nine NaNs mean
    // no solution this tick; a partially non-finite block is a failure.
    let size = if determination { 3 } else { n };
    let rows = p.chunks_exact(n).take(size).map(|row| &row[..size]);
    if determination && rows.clone().flatten().all(|x| x.is_nan()) {
        return Ok(false);
    }
    for (i, row) in rows.enumerate() {
        if !row.iter().all(|v| v.is_finite()) {
            return Err("non-finite covariance");
        }
        if row[i] < -1e-12 {
            return Err("negative variance");
        }
    }
    Ok(true)
}
