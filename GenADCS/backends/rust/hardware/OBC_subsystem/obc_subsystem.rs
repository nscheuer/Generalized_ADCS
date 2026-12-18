use super::fdir::FDIR;
use super::state_machine::{StateMachine, TimelineEntry};

/// Action between a failed estimate and the next OBC decision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EstimatorFailure {
    #[default]
    Raise,
    Zero,
    Hold(usize),
}

impl EstimatorFailure {
    pub fn new(policy: &str, ticks: usize) -> Result<Self, &'static str> {
        if ticks > i32::MAX as usize {
            return Err("estimator_hold_ticks must be a nonnegative 32-bit integer");
        }
        match (policy, ticks) {
            ("raise", 0) => Ok(Self::Raise),
            ("zero", 0) => Ok(Self::Zero),
            ("hold", 1..) => Ok(Self::Hold(ticks)),
            ("hold", 0) => Err("estimator_hold_ticks must be positive for hold"),
            ("raise" | "zero", _) => Err("estimator_hold_ticks must be zero unless holding"),
            _ => Err("estimator_failure must be 'raise', 'zero' or 'hold'"),
        }
    }
}

/// On-Board Computer executing the state machine and FDIR every `N` steps.
#[derive(Clone)]
pub struct OBCSubsystem {
    pub state_machine: Option<StateMachine>,
    pub fdir: Option<FDIR>,
    #[allow(non_snake_case)]
    pub N: usize,
    pub timeline: Vec<TimelineEntry>,
    pub estimator_failure: EstimatorFailure,
}

impl Default for OBCSubsystem {
    fn default() -> Self {
        Self {
            state_machine: None,
            fdir: None,
            N: 1,
            timeline: Vec::new(),
            estimator_failure: EstimatorFailure::default(),
        }
    }
}

impl OBCSubsystem {
    pub fn new(
        state_machine: Option<StateMachine>,
        fdir: Option<FDIR>,
        n: usize,
        timeline: Vec<TimelineEntry>,
    ) -> Result<Self, String> {
        if n < 1 {
            return Err("N must be a positive integer".into());
        }
        for (t, cmd, _) in &timeline {
            if !t.is_finite() || *t < 0.0 {
                return Err("timeline times must be finite and nonnegative".into());
            }
            if cmd.is_empty() {
                return Err("timeline telecommand names must be nonempty".into());
            }
        }
        Ok(Self {
            state_machine,
            fdir,
            N: n,
            timeline,
            estimator_failure: EstimatorFailure::default(),
        })
    }
}
