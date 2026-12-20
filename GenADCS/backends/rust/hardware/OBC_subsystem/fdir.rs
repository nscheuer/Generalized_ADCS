use std::collections::HashSet;
use std::sync::Arc;

/// Trait implemented by FDIR monitors.
pub trait FDIRMonitor: Send + Sync {
    /// Return the monitor's unique name.
    fn name(&self) -> &str;
}

/// Trigger an FDIR fault when body angular rate magnitude exceeds `max_rate` (rad/s).
#[derive(Clone, Debug, PartialEq)]
pub struct AngularRateMonitor {
    pub max_rate: f64,
    pub name: String,
    pub target_mode: Option<String>,
}

impl AngularRateMonitor {
    pub fn new(
        max_rate: f64,
        name: Option<String>,
        target_mode: Option<String>,
    ) -> Result<Self, String> {
        if !max_rate.is_finite() || max_rate <= 0.0 {
            return Err("max_rate must be finite and positive rad/s".into());
        }
        let name = name.unwrap_or_else(|| "angular_rate".to_string());
        if name.is_empty() {
            return Err("monitor name must be nonempty".into());
        }
        Ok(Self {
            max_rate,
            name,
            target_mode,
        })
    }
}

impl FDIRMonitor for AngularRateMonitor {
    fn name(&self) -> &str {
        &self.name
    }
}

/// Trigger an FDIR fault when max reaction-wheel saturation exceeds `max_fraction`.
#[derive(Clone, Debug, PartialEq)]
pub struct WheelSaturationMonitor {
    pub max_fraction: f64,
    pub name: String,
    pub target_mode: Option<String>,
}

impl WheelSaturationMonitor {
    pub fn new(
        max_fraction: f64,
        name: Option<String>,
        target_mode: Option<String>,
    ) -> Result<Self, String> {
        if !max_fraction.is_finite() || max_fraction <= 0.0 {
            return Err("max_fraction must be finite and positive".into());
        }
        let name = name.unwrap_or_else(|| "wheel_saturation".to_string());
        if name.is_empty() {
            return Err("monitor name must be nonempty".into());
        }
        Ok(Self {
            max_fraction,
            name,
            target_mode,
        })
    }
}

impl FDIRMonitor for WheelSaturationMonitor {
    fn name(&self) -> &str {
        &self.name
    }
}

/// Trigger an FDIR fault when Attitude Control Error exceeds `max_ace` (rad).
///
/// `duration` debounces the fault: the error must stay above `max_ace`
/// continuously for at least `duration` seconds before the monitor trips, so a
/// normal slew does not command safe mode. `modes` restricts the monitor to the
/// listed OBC modes; `None` evaluates it in every mode.
#[derive(Clone, Debug, PartialEq)]
pub struct ACEMonitor {
    pub max_ace: f64,
    pub name: String,
    pub target_mode: Option<String>,
    pub duration: f64,
    pub modes: Option<Vec<String>>,
}

impl ACEMonitor {
    pub fn new(
        max_ace: f64,
        name: Option<String>,
        target_mode: Option<String>,
    ) -> Result<Self, String> {
        Self::with_scope(max_ace, name, target_mode, 0.0, None)
    }

    pub fn with_scope(
        max_ace: f64,
        name: Option<String>,
        target_mode: Option<String>,
        duration: f64,
        modes: Option<Vec<String>>,
    ) -> Result<Self, String> {
        if !max_ace.is_finite() || max_ace <= 0.0 {
            return Err("max_ace must be finite and positive rad".into());
        }
        let name = name.unwrap_or_else(|| "ace".to_string());
        if name.is_empty() {
            return Err("monitor name must be nonempty".into());
        }
        if !duration.is_finite() || duration < 0.0 {
            return Err("duration must be finite and nonnegative seconds".into());
        }
        if let Some(ref m) = modes {
            if m.is_empty() || m.iter().any(|s| s.is_empty()) {
                return Err("modes must be a nonempty list of mode names".into());
            }
        }
        Ok(Self {
            max_ace,
            name,
            target_mode,
            duration,
            modes,
        })
    }
}

impl FDIRMonitor for ACEMonitor {
    fn name(&self) -> &str {
        &self.name
    }
}

/// Trigger an FDIR fault when estimator covariance trace(P) exceeds `max_trace`.
#[derive(Clone, Debug, PartialEq)]
pub struct CovarianceMonitor {
    pub max_trace: f64,
    pub name: String,
    pub target_mode: Option<String>,
}

impl CovarianceMonitor {
    pub fn new(
        max_trace: f64,
        name: Option<String>,
        target_mode: Option<String>,
    ) -> Result<Self, String> {
        if !max_trace.is_finite() || max_trace <= 0.0 {
            return Err("max_trace must be finite and positive".into());
        }
        let name = name.unwrap_or_else(|| "covariance".to_string());
        if name.is_empty() {
            return Err("monitor name must be nonempty".into());
        }
        Ok(Self {
            max_trace,
            name,
            target_mode,
        })
    }
}

impl FDIRMonitor for CovarianceMonitor {
    fn name(&self) -> &str {
        &self.name
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum FdirMonitorSpec {
    AngularRate(AngularRateMonitor),
    WheelSaturation(WheelSaturationMonitor),
    ACE(ACEMonitor),
    Covariance(CovarianceMonitor),
}

impl FdirMonitorSpec {
    pub fn name(&self) -> &str {
        match self {
            FdirMonitorSpec::AngularRate(m) => &m.name,
            FdirMonitorSpec::WheelSaturation(m) => &m.name,
            FdirMonitorSpec::ACE(m) => &m.name,
            FdirMonitorSpec::Covariance(m) => &m.name,
        }
    }
}

#[derive(Clone)]
pub struct FDIR {
    pub monitors: Vec<Arc<dyn FDIRMonitor>>,
    pub safe_mode: String,
    pub inhibit_adcs_timeline: bool,
    pub angular_rate_monitors: Vec<AngularRateMonitor>,
    pub monitor_specs: Vec<FdirMonitorSpec>,
}

impl FDIR {
    pub fn new(
        monitors: Vec<AngularRateMonitor>,
        safe_mode: Option<String>,
    ) -> Result<Self, String> {
        let specs = monitors
            .into_iter()
            .map(FdirMonitorSpec::AngularRate)
            .collect();
        Self::from_specs(specs, safe_mode)
    }

    pub fn from_specs(
        specs: Vec<FdirMonitorSpec>,
        safe_mode: Option<String>,
    ) -> Result<Self, String> {
        let safe_mode = safe_mode.unwrap_or_else(|| "safe_mode".to_string());
        if safe_mode.is_empty() {
            return Err("safe_mode must be a nonempty mode name".into());
        }
        let mut seen = HashSet::new();
        let mut trait_monitors: Vec<Arc<dyn FDIRMonitor>> = Vec::with_capacity(specs.len());
        let mut angular_rate_monitors = Vec::new();
        for spec in &specs {
            if !seen.insert(spec.name().to_string()) {
                return Err(format!("duplicate FDIR monitor name: {:?}", spec.name()));
            }
            match spec {
                FdirMonitorSpec::AngularRate(m) => {
                    angular_rate_monitors.push(m.clone());
                    trait_monitors.push(Arc::new(m.clone()));
                }
                FdirMonitorSpec::WheelSaturation(m) => trait_monitors.push(Arc::new(m.clone())),
                FdirMonitorSpec::ACE(m) => trait_monitors.push(Arc::new(m.clone())),
                FdirMonitorSpec::Covariance(m) => trait_monitors.push(Arc::new(m.clone())),
            }
        }
        Ok(Self {
            monitors: trait_monitors,
            safe_mode,
            inhibit_adcs_timeline: false,
            angular_rate_monitors,
            monitor_specs: specs,
        })
    }
}
