use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use adcs_subsystem::goals::Goal;

pub type HardwareMaskSpec = BTreeMap<String, bool>;

#[derive(Clone)]
pub enum ADCSBinding {
    ModeName(String),
    GoalOnly(Arc<dyn Goal + Send + Sync>),
    ModeAndGoal(String, Arc<dyn Goal + Send + Sync>),
}

#[derive(Clone)]
pub enum Trigger {
    Telecommand(Telecommand),
    InFOV(InFOV),
    Completion(Completion),
    After(After),
    FDIRTriggered(FDIRTriggered),
    And(And),
    Or(Or),
    Not(Not),
    Unavailable(Unavailable),
    RateBelow(ThresholdTrigger),
    RateAbove(ThresholdTrigger),
    ACEBelow(ThresholdTrigger),
    ACEAbove(ThresholdTrigger),
    WheelAbove(ThresholdTrigger),
    WheelBelow(ThresholdTrigger),
    CovarianceAbove(ThresholdTrigger),
    CovarianceBelow(ThresholdTrigger),
    InEclipse(InEclipse),
    HoldFor(HoldFor),
    MissionTimeAfter(MissionTimeAfter),
    GroundStationElevationAbove(GroundStationElevationAbove),
    SunAngleBelow(SunAngleBelow),
    SunAngleAbove(SunAngleAbove),
    AltitudeBelow(ThresholdTrigger),
    AltitudeAbove(ThresholdTrigger),
    WheelSaturationBelow(ThresholdTrigger),
    WheelSaturationAbove(ThresholdTrigger),
    RateErrorBelow(ThresholdTrigger),
    RateErrorAbove(ThresholdTrigger),
    EstimatorValid(EstimatorValid),
    EstimatorFailed(EstimatorFailed),
}

impl Trigger {
    pub fn is_condition(&self) -> bool {
        !matches!(
            self,
            Trigger::Telecommand(_) | Trigger::Completion(_) | Trigger::FDIRTriggered(_)
        )
    }
}

#[derive(Clone)]
pub struct Telecommand {
    pub command: String,
    pub goal: Option<Arc<dyn Goal + Send + Sync>>,
    pub sensors: Option<HardwareMaskSpec>,
    pub actuators: Option<HardwareMaskSpec>,
}

impl Telecommand {
    pub fn new(
        command: String,
        goal: Option<Arc<dyn Goal + Send + Sync>>,
        sensors: Option<HardwareMaskSpec>,
        actuators: Option<HardwareMaskSpec>,
    ) -> Result<Self, String> {
        if command.is_empty() {
            return Err("telecommand name must be nonempty".into());
        }
        Ok(Self {
            command,
            goal,
            sensors,
            actuators,
        })
    }
}

#[derive(Clone)]
/// Latitude and longitude are in degrees. alt_km is height above the WGS84 ellipsoid in km.
pub struct InFOV {
    pub lat: f64,
    pub lon: f64,
    pub alt_km: f64,
    pub max_off_nadir_deg: f64,
    pub negate: bool,
    pub goal: Option<Arc<dyn Goal + Send + Sync>>,
}

impl InFOV {
    pub fn new(
        lat: f64,
        lon: f64,
        alt_km: f64,
        max_off_nadir_deg: f64,
        negate: bool,
        goal: Option<Arc<dyn Goal + Send + Sync>>,
    ) -> Result<Self, String> {
        if !lat.is_finite() || !lon.is_finite() || !alt_km.is_finite() || !max_off_nadir_deg.is_finite()
        {
            return Err("InFOV parameters must be finite".into());
        }
        if !(-90.0..=90.0).contains(&lat) {
            return Err("latitude must be between -90 and 90 degrees".into());
        }
        if !(-180.0..=180.0).contains(&lon) {
            return Err("longitude must be between -180 and 180 degrees".into());
        }
        if max_off_nadir_deg <= 0.0 || max_off_nadir_deg > 90.0 {
            return Err("max_off_nadir_deg must be in (0, 90]".into());
        }
        Ok(Self {
            lat,
            lon,
            alt_km,
            max_off_nadir_deg,
            negate,
            goal,
        })
    }

    pub fn inverted(&self) -> Self {
        Self {
            lat: self.lat,
            lon: self.lon,
            alt_km: self.alt_km,
            max_off_nadir_deg: self.max_off_nadir_deg,
            negate: !self.negate,
            goal: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Completion;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct After {
    pub duration: f64,
}

impl After {
    pub fn new(duration: f64) -> Result<Self, String> {
        if !duration.is_finite() || duration <= 0.0 {
            return Err("duration must be finite and positive seconds".into());
        }
        Ok(Self { duration })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FDIRTriggered {
    pub monitor: Option<String>,
}

#[derive(Clone)]
pub struct And {
    pub triggers: Vec<Trigger>,
}

impl And {
    pub fn new(triggers: Vec<Trigger>) -> Result<Self, String> {
        if triggers.len() < 2 {
            return Err("And requires at least 2 condition triggers".into());
        }
        let mut flat = Vec::with_capacity(triggers.len());
        for t in triggers {
            if !t.is_condition() {
                return Err("Telecommand, Completion, and FDIRTriggered cannot be combined with boolean operators".into());
            }
            match t {
                Trigger::And(inner) => flat.extend(inner.triggers),
                other => flat.push(other),
            }
        }
        Ok(Self { triggers: flat })
    }
}

#[derive(Clone)]
pub struct Or {
    pub triggers: Vec<Trigger>,
}

impl Or {
    pub fn new(triggers: Vec<Trigger>) -> Result<Self, String> {
        if triggers.len() < 2 {
            return Err("Or requires at least 2 condition triggers".into());
        }
        let mut flat = Vec::with_capacity(triggers.len());
        for t in triggers {
            if !t.is_condition() {
                return Err("Telecommand, Completion, and FDIRTriggered cannot be combined with boolean operators".into());
            }
            match t {
                Trigger::Or(inner) => flat.extend(inner.triggers),
                other => flat.push(other),
            }
        }
        Ok(Self { triggers: flat })
    }
}

#[derive(Clone)]
pub struct Not {
    pub trigger: Box<Trigger>,
}

impl Not {
    pub fn new(trigger: Trigger) -> Result<Self, String> {
        Ok(Self {
            trigger: boxed_condition(trigger)?,
        })
    }
}

/// True only when the enclosed condition has no definite result on this tick.
#[derive(Clone)]
pub struct Unavailable {
    pub trigger: Box<Trigger>,
}

impl Unavailable {
    pub fn new(trigger: Trigger) -> Result<Self, String> {
        Ok(Self {
            trigger: boxed_condition(trigger)?,
        })
    }
}

fn boxed_condition(trigger: Trigger) -> Result<Box<Trigger>, String> {
    if !trigger.is_condition() {
        return Err(
            "Telecommand, Completion, and FDIRTriggered cannot be combined with boolean operators"
                .into(),
        );
    }
    Ok(Box::new(trigger))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThresholdTrigger {
    pub threshold: f64,
}

impl ThresholdTrigger {
    pub fn new(threshold: f64, name: &str) -> Result<Self, String> {
        if !threshold.is_finite() || threshold < 0.0 {
            return Err(format!("{name} threshold must be finite and nonnegative"));
        }
        Ok(Self { threshold })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InEclipse {
    pub negate: bool,
}

impl InEclipse {
    pub fn new(negate: bool) -> Self {
        Self { negate }
    }

    pub fn inverted(&self) -> Self {
        Self {
            negate: !self.negate,
        }
    }
}

#[derive(Clone)]
pub struct HoldFor {
    pub trigger: Box<Trigger>,
    pub duration: f64,
}

impl HoldFor {
    pub fn new(trigger: Trigger, duration: f64) -> Result<Self, String> {
        if !trigger.is_condition() {
            return Err("Telecommand, Completion, and FDIRTriggered cannot be used inside HoldFor".into());
        }
        if !duration.is_finite() || duration <= 0.0 {
            return Err("duration must be finite and positive seconds".into());
        }
        Ok(Self {
            trigger: Box::new(trigger),
            duration,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MissionTimeAfter {
    pub time_s: f64,
}

impl MissionTimeAfter {
    pub fn new(time_s: f64) -> Result<Self, String> {
        if !time_s.is_finite() || time_s < 0.0 {
            return Err("time_s must be finite and nonnegative seconds".into());
        }
        Ok(Self { time_s })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
/// Latitude and longitude are in degrees. alt_km is height above the WGS84 ellipsoid in km.
pub struct GroundStationElevationAbove {
    pub lat: f64,
    pub lon: f64,
    pub alt_km: f64,
    pub min_el_deg: f64,
    pub negate: bool,
}

impl GroundStationElevationAbove {
    pub fn new(
        lat: f64,
        lon: f64,
        alt_km: f64,
        min_el_deg: f64,
        negate: bool,
    ) -> Result<Self, String> {
        if !lat.is_finite() || !lon.is_finite() || !alt_km.is_finite() || !min_el_deg.is_finite() {
            return Err("GroundStationElevationAbove parameters must be finite".into());
        }
        if !(-90.0..=90.0).contains(&lat) {
            return Err("latitude must be between -90 and 90 degrees".into());
        }
        if !(-180.0..=180.0).contains(&lon) {
            return Err("longitude must be between -180 and 180 degrees".into());
        }
        if !(0.0..90.0).contains(&min_el_deg) {
            return Err("min_el_deg must be in [0, 90)".into());
        }
        Ok(Self {
            lat,
            lon,
            alt_km,
            min_el_deg,
            negate,
        })
    }

    pub fn inverted(&self) -> Self {
        Self {
            lat: self.lat,
            lon: self.lon,
            alt_km: self.alt_km,
            min_el_deg: self.min_el_deg,
            negate: !self.negate,
        }
    }
}

fn validate_sun_args(boresight: [f64; 3], deg: f64, name: &str) -> Result<(), String> {
    if !boresight.iter().all(|v| v.is_finite()) {
        return Err(format!("{name} boresight must be 3 finite numbers"));
    }
    let n2 = boresight[0] * boresight[0]
        + boresight[1] * boresight[1]
        + boresight[2] * boresight[2];
    if n2 <= 0.0 {
        return Err(format!("{name} boresight must be nonzero"));
    }
    if !deg.is_finite() || !(0.0..=180.0).contains(&deg) {
        return Err(format!("{name} angle must be in [0, 180] degrees"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunAngleBelow {
    pub boresight: [f64; 3],
    pub max_deg: f64,
}

impl SunAngleBelow {
    pub fn new(boresight: [f64; 3], max_deg: f64) -> Result<Self, String> {
        validate_sun_args(boresight, max_deg, "SunAngleBelow")?;
        Ok(Self { boresight, max_deg })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SunAngleAbove {
    pub boresight: [f64; 3],
    pub min_deg: f64,
}

impl SunAngleAbove {
    pub fn new(boresight: [f64; 3], min_deg: f64) -> Result<Self, String> {
        validate_sun_args(boresight, min_deg, "SunAngleAbove")?;
        Ok(Self { boresight, min_deg })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EstimatorValid {
    pub negate: bool,
}

impl EstimatorValid {
    pub fn new(negate: bool) -> Self {
        Self { negate }
    }

    pub fn inverted(&self) -> Self {
        Self {
            negate: !self.negate,
        }
    }
}

/// True after loss or a numerical failure until a solution is validated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EstimatorFailed {
    pub negate: bool,
}

impl EstimatorFailed {
    pub fn new(negate: bool) -> Self {
        Self { negate }
    }

    pub fn inverted(&self) -> Self {
        Self {
            negate: !self.negate,
        }
    }
}

#[derive(Clone, Default)]
pub struct ModeBindings {
    pub adcs: Option<ADCSBinding>,
    pub sensors: Option<HardwareMaskSpec>,
    pub actuators: Option<HardwareMaskSpec>,
}

#[derive(Clone)]
pub struct Mode {
    pub name: String,
    pub submodes: Vec<Mode>,
    pub initial_submode: Option<String>,
    pub duration: Option<f64>,
    pub auto_target: Option<String>,
    pub bindings: ModeBindings,
}

impl Mode {
    pub fn new(
        name: String,
        submodes: Vec<Mode>,
        initial_submode: Option<String>,
        duration: Option<f64>,
        auto_target: Option<String>,
        bindings: ModeBindings,
    ) -> Result<Self, String> {
        if name.is_empty() || name.contains('.') || name.contains('*') {
            return Err(format!("invalid mode name: {name:?}"));
        }
        if let Some(d) = duration {
            if !d.is_finite() || d <= 0.0 {
                return Err("mode duration must be finite and positive seconds".into());
            }
        }
        let mut init_sub = initial_submode;
        if !submodes.is_empty() {
            let mut seen = HashSet::new();
            for sub in &submodes {
                if !seen.insert(sub.name.clone()) {
                    return Err(format!("duplicate submode names in {name:?}"));
                }
            }
            if init_sub.is_none() {
                init_sub = Some(submodes[0].name.clone());
            } else if let Some(ref s) = init_sub {
                if !seen.contains(s) {
                    return Err(format!("initial_submode {s:?} not in {name:?}"));
                }
            }
        } else if init_sub.is_some() {
            return Err("initial_submode requires submodes".into());
        }

        Ok(Self {
            name,
            submodes,
            initial_submode: init_sub,
            duration,
            auto_target,
            bindings,
        })
    }
}

#[derive(Clone)]
pub struct Transition {
    pub source: String,
    pub target: String,
    pub trigger: Trigger,
    pub priority: i32,
}

impl Transition {
    pub fn new(
        source: String,
        target: String,
        trigger: Trigger,
        priority: i32,
    ) -> Result<Self, String> {
        if source.is_empty() || target.is_empty() {
            return Err("transition source and target must be nonempty".into());
        }
        Ok(Self {
            source,
            target,
            trigger,
            priority,
        })
    }
}

pub type TimelineEntry = (f64, String, Option<Arc<dyn Goal + Send + Sync>>);

#[derive(Clone)]
pub struct StateMachine {
    pub initial: String,
    pub modes: Vec<Mode>,
    pub transitions: Vec<Transition>,
    pub timeline: Vec<TimelineEntry>,
}

impl StateMachine {
    pub fn new(
        initial: String,
        modes: Vec<Mode>,
        transitions: Vec<Transition>,
        timeline: Vec<TimelineEntry>,
    ) -> Result<Self, String> {
        if modes.is_empty() {
            return Err("StateMachine requires at least one Mode".into());
        }
        let mut seen = HashSet::new();
        for m in &modes {
            if !seen.insert(m.name.clone()) {
                return Err("duplicate top-level mode names".into());
            }
        }
        if initial.is_empty() {
            return Err("initial mode must be nonempty".into());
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
            initial,
            modes,
            transitions,
            timeline,
        })
    }
}
