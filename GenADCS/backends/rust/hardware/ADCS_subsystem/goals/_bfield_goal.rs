//! Magnetic-field pointing goals: BFieldGoal, AntiBFieldGoal, PerpBFieldGoal.
//!
//! Body +Z (or a custom boresight) points along `B_hat`, `-B_hat` or
//! `unit(B_hat x v_hat)` (falling back to `B_hat x e_x`, then `B_hat x e_y`,
//! below `PERP_FALLBACK_TOLERANCE`). Body +X follows the
//! along-track direction projected normal to the pointing axis, or the radial
//! direction when they are parallel (the SunGoal rule). The reference rate is
//! the exact body rate of that frame, with `dB/dt` from a central difference of
//! the field model over `FIELD_RATE_STEP_S` seconds along the two-body arc.

use std::sync::{Arc, OnceLock};

use crate::runtime_codes::{MAGNETIC_CHAOS8, MAGNETIC_IGRF14, MAGNETIC_WMM};

use magnetic_native::NativeMagneticField;

use super::goal::{
    validate_reference_state, vec_add, vec_cross, vec_dot, vec_norm, vec_scale, vec_sub,
    GoalReference,
};
use super::orbit_goal_base::{orbit_axes, pointing_reference, unit_rate, validate_boresight};

/// Half-width in seconds of the central difference that gives `dB/dt`.
pub const FIELD_RATE_STEP_S: f64 = 1.0;
/// Norm below which `B_hat x v_hat` falls back to a fixed inertial axis.
pub const PERP_FALLBACK_TOLERANCE: f64 = 1e-6;
const SECONDS_PER_DAY: f64 = 86400.0;

/// Error for a magnetic-field goal evaluated without a field model.
pub const MISSING_FIELD_MODEL: &str = "BFieldGoal, AntiBFieldGoal and PerpBFieldGoal require \
     environment.magnetic_field (IGRF14, CHAOS8 or WMM)";

/// Pointing direction built from the local magnetic field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagneticFieldGoalMode {
    /// `B / |B|` (BFieldGoal).
    Along,
    /// `-B / |B|` (AntiBFieldGoal).
    Against,
    /// `unit(B_hat x v_hat)` (PerpBFieldGoal).
    Perpendicular,
}

/// Inertial magnetic field model used by the goals.
pub trait GoalFieldModel: Send + Sync {
    /// Field in tesla at an inertial position [m] and UTC Julian date.
    fn field_inertial_tesla(&self, position: [f64; 3], epoch_jd: f64) -> Result<[f64; 3], String>;
}

impl GoalFieldModel for NativeMagneticField {
    fn field_inertial_tesla(&self, position: [f64; 3], epoch_jd: f64) -> Result<[f64; 3], String> {
        NativeMagneticField::field_inertial_tesla(self, position, epoch_jd)
    }
}

/// Process-wide field model for `magnetic_kind` (1 IGRF14, 2 CHAOS8, 3 WMM), built
/// once and shared by every goal that needs it.
pub fn shared_field_model(
    magnetic_kind: i32,
    include_static: bool,
) -> Result<Arc<dyn GoalFieldModel>, String> {
    static IGRF: OnceLock<Arc<NativeMagneticField>> = OnceLock::new();
    static CHAOS: OnceLock<Arc<NativeMagneticField>> = OnceLock::new();
    static CHAOS_STATIC: OnceLock<Arc<NativeMagneticField>> = OnceLock::new();
    static WMM: OnceLock<Arc<NativeMagneticField>> = OnceLock::new();
    let (cell, build): (
        &OnceLock<Arc<NativeMagneticField>>,
        fn(bool) -> Result<NativeMagneticField, String>,
    ) = match magnetic_kind {
        MAGNETIC_IGRF14 => (&IGRF, |_| NativeMagneticField::igrf14()),
        MAGNETIC_CHAOS8 if include_static => (&CHAOS_STATIC, NativeMagneticField::chaos8),
        MAGNETIC_CHAOS8 => (&CHAOS, NativeMagneticField::chaos8),
        MAGNETIC_WMM => (&WMM, |_| NativeMagneticField::wmm()),
        _ => return Err(MISSING_FIELD_MODEL.to_string()),
    };
    if let Some(model) = cell.get() {
        return Ok(model.clone());
    }
    let model = Arc::new(build(include_static)?);
    let _ = cell.set(model);
    Ok(cell.get().expect("field model was just set").clone())
}

/// Reference for a given inertial field `b_eci` [T] and its rate [T/s].
pub fn bfield_reference(
    state: &[f64],
    b_eci: [f64; 3],
    b_dot_eci: [f64; 3],
    mode: MagneticFieldGoalMode,
    boresight: [f64; 3],
    mu: f64,
    constrain_roll: bool,
) -> Result<GoalReference, String> {
    validate_reference_state(state)?;
    let position = [state[7], state[8], state[9]];
    let velocity = [state[10], state[11], state[12]];
    let axes = orbit_axes(position, velocity, mu)?;
    if !b_eci.iter().chain(b_dot_eci.iter()).all(|v| v.is_finite()) {
        return Err("magnetic field vector must be finite".into());
    }
    if vec_norm(b_eci) <= 0.0 {
        return Err("magnetic field vector must be nonzero".into());
    }
    let (b_hat, b_hat_dot) = unit_rate(b_eci, b_dot_eci)?;
    let (z, z_dot) = match mode {
        MagneticFieldGoalMode::Along => (b_hat, b_hat_dot),
        MagneticFieldGoalMode::Against => (vec_scale(b_hat, -1.0), vec_scale(b_hat_dot, -1.0)),
        MagneticFieldGoalMode::Perpendicular => {
            let (v_hat, v_hat_dot) = unit_rate(velocity, axes.acceleration)?;
            let mut perp = vec_cross(b_hat, v_hat);
            let mut perp_dot = vec_add(vec_cross(b_hat_dot, v_hat), vec_cross(b_hat, v_hat_dot));
            if vec_norm(perp) < PERP_FALLBACK_TOLERANCE {
                let mut axis = [1.0, 0.0, 0.0];
                perp = vec_cross(b_hat, axis);
                perp_dot = vec_cross(b_hat_dot, axis);
                if vec_norm(perp) < PERP_FALLBACK_TOLERANCE {
                    axis = [0.0, 1.0, 0.0];
                    perp = vec_cross(b_hat, axis);
                    perp_dot = vec_cross(b_hat_dot, axis);
                }
            }
            unit_rate(perp, perp_dot)?
        }
    };
    let tangent_normal_to_z = vec_sub(axes.tangent, vec_scale(z, vec_dot(axes.tangent, z)));
    let (x_raw, x_dot_raw) = if vec_norm(tangent_normal_to_z) < 1e-10 {
        (axes.radial, axes.radial_dot)
    } else {
        (axes.tangent, axes.tangent_dot)
    };
    pointing_reference(state, z, z_dot, x_raw, x_dot_raw, boresight, constrain_roll)
}

/// Field at the spacecraft and its rate along the two-body arc, by a central
/// difference over `FIELD_RATE_STEP_S` seconds.
pub fn field_and_rate(
    model: &dyn GoalFieldModel,
    position: [f64; 3],
    velocity: [f64; 3],
    epoch_jd: f64,
    mu: f64,
) -> Result<([f64; 3], [f64; 3]), String> {
    let radius = vec_norm(position);
    if radius <= 0.0 {
        return Err("orbital frame is undefined at zero position".into());
    }
    let acceleration = vec_scale(position, -mu / radius.powi(3));
    let h = FIELD_RATE_STEP_S;
    let step = vec_scale(velocity, h);
    let bend = vec_scale(acceleration, 0.5 * h * h);
    let dt_days = h / SECONDS_PER_DAY;
    let b = model.field_inertial_tesla(position, epoch_jd)?;
    let b_plus =
        model.field_inertial_tesla(vec_add(vec_add(position, step), bend), epoch_jd + dt_days)?;
    let b_minus =
        model.field_inertial_tesla(vec_add(vec_sub(position, step), bend), epoch_jd - dt_days)?;
    Ok((b, vec_scale(vec_sub(b_plus, b_minus), 1.0 / (2.0 * h))))
}

/// Shared state of the three goals: mode, boresight, roll rule and the bound
/// field model.
///
/// The field model is bound once (at construction or by the propagator through
/// `Goal::bind_magnetic_field`); an unbound goal returns an error.
pub struct MagneticFieldGoal {
    mode: MagneticFieldGoalMode,
    boresight: [f64; 3],
    constrain_roll: bool,
    field: OnceLock<Arc<dyn GoalFieldModel>>,
}

impl MagneticFieldGoal {
    pub(super) fn new(
        mode: MagneticFieldGoalMode,
        boresight: Option<[f64; 3]>,
        constrain_roll: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            mode,
            boresight: validate_boresight(boresight)?,
            constrain_roll,
            field: OnceLock::new(),
        })
    }

    pub fn mode(&self) -> MagneticFieldGoalMode {
        self.mode
    }

    pub fn boresight(&self) -> [f64; 3] {
        self.boresight
    }

    /// Whether roll is fixed by the orbit tangent (true) or left free by a
    /// shortest-arc rotation from the current attitude (false, the default).
    pub fn constrain_roll(&self) -> bool {
        self.constrain_roll
    }

    /// Whether a field model is bound.
    pub fn has_field_model(&self) -> bool {
        self.field.get().is_some()
    }

    /// Reference using an explicit field model (ignores the bound one).
    pub fn reference_with(
        &self,
        model: &dyn GoalFieldModel,
        state: &[f64],
        epoch_jd: f64,
        mu: f64,
    ) -> Result<GoalReference, String> {
        if !epoch_jd.is_finite() {
            return Err("epoch_jd must be finite".into());
        }
        validate_reference_state(state)?;
        let position = [state[7], state[8], state[9]];
        let velocity = [state[10], state[11], state[12]];
        let (b, b_dot) = field_and_rate(model, position, velocity, epoch_jd, mu)?;
        bfield_reference(
            state,
            b,
            b_dot,
            self.mode,
            self.boresight,
            mu,
            self.constrain_roll,
        )
    }

    pub(super) fn bind(&self, field: &Arc<dyn GoalFieldModel>) {
        let _ = self.field.set(field.clone());
    }

    pub(super) fn reference(
        &self,
        state: &[f64],
        epoch_jd: f64,
        mu: f64,
    ) -> Result<GoalReference, String> {
        let model = self
            .field
            .get()
            .ok_or_else(|| MISSING_FIELD_MODEL.to_string())?;
        self.reference_with(model.as_ref(), state, epoch_jd, mu)
    }
}

macro_rules! define_magnetic_field_goal {
    ($name:ident, $mode:expr, $doc:literal) => {
        #[doc = $doc]
        pub struct $name {
            base: super::bfield_goal_base::MagneticFieldGoal,
        }

        impl $name {
            /// Goal with no field model bound yet (the propagator binds one).
            pub fn with_boresight(boresight: Option<[f64; 3]>) -> Result<Self, String> {
                Self::with_options(boresight, false)
            }

            /// Goal with a boresight and roll rule, no field model bound yet.
            pub fn with_options(
                boresight: Option<[f64; 3]>,
                constrain_roll: bool,
            ) -> Result<Self, String> {
                Ok(Self {
                    base: super::bfield_goal_base::MagneticFieldGoal::new(
                        $mode,
                        boresight,
                        constrain_roll,
                    )?,
                })
            }

            /// Goal bound to `field`.
            pub fn with_field(
                field: std::sync::Arc<dyn super::bfield_goal_base::GoalFieldModel>,
                boresight: Option<[f64; 3]>,
            ) -> Result<Self, String> {
                let goal = Self::with_boresight(boresight)?;
                goal.base.bind(&field);
                Ok(goal)
            }
        }

        impl std::ops::Deref for $name {
            type Target = super::bfield_goal_base::MagneticFieldGoal;

            fn deref(&self) -> &Self::Target {
                &self.base
            }
        }

        impl super::goal::Goal for $name {
            fn rate_requires_attitude(&self) -> bool {
                !self.constrain_roll()
            }

            fn pointing_axis(&self) -> [f64; 3] {
                self.base.boresight()
            }

            fn reference(
                &self,
                state: &[f64],
                epoch_jd: f64,
                mu: f64,
            ) -> Result<super::goal::GoalReference, String> {
                self.base.reference(state, epoch_jd, mu)
            }

            fn bind_magnetic_field(
                &self,
                field: &std::sync::Arc<dyn super::bfield_goal_base::GoalFieldModel>,
            ) {
                self.base.bind(field);
            }

            fn requires_magnetic_field(&self) -> bool {
                true
            }
        }
    };
}

pub(super) use define_magnetic_field_goal;
