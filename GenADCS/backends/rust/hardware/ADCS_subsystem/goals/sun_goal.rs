use std::path::{Path, PathBuf};
use std::sync::Arc;

use ephemeris_native::NativeEphemeris;

use super::goal::{Goal, GoalReference};
use super::orbit_goal_base::{orbit_reference, validate_boresight, OrbitMode};

/// Default workspace path to the bundled DE421 SPK kernel.
pub fn default_de421_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../../kernels/environment/ephemeris/de421/de421.bsp")
}

/// Point body +Z toward the Sun using the configured DE421 ephemeris.
pub struct SunGoal {
    ephemeris: Arc<NativeEphemeris>,
    boresight: [f64; 3],
    constrain_roll: bool,
    orbit_normal_roll: bool,
}

impl SunGoal {
    pub fn new() -> Result<Self, String> {
        Self::from_path(&default_de421_path())
    }

    pub fn from_path(path: &Path) -> Result<Self, String> {
        let ephemeris = Arc::new(NativeEphemeris::from_path(path)?);
        Ok(Self {
            ephemeris,
            boresight: [0.0, 0.0, 1.0],
            constrain_roll: false,
            orbit_normal_roll: false,
        })
    }

    pub fn from_ephemeris(ephemeris: Arc<NativeEphemeris>) -> Self {
        Self {
            ephemeris,
            boresight: [0.0, 0.0, 1.0],
            constrain_roll: false,
            orbit_normal_roll: false,
        }
    }

    pub fn from_ephemeris_with_boresight(
        ephemeris: Arc<NativeEphemeris>,
        boresight: Option<[f64; 3]>,
    ) -> Result<Self, String> {
        Self::from_ephemeris_with_options(ephemeris, boresight, false)
    }

    pub fn from_ephemeris_with_options(
        ephemeris: Arc<NativeEphemeris>,
        boresight: Option<[f64; 3]>,
        constrain_roll: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            ephemeris,
            boresight: validate_boresight(boresight)?,
            constrain_roll,
            orbit_normal_roll: false,
        })
    }

    pub fn with_boresight(boresight: Option<[f64; 3]>) -> Result<Self, String> {
        Self::with_options(boresight, false)
    }

    pub fn with_options(
        boresight: Option<[f64; 3]>,
        constrain_roll: bool,
    ) -> Result<Self, String> {
        let ephemeris = Arc::new(NativeEphemeris::from_path(&default_de421_path())?);
        Self::from_ephemeris_with_options(ephemeris, boresight, constrain_roll)
    }

    pub fn with_roll_reference(mut self, reference: &str) -> Result<Self, String> {
        self.orbit_normal_roll = match reference {
            "along_track" => false,
            "orbit_normal" if self.constrain_roll => true,
            "orbit_normal" => return Err("orbit_normal requires constrain_roll=True".into()),
            _ => return Err("roll_reference must be 'along_track' or 'orbit_normal'".into()),
        };
        Ok(self)
    }

    pub fn roll_reference(&self) -> &'static str {
        if self.orbit_normal_roll {
            "orbit_normal"
        } else {
            "along_track"
        }
    }

    pub fn boresight(&self) -> [f64; 3] {
        self.boresight
    }

    pub fn constrain_roll(&self) -> bool {
        self.constrain_roll
    }
}

impl Goal for SunGoal {
    fn rate_requires_attitude(&self) -> bool {
        !self.constrain_roll()
    }

    fn pointing_axis(&self) -> [f64; 3] {
        self.boresight()
    }

    fn reference(&self, state: &[f64], epoch_jd: f64, mu: f64) -> Result<GoalReference, String> {
        orbit_reference(
            state,
            epoch_jd,
            mu,
            OrbitMode::Sun {
                orbit_normal_roll: self.orbit_normal_roll,
            },
            Some(&self.ephemeris),
            self.boresight,
            self.constrain_roll,
        )
    }
}
