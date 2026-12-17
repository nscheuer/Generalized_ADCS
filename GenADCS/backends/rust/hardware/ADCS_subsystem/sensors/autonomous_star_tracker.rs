//! Rust-native autonomous star tracker.
use super::kernels::MeasurementNoise;
use super::noise_stream::NoiseStream;
use super::{kernels, Sensor};
use star_catalogue_native::{StarCatalogue, STAR_EARTH_RADIUS_M};
use std::sync::Arc;

pub struct AutonomousStarTracker {
    pub(super) noise_stream: NoiseStream,
    pub sensor: Sensor,
    pub noise_cholesky: [[f64; 3]; 3],
    pub fov_half_angle: f64,
    /// Clearance in radians beyond Earth's apparent disk; 0 rejects the disk.
    pub earth_limb_margin: f64,
    /// Star-field gates (all off by default): at least `min_stars`
    /// catalogue stars within `star_fov_half_angle` of +Z and outside the
    /// Earth and Moon discs, and a Moon exclusion cone around +Z. Exclusion
    /// cones and star counts follow Liebe (2002), IEEE TAES 38(2).
    pub min_stars: usize,
    pub star_fov_half_angle: f64,
    pub moon_exclusion_half_angle: f64,
    pub star_catalogue: Option<Arc<StarCatalogue>>,
}

impl AutonomousStarTracker {
    /// Select the device seed and restart only the measurement counter.
    /// Use distinct seeds for independent streams. Simulation draws are unaffected.
    pub fn reset_noise_seed(&mut self, seed: u64) {
        self.noise_stream.reset(seed);
    }

    pub fn new(
        position: &[f64],
        orientation: &[f64],
        misalignment: &[f64],
        saturation_value: f64,
        noise: &[Vec<f64>],
        bias: &[f64],
        fov_half_angle: f64,
    ) -> Result<Self, &'static str> {
        if !fov_half_angle.is_finite()
            || fov_half_angle <= 0.
            || fov_half_angle > std::f64::consts::PI
        {
            return Err("fov_half_angle must be in (0, pi]");
        }
        let sensor = Sensor::new(
            position,
            orientation,
            misalignment,
            saturation_value,
            noise,
            bias,
        )?;
        let l = cholesky(sensor.noise)?;
        Ok(Self {
            noise_stream: NoiseStream::new(super::noise_stream::AUTONOMOUS_STAR_TRACKER),
            sensor,
            noise_cholesky: l,
            fov_half_angle,
            min_stars: 0,
            star_fov_half_angle: 10f64.to_radians(),
            moon_exclusion_half_angle: 0.0,
            star_catalogue: None,
            earth_limb_margin: 0.,
        })
    }
    /// Set the clearance in radians beyond Earth's apparent disk (default 0).
    pub fn with_earth_limb_margin(mut self, margin: f64) -> Result<Self, &'static str> {
        if !(0.0..=std::f64::consts::PI).contains(&margin) {
            return Err("earth_limb_margin must be in [0, pi]");
        }
        self.earth_limb_margin = margin;
        Ok(self)
    }
    /// Set the star-field gates. A missing catalogue with `min_stars > 0`
    /// uses the 30-star default catalogue.
    pub fn set_star_gates(
        &mut self,
        min_stars: usize,
        star_fov_half_angle: f64,
        star_catalogue: Option<Arc<StarCatalogue>>,
        moon_exclusion_half_angle: f64,
    ) -> Result<(), &'static str> {
        let pi = std::f64::consts::PI;
        if !star_fov_half_angle.is_finite() || star_fov_half_angle <= 0. || star_fov_half_angle > pi {
            return Err("star_fov_half_angle must be in (0, pi]");
        }
        if !moon_exclusion_half_angle.is_finite()
            || !(0.0..=pi).contains(&moon_exclusion_half_angle)
        {
            return Err("moon_exclusion_half_angle must be in [0, pi]");
        }
        self.min_stars = min_stars;
        self.star_fov_half_angle = star_fov_half_angle;
        self.moon_exclusion_half_angle = moon_exclusion_half_angle;
        self.star_catalogue = match star_catalogue {
            None if min_stars > 0 => Some(Arc::new(StarCatalogue::default_catalogue())),
            other => other,
        };
        Ok(())
    }
    pub fn needs_moon(&self) -> bool {
        self.min_stars > 0 || self.moon_exclusion_half_angle > 0.0
    }
    /// Inertial direction of the tracker's +Z axis at `attitude`.
    pub fn boresight_inertial(&self, attitude: [f64; 4]) -> [f64; 3] {
        boresight_inertial(attitude, self.sensor.orientation, self.sensor.misalignment)
    }
    pub fn noiseless_biasfree_measurement(&self, attitude: [f64; 4]) -> [f64; 4] {
        kernels::star_tracker_measurement(
            attitude,
            self.sensor.orientation,
            self.sensor.misalignment,
            self.noise_cholesky,
            MeasurementNoise::Off,
        )
    }
    pub fn noiseless_biased_measurement(&self, attitude: [f64; 4]) -> [f64; 4] {
        self.noiseless_biasfree_measurement(attitude)
    }
    pub fn noisy_biasfree_measurement(&self, attitude: [f64; 4]) -> [f64; 4] {
        kernels::star_tracker_measurement(
            attitude,
            self.sensor.orientation,
            self.sensor.misalignment,
            self.noise_cholesky,
            MeasurementNoise::Draw(self.noise_stream.next()),
        )
    }
    pub fn noisy_biased_measurement(&self, attitude: [f64; 4]) -> [f64; 4] {
        self.noisy_biasfree_measurement(attitude)
    }
    pub fn residual(&self, measured: [f64; 4], estimated: [f64; 4]) -> [f64; 3] {
        kernels::star_tracker_residual(measured, estimated)
    }
    pub fn jacobian_relative_quaternion(&self) -> [[f64; 3]; 3] {
        [[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]]
    }
    pub fn jacobian_relative_mrp(&self, d: [f64; 3]) -> [[f64; 3]; 3] {
        kernels::star_tracker_mrp_jacobian(d)
    }
    pub fn jacobian_relative_angle_vector(&self, d: [f64; 3]) -> [[f64; 3]; 3] {
        let a2 = d.iter().map(|x| x * x).sum::<f64>();
        let angle = a2.sqrt();
        let a = if angle < 1e-7 {
            1. - a2 / 24.
        } else {
            2. * (angle / 2.).sin() / angle
        };
        let b = if angle < 1e-7 {
            -1. / 12. + a2 / 480.
        } else {
            (angle / 2.).cos() / a2 - 2. * (angle / 2.).sin() / (angle * a2)
        };
        std::array::from_fn(|i| {
            std::array::from_fn(|j| (if i == j { a } else { 0. }) + b * d[i] * d[j])
        })
    }
    pub fn availability(
        &self,
        attitude: Option<[f64; 4]>,
        earth: Option<[f64; 3]>,
        sun: Option<[f64; 3]>,
    ) -> bool {
        self.availability_with_stars(attitude, earth, sun, None, None, STAR_EARTH_RADIUS_M)
    }
    /// `availability` plus the star-field gates: `moon` points from the
    /// spacecraft to the Moon [m], `position` is the spacecraft [m].
    pub fn availability_with_stars(
        &self,
        attitude: Option<[f64; 4]>,
        earth: Option<[f64; 3]>,
        sun: Option<[f64; 3]>,
        moon: Option<[f64; 3]>,
        position: Option<[f64; 3]>,
        earth_radius: f64,
    ) -> bool {
        if !self.sensor.enabled {
            return false;
        }
        let Some(q) = attitude else { return true };
        if !kernels::star_tracker_available(
            earth,
            sun,
            q,
            self.sensor.orientation,
            self.sensor.misalignment,
            self.fov_half_angle,
            self.earth_limb_margin,
        ) {
            return false;
        }
        if let Some(m) = moon {
            if self.moon_exclusion_half_angle > 0.0
                && in_forward_cone(
                    kernels::rotate_inertial_to_sensor(
                        m,
                        q,
                        self.sensor.orientation,
                        self.sensor.misalignment,
                    ),
                    self.moon_exclusion_half_angle,
                )
            {
                return false;
            }
        }
        if self.min_stars > 0 {
            if let Some(catalogue) = &self.star_catalogue {
                let count = catalogue.count_visible_stars(
                    self.boresight_inertial(q),
                    self.star_fov_half_angle,
                    position.unwrap_or([0.0; 3]),
                    earth_radius,
                    moon.unwrap_or([0.0; 3]),
                    self.min_stars,
                );
                if count < self.min_stars {
                    return false;
                }
            }
        }
        true
    }
    pub fn fisher_information_matrix(&self) -> [[f64; 3]; 3] {
        if !self.sensor.enabled {
            return [[0.; 3]; 3];
        }
        kernels::star_tracker_information(
            self.sensor.noise,
            self.sensor.orientation,
            self.sensor.misalignment,
        )
    }
}
/// Inertial direction of a sensor's +Z axis: the third row of the
/// inertial-to-sensor rotation.
pub fn boresight_inertial(attitude: [f64; 4], orientation: [f64; 4], misalignment: [f64; 4]) -> [f64; 3] {
    std::array::from_fn(|j| {
        let mut unit = [0.0; 3];
        unit[j] = 1.0;
        kernels::rotate_inertial_to_sensor(unit, attitude, orientation, misalignment)[2]
    })
}
/// Whether a sensor-frame vector lies strictly inside the +Z cone.
pub fn in_forward_cone(v: [f64; 3], half_angle: f64) -> bool {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) > 0.0
        && (v[0] * v[0] + v[1] * v[1]).sqrt().atan2(v[2]) < half_angle
}
fn cholesky(a: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3], &'static str> {
    let mut l = [[0.; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let mut x = a[i][j];
            for k in 0..j {
                x -= l[i][k] * l[j][k]
            }
            if i == j {
                if !x.is_finite() || x <= 0. {
                    return Err("noise covariance must be positive definite");
                }
                l[i][j] = x.sqrt()
            } else {
                l[i][j] = x / l[j][j]
            }
        }
    }
    Ok(l)
}
