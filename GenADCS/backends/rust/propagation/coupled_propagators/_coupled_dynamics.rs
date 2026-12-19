use math_native::{cross3, dot3, transpose3};
fn vec3(a: &[f64]) -> [f64; 3] {
    [a[0], a[1], a[2]]
}
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn mv3(a: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot3(a[0], v), dot3(a[1], v), dot3(a[2], v)]
}
fn rotation(q: &[f64]) -> [[f64; 3]; 3] {
    let (w, x, y, z) = (q[0], q[1], q[2], q[3]);
    [
        [
            w * w + x * x - y * y - z * z,
            2. * (x * y - w * z),
            2. * (x * z + w * y),
        ],
        [
            2. * (x * y + w * z),
            w * w - x * x + y * y - z * z,
            2. * (y * z - w * x),
        ],
        [
            2. * (x * z - w * y),
            2. * (y * z + w * x),
            w * w - x * x - y * y + z * z,
        ],
    ]
}
pub fn normalize_q(y: &mut [f64]) -> Result<(), String> {
    if y.len() < 4 {
        return Err("state must contain a quaternion".to_owned());
    }
    let n = y[QUATERNION..RATES]
        .iter()
        .map(|x| x * x)
        .sum::<f64>()
        .sqrt();
    if n == 0. {
        return Err("quaternion must have nonzero norm".to_owned());
    }
    if !n.is_finite() {
        return Err("non-finite state: quaternion must be finite and have nonzero norm".to_owned());
    }
    for v in &mut y[QUATERNION..RATES] {
        *v /= n;
    }
    Ok(())
}
/// Constant torques and body-fixed forces: noise-free sums, one noise row per
/// noisy model, and the body torque and body force held over the current
/// plant step. The held values are cells so a shared runtime can be refreshed.
#[derive(Default)]
pub struct BodyDisturbances {
    pub torque_nominal: [f64; 3],
    pub force_nominal: [f64; 3],
    pub factors: Vec<[[f64; 3]; 3]>,
    /// Empty for covariance-only disturbances.
    pub profiles: Vec<body_disturbances::Profile>,
    pub arms: Vec<[f64; 3]>,
    pub is_force: Vec<bool>,
    pub streams: Vec<u32>,
    pub seed: u64,
    pub body_fixed_force: bool,
    pub torque_b: std::cell::Cell<[f64; 3]>,
    pub force_b: std::cell::Cell<[f64; 3]>,
}

impl BodyDisturbances {
    /// Draw the noise for plant step `tick` and hold it until the next call,
    /// so every stage of the step sees the same draw. Without noisy models
    /// nothing changes.
    pub fn refresh(&self, tick: u64) {
        if self.factors.is_empty() {
            return;
        }
        let mut torque = self.torque_nominal;
        let mut force = self.force_nominal;
        for k in 0..self.factors.len() {
            let draw = body_disturbances::body_load(
                [0.; 3],
                self.factors[k],
                self.seed,
                tick,
                self.streams[k],
                self.profiles.get(k),
            );
            if self.is_force[k] {
                force = add3(force, draw);
                torque = add3(torque, cross3(self.arms[k], draw));
            } else {
                torque = add3(torque, draw);
            }
        }
        self.torque_b.set(torque);
        self.force_b.set(force);
    }
}

pub struct Runtime {
    pub mu: f64,
    pub radius: f64,
    pub mass: f64,
    pub inertia: [[f64; 3]; 3],
    pub inverse_inertia: [[f64; 3]; 3],
    pub zonals: Vec<f64>,
    pub normals: Vec<[f64; 3]>,
    pub arms: Vec<[f64; 3]>,
    pub areas: Vec<f64>,
    pub drag_coefficients: Vec<f64>,
    pub optical_coefficients: Vec<[f64; 3]>,
    pub dipole: [f64; 3],
    pub drag_force: bool,
    pub drag_torque: bool,
    pub sentman: Option<SentmanDrag>,
    pub srp_force: bool,
    pub srp_torque: bool,
    pub gravity_gradient: bool,
    pub third_body: bool,
    /// NRLMSISE-00 indices; the default is the fixed 150/150/4 case.
    pub space_weather: atmosphere_native::SpaceWeatherIndices,
    /// Drag atmosphere (NRLMSISE-00 by default).
    pub atmosphere: atmosphere_native::NativeAtmosphere,
    pub ephemeris: Option<ephemeris_native::NativeEphemeris>,
    pub magnetic: Option<magnetic_native::NativeMagneticField>,
    pub wheel_axes: Vec<[f64; 3]>,
    pub wheel_inertias: Vec<f64>,
    pub inverse_bus_inertia: [[f64; 3]; 3],
    /// Applied wheel torques [N m] after plant torque limits.
    pub wheel_commands: Vec<f64>,
    pub wheel_max_momentum: Vec<f64>,
    pub mtq_axes: Vec<[f64; 3]>,
    pub mtq_max_dipole: Vec<f64>,
    /// Applied magnetorquer dipoles [A m^2] after plant dipole limits.
    pub dipole_commands: Vec<f64>,
    pub thruster_axes: Vec<[f64; 3]>,
    pub thruster_arms: Vec<[f64; 3]>,
    pub thruster_thrust: Vec<f64>,
    pub thruster_enabled: Vec<bool>,
    pub body_disturbances: BodyDisturbances,
}

impl Runtime {
    pub fn state_len(&self) -> usize {
        13 + self.wheel_commands.len()
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.mu.is_finite() || self.mu <= 0.0 || !self.radius.is_finite() || self.radius <= 0.0
        {
            return Err("mu and radius must be finite and positive".to_owned());
        }
        if !self.mass.is_finite() || self.mass <= 0.0 {
            return Err("mass must be finite and positive".to_owned());
        }
        if self.normals.len() != self.areas.len()
            || self.arms.len() != self.areas.len()
            || self.drag_coefficients.len() != self.areas.len()
            || self.optical_coefficients.len() != self.areas.len()
        {
            return Err("panel arrays must have matching lengths".to_owned());
        }
        if self.areas.iter().any(|v| !v.is_finite() || *v < 0.0)
            || self.drag_coefficients.iter().any(|v| !v.is_finite())
            || self.zonals.iter().any(|v| !v.is_finite())
            || self.normals.iter().flatten().any(|v| !v.is_finite())
            || self.arms.iter().flatten().any(|v| !v.is_finite())
            || self
                .optical_coefficients
                .iter()
                .flatten()
                .any(|v| !v.is_finite())
            || self.dipole.iter().any(|v| !v.is_finite())
            || self.inertia.iter().flatten().any(|v| !v.is_finite())
            || self
                .inverse_inertia
                .iter()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err(
                "runtime arrays must contain finite values and nonnegative areas".to_owned(),
            );
        }
        if let Some(sentman) = &self.sentman {
            sentman.parameters.validate()?;
        }
        if (self.srp_force || self.srp_torque || self.third_body) && self.ephemeris.is_none() {
            return Err("ephemeris is required for SRP and third-body models".to_owned());
        }
        if self.wheel_axes.len() != self.wheel_inertias.len()
            || self.wheel_axes.len() != self.wheel_commands.len()
            || self.wheel_axes.len() != self.wheel_max_momentum.len()
        {
            return Err("reaction wheel arrays must have matching lengths".to_owned());
        }
        if self.wheel_axes.iter().flatten().any(|v| !v.is_finite())
            || self
                .wheel_inertias
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0)
            || self
                .inverse_bus_inertia
                .iter()
                .flatten()
                .any(|v| !v.is_finite())
            || self.wheel_commands.iter().any(|v| !v.is_finite())
            || self
                .wheel_max_momentum
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(
                "reaction wheel parameters must be finite and inertias/limits positive".to_owned(),
            );
        }
        if self.thruster_axes.len() != self.thruster_arms.len()
            || self.thruster_axes.len() != self.thruster_thrust.len()
            || self.thruster_axes.len() != self.thruster_enabled.len()
        {
            return Err("thruster arrays must have matching lengths".to_owned());
        }
        if self.thruster_axes.iter().flatten().any(|v| !v.is_finite())
            || self.thruster_arms.iter().flatten().any(|v| !v.is_finite())
            || self
                .thruster_thrust
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err("thruster parameters must be finite and thrust nonnegative".to_owned());
        }
        let d = &self.body_disturbances;
        if d.arms.len() != d.factors.len()
            || d.is_force.len() != d.factors.len()
            || d.streams.len() != d.factors.len()
        {
            return Err("body disturbance arrays must have matching lengths".to_owned());
        }
        if d.torque_nominal
            .iter()
            .chain(&d.force_nominal)
            .any(|v| !v.is_finite())
            || d.factors.iter().flatten().flatten().any(|v| !v.is_finite())
            || d.arms.iter().flatten().any(|v| !v.is_finite())
        {
            return Err("body disturbance values must be finite".to_owned());
        }
        Ok(())
    }
}

/// Sentman drag in place of projected-area drag for the force, the torque
/// or both, with the shared gas-surface parameters.
#[derive(Clone, Copy, Debug)]
pub struct SentmanDrag {
    pub force: bool,
    pub torque: bool,
    pub parameters: sentman_kernel::SentmanParameters,
}

/// Keep wheel momentum states within their ADCS-defined limits.
///
/// Momentum clipped from a wheel goes to the body rate, so `J w + sum a h` is
/// unchanged.
pub fn project_wheel_momentum(y: &mut [f64], p: &Runtime) -> Result<(), String> {
    let expected = p.state_len();
    if y.len() != expected {
        return Err(format!("coupled state must contain {expected} values"));
    }
    let mut clipped = [0.; 3];
    for (wheel, &limit) in p.wheel_max_momentum.iter().enumerate() {
        let momentum = y[BASE_SIZE + wheel];
        if momentum > limit {
            y[BASE_SIZE + wheel] = limit;
        } else if momentum < -limit {
            y[BASE_SIZE + wheel] = -limit;
        }
        clipped = add3(
            clipped,
            scale3(p.wheel_axes[wheel], momentum - y[BASE_SIZE + wheel]),
        );
    }
    for (rate, delta) in y[RATES..POSITION]
        .iter_mut()
        .zip(mv3(p.inverse_inertia, clipped))
    {
        *rate += delta;
    }
    Ok(())
}

use dynamics_native::{
    drag_model::projected_area::projected_area_drag_with_rot,
    gravity_gradient_model::static_model::static_gravity_gradient_torque_with_rot,
    srp_model::projected_area_srp_with_rot,
};

/// Solar and lunar third-body acceleration at ``pos`` for inertial Sun and
/// Moon positions [m]; a free-falling accelerometer does not sense it.
fn lunisolar_acceleration(
    pos: [f64; 3],
    sun: [f64; 3],
    moon: [f64; 3],
) -> Result<[f64; 3], String> {
    dynamics_native::lunisolar_acceleration_native(
        pos,
        sun,
        moon,
        dynamics_native::SUN_MU_M3_S2,
        dynamics_native::MOON_MU_M3_S2,
    )
    .map_err(str::to_owned)
}

/// Third-body acceleration of a run with the third-body model, from the
/// run's ephemeris at ``jd``; zero without it.
pub fn third_body_acceleration(pos: [f64; 3], jd: f64, p: &Runtime) -> Result<[f64; 3], String> {
    if !p.third_body {
        return Ok([0.; 3]);
    }
    let tdb = magnetic_native::native_tdb_jd(jd).map_err(|error| error.to_string())?;
    let eph = p
        .ephemeris
        .as_ref()
        .ok_or_else(|| "third-body model requires an ephemeris".to_owned())?;
    let sun = scale3(
        eph.position_km(0, tdb).map_err(|error| error.to_string())?,
        1000.,
    );
    let moon = scale3(
        eph.position_km(2, tdb).map_err(|error| error.to_string())?,
        1000.,
    );
    lunisolar_acceleration(pos, sun, moon)
}

pub fn derivative_vec(y: &[f64], jd: f64, p: &Runtime) -> Result<Vec<f64>, String> {
    let mut dy = vec![0.; y.len()];
    derivative_into(y, jd, p, &mut dy)?;
    Ok(dy)
}

/// Write the state derivative into `dy`, without allocating.
pub fn derivative_into(y: &[f64], jd: f64, p: &Runtime, dy: &mut [f64]) -> Result<(), String> {
    derivative_from(y, jd, p, dy, y)
}

// RK4 approaches a new stop from the free side, even at the last stage.
// Only the switch uses the initial state. Gyroscopic terms use stage momentum.
fn derivative_from(
    y: &[f64],
    jd: f64,
    p: &Runtime,
    dy: &mut [f64],
    start: &[f64],
) -> Result<(), String> {
    derivative_with_force_policy(y, jd, p, dy, start, false)
}

fn derivative_with_force_policy(
    y: &[f64],
    jd: f64,
    p: &Runtime,
    dy: &mut [f64],
    start: &[f64],
    ignore_thruster_force: bool,
) -> Result<(), String> {
    let expected = p.state_len();
    if y.len() != expected || dy.len() != expected {
        return Err(format!("coupled state must contain {expected} values"));
    }
    let mut q = [y[0], y[1], y[2], y[3]];
    normalize_q(&mut q)?;
    let omega = vec3(&y[RATES..POSITION]);
    let pos = vec3(&y[POSITION..VELOCITY]);
    let vel = vec3(&y[VELOCITY..BASE_SIZE]);
    let rot = rotation(&q);
    let rot_t = transpose3(rot);
    let mut force = [0.; 3];
    let mut torque = [0.; 3];
    let mut accel = gravity_native::native_acceleration(pos, p.mu, p.radius, &p.zonals)
        .map_err(|error| error.to_string())?;
    if p.drag_force || p.drag_torque {
        let density = match p.atmosphere {
            atmosphere_native::NativeAtmosphere::Nrlmsise => {
                atmosphere_native::native_density_indexed(pos, jd, &p.space_weather)
                    .map_err(|error| error.to_string())?
            }
            _ => p
                .atmosphere
                .density(pos, jd)
                .map_err(|error| error.to_string())?,
        };
        let relative = sub3(vel, atmosphere_native::native_corotation(pos));
        let sentman_force = p.drag_force && p.sentman.is_some_and(|s| s.force);
        let sentman_torque = p.drag_torque && p.sentman.is_some_and(|s| s.torque);
        if let (true, Some(sentman)) = (sentman_force || sentman_torque, &p.sentman) {
            let (force_i, torque_b) = sentman_kernel::sentman_drag_with_rot(
                relative,
                rot,
                density,
                &p.normals,
                sentman_torque.then_some(p.arms.as_slice()),
                &p.areas,
                &sentman.parameters,
            )
            .map_err(|error| error.to_string())?;
            if sentman_force {
                force = add3(force, force_i);
            }
            if sentman_torque {
                torque = add3(torque, torque_b);
            }
        }
        let projected_force = p.drag_force && !sentman_force;
        let projected_torque = p.drag_torque && !sentman_torque;
        if projected_force || projected_torque {
            let (force_i, torque_b) = projected_area_drag_with_rot(
                relative,
                rot,
                density,
                &p.normals,
                projected_torque.then_some(p.arms.as_slice()),
                &p.areas,
                &p.drag_coefficients,
            )?;
            if projected_force {
                force = add3(force, force_i);
            }
            if projected_torque {
                torque = add3(torque, torque_b);
            }
        }
    }
    if p.srp_force || p.srp_torque || p.third_body {
        let tdb = magnetic_native::native_tdb_jd(jd).map_err(|error| error.to_string())?;
        let eph = p.ephemeris.as_ref().unwrap();
        let sun = scale3(
            eph.position_km(0, tdb).map_err(|error| error.to_string())?,
            1000.,
        );
        if p.third_body {
            let moon = scale3(
                eph.position_km(2, tdb).map_err(|error| error.to_string())?,
                1000.,
            );
            accel = add3(accel, lunisolar_acceleration(pos, sun, moon)?);
        }
        if p.srp_force || p.srp_torque {
            let illumination = ephemeris_native::native_eclipse(
                pos,
                sun,
                p.radius,
                ephemeris_native::SUN_RADIUS_M,
            )
            .0;
            let (force_i, torque_b) = projected_area_srp_with_rot(
                pos,
                sun,
                rot,
                &p.normals,
                p.srp_torque.then_some(p.arms.as_slice()),
                &p.areas,
                &p.optical_coefficients,
                illumination,
            )?;
            if p.srp_force {
                force = add3(force, force_i);
            }
            if p.srp_torque {
                torque = add3(torque, torque_b);
            }
        }
    }
    if p.gravity_gradient {
        let gradient = static_gravity_gradient_torque_with_rot(pos, rot, p.inertia, p.mu)?;
        torque = add3(torque, gradient);
    }
    if let Some(magnetic) = &p.magnetic {
        let field = magnetic
            .field_inertial_tesla(pos, jd)
            .map_err(|error| error.to_string())?;
        // static_residual_dipole_torque ran these checks on every stage in
        // the base; keep the finite-dipole and finite-field errors it raised.
        if !p.dipole.iter().all(|value| value.is_finite()) {
            return Err("dipole_b must be a finite 3-vector".to_owned());
        }
        if !field.iter().all(|value| value.is_finite()) {
            return Err("field_i must be a finite 3-vector".to_owned());
        }
        let b_body = mv3(rot, field);
        let mut total_dipole = p.dipole;
        for (axis, &cmd) in p.mtq_axes.iter().zip(&p.dipole_commands) {
            total_dipole = add3(total_dipole, scale3(*axis, cmd));
        }
        torque = add3(torque, cross3(total_dipole, b_body));
    }
    for (axis, &command) in p.wheel_axes.iter().zip(&p.wheel_commands) {
        torque = add3(torque, scale3(*axis, command));
    }
    torque = add3(torque, p.body_disturbances.torque_b.get());
    if p.body_disturbances.body_fixed_force {
        force = add3(force, mv3(rot_t, p.body_disturbances.force_b.get()));
    }
    if !p.thruster_axes.is_empty() {
        let mut thruster_force_body = [0.0; 3];
        for i in 0..p.thruster_axes.len() {
            if !p.thruster_enabled[i] {
                continue;
            }
            let mag = p.thruster_thrust[i];
            if mag <= 0.0 {
                continue;
            }
            let f_body = scale3(p.thruster_axes[i], mag);
            thruster_force_body = add3(thruster_force_body, f_body);
            torque = add3(torque, cross3(p.thruster_arms[i], f_body));
        }
        if !ignore_thruster_force && thruster_force_body != [0.0, 0.0, 0.0] {
            force = add3(force, mv3(rot_t, thruster_force_body));
        }
    }
    let mut angular_momentum = mv3(p.inertia, omega);
    let mut omegadot = if p.wheel_axes.is_empty() {
        mv3(
            p.inverse_inertia,
            sub3(torque, cross3(omega, angular_momentum)),
        )
    } else {
        for (wheel, axis) in p.wheel_axes.iter().enumerate() {
            angular_momentum = add3(angular_momentum, scale3(*axis, y[BASE_SIZE + wheel]));
        }
        mv3(
            p.inverse_bus_inertia,
            sub3(torque, cross3(omega, angular_momentum)),
        )
    };
    accel = add3(accel, scale3(force, 1. / p.mass));
    dy[0] = 0.5 * (q[1] * omega[0] + q[2] * omega[1] + q[3] * omega[2]);
    dy[1] = -0.5 * (q[0] * omega[0] + omega[1] * q[3] - omega[2] * q[2]);
    dy[2] = -0.5 * (q[0] * omega[1] + omega[2] * q[1] - omega[0] * q[3]);
    dy[3] = -0.5 * (q[0] * omega[2] + omega[0] * q[2] - omega[1] * q[1]);
    dy[RATES..POSITION].copy_from_slice(&omegadot);
    dy[POSITION..VELOCITY].copy_from_slice(&vel);
    dy[VELOCITY..BASE_SIZE].copy_from_slice(&accel);
    let n_wheels = p.wheel_commands.len();
    let any_at_limit = (0..n_wheels).any(|w| y[BASE_SIZE + w].abs() >= p.wheel_max_momentum[w]);
    if !any_at_limit {
        for wheel in 0..n_wheels {
            dy[BASE_SIZE + wheel] = -p.wheel_commands[wheel]
                - p.wheel_inertias[wheel] * dot3(p.wheel_axes[wheel], omegadot);
        }
    } else {
        // Use dy as scratch: a negative entry marks a held wheel. Otherwise it
        // stores the current feasible inward rate, initially zero at every stop.
        let inward = &mut dy[BASE_SIZE..];
        inward.fill(0.0);
        let gyro = cross3(omega, angular_momentum);
        // Bound repeated pivots in degenerate or ill-conditioned configurations.
        for _ in 0..=8 * n_wheels * n_wheels {
            let trial_rate = |i: usize| {
                -p.wheel_commands[i] - p.wheel_inertias[i] * dot3(p.wheel_axes[i], omegadot)
            };
            let mut fraction = 1.0;
            let mut largest = 0.0;
            let mut block = None;
            let mut release = None;
            for i in 0..n_wheels {
                let limit = p.wheel_max_momentum[i];
                let upper = start[BASE_SIZE + i] >= limit && y[BASE_SIZE + i] >= limit;
                let lower = start[BASE_SIZE + i] <= -limit && y[BASE_SIZE + i] <= -limit;
                if !upper && !lower {
                    continue;
                }
                let trial = if upper { -trial_rate(i) } else { trial_rate(i) };
                if inward[i] >= 0.0 && trial < 0.0 {
                    let hit = inward[i] / (inward[i] - trial);
                    if block.is_none() || hit < fraction {
                        fraction = hit;
                        block = Some(i);
                    }
                } else if inward[i] < 0.0 && trial > largest {
                    largest = trial;
                    release = Some(i);
                }
            }
            if block.is_none() && release.is_none() {
                for (i, value) in inward.iter_mut().enumerate() {
                    *value = if *value < 0.0 { 0.0 } else { trial_rate(i) };
                }
                dy[RATES..POSITION].copy_from_slice(&omegadot);
                return Ok(());
            }
            // Advance to the first blocking stop, or release a held wheel if
            // all free wheels have feasible rates under this acceleration.
            for i in 0..n_wheels {
                if inward[i] >= 0.0 && y[BASE_SIZE + i].abs() >= p.wheel_max_momentum[i] {
                    let trial = if y[BASE_SIZE + i] > 0.0 {
                        -trial_rate(i)
                    } else {
                        trial_rate(i)
                    };
                    inward[i] = (inward[i] + fraction * (trial - inward[i])).max(0.0);
                }
            }
            if let Some(i) = block {
                inward[i] = -1.0;
            } else if let Some(i) = release {
                inward[i] = 0.0;
            }
            let mut eff_inertia = p.inertia;
            let mut eff_torque = torque;
            for (i, &value) in inward.iter().enumerate() {
                let axis = p.wheel_axes[i];
                if value < 0.0 {
                    eff_torque = sub3(eff_torque, scale3(axis, p.wheel_commands[i]));
                } else {
                    let j = p.wheel_inertias[i];
                    for r in 0..3 {
                        for c in 0..3 {
                            eff_inertia[r][c] -= j * axis[r] * axis[c];
                        }
                    }
                }
            }
            omegadot = solve3(eff_inertia, sub3(eff_torque, gyro));
        }
        return Err("reaction wheel stop solve did not converge".into());
    }
    Ok(())
}

fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    let c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1];
    let c01 = a[1][2] * a[2][0] - a[1][0] * a[2][2];
    let c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    let det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
    let c10 = a[0][2] * a[2][1] - a[0][1] * a[2][2];
    let c11 = a[0][0] * a[2][2] - a[0][2] * a[2][0];
    let c12 = a[0][1] * a[2][0] - a[0][0] * a[2][1];
    let c20 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
    let c21 = a[0][2] * a[1][0] - a[0][0] * a[1][2];
    let c22 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let inv = 1.0 / det;
    [
        (c00 * b[0] + c10 * b[1] + c20 * b[2]) * inv,
        (c01 * b[0] + c11 * b[1] + c21 * b[2]) * inv,
        (c02 * b[0] + c12 * b[1] + c22 * b[2]) * inv,
    ]
}

#[cfg(test)]
mod rw_tests {
    use super::*;

    fn test_runtime_with_wheel() -> Runtime {
        Runtime {
            mu: crate::earth_constants::EARTH_MU_M3_S2,
            radius: crate::earth_constants::EARTH_EQUATORIAL_RADIUS_M,
            mass: 10.0,
            inertia: [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
            inverse_inertia: [[0.5, 0.0, 0.0], [0.0, 1.0 / 3.0, 0.0], [0.0, 0.0, 0.25]],
            zonals: vec![0.0; 5],
            normals: Vec::new(),
            arms: Vec::new(),
            areas: Vec::new(),
            drag_coefficients: Vec::new(),
            optical_coefficients: Vec::new(),
            dipole: [0.0; 3],
            drag_force: false,
            drag_torque: false,
            sentman: None,
            srp_force: false,
            srp_torque: false,
            gravity_gradient: false,
            third_body: false,
            space_weather: Default::default(),
            atmosphere: atmosphere_native::NativeAtmosphere::Nrlmsise,
            ephemeris: None,
            magnetic: None,
            wheel_axes: vec![[0.0, 0.0, 1.0]],
            wheel_inertias: vec![0.1],
            inverse_bus_inertia: [
                [0.5, 0.0, 0.0],
                [0.0, 1.0 / 3.0, 0.0],
                [0.0, 0.0, 1.0 / 3.9],
            ],
            wheel_commands: vec![0.05],
            wheel_max_momentum: vec![0.5],
            mtq_axes: Vec::new(),
            mtq_max_dipole: Vec::new(),
            dipole_commands: Vec::new(),
            thruster_axes: Vec::new(),
            thruster_arms: Vec::new(),
            thruster_thrust: Vec::new(),
            thruster_enabled: Vec::new(),
            body_disturbances: BodyDisturbances::default(),
        }
    }

    #[test]
    fn projects_wheel_momentum_within_limits() {
        let runtime = test_runtime_with_wheel();
        let mut y = vec![
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            7_000_000.0,
            0.0,
            0.0,
            0.0,
            7_500.0,
            0.0,
            1.2,
        ];
        project_wheel_momentum(&mut y, &runtime).unwrap();
        assert!((y[13] - 0.5).abs() < 1e-12);

        y[13] = -0.8;
        project_wheel_momentum(&mut y, &runtime).unwrap();
        assert!((y[13] + 0.5).abs() < 1e-12);
    }

    #[test]
    fn derivative_and_integrators_support_reaction_wheels() {
        let runtime = test_runtime_with_wheel();
        let y = vec![
            1.0,
            0.0,
            0.0,
            0.0,
            0.01,
            -0.02,
            0.03,
            7_000_000.0,
            0.0,
            0.0,
            0.0,
            7_500.0,
            0.0,
            0.1,
        ];
        let dy = derivative_vec(&y, 2460000.5, &runtime).unwrap();
        assert_eq!(dy.len(), 14);
        assert!(dy.iter().all(|v| v.is_finite()));

        let (_, rk4_states) = integrate_rk4_native(
            y.clone(),
            2460000.5,
            0.5,
            1.0,
            &runtime,
            false,
            10,
            1,
            || Ok::<(), ()>(()),
        )
        .unwrap();
        assert_eq!(rk4_states.len(), 3);
        assert_eq!(rk4_states[2].len(), 14);

        let (_, dop_states) = integrate_dop853_native(
            y,
            2460000.5,
            0.5,
            1.0,
            &runtime,
            1e-9,
            vec![1e-12],
            10.0,
            1e-6,
            false,
            10,
            0,
            || Ok::<(), ()>(()),
        )
        .unwrap();
        assert!(!dop_states.is_empty());
        assert_eq!(dop_states.last().unwrap().len(), 14);
    }

    #[test]
    fn saturated_wheel_conserves_angular_momentum_and_allows_desaturation() {
        let mut runtime = test_runtime_with_wheel();
        runtime.wheel_commands = vec![-0.1];
        let y = vec![
            1.0,
            0.0,
            0.0,
            0.0,
            0.1,
            -0.05,
            0.2,
            7_000_000.0,
            0.0,
            0.0,
            0.0,
            7_500.0,
            0.0,
            0.5,
        ];
        let dy_sat = derivative_vec(&y, 2460000.5, &runtime).unwrap();
        assert_eq!(dy_sat[13], 0.0);
        let omega = [y[4], y[5], y[6]];
        let h_tot = add3(mv3(runtime.inertia, omega), [0.0, 0.0, y[13]]);
        let h_dot_sat = add3(
            mv3(runtime.inertia, [dy_sat[4], dy_sat[5], dy_sat[6]]),
            cross3(omega, h_tot),
        );
        assert!(h_dot_sat.iter().all(|v| v.abs() < 1e-14));

        // Reverse command desaturates while conserving H.
        runtime.wheel_commands = vec![0.1];
        let dy_desat = derivative_vec(&y, 2460000.5, &runtime).unwrap();
        assert!(dy_desat[13] < 0.0);
        let h_dot_desat = add3(
            add3(
                mv3(runtime.inertia, [dy_desat[4], dy_desat[5], dy_desat[6]]),
                [0.0, 0.0, dy_desat[13]],
            ),
            cross3(omega, h_tot),
        );
        assert!(h_dot_desat.iter().all(|v| v.abs() < 1e-14));
    }

    #[test]
    fn gravity_gradient_rejects_nonfinite_quaternion() {
        let mut runtime = test_runtime_with_wheel();
        runtime.gravity_gradient = true;
        let mut y = vec![
            1.0,
            0.0,
            0.0,
            0.0,
            0.1,
            -0.05,
            0.2,
            7_000_000.0,
            0.0,
            0.0,
            0.0,
            7_500.0,
            0.0,
            0.0,
        ];
        assert!(derivative_vec(&y, 2460000.5, &runtime).is_ok());

        y[0] = f64::NAN;
        let err = derivative_vec(&y, 2460000.5, &runtime).unwrap_err();
        assert!(err.contains("finite"));
        assert!(err.contains("nonzero"));
    }

    #[test]
    fn magnetic_rejects_nonfinite_dipole() {
        let mut runtime = test_runtime_with_wheel();
        runtime.magnetic = Some(magnetic_native::NativeMagneticField::igrf14().unwrap());
        runtime.dipole = [f64::NAN, 0.0, 0.0];
        let y = vec![
            1.0,
            0.0,
            0.0,
            0.0,
            0.1,
            -0.05,
            0.2,
            7_000_000.0,
            0.0,
            0.0,
            0.0,
            7_500.0,
            0.0,
            0.0,
        ];
        // The base raised this through static_residual_dipole_torque on every
        // stage; the merged dipole pass must keep the same error.
        let err = derivative_vec(&y, 2460000.5, &runtime).unwrap_err();
        assert!(err.contains("dipole_b must be a finite 3-vector"));
    }
}
