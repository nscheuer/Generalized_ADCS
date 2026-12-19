use nalgebra::DMatrix;

use crate::runtime_codes::SENSOR_MAGNETOMETER;

use super::controller::{
    allocate_dipoles, read_first_sensor_body, Controller, SensorConfig, CTRL_BDOT,
};

// Mutable views of the controller workspace, reset together on a switch.
pub(super) struct BDotMemory<'a> {
    previous_field: &'a mut [f64],
    initialised: &'a mut f64,
}

impl<'a> BDotMemory<'a> {
    pub(super) const WIDTH: usize = 4;

    fn new(work: &'a mut [f64]) -> Self {
        let (previous_field, status) = work.split_at_mut(3);
        Self {
            previous_field,
            initialised: &mut status[0],
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn step(
    gain: f64,
    dt_ctrl: f64,
    readings: &[f64],
    sensor_config: &SensorConfig,
    mtq_pinv: &DMatrix<f64>,
    mtq_max_dipole: &[f64],
    ctrl_work: &mut [f64],
    dipole_commands: &mut [f64],
) {
    let memory = BDotMemory::new(ctrl_work);
    let (ok_mag, b_body) = read_first_sensor_body(SENSOR_MAGNETOMETER, readings, sensor_config);
    if !ok_mag {
        *memory.initialised = 0.0;
        dipole_commands.fill(0.0);
        return;
    }
    if *memory.initialised == 0.0 || dt_ctrl <= 0.0 {
        memory.previous_field.copy_from_slice(&b_body);
        *memory.initialised = 1.0;
        dipole_commands.fill(0.0);
        return;
    }
    let b_dot: [f64; 3] = std::array::from_fn(|i| (b_body[i] - memory.previous_field[i]) / dt_ctrl);
    memory.previous_field.copy_from_slice(&b_body);
    let dipole_body = [-gain * b_dot[0], -gain * b_dot[1], -gain * b_dot[2]];
    allocate_dipoles(dipole_body, mtq_pinv, mtq_max_dipole, dipole_commands);
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BDot {
    pub gain: f64,
}

impl BDot {
    pub fn new(gain: f64) -> Result<Self, String> {
        if !gain.is_finite() || gain <= 0.0 {
            return Err("BDot gain must be finite and positive".into());
        }
        Ok(Self { gain })
    }
}

impl Controller for BDot {
    fn kind(&self) -> i32 {
        CTRL_BDOT
    }

    fn validate_sensors(&self, sensor_types: &[&str]) -> Result<(), String> {
        if !sensor_types.contains(&"Magnetometer") {
            return Err("BDot controller requires a Magnetometer onboard the satellite".into());
        }
        Ok(())
    }

    fn to_params(&self) -> Vec<f64> {
        vec![self.gain]
    }
}
