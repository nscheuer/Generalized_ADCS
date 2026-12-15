//! `OBCSubsystem` without a state machine in the control loop.
//!
//! The state machine is what gives the OBC its modes. Without one there is no
//! mode to be in, no transition for a telecommand or an FDIR fault to take, and
//! no ADCS mode or goal to command. `prepare_obc` returns a disabled runtime with
//! empty tables for it, and the loop must leave that runtime alone.
//!
//! Expected values follow from that, not from another backend: the loop reports
//! no OBC, records no mode trace, and leaves the hardware as it was configured.

use std::collections::BTreeMap;

use adcs_subsystem::controllers::runtime::prepare_controllers;
use adcs_subsystem::state_machine::prepare_adcs_sm;
use obc_subsystem::runtime::prepare_obc;
use obc_subsystem::{AngularRateMonitor, OBCSubsystem, FDIR};

use crate::control_loop::ControlLoopContext;
use crate::simulation_sampling::SimulationSampler;
use crate::Runtime;

const DT: f64 = 0.5;
const EPOCH_JD: f64 = 2_461_000.5;
const MU: f64 = 3.986_004_418e14;
const RATE: [f64; 3] = [0.06, -0.05, 0.04];

fn two_thruster_runtime() -> Runtime {
    let eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    Runtime {
        mu: MU,
        radius: 6_378_137.0,
        mass: 10.0,
        inertia: eye,
        inverse_inertia: eye,
        zonals: Vec::new(),
        normals: Vec::new(),
        arms: Vec::new(),
        areas: Vec::new(),
        drag_coefficients: Vec::new(),
        optical_coefficients: Vec::new(),
        dipole: [0.0; 3],
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        dipole_commands: Vec::new(),
        thruster_axes: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        thruster_arms: vec![[0.0; 3], [0.0; 3]],
        thruster_thrust: vec![0.0, 0.0],
        thruster_enabled: vec![true, false],
        body_disturbances: crate::BodyDisturbances::default(),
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
        wheel_axes: Vec::new(),
        wheel_inertias: Vec::new(),
        inverse_bus_inertia: eye,
        wheel_commands: Vec::new(),
        wheel_max_momentum: Vec::new(),
    }
}

/// Steps the loop at t = 0 and at the next OBC tick, as the propagators do, with
/// `has_obc = true`: the caller only knows that an OBC object exists.
fn assert_obc_is_left_alone(obc: &OBCSubsystem) {
    let obc_rt = prepare_obc(Some(obc), &BTreeMap::new(), None, &[], &[], &[], &[]).unwrap();
    assert!(!obc_rt.enabled);
    assert!(obc_rt.mode_names.is_empty());
    let adcs_sm_rt = prepare_adcs_sm(None, None, None, &[], &[], &[], &[]).unwrap();
    let mut runtime = two_thruster_runtime();
    let ctrl_rt = prepare_controllers(
        &[],
        &[],
        Vec::new(),
        Vec::new(),
        None,
        None,
        None,
        Some(runtime.inertia),
        Some(runtime.inertia),
    )
    .unwrap();
    let mut sampler = SimulationSampler::new(Vec::new(), [0; 8], None, EPOCH_JD, 0, false);
    let dt_obc = DT * obc.N as f64;
    let mut ctx = ControlLoopContext::new(
        true,
        obc_rt,
        false,
        adcs_sm_rt,
        false,
        0,
        ctrl_rt,
        &sampler,
        MU,
        EPOCH_JD,
        DT,
        dt_obc,
        0,
        0,
        0,
        Vec::new(),
        Vec::new(),
        vec![true, false],
        Vec::new(),
        Vec::new(),
    );

    let r = 6_900_000.0;
    let v = (MU / r).sqrt();
    // |RATE| = 0.088 rad/s, above the 0.01 rad/s FDIR limit used below.
    let y = [
        1.0, 0.0, 0.0, 0.0, RATE[0], RATE[1], RATE[2], r, 0.0, 0.0, 0.0, v, 0.0,
    ];
    for t in [0.0, dt_obc] {
        ctx.step_state_machines(t, &y, &mut sampler, &mut runtime, true, true).unwrap();
        ctx.step_control(t, &y, &sampler, &mut runtime).unwrap();
        ctx.record(t, &y).unwrap();
    }

    assert!(!ctx.has_obc);
    assert_eq!(ctx.recorded_rows, 2);
    assert!(
        ctx.sm_trace.is_empty(),
        "no state machine, so no mode trace"
    );
    assert_eq!(runtime.thruster_enabled, vec![true, false]);
}

#[test]
fn obc_without_state_machine_is_left_alone() {
    assert_obc_is_left_alone(&OBCSubsystem::default());
}

#[test]
fn obc_cadence_without_state_machine_is_left_alone() {
    assert_obc_is_left_alone(&OBCSubsystem::new(None, None, 3, Vec::new()).unwrap());
}

#[test]
fn obc_fdir_without_state_machine_is_left_alone() {
    let monitor = AngularRateMonitor::new(0.01, None, None).unwrap();
    let fdir = FDIR::new(vec![monitor], None).unwrap();
    assert_obc_is_left_alone(&OBCSubsystem::new(None, Some(fdir), 1, Vec::new()).unwrap());
}

#[test]
fn obc_timeline_without_state_machine_is_left_alone() {
    let timeline = vec![(0.0, "GO".to_string(), None), (DT, "GO".to_string(), None)];
    assert_obc_is_left_alone(&OBCSubsystem::new(None, None, 1, timeline).unwrap());
}
