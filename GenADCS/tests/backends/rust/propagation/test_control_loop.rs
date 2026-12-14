//! Controller-slot selection in `ControlLoopContext::step_control`.
//!
//! Slot 0 of `ControllerTable` is always `NoController`. A controller set directly
//! on `ADCSSubsystem(controller=...)` is registered after it, so with no ADCS state
//! machine the loop must step that registered slot. With a state machine, the
//! active mode's controller is stepped, even if a direct controller is also set.
//!
//! Expected commands come from the B-dot law written out here,
//! m = -k (B(t1) - B(t0)) / (t1 - t0), applied to the magnetometer readings the
//! sampler produced at the two ticks. The first tick only stores B, so its
//! command is zero.

use std::collections::BTreeMap;
use std::sync::Arc;

use adcs_subsystem::controllers::bdot::BDot;
use adcs_subsystem::controllers::controller::{CTRL_BDOT, CTRL_NONE};
use adcs_subsystem::controllers::runtime::{prepare_controllers, ControllerTable};
use adcs_subsystem::goals::NoGoal;
use adcs_subsystem::state_machine::{
    prepare_adcs_sm, ADCSMode, ADCSSMRuntime, ADCSStateMachine, GoalTable, GOAL_NONE,
    GOAL_PARAM_WIDTH,
};
use obc_subsystem::runtime::prepare_obc;

use crate::control_loop::ControlLoopContext;
use crate::simulation_sampling::{SensorSpec, SimulationSampler};
use crate::Runtime;

const GAIN: f64 = 3.0e4;
const DT: f64 = 0.5;
const EPOCH_JD: f64 = 2_461_000.5;
const MU: f64 = 3.986_004_418e14;
const MAX_DIPOLE: f64 = 0.3;
const SENSOR_TYPES: [&str; 1] = ["Magnetometer"];
const MTQ_NAMES: [&str; 3] = ["", "", ""];

fn magnetorquer_runtime() -> Runtime {
    let inertia = [[0.08, 0.0, 0.0], [0.0, 0.06, 0.0], [0.0, 0.0, 0.03]];
    let inverse = [
        [1.0 / 0.08, 0.0, 0.0],
        [0.0, 1.0 / 0.06, 0.0],
        [0.0, 0.0, 1.0 / 0.03],
    ];
    Runtime {
        mu: MU,
        radius: 6_378_137.0,
        mass: 6.0,
        inertia,
        inverse_inertia: inverse,
        zonals: Vec::new(),
        normals: Vec::new(),
        arms: Vec::new(),
        areas: Vec::new(),
        drag_coefficients: Vec::new(),
        optical_coefficients: Vec::new(),
        dipole: [0.0; 3],
        mtq_axes: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        mtq_max_dipole: vec![MAX_DIPOLE; 3],
        dipole_commands: vec![0.0; 3],
        thruster_axes: Vec::new(),
        thruster_arms: Vec::new(),
        thruster_thrust: Vec::new(),
        thruster_enabled: Vec::new(),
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
        magnetic: Some(magnetic_native::NativeMagneticField::igrf14().unwrap()),
        wheel_axes: Vec::new(),
        wheel_inertias: Vec::new(),
        inverse_bus_inertia: inverse,
        wheel_commands: Vec::new(),
        wheel_max_momentum: Vec::new(),
    }
}

/// One noise-free, bias-free magnetometer aligned with the body axes.
fn magnetometer_sampler() -> SimulationSampler {
    let spec = SensorSpec {
        kind: 1,
        offset: 0,
        enabled: true,
        ori: [1.0, 0.0, 0.0, 0.0],
        mis: [1.0, 0.0, 0.0, 0.0],
        bias: [0.0; 6],
        bias_drift: [0.0; 6],
        bias_std: [0.0; 6],
        bias_lower: [f64::NEG_INFINITY; 6],
        bias_upper: [f64::INFINITY; 6],
        bias_scale: [0.0; 6],
        chol: [[0.0; 6]; 6],
        normal: [0.0; 3],
        fov: [0.0; 2],
        saturation: f64::INFINITY,
        sensitivity: 0.0,
        std: 0.0,
        albedo: 0.0,
        earth_radius: 6_378_137.0,
    };
    let mut counts = [0; 8];
    counts[1] = 3;
    SimulationSampler::new(vec![spec], counts, None, EPOCH_JD, 0, false)
}

fn context(
    has_adcs_sm: bool,
    adcs_sm_rt: ADCSSMRuntime,
    table: &mut ControllerTable,
    default_ctrl_idx: usize,
    runtime: &Runtime,
    sampler: &SimulationSampler,
) -> ControlLoopContext {
    let ctrl_rt = prepare_controllers(
        &[],
        &SENSOR_TYPES,
        runtime.mtq_axes.clone(),
        runtime.mtq_max_dipole.clone(),
        Some(table),
        None,
        None,
        Some(runtime.inertia),
        Some(runtime.inertia),
    )
    .unwrap();
    let obc_rt = prepare_obc(
        None,
        &BTreeMap::new(),
        None,
        &SENSOR_TYPES,
        &[],
        &MTQ_NAMES,
        &[],
    )
    .unwrap();
    ControlLoopContext::new(
        false,
        obc_rt,
        has_adcs_sm,
        adcs_sm_rt,
        true,
        default_ctrl_idx,
        ctrl_rt,
        sampler,
        MU,
        EPOCH_JD,
        DT,
        0.0,
        0,
        0,
        3,
        Vec::new(),
        vec![true; 3],
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
}

struct TwoTicks {
    field_0: [f64; 3],
    field_1: [f64; 3],
    command_0: Vec<f64>,
    command_1: Vec<f64>,
}

/// Runs the loop's per-tick sequence (state machines, sample, control) at t = 0
/// and t = DT. Between the ticks the body turns 0.05 rad about z and the satellite
/// moves DT along its orbit, so the body-frame field changes.
fn two_control_ticks(
    ctx: &mut ControlLoopContext,
    sampler: &mut SimulationSampler,
    runtime: &mut Runtime,
) -> TwoTicks {
    let r = 6_900_000.0;
    let v = (MU / r).sqrt();
    let (vy, vz) = (v * 1.0_f64.cos(), v * 1.0_f64.sin());
    let y0 = [
        1.0, 0.0, 0.0, 0.0, 0.06, -0.05, 0.04, r, 0.0, 0.0, 0.0, vy, vz,
    ];
    let half = 0.025_f64;
    let y1 = [
        half.cos(),
        0.0,
        0.0,
        half.sin(),
        0.06,
        -0.05,
        0.04,
        r,
        vy * DT,
        vz * DT,
        0.0,
        vy,
        vz,
    ];

    ctx.step_state_machines(0.0, &y0, sampler, runtime, false, true).unwrap();
    sampler.sample(&y0, 0.0, 0, runtime).unwrap();
    let readings = sampler.readings_flat();
    let field_0 = [readings[0], readings[1], readings[2]];
    ctx.step_control(0.0, &y0, sampler, runtime).unwrap();
    let command_0 = runtime.dipole_commands.clone();

    ctx.step_state_machines(DT, &y1, sampler, runtime, false, true).unwrap();
    sampler.sample(&y1, DT, 1, runtime).unwrap();
    let readings = sampler.readings_flat();
    let field_1 = [readings[0], readings[1], readings[2]];
    ctx.step_control(DT, &y1, sampler, runtime).unwrap();
    let command_1 = runtime.dipole_commands.clone();

    TwoTicks {
        field_0,
        field_1,
        command_0,
        command_1,
    }
}

fn assert_bdot_law(ticks: &TwoTicks) {
    assert_eq!(
        ticks.command_0,
        vec![0.0; 3],
        "first B-dot tick only stores B"
    );
    let mut largest = 0.0_f64;
    for axis in 0..3 {
        let expected = -GAIN * (ticks.field_1[axis] - ticks.field_0[axis]) / DT;
        assert!(
            expected.abs() < MAX_DIPOLE,
            "test case must stay below the dipole limit"
        );
        let got = ticks.command_1[axis];
        assert!(
            (got - expected).abs() <= 1e-12 * expected.abs() + 1e-18,
            "axis {axis}: command {got:e}, B-dot law {expected:e}"
        );
        largest = largest.max(expected.abs());
    }
    assert!(
        largest > 1e-2,
        "B-dot command too small to be meaningful: {largest:e}"
    );
}

#[test]
fn controller_without_state_machine_steps_its_registered_slot() {
    let mut table = ControllerTable::new();
    let slot = table.register(Some(Arc::new(BDot::new(GAIN).unwrap())));
    assert_eq!(table.kinds[0], CTRL_NONE);
    assert_eq!(slot, 1);
    assert_eq!(table.kinds[slot], CTRL_BDOT);

    let adcs_sm_rt =
        prepare_adcs_sm(None, None, None, &SENSOR_TYPES, &[], &MTQ_NAMES, &[]).unwrap();
    assert!(!adcs_sm_rt.enabled);
    let mut runtime = magnetorquer_runtime();
    let mut sampler = magnetometer_sampler();
    let mut ctx = context(false, adcs_sm_rt, &mut table, slot, &runtime, &sampler);

    let ticks = two_control_ticks(&mut ctx, &mut sampler, &mut runtime);
    assert_bdot_law(&ticks);
}

#[test]
fn state_machine_mode_controller_is_stepped() {
    let mode = ADCSMode::new(
        "detumble".to_string(),
        Some(Arc::new(NoGoal)),
        GOAL_NONE,
        [0.0; GOAL_PARAM_WIDTH],
        "NoGoal".to_string(),
        Some(Arc::new(BDot::new(GAIN).unwrap())),
        BTreeMap::new(),
        BTreeMap::new(),
    )
    .unwrap();
    let sm = ADCSStateMachine::new("detumble".to_string(), vec![mode], Vec::new()).unwrap();
    let mut goals = GoalTable::new();
    let mut table = ControllerTable::new();
    let adcs_sm_rt = prepare_adcs_sm(
        Some(&sm),
        Some(&mut goals),
        Some(&mut table),
        &SENSOR_TYPES,
        &[],
        &MTQ_NAMES,
        &[],
    )
    .unwrap();
    assert_eq!(adcs_sm_rt.mode_default_controller, vec![1]);
    // A direct controller is still registered when a state machine is present.
    // Its gain differs, so stepping it instead of the mode's would break the law.
    let direct = table.register(Some(Arc::new(BDot::new(GAIN / 3.0).unwrap())));
    assert_eq!(direct, 2);
    let mut runtime = magnetorquer_runtime();
    let mut sampler = magnetometer_sampler();
    let mut ctx = context(true, adcs_sm_rt, &mut table, direct, &runtime, &sampler);

    let ticks = two_control_ticks(&mut ctx, &mut sampler, &mut runtime);
    assert_bdot_law(&ticks);
}
