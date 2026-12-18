//! The coupled steps reuse their stage storage: a step makes no heap allocation
//! and returns the same bits as a step with fresh storage.
use crate::{
    derivative_into, derivative_vec, dop853_into, dop853_vec, rk4_into, rk4_vec, Dop853Workspace,
    Rk4Workspace, Runtime,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    // Per thread, since cargo runs the tests in parallel.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        System.dealloc(pointer, layout)
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

fn allocations(run: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    run();
    ALLOCATIONS.with(Cell::get) - before
}

const JD: f64 = 2_460_000.5;

/// Two wheels, the first at its limit and driven outward.
fn wheel_runtime() -> Runtime {
    let diagonal = |x: f64, y: f64, z: f64| [[x, 0., 0.], [0., y, 0.], [0., 0., z]];
    Runtime {
        mu: 3.986_004_418e14,
        radius: 6_378_137.0,
        mass: 10.0,
        inertia: diagonal(2.0, 3.0, 4.0),
        inverse_inertia: diagonal(0.5, 1.0 / 3.0, 0.25),
        zonals: Vec::new(),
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
        gravity_gradient: true,
        third_body: false,
        space_weather: Default::default(),
        atmosphere: atmosphere_native::NativeAtmosphere::Nrlmsise,
        ephemeris: None,
        magnetic: None,
        wheel_axes: vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        wheel_inertias: vec![0.1, 0.1],
        inverse_bus_inertia: diagonal(1.0 / 1.9, 1.0 / 3.0, 1.0 / 3.9),
        wheel_commands: vec![-0.1, 0.02],
        wheel_max_momentum: vec![0.5, 0.5],
        mtq_axes: Vec::new(),
        mtq_max_dipole: Vec::new(),
        dipole_commands: Vec::new(),
        thruster_axes: Vec::new(),
        thruster_arms: Vec::new(),
        thruster_thrust: Vec::new(),
        thruster_enabled: Vec::new(),
        body_disturbances: crate::BodyDisturbances::default(),
    }
}

fn initial() -> Vec<f64> {
    vec![
        1.0, 0.0, 0.0, 0.0, 0.1, -0.05, 0.2, 7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0, 0.5, 0.1,
    ]
}

#[test]
fn counter_sees_an_allocation() {
    assert!(allocations(|| drop(std::hint::black_box(vec![0.0_f64; 15]))) > 0);
}

#[test]
fn coupled_rk4_step_reuses_its_storage() {
    let mut runtime = wheel_runtime();
    let (mut reused, mut fresh) = (initial(), initial());
    let held = derivative_vec(&reused, JD, &runtime).unwrap();
    assert!(held[13] == 0.0 && held[14] != 0.0);
    let mut workspace = Rk4Workspace::new(reused.len());
    for step in 0..20 {
        runtime.wheel_commands[0] = if step < 10 { -0.1 } else { 0.1 };
        let count = allocations(|| {
            rk4_into(&mut reused, JD, 0.5, &runtime, &mut workspace).unwrap();
        });
        assert_eq!(count, 0);
        fresh = rk4_vec(&fresh, JD, 0.5, &runtime).unwrap();
        assert_eq!(reused, fresh);
    }
}

#[test]
fn coupled_dop853_trial_reuses_its_storage() {
    let runtime = wheel_runtime();
    let y = initial();
    let atol = vec![1e-12; y.len()];
    let mut f = vec![0.0; y.len()];
    assert_eq!(
        allocations(|| derivative_into(&y, JD, &runtime, &mut f).unwrap()),
        0
    );
    let mut workspace = Dop853Workspace::new(y.len());
    for h in [0.5, 2.0, 0.1] {
        let mut error = 0.0;
        let count = allocations(|| {
            error = dop853_into(&y, &f, JD, h, &runtime, 1e-9, &atol, &mut workspace).unwrap();
        });
        assert_eq!(count, 0);
        let (next, slope, fresh) = dop853_vec(&y, &f, JD, h, &runtime, 1e-9, &atol).unwrap();
        assert_eq!(
            (&workspace.next, &workspace.k[12], error),
            (&next, &slope, fresh)
        );
    }
}

#[test]
fn failed_rk4_step_keeps_the_state() {
    let runtime = wheel_runtime();
    let mut y = initial();
    y[..4].fill(0.0);
    let before = y.clone();
    let mut workspace = Rk4Workspace::new(y.len());
    assert!(rk4_into(&mut y, JD, 0.5, &runtime, &mut workspace).is_err());
    assert_eq!(y, before);
    assert!(rk4_into(&mut y[..13], JD, 0.5, &runtime, &mut workspace).is_err());
}

#[test]
fn rk4_event_reuses_storage_and_keeps_failed_substeps_private() {
    let mut runtime = wheel_runtime();
    runtime.gravity_gradient = false;
    runtime.wheel_commands[1] = 0.0;
    let mut y = initial();
    y[4..7].fill(0.0);
    y[13] = 0.48; // The first wheel reaches its 0.5 N m s stop at 0.195 s.
    y[14] = 0.0;
    let before = y.clone();
    let mut workspace = Rk4Workspace::new(y.len());
    let failure = crate::rk4_with_orbit(&mut y, JD, 0.5, &runtime, &mut workspace, |_, offset| {
        // Only the midpoint of the substep after saturation lies in this interval.
        if offset > 0.3 && offset < 0.4 {
            return Err("orbit unavailable".into());
        }
        Ok(None)
    });
    assert_eq!(failure.unwrap_err(), "orbit unavailable");
    assert_eq!(y, before);
    assert_eq!(
        allocations(|| rk4_into(&mut y, JD, 0.5, &runtime, &mut workspace).unwrap()),
        0
    );
    assert_eq!(y[13], 0.5);
    assert!((y[6] + 0.005).abs() < 1e-14);
}
