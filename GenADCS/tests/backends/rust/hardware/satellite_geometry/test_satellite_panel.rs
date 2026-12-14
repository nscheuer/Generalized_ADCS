use super::SatellitePanel;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_6};

#[test]
fn panel_constructor_sets_native_values_and_defaults() {
    // Orientation is extrinsic XYZ Euler angles (roll, pitch, yaw) in radians,
    // not a normal vector: here 30 deg roll, no pitch, 90 deg yaw.
    let euler_angles = [FRAC_PI_6, 0.0, FRAC_PI_2];
    let panel = SatellitePanel::new([1.0, -2.0, 3.5], euler_angles, [2.5, 1.25]);

    assert_eq!(panel.position, [1.0, -2.0, 3.5]);
    assert_eq!(panel.orientation, euler_angles);
    assert_eq!(panel.dimensions, [2.5, 1.25]);
    assert_eq!(
        (panel.eta_s, panel.eta_d, panel.eta_a, panel.cd),
        (0.0, 0.0, 1.0, 2.2)
    );
}
