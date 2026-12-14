//! The truth sampler's earthshine term and its scale-factor ideal, against
//! the hand formula k a (R/|r|)^2 max(r_hat . s_hat_earth, 0) max(n . nadir, 0)
//! (GenADCS 0.2.2's point-Earth model).
use crate::simulation_sampling::{earthshine, scaled_bias, SensorSpec};

const AU: f64 = 1.495978707e11;
const R_EARTH: f64 = 6378137.0;
const R_SAT: f64 = 6878137.0;

fn css(albedo: f64) -> SensorSpec {
    SensorSpec {
        kind: 3,
        offset: 0,
        enabled: true,
        ori: [1., 0., 0., 0.],
        mis: [1., 0., 0., 0.],
        bias: [0.; 6],
        bias_drift: [0.; 6],
        bias_std: [0.; 6],
        bias_lower: [f64::NEG_INFINITY; 6],
        bias_upper: [f64::INFINITY; 6],
        bias_scale: [0.; 6],
        chol: [[0.; 6]; 6],
        normal: [-1., 0., 0.],
        fov: [std::f64::consts::FRAC_PI_2, 0.],
        saturation: 10.,
        sensitivity: 0.5,
        std: 0.,
        albedo,
        earth_radius: R_EARTH,
    }
}

#[test]
fn earthshine_term_and_scale_factor_ideal() {
    let q = [1., 0., 0., 0.];
    // 30 deg from the sub-solar point; the sensor looks at nadir.
    let (c, s) = (
        (std::f64::consts::PI / 6.).cos(),
        (std::f64::consts::PI / 6.).sin(),
    );
    let pos = [R_SAT * c, R_SAT * s, 0.];
    let sun = [AU - pos[0], -pos[1], 0.]; // Sun along +x from the Earth's centre
    let spec = css(0.3);
    let expected = 0.5 * 0.3 * (R_EARTH / R_SAT).powi(2) * c;
    let mut nadir_spec = spec.clone();
    nadir_spec.normal = [-c, -s, 0.];
    let got = earthshine(&nadir_spec, q, sun, pos);
    assert!((got - expected).abs() < 1e-14, "{got} != {expected}");
    // No albedo, or not a coarse Sun sensor: nothing.
    assert_eq!(earthshine(&css(0.), q, sun, pos), 0.);
    let mut gyro = nadir_spec.clone();
    gyro.kind = 0;
    assert_eq!(earthshine(&gyro, q, sun, pos), 0.);
    // Scale factor f acts on direct + earthshine; the Sun is behind the
    // sensor, so the ideal value is the earthshine alone.
    nadir_spec.bias_scale[0] = 0.1;
    let norm = (sun[0] * sun[0] + sun[1] * sun[1]).sqrt();
    let sun_dir = [sun[0] / norm, sun[1] / norm, 0.];
    let earth = pos.map(|x| -x);
    let b = scaled_bias(
        &nadir_spec,
        [0.; 3],
        q,
        [0.; 3],
        [0.; 3],
        sun_dir,
        sun,
        earth,
        pos,
        [0.; 3],
    );
    assert!((b[0] - 0.1 * expected).abs() < 1e-15);
}
