use super::AutonomousStarTracker;

fn q(axis: [f64; 3], angle: f64) -> [f64; 4] {
    let n = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
    [
        (angle / 2.).cos(),
        axis[0] / n * (angle / 2.).sin(),
        axis[1] / n * (angle / 2.).sin(),
        axis[2] / n * (angle / 2.).sin(),
    ]
}
fn mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}
fn tracker(
    noise: [[f64; 3]; 3],
    orientation: [f64; 4],
    misalignment: [f64; 4],
) -> AutonomousStarTracker {
    AutonomousStarTracker::new(
        &[0.; 3],
        &orientation,
        &misalignment,
        1.,
        &noise.map(|r| r.to_vec()),
        &[0.; 3],
        std::f64::consts::PI,
    )
    .unwrap()
}
fn id() -> [f64; 4] {
    [1., 0., 0., 0.]
}
#[test]
fn fov_excludes_sun_inside_forward_cone_only() {
    let mut t = tracker([[1e-8, 0., 0.], [0., 1e-8, 0.], [0., 0., 1e-8]], id(), id());
    t.fov_half_angle = 0.2;
    assert!(t.availability(Some(id()), None, Some([1., 0., 0.])));
    assert!(!t.availability(Some(id()), None, Some([0., 0., 1.])));
    assert!(t.availability(None, None, Some([0., 0., 1.])));
    // Earth's center 10 degrees off the boresight at GEO lies inside the
    // 11.5 degree cone but outside the 8.7 degree disk: the cone is Sun-only.
    let geo = [42_164_000. * 0.1745_f64.sin(), 0., 42_164_000. * 0.1745_f64.cos()];
    assert!(t.availability(Some(id()), Some(geo), None));
}
fn tracker_with_sun_cone() -> AutonomousStarTracker {
    let mut t = tracker([[1e-8, 0., 0.], [0., 1e-8, 0.], [0., 0., 1e-8]], id(), id());
    t.fov_half_angle = 20_f64.to_radians();
    t
}

#[test]
fn earth_limb_tracks_range_and_keeps_sun_cone_independent() {
    let radius = 6_378_137.;
    let low = radius + 500_000.;
    let direction = |degrees: f64, distance: f64| {
        let angle = degrees.to_radians();
        [distance * angle.sin(), 0., distance * angle.cos()]
    };
    let limb = tracker_with_sun_cone();
    assert_eq!(limb.earth_limb_margin, 0.);
    let near = Some(direction(45., low));
    let far = Some(direction(45., 2. * radius));
    // Outside the 20 degree cone but inside the 68 degree disk at 500 km.
    assert!(!limb.availability(Some(id()), near, None));
    assert!(limb.availability(Some([0., 1., 0., 0.]), near, None));
    assert!(limb.availability(Some(id()), far, Some(direction(21., 1.))));
    assert!(!limb.availability(Some(id()), far, Some(direction(19., 1.))));

    // At two Earth radii the limb is exactly 30 degrees from nadir.
    for margin in [0_f64, 5.] {
        let t = tracker_with_sun_cone()
            .with_earth_limb_margin(margin.to_radians())
            .unwrap();
        for offset in [-1e-6, 0., 1e-6] {
            let earth = direction(30. + margin + offset, 2. * radius);
            assert_eq!(t.availability(Some(id()), Some(earth), None), offset > 0.);
        }
    }
    let wide = tracker_with_sun_cone()
        .with_earth_limb_margin(30_f64.to_radians())
        .unwrap();
    assert!(!wide.availability(Some(id()), Some(direction(95., low)), None));
    assert!(wide.availability(Some(id()), Some(direction(100., low)), None));
    let blocked = tracker_with_sun_cone()
        .with_earth_limb_margin(std::f64::consts::PI)
        .unwrap();
    assert!(!blocked.availability(Some(id()), Some(direction(180., low)), None));
}

#[test]
fn earth_limb_rejects_invalid_margin_or_range() {
    for margin in [-0.01, std::f64::consts::PI + 0.01, f64::INFINITY, f64::NAN] {
        assert!(tracker_with_sun_cone().with_earth_limb_margin(margin).is_err());
    }
    let limb = tracker_with_sun_cone();
    for distance in [0., 1., 6_378_137., f64::INFINITY, f64::NAN] {
        assert!(!limb.availability(Some(id()), Some([0., 0., -distance]), None));
    }
}
#[test]
fn mounting_quaternion_order_and_noiseless_variant() {
    let o = q([0., 0., 1.], 0.3);
    let m = q([1., 0., 0.], -0.2);
    let a = q([0., 1., 0.], 0.5);
    let t = tracker([[1e-8, 0., 0.], [0., 1e-8, 0.], [0., 0., 1e-8]], o, m);
    let expected = mul(m, mul(o, a));
    let actual = t.noiseless_biasfree_measurement(a);
    for i in 0..4 {
        assert!((actual[i] - expected[i]).abs() < 1e-14)
    }
    assert_eq!(t.noiseless_biased_measurement(a), actual);
}
#[test]
fn noisy_measurement_is_finite_and_normalized() {
    let t = tracker(
        [[1e-12, 0., 0.], [0., 1e-12, 0.], [0., 0., 1e-12]],
        id(),
        id(),
    );
    let measured = t.noisy_biasfree_measurement(q([1., 2., -1.], 0.7));
    assert!(measured.iter().all(|x| x.is_finite()));
    assert!((measured.iter().map(|x| x * x).sum::<f64>().sqrt() - 1.).abs() < 1e-14);
    assert_eq!(t.noisy_biased_measurement(id()).len(), 4);
}
#[test]
fn residual_is_sign_invariant_and_jacobians_match_at_zero() {
    let t = tracker([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], id(), id());
    assert!(t.residual(id(), id()).iter().all(|x| x.abs() < 1e-14));
    let neg = id().map(|x| -x);
    assert!(t.residual(neg, id()).iter().all(|x| x.abs() < 1e-14));
    assert_eq!(
        t.jacobian_relative_quaternion(),
        [[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]]
    );
    assert_eq!(
        t.jacobian_relative_mrp([0.; 3]),
        [[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]]
    );
    assert_eq!(
        t.jacobian_relative_angle_vector([0.; 3]),
        [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    );
}
#[test]
fn information_is_zero_when_disabled() {
    let mut t = tracker([[1., 0., 0.], [0., 2., 0.], [0., 0., 3.]], id(), id());
    assert!(t.fisher_information_matrix()[0][0] > 0.);
    t.sensor.enabled = false;
    assert_eq!(t.fisher_information_matrix(), [[0.; 3]; 3]);
    assert!(!t.availability(None, None, None));
}

// Star-field gates. Expected values come from hand geometry: with the
// identity mounting, the tracker +Z axis in inertial coordinates is the
// third row of the active rotation matrix of the attitude.
fn tilted(angle_deg: f64) -> [f64; 3] {
    // +Z tilted toward +X by angle: an explicit hand rotation about +Y.
    let a = angle_deg.to_radians();
    [a.sin(), 0., a.cos()]
}
fn five_star_catalogue() -> std::sync::Arc<star_catalogue_native::StarCatalogue> {
    let dirs = vec![tilted(0.), tilted(2.), tilted(4.), tilted(6.), tilted(8.)];
    std::sync::Arc::new(
        star_catalogue_native::StarCatalogue::new(dirs, vec![1., 2., 3., 4., 5.], None, None).unwrap(),
    )
}
#[test]
fn boresight_matches_hand_rotation() {
    let t = tracker([[1e-8, 0., 0.], [0., 1e-8, 0.], [0., 0., 1e-8]], id(), id());
    // 30 deg about +X: R = [[1,0,0],[0,c,-s],[0,s,c]], third row [0, s, c].
    let b = t.boresight_inertial(q([1., 0., 0.], 30f64.to_radians()));
    let expected = [0., 0.5, 3f64.sqrt() / 2.];
    for i in 0..3 {
        assert!((b[i] - expected[i]).abs() < 1e-15);
    }
}
#[test]
fn min_stars_thresholds_on_a_synthetic_catalogue() {
    let noise = [[1e-8, 0., 0.], [0., 1e-8, 0.], [0., 0., 1e-8]];
    for (min_stars, expected) in [(4, true), (5, true), (6, false)] {
        let mut t = tracker(noise, id(), id());
        t.set_star_gates(min_stars, 10f64.to_radians(), Some(five_star_catalogue()), 0.)
            .unwrap();
        assert_eq!(
            t.availability_with_stars(Some(id()), None, None, None, None, 6_378_137.),
            expected
        );
    }
    // A 7 deg star FOV holds only the four stars at 0-6 deg.
    let mut t = tracker(noise, id(), id());
    t.set_star_gates(5, 7f64.to_radians(), Some(five_star_catalogue()), 0.).unwrap();
    assert!(!t.availability_with_stars(Some(id()), None, None, None, None, 6_378_137.));
    // Defaults change nothing and min_stars > 0 alone takes the default catalogue.
    let mut t = tracker(noise, id(), id());
    assert!(t.star_catalogue.is_none() && t.min_stars == 0 && t.moon_exclusion_half_angle == 0.);
    t.set_star_gates(1, 10f64.to_radians(), None, 0.).unwrap();
    assert_eq!(t.star_catalogue.as_ref().unwrap().len(), 30);
    assert!(t.set_star_gates(1, 0., None, 0.).is_err());
    assert!(t.set_star_gates(1, 0.1, None, -0.1).is_err());
}
#[test]
fn moon_exclusion_cone_by_hand() {
    let noise = [[1e-8, 0., 0.], [0., 1e-8, 0.], [0., 0., 1e-8]];
    let mut t = tracker(noise, id(), id());
    t.set_star_gates(0, 10f64.to_radians(), None, 10f64.to_radians()).unwrap();
    let moon = |deg: f64| tilted(deg).map(|x| x * 3.844e8);
    assert!(!t.availability_with_stars(Some(id()), None, None, Some(moon(9.)), None, 6_378_137.));
    assert!(t.availability_with_stars(Some(id()), None, None, Some(moon(11.)), None, 6_378_137.));
    assert!(t.availability_with_stars(Some(id()), None, None, None, None, 6_378_137.));
    // Off by default: a Moon on the boresight does not blind the tracker.
    let t = tracker(noise, id(), id());
    assert!(t.availability_with_stars(Some(id()), None, None, Some(moon(0.)), None, 6_378_137.));
}
