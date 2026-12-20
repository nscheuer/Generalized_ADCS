//! Native tests of the Rust star catalogue against hand geometry and the
//! published Bright Star Catalogue entries.

// Tests index several arrays at once, like the reference formulas.
#![allow(clippy::needless_range_loop)]

use crate::star_catalogue::{count_visible, disc_cosine, StarCatalogue, MOON_RADIUS_M};

const DEG: f64 = std::f64::consts::PI / 180.0;

fn direction(ra_deg: f64, dec_deg: f64) -> [f64; 3] {
    let (ra, dec) = (ra_deg * DEG, dec_deg * DEG);
    [dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin()]
}
fn rotated_about_y(angle_deg: f64) -> [f64; 3] {
    // +X rotated by angle about +Y toward -Z: an explicit hand rotation.
    let a = angle_deg * DEG;
    [a.cos(), 0.0, -a.sin()]
}

#[test]
fn sorts_brightest_first_and_normalises() {
    let c = StarCatalogue::new(
        vec![[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
        vec![1.0, -1.0, 1.0],
        Some(vec![7, 5, 3]),
        None,
    )
    .unwrap();
    assert_eq!(c.ids(), &[5, 3, 7]);
    assert_eq!(c.vmag(), &[-1.0, 1.0, 1.0]);
    assert_eq!(c.directions()[0], [0.0, 1.0, 0.0]);
    assert!(StarCatalogue::new(vec![[0.0; 3]], vec![1.0], None, None).is_err());
    assert!(StarCatalogue::new(vec![[1.0, 0.0, 0.0]], vec![], None, None).is_err());
}

#[test]
fn default_catalogue_matches_022_table() {
    let c = StarCatalogue::default_catalogue();
    assert_eq!(c.len(), 30);
    assert_eq!(c.ids()[0], 32349); // Sirius
    assert_eq!(c.names()[0], "Sirius");
    let sirius = direction(101.287, -16.716);
    for i in 0..3 {
        assert!((c.directions()[0][i] - sirius[i]).abs() < 1e-15);
    }
    assert_eq!(*c.ids().last().unwrap(), 746); // Caph, Vmag 2.27
}

#[test]
fn bright_star_catalogue_counts_and_published_positions() {
    let path = StarCatalogue::bright_star_path();
    let c = StarCatalogue::bright_star(Some(6.5), &path).unwrap();
    assert_eq!(c.len(), 8404);
    let all = StarCatalogue::bright_star(None, &path).unwrap();
    assert_eq!(all.len(), 9096); // 14 removed entries have no position
    // HR 2491 (Sirius): 06h45m08.9s -16d42m58s, Vmag -1.46.
    assert_eq!(c.ids()[0], 2491);
    assert_eq!(c.vmag()[0], -1.46);
    let sirius = direction(15.0 * (6.0 + 45.0 / 60.0 + 8.9 / 3600.0), -(16.0 + 42.0 / 60.0 + 58.0 / 3600.0));
    for i in 0..3 {
        assert!((c.directions()[0][i] - sirius[i]).abs() < 1e-15);
    }
    // HR 2326 (Canopus) is second, HR 7001 (Vega) has Vmag 0.03.
    assert_eq!(c.ids()[1], 2326);
    let vega = c.ids().iter().position(|&id| id == 7001).unwrap();
    assert_eq!(c.vmag()[vega], 0.03);
    assert!(StarCatalogue::bright_star(Some(6.5), std::path::Path::new("missing.dat")).is_err());
}

#[test]
fn field_of_view_earth_and_moon_discs() {
    // Stars at 0, 4.9 and 5.1 deg from +X toward -Z; a 5 deg half-angle FOV.
    let dirs = vec![rotated_about_y(0.0), rotated_about_y(4.9), rotated_about_y(5.1)];
    let c = StarCatalogue::new(dirs.clone(), vec![1.0, 2.0, 3.0], None, None).unwrap();
    let boresight = [1.0, 0.0, 0.0];
    let none = [0.0; 3];
    assert_eq!(c.visible_stars(boresight, 5.0 * DEG, none, 6.378137e6, none).unwrap(), vec![0, 1]);
    // Earth: spacecraft at 7000 km on -X sees the Earth along +X, angular
    // radius asin(6378.137 / 7000) = 65.67 deg, hiding every star.
    let position = [-7.0e6, 0.0, 0.0];
    assert!(c.visible_stars(boresight, 5.0 * DEG, position, 6.378137e6, none).unwrap().is_empty());
    // Moon at 384,400 km along the star 0.2 deg from it is hidden (disc
    // radius asin(1737.4 / 384400) = 0.259 deg); one 0.3 deg away is not.
    let moon_dir = rotated_about_y(0.0);
    let moon = moon_dir.map(|x| x * 3.844e8);
    let near = StarCatalogue::new(
        vec![rotated_about_y(0.2), rotated_about_y(0.3)],
        vec![1.0, 2.0],
        None,
        None,
    )
    .unwrap();
    assert_eq!(near.visible_stars(boresight, 5.0 * DEG, none, 6.378137e6, moon).unwrap(), vec![1]);
    let expected = (1.0 - (MOON_RADIUS_M / 3.844e8_f64).powi(2)).sqrt();
    assert!((disc_cosine(MOON_RADIUS_M, 3.844e8) - expected).abs() < 1e-16);
    // Counting stops at stop_at.
    assert_eq!(count_visible(&dirs, boresight, 5.0 * DEG, none, 6.378137e6, none, 1), 1);
    assert_eq!(c.count_visible_stars(boresight, 5.0 * DEG, none, 6.378137e6, none, 0), 2);
}

#[test]
fn sky_queries() {
    let c = StarCatalogue::new(
        vec![direction(359.0, 0.0), direction(1.0, 10.0), direction(180.0, -30.0)],
        vec![1.0, 2.0, 3.0],
        None,
        None,
    )
    .unwrap();
    // RA box wrapping through zero.
    assert_eq!(c.stars_in_region(358.0 * DEG, 2.0 * DEG, -5.0 * DEG, 15.0 * DEG, None).unwrap(), vec![0, 1]);
    assert_eq!(c.stars_in_region(358.0 * DEG, 2.0 * DEG, -5.0 * DEG, 5.0 * DEG, None).unwrap(), vec![0]);
    assert_eq!(c.stars_in_cone([1.0, 0.0, 0.0], 11.0 * DEG, None).unwrap(), vec![0, 1]);
    assert_eq!(c.stars_in_cone([1.0, 0.0, 0.0], 11.0 * DEG, Some(1.5)).unwrap(), vec![0]);
    assert!(c.stars_in_region(0.0, 1.0, 0.5, 0.1, None).is_err());
}
