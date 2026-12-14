"""Python boundary of the native star catalogues and star-tracker gates."""

from importlib import import_module

import numpy as np
import pytest

from GenADCS.backends.shared.simulationresult.satellite_configuration import (
    from_satellite,
    to_satellite,
)

NATIVE = ("cpp", "rust")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _environment(name):
    return import_module(f"GenADCS.backends.{name}.environment")


def _sensors(name):
    return import_module(f"GenADCS.backends.{name}.hardware.ADCS_subsystem.sensors")


@pytest.mark.parametrize("name", NATIVE)
def test_catalogue_conversion_and_errors(name) -> None:
    StarCatalogue = _environment(name).StarCatalogue
    c = StarCatalogue([[2, 0, 0], [0, 3, 0]], np.array([1.0, -1.0]), [7, 5], ["a", "b"])
    assert len(c) == 2
    assert np.asarray(c.ids).dtype == np.int64 and list(c.ids) == [5, 7]
    assert c.names == ["b", "a"] and c.source is None
    assert np.asarray(c.directions).shape == (2, 3)
    np.testing.assert_array_equal(c.directions[0], [0.0, 1.0, 0.0])
    assert StarCatalogue(np.eye(3), [1.0, 2.0, 3.0]).names is None
    r = StarCatalogue.from_ra_dec([0.0], [np.pi / 2], [1.0])
    np.testing.assert_allclose(r.directions[0], [0.0, 0.0, 1.0], atol=1e-16)
    assert StarCatalogue.default().source == {"kind": "default"}
    assert StarCatalogue.bright_star(3.0).source == {"kind": "bright_star", "max_vmag": 3.0}
    assert StarCatalogue.bright_star(None).source == {"kind": "bright_star", "max_vmag": None}
    for bad in ([[0.0, 0.0, 0.0]], [[np.nan, 0.0, 1.0]]):
        with pytest.raises(ValueError):
            StarCatalogue(bad, [1.0])
    with pytest.raises(ValueError):
        StarCatalogue([[1.0, 0.0, 0.0]], [1.0, 2.0])
    with pytest.raises(ValueError):
        c.visible_stars([0.0, 0.0, 0.0], 0.1)
    with pytest.raises(ValueError):
        c.stars_in_cone([1.0, 0.0, 0.0], 4.0)
    indices = c.visible_stars([0.0, 1.0, 0.0], 0.1, position=None, moon=None)
    assert np.asarray(indices).dtype == np.int64 and list(indices) == [0]
    assert c.count_visible_stars([0.0, 1.0, 0.0], 0.1) == 1


@pytest.mark.parametrize("name", NATIVE)
def test_tracker_takes_catalogues_from_any_backend(name) -> None:
    AutonomousStarTracker = _sensors(name).AutonomousStarTracker
    for source in ("python", "cpp", "rust"):
        catalogue = _environment(source).StarCatalogue(
            [[0.0, 0.0, 1.0], [0.0, 0.1, 1.0]], [1.0, 2.0])
        tracker = AutonomousStarTracker(
            np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3), np.zeros(3),
            min_stars=2, star_catalogue=catalogue, moon_exclusion_half_angle=0.1,
        )
        assert (tracker.min_stars, tracker.moon_exclusion_half_angle) == (2, 0.1)
        assert not tracker.use_environment_catalogue
        assert len(tracker.star_catalogue) == 2
        assert tracker.availability(IDENTITY)
        assert not tracker.availability(IDENTITY, moon_inertial=np.array([0.0, 0.0, 3.8e8]))
    plain = AutonomousStarTracker(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3), np.zeros(3))
    assert plain.star_catalogue is None and plain.min_stars == 0
    assert plain.star_fov_half_angle == pytest.approx(np.deg2rad(10.0), abs=0.0)
    inherited = AutonomousStarTracker(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3),
                                      np.zeros(3), min_stars=1)
    assert inherited.use_environment_catalogue
    assert len(inherited.star_catalogue) == 30
    with pytest.raises(TypeError):  # the gates are keyword-only
        AutonomousStarTracker(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3),
                              np.zeros(3), np.pi, False, 0.0, 2)
    for kwargs in ({"min_stars": -1}, {"star_fov_half_angle": 0.0},
                   {"moon_exclusion_half_angle": -0.1}):
        with pytest.raises(ValueError):
            AutonomousStarTracker(np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3),
                                  np.zeros(3), **kwargs)


@pytest.mark.parametrize("backend, name", (("C", "cpp"), ("Rust", "rust")))
@pytest.mark.parametrize("kind", ("plain", "default", "bright_star", "custom"))
def test_saved_configuration_round_trips_the_gates(
    backend: str, name: str, kind: str
) -> None:
    hardware = import_module(f"GenADCS.backends.{name}.hardware")
    tracker_type = _sensors(name).AutonomousStarTracker
    catalogue_type = _environment(name).StarCatalogue
    args = (np.zeros(3), IDENTITY, IDENTITY, 1.0, 1e-8 * np.eye(3), np.zeros(3))
    catalogue = None
    source = None
    if kind == "plain":
        tracker = tracker_type(*args)
    else:
        if kind == "default":
            catalogue = catalogue_type.default()
            source = {"kind": "default"}
        elif kind == "bright_star":
            catalogue = catalogue_type.bright_star(4.0)
            source = {"kind": "bright_star", "max_vmag": 4.0}
        else:
            catalogue = catalogue_type([[0.0, 0.0, 1.0]], [1.0], [42])
        tracker = tracker_type(
            *args,
            fov_half_angle=0.5,
            min_stars=2,
            star_fov_half_angle=0.2,
            star_catalogue=catalogue,
            moon_exclusion_half_angle=0.3,
        )

    satellite = hardware.Satellite(
        hardware.SatelliteGeometry(1.0, np.eye(3), []),
        hardware.ADCSSubsystem(sensors=[tracker]),
    )
    config = from_satellite(satellite, backend)
    rebuilt = to_satellite(config, backend).adcs.sensors[0]
    assert isinstance(rebuilt, tracker_type)
    assert rebuilt.fov_half_angle == tracker.fov_half_angle
    if catalogue is None:
        assert rebuilt.star_catalogue is None
        assert rebuilt.min_stars == 0
        assert rebuilt.star_fov_half_angle == pytest.approx(np.deg2rad(10.0))
        assert rebuilt.moon_exclusion_half_angle == 0.0
        return

    assert rebuilt.min_stars == 2
    assert rebuilt.star_fov_half_angle == 0.2
    assert rebuilt.moon_exclusion_half_angle == 0.3
    restored = rebuilt.star_catalogue
    assert restored.source == source
    assert len(restored) == len(catalogue)
    np.testing.assert_array_equal(restored.ids, catalogue.ids)
    if kind == "custom":
        np.testing.assert_array_equal(restored.directions, catalogue.directions)
        np.testing.assert_array_equal(restored.vmag, catalogue.vmag)


@pytest.mark.parametrize("name", NATIVE)
def test_environment_catalogue_constructor_and_assignment(name) -> None:
    env = _environment(name)
    assert env.Environment().star_catalogue is None
    for source in ("python", "cpp", "rust"):
        stars = _environment(source).StarCatalogue([[0, 0, 1]], [1.0], [42])
        sky = env.Environment(star_catalogue=stars)
        np.testing.assert_array_equal(sky.star_catalogue.ids, [42])
        sky.star_catalogue = env.StarCatalogue.default()
        assert len(sky.star_catalogue) == 30
        sky.star_catalogue = None
        assert sky.star_catalogue is None
