"""``SatelliteResult.to_satellite()`` rebuilds the exact satellite from the HDF5 groups.

Each object is written to an HDF5 file and read back before it is rebuilt, so
the tests cover the stored form and not only the tree in memory. The rebuilt
object is compared with the original field by field (``_compare.differences``,
which does not use the codec). Loading a file never unpickles: blocks written
by 3.0 pre-releases with pickled parts are refused with a clear error.
"""

from __future__ import annotations

import base64
import copy
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from GenADCS.backends.shared.simulationresult import SimulationResult
from GenADCS.backends.shared.simulationresult.configuration import (
    CodecError,
    NotStoredError,
    satellite_codec,
    tree,
)

from ._compare import differences
from .conftest import (
    IDENTITY,
    LIMB_MARGIN,
    SEQUENTIAL,
    ZERO,
    geometry,
    hardware_objects,
    load_backend,
    make_estimator,
    module_of,
    record_names,
    rich_satellite,
    run_rich,
    assert_identical,
)


def through_hdf5(block, tmp_path):
    """Write ``block`` to a file as the result does and read it back."""
    path = tmp_path / "block.h5"
    with h5py.File(path, "w") as file:
        tree.write_tree(file.create_group("configuration"), {"block": block})
    with h5py.File(path, "r") as file:
        return tree.read_tree(file["configuration"])["block"]


def stored(satellite, tmp_path, backend=None):
    """The satellite rebuilt from its stored block."""
    return satellite_codec.decode_satellite(through_hdf5(satellite_codec.encode_satellite(satellite), tmp_path),
                                            backend)


def _class_names(entry):
    """The class names of an entry, nested ones included, in order."""
    if isinstance(entry, dict):
        own = [entry["name"]] if entry.get("kind") == "builtin" else []
        return own + [name for value in entry.values() for name in _class_names(value)]
    if isinstance(entry, list):
        return [name for value in entry for name in _class_names(value)]
    return []


def test_nested_conditions_decode_once_per_object(api, monkeypatch) -> None:
    hw = api.hardware
    condition = hw.RateBelow(10.0)
    # Alternating operators keep the tree nested even on backends that
    # flatten a chain of conjunctions.
    depth = 8
    for level in range(depth):
        combine = hw.Or if level % 2 else hw.And
        condition = combine((hw.RateBelow(10.0), condition))
    entry = satellite_codec.encode_value(condition, satellite_codec._Context(api.backend))
    decode = satellite_codec.decode_object
    visits = []

    def counted(item, ctx):
        visits.append(item["name"])
        return decode(item, ctx)

    monkeypatch.setattr(satellite_codec, "decode_object", counted)
    restored = satellite_codec.decode_value(entry, satellite_codec._Context(api.backend))
    assert len(visits) == 2 * depth + 1
    assert visits == _class_names(entry)
    assert differences(condition, restored, "condition") == []


def test_constructor_cannot_modify_saved_array(monkeypatch) -> None:
    from GenADCS.backends.python.hardware.ADCS_subsystem.goals import QuaternionGoal

    goal = QuaternionGoal(IDENTITY, rate=np.array([1.0, -0.0, 3.0]))
    entry = satellite_codec.encode_value(goal, satellite_codec._Context("Python"))
    init = QuaternionGoal.__init__

    def changing_init(self, quaternion, rate=None):
        rate.fill(0.0)
        init(self, quaternion, rate)

    monkeypatch.setattr(QuaternionGoal, "__init__", changing_init)
    restored = satellite_codec.decode_value(entry, satellite_codec._Context("Python"))
    assert restored.rate.tobytes() == goal.rate.tobytes()


def test_rebuilt_satellite_equals_the_original_field_by_field(api, tmp_path) -> None:
    sat = rich_satellite(api)
    result = run_rich(api, sat)
    config = result.satellites["sat_000"].satellite_config
    assert config["version"] == 1 and "unsaved" not in config
    rebuilt = SimulationResult.load(result.save(tmp_path / "result.h5")).satellites["sat_000"].to_satellite()
    fresh = rich_satellite(api)  # the run advanced ``sat``

    assert type(rebuilt) is type(fresh)
    assert [w.name for w in rebuilt.adcs.reaction_wheels] == ["rw_x", "rw_y", "rw_z"]
    assert [w.enabled for w in rebuilt.adcs.reaction_wheels] == [True, True, False]
    assert [m.enabled for m in rebuilt.adcs.magnetorquers] == [True, False, True]
    assert [s.enabled for s in rebuilt.adcs.sensors] == [True, True, True, False]
    assert type(rebuilt.adcs.controller).__name__ == "AttitudeController"
    assert [m.name for m in rebuilt.adcs.state_machine.modes] == ["detumble", "point", "safe"]
    assert rebuilt.obc.fdir.monitors[0].name == "spin"
    assert rebuilt.adcs.sensors[2].earth_limb_margin == LIMB_MARGIN
    assert rebuilt.state_machine.mode == "science"
    assert differences(fresh, rebuilt, "satellite") == []
    # The comparison is not blind: one changed gain is found.
    rebuilt.adcs.reaction_wheels[1].max_torque = 3e-3
    assert differences(fresh, rebuilt, "satellite") != []


@pytest.mark.parametrize("target", ("python", "cpp", "rust"))
def test_every_hardware_object_round_trips(api, target, tmp_path) -> None:
    """Equal on its own backend, through HDF5; and rebuilt as the same classes on every other backend."""
    other = load_backend(target)
    for obj in hardware_objects(api):
        name = type(obj).__name__
        entry = through_hdf5(satellite_codec.encode_value(obj, satellite_codec._Context(api.backend)), tmp_path)
        same = satellite_codec.decode_value(entry, satellite_codec._Context(api.backend))
        assert type(same) is type(obj)
        assert differences(obj, same, name) == []

        rebuilt = satellite_codec.decode_value(entry, satellite_codec._Context(other.backend, keep_backends=False))
        assert type(rebuilt).__name__ == name
        assert type(rebuilt).__module__ in ("builtins",) or f"backends.{target}" in type(rebuilt).__module__
        again = satellite_codec.encode_value(rebuilt, satellite_codec._Context(other.backend))
        assert sorted(_class_names(again)) == sorted(_class_names(entry)), name


def test_every_sensor_kind_keeps_its_fields(api, tmp_path) -> None:
    bias = module_of(api, "bias")
    s = api.sensors
    axis = np.array([1.0, 0.0, 0.0])
    half = np.radians([20.0, 15.0])
    sensors = [
        s.Gyroscope(ZERO, IDENTITY, IDENTITY, np.inf, np.eye(3) * 1e-8, bias.RandomWalkBias(1e-4, 2e-4)),
        s.Magnetometer(np.array([0.01, 0.0, -0.02]), IDENTITY, IDENTITY, 1e-3, np.eye(3) * 1e-16,
                       np.array([1e-7, 0.0, -2e-7])),
        s.Accelerometer(ZERO, IDENTITY, IDENTITY, 50.0, np.eye(3) * 1e-6, np.zeros(3)),
        s.CoarseSunSensor(ZERO, IDENTITY, IDENTITY, axis, 0.3, 1.0, 9e-8, bias.RandomWalkBias(3e-6, 0.03),
                          np.pi / 2, estimate_bias=True),
        s.FineSunSensor(ZERO, IDENTITY, IDENTITY, np.eye(2) * 1e-8, np.zeros(2), half),
        s.FineEarthSensor(ZERO, IDENTITY, IDENTITY, np.eye(2) * 1e-8, np.zeros(2), half),
        s.GNSS(np.eye(6) * 4.0, np.zeros(6)),
        s.AutonomousStarTracker(ZERO, IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-8, np.zeros(3),
                                fov_half_angle=np.radians(10.0), earth_limb_margin=LIMB_MARGIN),
    ]
    if hasattr(s, "CoarseSunSensorPair"):
        sensors.append(s.CoarseSunSensorPair(ZERO, IDENTITY, IDENTITY, axis, (0.3, 0.2), 9e-8, 0.0))
    sensors[1].enabled = False
    hw = api.hardware
    sat = hw.Satellite(geometry(api), hw.ADCSSubsystem(sensors=sensors))
    rebuilt = stored(sat, tmp_path).adcs.sensors
    assert [type(x).__name__ for x in rebuilt] == [type(x).__name__ for x in sensors]
    assert isinstance(rebuilt, tuple)
    assert differences(tuple(sensors), rebuilt, "sensors") == []
    assert rebuilt[0].saturation_value == np.inf and rebuilt[1].enabled is False
    assert rebuilt[3].estimate_bias and rebuilt[3].bias == 0.03


def test_every_actuator_kind_keeps_its_fields(api, tmp_path) -> None:
    hw = api.hardware
    wheel = hw.ReactionWheel(np.array([0.01, 0.02, 0.03]), np.array([0.0, 0.6, 0.8]), 1.2e-5, 2e-3, 1e-2)
    wheel.name, wheel.enabled = "rw_a", False
    rod = hw.Magnetorquer(ZERO, np.array([1.0, 0.0, 0.0]), 0.2)
    rod.name = "mtq_a"
    thruster = hw.Thruster(np.array([0.0, 0.0, -0.1]), np.array([0.0, 0.0, 1.0]), 0.1, 200.0)
    thruster.name, thruster.enabled = "thr", False
    sat = hw.Satellite(geometry(api), hw.ADCSSubsystem([wheel], [rod], [thruster]))
    adcs = stored(sat, tmp_path).adcs
    for original, rebuilt in ((wheel, adcs.reaction_wheels[0]), (rod, adcs.magnetorquers[0]),
                              (thruster, adcs.thrusters[0])):
        assert type(rebuilt) is type(original)
        assert differences(original, rebuilt, type(original).__name__) == []
    assert (adcs.reaction_wheels[0].name, adcs.reaction_wheels[0].enabled) == ("rw_a", False)
    assert (adcs.thrusters[0].name, adcs.thrusters[0].enabled) == ("thr", False)


def test_shared_estimator_identity_round_trips(api, tmp_path) -> None:
    """Mode changes preserve history only when the estimator is the same instance."""
    first = make_estimator(api, "AttitudeMEKF")
    second = make_estimator(api, "AttitudeMEKF")
    single = make_estimator(api, "AttitudeMEKF")
    models = [first, second, first, single, second]
    encoded = satellite_codec.encode_value(models, satellite_codec._Context(api.backend))
    assert "estimator_id" not in encoded[3]
    restored = satellite_codec.decode_value(through_hdf5(encoded, tmp_path), satellite_codec._Context(api.backend))
    assert restored[0] is restored[2]
    assert restored[1] is restored[4]
    assert len({id(estimator) for estimator in restored}) == 3


def test_shared_mode_estimators_survive_the_file(tmp_path) -> None:
    api = load_backend("python")
    hw = api.hardware
    sat = rich_satellite(api)
    shared = make_estimator(api, "AttitudeMEKF")

    def machine(satellite, estimator):
        return hw.ADCSStateMachine(initial="detumble", modes=[
            hw.ADCSMode("detumble", estimator=satellite.adcs.estimator),
            hw.ADCSMode("point", estimator=estimator),
            hw.ADCSMode("safe", estimator=estimator),
        ], timeline=[(1.0, "point"), (2.0, "safe")])

    sat.adcs.state_machine = machine(sat, shared)
    restored = stored(sat, tmp_path)
    detumble, point, safe = restored.adcs.state_machine.modes
    assert detumble.estimator is restored.adcs.estimator
    assert point.estimator is safe.estimator
    assert point.estimator is not detumble.estimator
    assert_identical(run_rich(api, sat), run_rich(api, restored))


def test_invalid_estimator_references_are_rejected() -> None:
    api = load_backend("python")
    estimator = make_estimator(api, "AttitudeMEKF")
    first, ref = satellite_codec.encode_value([estimator, estimator], satellite_codec._Context(api.backend))
    for entries in ([ref], [first, dict(first)], [first, {"estimator_ref": False}],
                    [dict(first, name="NoController")]):
        with pytest.raises(CodecError, match="estimator"):
            satellite_codec.decode_value(entries, satellite_codec._Context(api.backend))


def test_tracker_catalogues_round_trip(api, tmp_path) -> None:
    catalogue = api.env.StarCatalogue
    hw = api.hardware
    for stars in (
        catalogue.default(),
        catalogue.bright_star(4.0),
        catalogue(np.array([[1., 0., 0.]]), np.array([2.]), ids=[42], names=["Test"]),
        None,  # the environment's catalogue
    ):
        sensor = api.sensors.AutonomousStarTracker(
            ZERO, IDENTITY, IDENTITY, 1.0, np.eye(3), ZERO, min_stars=1, star_catalogue=stars,
            moon_exclusion_half_angle=0.2,
        )
        sat = hw.Satellite(geometry(api), hw.ADCSSubsystem(sensors=[sensor]))
        block = through_hdf5(satellite_codec.encode_satellite(sat), tmp_path)
        entry = block["sensors"][0]["config"]["star_catalogue"]
        restored = satellite_codec.decode_satellite(block).adcs.sensors[0]
        assert restored.min_stars == 1
        assert restored.moon_exclusion_half_angle == 0.2
        assert restored.use_environment_catalogue is (stars is None)
        if stars is None:
            assert entry is None
            continue
        # A bundled catalogue is named; a user's is stored as arrays.
        assert ("directions" in entry["config"]) is (stars.source is None)
        assert type(restored.star_catalogue) is catalogue
        assert restored.star_catalogue.source == stars.source
        np.testing.assert_array_equal(restored.star_catalogue.ids, stars.ids)
        np.testing.assert_array_equal(restored.star_catalogue.directions, stars.directions)
        assert restored.star_catalogue.names == stars.names


def test_environment_catalogue_goes_with_the_satellite_and_stays_apart_in_the_inputs(api, tmp_path) -> None:
    """One star at the north pole: to_satellite() gives it to the tracker, to_inputs() leaves it in the environment."""
    north = api.env.StarCatalogue(np.array([[0.0, 0.0, 1.0]]), np.array([1.0]), ids=[42])
    tracker = api.sensors.AutonomousStarTracker(ZERO, IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-10, ZERO, min_stars=1)
    from .conftest import cartesian_state, satellite

    sat = satellite(api, sensors=False)
    sat.adcs.sensors = [tracker]
    env = api.env.Environment(magnetic_field=api.env.IGRF14(), ephemeris=api.env.DE421(), star_catalogue=north)

    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.5), tf=1.0, progress=False)
    result = api.simulate(sat, env, api.config.DynamicsConfig(), cartesian_state(api), solver, backend=api.backend)
    loaded = SimulationResult.load(result.save(tmp_path / "stars.h5"))
    alone = loaded.satellites["sat_000"].to_satellite().adcs.sensors[0]
    assert not alone.use_environment_catalogue
    np.testing.assert_array_equal(alone.star_catalogue.directions, [[0.0, 0.0, 1.0]])
    np.testing.assert_array_equal(alone.star_catalogue.ids, [42])
    inputs = loaded.to_inputs()
    assert inputs["satellite"].adcs.sensors[0].use_environment_catalogue
    np.testing.assert_array_equal(inputs["environment"].star_catalogue.ids, [42])
    assert_identical(result, loaded.rerun())


def test_gnss_and_orbit_estimators_round_trip(api, tmp_path) -> None:
    hw = api.hardware
    receiver = api.sensors.GNSS(np.eye(6), np.zeros(6))
    orbit = module_of(api, "hardware.ADCS_subsystem.estimator.orbit_estimator")
    options = dict(measurement_noise_frame="ecef", record=record_names(api, "estimated_position"))
    for estimator in (
        orbit.OrbitGNSS(**options),
        orbit.OrbitEKF(np.array([7e6, 0.0, 0.0]), np.array([0.0, 7500.0, 0.0]),
                       np.eye(6), 1e-6 * np.eye(6), gravity_degree=0, **options),
    ):
        adcs = hw.ADCSSubsystem(sensors=[receiver], orbit_estimator=estimator, use_estimated_orbit=False)
        restored = stored(hw.Satellite(geometry(api), adcs), tmp_path)
        rebuilt = restored.adcs.orbit_estimator
        assert not restored.adcs.use_estimated_orbit
        assert type(rebuilt) is type(estimator)
        assert set(rebuilt.record) == {"estimated_position"}
        assert rebuilt.measurement_noise_frame == "ecef"
        assert differences(estimator, rebuilt, "orbit_estimator") in ([], ["orbit_estimator.record"])


def test_goals_keep_boresight_and_roll_constraint(api, tmp_path) -> None:
    goals = module_of(api, "hardware.ADCS_subsystem.goals")
    hw = api.hardware
    axis = np.array([0.0, 0.6, 0.8])
    for name in ("SunGoal", "BFieldGoal", "AntiBFieldGoal", "PerpBFieldGoal", "NadirGoal"):
        goal = getattr(goals, name)(boresight=axis, constrain_roll=True)
        machine = hw.ADCSStateMachine(initial="point", modes=[hw.ADCSMode("point", goal=goal)])
        sat = hw.Satellite(geometry(api), hw.ADCSSubsystem(state_machine=machine))
        rebuilt = stored(sat, tmp_path).adcs.state_machine.modes[0].goal
        assert type(rebuilt) is type(goal)
        np.testing.assert_array_equal(rebuilt._boresight, axis)
        assert rebuilt.constrain_roll


@pytest.mark.parametrize("name", ["CoordinateGoal", "CoordinateFMCGoal"])
def test_coordinate_goals_keep_the_roll_constraint(api, name, tmp_path) -> None:
    goals = module_of(api, "hardware.ADCS_subsystem.goals")
    hw = api.hardware
    for constrain_roll in (False, True):
        goal = getattr(goals, name)(10.0, 20.0, 0.3, constrain_roll=constrain_roll)
        machine = hw.ADCSStateMachine(initial="point", modes=[hw.ADCSMode("point", goal=goal)])
        sat = hw.Satellite(geometry(api), hw.ADCSSubsystem(state_machine=machine))
        rebuilt = stored(sat, tmp_path).adcs.state_machine.modes[0].goal
        assert type(rebuilt) is type(goal)
        assert rebuilt.constrain_roll is constrain_roll
        # A file written before the option existed was run with roll fixed.
        entry = satellite_codec.encode_value(goal, satellite_codec._Context(api.backend))
        assert entry["config"].pop("constrain_roll") is constrain_roll
        for target in ("python", "cpp", "rust"):
            backend = load_backend(target).backend
            ctx = satellite_codec._Context(backend, keep_backends=backend == api.backend)
            assert satellite_codec.decode_value(entry, ctx).constrain_roll is True


@pytest.mark.parametrize("value", [
    np.float32(-np.inf), np.array([np.nan, -np.inf, np.inf, -0.0]), np.array(np.inf),
])
def test_nonfinite_hardware_values_keep_their_bits(value, tmp_path) -> None:
    ctx = satellite_codec._Context("Python")
    restored = satellite_codec.decode_value(through_hdf5(satellite_codec.encode_value(value, ctx), tmp_path), ctx)
    assert restored.dtype == value.dtype and restored.shape == value.shape
    assert restored.tobytes() == value.tobytes()


def test_whole_satellite_rebuilds_and_runs_on_every_backend(api, tmp_path) -> None:
    block = through_hdf5(satellite_codec.encode_satellite(rich_satellite(api, "AugmentedAttitudeMEKF")), tmp_path)
    for target in ("python", "cpp", "rust"):
        other = load_backend(target)
        rebuilt = satellite_codec.decode_satellite(block, other.backend)
        assert satellite_codec.objects_backend(rebuilt) == other.backend
        again = satellite_codec.encode_satellite(rebuilt)  # equal on the target backend, or it raises
        assert again["object_backend"] == other.backend
        assert sorted(_class_names(again)) == sorted(_class_names(block))
        assert tree.canonical(again["geometry"]) == tree.canonical(block["geometry"])
        result = run_rich(other, rebuilt)
        fields = result.satellites["sat_000"].fields
        # The estimate is recorded on the estimator's ticks (every second step).
        assert np.all(np.isfinite(fields["estimated_attitude"][::2])) and len(np.unique(fields["adcs_mode"])) > 1


def test_options_added_after_a_file_was_written_take_their_defaults(api) -> None:
    """A block without the star tracker's limb margin or the fine-sensor options rebuilds with them off.

    Underweighting is on by default now, but such a block was written while it was off.
    """
    block = copy.deepcopy(satellite_codec.encode_satellite(rich_satellite(api, "AttitudeSequentialUKF")))
    assert block["sensors"][2]["config"].pop("earth_limb_margin") == LIMB_MARGIN
    assert block["estimator"]["config"].pop("fine_sensor_underweighting") is True
    assert block["estimator"]["config"].pop("fine_sensor_no_reading_update") is True
    rebuilt = satellite_codec.decode_satellite(block)
    assert rebuilt.adcs.sensors[2].earth_limb_margin == 0.0
    assert rebuilt.adcs.estimator.fine_sensor_underweighting is False
    assert rebuilt.adcs.estimator.fine_sensor_no_reading_update is False
    assert "AttitudeSequentialUKF" in SEQUENTIAL


@pytest.mark.parametrize("name", ("CoordinateGoal", "CoordinateFMCGoal", "InFOV", "GroundStationElevationAbove"))
def test_altitude_saved_as_alt_loads_as_alt_km(api, name) -> None:
    """``alt_km`` was called ``alt`` in earlier files."""
    goals = module_of(api, "hardware.ADCS_subsystem.goals")
    original = getattr(goals if name.startswith("Coordinate") else api.hardware, name)(42.36, -71.09, alt_km=3.571)
    context = satellite_codec._Context(api.backend)
    entry = satellite_codec.encode_value(original, context)
    older = {**entry, "config": {("alt" if key == "alt_km" else key): value for key, value in entry["config"].items()}}
    assert "alt" in older["config"]
    rebuilt = satellite_codec.decode_value(older, context)
    assert rebuilt.alt_km == 3.571
    assert tree.canonical(satellite_codec.encode_value(rebuilt, context)) == tree.canonical(entry)


@pytest.mark.parametrize("name", ("CoordinateGoal", "CoordinateFMCGoal", "InFOV", "GroundStationElevationAbove"))
def test_alt_still_works_with_a_warning(api, name) -> None:
    goals = module_of(api, "hardware.ADCS_subsystem.goals")
    cls = getattr(goals if name.startswith("Coordinate") else api.hardware, name)
    with pytest.warns(DeprecationWarning, match="alt is now called alt_km"):
        assert cls(42.36, -71.09, alt=3.571).alt_km == 3.571
    with pytest.raises(TypeError):
        cls(42.36, -71.09, alt_km=1.0, alt=3.571)


class _Payload:
    ran = False

    def __reduce__(self):
        return (_mark_ran, ())


def _mark_ran():
    _Payload.ran = True
    return None


def test_loading_never_unpickles(api, tmp_path, monkeypatch) -> None:
    original = run_rich(api, rich_satellite(api))
    path = original.save(tmp_path / "result.h5")
    # A 3.0 pre-release file: no configuration groups, hardware parts as base64 pickles in a JSON attribute.
    with h5py.File(path, "r+") as file:
        del file["configuration"]
        group = file["sat_000"]
        del group["configuration"]
        legacy = {"geometry": {"mass": 4.0, "inertia": np.eye(3).tolist(), "center_of_mass": [0.0, 0.0, 0.0],
                               "panels": []},
                  "reaction_wheels": [], "magnetorquers": [],
                  "estimator": base64.b64encode(pickle.dumps(_Payload())).decode(), "state_machine": None}
        group.attrs["satellite_config"] = json.dumps(legacy)

    def refuse(*args, **kwargs):
        raise AssertionError("pickle.loads was called")

    monkeypatch.setattr(pickle, "loads", refuse)
    monkeypatch.setattr(pickle, "load", refuse)
    loaded = SimulationResult.load(path)
    assert_identical(original, loaded)
    with pytest.raises(ValueError, match="pickled Python objects, which GenADCS does not load"):
        loaded.satellites["sat_000"].to_satellite()
    assert not _Payload.ran


def test_no_module_of_the_result_layer_imports_pickle() -> None:
    import pathlib

    import GenADCS.backends.shared.simulationresult as package

    for path in pathlib.Path(package.__file__).parent.rglob("*.py"):
        text = path.read_text()
        assert "import pickle" not in text and "pickle.loads" not in text, path


def test_unknown_version_type_or_field_is_a_clear_error(api) -> None:
    block = satellite_codec.encode_satellite(rich_satellite(api))
    with pytest.raises(ValueError, match=r"Unsupported satellite configuration version 2; this GenADCS reads version 1"):
        satellite_codec.decode_satellite({**block, "version": 2})
    bad = copy.deepcopy(block)
    bad["controller"]["name"] = "WarpController"
    with pytest.raises(CodecError, match="unknown hardware type 'WarpController'"):
        satellite_codec.decode_satellite(bad)
    bad = copy.deepcopy(block)
    bad["reaction_wheels"][0]["config"]["flux_capacitor"] = 1.0
    with pytest.raises(CodecError, match=r"unknown ReactionWheel fields \['flux_capacitor'\]"):
        satellite_codec.decode_satellite(bad)
    # A class named in a file is never imported: only GenADCS hardware classes are created.
    bad = copy.deepcopy(block)
    bad["controller"] = {"kind": "custom", "class": "os:system", "config": {}}
    with pytest.raises(CodecError, match="unknown hardware entry kind 'custom'"):
        satellite_codec.decode_satellite(bad)


def test_a_part_that_cannot_be_stored_is_reported_not_dropped(api) -> None:
    base = __import__("GenADCS.backends.python.hardware.state_machine", fromlist=["StateMachine"]).StateMachine

    class Custom(base):
        pass

    sat = rich_satellite(api)
    sat.state_machine = Custom("science")
    with pytest.raises(NotStoredError, match="state_machine"):
        satellite_codec.encode_satellite(sat)
    block = satellite_codec.snapshot(sat)
    assert "state_machine" in block["unsaved"] and block["state_machine"] is None
    with pytest.raises(NotStoredError, match="state_machine"):
        satellite_codec.decode_satellite(block)


def test_a_changed_bundled_catalogue_is_saved_as_arrays(tmp_path) -> None:
    # Python only: the native catalogues return copies, so their bundled arrays cannot be changed in place.
    from GenADCS.backends.python.environment import StarCatalogue
    from GenADCS.backends.python.hardware import ADCSSubsystem, Satellite
    from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import AutonomousStarTracker

    from .conftest import load_backend

    api = load_backend("python")
    for change in (True, False):
        stars = StarCatalogue.default()
        if change:
            stars.directions[0] = [0.0, 0.0, 1.0]
        sensor = AutonomousStarTracker(ZERO, IDENTITY, IDENTITY, 1.0, np.eye(3), ZERO, min_stars=1,
                                       star_catalogue=stars)
        sat = Satellite(geometry(api), ADCSSubsystem(sensors=[sensor]))
        block = through_hdf5(satellite_codec.encode_satellite(sat), tmp_path)
        stored_entry = block["sensors"][0]["config"]["star_catalogue"]["config"]
        assert ("directions" in stored_entry) is change
        restored = satellite_codec.decode_satellite(block).adcs.sensors[0].star_catalogue
        np.testing.assert_array_equal(restored.directions, stars.directions)
        assert restored.source == stars.source


@pytest.mark.parametrize("physical", [False, True])
def test_augmented_legacy_prediction_settings(api, physical):
    module = module_of(api, "hardware.ADCS_subsystem.estimator.attitude_estimator")
    estimator = module.AugmentedAttitudeMEKF(
        IDENTITY, ZERO, np.eye(9), 0., estimate_external_torque=physical,
        propagation="dynamics", control_noise=np.array([0.002]),
        disturbance_torques=("gravity_gradient",),
    )
    entry = satellite_codec.encode_value(estimator, satellite_codec._Context(api.backend))
    rebuilt = satellite_codec.decode_value(entry, satellite_codec._Context(api.backend))
    assert rebuilt.propagation == "dynamics"
    assert tuple(rebuilt.disturbance_torques) == ("gravity_gradient",)
    np.testing.assert_array_equal(rebuilt.control_noise, [0.002])
    for key in ("propagation", "control_noise", "disturbance_torques"):
        del entry["config"][key]
    if physical:
        with pytest.warns(UserWarning, match="predates augmented"):
            legacy = satellite_codec.decode_value(entry, satellite_codec._Context(api.backend))
        assert legacy.propagation == "dynamics"
    else:
        legacy = satellite_codec.decode_value(entry, satellite_codec._Context(api.backend))
        assert legacy.propagation == "constant_rate"


def test_estimator_failure_policy_survives_hdf5(api: SimpleNamespace, tmp_path: Path) -> None:
    hw = api.hardware
    machine = hw.OBCStateMachine(
        initial="normal",
        modes=[hw.Mode("normal"), hw.Mode("safe")],
        transitions=[hw.Transition("normal", "safe", hw.EstimatorFailed())],
    )
    obc = hw.OBCSubsystem(state_machine=machine, estimator_failure="hold", estimator_hold_ticks=2)
    satellite = hw.Satellite(geometry=rich_satellite(api).geometry, obc=obc)
    restored = stored(satellite, tmp_path).obc
    assert restored.estimator_failure == "hold"
    assert restored.estimator_hold_ticks == 2
    condition = restored.state_machine.transitions[0].trigger
    assert isinstance(condition, hw.EstimatorFailed)


def test_read_only_restore_requires_an_exact_match() -> None:
    class ReadOnly:
        @property
        def axis(self):
            return np.array([1.0, 0.0, 0.0])

    device = ReadOnly()
    satellite_codec._set(device, "axis", np.array([1.0, 0.0, 0.0]))
    with pytest.raises(CodecError, match="ReadOnly.axis"):
        satellite_codec._set(device, "axis", np.array([0.0, 1.0, 0.0]))


def test_satellite_geometry_codec_covers_public_fields() -> None:
    from dataclasses import fields

    from GenADCS.backends.python.hardware import SatelliteGeometry, SatellitePanel

    assert {f.name for f in fields(SatellitePanel)} == set(satellite_codec._PANEL_FIELDS)
    assert {f.name for f in fields(SatelliteGeometry)} == {"mass", "inertia", "panels", "center_of_mass"}


def test_tracker_replay_distinguishes_legacy_cap_from_explicit_wide_sun_cone(
    api: SimpleNamespace,
) -> None:
    block = satellite_codec.encode_satellite(rich_satellite(api))
    entry = next(device for device in block["sensors"] if device["name"] == "AutonomousStarTracker")
    config = entry["config"]
    config.pop("sun_exclusion_half_angle", None)

    def restored_angle() -> float:
        restored = satellite_codec.decode_satellite(block)
        tracker = next(
            s for s in restored.adcs.sensors if type(s).__name__ == "AutonomousStarTracker"
        )
        return tracker.fov_half_angle

    config["fov_half_angle"] = np.pi
    assert restored_angle() == pytest.approx(np.pi / 2)
    assert config.pop("fov_half_angle") == np.pi
    assert restored_angle() == pytest.approx(np.pi / 2)
    config["fov_half_angle"] = {"numpy": "float64", "value": np.pi}
    assert restored_angle() == pytest.approx(np.pi / 2)
    config.pop("fov_half_angle")
    config["sun_exclusion_half_angle"] = float(np.deg2rad(120.0))
    assert restored_angle() == pytest.approx(np.deg2rad(120.0))
    saved = satellite_codec.encode_satellite(satellite_codec.decode_satellite(block))
    wide = next(device for device in saved["sensors"] if device["name"] == "AutonomousStarTracker")
    assert wide["config"]["sun_exclusion_half_angle"] == pytest.approx(np.deg2rad(120.0))
    config["fov_half_angle"] = np.pi
    with pytest.raises(CodecError, match="conflicting"):
        restored_angle()
