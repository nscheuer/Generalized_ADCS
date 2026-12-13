"""``SatelliteResult.to_satellite()`` rebuilds the exact satellite, from JSON only.

On each backend, a satellite with named and disabled actuators, sensors with a
bias model, an estimator (plain and augmented), a controller, an ADCS state
machine and an OBC with FDIR is simulated, saved to HDF5, loaded, rebuilt with
``to_satellite()`` and simulated again. The reference is the original run on
the same backend: every recorded field must have the same bytes.

The satellite block is JSON. Loading a file never unpickles: blocks written by
3.0 pre-releases with pickled parts are refused with a clear error.
"""

from __future__ import annotations

import base64
import json
import pickle

import h5py
import numpy as np
import pytest

from GenADCS.backends.shared.runconfig import (
    NotSavedYetError,
    RunConfig,
    satellite_codec,
)
from GenADCS.backends.shared.runconfig.codecs import CodecError
from GenADCS.backends.shared.simulationresult import SimulationResult

from .conftest import (
    IDENTITY,
    ZERO,
    cartesian_state,
    environment,
    geometry,
    load_backend,
)

ESTIMATORS = ("AttitudeMEKF", "AttitudeSequentialUKF", "AugmentedAttitudeMEKF", "AugmentedAttitudeSRUKF")
SEQUENTIAL = ("AttitudeSequentialUKF", "AttitudeSequentialSRUKF")
LIMB_MARGIN = float(np.radians(5.0))


def _module(api, path):
    return __import__(f"GenADCS.backends.{api.name}.{path}", fromlist=["_"])


def _record(api, name):
    # The C++ constructor takes a set, the Rust one a sequence.
    return {name} if api.name == "cpp" else (name,)


def _estimator(api, kind):
    est = _module(api, "hardware.ADCS_subsystem.estimator.attitude_estimator")
    q = np.array([0.96, 0.1, -0.2, 0.15]) / np.linalg.norm([0.96, 0.1, -0.2, 0.15])
    rate = np.array([0.01, -0.02, 0.03])
    if kind.startswith("Augmented"):
        # Gyro bias estimated (3 states) on top of the 6 attitude/rate states.
        cov = np.diag([1e-2] * 3 + [1e-4] * 3 + [1e-6] * 3)
        extra = dict(sensor_bias_psd=np.full(3, 1e-12), initial_sensor_bias=np.zeros(3))
        if kind != "AugmentedAttitudeMEKF":
            extra.update(alpha=1e-3, beta=2.0, kappa=0.0)
        return getattr(est, kind)(q, rate, cov, 1e-10, record=_record(api, "estimated_sensor_biases"), **extra)
    # The EKF keeps the full quaternion (7 states); the others an attitude error (6).
    cov = np.diag([1e-2] * (4 if kind == "AttitudeEKF" else 3) + [1e-4] * 3)
    # Both fine-sensor options are off by default: save them switched on.
    options = (dict(fine_sensor_underweighting=True, fine_sensor_no_reading_update=True)
               if kind in SEQUENTIAL else {})
    return getattr(est, kind)(q, rate, cov, 1e-10, record=_record(api, "estimated_attitude"), **options)


def rich_satellite(api, estimator="AttitudeMEKF"):
    """Every part to_satellite() must bring back, built with ``api``'s classes."""
    hw = api.hardware
    goals = _module(api, "hardware.ADCS_subsystem.goals")
    bias = _module(api, "bias")
    wheels = [hw.ReactionWheel(ZERO, axis, 1.2e-5, 2e-3, 1e-2) for axis in np.eye(3)]
    for wheel, name in zip(wheels, ("rw_x", "rw_y", "rw_z")):
        wheel.name = name
    wheels[2].enabled = False
    magnetorquers = [hw.Magnetorquer(ZERO, axis, 0.2) for axis in np.eye(3)]
    for device, name in zip(magnetorquers, ("mtq_x", "mtq_y", "mtq_z")):
        device.name = name
    magnetorquers[1].enabled = False
    adcs = hw.ADCSSubsystem(wheels, magnetorquers)
    gyro = api.sensors.Gyroscope(ZERO, IDENTITY, IDENTITY, 10.0, np.eye(3) * 1e-8,
                                 bias.RandomWalkBias(1e-4, 2e-4),
                                 estimate_bias=estimator.startswith("Augmented"))
    magnetometer = api.sensors.Magnetometer(ZERO, IDENTITY, IDENTITY, 1e-3, np.eye(3) * 1e-16, np.zeros(3))
    tracker = api.sensors.AutonomousStarTracker(ZERO, IDENTITY, IDENTITY, 1.0, np.eye(3) * 1e-8, np.zeros(3),
                                                fov_half_angle=np.radians(10.0), earth_limb_margin=LIMB_MARGIN)
    spare = api.sensors.Magnetometer(ZERO, IDENTITY, IDENTITY, 1e-3, np.eye(3) * 1e-14, np.zeros(3))
    spare.enabled = False
    adcs.sensors = [gyro, magnetometer, tracker, spare]
    adcs.N = 2
    adcs.estimator = _estimator(api, estimator)
    pointing = hw.AttitudeController(
        feedback=hw.QuaternionPD(kp=0.004, kd=0.12), feedforward=hw.Passthrough(),
        allocator=hw.L2Allocator(), desaturation=hw.HoganSchaubManagement(gain=0.01, mtq_gain=0.5))
    adcs.controller = pointing
    adcs.state_machine = hw.ADCSStateMachine(
        initial="detumble",
        modes=[
            hw.ADCSMode("detumble", goal=goals.NoGoal(), controller=hw.BDot(gain=1e4),
                        actuators={"rw_x": False, "rw_y": False}),
            hw.ADCSMode("point", goal=goals.NadirGoal(boresight=np.array([0.0, 0.6, 0.8])),
                        controller=pointing, sensors={"*": True}, actuators={"rw_x": True}),
            hw.ADCSMode("safe", goal=goals.NoGoal(), controller=hw.NoController()),
        ],
        timeline=[(1.0, "point")],
    )
    obc = hw.OBCSubsystem(
        state_machine=hw.OBCStateMachine(
            initial="startup",
            modes=[
                hw.Mode("startup", bindings={"adcs": "detumble"}),
                hw.Mode("science", bindings={"adcs": ("point", goals.NadirGoal())}, duration=30.0),
                hw.Mode("safe_mode", bindings={"adcs": "safe", "actuators": {"mtq_x": False}}),
            ],
            transitions=[
                hw.Transition("startup", "science", hw.After(1.5)),
                hw.Transition("science", "startup", hw.Telecommand("reset"), priority=1),
                hw.Transition("science", "safe_mode", hw.FDIRTriggered("spin")),
            ],
        ),
        fdir=hw.FDIR([hw.AngularRateMonitor(0.5, "spin", "safe_mode")], "safe_mode"),
        N=2,
        timeline=[(2.5, "reset")],
    )
    state_machine = __import__("GenADCS.backends.python.hardware.state_machine",
                               fromlist=["StateMachine"]).StateMachine("science")
    return hw.Satellite(geometry=geometry(api), adcs=adcs, obc=obc, state_machine=state_machine)


def _run(api, sat, seed=7):
    env = environment(api)
    dynamics = api.config.DynamicsConfig(torques=[api.dynamics.StaticGravityGradientModel(sat.geometry)])
    solver = api.solver.CoupledSolver(api.propagation.CoupledRK4Propagator(0.5), tf=4.0, progress=False)
    fmt = api.ResultsFormat(
        satellite_wheel_momenta=True, estimated_attitude=True, estimated_rate=True,
        gyroscope_reading=True, magnetometer_reading=True, autonomous_star_tracker_reading=True,
        obc_mode=True, adcs_mode=True, adcs_goal=True, goal_attitude=True,
        commanded_wheel_torque=True, commanded_magnetic_dipole=True)
    return api.simulate(sat, env, dynamics, cartesian_state(api), solver, backend=api.backend,
                        resultsformat=fmt, seed=seed)


def _assert_identical(first: SimulationResult, second: SimulationResult) -> None:
    assert first.satellites.keys() == second.satellites.keys()
    for key, sat in first.satellites.items():
        other = second.satellites[key]
        assert sat.times_s.tobytes() == other.times_s.tobytes()
        assert sat.fields.keys() == other.fields.keys()
        for name, values in sat.fields.items():
            assert values.tobytes() == other.fields[name].tobytes(), f"{key}.{name} differs after to_satellite()"


@pytest.mark.parametrize("estimator", ESTIMATORS)
def test_to_satellite_then_simulate_is_bit_identical(api, estimator, tmp_path) -> None:
    sat = rich_satellite(api, estimator)
    original = _run(api, sat)
    config = original.satellites["sat_000"].satellite_config
    assert config["schema"] == "GenADCS.Satellite" and "unsaved" not in config
    # The run config carries the same block, so RunConfig reruns it too.
    assert original.run_config is not None
    path = original.save(tmp_path / "result.h5")

    rebuilt = SimulationResult.load(path).satellites["sat_000"].to_satellite()

    assert type(rebuilt) is type(sat)
    assert type(rebuilt.adcs.estimator).__name__ == estimator
    assert satellite_codec._builtin_backend(rebuilt.adcs.estimator) == api.backend
    assert [w.name for w in rebuilt.adcs.reaction_wheels] == ["rw_x", "rw_y", "rw_z"]
    assert [w.enabled for w in rebuilt.adcs.reaction_wheels] == [True, True, False]
    assert [m.enabled for m in rebuilt.adcs.magnetorquers] == [True, False, True]
    assert [s.enabled for s in rebuilt.adcs.sensors] == [True, True, True, False]
    assert type(rebuilt.adcs.controller).__name__ == "AttitudeController"
    assert [m.name for m in rebuilt.adcs.state_machine.modes] == ["detumble", "point", "safe"]
    assert rebuilt.obc.fdir.monitors[0].name == "spin"
    assert rebuilt.adcs.sensors[2].earth_limb_margin == LIMB_MARGIN
    if estimator in SEQUENTIAL:
        assert rebuilt.adcs.estimator.fine_sensor_underweighting is True
        assert rebuilt.adcs.estimator.fine_sensor_no_reading_update is True
    assert rebuilt.state_machine.mode == "science"
    assert satellite_codec._differences(sat, rebuilt, "satellite") == []
    _assert_identical(original, _run(api, rebuilt))
    _assert_identical(original, RunConfig.from_result(path).simulate())


def _objects(api):
    """One of each hardware class the satellite codec saves, for ``api``."""
    hw = api.hardware
    goals = _module(api, "hardware.ADCS_subsystem.goals")
    bias = _module(api, "bias")
    sat = rich_satellite(api)
    items = [*sat.adcs.reaction_wheels, *sat.adcs.magnetorquers, *sat.adcs.sensors,
             sat.adcs.controller, sat.adcs.state_machine, sat.obc]
    items += [_estimator(api, kind) for kind in ESTIMATORS]
    items += [_estimator(api, kind) for kind in ("AttitudeEKF", "AttitudeBatchedUKF", "AttitudeSequentialSRUKF",
                                                   "AugmentedAttitudeUKF")]
    items += [goals.QuaternionGoal(np.array([0.5, 0.5, 0.5, 0.5])), goals.SunGoal(), goals.ZenithGoal(),
              goals.AlongTrackGoal(), goals.CrossTrackGoal(), goals.VelocityGoal(),
              goals.CoordinateGoal(42.36, -71.09, 0.0), goals.AngularRateGoal(np.array([0.0, 0.0, 0.01]))]
    items += [hw.Lovera(np.eye(3) * 1e-3, np.eye(3) * 1e-2), hw.MagSpin(axis=np.array([0.0, 0.0, 1.0]), target_momentum=1e-3),
              hw.BCross(1e-3), hw.Wisniewski(np.eye(3) * 1e-3, np.eye(3) * 1e-2),
              hw.AttitudeController(feedback=hw.MRPFeedbackLinearized(kp=0.1, kd=0.5),
                                    allocator=hw.LInfinityAllocator(), desaturation=hw.NoDesaturation())]
    items += [hw.InFOV(42.36, -71.09, 0.0, 30.0), hw.Completion(), bias.LinearDrift(1e-6, 1e-3),
              bias.ScaleFactorError(1e-3), bias.FixedBias(2e-3)]
    if hasattr(hw, "Thruster"):
        thruster = hw.Thruster(ZERO, np.array([0.0, 0.0, 1.0]), 0.1, 200.0)
        thruster.name, thruster.enabled = "thr", False
        items.append(thruster)
    return items


def _class_names(entry):
    """The class names of an entry, nested ones included, in order."""
    if isinstance(entry, dict):
        own = [entry["name"]] if entry.get("kind") == "builtin" else []
        return own + [name for value in entry.values() for name in _class_names(value)]
    if isinstance(entry, list):
        return [name for value in entry for name in _class_names(value)]
    return []


@pytest.mark.parametrize("target", ("python", "cpp", "rust"))
def test_every_hardware_object_round_trips(api, target) -> None:
    """Exact on its own backend, through JSON text; and rebuilt as the same classes on every other backend."""
    other = load_backend(target)
    for obj in _objects(api):
        name = type(obj).__name__
        entry = json.loads(json.dumps(satellite_codec.encode_value(obj, satellite_codec._Context(api.backend))))
        same = satellite_codec.decode_value(entry, satellite_codec._Context(api.backend))
        assert type(same) is type(obj)
        assert satellite_codec._differences(obj, same, name) == []
        assert satellite_codec.encode_value(same, satellite_codec._Context(api.backend)) == entry, name

        rebuilt = satellite_codec.decode_value(entry, satellite_codec._Context(other.backend, keep_backends=False))
        assert type(rebuilt).__name__ == name
        assert satellite_codec._builtin_backend(rebuilt) == other.backend
        again = json.loads(json.dumps(satellite_codec.encode_value(rebuilt, satellite_codec._Context(other.backend))))
        assert _class_names(again) == _class_names(entry), name
        # The rebuilt object is exact on its own backend too.
        twice = satellite_codec.decode_value(again, satellite_codec._Context(other.backend))
        assert satellite_codec._differences(rebuilt, twice, name) == []


def test_shared_estimator_identity_round_trips(api) -> None:
    """Mode changes preserve history only when the estimator is the same instance."""
    first = _estimator(api, "AttitudeMEKF")
    second = _estimator(api, "AttitudeMEKF")
    single = _estimator(api, "AttitudeMEKF")
    models = [first, second, first, single, second]
    encoded = satellite_codec.encode_value(models, satellite_codec._Context(api.backend))
    assert "estimator_id" not in encoded[3]
    restored = satellite_codec.decode_value(json.loads(json.dumps(encoded)), satellite_codec._Context(api.backend))
    assert restored[0] is restored[2]
    assert restored[1] is restored[4]
    assert len({id(estimator) for estimator in restored}) == 3


def test_shared_mode_estimators_survive_satellite_json() -> None:
    api = load_backend("python")
    hw = api.hardware
    if not hasattr(hw.ADCSMode("probe"), "estimator"):
        pytest.skip("This version of ADCSMode has no per-mode estimator")
    sat = rich_satellite(api)
    shared = _estimator(api, "AttitudeMEKF")
    sat.adcs.state_machine = hw.ADCSStateMachine(initial="detumble", modes=[
        hw.ADCSMode("detumble", estimator=sat.adcs.estimator),
        hw.ADCSMode("point", estimator=shared),
        hw.ADCSMode("safe", estimator=shared),
    ], timeline=[(1.0, "point"), (2.0, "safe")])
    restored = satellite_codec.satellite_from_json(satellite_codec.satellite_to_json(sat))
    detumble, point, safe = restored.adcs.state_machine.modes
    assert detumble.estimator is restored.adcs.estimator
    assert point.estimator is safe.estimator
    assert point.estimator is not detumble.estimator
    _assert_identical(_run(api, sat), _run(api, restored))


def test_invalid_estimator_references_are_rejected() -> None:
    api = load_backend("python")
    estimator = _estimator(api, "AttitudeMEKF")
    first, ref = satellite_codec.encode_value([estimator, estimator], satellite_codec._Context(api.backend))
    for entries in ([ref], [first, dict(first)], [first, {"estimator_ref": False}],
                    [dict(first, name="NoController")]):
        with pytest.raises(CodecError, match="estimator"):
            satellite_codec.decode_value(entries, satellite_codec._Context(api.backend))


def test_tracker_catalogues_round_trip_when_available(api) -> None:
    if not hasattr(api.env, "StarCatalogue"):
        return
    catalogue = api.env.StarCatalogue
    hw = api.hardware
    for stars in (
        catalogue.default(),
        catalogue.bright_star(4.0),
        catalogue(np.array([[1., 0., 0.]]), np.array([2.]), ids=[42], names=["Test"]),
    ):
        sensor = api.sensors.AutonomousStarTracker(
            ZERO, IDENTITY, IDENTITY, 1.0, np.eye(3), ZERO, min_stars=1, star_catalogue=stars,
            moon_exclusion_half_angle=0.2,
        )
        sat = hw.Satellite(geometry(api), hw.ADCSSubsystem(sensors=[sensor]))
        text = satellite_codec.satellite_to_json(sat)
        if stars.source is not None:
            assert '"directions"' not in text
        restored = satellite_codec.satellite_from_json(text).adcs.sensors[0]
        assert restored.min_stars == 1
        assert restored.moon_exclusion_half_angle == 0.2
        assert type(restored.star_catalogue) is catalogue
        assert restored.star_catalogue.source == stars.source
        np.testing.assert_array_equal(restored.star_catalogue.ids, stars.ids)
        np.testing.assert_array_equal(restored.star_catalogue.directions, stars.directions)
        assert restored.star_catalogue.names == stars.names

    ctx = satellite_codec._Context(api.backend)
    entry = satellite_codec.encode_object(catalogue.default(), ctx)
    entry["config"]["source"] = satellite_codec.encode_value({"kind": "bright_star", "path": "x"}, ctx)
    with pytest.raises(CodecError, match="StarCatalogue source"):
        satellite_codec.decode_object(entry, ctx)


def test_gnss_and_available_orbit_estimators_round_trip(api) -> None:
    hw = api.hardware
    receiver = api.sensors.GNSS(np.eye(6), np.zeros(6))
    adcs = hw.ADCSSubsystem(sensors=[receiver])
    sat = hw.Satellite(geometry(api), adcs)
    restored = satellite_codec.satellite_from_json(satellite_codec.satellite_to_json(sat))
    assert isinstance(restored.adcs.sensors[0], api.sensors.GNSS)
    if not hasattr(adcs, "orbit_estimator"):
        return
    orbit = _module(api, "hardware.ADCS_subsystem.estimator.orbit_estimator")
    options = dict(measurement_noise_frame="ecef", record=_record(api, "estimated_position"))
    for estimator in (
        orbit.OrbitGNSS(**options),
        orbit.OrbitEKF(np.array([7e6, 0.0, 0.0]), np.array([0.0, 7500.0, 0.0]),
                       np.eye(6), 1e-6 * np.eye(6), gravity_degree=0, **options),
    ):
        adcs = hw.ADCSSubsystem(sensors=[receiver], orbit_estimator=estimator, use_estimated_orbit=False)
        sat = hw.Satellite(geometry(api), adcs)
        restored = satellite_codec.satellite_from_json(satellite_codec.satellite_to_json(sat))
        rebuilt = restored.adcs.orbit_estimator
        assert not restored.adcs.use_estimated_orbit
        assert type(rebuilt) is type(estimator)
        assert set(rebuilt.record) == {"estimated_position"}
        assert rebuilt.measurement_noise_frame == "ecef"
        assert satellite_codec._differences(estimator, rebuilt, "orbit_estimator") == []


def test_orbit_goals_keep_boresight_and_roll_constraint(api) -> None:
    goals = _module(api, "hardware.ADCS_subsystem.goals")
    names = ["SunGoal"]
    if hasattr(goals, "BFieldGoal"):
        names += ["BFieldGoal", "AntiBFieldGoal", "PerpBFieldGoal"]
    hw = api.hardware
    axis = np.array([0.0, 0.6, 0.8])
    for name in names:
        goal = getattr(goals, name)(boresight=axis, constrain_roll=True)
        machine = hw.ADCSStateMachine(initial="point", modes=[hw.ADCSMode("point", goal=goal)])
        sat = hw.Satellite(geometry(api), hw.ADCSSubsystem(state_machine=machine))
        restored = satellite_codec.satellite_from_json(satellite_codec.satellite_to_json(sat))
        rebuilt = restored.adcs.state_machine.modes[0].goal
        assert type(rebuilt) is type(goal)
        np.testing.assert_array_equal(rebuilt._boresight, axis)
        assert rebuilt.constrain_roll


def test_coarse_sun_sensors_keep_bias_model_and_enabled_state(api) -> None:
    bias = _module(api, "bias").RandomWalkBias(3e-6, 0.03)
    axis = np.array([1.0, 0.0, 0.0])
    sensors = [api.sensors.CoarseSunSensor(
        ZERO, IDENTITY, IDENTITY, axis, 0.3, 1.0, 9e-8, bias, np.pi / 2, estimate_bias=True
    )]
    if hasattr(api.sensors, "CoarseSunSensorPair"):
        sensors.append(api.sensors.CoarseSunSensorPair(
            ZERO, IDENTITY, IDENTITY, axis, (0.3, 0.2), 9e-8, bias, estimate_bias=True
        ))
    for sensor in sensors:
        sensor.enabled = False
    sat = api.hardware.Satellite(geometry(api), api.hardware.ADCSSubsystem(sensors=sensors))
    restored = satellite_codec.satellite_from_json(satellite_codec.satellite_to_json(sat))
    for original, sensor in zip(sensors, restored.adcs.sensors, strict=True):
        assert type(sensor) is type(original)
        assert not sensor.enabled and sensor.estimate_bias
        np.testing.assert_array_equal(sensor.sensitivity, original.sensitivity)
        np.testing.assert_array_equal(sensor.bias_model.std_bias, [3e-6])
        assert sensor.bias == 0.03


def test_unlimited_gyro_saturation_round_trips_through_standard_json(api) -> None:
    gyro = api.sensors.Gyroscope(ZERO, IDENTITY, IDENTITY, np.inf, np.eye(3), ZERO)
    adcs = api.hardware.ADCSSubsystem(sensors=[gyro])
    sat = api.hardware.Satellite(geometry(api), adcs)
    text = satellite_codec.satellite_to_json(sat)
    json.dumps(json.loads(text), allow_nan=False)
    restored = satellite_codec.satellite_from_json(text)
    assert restored.adcs.sensors[0].saturation_value == np.inf


@pytest.mark.parametrize("value", [
    np.float32(-np.inf), np.array([np.nan, -np.inf, np.inf, -0.0]), np.array(np.inf),
])
def test_nonfinite_hardware_values_keep_their_bits(value) -> None:
    ctx = satellite_codec._Context("Python")
    text = json.dumps(satellite_codec.encode_value(value, ctx), allow_nan=False)
    restored = satellite_codec.decode_value(json.loads(text), ctx)
    assert restored.dtype == value.dtype and restored.shape == value.shape
    assert restored.tobytes() == value.tobytes()


def test_whole_satellite_rebuilds_on_every_backend(api) -> None:
    block = satellite_codec.encode_satellite(rich_satellite(api, "AugmentedAttitudeMEKF"))
    text = json.dumps(block)
    for target in ("Python", "C", "Rust"):
        rebuilt = satellite_codec.satellite_from_json(text, backend=target)
        assert satellite_codec.objects_backend(rebuilt) == target
        again = satellite_codec.encode_satellite(rebuilt)  # exact on the target backend, or it raises
        assert again["object_backend"] == target
        assert _class_names(again) == _class_names(block)
        assert again["geometry"] == block["geometry"] and again["adcs_N"] == block["adcs_N"]


def test_options_added_after_a_block_was_written_take_their_defaults(api) -> None:
    """A block without the star tracker's limb margin or the fine-sensor options rebuilds with them off."""
    block = json.loads(json.dumps(satellite_codec.encode_satellite(rich_satellite(api, "AttitudeSequentialUKF"))))
    assert block["sensors"][2]["config"].pop("earth_limb_margin") == LIMB_MARGIN
    assert block["estimator"]["config"].pop("fine_sensor_underweighting") is True
    assert block["estimator"]["config"].pop("fine_sensor_no_reading_update") is True
    rebuilt = satellite_codec.decode_satellite(block)
    assert rebuilt.adcs.sensors[2].earth_limb_margin == 0.0
    assert rebuilt.adcs.estimator.fine_sensor_underweighting is False
    assert rebuilt.adcs.estimator.fine_sensor_no_reading_update is False


class _Payload:
    ran = False

    def __reduce__(self):
        return (_mark_ran, ())


def _mark_ran():
    _Payload.ran = True
    return None


def test_loading_never_unpickles(api, tmp_path, monkeypatch) -> None:
    original = _run(api, rich_satellite(api))
    path = original.save(tmp_path / "result.h5")
    # A 3.0 pre-release file: the hardware parts were base64 pickles.
    with h5py.File(path, "r+") as file:
        file.attrs["schema_version"] = 5
        del file.attrs["run_config"]
        group = file["sat_000"]
        legacy = {"geometry": json.loads(group.attrs["satellite_config"])["geometry"], "reaction_wheels": [],
                  "magnetorquers": [], "estimator": base64.b64encode(pickle.dumps(_Payload())).decode(),
                  "state_machine": None}
        group.attrs["satellite_config"] = json.dumps(legacy)

    def refuse(*args, **kwargs):
        raise AssertionError("pickle.loads was called")

    monkeypatch.setattr(pickle, "loads", refuse)
    loaded = SimulationResult.load(path)
    with pytest.raises(ValueError, match="pickled Python objects, which GenADCS no longer loads"):
        loaded.satellites["sat_000"].to_satellite()
    assert not _Payload.ran
    assert "allow_pickle" not in RunConfig.from_json.__code__.co_varnames


def test_unknown_schema_version_or_type_is_a_clear_error(api) -> None:
    block = satellite_codec.encode_satellite(rich_satellite(api))
    with pytest.raises(ValueError, match=r"Unsupported GenADCS.Satellite JSON version 2; this GenADCS reads version 1"):
        satellite_codec.decode_satellite({**block, "version": 2})
    with pytest.raises(ValueError, match="not a GenADCS.Satellite block"):
        satellite_codec.decode_satellite({**block, "schema": "GenADCS.Other"})
    bad = json.loads(json.dumps(block))
    bad["controller"]["name"] = "WarpController"
    with pytest.raises(CodecError, match="unknown hardware type 'WarpController'"):
        satellite_codec.decode_satellite(bad)
    bad = json.loads(json.dumps(block))
    bad["reaction_wheels"][0]["config"]["flux_capacitor"] = 1.0
    with pytest.raises(CodecError, match=r"unknown ReactionWheel fields \['flux_capacitor'\]"):
        satellite_codec.decode_satellite(bad)


def test_a_part_without_a_codec_is_reported_not_dropped(api) -> None:
    """A custom class with no JSON codec: the run is recorded without it, and to_satellite() says so."""
    base = __import__("GenADCS.backends.python.hardware.state_machine", fromlist=["StateMachine"]).StateMachine

    class Custom(base):
        pass

    sat = rich_satellite(api)
    sat.state_machine = Custom("science")
    result = _run(api, sat)
    saved = result.satellites["sat_000"]
    assert result.run_config is None and "state_machine" in result.run_config_skipped
    with pytest.raises(NotSavedYetError, match="state_machine"):
        saved.to_satellite()
    partial = saved.to_satellite(partial=True)
    assert type(partial.state_machine) is not Custom and partial.adcs.estimator is not None
    with pytest.raises(NotSavedYetError, match="state_machine"):
        satellite_codec.encode_satellite(sat)
