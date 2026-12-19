"""The public output contract, packed log adapters and saved numeric datasets."""

from dataclasses import fields
from importlib import import_module

import h5py
import numpy as np
import pytest

import GenADCS as g
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import FineEarthSensor
from GenADCS.backends.shared.simulationresult import MonteCarloResult, SatelliteResult, SimulationResult
from GenADCS.backends.shared.simulationresult.field_specs import (
    FIELD_SPECS,
    python_log_flags,
    requested_diagnostics,
    rust_control_flags,
)


def test_all_backends_publish_every_recording_option():
    options = {f.name for f in fields(g.ResultsFormat)} - {"N"}
    assert set(FIELD_SPECS) == options
    assert "mode_transitions" not in options
    for backend in ("python", "cpp", "rust"):
        api = import_module(f"GenADCS.backends.{backend}")
        assert api.ResultsFormat.field_specs is FIELD_SPECS
    for name in options:
        with pytest.raises(TypeError, match=name):
            g.ResultsFormat(**{name: 1})


def test_control_log_masks_select_fixed_and_device_columns():
    from GenADCS.backends.shared.simulationresult import control_log as ctrl

    assert ctrl.GOAL == 1
    assert ctrl.FEEDFORWARD_TORQUE == 2
    assert ctrl.FEEDFORWARD_ATTITUDE == 4
    assert ctrl.FEEDFORWARD_RATE == 8
    assert ctrl.REFERENCE_TORQUE == 16
    assert ctrl.FIXED == 31
    assert ctrl.COMMANDED_WHEEL_TORQUE == 32
    assert ctrl.COMMANDED_MAGNETIC_DIPOLE == 64


def test_held_control_masks_preserve_the_two_native_layouts():
    # Independent bit positions from the receiving compiled kernels.
    controls = [
        ("goal_attitude", 1, 1),
        ("goal_rate", 1, 2),
        ("feedforward_torque", 2, 4),
        ("feedforward_attitude", 4, 8),
        ("feedforward_rate", 8, 16),
        ("reference_torque", 16, 32),
        ("commanded_wheel_torque", 32, 64),
        ("commanded_magnetic_dipole", 64, 128),
        ("thruster_enabled", 0, 512),
    ]
    for name, python, rust in controls:
        fmt = g.ResultsFormat(**{name: True})
        assert requested_diagnostics(fmt) == {name}
        assert python_log_flags(fmt) == (0, python)
        assert rust_control_flags(fmt) == rust
    fmt = g.ResultsFormat(goal_attitude=True, goal_rate=True)
    assert python_log_flags(fmt) == (0, 1)
    assert rust_control_flags(fmt) == 3


def test_compiled_estimator_log_uses_the_documented_column_order():
    from GenADCS.backends.shared.simulationresult import estimator_log as log

    # The kernels receive a view after the quaternion, rate and 6x6 covariance.
    row = np.arange(96)
    view = row[log.DIAGNOSTIC_START :]
    assert view[log.NIS] == 55
    assert view[log.NEES] == 56
    for block, start, end in (
        (log.INNOVATION, 43, 46),
        (log.INNOVATION_COV, 46, 55),
        (log.RESIDUAL, 57, 60),
        (log.GAIN, 60, 78),
        (log.DIAG_ATTITUDE_COV, 78, 87),
        (log.DIAG_RATE_COV, 87, 96),
    ):
        np.testing.assert_array_equal(view[block], np.arange(start, end))
    assert log.AUGMENTED_START == row.size
    assert log.DIAGNOSTICS_MASK == 0x3FC
    assert log.MEASUREMENT_MASK == 0x370
    assert log.KALMAN_ONLY == 0x13F0


def test_estimator_mask_follows_the_compiled_update():
    for index, name in enumerate(
        (
            "estimated_attitude",
            "estimated_rate",
            "estimated_attitude_covariance",
            "estimated_rate_covariance",
            "measurement_innovation",
            "measurement_innovation_covariance",
            "normalized_innovation_squared",
            "normalized_estimation_error_squared",
            "measurement_residual",
            "kalman_gain",
            "estimated_covariance",
            "expected_reading_missing",
            "skipped_measurements",
        )
    ):
        fmt = g.ResultsFormat(**{name: True})
        assert requested_diagnostics(fmt) == {name}
        assert python_log_flags(fmt) == (1 << index, 0)
        assert rust_control_flags(fmt) == 0


@pytest.mark.parametrize("name, shape", [
    ("satellite_position", (1,)), ("satellite_position", (1, 2)),
    ("satellite_attitude", (1, 3)), ("gyroscope_reading", (2, 3)),
    ("estimated_covariance", (1, 25)), ("estimated_covariance", (1, 37)),
    ("estimated_orbit_covariance", (1, 49)), ("kalman_gain", (1, 9)),
])
def test_invalid_field_shapes_name_the_field(name, shape):
    with pytest.raises(ValueError, match=name):
        SatelliteResult(np.zeros(1), {name: np.zeros(shape)}, {})


@pytest.mark.parametrize("fleet", [False, True])
@pytest.mark.parametrize("backend", ["Python", "C", "Rust"])
def test_unfiltered_satellite_records_only_selected_nan_columns(backend, fleet):
    q = np.array([1.0, 0.0, 0.0, 0.0])
    sensor = FineEarthSensor(np.zeros(3), q, q, 1e-9 * np.eye(2), np.zeros(2), np.ones(2))
    sat = g.Satellite(g.SatelliteGeometry(2.0, np.eye(3)), adcs=g.ADCSSubsystem(N=1, sensors=[sensor]))
    state = g.State(
        g.AttitudeState(q, np.zeros(3)),
        g.OrbitalState.from_cartesian([7e6, 0, 0], [0, 7500, 0], 2460000.5),
    )
    solver = g.CoupledSolver(g.CoupledRK4Propagator(dt=0.25), tf=0.25, progress=False)
    fmt = g.ResultsFormat(
        estimated_rate=True,
        estimated_covariance=True,
        expected_reading_missing=True,
        skipped_measurements=True,
        kalman_gain=True,
    )
    run = g.simulate_constellation if fleet else g.simulate
    result = run(sat, g.Environment(), g.DynamicsConfig(), [state, state] if fleet else state,
                 solver, backend=backend, resultsformat=fmt)
    for member in result.satellites.values():
        assert member.estimated_attitude is None
        for name, width in (
            ("estimated_rate", 3),
            ("estimated_covariance", 36),
            ("expected_reading_missing", 1),
            ("skipped_measurements", 1),
            ("kalman_gain", 18),
        ):
            assert member.fields[name].shape == (2, width)
            assert np.isnan(member.fields[name]).all()


@pytest.mark.parametrize("ensemble", [False, True])
def test_numeric_dataset_metadata_and_older_files(tmp_path, ensemble):
    # Include variable widths, a full quaternion EKF covariance and a repeated tracker.
    expected = {
        "times_s": ("s", "none"),
        "satellite_position": ("m", "GCRF"),
        "satellite_rate": ("rad/s", "body"),
        "satellite_attitude": ("1", "body"),
        "autonomous_star_tracker_reading": ("1", "tracker"),
        "gyroscope_clean": ("rad/s", "sensor"),
        "body_fixed_force": ("N", "GCRF"),
        "total_torque": ("N m", "body"),
    }
    rows = {name: np.zeros((2, 3)) for name in expected if name != "times_s"}
    rows["satellite_attitude"] = np.array([[1.0, 0, 0, 0], [0.0, 1, 0, 0]])
    rows["autonomous_star_tracker_reading"] = np.tile(rows["satellite_attitude"], (1, 2))
    rows["gyroscope_clean"] = np.zeros((2, 0))
    rows["estimated_covariance"] = np.zeros((2, 49))
    sat = SatelliteResult(np.array([0.0, 1.0]), rows, {})
    run = SimulationResult(2460000.5, 1, "Python", {"sat_000": sat})
    result = MonteCarloResult.from_runs([run]) if ensemble else run
    path = result.save(tmp_path / "fields.h5")
    with h5py.File(path, "r+") as file:
        assert file.attrs["schema_version"] == (6 if ensemble else 5)
        group = file["run_000/sat_000" if ensemble else "sat_000"]
        for name, (unit, frame) in expected.items():
            assert group[name].attrs["unit"] == unit
            assert group[name].attrs["frame"] == frame
        assert group["satellite_attitude"].attrs["quaternion_order"] == "scalar-first hamilton body-from-inertial"
        tracker = group["autonomous_star_tracker_reading"]
        assert tracker.attrs["quaternion_order"] == "scalar-first hamilton tracker-from-inertial"
        assert "quaternion_order" not in group["satellite_rate"].attrs
        for data in group.values():
            if isinstance(data, h5py.Dataset):
                assert data.attrs["unit"] and data.attrs["frame"]
                data.attrs.clear()
    loaded = type(result).load(path)
    member = (loaded[0] if ensemble else loaded).satellites["sat_000"]
    for name, values in rows.items():
        np.testing.assert_array_equal(member.fields[name], values)
