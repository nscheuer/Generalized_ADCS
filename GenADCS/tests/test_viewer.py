"""Tests for GenADCS.backends.shared.viewer paths, scene export, and vizlog conversion."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from GenADCS.backends.python.hardware import (
    ADCSSubsystem,
    Magnetorquer,
    ReactionWheel,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    AutonomousStarTracker,
    CoarseSunSensor,
    FineSunSensor,
    Magnetometer,
)
from GenADCS.backends.shared.simulationresult import SatelliteResult, SimulationResult
from GenADCS.backends.shared.simulationresult.satellite_configuration import (
    from_satellite,
)
from GenADCS.backends.shared.viewer import (
    VizLog,
    asset_manager,
    binary_manager,
    launcher,
    results_to_vizlog,
)
from GenADCS.backends.shared.viewer.assets.fetch import cache_dir
from GenADCS.backends.shared.viewer.fov import sensor_fov
from GenADCS.backends.shared.viewer.from_results import _compute_sensor_active
from GenADCS.backends.shared.viewer.scene import build_scene


def test_per_os_persistent_viewer_paths(monkeypatch, tmp_path):
    monkeypatch.delenv("GENADCS_VIEWER_DIR", raising=False)
    monkeypatch.delenv("ADCS_VIZ_CACHE", raising=False)
    monkeypatch.setattr(binary_manager, "is_wsl", lambda: False)

    # Linux
    monkeypatch.setattr(asset_manager.sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg_data"))
    assert asset_manager.user_viewer_dir() == tmp_path / "xdg_data" / "genADCS" / "viewer"
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setattr(asset_manager.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    assert asset_manager.user_viewer_dir() == tmp_path / "home" / ".local" / "share" / "genADCS" / "viewer"

    # macOS
    monkeypatch.setattr(asset_manager.sys, "platform", "darwin")
    assert (
        asset_manager.user_viewer_dir()
        == tmp_path / "home" / "Library" / "Application Support" / "genADCS" / "viewer"
    )

    # Windows
    monkeypatch.setattr(asset_manager.sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "AppData" / "Local"))
    assert (
        asset_manager.user_viewer_dir()
        == tmp_path / "AppData" / "Local" / "genADCS" / "viewer"
    )
    assert cache_dir() == tmp_path / "AppData" / "Local" / "genADCS" / "viewer" / "viewer_assets"
    assert binary_manager._bin_dir().is_relative_to(
        tmp_path / "AppData" / "Local" / "genADCS" / "viewer" / "godot"
    )


def test_wsl_viewer_paths(monkeypatch, tmp_path):
    monkeypatch.delenv("GENADCS_VIEWER_DIR", raising=False)
    monkeypatch.delenv("ADCS_VIZ_CACHE", raising=False)
    monkeypatch.setattr(binary_manager, "is_wsl", lambda: True)
    monkeypatch.setattr(launcher, "is_wsl", lambda: True)
    monkeypatch.setattr(
        binary_manager, "_windows_local_appdata", lambda: tmp_path / "win_local"
    )
    monkeypatch.setattr(
        launcher, "_windows_local_appdata", lambda: tmp_path / "win_local"
    )
    assert cache_dir() == tmp_path / "win_local" / "genADCS" / "viewer" / "viewer_assets"

    source = tmp_path / "pkg" / "viewer"
    source.mkdir(parents=True)
    (source / "project.godot").write_text("[application]", encoding="utf-8")
    monkeypatch.setattr(launcher, "_REPO_VIEWER", source)
    proj = launcher.viewer_project(tmp_path / "Godot.exe")
    assert proj.parent == tmp_path / "win_local" / "genADCS" / "viewer" / "viewer_project"


def test_scene_geometry_sensors_and_actuators():
    panels = [
        SatellitePanel((0.05, 0.0, 0.0), (0.0, np.pi / 2, 0.0), (0.1, 0.3)),
    ]
    geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.01, 0.01, 0.005)), panels=panels)
    rw = ReactionWheel((0.01, 0.02, 0.03), (0.0, 0.0, 1.0), 1e-4, 0.01, 0.05)
    mtq = Magnetorquer((-0.02, 0.0, 0.01), (1.0, 0.0, 0.0), 0.2)
    st = AutonomousStarTracker(
        position=np.array([0.0, 0.0, 0.15]),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=1.0,
        noise=1e-10 * np.eye(3),
        bias=np.zeros(3),
        fov_half_angle=0.35,
    )
    css = CoarseSunSensor(
        position=np.array([0.05, 0.0, 0.0]),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        normal=np.array([1.0, 0.0, 0.0]),
        sensitivity=1.0,
        saturation_value=1.0,
        noise_variance=1e-6,
        bias=0.0,
        fov_half_angle=np.pi / 3,
    )
    fss = FineSunSensor(
        position=np.array([0.0, 0.05, 0.0]),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        noise=1e-8 * np.eye(2),
        bias=np.zeros(2),
        fov_half_angles=np.array([0.4, 0.3]),
    )
    mag = Magnetometer(
        position=np.array([0.0, -0.05, 0.0]),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=1.0,
        noise=1e-12 * np.eye(3),
        bias=np.zeros(3),
    )
    sat = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(reaction_wheels=[rw], magnetorquers=[mtq], sensors=[st, css, fss, mag]),
    )

    scene = build_scene(sat)
    assert len(scene["panels"]) == 1
    assert np.allclose(scene["panels"][0]["dimensions_m"], [0.1, 0.3])
    assert np.allclose(scene["panels"][0]["normal_body"], [1.0, 0.0, 0.0], atol=1e-12)
    assert len(scene["actuators"]) == 2
    assert scene["actuators"][0]["type"] == "rw"
    assert np.allclose(scene["actuators"][0]["position_body_m"], [0.01, 0.02, 0.03])
    assert scene["actuators"][1]["type"] == "mtq"
    assert np.allclose(scene["actuators"][1]["position_body_m"], [-0.02, 0.0, 0.01])
    assert len(scene["sensors"]) == 4
    assert scene["sensors"][0]["exclusion"] is True
    assert np.isclose(scene["sensors"][0]["fov_half_rad"], 0.35)
    assert np.allclose(scene["sensors"][1]["boresight_body"], [1.0, 0.0, 0.0])
    assert np.isclose(scene["sensors"][2]["fov_half_y_rad"], 0.3)
    assert "fov_half_rad" not in scene["sensors"][3]


@pytest.mark.parametrize("backend", ["python", "cpp", "rust"])
def test_coarse_sun_sensor_pair_fov_and_activity(backend):
    sensors = import_module(f"GenADCS.backends.{backend}.hardware.ADCS_subsystem.sensors")
    # Sensor frame rotated 90 deg about body z: sensor +x is body +y.
    quarter_z = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    pair = sensors.CoarseSunSensorPair(
        np.zeros(3),
        quarter_z,
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([2.0, 0.0, 0.0]),
        (0.3, 0.2),
        1e-6,
        0.0,
    )
    fov = sensor_fov(pair)
    assert fov is not None
    assert fov.bidirectional is True
    assert fov.fov_half_rad == pytest.approx(np.pi / 2)
    # Hand reference: the 3.0 sensor-to-body rotation takes sensor +x to body
    # +/-y for a 90 deg turn about z; compare with the CSS normal mapping.
    css = sensors.CoarseSunSensor(
        np.zeros(3), quarter_z, np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]), 1.0, 1.0, 1e-6, 0.0, np.pi / 3,
    )
    assert np.allclose(np.abs(fov.boresight_body), [0.0, 1.0, 0.0], atol=1e-12)
    assert np.allclose(fov.boresight_body, sensor_fov(css).boresight_body, atol=1e-12)

    sat = SimpleNamespace(adcs=SimpleNamespace(sensors=[pair]))
    # Sun along -body y (the back hemisphere), then the same Sun in eclipse.
    active = _compute_sensor_active(
        sat,
        r_sc_km=np.zeros((2, 3)),
        r_sun_km=np.array([[0.0, -1.5e8, 0.0], [0.0, -1.5e8, 0.0]]),
        q_gcrs_body=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)),
        shadow=np.array([1.0, 0.0]),
    )
    assert active is not None
    assert active[:, 0].tolist() == [1.0, 0.0]


def test_results_to_vizlog_and_sensor_active_state(tmp_path):
    geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.01, 0.01, 0.005)), panels=[])
    rw = ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-4, 0.01, 0.05)
    mtq = Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.2)
    # Star tracker boresight is +Z in body frame
    st = AutonomousStarTracker(
        position=np.array([0.0, 0.0, 0.1]),
        orientation=np.array([1.0, 0.0, 0.0, 0.0]),
        misalignment=np.array([1.0, 0.0, 0.0, 0.0]),
        saturation_value=1.0,
        noise=1e-10 * np.eye(3),
        bias=np.zeros(3),
        fov_half_angle=0.4,
    )
    sat = Satellite(geometry=geometry, adcs=ADCSSubsystem(reaction_wheels=[rw], magnetorquers=[mtq], sensors=[st]))

    # Row 0: spacecraft at (0, 0, -7000 km) -> Earth direction is +Z (star tracker looks at Earth -> inactive)
    # Row 1: spacecraft at (0, 0, +7000 km) -> Earth direction is -Z (star tracker looks away -> active)
    times = np.array([0.0, 1.0])
    fields = {
        "satellite_attitude": np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        "satellite_rate": np.zeros((2, 3)),
        "satellite_position": np.array([[0.0, 0.0, -7_000_000.0], [0.0, 0.0, 7_000_000.0]]),
        "satellite_velocity": np.zeros((2, 3)),
        "satellite_wheel_momenta": np.array([[0.01], [-0.02]]),
        "commanded_magnetic_dipole": np.array([[0.1], [-0.15]]),
    }
    sat_res = SatelliteResult(times, fields, from_satellite(sat, "Python"))
    sim_res = SimulationResult(epoch_jd=2461000.5, N=1, backend="Python", satellites={"sat_000": sat_res})

    out_dir = tmp_path / "run.vizlog"
    results_to_vizlog(sim_res, out_dir, overwrite=True)

    log = VizLog.open(out_dir)
    overlay_types = {o["type"] for o in log.scene["overlays"]}
    assert "sensors_viz" in overlay_types
    assert "actuators_viz" in overlay_types

    active = log.read("sat_000", "user_sensor_active")
    assert active[0, 0] == 0.0
    assert active[1, 0] == 1.0
    wheel_speed = log.read("sat_000", "wheel_speed")
    assert np.allclose(wheel_speed[:, 0], [100.0, -200.0])
    mtq_dipole = log.read("sat_000", "user_mtq_dipole")
    assert np.allclose(mtq_dipole[:, 0], [0.1, -0.15])


def test_missing_velocity_and_nogoal_nan_rows(tmp_path):
    geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.01, 0.01, 0.005)), panels=[])
    sat = Satellite(geometry=geometry, adcs=ADCSSubsystem())
    times = np.array([0.0, 1.0])
    fields = {
        "satellite_attitude": np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        "satellite_rate": np.zeros((2, 3)),
        "satellite_position": np.array([[7_000_000.0, 0.0, 0.0], [7_000_000.0, 0.0, 0.0]]),
        # satellite_velocity intentionally omitted
        "goal_attitude": np.array([
            [np.nan, np.nan, np.nan, np.nan],
            [1.0, 0.0, 0.0, 0.0],
        ]),
    }
    sat_res = SatelliteResult(times, fields, from_satellite(sat, "Python"))
    sim_res = SimulationResult(epoch_jd=2461000.5, N=1, backend="Python", satellites={"sat_000": sat_res})

    out_dir = tmp_path / "missing_vel.vizlog"
    results_to_vizlog(sim_res, out_dir, overwrite=True)

    log = VizLog.open(out_dir)
    assert "v_sc" in log.manifest.get("synthesized_channels", [])
    assert "v_sc" in log.manifest["runs"][0].get("synthesized_channels", [])
    assert np.all(log.read("sat_000", "v_sc") == 0.0)
    target = log.read("sat_000", "target")
    assert np.all(np.isnan(target[0]))
    assert np.allclose(target[1], [1.0, 0.0, 0.0, 0.0])


def test_multi_satellite_differing_actuator_counts(tmp_path):
    geometry = SatelliteGeometry(mass=4.0, inertia=np.diag((0.01, 0.01, 0.005)), panels=[])
    rw0 = ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-4, 0.01, 0.05)
    rw1 = ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-4, 0.01, 0.05)
    rw2 = ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-4, 0.01, 0.05)
    rw3 = ReactionWheel((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 1e-4, 0.01, 0.05)
    mtq0 = Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.2)
    mtq1 = Magnetorquer((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.2)
    mtq2 = Magnetorquer((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.2)

    sat_a = Satellite(geometry=geometry, adcs=ADCSSubsystem(reaction_wheels=[rw0, rw1], magnetorquers=[]))
    sat_b = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(reaction_wheels=[rw0, rw1, rw2, rw3], magnetorquers=[mtq0, mtq1, mtq2]),
    )

    times = np.array([0.0, 1.0])
    base = {
        "satellite_attitude": np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        "satellite_rate": np.zeros((2, 3)),
        "satellite_position": np.array([[7_000_000.0, 0.0, 0.0], [7_000_000.0, 0.0, 0.0]]),
        "satellite_velocity": np.array([[0.0, 7500.0, 0.0], [0.0, 7500.0, 0.0]]),
    }
    res_a = SatelliteResult(
        times,
        {**base, "satellite_wheel_momenta": np.array([[0.01, 0.02], [0.01, 0.02]])},
        from_satellite(sat_a, "Python"),
    )
    res_b = SatelliteResult(
        times,
        {
            **base,
            "satellite_wheel_momenta": np.array([[0.01, 0.02, 0.03, 0.04], [0.01, 0.02, 0.03, 0.04]]),
            "commanded_magnetic_dipole": np.array([[0.1, -0.1, 0.05], [0.1, -0.1, 0.05]]),
        },
        from_satellite(sat_b, "Python"),
    )
    sim_res = SimulationResult(
        epoch_jd=2461000.5,
        N=2,
        backend="Python",
        satellites={"sat_000": res_a, "sat_001": res_b},
    )

    out_dir = tmp_path / "multi_sat.vizlog"
    results_to_vizlog(sim_res, out_dir, overwrite=True)

    log = VizLog.open(out_dir)
    channels = {c["name"]: c for c in log.manifest["channels"]}
    assert channels["wheel_speed"]["width"] == 4
    assert channels["h_wheel"]["width"] == 4
    assert channels["user_mtq_dipole"]["width"] == 3

    ws_a = log.read("sat_000", "wheel_speed")
    assert ws_a.shape == (2, 4)
    assert np.allclose(ws_a[:, :2], 100.0 * np.array([[1.0, 2.0], [1.0, 2.0]]))
    assert np.all(np.isnan(ws_a[:, 2:]))
    assert np.all(np.isnan(log.read("sat_000", "user_mtq_dipole")))

    ws_b = log.read("sat_001", "wheel_speed")
    assert np.allclose(ws_b, 100.0 * np.array([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]))
    assert np.allclose(log.read("sat_001", "user_mtq_dipole"), [[0.1, -0.1, 0.05], [0.1, -0.1, 0.05]])
