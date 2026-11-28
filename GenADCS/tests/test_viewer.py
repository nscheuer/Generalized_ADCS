"""Tests for GenADCS.backends.shared.viewer paths, scene export, and vizlog conversion."""

import numpy as np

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
