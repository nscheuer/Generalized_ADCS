"""Content of the vizlog written from a SimulationResult, and the frame directory of a render."""

import re
from datetime import datetime, timezone
from importlib import import_module

import numpy as np
import pytest

from GenADCS.backends.python import hardware
from GenADCS.backends.python.dynamics.residual_dipole_model.static import (
    static_residual_dipole_torque,
)
from GenADCS.backends.python.environment.ephemeris import DE421
from GenADCS.backends.python.hardware.ADCS_subsystem.goals.nadir_goal import NadirGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.goals.quaternion_goal import QuaternionGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.goals.sun_goal import SunGoal
from GenADCS.backends.python.hardware.ADCS_subsystem.state_machine import prepare_adcs_sm
from GenADCS.backends.shared.simulationresult.satellite_configuration import from_satellite
from GenADCS.backends.shared.simulationresult.simulationresult import (
    SatelliteResult,
    SimulationResult,
)
from GenADCS.backends.shared.viewer import render as render_module
from GenADCS.backends.shared.viewer.from_results import _epoch_iso_utc, results_to_vizlog
from GenADCS.backends.shared.viewer.reader import VizLog
from GenADCS.backends.shared.viewer.stream import _ephemeris_state

TIMES = np.array([0.0, 10.0, 20.0, 30.0])
EPOCH_UTC_JD = 2460310.5  # 2024-01-01T00:00:00 UTC, when TT - UTC = 37 s + 32.184 s
TT_MINUS_UTC_S = 69.184
ROOT2 = np.sqrt(2.0)


def _multiply(a, b):
    """Hamilton product of scalar-first quaternions."""
    return np.array([
        a[0] * b[0] - a[1:] @ b[1:],
        *(a[0] * b[1:] + b[0] * a[1:] + np.cross(a[1:], b[1:])),
    ])


def _about(axis, angle_deg):
    half = np.deg2rad(angle_deg) / 2.0
    axis = np.asarray(axis, dtype=float)
    return np.array([np.cos(half), *(np.sin(half) * axis / np.linalg.norm(axis))])


def _satellite(*, thrusters=(), goals=None):
    wheel = lambda axis: hardware.ReactionWheel((0.0, 0.0, 0.0), axis, 1.0e-4, 1.0e-2, 1.0e-1)
    coil = lambda axis: hardware.Magnetorquer((0.0, 0.0, 0.0), axis, 0.2)
    goals = goals or (NadirGoal(boresight=(1.0, 0.0, 0.0)), SunGoal(boresight=(0.0, 3.0, 0.0)),
                      QuaternionGoal((1.0, 0.0, 0.0, 0.0)))
    machine = hardware.ADCSStateMachine(
        initial="mode0", modes=[hardware.ADCSMode(f"mode{i}", goal=goal) for i, goal in enumerate(goals)])
    adcs = hardware.ADCSSubsystem(
        reaction_wheels=[wheel((1.0, 1.0, 0.0)), wheel((0.0, 0.0, 2.0))],
        magnetorquers=[coil((1.0, 0.0, 0.0)), coil((0.0, 1.0, 1.0))],
        thrusters=list(thrusters), state_machine=machine)
    geometry = hardware.SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
    return hardware.Satellite(geometry=geometry, adcs=adcs)


# Row 0 has the identity attitude, so its body and inertial axes coincide.
ATTITUDE = np.array([(1.0, 0.0, 0.0, 0.0), _about((1.0, 2.0, 2.0), 50.0),
                     _about((0.0, 1.0, 0.0), 90.0), _about((3.0, -1.0, 2.0), 140.0)])
ERROR_DEG = (0.0, 10.0, 90.0)
GOAL = np.vstack([_multiply(_about((0.0, 1.0, 0.0), angle), q) for angle, q in zip(ERROR_DEG, ATTITUDE)]
                 + [np.full(4, np.nan)])  # no goal on the last row
MOMENTA = np.array([(2.0e-3, 0.0), (0.0, -3.0e-3), (ROOT2 * 1.0e-3, 4.0e-3), (1.0e-3, 1.0e-3)])
WHEEL_COMMAND = np.array([(ROOT2 * 1.0e-3, 0.0), (0.0, 2.0e-3), (-1.0e-3, 1.0e-3), (5.0e-4, -5.0e-4)])
DIPOLE_COMMAND = np.array([(0.1, 0.0), (0.0, 0.2), (0.1, -0.1), (-0.2, 0.05)])
FIELD = 1.0e-5 * np.array([(0.0, 0.0, 3.0), (1.0, -2.0, 2.0), (2.0, 1.0, -1.0), (-1.0, 3.0, 0.5)])


def _fields(**changes):
    fields = {
        "satellite_attitude": ATTITUDE, "goal_attitude": GOAL,
        "satellite_wheel_momenta": MOMENTA, "commanded_wheel_torque": WHEEL_COMMAND,
        "commanded_magnetic_dipole": DIPOLE_COMMAND, "magnetic_field": FIELD,
        "adcs_goal": np.array([[1.0], [2.0], [3.0], [0.0]]),
    }
    fields.update(changes)
    return {name: value for name, value in fields.items() if value is not None}


def _vizlog(tmp_path, satellite=None, epoch=EPOCH_UTC_JD, **changes):
    config = from_satellite(satellite or _satellite(), "Python")
    sim = SimulationResult(epoch, 1, "Python", {"sat_000": SatelliteResult(TIMES, _fields(**changes), config)})
    return VizLog.open(results_to_vizlog(sim, tmp_path / "log", ephem=DE421()), mmap=False)


@pytest.fixture(scope="module")
def log(tmp_path_factory):
    return _vizlog(tmp_path_factory.mktemp("vizlog"))


# ---- epoch ------------------------------------------------------------------------------------

def test_utc_bookmarks_use_the_displayed_epoch(tmp_path):
    from GenADCS.backends.shared.viewer.timeline import Bookmark

    # Fractional UTC epoch near midnight. The viewer uses its millisecond
    # ISO date, even though the Julian date has a different precision.
    epoch = EPOCH_UTC_JD - 0.25 / 86400.0
    sat = SatelliteResult(TIMES, _fields(), from_satellite(_satellite(), "Python"))
    sim = SimulationResult(epoch, 1, "Python", {"sat_000": sat})
    bookmarks = [
        Bookmark(utc="2024-01-01T00:00:29.750Z", label="last"),
        {"utc": "2024-01-01T01:00:00.125+01:00", "label": "offset"},
        Bookmark(t_s=5.0, label="elapsed"),
        Bookmark(utc="2023-12-31T23:59:59.750Z", label="first"),
    ]
    path = results_to_vizlog(sim, tmp_path / "utc", bookmarks=bookmarks)
    log = VizLog.open(path, mmap=False)
    assert log.manifest["epoch"]["iso_utc"] == "2023-12-31T23:59:59.750Z"
    marks = log.scene["timeline"]["bookmarks"]
    assert [(b["label"], b["t_s"]) for b in marks] == [
        ("first", 0.0), ("offset", 0.375), ("elapsed", 5.0), ("last", 30.0)
    ]


@pytest.mark.parametrize("utc", ["2023-12-31T23:59:59.999Z", "2024-01-01T00:00:30.001Z"])
def test_utc_bookmark_outside_log(tmp_path, utc):
    sat = SatelliteResult(TIMES, _fields(), from_satellite(_satellite(), "Python"))
    sim = SimulationResult(EPOCH_UTC_JD, 1, "Python", {"sat_000": sat})
    with pytest.raises(ValueError, match="outside the log"):
        results_to_vizlog(sim, tmp_path / "outside", bookmarks=[{"utc": utc}])


def test_epoch_is_an_iso_utc_string_and_a_tt_julian_date(log):
    epoch = log.manifest["epoch"]
    assert epoch["iso_utc"] == "2024-01-01T00:00:00.000Z"
    assert log.manifest["time_scale"] == "TT"
    assert epoch["jd_tt_whole"] == 2460310.0
    # JD has about 40 microseconds of resolution at this magnitude.
    assert (epoch["jd_tt_frac"] - 0.5) * 86400.0 == pytest.approx(TT_MINUS_UTC_S, abs=1e-4)
    assert (log.epoch_jd_tt - EPOCH_UTC_JD) * 86400.0 == pytest.approx(TT_MINUS_UTC_S, abs=1e-4)


@pytest.mark.parametrize("utc_jd, expected", [
    (2451545.0, "2000-01-01T12:00:00.000Z"),
    (2460310.5, "2024-01-01T00:00:00.000Z"),
    # 0.123456789 d = 10666.6665696 s = 02:57:46.6665696
    (2460310.5 + 0.123456789, "2024-01-01T02:57:46.667Z"),
    # 0.9999999999 d rounds up into the next day rather than to second 60.
    (2460310.5 + 0.9999999999, "2024-01-02T00:00:00.000Z"),
    (2461000.5, "2025-11-21T00:00:00.000Z"),
])
def test_epoch_iso_string(utc_jd, expected):
    assert _epoch_iso_utc(utc_jd) == expected


def test_viewer_timeline_pattern_reads_the_epoch(log):
    # The pattern of parse_iso() in viewer/src/ui/timeline/time_fmt.gd, after it
    # drops the trailing "Z" and replaces "T" with a space.
    pattern = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:\s+(\d{1,2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?)?$")
    text = log.manifest["epoch"]["iso_utc"].removesuffix("Z").replace("T", " ")
    match = pattern.match(text)
    assert match is not None
    assert pattern.match("JD 2460310.500000") is None  # what the epoch was before
    year, month, day, hour, minute = (int(match.group(i)) for i in range(1, 6))
    moment = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
    assert moment.timestamp() + float(match.group(6)) == 1704067200.0  # 2024-01-01T00:00:00Z


def test_live_ephemeris_state_matches_the_logged_channels(log):
    # The stream rebuilds Sun and Moon from the manifest epoch. A TT epoch read
    # as UTC would move the Moon by about 70 km (1 km/s for 69 s).
    ephem = DE421()
    for row in (0, 3):
        state = _ephemeris_state(ephem, log.manifest, float(TIMES[row]))
        np.testing.assert_allclose(state["r_moon"], 1000.0 * log.read("sat_000", "r_moon")[row], atol=200.0)
        np.testing.assert_allclose(state["r_sun"], 1000.0 * log.read("sat_000", "r_sun")[row], atol=5000.0)


# ---- restored channels ------------------------------------------------------------------------

def test_restored_channels_are_declared_with_their_schema(log):
    for name, width, unit in (("pointing_err", 1, "rad"), ("tau_act_body", 3, "N m"),
                              ("h_rw_body", 3, "N m s"), ("boresight_body", 3, "-")):
        assert name in log, name
        assert (log.channels[name].width, log.channels[name].unit) == (width, unit)
    assert "recomputed from the recorded commands" in log.channels["tau_act_body"].provenance


def test_export_prefers_recorded_sunlit_fraction(tmp_path):
    fractions = np.array([[1.0], [0.0], [0.5], [0.125]])
    log = _vizlog(tmp_path, eclipse_state=fractions)
    np.testing.assert_array_equal(log.read("sat_000", "shadow_factor"), fractions)
    assert log.manifest["recorded_shadow_runs"] == ["sat_000"]
    assert "R_e_sim_km" not in log.manifest["earth"]


def test_export_keeps_shadow_fallback_per_satellite(tmp_path):
    config = from_satellite(_satellite(), "Python")
    fractions = np.array([[1.0], [0.0], [0.5], [0.125]])
    sat = SatelliteResult(TIMES, _fields(eclipse_state=fractions), config)
    other = SatelliteResult(TIMES, _fields(), config)
    sim = SimulationResult(EPOCH_UTC_JD, 1, "Python", {"sat_000": sat, "sat_001": other})
    log = VizLog.open(results_to_vizlog(sim, tmp_path / "log", ephem=DE421()), mmap=False)
    np.testing.assert_array_equal(log.read("sat_000", "shadow_factor"), fractions)
    assert log.manifest["recorded_shadow_runs"] == ["sat_000"]
    assert log.manifest["earth"]["fallback_occulter_radius_km"] == 6378.137
    assert np.isfinite(log.read("sat_001", "shadow_factor")).all()


@pytest.mark.parametrize("bad", [np.nan, -0.1, 1.1])
def test_export_rejects_invalid_sunlit_fraction(tmp_path, bad):
    with pytest.raises(ValueError, match="eclipse_state"):
        _vizlog(tmp_path, eclipse_state=np.full((4, 1), bad))


def test_pointing_error_is_the_angle_between_attitude_and_goal(log):
    error = log.read("sat_000", "pointing_err")[:, 0]
    np.testing.assert_allclose(error[:3], np.deg2rad(ERROR_DEG), atol=1e-12)
    assert np.isnan(error[3])


def test_wheel_momentum_vector_sums_the_wheels_along_their_axes(log):
    # Wheel 0 spins about (1, 1, 0) / sqrt(2) and wheel 1 about +Z.
    expected = np.array([(ROOT2 * 1.0e-3, ROOT2 * 1.0e-3, 0.0), (0.0, 0.0, -3.0e-3),
                         (1.0e-3, 1.0e-3, 4.0e-3), (1.0e-3 / ROOT2, 1.0e-3 / ROOT2, 1.0e-3)])
    np.testing.assert_allclose(log.read("sat_000", "h_rw_body"), expected, rtol=1e-12, atol=1e-18)


def test_actuator_torque_matches_a_hand_computed_row(log):
    # Row 0, identity attitude: wheels give sqrt(2)e-3 * (1, 1, 0) / sqrt(2) = (1e-3, 1e-3, 0).
    # The dipole is 0.1 * (1, 0, 0), the field (0, 0, 3e-5): m x B = (0, -3e-6, 0).
    np.testing.assert_allclose(log.read("sat_000", "tau_act_body")[0], (1.0e-3, 1.0e-3 - 3.0e-6, 0.0),
                               rtol=1e-12, atol=1e-18)


def test_actuator_torque_matches_the_simulation_torque_sum(log):
    wheel_axes = np.array([(1.0, 1.0, 0.0), (0.0, 0.0, ROOT2)]) / ROOT2
    coil_axes = np.array([(ROOT2, 0.0, 0.0), (0.0, 1.0, 1.0)]) / ROOT2
    torque = log.read("sat_000", "tau_act_body")
    for row in range(len(TIMES)):
        expected = WHEEL_COMMAND[row] @ wheel_axes + static_residual_dipole_torque(
            DIPOLE_COMMAND[row] @ coil_axes, FIELD[row], ATTITUDE[row])
        np.testing.assert_allclose(torque[row], expected, rtol=1e-12, atol=1e-18)


def test_export_prefers_delivered_torque_over_commands(tmp_path):
    config = from_satellite(_satellite(), "Python")
    sat = SatelliteResult(TIMES, _fields(), config)
    delivered = np.array([(12e-6, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1e-5), (0.0, 5e-6, 0.0)])
    sat.fields["AOCS_torque"] = delivered
    sim = SimulationResult(EPOCH_UTC_JD, 1, "Python", {"sat_000": sat})
    log = VizLog.open(results_to_vizlog(sim, tmp_path / "log"), mmap=False)
    np.testing.assert_array_equal(log.read("sat_000", "tau_act_body"), delivered)
    assert "AOCS_torque" in log.channels["tau_act_body"].provenance

    path = results_to_vizlog(sim, tmp_path / "omit", include_actuator_torque=False)
    omitted = VizLog.open(path, mmap=False)
    assert "tau_act_body" not in omitted
    assert "tau_act_body" not in {overlay.get("source") for overlay in omitted.scene["overlays"]}
    assert "h_rw_body" in omitted


def test_export_tracks_torque_source_per_satellite(tmp_path):
    thruster = hardware.Thruster((0.1, 0.0, 0.0), (0.0, 0.0, 1.0), 0.5, 220.0)
    config = from_satellite(_satellite(thrusters=[thruster]), "Python")
    sat = SatelliteResult(TIMES, _fields(commanded_wheel_torque=None, commanded_magnetic_dipole=None), config)
    delivered = np.tile((0.0, -0.05, 0.0), (len(TIMES), 1))
    sat.fields["AOCS_torque"] = delivered
    other = SatelliteResult(TIMES, _fields(), from_satellite(_satellite(), "Python"))
    sim = SimulationResult(EPOCH_UTC_JD, 1, "Python", {"sat_000": other, "sat_001": sat})
    log = VizLog.open(results_to_vizlog(sim, tmp_path / "log"), mmap=False)
    np.testing.assert_array_equal(log.read("sat_001", "tau_act_body"), delivered)
    np.testing.assert_allclose(log.read("sat_000", "tau_act_body")[0], (1e-3, 1e-3 - 3e-6, 0.0))
    assert "actuator_torque_by_run" in log.channels["tau_act_body"].provenance
    assert "AOCS_torque" in log.manifest["actuator_torque_by_run"]["sat_001"]
    assert "recorded commands" in log.manifest["actuator_torque_by_run"]["sat_000"]


def test_boresight_follows_the_active_goal(log):
    # adcs_goal is 1 (nadir with +X), 2 (Sun with +Y), 3 (quaternion goal), 0 (no goal).
    expected = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0)]
    np.testing.assert_array_equal(log.read("sat_000", "boresight_body"), expected)


def test_timeline_boresights_follow_runtime_goal_ids(tmp_path):
    satellite = _satellite(goals=[QuaternionGoal((1.0, 0.0, 0.0, 0.0))])
    machine = satellite.adcs.state_machine
    machine.timeline = [
        (20.0, NadirGoal(boresight=(1.0, 0.0, 0.0))),
        (10.0, SunGoal(boresight=(0.0, 1.0, 0.0))),
        (30.0, "mode0"),
    ]
    runtime = prepare_adcs_sm(machine)
    ids = [runtime.mode_default_goal[0], *runtime.tl_goals[:-1]]
    log = _vizlog(tmp_path, satellite, adcs_goal=np.asarray(ids, dtype=float)[:, None])
    np.testing.assert_array_equal(
        log.read("sat_000", "boresight_body"),
        [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 0, 1)],
    )
    assert log.scene["modes"]["goal"] == list(runtime.goal_names)
    assert machine.timeline[0][0] == 20.0


def test_default_overlays_offer_the_torque_and_momentum_arrows(log):
    sources = {overlay.get("source") for overlay in log.scene["overlays"]}
    assert {"tau_act_body", "h_rw_body"} <= sources


def test_channels_that_cannot_be_rebuilt_are_left_out(tmp_path):
    no_commands = _vizlog(tmp_path / "a", commanded_magnetic_dipole=None)
    assert "tau_act_body" not in no_commands and "h_rw_body" in no_commands

    thruster = hardware.Thruster((0.1, 0.0, 0.0), (0.0, 0.0, 1.0), 0.5, 220.0)
    with_thruster = _vizlog(tmp_path / "b", _satellite(thrusters=[thruster]))
    assert "tau_act_body" not in with_thruster  # thruster firings are not recorded

    # Without the recorded goal index, two goals with different boresights cannot be told apart.
    assert "boresight_body" not in _vizlog(tmp_path / "c", adcs_goal=None)
    one_axis = _satellite(goals=(NadirGoal(boresight=(0.0, 1.0, 0.0)), SunGoal(boresight=(0.0, 1.0, 0.0))))
    shared = _vizlog(tmp_path / "d", one_axis, adcs_goal=None)
    np.testing.assert_array_equal(shared.read("sat_000", "boresight_body"), np.tile((0.0, 1.0, 0.0), (4, 1)))

    no_goal = _vizlog(tmp_path / "e", goal_attitude=None)
    assert "pointing_err" not in no_goal and "boresight_body" not in no_goal


# ---- render_video(keep_frames=True) never replaces an existing directory ----------------------

def test_render_video_keeps_an_existing_frames_directory(tmp_path, monkeypatch):
    pytest.importorskip("PIL")
    monkeypatch.setattr(render_module, "find_ffmpeg", lambda: "ffmpeg")

    def no_viewer(*args, **kwargs):
        raise AssertionError("the render must stop before it looks for the viewer")

    # By module object: the name GenADCS.backends.shared.viewer is also the viewer() function.
    monkeypatch.setattr(import_module("GenADCS.backends.shared.viewer.binary_manager"), "find_viewer", no_viewer)
    notes = tmp_path / "orbit_frames" / "my_notes.txt"
    notes.parent.mkdir()
    notes.write_text("not a frame")
    job = render_module.RenderJob(keys=[render_module.CameraKey(at=0.0)])
    with pytest.raises(FileExistsError, match="orbit_frames"):
        render_module.render_video(tmp_path / "missing_log", job, tmp_path / "orbit.mp4", keep_frames=True)
    assert notes.read_text() == "not a frame"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["orbit_frames"]


@pytest.mark.parametrize("flags, include", [([], True), (["--torques", "none"], False)])
def test_convert_respects_torque_option(tmp_path, flags, include):
    cli = import_module("GenADCS.backends.shared.viewer.__main__")
    config = from_satellite(_satellite(), "Python")
    sat = SatelliteResult(TIMES, _fields(), config)
    sim = SimulationResult(EPOCH_UTC_JD, 1, "Python", {"sat_000": sat})
    source = sim.save(tmp_path / "orbit.h5")
    path = tmp_path / "orbit.vizlog"
    assert cli.main(["convert", str(source), str(path), *flags]) == 0
    log = VizLog.open(path, mmap=False)
    assert log.manifest["ephemeris"]["name"] == "DE421"
    assert ("tau_act_body" in log.channels) is include
    sources = {overlay.get("source") for overlay in log.scene["overlays"]}
    assert ("tau_act_body" in sources) is include
    assert "h_rw_body" in sources


@pytest.mark.parametrize("ephem", ("de440s", "de442s"))
def test_convert_rejects_unavailable_ephemeris(ephem, capsys):
    cli = import_module("GenADCS.backends.shared.viewer.__main__")
    with pytest.raises(SystemExit) as error:
        cli.main(["convert", "input.h5", "output.vizlog", "--ephem", ephem])
    assert error.value.code == 2
    assert "--ephem" in capsys.readouterr().err


@pytest.mark.parametrize("flags, codec", [([], "h264"), (["--codec", "gif"], "gif")])
def test_cli_render_codec(tmp_path, monkeypatch, flags, codec):
    cli = import_module("GenADCS.backends.shared.viewer.__main__")
    calls = []

    def capture(path, job, out, **options):
        calls.append(options["codec"])
        return render_module.RenderResult(out, tmp_path, {})

    monkeypatch.setattr(render_module, "render_video", capture)
    assert cli.main(["render", "input", str(tmp_path / "out"), *flags]) == 0
    assert calls == [codec]
