"""Convert GenADCS ``SimulationResult`` objects to ``adcs-vizlog`` directories."""

from __future__ import annotations

import platform
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from GenADCS.backends.python.environment.ephemeris import DE421
from GenADCS.backends.python.helpers.math.rotations.quaternion.conversions import (
    quaternion_to_dcm,
)
from GenADCS.backends.python.helpers.math.time.conversions import (
    utc_jd_to_tdb_jd,
    utc_jd_to_tt_jd,
)
from GenADCS.backends.shared.simulationresult import SatelliteResult, SimulationResult
from GenADCS.backends.shared.viewer.derive import derive_environment
from GenADCS.backends.shared.viewer.fov import sensor_fov
from GenADCS.backends.shared.viewer.interp import quat_continuity
from GenADCS.backends.shared.viewer.planetary import orientation
from GenADCS.backends.shared.viewer.scene import build_scene
from GenADCS.backends.shared.viewer.schema import (
    REQUIRED_CHANNELS,
    TARGET_KIND,
    Channel,
    channel_spec,
)
from GenADCS.backends.shared.viewer.shadow import shadow_factor
from GenADCS.backends.shared.viewer.writer import VizLogWriter

__all__ = ["results_to_vizlog"]

_EARTH_RADIUS_KM = 6378.137


def _generator() -> Dict[str, Any]:
    version = None
    for parent in Path(__file__).resolve().parents:
        pyproject = parent / "pyproject.toml"
        if not pyproject.is_file():
            continue
        try:
            match = re.search(
                r"(?m)^version\s*=\s*['\"]([^'\"]+)['\"]",
                pyproject.read_text(encoding="utf-8"),
            )
        except OSError:
            match = None
        if match:
            version = match.group(1)
            break
    sha = None
    try:
        repo = Path(__file__).resolve().parents[4]
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0:
            sha = out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {
        "name": "Generalized_ADCS",
        "version": version,
        "git_sha": sha,
        "python": platform.python_version(),
    }


def manifest_metadata(ephem: Any) -> Dict[str, Any]:
    """Manifest entries describing the producer, ephemeris and body models."""
    return {
        "generator": _generator(),
        "ephemeris": {"name": type(ephem).__name__},
        "earth": {
            "model": "WGS84",
            "a_km": _EARTH_RADIUS_KM,
            "f": 1.0 / 298.257223563,
            "R_e_sim_km": _EARTH_RADIUS_KM,
        },
        "bodies": {"sun_radius_km": 695700.0, "moon_radius_km": 1737.4},
        "shadow_model": "conical (Montenbruck & Gill 3.4.2), occulter radius R_e_sim_km",
    }


def _epoch_iso_utc(utc_jd: float) -> str:
    """A UTC Julian date as ISO-8601 with milliseconds, e.g. ``2026-03-14T23:59:00.000Z``."""
    milliseconds = round((float(utc_jd) - 2451545.0) * 86_400_000.0)
    moment = datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(milliseconds=milliseconds)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond // 1000:03d}Z"


def _unit_rows(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _unit_axes(devices: List[Any]) -> np.ndarray:
    """Unit body axes of wheels or magnetorquers, one row each, as the simulation uses them."""
    axes = np.array([np.asarray(device.orientation, dtype=float).reshape(3) for device in devices])
    return axes / np.linalg.norm(axes, axis=1, keepdims=True)


def _pointing_error(q_body: np.ndarray, q_goal: np.ndarray) -> np.ndarray:
    """Rotation angle [rad] between the attitude and the goal attitude, ``(n, 1)``; NaN without a goal."""
    q1, q2 = _unit_rows(q_body), _unit_rows(q_goal)
    sign = np.where(np.sum(q1 * q2, axis=1, keepdims=True) < 0.0, -1.0, 1.0)
    # For unit quaternions |q1 - q2| = 2 sin(angle / 4) and |q1 + q2| = 2 cos(angle / 4).
    angle = 4.0 * np.arctan2(np.linalg.norm(q1 - sign * q2, axis=1), np.linalg.norm(q1 + sign * q2, axis=1))
    return angle.reshape(-1, 1)


def _inertial_to_body(q_body_inertial: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Rotate inertial row vectors into the body frame with scalar-first ``q_body_inertial`` rows."""
    q = _unit_rows(q_body_inertial)
    w, u = q[:, :1], q[:, 1:]
    cross = np.cross(u, vectors)
    return vectors + 2.0 * w * cross + 2.0 * np.cross(u, cross)


_COMMAND_TORQUE_PROVENANCE = (
    "commanded torque recomputed from the recorded commands (wheel axes and dipole x magnetic field), "
    "without actuator limits, noise, bias or misalignment"
)


def _actuator_torque(fields: Dict[str, np.ndarray], adcs: Any, n: int) -> Optional[np.ndarray]:
    """Recorded body actuator torque [N m], falling back to nominal commands.

    Wheel and dipole commands alone cannot reconstruct thruster torque.
    """
    if "AOCS_torque" in fields:
        return np.asarray(fields["AOCS_torque"], dtype=float)
    wheels = list(getattr(adcs, "reaction_wheels", None) or ())
    mtqs = list(getattr(adcs, "magnetorquers", None) or ())
    if list(getattr(adcs, "thrusters", None) or ()) or not (wheels or mtqs):
        return None
    torque = np.zeros((n, 3), dtype=float)
    if wheels:
        commands = fields.get("commanded_wheel_torque")
        if commands is None or commands.shape[1] != len(wheels):
            return None
        torque += np.asarray(commands, dtype=float) @ _unit_axes(wheels)
    if mtqs:
        commands = fields.get("commanded_magnetic_dipole")
        if (commands is None or commands.shape[1] != len(mtqs)
                or "magnetic_field" not in fields or "satellite_attitude" not in fields):
            return None
        dipole_body = np.asarray(commands, dtype=float) @ _unit_axes(mtqs)
        field_body = _inertial_to_body(fields["satellite_attitude"], np.asarray(fields["magnetic_field"], dtype=float))
        torque += np.cross(dipole_body, field_body)
    return torque


def _goal_boresight(goal: Any) -> np.ndarray:
    """Body axis a goal points; +Z for goals that set a full attitude or none."""
    for name in ("boresight", "_boresight", "body_axis"):
        value = getattr(goal, name, None)
        if value is not None:
            axis = np.asarray(value, dtype=float).reshape(-1)
            if axis.shape == (3,) and np.all(np.isfinite(axis)) and np.linalg.norm(axis) > 0.0:
                return axis / np.linalg.norm(axis)
    return np.array([0.0, 0.0, 1.0])


def _boresight_columns(sat_res: SatelliteResult, n: int) -> Optional[np.ndarray]:
    """Boresight of the active goal per row, ``(n, 3)`` in the body frame.

    Goals are numbered in the order :func:`_extract_mode_names` lists them
    (index 0 is no goal). Without a recorded ``adcs_goal`` the channel is only
    written when every goal shares one boresight.
    """
    goals: List[Any] = [None]
    _extract_mode_names(sat_res, goals)
    axes = np.array([_goal_boresight(goal) for goal in goals])
    if "adcs_goal" in sat_res.fields:
        raw = np.asarray(sat_res.fields["adcs_goal"], dtype=float).reshape(-1)
        index = np.where(np.isfinite(raw), raw, 0.0).astype(int)
        index = np.where((index >= 0) & (index < len(axes)), index, 0)
        return axes[index]
    used = axes[1:] if len(axes) > 1 else axes
    if np.allclose(used, used[0]):
        return np.tile(used[0], (n, 1))
    return None


def _quat_conjugate(q: np.ndarray) -> np.ndarray:
    out = np.array(q, dtype=float, copy=True)
    out[..., 1:] = -out[..., 1:]
    return out


def _mode_sensor_map(sat_res: SatelliteResult) -> Optional[list[dict[str, bool]]]:
    """Extract per-ADCS-mode sensor enable dictionaries from saved config, if any."""
    encoded = (sat_res.satellite_config or {}).get("adcs_state_machine")
    if not encoded or "adcs_mode" not in sat_res.fields:
        return None
    try:
        from GenADCS.backends.shared.simulationresult.satellite_configuration import saved_part

        sm = saved_part(sat_res.satellite_config, "adcs_state_machine")
        return [dict(getattr(m, "sensors", None) or {}) for m in sm.modes]
    except Exception:
        return None


def _obc_mode_sensor_map(sat_res: SatelliteResult) -> Optional[list[dict[str, bool]]]:
    """Extract per-OBC-mode sensor enable dictionaries (propagated across transitions)."""
    encoded = (sat_res.satellite_config or {}).get("obc")
    if not encoded or "obc_mode" not in sat_res.fields:
        return None
    try:
        from GenADCS.backends.shared.simulationresult.satellite_configuration import saved_part

        obc = saved_part(sat_res.satellite_config, "obc")
        sm = getattr(obc, "state_machine", None)
        if sm is None:
            return None
        modes_flat: list[dict[str, bool]] = []

        def _walk(modes, inherited: dict[str, bool]) -> None:
            for m in modes:
                b = dict(inherited)
                s_bind = (getattr(m, "bindings", None) or {}).get("sensors")
                if s_bind:
                    if "*" in s_bind and not s_bind["*"]:
                        b = {"*": False}
                    b.update(s_bind)
                subs = getattr(m, "submodes", None) or ()
                if subs:
                    _walk(subs, b)
                else:
                    modes_flat.append(b)

        _walk(sm.modes, {})
        return modes_flat
    except Exception:
        return None


def _sensor_enabled_in_mode(sensor_type: str, mode_sensors: dict[str, bool]) -> bool:
    if sensor_type in mode_sensors:
        return bool(mode_sensors[sensor_type])
    if "*" in mode_sensors:
        return bool(mode_sensors["*"])
    return True


def _compute_sensor_active(
    satellite: Any,
    r_sc_km: np.ndarray,
    r_sun_km: np.ndarray,
    r_moon_km: np.ndarray,
    q_gcrs_body: np.ndarray,
    shadow: np.ndarray,
    sat_res: Optional[SatelliteResult] = None,
) -> Optional[np.ndarray]:
    """Return ``(n_rows, n_sensors)``: ``1.0`` active, ``0.0`` occluded/out-of-FOV, ``-1.0`` turned off."""
    adcs = getattr(satellite, "adcs", None)
    sensors = list(getattr(adcs, "sensors", None) or ())
    if not sensors:
        return None
    mode_maps = _mode_sensor_map(sat_res) if sat_res is not None else None
    adcs_mode_col = sat_res.fields.get("adcs_mode") if sat_res is not None else None
    obc_maps = _obc_mode_sensor_map(sat_res) if sat_res is not None else None
    obc_mode_col = sat_res.fields.get("obc_mode") if sat_res is not None else None
    n = len(r_sc_km)
    active = np.ones((n, len(sensors)), dtype=float)
    for k in range(n):
        r_sat = r_sc_km[k]
        r_sat_norm = float(np.linalg.norm(r_sat))
        earth_dir_gcrs = -r_sat / r_sat_norm if r_sat_norm > 0.0 else np.array([0.0, 0.0, 1.0])
        sun_vec = r_sun_km[k] - r_sat
        sun_norm = float(np.linalg.norm(sun_vec))
        sun_dir_gcrs = sun_vec / sun_norm if sun_norm > 0.0 else np.array([1.0, 0.0, 0.0])

        R_gb = np.asarray(quaternion_to_dcm(q_gcrs_body[k]), dtype=float)
        earth_dir_body = R_gb.T @ earth_dir_gcrs
        sun_dir_body = R_gb.T @ sun_dir_gcrs
        mode_sensors: Optional[dict[str, bool]] = None
        if mode_maps is not None and adcs_mode_col is not None:
            mid = int(adcs_mode_col[k, 0])
            if 0 <= mid < len(mode_maps):
                mode_sensors = dict(mode_maps[mid])
        if obc_maps is not None and obc_mode_col is not None:
            oid = int(obc_mode_col[k, 0])
            if 0 <= oid < len(obc_maps) and obc_maps[oid]:
                mode_sensors = {**(mode_sensors or {}), **obc_maps[oid]}

        for s_idx, s in enumerate(sensors):
            name = type(s).__name__
            if not bool(getattr(s, "enabled", True)):
                active[k, s_idx] = -1.0
                continue
            if mode_sensors is not None and not _sensor_enabled_in_mode(name, mode_sensors):
                active[k, s_idx] = -1.0
                continue
            if name == "AutonomousStarTracker":
                # The tracker applies its own limb margin, Sun, Moon and star gates.
                # Its attitude maps GCRS to body and its vectors are in metres.
                active[k, s_idx] = s.availability(
                    attitude=_quat_conjugate(q_gcrs_body[k]),
                    earth_inertial=-1000.0 * r_sat,
                    sun_inertial=1000.0 * sun_vec,
                    moon_inertial=1000.0 * (r_moon_km[k] - r_sat),
                    position=1000.0 * r_sat,
                )
                continue
            fov = sensor_fov(s)
            if fov is None:
                continue
            if name == "CoarseSunSensor":
                b = fov.boresight_body / max(float(np.linalg.norm(fov.boresight_body)), 1e-12)
                ang_sun = float(np.arccos(np.clip(np.dot(b, sun_dir_body), -1.0, 1.0)))
                if shadow[k] <= 0.0 or ang_sun > fov.fov_half_rad:
                    active[k, s_idx] = 0.0
            elif name in ("FineSunSensor", "FineEarthSensor"):
                target_body = sun_dir_body if name == "FineSunSensor" else earth_dir_body
                if name == "FineSunSensor" and shadow[k] <= 0.0:
                    active[k, s_idx] = 0.0
                    continue
                q_sb = np.asarray(getattr(s, "orientation", (1.0, 0.0, 0.0, 0.0)), dtype=float)
                v_s = np.asarray(quaternion_to_dcm(q_sb), dtype=float) @ target_body
                if v_s[2] <= 0.0:
                    active[k, s_idx] = 0.0
                else:
                    ax = abs(float(np.arctan2(v_s[0], v_s[2])))
                    ay = abs(float(np.arctan2(v_s[1], v_s[2])))
                    hy = fov.fov_half_y_rad if fov.fov_half_y_rad is not None else fov.fov_half_rad
                    if ax > fov.fov_half_rad or ay > hy:
                        active[k, s_idx] = 0.0
    return active


def _sat_columns(
    sat_res: SatelliteResult,
    satellite: Any,
    epoch_jd: float,
    ephem: Any,
    *,
    include_actuator_torque: bool = True,
) -> tuple[Dict[str, np.ndarray], Dict[str, Channel], List[str]]:
    t_s = np.asarray(sat_res.times_s, dtype=float)
    n = len(t_s)
    fields = sat_res.fields
    synthesized: List[str] = []

    if "satellite_position" in fields:
        r_sc = np.asarray(fields["satellite_position"], dtype=float) / 1000.0
    else:
        r_sc = np.tile(np.array([6878.137, 0.0, 0.0]), (n, 1))
        synthesized.append("r_sc")
    if "satellite_velocity" in fields:
        v_sc = np.asarray(fields["satellite_velocity"], dtype=float) / 1000.0
    else:
        v_sc = np.zeros((n, 3), dtype=float)
        synthesized.append("v_sc")

    if "satellite_attitude" in fields:
        # GenADCS stores q_body_inertial; viewer expects q_gcrs_body.
        q_gcrs_body = quat_continuity(_quat_conjugate(fields["satellite_attitude"]))
    else:
        q_gcrs_body = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (n, 1))
        synthesized.append("q_gcrs_body")

    if "satellite_rate" in fields:
        w_body = np.asarray(fields["satellite_rate"], dtype=float)
    else:
        w_body = np.zeros((n, 3), dtype=float)
        synthesized.append("w_body")

    jd = epoch_jd + t_s / 86400.0
    env = derive_environment(ephem, jd)
    r_sun = env["r_sun"]
    r_moon = env["r_moon"]
    q_itrs_gcrs = env["q_itrs_gcrs"]
    if "eclipse_state" in fields:
        # The run can have a custom occulting radius. Preserve the recorded
        # visible fraction, including penumbra, for lighting and sensor flags.
        shadow = np.asarray(fields["eclipse_state"], dtype=float).reshape(-1, 1)
        if not np.all(np.isfinite(shadow)) or np.any((shadow < 0.0) | (shadow > 1.0)):
            raise ValueError("eclipse_state must contain visible fractions in [0, 1]")
    else:
        shadow = np.asarray(shadow_factor(r_sc, r_sun), dtype=float).reshape(-1, 1)

    cols: Dict[str, np.ndarray] = {
        "t_s": t_s.reshape(-1, 1),
        "r_sc": r_sc,
        "v_sc": v_sc,
        "q_gcrs_body": q_gcrs_body,
        "w_body": w_body,
        "r_sun": r_sun,
        "r_moon": r_moon,
        "q_itrs_gcrs": q_itrs_gcrs,
        "q_sun_gcrs": orientation("sun", jd),
        "q_moon_gcrs": orientation("moon", jd),
        "shadow_factor": shadow,
    }
    if hasattr(ephem, "position_eci"):
        jd_tdb = np.array([utc_jd_to_tdb_jd(float(j)) for j in jd], dtype=float)
        for planet in ("mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune"):
            cols[f"r_{planet}"] = np.asarray(ephem.position_eci(planet, jd_tdb), dtype=float)
            cols[f"q_{planet}_gcrs"] = orientation(planet, jd)
    specs: Dict[str, Channel] = {name: channel_spec(name) for name in cols}

    adcs = getattr(satellite, "adcs", None)
    wheels = list(getattr(adcs, "reaction_wheels", None) or ())
    if "satellite_wheel_momenta" in fields and fields["satellite_wheel_momenta"].shape[1] > 0:
        h_wheel = np.asarray(fields["satellite_wheel_momenta"], dtype=float)
        cols["h_wheel"] = h_wheel
        specs["h_wheel"] = channel_spec("h_wheel", width=h_wheel.shape[1])
        if len(wheels) == h_wheel.shape[1]:
            inertias = np.array([float(rw.rotational_inertia) for rw in wheels], dtype=float)
            cols["wheel_speed"] = h_wheel / np.where(inertias > 0.0, inertias, 1.0)
            specs["wheel_speed"] = channel_spec("wheel_speed", width=h_wheel.shape[1])
            cols["h_rw_body"] = h_wheel @ _unit_axes(wheels)
            specs["h_rw_body"] = channel_spec("h_rw_body")

    tau_act = _actuator_torque(fields, adcs, n) if include_actuator_torque else None
    if tau_act is not None:
        cols["tau_act_body"] = tau_act
        source = "delivered torque from recorded AOCS_torque" if "AOCS_torque" in fields else _COMMAND_TORQUE_PROVENANCE
        specs["tau_act_body"] = channel_spec("tau_act_body", provenance=source)

    if "commanded_magnetic_dipole" in fields and fields["commanded_magnetic_dipole"].shape[1] > 0:
        cmd_mtq = np.asarray(fields["commanded_magnetic_dipole"], dtype=float)
        cols["user_mtq_dipole"] = cmd_mtq
        specs["user_mtq_dipole"] = channel_spec("user_mtq_dipole", width=cmd_mtq.shape[1], unit="A m^2", frame="BODY")

    if "goal_attitude" in fields:
        cols["target_kind"] = np.full((n, 1), float(TARGET_KIND["quaternion"]))
        cols["target"] = quat_continuity(_quat_conjugate(fields["goal_attitude"]))
        specs["target_kind"] = channel_spec("target_kind")
        specs["target"] = channel_spec("target")
        if "satellite_attitude" in fields:
            cols["pointing_err"] = _pointing_error(fields["satellite_attitude"], fields["goal_attitude"])
            specs["pointing_err"] = channel_spec("pointing_err")
        boresight = _boresight_columns(sat_res, n)
        if boresight is not None:
            cols["boresight_body"] = boresight
            specs["boresight_body"] = channel_spec("boresight_body")

    if "estimated_attitude" in fields:
        cols["q_est"] = quat_continuity(_quat_conjugate(fields["estimated_attitude"]))
        specs["q_est"] = channel_spec("q_est")

    if "estimated_rate" in fields:
        cols["w_est"] = np.asarray(fields["estimated_rate"], dtype=float)
        specs["w_est"] = channel_spec("w_est")

    if "magnetic_field" in fields:
        cols["b_field"] = np.asarray(fields["magnetic_field"], dtype=float)
        specs["b_field"] = channel_spec("b_field")

    for raw_name, viz_name in (
        ("obc_mode", "user_obc_mode"),
        ("adcs_mode", "user_adcs_mode"),
        ("adcs_goal", "user_adcs_goal"),
    ):
        if raw_name in fields:
            arr = np.asarray(fields[raw_name], dtype=float).reshape(-1, 1)
            cols[viz_name] = arr
            specs[viz_name] = channel_spec(viz_name, width=1, unit="-", frame="-")

    sensor_active = _compute_sensor_active(satellite, r_sc, r_sun, r_moon, q_gcrs_body, shadow[:, 0], sat_res)
    if sensor_active is not None:
        cols["user_sensor_active"] = sensor_active
        specs["user_sensor_active"] = channel_spec(
            "user_sensor_active", width=sensor_active.shape[1], unit="-", frame="-"
        )

    thruster_active = _compute_thruster_active(satellite, len(r_sc), sat_res)
    if thruster_active is not None:
        cols["user_thruster_active"] = thruster_active
        specs["user_thruster_active"] = channel_spec(
            "user_thruster_active", width=thruster_active.shape[1], unit="-", frame="-"
        )

    return cols, specs, synthesized


def _obc_mode_actuator_map(sat_res: SatelliteResult) -> Optional[list[dict[object, bool]]]:
    """Extract per-OBC-mode actuator enable dictionaries."""
    encoded = (sat_res.satellite_config or {}).get("obc")
    if not encoded or "obc_mode" not in sat_res.fields:
        return None
    try:
        from GenADCS.backends.shared.simulationresult.satellite_configuration import saved_part

        obc = saved_part(sat_res.satellite_config, "obc")
        sm = getattr(obc, "state_machine", None)
        if sm is None:
            return None
        modes_flat: list[dict[object, bool]] = []

        def _walk(modes, inherited: dict[object, bool]) -> None:
            for m in modes:
                b = dict(inherited)
                a_bind = (getattr(m, "bindings", None) or {}).get("actuators")
                if a_bind:
                    if "*" in a_bind and not a_bind["*"]:
                        b = {"*": False}
                    b.update(a_bind)
                subs = getattr(m, "submodes", None) or ()
                if subs:
                    _walk(subs, b)
                else:
                    modes_flat.append(b)

        _walk(sm.modes, {})
        return modes_flat
    except Exception:
        return None


def _compute_thruster_active(
    satellite: Any,
    n_rows: int,
    sat_res: Optional[SatelliteResult] = None,
) -> Optional[np.ndarray]:
    """Return ``(n_rows, n_thrusters)``: ``1.0`` firing, ``0.0`` off."""
    adcs = getattr(satellite, "adcs", None)
    thrusters = list(getattr(adcs, "thrusters", None) or ())
    if not thrusters:
        return None
    obc_maps = _obc_mode_actuator_map(sat_res) if sat_res is not None else None
    obc_mode_col = sat_res.fields.get("obc_mode") if sat_res is not None else None
    active = np.zeros((n_rows, len(thrusters)), dtype=float)
    for k in range(n_rows):
        mode_acts: Optional[dict[object, bool]] = None
        if obc_maps is not None and obc_mode_col is not None:
            oid = int(obc_mode_col[k, 0])
            if 0 <= oid < len(obc_maps):
                mode_acts = obc_maps[oid]
        for idx, thr in enumerate(thrusters):
            enabled = bool(getattr(thr, "enabled", True))
            if mode_acts is not None:
                name = getattr(thr, "name", None)
                if name and name in mode_acts:
                    enabled = bool(mode_acts[name])
                elif ("thruster", idx) in mode_acts:
                    enabled = bool(mode_acts[("thruster", idx)])
                elif "thrusters" in mode_acts:
                    enabled = bool(mode_acts["thrusters"])
                elif "Thruster" in mode_acts:
                    enabled = bool(mode_acts["Thruster"])
                elif "*" in mode_acts:
                    enabled = bool(mode_acts["*"])
            active[k, idx] = 1.0 if enabled else 0.0
    return active


def _extract_mode_names(sat_res: SatelliteResult, goals: Optional[List[Any]] = None) -> Dict[str, List[str]]:
    """Extract ordered OBC mode, ADCS mode, and goal class names from saved config.

    When ``goals`` is given, each goal object is appended to it in the same order as its name.
    """
    out: Dict[str, List[str]] = {"obc": [], "adcs": [], "goal": ["NoGoal"]}
    cfg = sat_res.satellite_config or {}
    try:
        from GenADCS.backends.shared.simulationresult.satellite_configuration import saved_part

        adcs_sm = saved_part(cfg, "adcs_state_machine") if cfg.get("adcs_state_machine") else None
        obc = saved_part(cfg, "obc") if cfg.get("obc") else None
    except Exception:
        adcs_sm = None
        obc = None

    def _reg_goal(g: Any) -> None:
        if g is not None and type(g).__name__ != "NoGoal":
            out["goal"].append(type(g).__name__)
            if goals is not None:
                goals.append(g)

    if adcs_sm is not None:
        out["adcs"] = [m.name for m in adcs_sm.modes]
        for m in adcs_sm.modes:
            _reg_goal(getattr(m, "goal", None))
        # All three runtimes register timeline goals in stable time order.
        timeline = getattr(adcs_sm, "timeline", None) or ()
        for _, target in sorted(timeline, key=lambda entry: entry[0]):
            if not isinstance(target, str):
                _reg_goal(target)

    if obc is not None and getattr(obc, "state_machine", None) is not None:
        obc_sm = obc.state_machine

        def _walk_obc(modes: Any, prefix: str = "") -> None:
            for m in modes:
                full = f"{prefix}.{m.name}" if prefix else m.name
                adcs_b = (getattr(m, "bindings", None) or {}).get("adcs")
                if isinstance(adcs_b, tuple) and len(adcs_b) == 2:
                    _reg_goal(adcs_b[1])
                elif adcs_b is not None and not isinstance(adcs_b, str):
                    _reg_goal(adcs_b)
                subs = getattr(m, "submodes", None) or ()
                if subs:
                    _walk_obc(subs, full)
                else:
                    out["obc"].append(full)

        _walk_obc(obc_sm.modes)
        for tr in getattr(obc_sm, "transitions", None) or ():
            _reg_goal(getattr(tr.trigger, "goal", None))
        for tl in (getattr(obc_sm, "timeline", None) or (), getattr(obc, "timeline", None) or ()):
            for entry in tl:
                if len(entry) >= 3:
                    _reg_goal(entry[2])
    return out


def results_to_vizlog(
    sim: SimulationResult,
    path: str | Path,
    *,
    ephem: Any = None,
    include_actuator_torque: bool = True,
    overwrite: bool = False,
    model: Optional[str | Path] = None,
    overlays: Optional[Any] = "default",
    extra_channels: Optional[Dict[str, np.ndarray]] = None,
    bookmarks: Optional[List[Any]] = None,
    sites: Optional[List[Any]] = None,
) -> Path:
    """Convert a GenADCS :class:`SimulationResult` into a vizlog directory.

    Use recorded ``AOCS_torque`` where available. Otherwise reconstruct
    commanded torque when possible. Set ``include_actuator_torque=False``
    to omit both sources and the default torque overlay while retaining
    wheel momentum.
    """
    if ephem is None:
        ephem = DE421()

    sat_items = list(sim.satellites.items())
    first_sat = sat_items[0][1].to_satellite(partial=True)
    per_run = [
        _sat_columns(sat_res, sat_res.to_satellite(partial=True), sim.epoch_jd, ephem,
                     include_actuator_torque=include_actuator_torque)
        for _, sat_res in sat_items
    ]

    for name, arr in (extra_channels or {}).items():
        arr = np.asarray(arr, dtype=float)
        arr = arr.reshape(len(arr), -1)
        for cols, specs_i, _ in per_run:
            cols[name] = arr
            specs_i[name] = channel_spec(name, arr.shape[1])

    specs: Dict[str, Channel] = {}
    for _, specs_i, _ in per_run:
        for ch_name, ch_spec in specs_i.items():
            if ch_name not in specs or ch_spec.width > specs[ch_name].width:
                specs[ch_name] = ch_spec

    for cols, _, _ in per_run:
        for ch_name, ch_spec in specs.items():
            if ch_name in cols and cols[ch_name].shape[1] < ch_spec.width:
                pad = ch_spec.width - cols[ch_name].shape[1]
                cols[ch_name] = np.hstack(
                    [cols[ch_name], np.full((cols[ch_name].shape[0], pad), np.nan, dtype=float)]
                )

    # The channel table is shared even when satellites record different fields.
    torque_sources = {
        sid: run_specs["tau_act_body"].provenance
        for (sid, _), (_, run_specs, _) in zip(sat_items, per_run)
        if "tau_act_body" in run_specs
    }
    mixed_torque = len(set(torque_sources.values())) > 1
    if mixed_torque:
        specs["tau_act_body"] = channel_spec("tau_act_body", provenance="see actuator_torque_by_run in the manifest")

    required = [n for n in REQUIRED_CHANNELS if n != "t_s"]
    ordered = required + [n for n in specs if n not in REQUIRED_CHANNELS]
    channels = [channel_spec("t_s")] + [specs[n] for n in ordered]
    names = {c.name for c in channels}

    # The simulation epoch is a UTC Julian date. The manifest stores the same
    # instant twice: as a TT Julian date and as an ISO-8601 UTC string.
    epoch_jd = float(sim.epoch_jd)
    epoch_iso = _epoch_iso_utc(epoch_jd)
    scene = build_scene(first_sat, model=model)
    sat_scenes: Dict[str, Any] = {}
    if len(sat_items) > 1:
        for sid, sres in sat_items:
            sat_scenes[sid] = build_scene(sres.to_satellite(partial=True), model=model)
        scene["satellites"] = sat_scenes
    modes_info = _extract_mode_names(sat_items[0][1])
    if any(k in specs for k in ("user_obc_mode", "user_adcs_mode", "user_adcs_goal")):
        scene["modes"] = modes_info
        scene["modes_by_satellite"] = {
            sid: _extract_mode_names(sres) for sid, sres in sat_items
        }

    if overlays is not None:
        from GenADCS.backends.shared.viewer.overlays import default_overlays, validate_overlays

        info = {c.name: c.to_json() for c in channels}
        is_default_overlays = isinstance(overlays, str) and overlays == "default"
        if is_default_overlays:
            first = per_run[0][0]
            ref = {}
            for ch in ("tau_act_body", "tau_dist_body", "h_rw_body"):
                if ch in first:
                    mags = np.linalg.norm(first[ch], axis=1)
                    mags = mags[np.isfinite(mags) & (mags > 0)]
                    if len(mags):
                        ref[ch] = float(np.percentile(mags, 10))
            scene["overlays"] = validate_overlays(default_overlays(info, scene, ref), info, scene)
            for sid, s_scene in sat_scenes.items():
                s_scene["overlays"] = validate_overlays(default_overlays(info, s_scene, ref), info, s_scene)
        else:
            validated = validate_overlays(overlays, info, scene)
            scene["overlays"] = validated
            for s_scene in sat_scenes.values():
                s_scene["overlays"] = validated

    if bookmarks or sites:
        from GenADCS.backends.shared.viewer.timeline import validate_timeline

        t_last = max(float(c["t_s"][-1, 0]) for c, _, _ in per_run)
        # Match the viewer's UTC clock in time_fmt.gd. It uses the manifest's
        # millisecond ISO epoch and ignores leap seconds during the run.
        epoch = datetime.fromisoformat(epoch_iso.replace("Z", "+00:00"))
        scene["timeline"] = validate_timeline(
            bookmarks, sites, t_range=(0.0, t_last),
            utc_to_t_s=lambda moment: (moment - epoch).total_seconds(),
        )

    metadata = manifest_metadata(ephem)
    if mixed_torque:
        metadata["actuator_torque_by_run"] = torque_sources
    recorded = [key for key, sat in sat_items if "eclipse_state" in sat.fields]
    if recorded:
        # Saved samples do not identify the occulting radius. Keep the
        # display ellipsoid separate from the simulated shadow.
        earth = metadata["earth"]
        fallback_radius = earth.pop("R_e_sim_km")
        metadata["shadow_model"] = "recorded eclipse_state where available"
        metadata["recorded_shadow_runs"] = recorded
        if len(recorded) < len(sat_items):
            metadata["shadow_model"] += ", conical fallback for other runs"
            earth["fallback_occulter_radius_km"] = fallback_radius
    all_synthesized = sorted({ch for _, _, synth in per_run for ch in synth})
    if all_synthesized:
        metadata["synthesized_channels"] = all_synthesized

    with VizLogWriter(
        path,
        channels,
        epoch_jd_tt=float(utc_jd_to_tt_jd(epoch_jd)),
        epoch_iso_utc=epoch_iso,
        scene=scene,
        metadata=metadata,
        overwrite=overwrite,
    ) as writer:
        for (sat_id, _), (cols, _, synth) in zip(sat_items, per_run):
            t_col = cols["t_s"][:, 0]
            dt = float(np.median(np.diff(t_col))) if len(t_col) > 1 else None
            extra_info = {"synthesized_channels": synth} if synth else {}
            writer.write_run(sat_id, {k: v for k, v in cols.items() if k in names}, dt_s=dt, **extra_info)
    return Path(path)
