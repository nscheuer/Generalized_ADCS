"""Static spacecraft scene description for the Godot 3-D viewer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from GenADCS.backends.shared.viewer.fov import sensor_fov

__all__ = ["build_scene", "sensor_layout"]


def _unit(vec: Any) -> np.ndarray:
    arr = np.asarray(vec, dtype=float)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else np.array([0.0, 0.0, 1.0])


def _panel_basis(angles: Any) -> np.ndarray:
    roll, pitch, yaw = (float(a) for a in angles)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _ids(objs: List[Any], prefix_override: Optional[str] = None) -> List[str]:
    counts: Dict[str, int] = {}
    out = []
    for o in objs:
        base = prefix_override or type(o).__name__.lower()
        idx = counts.get(base, 0)
        out.append(f"{base}{idx}")
        counts[base] = idx + 1
    return out


def sensor_layout(satellite: Any) -> List[Dict[str, Any]]:
    """Return metadata blocks for each sensor on ``satellite.adcs``."""
    adcs = getattr(satellite, "adcs", None)
    sensors = list(getattr(adcs, "sensors", None) or ())
    layout: List[Dict[str, Any]] = []
    for sid, s in zip(_ids(sensors), sensors):
        layout.append({"id": sid, "type": type(s).__name__})
    return layout


def build_scene(satellite: Any, model: Optional[str | Path] = None) -> Dict[str, Any]:
    """Static description of a GenADCS spacecraft for ``scene.json``."""
    adcs = getattr(satellite, "adcs", None)
    wheels = list(getattr(adcs, "reaction_wheels", None) or ())
    mtqs = list(getattr(adcs, "magnetorquers", None) or ())
    thrusters = list(getattr(adcs, "thrusters", None) or ())

    actuators: List[Dict[str, Any]] = []
    for idx, (aid, rw) in enumerate(zip(_ids(wheels, "rw"), wheels)):
        actuators.append({
            "id": aid,
            "index": idx,
            "rw_index": idx,
            "type": "rw",
            "position_body_m": np.asarray(rw.position, dtype=float),
            "axis_body": _unit(rw.orientation),
            "J_kgm2": float(rw.rotational_inertia),
            "u_max": float(rw.max_torque),
            "h_max_Nms": float(rw.max_momentum),
            "enabled": bool(getattr(rw, "enabled", True)),
            "node": None,
        })
    for m_idx, (aid, mtq) in enumerate(zip(_ids(mtqs, "mtq"), mtqs)):
        actuators.append({
            "id": aid,
            "index": len(wheels) + m_idx,
            "mtq_index": m_idx,
            "type": "mtq",
            "position_body_m": np.asarray(mtq.position, dtype=float),
            "axis_body": _unit(mtq.orientation),
            "u_max": float(mtq.max_dipole),
            "enabled": bool(getattr(mtq, "enabled", True)),
            "node": None,
        })
    for t_idx, (aid, thr) in enumerate(zip(_ids(thrusters, "thruster"), thrusters)):
        actuators.append(
            {
                "id": aid,
                "index": len(wheels) + len(mtqs) + t_idx,
                "thruster_index": t_idx,
                "type": "thruster",
                "position_body_m": np.asarray(thr.position, dtype=float),
                "axis_body": _unit(thr.orientation),
                "thrust_N": float(thr.thrust),
                "isp_s": float(thr.isp),
                "enabled": bool(getattr(thr, "enabled", False)),
                "node": None,
            }
        )

    raw_sensors = list(getattr(adcs, "sensors", None) or ())
    sensors: List[Dict[str, Any]] = []
    for block, s in zip(sensor_layout(satellite), raw_sensors):
        entry = dict(block)
        entry["position_body_m"] = np.asarray(
            getattr(s, "position", (0.0, 0.0, 0.0)), dtype=float
        )
        entry["orientation_quat"] = np.asarray(
            getattr(s, "orientation", (1.0, 0.0, 0.0, 0.0)), dtype=float
        )
        entry["enabled"] = bool(getattr(s, "enabled", True))
        fov = sensor_fov(s)
        if fov is not None:
            entry["boresight_body"] = fov.boresight_body
            entry["fov_half_rad"] = fov.fov_half_rad
            if fov.fov_half_y_rad is not None:
                entry["fov_half_y_rad"] = fov.fov_half_y_rad
            entry["fov_assumed"] = fov.assumed
            entry["bidirectional"] = fov.bidirectional
            entry["exclusion"] = fov.exclusion
        entry["node"] = None
        sensors.append(entry)

    geometry = satellite.geometry
    panels: List[Dict[str, Any]] = []
    for p in getattr(geometry, "panels", None) or ():
        basis = _panel_basis(p.orientation)
        dims = np.asarray(p.dimensions, dtype=float)
        panels.append({
            "position_body_m": np.asarray(p.position, dtype=float),
            "center_body_m": np.asarray(p.position, dtype=float),
            "orientation_rad": np.asarray(p.orientation, dtype=float),
            "dimensions_m": dims,
            "x_axis_body": basis[:, 0],
            "y_axis_body": basis[:, 1],
            "normal_body": basis[:, 2],
            "area_m2": float(dims[0] * dims[1]),
            "eta_s": float(p.eta_s),
            "eta_d": float(p.eta_d),
            "eta_a": float(p.eta_a),
            "CD": float(p.cd),
        })

    mesh = None
    if model is not None:
        side_path = Path(model).resolve()
        side = json.loads(side_path.read_text(encoding="utf-8"))
        if side.get("format") != "adcs-spacecraft-model":
            raise ValueError(f"{side_path} is not a spacecraft model sidecar")
        mesh = {
            "sidecar": str(side_path),
            "sha256": hashlib.sha256(side_path.read_bytes()).hexdigest(),
            "coords": side["coords"],
            "units": side["units"],
            "lods": [
                {**lod, "path": str(side_path.parent / lod["file"])}
                for lod in side["lods"]
            ],
            "nodes": {
                n: {
                    k: v
                    for k, v in e.items()
                    if k in ("role", "actuator", "sensor", "articulation", "axis_body", "pivot_body")
                }
                for n, e in side["nodes"].items()
            },
        }
        for node, entry in side["nodes"].items():
            target_list = (
                actuators if "actuator" in entry else sensors if "sensor" in entry else []
            )
            for item in target_list:
                if item["id"] == entry.get("actuator", entry.get("sensor")):
                    item["node"] = node

    inertia = np.asarray(geometry.inertia, dtype=float)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (inertia + inertia.T))
    if np.linalg.det(eigvecs) < 0.0:
        eigvecs[:, 2] = -eigvecs[:, 2]
    com = np.asarray(getattr(geometry, "center_of_mass", (0.0, 0.0, 0.0)), dtype=float)
    return {
        "spacecraft": {
            "mass_kg": float(geometry.mass),
            "com_body_m": com,
            "inertia_ref_kgm2": inertia,
            "inertia_com_kgm2": inertia,
            "inertia_principal": {
                "moments": eigvals,
                "axes": eigvecs,
            },
        },
        "mesh": mesh,
        "panels": panels,
        "actuators": actuators,
        "sensors": sensors,
        "boresights": {"boresight": np.array([0.0, 0.0, 1.0])},
        "disturbances": [],
    }
