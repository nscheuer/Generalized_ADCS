"""ICEYE constellation orbit propagation from CelesTrak OMM/GP data.

Fetches the live CelesTrak GP/OMM catalog for all active ``ICEYE`` satellites,
aligns every spacecraft to a common epoch via SGP4 (TEME -> GCRS), and
propagates the full constellation with RK4 + J2 gravity and fixed attitude
(no torques, no ADCS actuation) using ``simulate_constellation`` and Godot
visualization.

Note: ``simulate_constellation`` currently dispatches through
``CoupledSolver(CoupledRK4Propagator(...))`` (there is no standalone
``RK4OrbitalPropagator`` in ``GenADCS`` yet); setting ``torques=[]``, zero
initial body rates, and no ADCS actuators keeps attitude fixed while
integrating each orbit with RK4 + J2.

Run from the repository root:
    venv/bin/python GenADCS/examples/other/constellation/iceye.py
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import urllib.request

import numpy as np
from sgp4 import omm
from sgp4.api import Satrec, jday

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    simulate_constellation,
)
from GenADCS.backends.python.dynamics import ZonalForceModel
from GenADCS.backends.python.helpers.math.frames.conversions import teme_to_gcrf_matrix
from GenADCS.backends.python.helpers.math.time.conversions import utc_jd_to_tt_jd
from GenADCS.backends.shared.viewer import viewer

CELESTRAK_ICEYE_URL = "https://celestrak.org/NORAD/elements/gp.php?NAME=ICEYE&FORMAT=json"
BACKEND = "Rust"  # "Python", "C", or "Rust"


def fetch_iceye_omm(url: str = CELESTRAK_ICEYE_URL, timeout_s: float = 15.0) -> list[dict]:
    """Fetch CelesTrak GP/OMM records for all ICEYE satellites."""
    req = urllib.request.Request(url, headers={"User-Agent": "Generalized_ADCS/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"No ICEYE OMM records returned from {url}")
    return data


def _omm_epoch_jd(epoch_str: str) -> float:
    dt = datetime.fromisoformat(epoch_str.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    sec = dt.second + dt.microsecond * 1e-6
    jd_day, jd_frac = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, sec)
    return float(jd_day + jd_frac)


def states_from_omm(records: list[dict]) -> tuple[list[str], list[State], float]:
    """Align all OMM records to a common epoch (max epoch) and convert TEME -> GCRS."""
    epoch_jds = [_omm_epoch_jd(rec["EPOCH"]) for rec in records]
    common_jd = max(epoch_jds)
    jd_int = float(int(common_jd))
    jd_frac = float(common_jd - jd_int)
    rot_teme_to_gcrf = teme_to_gcrf_matrix(utc_jd_to_tt_jd(common_jd))

    names: list[str] = []
    states: list[State] = []
    for rec in records:
        sat = Satrec()
        omm.initialize(sat, rec)
        err, r_teme_km, v_teme_kms = sat.sgp4(jd_int, jd_frac)
        if err != 0:
            continue
        r_gcrf_m = rot_teme_to_gcrf @ (np.asarray(r_teme_km, dtype=float) * 1000.0)
        v_gcrf_ms = rot_teme_to_gcrf @ (np.asarray(v_teme_kms, dtype=float) * 1000.0)
        names.append(str(rec.get("OBJECT_NAME", rec.get("NORAD_CAT_ID", "ICEYE"))))
        states.append(
            State(
                attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.0, 0.0, 0.0)),
                orbit=OrbitalState.from_cartesian(
                    position=tuple(r_gcrf_m),
                    velocity=tuple(v_gcrf_ms),
                    julian_date=common_jd,
                ),
            )
        )
    if not states:
        raise RuntimeError("SGP4 initialization failed for all ICEYE OMM records")
    return names, states, common_jd


def simulate_iceye(
    records: list[dict] | None = None,
    *,
    backend: str = BACKEND,
    tf_s: float = 5_700.0,
    dt_s: float = 5.0,
    show: bool = True,
):
    """Propagate all ICEYE satellites with RK4 + J2 and fixed inertial attitude."""
    if records is None:
        records = fetch_iceye_omm()
    names, states, common_jd = states_from_omm(records)

    earth = Earth()
    environment = Environment(planetary_body=earth, ephemeris=DE421())
    geometry = SatelliteGeometry(mass=100.0, inertia=np.diag((5.0, 5.0, 3.0)), panels=[])
    satellite = Satellite(geometry=geometry, adcs=ADCSSubsystem())
    dynamics = DynamicsConfig(
        forces=[ZonalForceModel(geometry, environment, degrees=(2,))],
        torques=[],
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=dt_s), tf=tf_s, progress=True)

    result = simulate_constellation(
        satellite,
        environment,
        dynamics,
        states,
        solver,
        backend=backend,
        resultsformat=ResultsFormat(
            N=2,
            satellite_position=True,
            satellite_velocity=True,
            satellite_attitude=True,
        ),
    )
    print(
        f"[{backend}] Propagated {len(names)} ICEYE satellites from JD {common_jd:.5f} "
        f"for {tf_s:.0f} s (dt={dt_s} s, RK4 + J2, fixed attitude)"
    )
    if show:
        viewer(result, ephem=environment.ephemeris, model="mms")
    return names, result


if __name__ == "__main__":
    simulate_iceye()
