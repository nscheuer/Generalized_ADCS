"""NRLMSISE-00 storm-time mode: the seven-value Ap history changes the density.

Expected densities are pymsis 0.13 values (the NRLMSISE-00 Fortran,
``version=0``, ``geomagnetic_activity=-1``) and the positions are astropy
GCRS coordinates of the geodetic points, both printed by
``generate_ap_history_literals.py``. No value comes from a GenADCS backend.
"""

from importlib import import_module
from types import ModuleType

import numpy as np
import pytest

F107, F107A, AP = 150.0, 150.0, 4.0
# UTC JD, day of year, seconds, lat [deg], lon [deg], altitude [km], Ap
# history, GCRS position [m], pymsis density with the history [kg/m^3] and
# with daily Ap = 4 only.
PYMSIS_AP_HISTORY = (
    (2460441.625, 132, 10800.0, -30.0, 150.0, 400.0, (271.0, 400.0, 300.0, 207.0, 111.0, 94.0, 12.0),
     (2559633.0919012995, 5283741.145451556, -3376608.813494586), 1.1284743972606037e-11, 5.505197860078415e-12),
    (2460442.2708333335, 132, 66600.0, 60.0, -100.0, 300.0, (271.0, 236.0, 179.0, 300.0, 400.0, 180.0, 40.0),
     (2286869.526026495, 2456857.3345273365, 5754830.091675646), 6.119824091932458e-11, 3.0110934579052895e-11),
    (2460373.75, 64, 21600.0, 10.0, -60.0, 550.0, (9.0, 4.0, 7.0, 15.0, 27.0, 48.0, 80.0),
     (-6666970.745591898, -1440198.6172737388, 1211422.584314069), 2.5182454862701653e-13, 1.9576563135316472e-13),
    (2460528.4583333335, 218, 82800.0, 51.6, 200.0, 400.0, (30.0, 2.0, 5.0, 12.0, 39.0, 67.0, 22.0),
     (-3203052.145076938, 2730435.6344002266, 5296318.858603175), 4.681952308488446e-12, 4.2600875084508605e-12),
    (2460523.0, 213, 43200.0, -51.6, 20.0, 200.0, (100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0),
     (-3532157.9508696278, 2090820.376152999, -5123684.317842673), 3.250863467307852e-10, 2.6397481422968383e-10),
)
# The backends locate the point with their own Earth-orientation models, so
# the inertial comparison is looser than the geodetic one in the backend
# tests (about 1e-5). The history moves every case by 9 % or more.
INERTIAL_TOLERANCE = 5e-3


def _standalone(atmosphere_api: ModuleType) -> ModuleType:
    """The module of the standalone functions, which every backend has."""
    return import_module(f"{atmosphere_api.__name__}.NRMLSISE00.nrlmsise00")


@pytest.mark.parametrize("case", PYMSIS_AP_HISTORY, ids=lambda case: f"jd{case[0]}")
def test_ap_history_density_matches_pymsis(atmosphere_api: ModuleType, case: tuple) -> None:
    jd, _, _, _, _, _, history, position, storm, quiet = case
    assert abs(storm / quiet - 1.0) > 10.0 * INERTIAL_TOLERANCE
    model = atmosphere_api.NRLMSISE00()
    position = np.array(position)
    with_history = model.density(position, jd, F107, F107A, AP, True, np.array(history))
    assert with_history == pytest.approx(storm, rel=INERTIAL_TOLERANCE, abs=0.0)
    # A negative first entry means "no history": daily Ap is used.
    daily = model.density(position, jd, F107, F107A, AP, True)
    assert daily == pytest.approx(quiet, rel=INERTIAL_TOLERANCE, abs=0.0)
    no_history = model.density(position, jd, F107, F107A, AP, True, np.full(7, -1.0))
    assert no_history == daily


def test_ap_history_keyword_reaches_the_model(atmosphere_api: ModuleType) -> None:
    jd, _, _, _, _, _, history, position, storm, _ = PYMSIS_AP_HISTORY[0]
    model = atmosphere_api.NRLMSISE00(f107=F107, f107a=F107A, ap=AP)
    value = model.density(np.array(position), jd, ap_array=list(history))
    assert value == pytest.approx(storm, rel=INERTIAL_TOLERANCE, abs=0.0)


# The geodetic entry needs no frame conversion. The NRL Fortran is single
# precision; the backends agree with it to about 2e-6.
GEODETIC_TOLERANCE = 1e-5
# (day of year, seconds, altitude [km], lat [deg], lon [deg]), Ap history,
# pymsis density with the history and with daily Ap = 4 only [kg/m^3].
GEODETIC_CASES: tuple[
    tuple[tuple[int, float, float, float, float], np.ndarray, float, float], ...
] = tuple(
    (
        (int(c[1]), float(c[2]), float(c[5]), float(c[3]), float(c[4])),
        np.array(c[6]),
        float(c[8]),
        float(c[9]),
    )
    for c in PYMSIS_AP_HISTORY
)


@pytest.mark.parametrize("index", range(len(GEODETIC_CASES)))
def test_geodetic_ap_history_matches_pymsis(atmosphere_api: ModuleType, index: int) -> None:
    point, history, storm, quiet = GEODETIC_CASES[index]
    density = _standalone(atmosphere_api).nrlmsise00_density_geodetic
    with_history = density(*point, F107, F107A, AP, True, history)
    np.testing.assert_allclose(with_history, storm, rtol=GEODETIC_TOLERANCE, atol=0.0)
    daily = density(*point, F107, F107A, AP, True)
    np.testing.assert_allclose(daily, quiet, rtol=GEODETIC_TOLERANCE, atol=0.0)
    assert density(*point, ap_array=np.full(7, -1.0)) == daily
    assert density(*point, ap_array=None) == daily
    static = atmosphere_api.NRLMSISE00.density_geodetic(*point, ap_array=history)
    assert static == with_history


def test_geodetic_ap_history_is_the_same_on_every_backend(atmosphere_api: ModuleType) -> None:
    from GenADCS.backends.python.environment.atmosphere.NRMLSISE00.nrlmsise00 import (
        nrlmsise00_density_geodetic,
    )

    density = _standalone(atmosphere_api).nrlmsise00_density_geodetic
    names = ("day_of_year_utc", "seconds_utc", "altitude_km", "latitude_deg", "longitude_deg")
    for point, history, _, _ in GEODETIC_CASES:
        # Every argument by keyword: the names are the same on all backends.
        arguments = dict(zip(names, point))
        for ap_array in (None, history):
            value = density(
                **arguments,
                f107=F107,
                f107a=F107A,
                ap=AP,
                effective_density=True,
                ap_array=ap_array,
            )
            expected = nrlmsise00_density_geodetic(
                point[0],
                point[1],
                point[2],
                point[3],
                point[4],
                f107=F107,
                f107a=F107A,
                ap=AP,
                effective_density=True,
                ap_array=ap_array,
            )
            np.testing.assert_allclose(value, expected, rtol=1e-9, atol=0.0)


NONFINITE_HISTORIES = {
    # A NaN first entry must not fall back to daily Ap and drop the history.
    "leading_nan": np.array([np.nan, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]),
    "later_inf": np.array([4.0, 3.0, 3.0, 3.0, np.inf, 3.0, 3.0]),
}


@pytest.mark.parametrize("name", NONFINITE_HISTORIES)
def test_nonfinite_ap_history_is_rejected(atmosphere_api: ModuleType, name: str) -> None:
    history = NONFINITE_HISTORIES[name]
    point, _, _, _ = GEODETIC_CASES[0]
    jd, position = PYMSIS_AP_HISTORY[0][0], np.array(PYMSIS_AP_HISTORY[0][7])
    with pytest.raises(ValueError, match="ap_array must contain finite values"):
        _standalone(atmosphere_api).nrlmsise00_density_geodetic(*point, ap_array=history)
    with pytest.raises(ValueError, match="ap_array must contain finite values"):
        atmosphere_api.NRLMSISE00.density_geodetic(*point, ap_array=history)
    with pytest.raises(ValueError, match="ap_array must contain finite values"):
        atmosphere_api.NRLMSISE00().density(position, jd, F107, F107A, AP, True, history)
