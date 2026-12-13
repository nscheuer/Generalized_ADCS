import numpy as np
import pytest

from GenADCS.backends.python.environment.atmosphere.NRMLSISE00 import NRLMSISE00
from GenADCS.backends.python.helpers.math.time import calendar_to_jd


def test_nrlmsise00_density_is_realistic_at_low_earth_orbit() -> None:
    model = NRLMSISE00()
    position_m = np.array((6_778_137.0, 0.0, 0.0))
    density = model.density(position_m, calendar_to_jd(2020, 1, 1))

    assert np.isfinite(density)
    assert 1e-13 < density < 1e-9


def test_nrlmsise00_density_changes_with_altitude() -> None:
    model = NRLMSISE00()
    epoch = calendar_to_jd(2020, 1, 1)
    low = model.density(np.array((6_778_137.0, 0.0, 0.0)), epoch)
    high = model.density(np.array((7_000_000.0, 0.0, 0.0)), epoch)

    assert low > high > 0.0


def test_nrlmsise00_rejects_ap_history_with_wrong_length() -> None:
    with pytest.raises(ValueError, match="seven Ap values"):
        NRLMSISE00().density(
            np.array((6_778_137.0, 0.0, 0.0)),
            calendar_to_jd(2020, 1, 1),
            ap_array=np.ones(6),
        )


# pymsis 0.13 (NRLMSISE-00 Fortran, storm-time mode) from
# tests/conformance/environment/atmosphere/generate_ap_history_literals.py:
# day of year, seconds, lat, lon, altitude [km], Ap history, density with the
# history and density with daily Ap = 4 only [kg/m^3].
PYMSIS_AP_HISTORY = (
    (132, 10800.0, -30.0, 150.0, 400.0, (271.0, 400.0, 300.0, 207.0, 111.0, 94.0, 12.0), 1.1284743972606037e-11, 5.505197860078415e-12),
    (132, 66600.0, 60.0, -100.0, 300.0, (271.0, 236.0, 179.0, 300.0, 400.0, 180.0, 40.0), 6.119824091932458e-11, 3.0110934579052895e-11),
    (64, 21600.0, 10.0, -60.0, 550.0, (9.0, 4.0, 7.0, 15.0, 27.0, 48.0, 80.0), 2.5182454862701653e-13, 1.9576563135316472e-13),
    (218, 82800.0, 51.6, 200.0, 400.0, (30.0, 2.0, 5.0, 12.0, 39.0, 67.0, 22.0), 4.681952308488446e-12, 4.2600875084508605e-12),
    (213, 43200.0, -51.6, 20.0, 200.0, (100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0), 3.250863467307852e-10, 2.6397481422968383e-10),
)


def test_ap_history_density_matches_pymsis_storm_time_mode() -> None:
    from GenADCS.backends.python.environment.atmosphere.NRMLSISE00._nrlmsise00_core import (
        msis_gtd7,
    )

    for doy, seconds, lat, lon, altitude, history, storm, quiet in PYMSIS_AP_HISTORY:
        lst = (seconds / 3600.0 + lon / 15.0) % 24.0
        with_history = msis_gtd7(
            doy, seconds, altitude, lat, lon, lst, 150.0, 150.0, 4.0, np.array(history), True
        ).d[5]
        daily = msis_gtd7(
            doy, seconds, altitude, lat, lon, lst, 150.0, 150.0, 4.0, np.full(7, -1.0), True
        ).d[5]
        # The C-derived port differs from pymsis's Fortran by about 2e-6.
        assert with_history == pytest.approx(storm, rel=1e-5, abs=0.0)
        assert daily == pytest.approx(quiet, rel=1e-5, abs=0.0)
