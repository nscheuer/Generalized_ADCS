"""Regenerate the pymsis reference values used by the Ap-history tests.

Run this once, by hand, in an environment that has ``pymsis`` (0.13 was
used), ``astropy`` (8.0 was used) and NumPy. It never touches GenADCS, so the
values are independent of the code under test:

    python generate_ap_history_literals.py

pymsis runs the NRLMSISE-00 Fortran (``version=0``) with
``geomagnetic_activity=-1``, the storm-time mode that reads the seven-value Ap
history (NRLMSISE-00 switch 9 = -1). The history is, in order: daily Ap, the
3-hour ap now and 3, 6 and 9 hours earlier, the mean of the eight 3-hour ap
from 12 to 33 hours earlier, and the mean from 36 to 57 hours earlier. The
daily ``ap`` passed next to it is 4, so a model that ignores the history
returns the quiet-day density printed in the last column.

astropy turns each geodetic point into a GCRS position for the functions
that take an inertial position. The printed tuples are pasted into the
Python, C++ and Rust tests.
"""

import astropy.units as u
import numpy as np
import pymsis
from astropy.coordinates import GCRS, ITRS, EarthLocation
from astropy.time import Time
from astropy.utils import iers

iers.conf.auto_download = False

F107, F107A, AP = 150.0, 150.0, 4.0
# UTC epoch, geodetic latitude [deg], longitude [deg], altitude [km], Ap history.
CASES = (
    ("2024-05-11T03:00", -30.0, 150.0, 400.0, (271.0, 400.0, 300.0, 207.0, 111.0, 94.0, 12.0)),
    ("2024-05-11T18:30", 60.0, -100.0, 300.0, (271.0, 236.0, 179.0, 300.0, 400.0, 180.0, 40.0)),
    ("2024-03-04T06:00", 10.0, -60.0, 550.0, (9.0, 4.0, 7.0, 15.0, 27.0, 48.0, 80.0)),
    ("2024-08-05T23:00", 51.6, 200.0, 400.0, (30.0, 2.0, 5.0, 12.0, 39.0, 67.0, 22.0)),
    ("2024-07-31T12:00", -51.6, 20.0, 200.0, (100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0)),
)


def main() -> None:
    print("pymsis", pymsis.__version__)
    for stamp, lat, lon, alt, history in CASES:
        date = np.datetime64(stamp)
        time = Time(stamp, scale="utc")
        storm = pymsis.calculate(
            date, lon, lat, alt, F107, F107A, [list(history)], version=0, geomagnetic_activity=-1
        )
        quiet = pymsis.calculate(
            date, lon, lat, alt, F107, F107A, [[AP] * 7], version=0
        )
        rho = float(np.asarray(storm).reshape(-1, 11)[0, 0])
        rho_quiet = float(np.asarray(quiet).reshape(-1, 11)[0, 0])
        site = EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, alt * u.km)
        gcrs = ITRS(site.get_itrs(time).cartesian, obstime=time).transform_to(GCRS(obstime=time))
        position = [float(v) for v in gcrs.cartesian.xyz.to_value(u.m)]
        doy = int(time.yday.split(":")[1])
        seconds = float(round((time.jd - 0.5) % 1.0 * 86400.0))
        print(
            f"({float(time.jd)!r}, {doy}, {seconds!r}, {lat!r}, {lon!r}, {alt!r}, {history!r},\n"
            f" ({position[0]!r}, {position[1]!r}, {position[2]!r}), {rho!r}, {rho_quiet!r}),"
        )


if __name__ == "__main__":
    main()
