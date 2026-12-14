"""Regenerate the pymsis reference values used by the space-weather tests.

Run this once, by hand, in an environment that has ``pymsis`` (0.13 was used)
and NumPy. It never touches GenADCS, so the values are independent of the code
under test:

    python generate_space_weather_literals.py

pymsis reads the trimmed CelesTrak file under ``tests/fixtures/space_weather``
through ``pymsis.utils.use_space_weather_file``; no network access is needed.
The printed tuples are pasted into the Python, C++ and Rust tests.
"""

from pathlib import Path

import numpy as np
import pymsis
from pymsis import utils

FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "space_weather"

# UTC epoch, geodetic latitude [deg], longitude [deg].
EPOCHS = (
    ("2024-03-04T00:00", 10.0, -60.0),
    ("2024-05-10T12:00", 45.0, 7.0),
    ("2024-05-11T00:00", -30.0, 150.0),
    ("2024-05-11T18:30", 60.0, -100.0),
    ("2024-05-12T06:00", 0.0, 0.0),
    ("2024-07-31T03:00", -51.6, 20.0),
    ("2024-08-05T23:00", 51.6, 200.0),
)
ALTITUDES_KM = (300.0, 400.0, 550.0)


def main() -> None:
    print("pymsis", pymsis.__version__)
    utils.use_space_weather_file(FIXTURES / "SW-2024-03_2024-08.csv")
    for stamp, lat, lon in EPOCHS:
        date = np.datetime64(stamp)
        f107, f107a, ap = utils.get_f107_ap(date)
        values = []
        for alt in ALTITUDES_KM:
            out = pymsis.calculate(date, lon, lat, alt, version=0)
            values.append(float(np.asarray(out).reshape(-1, 11)[0, 0]))
        print(
            f'("{stamp}", {lat!r}, {lon!r}, {float(f107[0])!r}, {float(f107a[0])!r}, '
            f"{float(ap[0, 0])!r}, ({values[0]!r}, {values[1]!r}, {values[2]!r})),"
        )
    utils.use_space_weather_file(FIXTURES / "SW-synthetic.csv")
    for stamp in ("2030-01-02T00:00", "2030-01-03T12:00", "2030-01-04T23:59"):
        f107, f107a, ap = utils.get_f107_ap(np.datetime64(stamp))
        print("synthetic", stamp, float(f107[0]), float(f107a[0]), float(ap[0, 0]))


if __name__ == "__main__":
    main()
