"""Recorded solar and geomagnetic indices for NRLMSISE-00.

A :class:`SpaceWeather` table holds one row per UTC day with the three inputs
NRLMSISE-00 uses in its daily-Ap mode: the previous day's F10.7, the centred
81-day F10.7 mean and the daily Ap. It is read from a CelesTrak
``SW-All.csv`` file (or any file with the same column names) with the
conventions of pymsis 0.13, which GenADCS 0.2.2 used:

* F10.7 for day ``d`` is ``F10.7_OBS`` of day ``d - 1``. An observed value
  ``<= 0`` or ``> 400`` sfu (a solar radio burst) is replaced by that day's
  ``F10.7_OBS_CENTER81``.
* F10.7A for day ``d`` is ``F10.7_OBS_CENTER81`` of day ``d``.
* Ap for day ``d`` is ``AP_AVG`` of day ``d``.
* Monthly-prediction rows (``PRM``) are skipped and the record ends at the
  first row without Ap. Daily predictions (``PRD``) are kept, as in pymsis.
* A day is flagged in :attr:`SpaceWeather.estimated` when the F10.7 it uses
  (the previous day's) was interpolated (``INT``), predicted (``PRD``) or
  replaced by the 81-day mean, the days pymsis warns about.

The table starts on the second day of the file, the first day that has a
previous-day F10.7, and covers whole UTC days ``[start_jd, end_jd)``. Lookup is
a step function (pymsis ``interpolate=False``). Indices are looked up by the
Numba kernel :func:`space_weather_indices` inside the compiled loops.

Sources: CelesTrak space-weather data format (T. S. Kelso); Kp/Ap from GFZ
Potsdam, J. Matzka et al., Space Weather 19, e2020SW002641 (2021),
doi:10.1029/2020SW002641; F10.7 from the Government of Canada (NRC/NRCan),
K. F. Tapping, Space Weather 11, 394-406 (2013), doi:10.1002/swe.20064.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from numba import njit
from numpy.typing import ArrayLike, NDArray

from GenADCS.backends.python.helpers.math.time import calendar_to_jd

#: Above this F10.7 [sfu] an observation is treated as a solar radio burst.
SOLAR_RADIO_BURST_SFU = 400.0
_COLUMNS = ("DATE", "AP_AVG", "F10.7_OBS", "F10.7_DATA_TYPE", "F10.7_OBS_CENTER81")


@njit(cache=True, nogil=True)
def space_weather_indices(
    epoch_jd: float,
    start_jd: float,
    f107: NDArray[np.float64],
    f107a: NDArray[np.float64],
    ap: NDArray[np.float64],
    pinned: NDArray[np.float64],
    fallback: NDArray[np.float64],
) -> tuple[float, float, float]:
    r"""F10.7, F10.7A and daily Ap for a UTC epoch.

    Each index is ``pinned`` when that entry is finite, else the recorded
    value of the UTC day containing ``epoch_jd``, else ``fallback`` (outside
    the record or with an empty record).

    :param epoch_jd: UTC Julian date.
    :type epoch_jd: float
    :param start_jd: UTC Julian date of 00:00 on the record's first day.
    :type start_jd: float
    :param f107: Previous-day F10.7 per record day [sfu].
    :type f107: NDArray[np.float64]
    :param f107a: Centred 81-day mean F10.7 per record day [sfu].
    :type f107a: NDArray[np.float64]
    :param ap: Daily Ap per record day.
    :type ap: NDArray[np.float64]
    :param pinned: Three pinned values (F10.7, F10.7A, Ap); NaN means unpinned.
    :type pinned: NDArray[np.float64]
    :param fallback: Three values used outside the record.
    :type fallback: NDArray[np.float64]

    :return: ``(f107, f107a, ap)``.
    :rtype: tuple[float, float, float]

    """
    out0 = fallback[0]
    out1 = fallback[1]
    out2 = fallback[2]
    day = math.floor(epoch_jd - start_jd)
    if f107.size > 0 and day >= 0 and day < f107.size:
        i = int(day)
        out0 = f107[i]
        out1 = f107a[i]
        out2 = ap[i]
    if math.isfinite(pinned[0]):
        out0 = pinned[0]
    if math.isfinite(pinned[1]):
        out1 = pinned[1]
    if math.isfinite(pinned[2]):
        out2 = pinned[2]
    return out0, out1, out2


def _parse_date(text: str) -> float:
    """UTC Julian date of 00:00 on an ISO ``YYYY-MM-DD`` date."""
    parts = text.strip().split("-")
    if len(parts) != 3:
        raise ValueError(f"invalid DATE {text!r}; expected YYYY-MM-DD")
    year, month, day = (int(part) for part in parts)
    return float(calendar_to_jd(year, month, day))


class SpaceWeather:
    """Daily F10.7, F10.7A and Ap record used by :class:`~GenADCS.backends.python.environment.atmosphere.NRMLSISE00.nrlmsise00.NRLMSISE00`.

    Build it with :meth:`from_csv`, :meth:`from_arrays` or :meth:`download`.
    Row ``i`` covers the UTC day starting at ``start_jd + i``.
    """

    def __init__(
        self,
        start_jd: float,
        f107: ArrayLike,
        f107a: ArrayLike,
        ap: ArrayLike,
        estimated: ArrayLike | None = None,
    ) -> None:
        r"""Store a daily record of already-aligned indices.

        :param start_jd: UTC Julian date of 00:00 on the first day.
        :type start_jd: float
        :param f107: Previous day's F10.7 for each day [sfu].
        :type f107: ArrayLike
        :param f107a: Centred 81-day mean F10.7 for each day [sfu].
        :type f107a: ArrayLike
        :param ap: Daily Ap for each day.
        :type ap: ArrayLike
        :param estimated: Whether each day's F10.7 was interpolated or
            predicted rather than observed; ``None`` means all observed.
        :type estimated: ArrayLike | None
        :raises ValueError: If the arrays are empty, differ in length or are
            not finite, or ``start_jd`` is not a finite midnight.
        """
        start = float(start_jd)
        if not math.isfinite(start) or abs((start - 0.5) - round(start - 0.5)) > 1e-9:
            raise ValueError("start_jd must be a finite Julian date at 00:00 UTC")
        arrays = [
            np.ascontiguousarray(np.asarray(values, dtype=np.float64).reshape(-1))
            for values in (f107, f107a, ap)
        ]
        if arrays[0].size == 0 or any(a.size != arrays[0].size for a in arrays):
            raise ValueError("f107, f107a and ap must be non-empty and equally long")
        if not all(np.all(np.isfinite(a)) for a in arrays):
            raise ValueError("space-weather indices must be finite")
        if estimated is None:
            flags = np.zeros(arrays[0].size, dtype=bool)
        else:
            flags = np.ascontiguousarray(np.asarray(estimated, dtype=bool).reshape(-1))
            if flags.size != arrays[0].size:
                raise ValueError("estimated must be as long as f107")
        self.start_jd = start
        self.f107, self.f107a, self.ap = arrays
        #: Whether each day's F10.7 was interpolated or predicted (not observed).
        self.estimated = flags

    @classmethod
    def from_arrays(
        cls,
        start_jd: float,
        f107: ArrayLike,
        f107a: ArrayLike,
        ap: ArrayLike,
        estimated: ArrayLike | None = None,
    ) -> SpaceWeather:
        r"""Build a record from aligned daily arrays (same as the constructor).

        :param start_jd: UTC Julian date of 00:00 on the first day.
        :type start_jd: float
        :param f107: Previous day's F10.7 for each day [sfu].
        :type f107: ArrayLike
        :param f107a: Centred 81-day mean F10.7 for each day [sfu].
        :type f107a: ArrayLike
        :param ap: Daily Ap for each day.
        :type ap: ArrayLike
        :param estimated: Whether each day's F10.7 was interpolated or
            predicted; ``None`` means all observed.
        :type estimated: ArrayLike | None
        :return: Space-weather record.
        :rtype: SpaceWeather
        """
        return cls(start_jd, f107, f107a, ap, estimated)

    @classmethod
    def from_csv(cls, path: str | Path) -> SpaceWeather:
        r"""Read a CelesTrak ``SW-All.csv`` style file.

        Columns are found by name, so trimmed files work as long as they keep
        ``DATE``, ``AP_AVG``, ``F10.7_OBS``, ``F10.7_DATA_TYPE`` and
        ``F10.7_OBS_CENTER81``.

        :param path: CSV file path.
        :type path: str | pathlib.Path
        :return: Space-weather record starting on the file's second day.
        :rtype: SpaceWeather
        :raises ValueError: If columns are missing, dates are not consecutive
            or fewer than two complete days are present.
        """
        path = Path(path)
        dates: list[float] = []
        observed: list[float] = []
        centred: list[float] = []
        daily_ap: list[float] = []
        flagged: list[bool] = []
        with path.open(newline="") as stream:
            reader = csv.reader(stream)
            header = [name.strip() for name in next(reader, [])]
            missing = [name for name in _COLUMNS if name not in header]
            if missing:
                raise ValueError(f"{path}: missing columns {', '.join(missing)}")
            col = {name: header.index(name) for name in _COLUMNS}
            for row in reader:
                if not row or not "".join(row).strip():
                    continue
                if len(row) <= max(col.values()):
                    break
                data_type = row[col["F10.7_DATA_TYPE"]].strip()
                if data_type == "PRM":
                    continue
                values = [
                    row[col[name]].strip()
                    for name in ("AP_AVG", "F10.7_OBS", "F10.7_OBS_CENTER81")
                ]
                if any(value == "" for value in values):
                    break
                jd = _parse_date(row[col["DATE"]])
                if dates and abs(jd - dates[-1] - 1.0) > 1e-9:
                    raise ValueError(f"{path}: dates must be consecutive days")
                ap_value, obs, mean = (float(value) for value in values)
                estimated = data_type in ("INT", "PRD")
                if obs <= 0.0 or obs > SOLAR_RADIO_BURST_SFU:
                    obs = mean
                    estimated = True
                dates.append(jd)
                observed.append(obs)
                centred.append(mean)
                daily_ap.append(ap_value)
                flagged.append(estimated)
        if len(dates) < 2:
            raise ValueError(f"{path}: needs at least two complete days")
        # Day d uses day d - 1's F10.7, so its flag moves with it.
        return cls(dates[1], observed[:-1], centred[1:], daily_ap[1:], flagged[:-1])

    @classmethod
    def download(
        cls,
        path: str | Path | None = None,
        *,
        allow_download: bool = False,
        refresh: bool = False,
    ) -> SpaceWeather:
        r"""Load CelesTrak ``SW-All.csv``, downloading it once if needed.

        The file is looked for at ``path`` (or in the GenADCS user cache) and
        downloaded there when missing. The download asks for confirmation in
        a terminal unless ``allow_download`` is true, and raises
        ``FileNotFoundError`` without a terminal. A cached file is kept until
        ``refresh`` is true, which downloads the current record over it.

        :param path: Optional file location.
        :type path: str | pathlib.Path | None
        :param allow_download: Download without asking.
        :type allow_download: bool
        :param refresh: Replace an existing file with a fresh download.
        :type refresh: bool
        :return: Space-weather record.
        :rtype: SpaceWeather
        """
        from GenADCS.backends.shared.space_weather import space_weather_file

        return cls.from_csv(
            space_weather_file(path, allow_download=allow_download, refresh=refresh)
        )

    @property
    def end_jd(self) -> float:
        """UTC Julian date just after the record's last day."""
        return self.start_jd + float(self.f107.size)

    def covers(self, epoch_jd: float) -> bool:
        r"""Whether the record holds the UTC day containing ``epoch_jd``.

        :param epoch_jd: UTC Julian date.
        :type epoch_jd: float
        :return: True inside ``[start_jd, end_jd)``.
        :rtype: bool
        """
        return self.start_jd <= float(epoch_jd) < self.end_jd

    def indices(self, epoch_jd: float) -> tuple[float, float, float]:
        r"""Recorded F10.7, F10.7A and daily Ap for a UTC epoch.

        :param epoch_jd: UTC Julian date.
        :type epoch_jd: float
        :return: ``(f107, f107a, ap)``.
        :rtype: tuple[float, float, float]
        :raises ValueError: If the epoch is outside the record.
        """
        if not self.covers(epoch_jd):
            raise ValueError(
                f"epoch {float(epoch_jd)} is outside the space-weather record "
                f"[{self.start_jd}, {self.end_jd})"
            )
        nan = np.full(3, np.nan)
        return space_weather_indices(
            float(epoch_jd), self.start_jd, self.f107, self.f107a, self.ap, nan, nan
        )

    def __repr__(self) -> str:
        return f"SpaceWeather(start_jd={self.start_jd}, days={self.f107.size})"
