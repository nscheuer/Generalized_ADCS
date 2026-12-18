"""Star catalogues for star-tracker visibility.

Stars are fixed inertial (ICRS/J2000) unit directions,
``s = [cos(dec) cos(ra), cos(dec) sin(ra), sin(dec)]`` (Vallado 2013);
parallax, proper motion and aberration are neglected. Entries are
sorted once by ``(vmag, id)``, so the first visible star is the brightest in
every backend.

Two catalogues ship with GenADCS, as in 0.2.2:

- :meth:`StarCatalogue.default`: 30 bright navigation stars (Hipparcos ids,
  Vmag -1.46 to 2.27).
- :meth:`StarCatalogue.bright_star`: the Yale Bright Star Catalogue, 5th
  revised edition (Hoffleit and Warren 1991; CDS catalogue V/50), read from
  the bundled fixed-width file. 8,404 of its 9,110 records have a position and
  Vmag <= 6.5.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import numpy as np

from GenADCS.backends.shared.earth_constants import EARTH_EQUATORIAL_RADIUS_M

from .kernels import count_visible_stars, visible_star_mask

EARTH_RADIUS_M = EARTH_EQUATORIAL_RADIUS_M

# GenADCS 0.2.2 StarCatalog: (HIP id, name, RA [deg], Dec [deg], Vmag).
DEFAULT_STARS = (
    (32349, "Sirius", 101.287, -16.716, -1.46),
    (30438, "Canopus", 95.988, -52.696, -0.72),
    (71683, "Alpha Centauri", 219.902, -60.834, -0.27),
    (69673, "Arcturus", 213.915, 19.182, -0.05),
    (91262, "Vega", 279.235, 38.784, 0.03),
    (24608, "Capella", 79.172, 45.998, 0.08),
    (24436, "Rigel", 78.634, -8.202, 0.13),
    (37279, "Procyon", 114.826, 5.225, 0.34),
    (27989, "Betelgeuse", 88.793, 7.407, 0.42),
    (7588, "Achernar", 24.429, -57.237, 0.46),
    (68702, "Hadar", 210.956, -60.373, 0.61),
    (97649, "Altair", 297.696, 8.868, 0.76),
    (21421, "Aldebaran", 68.980, 16.509, 0.85),
    (65474, "Spica", 201.298, -11.161, 0.97),
    (80763, "Antares", 247.352, -26.432, 1.09),
    (37826, "Pollux", 116.329, 28.026, 1.14),
    (113368, "Fomalhaut", 344.413, -29.622, 1.16),
    (102098, "Deneb", 310.358, 45.280, 1.25),
    (62434, "Mimosa", 191.930, -59.689, 1.25),
    (60718, "Acrux", 186.650, -63.099, 1.33),
    (25336, "Bellatrix", 81.283, 6.350, 1.64),
    (26311, "Alnilam", 84.053, -1.202, 1.69),
    (26727, "Alnitak", 85.190, -1.943, 1.77),
    (15863, "Mirfak", 51.081, 49.861, 1.79),
    (11767, "Polaris", 37.954, 89.264, 2.02),
    (5447, "Mirach", 17.433, 35.621, 2.05),
    (677, "Alpheratz", 2.097, 29.091, 2.06),
    (27366, "Saiph", 86.939, -9.670, 2.07),
    (3179, "Schedar", 10.127, 56.537, 2.23),
    (746, "Caph", 2.295, 59.150, 2.27),
)


def bright_star_path() -> Path:
    """Path of the bundled CDS V/50 ``catalog`` file."""
    return Path(
        str(
            resources.files("GenADCS.kernels.environment.star_catalogue.bsc5").joinpath(
                "bsc5_catalog.dat"
            )
        )
    )


def ra_dec_directions(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Inertial unit vectors from right ascension and declination [rad]."""
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    return np.column_stack(
        (np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec))
    )


def parse_bright_star_catalogue(path, max_vmag: float | None = 6.5):
    """Read HR number, RA, Dec [rad], Vmag and name from the CDS V/50 file.

    Columns and validity checks follow GenADCS 0.2.2: HR 1-4, RA h/m/s 76-83,
    Dec sign/d/m/s 84-90 and Vmag 103-107 (1-based). Records without a
    position or magnitude (removed entries) are skipped.
    """
    hr, ra, dec, vmag, names = [], [], [], [], []
    with open(path, encoding="ascii") as source:
        for line in source:
            line = line.rstrip("\r\n")
            if len(line) < 107:
                continue
            try:
                hr_id = int(line[0:4])
                ra_hour = int(line[75:77])
                ra_minute = int(line[77:79])
                ra_second = float(line[79:83])
                dec_sign = line[83]
                dec_degree = int(line[84:86])
                dec_minute = int(line[86:88])
                dec_second = int(line[88:90])
                magnitude = float(line[102:107])
            except ValueError:
                continue
            if (
                dec_sign not in "+-"
                or not 0 <= ra_hour < 24
                or not 0 <= ra_minute < 60
                or not 0 <= ra_second < 60
                or not 0 <= dec_degree <= 90
                or not 0 <= dec_minute < 60
                or not 0 <= dec_second < 60
                or not np.isfinite(magnitude)
            ):
                continue
            if max_vmag is not None and magnitude > max_vmag:
                continue
            dec_abs = dec_degree + dec_minute / 60 + dec_second / 3600
            hr.append(hr_id)
            ra.append(np.deg2rad(15.0 * (ra_hour + ra_minute / 60 + ra_second / 3600)))
            dec.append(np.deg2rad(dec_abs if dec_sign == "+" else -dec_abs))
            vmag.append(magnitude)
            names.append(line[4:14].strip() or f"HR {hr_id}")
    return (
        np.asarray(hr, dtype=np.int64),
        np.asarray(ra, dtype=np.float64),
        np.asarray(dec, dtype=np.float64),
        np.asarray(vmag, dtype=np.float64),
        names,
    )


class StarCatalogue:
    """Inertial star directions with visual magnitudes, brightest first.

    :param directions: ``(n, 3)`` inertial directions; each row is normalised.
    :param vmag: ``(n,)`` apparent visual magnitudes.
    :param ids: ``(n,)`` integer identifiers (HIP or HR); default ``0..n-1``.
    :param names: Optional ``n`` star names.
    """

    def __init__(self, directions, vmag, ids=None, names=None) -> None:
        directions = np.array(directions, dtype=np.float64, ndmin=2)
        vmag = np.array(vmag, dtype=np.float64, ndmin=1)
        if directions.size == 0:
            directions = directions.reshape(0, 3)
        n = directions.shape[0]
        if directions.shape != (n, 3) or vmag.shape != (n,):
            raise ValueError("directions must be (n, 3) and vmag (n,)")
        ids = np.arange(n, dtype=np.int64) if ids is None else np.array(ids, dtype=np.int64, ndmin=1)
        if ids.shape != (n,):
            raise ValueError("ids must have one entry per star")
        if names is not None and len(names) != n:
            raise ValueError("names must have one entry per star")
        if not np.all(np.isfinite(directions)) or not np.all(np.isfinite(vmag)):
            raise ValueError("star directions and magnitudes must be finite")
        norms = np.linalg.norm(directions, axis=1)
        if np.any(norms == 0.0):
            raise ValueError("star directions must be nonzero")
        order = np.lexsort((ids, vmag))
        self.directions = np.ascontiguousarray((directions / norms[:, None])[order])
        self.vmag = vmag[order]
        self.ids = ids[order]
        self.names = None if names is None else [names[k] for k in order]
        self.source = None

    @classmethod
    def from_ra_dec(cls, ra, dec, vmag, ids=None, names=None) -> StarCatalogue:
        """Catalogue from right ascension and declination [rad]."""
        return cls(ra_dec_directions(ra, dec), vmag, ids, names)

    @classmethod
    def default(cls) -> StarCatalogue:
        """The 30 bright navigation stars of GenADCS 0.2.2 (HIP ids)."""
        ids, names, ra, dec, vmag = zip(*DEFAULT_STARS)
        catalogue = cls.from_ra_dec(np.deg2rad(ra), np.deg2rad(dec), vmag, ids, list(names))
        catalogue.source = {"kind": "default"}
        return catalogue

    @classmethod
    def bright_star(cls, max_vmag: float | None = 6.5, path=None) -> StarCatalogue:
        """The bundled Yale Bright Star Catalogue (HR ids), stars with Vmag <= ``max_vmag``."""
        hr, ra, dec, vmag, names = parse_bright_star_catalogue(
            bright_star_path() if path is None else path, max_vmag
        )
        if hr.size == 0:
            raise ValueError("no usable Bright Star Catalogue entries")
        catalogue = cls.from_ra_dec(ra, dec, vmag, hr, names)
        if path is None:
            catalogue.source = {"kind": "bright_star", "max_vmag": max_vmag}
        return catalogue

    def __len__(self) -> int:
        return self.directions.shape[0]

    @property
    def ra(self) -> np.ndarray:
        """Right ascension in ``[0, 2 pi)`` [rad]."""
        return np.mod(np.arctan2(self.directions[:, 1], self.directions[:, 0]), 2 * np.pi)

    @property
    def dec(self) -> np.ndarray:
        """Declination [rad]."""
        return np.arcsin(np.clip(self.directions[:, 2], -1.0, 1.0))

    def stars_in_cone(self, direction, radius: float, max_vmag: float | None = None) -> np.ndarray:
        """Indices of stars within ``radius`` [rad] of ``direction``, brightest first."""
        if not 0.0 <= radius <= np.pi:
            raise ValueError("radius must be between 0 and pi")
        axis = _unit(direction, "direction")
        mask = self.directions @ axis >= np.cos(radius) - 1e-14
        if max_vmag is not None:
            mask &= self.vmag <= max_vmag
        return np.flatnonzero(mask)

    def stars_in_region(
        self, ra_min: float, ra_max: float, dec_min: float, dec_max: float,
        max_vmag: float | None = None,
    ) -> np.ndarray:
        """Indices of stars in an RA/Dec box [rad]; RA wraps when ``ra_min > ra_max``."""
        if not all(np.isfinite(v) for v in (ra_min, ra_max, dec_min, dec_max)):
            raise ValueError("sky-region angles must be finite")
        if not -np.pi / 2 <= dec_min <= dec_max <= np.pi / 2:
            raise ValueError("declination bounds must be ordered and within [-pi/2, pi/2]")
        ra, dec = self.ra, self.dec
        lo, hi = ra_min % (2 * np.pi), ra_max % (2 * np.pi)
        if abs(ra_max - ra_min) >= 2 * np.pi:
            ra_mask = np.ones(len(self), dtype=bool)
        elif lo <= hi:
            ra_mask = (ra >= lo) & (ra <= hi)
        else:
            ra_mask = (ra >= lo) | (ra <= hi)
        mask = ra_mask & (dec >= dec_min) & (dec <= dec_max)
        if max_vmag is not None:
            mask &= self.vmag <= max_vmag
        return np.flatnonzero(mask)

    load_sky_swath = stars_in_region

    def visible_stars(
        self, boresight, fov_half_angle: float, position=None, moon=None,
        earth_radius: float = EARTH_RADIUS_M,
    ) -> np.ndarray:
        """Indices of stars in the field of view and not behind the Earth or Moon disc.

        :param boresight: Inertial boresight direction.
        :param fov_half_angle: Field-of-view half angle [rad].
        :param position: Spacecraft position [m]; ``None`` skips Earth occlusion.
        :param moon: Moon position relative to the spacecraft [m]; ``None`` skips Moon occlusion.
        :param earth_radius: Earth radius [m].
        """
        args = self._visibility_args(boresight, fov_half_angle, position, moon, earth_radius)
        return np.flatnonzero(visible_star_mask(self.directions, *args))

    def count_visible_stars(
        self, boresight, fov_half_angle: float, position=None, moon=None,
        earth_radius: float = EARTH_RADIUS_M,
    ) -> int:
        """Number of stars :meth:`visible_stars` would return."""
        args = self._visibility_args(boresight, fov_half_angle, position, moon, earth_radius)
        return int(count_visible_stars(self.directions, *args, 0))

    @staticmethod
    def _visibility_args(boresight, fov_half_angle, position, moon, earth_radius):
        if not np.isfinite(fov_half_angle) or not 0.0 <= fov_half_angle <= np.pi:
            raise ValueError("fov_half_angle must be in [0, pi]")
        if not np.isfinite(earth_radius) or earth_radius <= 0.0:
            raise ValueError("earth_radius must be positive")
        return (
            _unit(boresight, "boresight"),
            float(fov_half_angle),
            np.zeros(3) if position is None else _vector(position, "position"),
            float(earth_radius),
            np.zeros(3) if moon is None else _vector(moon, "moon"),
        )


def _vector(value, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be a finite 3-vector")
    return vector


def _unit(value, name: str) -> np.ndarray:
    vector = _vector(value, name)
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        raise ValueError(f"{name} must be nonzero")
    return vector / norm
