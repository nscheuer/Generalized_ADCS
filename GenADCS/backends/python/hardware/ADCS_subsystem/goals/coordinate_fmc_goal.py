"""Forward-motion compensation (FMC) over a geodetic coordinate."""

import math
from typing import Any

import numpy as np

from GenADCS.backends.shared.renamed import accept_alt

from .coordinate_goal import CoordinateGoal, _coordinate_fmc_rate
from .goal import validate_reference_state

__all__ = ["CoordinateFMCGoal", "coordinatefmcgoal"]


@accept_alt
class CoordinateFMCGoal(CoordinateGoal):
    r"""Slow an imaging footprint along the ground track.

    Let :math:`t_c` minimize the chord between the spacecraft's radial
    WGS84 sub-point and the target's surface coordinates during this pass.
    At :math:`t`, the rotation carrying the sub-point from :math:`t_c` to
    :math:`t_c+(t-t_c)/n` also carries the target to the aim point. The
    target altitude is applied along the local ellipsoid normal. A two-body
    Kepler step supplies the orbit at both times.

    Level 1 tracks nadir for an on-track surface target. Large levels
    approach a fixed coordinate stare. Body +Z points at the aim point
    and +X follows velocity projected normal to the line of sight, so the
    footprint moves along body +X. With ``constrain_roll=False`` roll is free
    as in :class:`CoordinateGoal`, and the direction of footprint motion in
    the body frame is not controlled.

    The spacecraft must be above the target's local horizon and at least
    one degree above the aim point's horizon. Outside this window or beyond
    the off-nadir limit, the reference steps back to nadir with its
    corresponding rate.

    :param lat: WGS84 geodetic latitude in degrees.
    :type lat: float
    :param lon: Longitude in degrees.
    :type lon: float
    :param alt_km: Geodetic altitude in kilometres.
    :type alt_km: float
    :param fmc_level: Ground-track time reduction factor :math:`n`, at least 1.
    :type fmc_level: float
    :param max_off_nadir_deg: Angle limit in degrees, strictly between 0 and 90.
    :type max_off_nadir_deg: float
    :param constrain_roll: Fix roll as above (default), or leave it free.
    :type constrain_roll: bool

    """

    kernel = staticmethod(_coordinate_fmc_rate)

    def __init__(
        self,
        lat: float,
        lon: float,
        alt_km: float = 0.0,
        fmc_level: float = 1.0,
        max_off_nadir_deg: float = 45.0,
        constrain_roll: bool = True,
    ) -> None:
        super().__init__(lat, lon, alt_km, constrain_roll=constrain_roll)
        if isinstance(fmc_level, bool) or not isinstance(
            fmc_level, (int, float, np.integer, np.floating)
        ):
            raise ValueError("fmc_level must be a finite number of at least 1")
        level = float(fmc_level)
        if not math.isfinite(level) or level < 1.0:
            raise ValueError("fmc_level must be a finite number of at least 1")
        if isinstance(max_off_nadir_deg, bool) or not isinstance(
            max_off_nadir_deg, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                "max_off_nadir_deg must be greater than 0 and less than 90"
            )
        max_off_nadir = float(max_off_nadir_deg)
        if not 0.0 < max_off_nadir < 90.0:
            raise ValueError(
                "max_off_nadir_deg must be greater than 0 and less than 90"
            )
        self.fmc_level = level
        self.max_off_nadir_deg = max_off_nadir

    def reference(
        self, state: np.ndarray, epoch_jd: float, runtime: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        state = validate_reference_state(state)
        epoch = float(epoch_jd)
        if not math.isfinite(epoch):
            raise ValueError("epoch_jd must be finite")
        return self.kernel(
            state,
            epoch,
            self._geodetic_to_ecef(self.lat_deg, self.lon_deg, 0.0),
            runtime.mu,
            self.fmc_level,
            math.radians(self.max_off_nadir_deg),
            self.alt_km * 1000.0,
            self.constrain_roll,
        )


coordinatefmcgoal = CoordinateFMCGoal
