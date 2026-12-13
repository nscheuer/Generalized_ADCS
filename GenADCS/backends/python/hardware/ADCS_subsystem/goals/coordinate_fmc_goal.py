"""Forward-motion compensation (FMC) over a geodetic coordinate."""

import math
from typing import Any

import numpy as np

from .coordinate_goal import CoordinateGoal, _coordinate_fmc_rate
from .goal import validate_reference_state


class CoordinateFMCGoal(CoordinateGoal):
    """Slow the boresight footprint to ``1 / fmc_level`` of the ground speed.

    Let ``t_c`` be the time of closest approach to the target coordinate. At
    time ``t`` body +Z points at the ground point that the target's
    along-track position had at the slowed time
    ``tau = t_c + (t - t_c) / fmc_level``: the footprint follows the
    satellite's real ground track at ``1 / fmc_level`` of the ground speed and
    crosses the target at ``t_c``. The point is fixed to the rotating Earth.
    If the target lies off the ground track, the footprint runs parallel to
    the track through the target.

    ``fmc_level=1`` is nadir pointing when the target is on the ground track
    (otherwise nadir plus the constant cross-track offset of the target).
    Large levels approach :class:`CoordinateGoal` on the target. Body +X
    follows the velocity projected normal to the line of sight, as in
    :class:`CoordinateGoal`.

    The pass window is the interval in which the target is above the
    satellite's horizon, the line of sight is within ``max_off_nadir_deg`` of
    nadir, and the satellite is at least 1 degree above the horizon as seen
    from the aim point. Outside the window the goal returns nadir pointing
    (body +Z to the Earth's centre, with the matching rate), so the reference
    steps at the window edges.

    The orbit at ``t_c`` and ``tau`` comes from a two-body Kepler step of the
    current position and velocity, so the goal needs no stored pass time.

    Parameters
    ----------
    lat, lon : float
        WGS84 geodetic latitude and longitude of the target in degrees.
    alt : float
        Target altitude above the WGS84 ellipsoid in kilometers.
    fmc_level : float
        Ground-speed reduction factor, finite and at least 1.
    max_off_nadir_deg : float
        Largest off-nadir angle of the line of sight inside the pass window,
        in degrees, greater than 0 and less than 90. Default 45.
    """

    kernel = staticmethod(_coordinate_fmc_rate)

    def __init__(
        self,
        lat: float,
        lon: float,
        alt: float = 0.0,
        fmc_level: float = 1.0,
        max_off_nadir_deg: float = 45.0,
    ) -> None:
        super().__init__(lat, lon, alt)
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
            self.target_ecef_m,
            runtime.mu,
            self.fmc_level,
            math.radians(self.max_off_nadir_deg),
        )


coordinatefmcgoal = CoordinateFMCGoal
