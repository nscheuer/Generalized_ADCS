"""Star-tracker presets ported from GenADCS 0.2.2 ``create_star_tracker``.

Both 0.2.2 trackers, the vector ``StarTracker`` and ``StarTrackerQuaternion``,
become 3.0's :class:`AutonomousStarTracker`. Its noise is a 3x3 covariance of
small rotation angles in the tracker frame, whose +Z is the boresight:
``diag(cross**2, cross**2, roll**2)``. 0.2.2 added quaternion-component noise
of standard deviation ``sigma`` to the quaternion tracker; that is a rotation
angle of about ``2 sigma`` per axis, so the quaternion presets use
``diag((2 sigma)**2)``. The tracker is unavailable while the Sun lies within
``sun_exclusion`` of the boresight, as in 0.2.2 (which could also exclude the
Moon), and, in 3.0 only, while the boresight meets the Earth's disc. 3.0 has no star catalogue, so the star-field FOV and
``min_stars`` are accepted for 0.2.2 call compatibility and not modelled.
"""

__all__ = [
    "create_aeroastro_mst",
    "create_bct_nst",
    "create_terma_t1",
    "create_generic_star_tracker",
    "create_bct_nst_quaternion",
    "create_generic_star_tracker_quaternion",
]

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import AutonomousStarTracker

from .._common import (
    ARCSEC2RAD,
    IDENTITY_QUATERNION,
    STAR_TRACKER_SATURATION,
    boresight_mounting,
)


def _tracker(
    boresight: ArrayLike,
    noise: ArrayLike,
    sun_exclusion: float,
) -> AutonomousStarTracker:
    return AutonomousStarTracker(
        np.zeros(3),
        boresight_mounting(boresight),
        IDENTITY_QUATERNION.copy(),
        STAR_TRACKER_SATURATION,
        np.asarray(noise, dtype=float),
        np.zeros(3),
        fov_half_angle=sun_exclusion,
    )


def _anisotropic(cross_arcsec: float, roll_arcsec: float) -> np.ndarray:
    cross, roll = cross_arcsec * ARCSEC2RAD, roll_arcsec * ARCSEC2RAD
    return np.diag([cross**2, cross**2, roll**2])


def create_aeroastro_mst(
    boresight: ArrayLike = np.array([0.0, 0.0, 1.0]),
    bias: None = None,
    noise: ArrayLike | None = None,
    estimate_bias: bool = False,
) -> AutonomousStarTracker:
    r"""Create the AeroAstro Miniature Star Tracker used on BRITE-Austria.

    The default noise uses ``10 arcsec`` cross-boresight and ``50 arcsec``
    roll as conservative noise floors so estimator covariances stay
    non-singular; these are modeling assumptions, not BRITE-Austria
    calibration values. Sun exclusion is 30 deg. ``noise`` overrides the 3x3
    tracker-frame covariance [rad^2]; it takes the place of 0.2.2's
    ``anisotropic_noise``. ``bias`` keeps its 0.2.2 position but must be
    ``None``, because 3.0's :class:`AutonomousStarTracker` applies no bias.
    Its measurement noise is independent of bias estimation. The augmented
    filters have no tracker bias states, so ``estimate_bias`` must be false.
    """
    if bias is not None:
        raise ValueError(
            "create_aeroastro_mst: AutonomousStarTracker applies no bias; pass bias=None"
        )
    if estimate_bias:
        raise ValueError("AutonomousStarTracker has no bias states. Set estimate_bias=False.")
    if noise is None:
        noise = _anisotropic(10.0, 50.0)
    return _tracker(boresight, noise, np.deg2rad(30.0))


def create_bct_nst(boresight: ArrayLike = np.array([0.0, 0.0, 1.0])) -> AutonomousStarTracker:
    """Create a Blue Canyon Nano Star Tracker: 6 arcsec cross, 40 arcsec roll, 45 deg exclusion."""
    return _tracker(boresight, _anisotropic(6.0, 40.0), np.deg2rad(45.0))


def create_terma_t1(boresight: ArrayLike = np.array([0.0, 0.0, 1.0])) -> AutonomousStarTracker:
    """Create a Terma T1 star tracker: 2 arcsec cross, 15 arcsec roll, 30 deg exclusion."""
    return _tracker(boresight, _anisotropic(2.0, 15.0), np.deg2rad(30.0))


def create_generic_star_tracker(
    boresight: ArrayLike = np.array([0.0, 0.0, 1.0]),
    cross_arcsec: float = 10.0,
    roll_arcsec: float = 50.0,
    fov_deg: float = 15.0,
    sun_exclusion_deg: float = 35.0,
) -> AutonomousStarTracker:
    """Create a configurable star tracker from cross-boresight and roll noise [arcsec].

    The arguments keep their 0.2.2 order, so 0.2.2 positional calls keep their
    meaning. ``fov_deg`` (the star-field field of view) is accepted and not
    modelled, because 3.0 has no star catalogue. ``sun_exclusion_deg`` is the
    half-angle of the Sun exclusion cone around the boresight. 3.0 also
    blocks a boresight that meets the Earth's disc.
    """
    del fov_deg  # Not modelled in 3.0; kept for 0.2.2 call compatibility.
    return _tracker(
        boresight, _anisotropic(cross_arcsec, roll_arcsec), np.deg2rad(sun_exclusion_deg)
    )


def create_bct_nst_quaternion(
    boresight: ArrayLike = np.array([0.0, 0.0, 1.0]),
) -> AutonomousStarTracker:
    r"""Create a Blue Canyon Nano Star Tracker in quaternion output mode.

    0.2.2 gave every quaternion component 6 arcsec noise, which is a rotation
    angle of 12 arcsec per axis. Sun exclusion is 45 deg.
    """
    return create_generic_star_tracker_quaternion(boresight, 6.0, sun_exclusion_deg=45.0)


def create_generic_star_tracker_quaternion(
    boresight: ArrayLike = np.array([0.0, 0.0, 1.0]),
    noise_arcsec: float = 10.0,
    fov_deg: float = 20.0,
    sun_exclusion_deg: float = 35.0,
    min_stars: int = 2,
) -> AutonomousStarTracker:
    r"""Create a configurable quaternion-output star tracker.

    The arguments keep their 0.2.2 order, so 0.2.2 positional calls keep their
    meaning.

    :param boresight: Sensor boresight in the body frame.
    :param noise_arcsec: Per-component quaternion noise [arcsec], as in 0.2.2;
        the rotation-angle noise is twice this on every axis.
    :param fov_deg: Star-field field of view [deg]. Accepted and not
        modelled, because 3.0 has no star catalogue.
    :param sun_exclusion_deg: Sun exclusion half-angle [deg].
    :param min_stars: Minimum star count. Accepted and not modelled.
    """
    del fov_deg, min_stars  # Not modelled in 3.0; kept for 0.2.2 call compatibility.
    angle = 2.0 * noise_arcsec * ARCSEC2RAD
    return _tracker(boresight, np.eye(3) * angle**2, np.deg2rad(sun_exclusion_deg))
