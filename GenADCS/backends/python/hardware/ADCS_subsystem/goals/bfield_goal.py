"""Point along the local geomagnetic field."""

from ._bfield_kernels import _bfield
from ._magnetic_field_goal import MagneticFieldGoal


class BFieldGoal(MagneticFieldGoal):
    r"""Point body +Z (or ``boresight``) along the local magnetic field.

    The pointing direction is :math:`\hat{\mathbf{B}} = \mathbf{B}/\|\mathbf{B}\|`
    with :math:`\mathbf{B}` the simulation's field model (IGRF14, CHAOS8 or WMM) in
    the inertial frame at the spacecraft position. Roll follows the orbit
    goals' ``constrain_roll`` flag. With ``constrain_roll=False`` (default)
    the shortest-arc rotation from the current attitude aligns the boresight
    and leaves roll free, as in 0.2.2. With ``constrain_roll=True`` body +X
    follows the along-track direction projected normal to
    :math:`\hat{\mathbf{B}}` (radial when they are parallel), as for
    :class:`SunGoal`. The reference rate is the turn rate of the pointing
    direction (roll free) or the exact body rate of the frame (roll fixed),
    with the exact :math:`\dot{\mathbf{B}}` of the field model along the
    motion: the field gradient times the velocity, the Earth's rotation and
    the secular variation.

    Differs from 0.2.2: ``BField_Goal`` used a zero reference rate; a zero
    rate makes the controller lag a target that turns at about twice the
    orbital rate.
    """

    kernel = staticmethod(_bfield)


bfieldgoal = BFieldGoal
