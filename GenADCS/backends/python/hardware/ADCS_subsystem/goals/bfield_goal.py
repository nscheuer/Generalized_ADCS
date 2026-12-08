"""Point along the local geomagnetic field."""

from ._bfield_kernels import _bfield
from ._magnetic_field_goal import MagneticFieldGoal


class BFieldGoal(MagneticFieldGoal):
    r"""Point body +Z (or ``boresight``) along the local magnetic field.

    The pointing direction is :math:`\hat{\mathbf{B}} = \mathbf{B}/\|\mathbf{B}\|`
    with :math:`\mathbf{B}` the simulation's field model (IGRF14 or CHAOS8) in
    the inertial frame at the spacecraft position. Body +X follows the
    along-track direction projected normal to :math:`\hat{\mathbf{B}}`
    (radial when they are parallel), as for :class:`SunGoal`. The reference
    rate is the exact body rate of this frame, with
    :math:`\dot{\mathbf{B}}` from a 1 s central difference of the field model
    along the two-body arc.

    Differs from 0.2.2: ``BField_Goal`` left roll free and used a zero
    reference rate; 3.0 goals are full quaternions, and a zero rate makes the
    controller lag a target that turns at about twice the orbital rate.
    """

    kernel = staticmethod(_bfield)


bfieldgoal = BFieldGoal
