"""Point against the local geomagnetic field."""

from ._bfield_kernels import _anti_bfield
from ._magnetic_field_goal import MagneticFieldGoal


class AntiBFieldGoal(MagneticFieldGoal):
    r"""Point body +Z (or ``boresight``) against the local magnetic field.

    The pointing direction is :math:`-\hat{\mathbf{B}}`. Roll, reference rate
    and the field model are as for :class:`~GenADCS.backends.python.hardware.ADCS_subsystem.goals.bfield_goal.BFieldGoal`.

    Differs from 0.2.2: ``AntiBField_Goal`` used a zero reference rate, for
    the reason given in :class:`~GenADCS.backends.python.hardware.ADCS_subsystem.goals.bfield_goal.BFieldGoal`.
    """

    kernel = staticmethod(_anti_bfield)


antibfieldgoal = AntiBFieldGoal
