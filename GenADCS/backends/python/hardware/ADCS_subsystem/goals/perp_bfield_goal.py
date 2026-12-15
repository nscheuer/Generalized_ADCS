"""Point perpendicular to the local geomagnetic field."""

from ._bfield_kernels import _perp_bfield
from ._magnetic_field_goal import MagneticFieldGoal


class PerpBFieldGoal(MagneticFieldGoal):
    r"""Point body +Z (or ``boresight``) perpendicular to the local field.

    The pointing direction is

    .. math::

        \hat{\mathbf{z}} = \frac{\hat{\mathbf{B}} \times \hat{\mathbf{v}}}
                                {\|\hat{\mathbf{B}} \times \hat{\mathbf{v}}\|},

    with :math:`\hat{\mathbf{v}}` the inertial velocity direction. When
    :math:`\|\hat{\mathbf{B}} \times \hat{\mathbf{v}}\| < 10^{-6}` it falls
    back to :math:`\hat{\mathbf{B}} \times \mathbf{e}_x`, then to
    :math:`\hat{\mathbf{B}} \times \mathbf{e}_y` (as in 0.2.2). Roll and the
    field model are as for :class:`~GenADCS.backends.python.hardware.ADCS_subsystem.goals.bfield_goal.BFieldGoal`.

    Differs from 0.2.2: ``PerpBField_Goal`` used the inertial orbital rate
    :math:`\mathbf{r}\times\mathbf{v}/\|\mathbf{r}\|^2` as an approximate
    reference rate; this goal returns the turn rate of its pointing direction
    (or, with ``constrain_roll=True``, the exact body rate of its frame).
    """

    kernel = staticmethod(_perp_bfield)


perpbfieldgoal = PerpBFieldGoal
