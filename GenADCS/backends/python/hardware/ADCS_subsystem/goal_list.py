"""Goal schedule that compiles to the Python backend's ADCS state machine."""

from GenADCS.backends.shared.goal_list import GoalList as _SharedGoalList
from GenADCS.backends.python.helpers.math.time import tt_jd_to_utc_jd

from . import ADCSMode, ADCSStateMachine
from .goals import NoGoal

__all__ = ["GoalList"]


class GoalList(_SharedGoalList):
    """Absolute-time goal schedule built on Python ``ADCSStateMachine``.

    See :class:`GenADCS.backends.shared.goal_list.GoalList` for the time keys
    and switching rules.
    """

    _ADCSMode = ADCSMode
    _ADCSStateMachine = ADCSStateMachine
    _NoGoal = NoGoal
    _tt_jd_to_utc_jd = staticmethod(tt_jd_to_utc_jd)
