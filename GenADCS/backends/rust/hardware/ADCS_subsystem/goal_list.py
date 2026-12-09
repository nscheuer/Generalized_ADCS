"""Goal schedule that compiles to the Rust backend's ADCS state machine."""

from GenADCS.backends.shared.goal_list import GoalList as _SharedGoalList
from GenADCS.backends.rust.helpers.math.time import tt_jd_to_utc_jd

from . import ADCSMode, ADCSStateMachine
from .goals import NoGoal

__all__ = ["GoalList"]


class GoalList(_SharedGoalList):
    """Absolute-time goal schedule built on Rust ``ADCSStateMachine``.

    See :class:`GenADCS.backends.shared.goal_list.GoalList` for the time keys
    and switching rules.
    """

    _ADCSMode = ADCSMode
    _ADCSStateMachine = ADCSStateMachine
    _NoGoal = NoGoal
    _tt_jd_to_utc_jd = staticmethod(tt_jd_to_utc_jd)
