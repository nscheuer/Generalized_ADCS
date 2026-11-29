class StateMachine:
    r"""Base spacecraft mode state machine.

    :param initial_mode: Initial operational mode name.
    :type initial_mode: str
    """

    def __init__(self, initial_mode: str = "idle") -> None:
        self.mode = initial_mode

    def update(self, state: object, time: float) -> None:
        r"""Advance the state machine for the current simulation state and time.

        :param state: Current spacecraft state.
        :type state: object
        :param time: Current simulation time in seconds.
        :type time: float
        """
        raise NotImplementedError
