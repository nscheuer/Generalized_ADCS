import math
from dataclasses import dataclass

from GenADCS.backends.python.config.dynamics_config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite
from GenADCS.backends.python.propagation import (
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
)
from GenADCS.backends.python.state import State


@dataclass(slots=True)
class CoupledSolver:
    r"""Wrapper around a coupled orbit-attitude propagator.

    :param propagator: Coupled propagator instance.
    :type propagator: CoupledRK4Propagator | CoupledDOP853Propagator
    :param tf: Final simulation time in seconds.
    :type tf: float
    :param progress: Whether to display progress updates.
    :type progress: bool
    :param progress_chunk_steps: Number of steps between progress updates.
    :type progress_chunk_steps: int

    """
    propagator: CoupledRK4Propagator | CoupledDOP853Propagator
    tf: float
    progress: bool = True
    progress_chunk_steps: int = 500

    def __post_init__(self) -> None:
        self.tf = float(self.tf)
        if not math.isfinite(self.tf) or self.tf < 0.0:
            raise ValueError("tf must be finite and nonnegative seconds")
        if (
            isinstance(self.progress_chunk_steps, bool)
            or not isinstance(self.progress_chunk_steps, int)
            or self.progress_chunk_steps <= 0
        ):
            raise ValueError("progress_chunk_steps must be a positive integer")

    @property
    def dt(self) -> float:
        r"""Return the propagator time step in seconds.

        :return: Time step in seconds.
        :rtype: float

        """
        return self.propagator.dt

    def step(
        self,
        state: State,
        satellite: Satellite,
        environment: Environment,
        dynamics: DynamicsConfig,
    ) -> State:
        r"""Advance the coupled orbit and attitude by one propagator step.

        :param state: Current simulation state.
        :type state: State
        :param satellite: Satellite configuration and hardware properties.
        :type satellite: Satellite
        :param environment: Environment model.
        :type environment: Environment
        :param dynamics: Dynamics configuration.
        :type dynamics: DynamicsConfig
        :return: Updated simulation state after one step.
        :rtype: State

        """
        return self.propagator.step(state, satellite, environment, dynamics)
