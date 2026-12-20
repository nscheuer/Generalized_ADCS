from dataclasses import dataclass, field

import numpy as np

from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite
from GenADCS.backends.python.propagation import Propagator
from GenADCS.backends.python.solver import Solver
from GenADCS.backends.python.state import State


@dataclass(slots=True)
class SimulationConfig:
    r"""Stored configuration values of one ADCS simulation.

    ``simulate()`` does not take this class: pass the satellite, environment,
    dynamics, initial state and solver to it separately.

    :param satellite: Spacecraft hardware configuration.
    :type satellite: Satellite
    :param environment: Space environment models.
    :type environment: Environment
    :param state: Initial spacecraft state.
    :type state: State
    :param propagator: Numerical propagator configuration.
    :type propagator: Propagator
    :param solver: Simulation solver configuration.
    :type solver: Solver
    :param backend: Stored label, ``"Python"``, ``"C"`` or ``"Rust"``.
    :type backend: str

    """

    satellite: Satellite
    environment: Environment
    state: State
    propagator: Propagator
    solver: Solver
    backend: str = "Python"
    state_record: np.ndarray = field(init=False, repr=False)
    julian_date: float = field(init=False)

    def __post_init__(self) -> None:
        if self.backend not in ("Python", "C", "Rust"):
            raise ValueError("backend must be Python, C, or Rust")
        self.state_record = self.state.to_record(
            len(self.satellite.adcs.reaction_wheels)
        )
        self.julian_date = self.state.orbit.julian_date
