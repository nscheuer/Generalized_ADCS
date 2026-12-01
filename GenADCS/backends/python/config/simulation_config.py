from dataclasses import dataclass, field

import numpy as np

from GenADCS.backends.shared.backend_names import normalize_backend
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.hardware import Satellite
from GenADCS.backends.python.propagation import Propagator
from GenADCS.backends.python.solver import Solver
from GenADCS.backends.python.state import State


@dataclass(slots=True)
class SimulationConfig:
    r"""Top-level configuration container for an ADCS simulation.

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
    :param backend: Execution backend (``"Python"``, ``"C"``, ``"Rust"``, or ``"JAX"``, in any letter case).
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
        if str(self.backend).lower() == "jax":
            self.backend = "JAX"
        else:
            try:
                self.backend = normalize_backend(self.backend)  # any letter case
            except ValueError:
                raise ValueError("backend must be Python, C, Rust, or JAX (any letter case)") from None
        self.state_record = self.state.to_record(
            len(self.satellite.adcs.reaction_wheels)
        )
        self.julian_date = self.state.orbit.julian_date
