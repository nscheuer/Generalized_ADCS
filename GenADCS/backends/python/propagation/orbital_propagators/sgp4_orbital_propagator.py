from GenADCS.backends.python.config import DynamicsConfig
from GenADCS.backends.python.environment import Environment
from GenADCS.backends.python.state import State


class SGP4OrbitalPropagator:
    r"""SGP4/SDP4 orbital propagator from Two-Line Element sets (placeholder).

    :param dt: Integration time step in seconds.
    :type dt: float
    :param tle: Optional two-line element tuple ``(line1, line2)``.
    :type tle: tuple[str, str] | None

    """
    def __init__(self, dt: float, tle: tuple[str, str] | None = None) -> None:
        self.dt = dt
        self.tle = tle

    def step(
        self, state: State, environment: Environment, dynamics: DynamicsConfig
    ) -> State:
        raise NotImplementedError
