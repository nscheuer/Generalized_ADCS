from dataclasses import dataclass, field

import numpy as np

from GenADCS.backends.python.environment.ephemeris import EphemerisModel

from .attitude_state import AttitudeState
from .internal_state import InternalState
from .orbital_state import OrbitalState


@dataclass(slots=True)
class State:
    r"""Composite spacecraft state combining attitude, orbital, and internal states.

    :param attitude: Spacecraft attitude state.
    :type attitude: AttitudeState
    :param orbit: Spacecraft orbital state.
    :type orbit: OrbitalState
    :param internal: Internal actuator state.
    :type internal: InternalState

    """

    attitude: AttitudeState
    orbit: OrbitalState
    internal: InternalState = field(default_factory=InternalState)

    def to_record(self, wheel_count: int | None = None) -> np.ndarray:
        r"""Serialize the state into a 1-element structured NumPy record array.

        :param wheel_count: Expected number of reaction wheels; inferred if ``None``.
        :type wheel_count: int | None
        :return: Structured NumPy array with fields ``quaternion``, ``rates``, ``position``, ``velocity``, and ``momentum``.
        :rtype: np.ndarray

        """
        momentum = self.internal.wheel_momentum
        count = momentum.size if wheel_count is None else int(wheel_count)
        if count != momentum.size:
            raise ValueError(
                f"expected {count} reaction wheel momenta, got {momentum.size}"
            )
        dtype = np.dtype(
            [
                ("quaternion", np.float64, (4,)),
                ("rates", np.float64, (3,)),
                ("position", np.float64, (3,)),
                ("velocity", np.float64, (3,)),
                ("momentum", np.float64, (count,)),
            ]
        )
        record = np.empty(1, dtype=dtype)
        record["quaternion"][0] = self.attitude.quaternion_array
        record["rates"][0] = self.attitude.rates
        record["position"][0] = self.orbit.position
        record["velocity"][0] = self.orbit.velocity
        record["momentum"][0] = momentum
        return record

    @classmethod
    def from_record(
        cls,
        record: np.ndarray | np.void,
        julian_date: float,
        ephemeris: EphemerisModel | None = None,
    ) -> "State":
        r"""Reconstruct a ``State`` from a structured NumPy record.

        :param record: Structured NumPy record or 1-element array produced by ``to_record``.
        :type record: np.ndarray | np.void
        :param julian_date: Epoch Julian date (UTC).
        :type julian_date: float
        :param ephemeris: Optional ephemeris model for celestial body queries.
        :type ephemeris: EphemerisModel | None
        :return: Reconstructed ``State`` instance.
        :rtype: State

        """
        value = record[0] if isinstance(record, np.ndarray) else record
        attitude = AttitudeState(value["quaternion"].copy(), value["rates"].copy())
        orbit = OrbitalState.from_cartesian(
            value["position"].copy(), value["velocity"].copy(), julian_date, ephemeris
        )
        internal = InternalState(value["momentum"].copy())
        return cls(attitude, orbit, internal)
