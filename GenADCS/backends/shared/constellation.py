"""Setup shared by the constellation simulation entry points."""

from collections.abc import Sequence


def normalize_native_inputs(
    satellites,
    dynamics,
    states: Sequence,
) -> tuple[list, list, list]:
    """Broadcast single objects for the C++ and Rust adapters.

    The Python adapter recognizes its concrete configuration types instead
    and accepts arbitrary iterables of those types.
    """
    state_list = list(states)
    if not state_list:
        raise ValueError("states must be a nonempty sequence of State instances")

    def broadcast(value, label: str) -> list:
        count = len(state_list)
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            return [value] * count
        members = list(value)
        if len(members) != count:
            raise ValueError(f"expected {count} {label} to match states, got {len(members)}")
        return members

    return broadcast(satellites, "satellites"), broadcast(dynamics, "dynamics configs"), state_list


def constellation_epoch(state_list: Sequence) -> float:
    """Check the common UTC epoch after the backend normalizes its inputs."""
    epoch_jd = float(state_list[0].orbit.julian_date)
    for idx, st in enumerate(state_list):
        if abs(float(st.orbit.julian_date) - epoch_jd) > 1e-12:
            raise ValueError(f"all states must share the same julian_date (sat {idx} differs)")
    return epoch_jd
