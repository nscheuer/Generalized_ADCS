from dataclasses import dataclass


@dataclass(slots=True)
class Propagator:
    r"""Container pairing either a coupled propagator or separate attitude and orbital propagators.

    :param attitude: Attitude propagator instance when using uncoupled propagation.
    :type attitude: object | None
    :param orbital: Orbital propagator instance when using uncoupled propagation.
    :type orbital: object | None
    :param coupled: Coupled 6-DOF propagator instance when using coupled propagation.
    :type coupled: object | None

    """
    attitude: object | None = None
    orbital: object | None = None
    coupled: object | None = None

    def __post_init__(self) -> None:
        if (
            self.coupled is None and (self.attitude is None or self.orbital is None)
        ) or (
            self.coupled is not None
            and (self.attitude is not None or self.orbital is not None)
        ):
            raise ValueError(
                "provide a coupled propagator or both attitude and orbital propagators"
            )
