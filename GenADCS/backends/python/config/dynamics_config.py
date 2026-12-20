from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import cast


@dataclass(slots=True)
class DynamicsConfig:
    r"""Configured force and torque model instances for a simulation.

    ``forces`` and ``torques`` are stored as read-only tuples on every
    backend, so ``config.torques.append(model)`` raises ``AttributeError``
    instead of being silently lost. To change the models, assign a new
    sequence: ``config.torques = [*config.torques, model]``. Any iterable is
    accepted on construction and assignment; ``None`` means no models.

    :param forces: Force model instances, stored as a tuple.
    :type forces: Sequence[object]
    :param torques: Torque model instances, stored as a tuple.
    :type torques: Sequence[object]

    """

    # Annotated as Sequence so lists type-check on construction; the stored
    # value is always a tuple (see __setattr__).
    forces: Sequence[object] = field(default_factory=tuple)
    torques: Sequence[object] = field(default_factory=tuple)

    def __setattr__(self, name: str, value: object) -> None:
        if name in ("forces", "torques"):
            value = () if value is None else tuple(cast(Iterable[object], value))
        object.__setattr__(self, name, value)
