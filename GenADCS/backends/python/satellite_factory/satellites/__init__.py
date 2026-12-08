"""Preset spacecraft (GenADCS 0.2.2 ``satellite_factory.satellites``)."""

from .cubesats import (
    create_3_3_beavercube2_cubesat,
    create_beavercube1_cubesat,
    create_beavercube2_cubesat,
    create_brite_austria,
    create_estcube1_cubesat,
    create_lightsail2,
    create_moveii_cubesat,
    create_rax1_cubesat,
    create_rax2_cubesat,
)

__all__ = [
    "create_beavercube1_cubesat",
    "create_beavercube2_cubesat",
    "create_3_3_beavercube2_cubesat",
    "create_brite_austria",
    "create_estcube1_cubesat",
    "create_lightsail2",
    "create_moveii_cubesat",
    "create_rax1_cubesat",
    "create_rax2_cubesat",
]
