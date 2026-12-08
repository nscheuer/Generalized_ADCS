"""Ready-made spacecraft, actuators and sensors with sourced parameters.

The GenADCS 0.2.2 satellite factory, ported to 3.0's configuration objects.
Presets return Python-namespace objects, which every backend consumes through
``simulate(..., backend=...)``. Part presets live in the ``actuators`` and
``sensors`` subpackages.

.. code-block:: python

    from GenADCS import satellite_factory

    preset = satellite_factory.create_beavercube2_cubesat(rng=1)
    result = simulate(preset.satellite, environment, preset.dynamics(), state, solver)
"""

from . import actuators as actuators
from . import sensors as sensors
from .geometry import box_geometry, box_inertia, box_panels
from .preset import SatellitePreset
from .satellites import (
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
    "SatellitePreset",
    "actuators",
    "box_geometry",
    "box_inertia",
    "box_panels",
    "create_beavercube1_cubesat",
    "create_beavercube2_cubesat",
    "create_3_3_beavercube2_cubesat",
    "create_brite_austria",
    "create_estcube1_cubesat",
    "create_lightsail2",
    "create_moveii_cubesat",
    "create_rax1_cubesat",
    "create_rax2_cubesat",
    "sensors",
]
