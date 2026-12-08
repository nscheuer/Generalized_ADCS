Earth Horizon Sensors
=====================

0.2.2's ``EarthHorizonSensor`` becomes 3.0's two-axis ``FineEarthSensor``.
The 0.2.2 half-cone field of view becomes per-axis half angles
``(fov, fov)``, so the field of view is square rather than round.

Tier Legend
-----------

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Tier
     - Meaning
   * - ⚪
     - Representative or generic Earth-horizon sensor layout/defaults.
   * - 🔵
     - Geometry and measurement layout are specified; error defaults may be representative or assumed.
   * - 🟣
     - Blue-tier information plus source-backed or explicit measurement-noise defaults.
   * - 🟡
     - Purple-tier information plus source-backed bias or calibration defaults.

.. list-table::
   :class: sortable-factory
   :header-rows: 1
   :widths: 8 18 22 14 14 14 10

   * - Tier
     - Model
     - Factory
     - Documentation
     - Source
     - Missions
     - Notes
   * - ⚪
     - Generic Earth horizon sensor
     - ``create_generic_earth_horizon``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.earth_horizon.create_generic_earth_horizon>`
     - 
     - -
     - Configurable FOV + noise.
   * - ⚪
     - IRST Earth horizon sensor
     - ``create_irst_horizon_sensor``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.earth_horizon.create_irst_horizon_sensor>`
     - 
     - -
     - IRST FOV + noise preset.

API
---

.. automodule:: GenADCS.backends.python.satellite_factory.sensors.earth_horizon
   :members:
