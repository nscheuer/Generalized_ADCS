Star Trackers
=============

Both 0.2.2 tracker kinds (vector and quaternion output) build a 3.0
``AutonomousStarTracker``: 3x3 small-angle noise in the tracker frame, with
the boresight on sensor +Z, and an exclusion cone set to the 0.2.2 Sun
exclusion angle. The cone blocks the Sun only, as in 0.2.2 (which could also
exclude the Moon). 3.0 also always blocks a boresight that meets the Earth's
disc (``earth_limb_margin`` 0), which 0.2.2 did not model. 3.0 has no star catalogue yet, so the
star-field FOV and minimum star count are accepted, in their 0.2.2 argument
positions, and not modelled.

Tier Legend
-----------

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Tier
     - Meaning
   * - ⚪
     - Representative or generic star-tracker layout/defaults.
   * - 🔵
     - Hardware identity, boresight/layout, field of view, or exclusion geometry is traceable; error defaults may be approximate.
   * - 🟣
     - Blue-tier information plus source-backed or vendor-style attitude-noise defaults.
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
   * - 🔵
     - AeroAstro MST
     - ``create_aeroastro_mst``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.star_trackers.create_aeroastro_mst>`
     - `TU Graz <https://www.tugraz.at/en/institute/iks/space-missions/brite-austria-tugsat-1/satellite-and-payload>`__
     - BRITE-Austria
     - Telescope-aligned; approximate noise floor.
   * - ⚪
     - BCT Nano Star Tracker
     - ``create_bct_nst``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.star_trackers.create_bct_nst>`
     - 
     - -
     - Boresight, exclusion, noise.
   * - ⚪
     - Terma T1 Star Tracker
     - ``create_terma_t1``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.star_trackers.create_terma_t1>`
     - 
     - -
     - Boresight, exclusion, noise.
   * - ⚪
     - Generic star tracker
     - ``create_generic_star_tracker``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.star_trackers.create_generic_star_tracker>`
     - 
     - -
     - Configurable tracker.
   * - ⚪
     - BCT Nano Star Tracker, quaternion output
     - ``create_bct_nst_quaternion``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.star_trackers.create_bct_nst_quaternion>`
     - 
     - -
     - Quaternion output preset.
   * - ⚪
     - Generic quaternion star tracker
     - ``create_generic_star_tracker_quaternion``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.star_trackers.create_generic_star_tracker_quaternion>`
     - 
     - -
     - Configurable quaternion tracker.

API
---

.. automodule:: GenADCS.backends.python.satellite_factory.sensors.star_trackers
   :members:
