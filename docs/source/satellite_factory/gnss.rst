GNSS
====

The 0.2.2 GPS receiver preset builds a 3.0 ``GNSS`` sensor (position and
velocity with a 6x6 noise covariance).

Tier Legend
-----------

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Tier
     - Meaning
   * - ⚪
     - Representative or generic GNSS layout/defaults.
   * - 🔵
     - Hardware identity and measurement layout are traceable; error defaults may be representative or assumed.
   * - 🟣
     - Blue-tier information plus source-backed measurement noise or accuracy defaults.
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
     - Pumpkin Space GPSRM 1
     - ``create_pumpkinspace_GPSRM1``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.gnss.create_pumpkinspace_GPSRM1>`
     - `Pumpkin Space <https://www.pumpkinspace.com/store/p58/GNSS_Receiver_Module_%28GPSRM_1%29_Kit.html>`__
     - -
     - Position/velocity representative bias/noise.

API
---

.. automodule:: GenADCS.backends.python.satellite_factory.sensors.gnss
   :members:
