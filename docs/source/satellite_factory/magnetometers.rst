Magnetometers
=============

Tier Legend
-----------

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Tier
     - Meaning
   * - ⚪
     - Representative or simplified magnetometer layout/defaults.
   * - 🔵
     - Hardware identity and measurement layout are traceable; error defaults may be representative or assumed.
   * - 🟣
     - Blue-tier information plus source-backed measurement noise or accuracy defaults.
   * - 🟡
     - Purple-tier information plus source-backed bias, bias-bound, or calibration defaults.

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
   * - 🟣
     - BRITE 3-axis magnetometer
     - ``create_gnb_magnetometer``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.magnetometers.create_gnb_magnetometer>`
     - `USU DigitalCommons <https://digitalcommons.usu.edu/smallsat/2004/All2004/24/>`__
     - BRITE-Austria
     - Preliminary design specs; bias random walk assumed.
   * - 🔵
     - ISIS magnetometer triad
     - ``create_isis_magnetometer``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.magnetometers.create_isis_magnetometer>`
     - 
     - BeaverCube 1, BeaverCube 2
     - 3-axis layout.
   * - 🟡
     - ADIS16405 magnetometers
     - ``create_adis16405_magnetometers``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.magnetometers.create_adis16405_magnetometers>`
     - `Deep Blue <https://deepblue.lib.umich.edu/bitstream/handle/2027.42/102312/jspringm_1.pdf?sequence=1>`__
     - RAX-1, RAX-2
     - RAX bias/noise defaults.
   * - 🟡
     - Bosch BMX055 magnetometers
     - ``create_bmx055_magnetometers``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.magnetometers.create_bmx055_magnetometers>`
     - `mediaTUM <https://mediatum.ub.tum.de/doc/1483411/document.pdf>`__
     - MOVE-II
     - MOVE-II bias/noise defaults.
   * - 🟡
     - Honeywell HMC5883L magnetometers
     - ``create_hmc5883l_magnetometers``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.magnetometers.create_hmc5883l_magnetometers>`
     - `ASCE Library <https://ascelibrary.org/doi/10.1061/%28ASCE%29AS.1943-5525.0000504>`__
     - ESTCube-1
     - ESTCube bias/noise defaults.
   * - 🟣
     - LightSail 2 Honeywell magnetometers
     - ``create_honeywell_lightsail2_magnetometers``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.magnetometers.create_honeywell_lightsail2_magnetometers>`
     - `doi:10.3390/aerospace10070579 <https://www.mdpi.com/2226-4310/10/7/579>`__
     - LightSail 2
     - 2x 3-axis; noise known.
   * - 🟣
     - MicroMag3 magnetometers
     - ``create_micromag3_magnetometers``
     - :func:`API <GenADCS.backends.python.satellite_factory.sensors.magnetometers.create_micromag3_magnetometers>`
     - `Deep Blue <https://deepblue.lib.umich.edu/bitstream/handle/2027.42/102312/jspringm_1.pdf?sequence=1>`__
     - RAX-1, RAX-2
     - RAX noise default.

API
---

.. automodule:: GenADCS.backends.python.satellite_factory.sensors.magnetometers
   :members:
