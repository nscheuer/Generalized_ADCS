Satellites
==========

Each preset returns a
:class:`~GenADCS.backends.python.satellite_factory.SatellitePreset`: the
``Satellite``, its disturbance torques (gravity gradient, drag and solar
radiation pressure, plus MOVE-II's residual dipole) and its payload boresight.
Pass ``preset.dynamics()`` as the ``DynamicsConfig``. Presets with random
default sensor biases take ``rng`` (a seed or ``numpy.random.Generator``).
Each preset owns its inertia tensor, so changing one spacecraft's inertia
leaves other spacecraft and future presets unchanged.

``estimated=True`` enables bias estimation for sensors with bias states in
the augmented attitude filters. For BRITE-Austria this adds 12 states, three
each for the gyro and magnetometer and one for each of six Sun sensors.
The star tracker still reports noisy attitude measurements and has no bias
state. On the BeaverCube 2 variants, ``include_biases=False`` disables bias
estimation even with ``estimated=True``.

.. code-block:: python

   from GenADCS import satellite_factory, simulate

   preset = satellite_factory.create_beavercube2_cubesat(rng=1)
   result = simulate(preset.satellite, environment, preset.dynamics(), state, solver, backend="Rust")

A magnetometer or gyroscope here is one three-axis sensor (0.2.2 counted three
single-axis channels).

Box geometry
------------

:func:`~GenADCS.backends.python.satellite_factory.box_geometry` builds the six
faces of a rectangular box centred on the body origin, with 0.2.2's optical
and drag coefficients (``eta_s = 0.5``, ``eta_d = 0.2``, ``eta_a = 0.3``,
``cd = 2.2``). When no inertia is given it uses the uniform solid box,
:math:`J = \frac{m}{12}\operatorname{diag}(b^2 + c^2, a^2 + c^2, a^2 + b^2)`.

.. autofunction:: GenADCS.backends.python.satellite_factory.box_geometry

.. autofunction:: GenADCS.backends.python.satellite_factory.box_inertia

.. autofunction:: GenADCS.backends.python.satellite_factory.box_panels

.. autoclass:: GenADCS.backends.python.satellite_factory.SatellitePreset
   :members:

Presets
-------

Tier Legend
^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Tier
     - Meaning
   * - ⚪
     - Representative or theoretical spacecraft model; one or more major physical properties or hardware details are assumed.
   * - 🔵
     - Mission hardware configuration is traceable, with approximate or partial mass-property data.
   * - 🟣
     - Blue-tier information plus source-backed inertia or center-of-mass data.
   * - 🟡
     - Source-backed hardware configuration, inertia, center of mass, and mission-specific disturbance/configuration data.

.. list-table::
   :class: sortable-factory
   :header-rows: 1
   :widths: 7 13 19 12 12 12 19 15

   * - Tier
     - Model
     - Factory
     - Documentation
     - Source
     - Timeline
     - Goal
     - Configuration
   * - ⚪
     - BeaverCube 1
     - ``create_beavercube1_cubesat``
     - :func:`API <GenADCS.backends.python.satellite_factory.satellites.cubesats.create_beavercube1_cubesat>`
     - 
     - Launched 2022-09-06; mission ended 2023-04-12.
     - Coastal imaging mission using visible and thermal infrared CubeSat data.
     - 3x MTQ, 1x magnetometer, 1x gyroscope, 2x Sun-sensor pair; 3U box GG/drag/SRP.
   * - ⚪
     - BeaverCube 2
     - ``create_beavercube2_cubesat``
     - :func:`API <GenADCS.backends.python.satellite_factory.satellites.cubesats.create_beavercube2_cubesat>`
     - 
     - Slated March 2027.
     - Demonstrate autonomous on-orbit image processing and classification.
     - 3x MTQ, 1x RW, 1x magnetometer, 1x gyroscope, 2x Sun-sensor pair; 3U box GG/drag/SRP.
   * - ⚪
     - BeaverCube 2, 3 MTQ + 3 RW
     - ``create_3_3_beavercube2_cubesat``
     - :func:`API <GenADCS.backends.python.satellite_factory.satellites.cubesats.create_3_3_beavercube2_cubesat>`
     - 
     - Theoretical study.
     - BeaverCube 2 variant for full three-wheel control studies.
     - 3x MTQ, 3x RW, 1x magnetometer, 1x gyroscope, 2x Sun-sensor pair; 3U box GG/drag/SRP.
   * - ⚪
     - BRITE-Austria
     - ``create_brite_austria``
     - :func:`API <GenADCS.backends.python.satellite_factory.satellites.cubesats.create_brite_austria>`
     - `TU Graz <https://www.tugraz.at/en/institute/iks/space-missions/brite-austria-tugsat-1/satellite-and-payload>`__
     - Launched 2013-02-25.
     - High-precision photometry of bright massive stars.
     - 3x RW, 3x MTQ, 1x gyroscope, 1x magnetometer, 6x coarse Sun sensor, 1x star tracker; 20 cm cube GG/drag/SRP.
   * - 🟣
     - LightSail 2
     - ``create_lightsail2``
     - :func:`API <GenADCS.backends.python.satellite_factory.satellites.cubesats.create_lightsail2>`
     - `doi:10.3390/aerospace10070579 <https://www.mdpi.com/2226-4310/10/7/579>`__
     - Launched 2019-06-25; reentered 2022-11-17.
     - Demonstrate controlled solar sailing in Earth orbit using a CubeSat.
     - 1x RW, 3x MTQ, 2x magnetometer, 2x gyroscope, 5x coarse Sun sensor; 3U bus + 32 m2 sail GG/drag/SRP.
   * - 🟣
     - ESTCube-1
     - ``create_estcube1_cubesat``
     - :func:`API <GenADCS.backends.python.satellite_factory.satellites.cubesats.create_estcube1_cubesat>`
     - `ASCE Library <https://ascelibrary.org/doi/10.1061/%28ASCE%29AS.1943-5525.0000504>`__
     - Launched 2013-05-07; mission ended 2015-02-17.
     - Demonstrate electric solar wind sail technology from a student CubeSat.
     - 3x MTQ, 2x magnetometer, 4x gyroscope, 12x coarse Sun sensor; 1U box GG/drag/SRP.
   * - 🟣
     - MOVE-II
     - ``create_moveii_cubesat``
     - :func:`API <GenADCS.backends.python.satellite_factory.satellites.cubesats.create_moveii_cubesat>`
     - `doi:10.3390/aerospace6120130 <https://doi.org/10.3390/aerospace6120130>`__
     - Launched 2018-12-03.
     - Verify a CubeSat bus able to support demanding payloads.
     - 3x MTQ, 6x magnetometer, 6x gyroscope, 5x coarse Sun sensor; 1U box GG/drag/SRP + residual dipole.
   * - 🟣
     - RAX-1
     - ``create_rax1_cubesat``
     - :func:`API <GenADCS.backends.python.satellite_factory.satellites.cubesats.create_rax1_cubesat>`
     - `doi:10.1016/j.actaastro.2012.02.001 <https://doi.org/10.1016/j.actaastro.2012.02.001>`__
     - Launched 2010-11-19; ended after about 60 days.
     - Study small-scale plasma density irregularities in Earth's ionosphere.
     - Passive magnetic stabilization, 2x magnetometer, 1x gyroscope, 9x coarse Sun sensor; 3U box GG/drag/SRP.
   * - 🟣
     - RAX-2
     - ``create_rax2_cubesat``
     - :func:`API <GenADCS.backends.python.satellite_factory.satellites.cubesats.create_rax2_cubesat>`
     - `doi:10.1016/j.actaastro.2014.02.026 <https://doi.org/10.1016/j.actaastro.2014.02.026>`__
     - Launched 2011-10-28; completed mission 2013-04.
     - Continue RAX ionospheric FAI science with improved bus performance.
     - Passive magnetic stabilization, 2x magnetometer, 1x gyroscope, 17x coarse Sun sensor; 3U box GG/drag/SRP.

API
---

.. automodule:: GenADCS.backends.python.satellite_factory.satellites.cubesats
   :members:
