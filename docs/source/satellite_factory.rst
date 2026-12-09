Satellite Factory
=================

The satellite factory provides ready-made spacecraft, actuators and sensors
with documented, sourced parameters, so a simulation can start from a known
CubeSat or component instead of a hand-built model. It is GenADCS 0.2.2's
``satellite_factory``, ported to 3.0's configuration objects. It lives in
``GenADCS.backends.python.satellite_factory`` and is exported from the package
root like the rest of the Python API. The presets are plain configuration, so
they run on the Python, C++ and Rust backends alike.

.. code-block:: python

   from GenADCS import satellite_factory

   preset = satellite_factory.create_brite_austria()
   tracker = satellite_factory.sensors.create_bct_nst()

   # or import single presets from the module itself
   from GenADCS.backends.python.satellite_factory.sensors import create_bct_nst

Differs from 0.2.2: the import path is ``from GenADCS import satellite_factory``
or ``GenADCS.backends.python.satellite_factory``, not
``ADCS.satellite_factory``, because 3.0 keeps every Python module under
``GenADCS.backends.python`` and re-exports public names from ``GenADCS``. A
dotted import such as ``from GenADCS.satellite_factory import ...`` does not
work. Preset names and defaults match 0.2.2. Override arguments use 3.0 forms, one per
three-axis sensor (a ``Bias`` or 3-vector, a 3x3 covariance, a scalar
variance for a coarse Sun sensor), instead of 0.2.2's per-channel ``Bias``
and ``Noise`` lists.

Factory source links are listed on each spacecraft and component table next to
the affected preset. These sources document preset data values such as hardware
configuration, inertia, center of mass, sensor errors, actuator authority, and
mission-specific assumptions. Package-level algorithm and model references are
kept separately in :doc:`contributing/citations`.

.. toctree::
   :maxdepth: 1

   satellite_factory/satellites
   satellite_factory/reaction_wheels
   satellite_factory/magnetorquers
   satellite_factory/magnetometers
   satellite_factory/gyroscopes
   satellite_factory/sun_sensors
   satellite_factory/star_trackers
   satellite_factory/gnss
   satellite_factory/earth_horizon_sensors
