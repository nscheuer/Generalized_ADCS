Satellite Factory
=================

The satellite factory provides ready-made spacecraft, actuators and sensors
with documented, sourced parameters, so a simulation can start from a known
CubeSat or component instead of a hand-built model. It is GenADCS 0.2.2's
``satellite_factory``, ported to 3.0's configuration objects, and is available
as ``GenADCS.satellite_factory``. The presets are plain configuration, so they
run on the Python, C++ and Rust backends alike.

Both ``from GenADCS import satellite_factory`` and 0.2.2-style imports such
as ``from GenADCS.satellite_factory import create_brite_austria`` or
``from GenADCS.satellite_factory.sensors import create_bct_nst`` work. Preset
names and defaults match 0.2.2. Override arguments use 3.0 forms, one per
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
