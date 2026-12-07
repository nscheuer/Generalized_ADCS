GPS
===

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_sensors/gps.gif" alt="A CubeSat travelling once around Earth in an inclined orbit, seen from far away." style="width:80%;">

A GPS receiver, or more generally a GNSS receiver (GPS, Galileo, GLONASS,
BeiDou), measures the spacecraft's position and velocity from the signals of
navigation satellites. It says nothing about attitude, but attitude
determination still depends on it.

.. note::

   **Why position matters for attitude determination.**

   Knowing where the spacecraft is (from GNSS, or from a TLE propagated with
   SGP4) lets the environment model calculate the local magnetic field, which
   magnetometer readings are compared with to determine attitude. Position also
   sets the nadir and LVLH pointing targets, and predicts eclipse and when
   Earth blocks a sensor's view. The Sun direction barely depends on position
   (from low Earth orbit the parallax is at most about 10 arcsec), but it
   needs accurate time, which a GNSS receiver also provides.

A real receiver outputs Earth-fixed (ECEF, WGS-84/ITRF) position and
velocity plus GNSS time; typical CubeSat receivers reach better than 10 m in
position and about 0.1–0.25 m/s in velocity (1σ). Receivers with several
antennas can also measure attitude from carrier-phase differences.

For simplicity, the GenADCS ``GNSS`` sensor (:doc:`../backends/hardware/sensors`)
measures inertial (GCRF) position (m) and velocity (m/s) directly. Its
``noise`` is a 6 × 6 covariance and its ``bias`` a 6-vector, both in that
order: position, then velocity. GenADCS 0.3.0 provides the measurements only;
it has no orbit estimator to filter them yet. The attitude estimators in
later lessons use the true orbit and a perfect environment model, so position
and model errors are not simulated: the accuracies they reach are noise-only
lower bounds.

The example flies a 3U CubeSat for one orbit at 500 km and 51.6°. Its
receiver samples every 20 s with deliberately large noise, 500 m and 1 m/s
(1σ) per axis, so the error is easy to see.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_sensors/gps.py

      # save the figures and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_sensors/gps.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_sensors/gps.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_sensors/gps.py
   :start-at: position_sigma, velocity_sigma
   :end-before: environment = Environment(

Measurements
------------

.. code-block:: python

   fig, _ = plot(result, GNSSPositionPlot(), GNSSVelocityPlot())

.. image:: ../_static/learning_adcs/attitude_sensors/gps.png
   :alt: GNSS position and velocity components over one orbit. The measured and clean curves lie on top of each other at this scale, swinging between about minus 6900 and plus 6900 km and minus 7.6 and plus 7.6 km/s.
   :width: 100%

On the scale of the orbit, the measured and true curves are indistinguishable.
The error, reading minus truth, shows the noise:

.. image:: ../_static/learning_adcs/attitude_sensors/gps_error.png
   :alt: GNSS position error per axis scattered within about plus or minus 1.5 km, and velocity error within about plus or minus 3 m/s, with no trend over the orbit.
   :width: 100%

The RMS position error is 556, 493 and 511 m on the three axes, and the
mean 3-D error is 827 m; the RMS velocity error is about 1 m/s per axis.
Seen from Earth's center, 827 m at a radius of 6878 km is only 25 arcsec, so
even this poor receiver puts the spacecraft in the right place for computing
the magnetic field and the nadir direction; it changes the Sun direction by
only about 0.001 arcsec. Spaceborne receivers are usually far more accurate
than this one.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Record the receiver with ``ResultsFormat(gnss_clean=True,
     gnss_reading=True)``: six columns, position (m) then velocity (m/s), in
     inertial axes.
   - The true orbit is available directly with ``satellite_position=True``
     and ``satellite_velocity=True``.
