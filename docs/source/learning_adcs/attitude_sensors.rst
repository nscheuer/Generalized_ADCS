Attitude Sensors
================

Controllers in the previous unit used the true attitude. Real spacecraft only know what their sensors report. This unit models imperfect measurements, then looks at what each common ADCS sensor measures and where it falls short.

After this unit you should be able to:

- Model sensor noise as a Gaussian with standard deviation :math:`\sigma`, and bias as a random walk.
- Explain what a gyroscope, magnetometer, coarse and fine Sun sensor, star tracker and GPS each measure, and where each is useful.
- Explain why knowing the spacecraft's position (from GPS) matters for attitude determination, and why the Sun direction needs accurate time rather than position.

.. toctree::
   :maxdepth: 1

   sensor_noise
   sensor_bias
   gyroscopes
   magnetometers
   sun_sensors
   fine_sun_sensors
   star_trackers
   gps
