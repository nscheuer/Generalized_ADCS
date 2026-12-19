Coarse Sun Sensor
=================

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_sensors/coarse_sun_sensor.gif" alt="A 3U CubeSat turning slowly in orbit with the Sun beside it, then passing into Earth&#x27;s shadow, in the GenADCS 3-D viewer." style="width:80%;">

A coarse Sun sensor is a photodiode. Inside its field of view, the direct
sunlight contribution is proportional to the cosine of the angle
:math:`\theta` between its normal and the Sun. Outside the field of view
that contribution is zero. For the 90° half-angle in this example, with
no reflected light, the reading is

.. math::

   y = \min\bigl(\max(k \max(0, \cos\theta) + b + \eta,\ 0),\ y_\text{sat}\bigr) .

One sensor gives one number, so it only says how far the Sun is from its
normal, not in which direction. Spacecraft carry several, on different faces,
and combine them into a Sun direction. The GenADCS ``CoarseSunSensor``
(:doc:`../backends/hardware/sensors`) models one photodiode: ``normal`` is its
look direction, ``sensitivity`` is :math:`k`, ``saturation_value`` is
:math:`y_\text{sat}`, ``noise_variance`` the variance of :math:`\eta` and
``bias`` is :math:`b` (a scalar, like the reading). ``fov_half_angle`` is the
angle from the normal beyond which the baffle blocks direct sunlight.
All three backends still apply bias, noise and clipping to the shaded
sensor. In eclipse the simulator reports no reading (``NaN``). A physical
photodiode reads about zero in shadow, and flight software must detect
eclipse itself. The simulator uses full illumination in penumbra until
the Sun is completely hidden.

Real coarse Sun sensors also see sunlight reflected by Earth (albedo), which
can bias the readings of Earth-facing sensors by tens of percent (Bhanderi
and Bak [1]_). Set ``albedo`` to include this effect. GenADCS checks whether
the direction to Earth's centre falls inside the same cone, independently
of the Sun direction. This example leaves ``albedo`` at its default of zero.

The example starts a 3U CubeSat on the day side of a 500 km orbit, with one
sensor on body +z pointed straight at the Sun, and turns the spacecraft about
body :math:`x` once every 40 minutes. The orbit passes through Earth's
shadow.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_sensors/sun_sensors.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_sensors/sun_sensors.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_sensors/sun_sensors.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_sensors/sun_sensors.py
   :start-at: # Sensitivity is the nominal output at normal incidence
   :end-before: satellite = Satellite(

Reading and Sun angle
---------------------

The upper plot shows the sensor reading and the clean (noise-free) value; the
lower plot shows the angle between the sensor normal and the Sun, from the
true attitude. Shaded periods are eclipse.

.. image:: ../_static/learning_adcs/attitude_sensors/coarse_sun_sensor.png
   :alt: Top, the sensor reading falls from 1 to 0 as a cosine over the first 10 minutes, stays at 0 while the Sun is behind the sensor, is missing during eclipse from 30 to 65 minutes, then rises to 1 at 80 minutes and falls to 0 again. Bottom, the angle to the Sun sweeps between 0 and 180 degrees every 20 minutes.
   :width: 100%

- In sunlight the clean reading matches :math:`\max(0, \cos\theta)` to
  machine precision; the reading scatters around it with a standard
  deviation of 0.0098 (the sensor's :math:`\sigma` is 0.01).
- When :math:`\theta > 90°` the Sun is behind the sensor and the clean
  reading is 0. The sensor cannot tell 100° from 170°. The noisy reading is
  noise clipped at 0, so its mean is about :math:`\sigma/\sqrt{2\pi}
  \approx 0.4\sigma`, not 0 (0.0043 in this run): an estimator should not
  treat it as zero-mean Gaussian noise.
- Eclipse lasts from 30 to 65 minutes (36 minutes). At 40 minutes the sensor
  points straight at the Sun, but Earth is in the way, and the sensor has no
  reading at all. A spacecraft that relies on Sun sensors must ride through
  eclipse on other sensors or on gyro propagation.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Record the sensor with ``ResultsFormat(coarse_sun_sensor_clean=True,
     coarse_sun_sensor_reading=True)`` and the eclipse state with
     ``eclipse_state=True`` (the sunlit fraction: 1 in full sunlight, 0 in
     shadow). In eclipse the
     readings are ``NaN``. ``CoarseSunSensorPlot()`` plots the reading.
   - Sun sensors need an ephemeris: ``Environment(ephemeris=DE421())``.
   - Try reducing ``fov_half_angle`` to 30°. At 60° incidence the direct
     signal drops from 0.5 to zero even though the Sun is still in front
     of the sensor.
   - ``FineSunSensor`` measures two angles to the Sun inside its field of view,
     for a full Sun direction from one sensor.

.. [1] D. D. V. Bhanderi and T. Bak, "Modeling Earth Albedo for Satellites in
   Earth Orbit," *AIAA Guidance, Navigation, and Control Conference and
   Exhibit*, AIAA 2005-6465, 2005.
   `doi:10.2514/6.2005-6465 <https://doi.org/10.2514/6.2005-6465>`__.
