Fine Sun Sensor
===============

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_sensors/fine_sun_sensor.gif" alt="A 3U CubeSat with a fine Sun sensor, whose field of view is shown as it turns in orbit." style="width:80%;">

A fine Sun sensor reports the Sun direction as two angles, measured from its
boresight in two perpendicular planes (defined below). With both angles, one sensor gives the Sun direction in its own frame while the Sun
is inside its field of view. It measures where the Sun's image falls behind an
aperture, either from ratios of currents in a quadrant detector or from the
spot position on a detector array, so it does not depend on absolute
intensity the way a cosine detector does. Outside its field of view, or when
Earth blocks the Sun, there is no measurement.

In sensor axes with +z along the boresight, the two angles are the Sun
direction :math:`\mathbf s` projected onto the :math:`x`-:math:`z` and
:math:`y`-:math:`z` planes:

.. math::

   \alpha = \operatorname{atan2}(s_x, s_z), \qquad
   \beta = \operatorname{atan2}(s_y, s_z),

and the Sun unit vector follows back from them:

.. math::

   \mathbf s = \frac{(\tan\alpha,\ \tan\beta,\ 1)}
                     {\sqrt{1 + \tan^2\alpha + \tan^2\beta}} .

Both angles are zero when the Sun is on the boresight. :math:`\alpha` is
positive when the Sun lies toward sensor +x, and :math:`\beta` when it lies
toward sensor +y.

Added in GenADCS 0.3.0, ``FineSunSensor`` (:doc:`../backends/hardware/sensors`) reports
:math:`\alpha` and :math:`\beta` in radians. ``fov_half_angles`` limits
:math:`|\alpha|` and :math:`|\beta|` separately, so the field of view is
rectangular; ``noise`` is the 2 × 2 covariance of the angles in rad², and
``bias`` is a two-component offset. The example uses 0.02° per-axis white
noise and a ±20° field of view.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_sensors/fine_sun_sensors.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_sensors/fine_sun_sensors.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_sensors/fine_sun_sensors.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_sensors/fine_sun_sensors.py
   :start-at: # Two-axis angular noise covariance
   :end-before: size = np.array(

The 3U CubeSat starts with its sensor pointed at the Sun and turns slowly for
75 minutes. The figure compares the clean angles with the noisy readings;
gray shading marks eclipse, when the sensor has no measurement.

.. image:: ../_static/learning_adcs/attitude_sensors/fine_sun_sensor.png
   :alt: Fine Sun sensor alpha falls from 0 to about minus 7 degrees and beta rises from 0 to about 18 degrees over the first 30 minutes, with readings on top of the clean angles. There are no readings during eclipse from 30 to 65 minutes, nor in sunlight from 65 to 75 minutes, when the Sun is outside the field of view.
   :width: 100%

- The sensor has a measurement at 885 of 2251 samples, none of them in
  eclipse (29.5 to 65.1 minutes). The in-field RMS error is 0.0201°, matching
  the 0.02° noise.
- :math:`\beta` approaches the 20° edge just as eclipse begins. By sunrise
  the Sun has left the field of view, so the sensor has no measurement for
  the last 297 samples (65.1 to 75.0 minutes) even in full sunlight.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Record angles with ``ResultsFormat(fine_sun_sensor_clean=True,
     fine_sun_sensor_reading=True)``. Samples outside the field of view or in
     eclipse are ``NaN``.
   - A fine sensor gives a full Sun direction from one unit, but it must keep
     the Sun in its field of view. Coarse sensors cover a wider range using
     several photodiodes on different faces.
