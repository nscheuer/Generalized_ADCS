Fine Sun Sensor
===============

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_sensors/fine_sun_sensor.gif" alt="A 3U CubeSat with a fine Sun sensor, whose field of view is shown as it turns in orbit." style="width:80%;">

A fine Sun sensor reports two angles between its boresight and the Sun. With
both angles, one sensor gives the Sun direction in its own frame while the Sun
is inside its field of view. Unlike a coarse Sun sensor, it does not infer an
angle from light intensity. Outside its field of view, or when Earth blocks
the Sun, there is no measurement.

Added in GenADCS 0.3.0, ``FineSunSensor`` (:doc:`../backends/hardware/sensors`) reports the
:math:`\alpha` and :math:`\beta` angles in radians. ``fov_half_angles`` sets
the half-angle limits in those two axes; ``noise`` is their 2 × 2 covariance
in rad², and ``bias`` is a two-component offset. The example uses 0.02°
per-axis white noise and a ±20° field of view.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_sensors/fine_sun_sensors.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_sensors/fine_sun_sensors.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

The 3U CubeSat starts with its sensor pointed at the Sun and turns across the
field of view. The figure compares the clean angles with the noisy readings;
gray shading marks eclipse, when the sensor has no measurement even if its
boresight would otherwise be aligned.

.. image:: ../_static/learning_adcs/attitude_sensors/fine_sun_sensor.png
   :alt: Fine Sun sensor alpha and beta angles track the Sun while it is inside the field of view, with gaps outside the field of view and during eclipse.
   :width: 100%

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Record angles with ``ResultsFormat(fine_sun_sensor_clean=True,
     fine_sun_sensor_reading=True)``. Samples outside the field of view or in
     eclipse are ``NaN``.
   - A fine sensor gives a full Sun direction from one unit, but it must keep
     the Sun in its field of view. Coarse sensors cover a wider range using
     several photodiodes on different faces.
