Filter Justification
====================

Can you determine the satellite's orientation from these raw measurements?
A 3U CubeSat carries six coarse Sun sensors, one on each face, looking along
the positive and negative body axes. A three-axis gyroscope and a three-axis
magnetometer measure along each body axis. Each trace shows one raw
measurement, sampled every 10 s for 10 minutes. The readings include sensor
noise, and the gyro also has a fixed bias. Try to work out which way the
satellite is pointing, and how it moves, using only these measurements.

.. image:: ../_static/learning_adcs/attitude_estimation/why_filter.png
   :alt: A grid of twelve time series: six Sun sensor readings between 0 and 1, three gyro rates of about plus or minus 0.015 rad/s, and three magnetometer components of about plus or minus 40 microtesla.
   :width: 100%

At any moment, at most three of the Sun sensors see the Sun. Faces turned
away from the Sun read noise clipped at zero (0 or a small positive value)
on Python and Rust, and ``NaN`` on C. The gyro gives the rate, but not the orientation it started
from, and its bias makes any integrated angle drift. The magnetometer gives
the field direction in the body frame, which by itself leaves the rotation
about that direction unknown. Does every possible orientation produce a
different set of readings?

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_estimation/why_filter.py

      # save the figure
      python GenADCS/examples/learning_adcs/attitude_estimation/why_filter.py --save out

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

The spacecraft has no estimator yet. Its sensors are added to an
``ADCSSubsystem`` with ``N=10``, so with a 1 s integration step they are sampled
every 10 s:

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_estimation/why_filter.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_estimation/why_filter.py
   :start-at: identity = np.array
   :end-before: run = result.satellites

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Record the raw readings with
     ``ResultsFormat(coarse_sun_sensor_reading=True, gyroscope_reading=True, magnetometer_reading=True)``.
     Each sensor type has a matching ``..._clean`` flag for the noise-free value.
   - A coarse Sun sensor's ``sensitivity`` is its nominal output at normal
     incidence: the reading follows
     :math:`\text{sensitivity} \cdot \max(0, \hat{\mathbf n} \cdot \hat{\mathbf s})`
     with the unit Sun vector :math:`\hat{\mathbf s}`, so a sensitivity of 1.0
     gives a full reading of 1. See :doc:`sun_sensors`.
   - Faces turned away from the Sun read noise clipped at zero (0 or a small
     positive value) on Python and Rust, and ``NaN`` on C. The scripts in
     this unit treat both the same way.
   - All sensor classes are listed in the
     :doc:`sensors API reference <../backends/hardware/sensors>`.
