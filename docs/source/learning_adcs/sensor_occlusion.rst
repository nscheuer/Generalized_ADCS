Sensor Occlusion
================

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_estimation/sensor_occlusion.gif" alt="A slowly turning 3U CubeSat with six coarse Sun sensors, seen from beside the Sun direction as it orbits into Earth&#x27;s shadow and goes dark, in the GenADCS 3-D viewer." style="width:80%;">

Sun sensors lose their view of the Sun when the satellite enters Earth's
shadow. The same noisy Sun, gyro, and magnetic sensors and the same
bias-estimating MEKF from the earlier pages are used here over a full orbit.
The orbit plane contains the Sun direction, so the satellite is in eclipse
from 30 to 65 minutes. During that time none of the six Sun sensors has a
reading: the simulation reports ``NaN``, and the filter skips them. It
continues to estimate attitude during eclipse using the gyro and the
magnetometer, then receives Sun measurements again after eclipse.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_estimation/sensor_occlusion.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_estimation/sensor_occlusion.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_estimation/sensor_occlusion.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_estimation/sensor_occlusion.py
   :start-at: true_rate = np.array
   :end-before: run = result.satellites

The plots show the attitude angle error with the filter's 1-sigma
uncertainty, two opposing Sun sensor readings, and the sunlit and eclipsed
intervals. A zero Sun sensor reading can also mean that the Sun is behind
that sensor; the illumination plot identifies when the whole satellite is in
eclipse.

.. image:: ../_static/learning_adcs/attitude_estimation/sensor_occlusion.png
   :alt: Three panels over 100 minutes with the eclipse from 30 to 65 minutes shaded. Top, attitude error near 2 degrees in sunlight, rising to about 25 degrees in the middle of the eclipse and falling back to about 2 degrees before the Sun returns; the filter's 1-sigma line rises to about 7 degrees at 53 minutes and then shrinks. Middle, the plus x and minus x Sun sensor readings alternating between 0 and 1 in sunlight and missing in eclipse. Bottom, the sunlit fraction stepping from 1 to 0 and back.
   :width: 100%

In sunlight before the eclipse, the attitude error averages 1.6° and the
filter's 1-sigma uncertainty about 1.9°. In eclipse, at any one instant the
magnetometer fixes the field direction but leaves the rotation about it
unobserved. Between samples that rotation is carried forward by integrating
noisy gyro readings through the constant-rate model, so it drifts as an angle
random walk whose size depends on the gyro noise, the sample interval and the
dynamics model. Over the eclipse, however, the field direction in the
inertial frame turns by up to 55°, so successive magnetometer readings pin
down different axes and the full attitude becomes observable again; this is
the principle behind magnetometer-only attitude filters. The filter's 1-sigma
rises from 2.1° to a peak of 6.9° at about 53 minutes, then shrinks to 5.8°
by the end of the eclipse. In this run the error averages 11.1° in eclipse,
peaks at 24.7° near 48 minutes, and is back to 1.5° before the Sun returns.
At the first Sun update after eclipse the error drops to 1.4°; from then on
it averages 1.8°, close to the 1.6° before the eclipse.

This run (seed 17) is an unlucky one. Over 110 noise seeds, the median
eclipse-average error is 4.7° and the median eclipse peak is 11.2°; only one
seed did worse than seed 17. Across those runs the filter's 1-sigma (the
square root of the trace of its attitude covariance) matches the RMS
attitude error, in eclipse (RMS error divided by RMS 1-sigma: 1.05) as well
as in sunlight (0.99), so the filter's uncertainty is consistent with its
actual error. A single run can still stray to three or four sigma for a while, as this one does.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Record the illumination with ``ResultsFormat(eclipse_state=True)``:
     1 in full sunlight, 0 in Earth's shadow.
   - A missing reading is ``NaN``. Filters skip ``NaN`` measurements, so you
     do not need to switch sensors off in eclipse.
   - The 3-D replay shows the Sun sensor locations and fields of view. They
     switch to inactive while Earth blocks the Sun; the gyroscope and
     magnetometer remain available.
