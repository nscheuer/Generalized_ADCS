Sensor Occlusion
================

.. raw:: html

   <video class="adcs-video" autoplay muted loop playsinline width="80%"
          aria-label="A slowly turning 3U CubeSat with a coarse Sun sensor, seen from beside the Sun direction as it orbits into Earth's shadow, in the GenADCS 3-D viewer.">
     <source src="../_static/learning_adcs/attitude_sensors/coarse_sun_sensor.mp4" type="video/mp4">
   </video>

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

      # save the figure
      python GenADCS/examples/learning_adcs/attitude_estimation/sensor_occlusion.py --save out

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
   :alt: Three panels over 100 minutes with the eclipse from 30 to 65 minutes shaded. Top, attitude error near 2 degrees in sunlight, rising to about 25 degrees in the middle of the eclipse and dropping back to about 2 degrees once the Sun returns; the filter's 1-sigma line rises only to about 6 degrees. Middle, the plus x and minus x Sun sensor readings alternating between 0 and 1 in sunlight and missing in eclipse. Bottom, the sunlit fraction stepping from 1 to 0 and back.
   :width: 100%

In sunlight before the eclipse, the attitude error averages 1.6° and the
filter's 1-sigma uncertainty about 1.9°. In eclipse, the magnetometer still
fixes the field direction, but the rotation about that direction is only
carried forward by integrating the gyro, so errors in rate and bias build up.
The error averages 11.1° in eclipse and peaks at 24.7°. Within ten minutes
after the Sun returns, the error is back to 1.7° on average.

The filter's 1-sigma grows only from 2.1° to 5.7° during the eclipse, much
less than the actual error: in eclipse this filter is overconfident. The
size of the eclipse error depends on the noise; the same lesson on the C
backend, which draws different random numbers, peaks at 10.8°. More process
noise (``acceleration_psd``) makes the filter's uncertainty grow faster when
it has fewer measurements, at the cost of noisier estimates in sunlight.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Record the illumination with ``ResultsFormat(eclipse_state=True)``:
     1 in full sunlight, 0 in Earth's shadow.
   - A missing reading is ``NaN``. Filters skip ``NaN`` measurements, so you
     do not need to switch sensors off in eclipse.
   - The video comes from the :doc:`sun_sensors` lesson, which shows one coarse
     Sun sensor on a turning spacecraft through the same kind of eclipse.
