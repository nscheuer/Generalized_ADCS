Star Tracker
============

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_sensors/star_tracker.gif" alt="A 3U CubeSat turning end over end in orbit, so its star tracker sweeps past Earth and the Sun, in the GenADCS 3-D viewer." style="width:80%;">

A star tracker compares the directions of stars in its camera image with a
catalog of known star directions, and from that computes the full attitude
of the spacecraft. It is the most accurate common attitude sensor, often a
few arcseconds across the boresight. It is less accurate about the boresight
(roll), because a rotation about the boresight moves the stars in the image
less than a rotation across it.

The GenADCS ``AutonomousStarTracker`` (:doc:`../backends/hardware/sensors`)
returns the attitude quaternion directly. Its ``noise`` is a 3 × 3
covariance of small rotation angles (rad²) in tracker axes, where +z is the
boresight. It has no solution while the Sun or Earth's center is within
``fov_half_angle`` of the boresight: bright bodies blind the camera. Despite
its name, ``fov_half_angle`` is not the optical field of view but a single
exclusion angle used for both the Sun and Earth's center; values above 90°
act as 90°.

The example gives a 3U CubeSat a tracker on body +z with 5 arcsec (1σ) of
noise across the boresight and 40 arcsec about it, and a 40° exclusion angle.
The spacecraft turns about the orbit normal once every 20 minutes, so the
boresight sweeps past the Sun and past Earth.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_sensors/star_trackers.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_sensors/star_trackers.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_sensors/star_trackers.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_sensors/star_trackers.py
   :start-at: arcsec = np.deg2rad
   :end-before: satellite = Satellite(

Accuracy and exclusion
----------------------

The script compares each reported quaternion with the true attitude and
converts the difference to small rotation angles about the tracker axes. The
lower plot shows the angle from the boresight to the Sun and to Earth's
center. Gray periods have no solution.

.. image:: ../_static/learning_adcs/attitude_sensors/star_tracker.png
   :alt: Top, star tracker attitude error points: about x and y within about 15 arcsec, about the boresight up to about 100 arcsec, with gaps. Bottom, the boresight angles to the Sun and to Earth's center sweep between 0 and 180 degrees, and each gap lines up with one of them dropping below the 40-degree exclusion line.
   :width: 100%

- The RMS error is 5.3, 5.3 and 40.3 arcsec about :math:`x`, :math:`y` and
  the boresight :math:`z`, as set by the noise covariance.
- The tracker has a solution in 689 of 1141 samples (60 %). The gaps line up
  exactly with the times the Sun (239 samples) or Earth's center
  (270 samples) is within 40° of the boresight (57 samples have both).
- The Sun still blinds the tracker while the spacecraft is in eclipse: the
  model checks only the direction to the Sun.

A spacecraft with a star tracker therefore also carries gyroscopes. An
estimator propagates the attitude with the gyro through the gaps and uses
the star tracker to remove the gyro drift when a solution returns.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   - Record the tracker with ``ResultsFormat(autonomous_star_tracker_clean=True,
     autonomous_star_tracker_reading=True)``. Rows without a solution are
     ``NaN``. ``StarTrackerPlot()`` plots the four quaternion components.
   - The exclusion test uses the direction to Earth's *center*. Seen from
     500 km, Earth's limb is about 68° from its center, so a
     ``fov_half_angle`` that keeps the limb out of view also imposes an
     exclusion of at least 68° around the Sun. Real trackers have separate
     exclusion angles: about 25–45° for the Sun, about 15–30° beyond the
     Earth limb (the angle from the boresight to Earth's center must exceed
     :math:`\arcsin(R/r)` plus the limb exclusion), and about 10–20° for
     the Moon. GenADCS has no Moon exclusion.
   - Mount the tracker with ``orientation``: a quaternion from body to
     tracker axes. Point it away from the Sun and from nadir.
