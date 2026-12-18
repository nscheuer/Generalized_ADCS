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
boresight. Bright bodies can blind the camera. The Sun blocks a solution
when its angle from the boresight is less than ``fov_half_angle``. This
Sun exclusion half-angle defaults to 30° and can extend beyond 90°.
Set ``star_fov_half_angle`` separately for the catalogue star count.

The tracker also rejects a boresight that intersects or grazes Earth.
At 500 km altitude, the limb is about 68° from Earth's center. The
``earth_limb_margin`` adds clearance beyond the limb and defaults to zero.

The example gives a 3U CubeSat a tracker on body +z with 5 arcsec (1σ) of
noise across the boresight and 40 arcsec about it, and a 40° Sun exclusion.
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

``--save out`` writes the plot to ``out/star_tracker.png``. The dashed
lines show the 40° Sun exclusion and the angle to Earth's limb.

- The RMS errors are 5.4, 5.4 and 39.7 arcsec about :math:`x`, :math:`y`
  and the boresight :math:`z`.
- The tracker has a solution in 539 of 1141 samples (47 %). The Sun blocks
  239 samples and Earth blocks 460. Both conditions hold in 97 samples,
  so the total number of missing readings is :math:`239+460-97=602`.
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
   - Use separate angles in radians for the Sun, Earth limb and Moon.
     For example, ``earth_limb_margin=np.deg2rad(15)`` requires about 83°
     from nadir at 500 km altitude. Set ``moon_exclusion_half_angle`` to
     enable a Moon exclusion cone. It defaults to zero.
   - Mount the tracker with ``orientation``: a quaternion from body to
     tracker axes. Point it away from the Sun and from nadir.
