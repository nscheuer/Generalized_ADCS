Earth-Relative Goals
====================

The previous :doc:`goal comparison <pointing_goals>` used fixed inertial
targets. These two goals move as the spacecraft orbits Earth. A
**coordinate goal** (``CoordinateGoal``) tracks a location fixed on the
rotating Earth; a **nadir goal** (``NadirGoal``) tracks the direction toward
Earth's center. Both point body +z at their target and also fix the rotation
around that axis: for ``CoordinateGoal`` body +x follows the inertial velocity
projected into the plane normal to body +z, and for ``NadirGoal`` it follows
the orbit tangent. Other goals use other roll conventions; each class's
docstring gives its own. See :doc:`../backends/hardware/goals`.

Both runs use the 3U CubeSat, four-wheel pyramid and controller from
:doc:`reaction_wheel_pd_control`, and the same starting attitude as
:doc:`pointing_goals`. The orbit is circular and equatorial, with a 7000 km
radius (about 620 km altitude), and each run lasts 480 s. The ground target
is 3° N, 46.1° W: 3° north of the ground track, at the longitude the
spacecraft passes 240 s into the run. The replays use a camera that moves
with the spacecraft along its orbit.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Ground coordinate

      .. raw:: html

         <img class="adcs-video" src="../_static/learning_adcs/attitude_control/coordinate_goal.gif" alt="The 3U CubeSat turns toward a ground location and keeps its boresight on it as it flies past." style="width:100%;">

   .. grid-item-card:: Nadir tracking

      .. raw:: html

         <img class="adcs-video" src="../_static/learning_adcs/attitude_control/nadir_goal.gif" alt="The 3U CubeSat turns its boresight toward Earth&#x27;s center and keeps it there as it orbits." style="width:100%;">

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_control/earth_relative_goals.py

      # save the figure and 3-D replays, and render the videos
      python GenADCS/examples/learning_adcs/attitude_control/earth_relative_goals.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_control/earth_relative_goals.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_control/earth_relative_goals.py
   :start-at: # Pick the ground target
   :end-before: def boresight_error_deg

``CoordinateGoal`` takes ``lat``, ``lon`` and ``alt_km``: geodetic latitude and
longitude in degrees and altitude in kilometers. Its target rotates with
Earth, so the line of sight changes as both Earth and the spacecraft move.
The nadir goal uses the spacecraft's current position, so its target
continuously follows the orbit. Each goal also gives the controller a
feed-forward angular rate, so the controller does not have to wait for an
error to build up before it turns.

Results
-------

The top panel shows the angle between body +z and the goal's +z axis. The
bottom panel shows how fast each goal turns (``ResultsFormat(goal_rate=True)``).

- **Coordinate goal.** The boresight error starts at 119.5°, rises briefly to
  120.7° at 7 s, and is below 5° after 77 s. After 150 s it stays between
  0.004° and 0.778°. The goal turns at 0.126°/s at the start and end of the
  run, and at 0.577°/s as the spacecraft passes the target. ``Passthrough``
  feed-forward passes on the goal rate but not its rate of change, so the
  controller lags a little while the line of sight speeds up and slows down.
- **Nadir goal.** The boresight starts 150.0° from nadir, but first turns the
  long way round: the error climbs to 179.2° at 11 s, with the boresight
  almost at anti-nadir, before it falls. This is the straight-line MRP path
  described in :doc:`reaction_wheel_pd_control`. The boresight is within 5°
  of nadir after 78 s. After 150 s it stays below 0.006° while the goal
  turns at a steady 0.062°/s, once per orbit.

.. image:: ../_static/learning_adcs/attitude_control/earth_relative_goals.png
   :alt: Top, the coordinate goal's boresight error starts at 120 degrees, and the nadir goal's starts at 150 degrees and first climbs to about 179 degrees at 11 seconds; both fall below 5 degrees by about 80 seconds and settle near zero. Bottom, the coordinate goal's rate rises from about 0.13 to 0.58 degrees per second at 240 seconds and falls again, while the nadir goal's rate stays at 0.06 degrees per second.
   :width: 80%
   :align: center

Other orbit-related goals include ``ZenithGoal`` (away from Earth),
``AlongTrackGoal``, ``CrossTrackGoal`` and ``VelocityGoal``. ``SunGoal``
points at the Sun.

For imaging, ``CoordinateFMCGoal`` slows the camera footprint along the
ground track. A level of 5 advances the footprint by one second of ground
track for each five seconds of flight. The footprint crosses the target
when the ground track comes closest to it. At level 1 an on-track surface
target gives nadir pointing.

The reference returns to nadir outside the pointing and visibility limits.
The step at each boundary can require a substantial slew. Leave time for
the spacecraft to settle before opening the shutter.
