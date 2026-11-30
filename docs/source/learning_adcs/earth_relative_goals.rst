Earth-Relative Goals
====================

The previous :doc:`goal comparison <pointing_goals>` used fixed inertial
targets. These two goals move as the spacecraft orbits Earth. A
**coordinate goal** (``CoordinateGoal``) tracks a location fixed on the
rotating Earth; a **nadir goal** (``NadirGoal``) tracks the direction toward
Earth's center. Both point body +z at their target. Like every GenADCS goal,
they also fix the rotation around that axis: body +x follows the flight
direction, projected into the plane normal to body +z. See
:doc:`../backends/hardware/goals`.

Both runs use the 3U CubeSat, four-wheel pyramid and controller from
:doc:`reaction_wheel_pd_control`, and the same starting attitude as
:doc:`pointing_goals`. The orbit is circular and equatorial, with a 7000 km
radius (about 620 km altitude), and each run lasts 480 s. The ground target
is 3° N, 46.8° W: 3° north of the ground track, at the longitude the
spacecraft passes 240 s into the run. The replays use a camera that moves
with the spacecraft along its orbit.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Ground coordinate

      .. raw:: html

         <video class="adcs-video" autoplay muted loop playsinline width="100%"
                aria-label="The 3U CubeSat turns toward a ground location and keeps its boresight on it as it flies past.">
           <source src="../_static/learning_adcs/attitude_control/coordinate_goal.mp4" type="video/mp4">
         </video>

   .. grid-item-card:: Nadir tracking

      .. raw:: html

         <video class="adcs-video" autoplay muted loop playsinline width="100%"
                aria-label="The 3U CubeSat turns its boresight toward Earth's center and keeps it there as it orbits.">
           <source src="../_static/learning_adcs/attitude_control/nadir_goal.mp4" type="video/mp4">
         </video>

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

``CoordinateGoal`` takes ``lat``, ``lon`` and ``alt``: geodetic latitude and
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

- **Coordinate goal.** The boresight error falls from 120° to below 5° after
  77 s. After 150 s it stays between 0.008° and 0.75°. The goal turns at
  0.127°/s at the start and end of the run, and at 0.564°/s as the
  spacecraft passes the target. ``Passthrough`` feed-forward passes on the goal
  rate but not its rate of change, so the controller lags a little while the
  line of sight speeds up and slows down.
- **Nadir goal.** The boresight starts 150° from nadir and is within 5° after
  91 s. The goal turns at a steady 0.062°/s, once per orbit. The error then
  holds at 3.70°, instead of going to zero; see the note below.

.. image:: ../_static/learning_adcs/attitude_control/earth_relative_goals.png
   :alt: Top, the boresight error falls from 120 degrees for the coordinate goal and from 150 degrees for the nadir goal; the coordinate goal settles near zero and the nadir goal levels off near 4 degrees. Bottom, the coordinate goal's rate rises from about 0.13 to 0.56 degrees per second at 240 seconds and falls again, while the nadir goal's rate stays at 0.06 degrees per second.
   :width: 80%
   :align: center

.. admonition:: Known issue: nadir offset
   :class: tutorial-tip

   In this release the orbit-frame goals (``NadirGoal``, ``ZenithGoal``,
   ``AlongTrackGoal``, ``CrossTrackGoal``, ``VelocityGoal`` and ``SunGoal``)
   report their feed-forward rate with the wrong sign. The recorded nadir
   goal rate is +0.00108 rad/s about body :math:`y`, while the body actually
   turns at −0.00108 rad/s to follow nadir. The controller balances the
   resulting rate error with a small, constant attitude error, 3.70° here. The
   offset grows with the ratio :math:`K_d/K_p`. ``CoordinateGoal`` computes
   its rate differently and is not affected.

Other orbit-related goals include ``ZenithGoal`` (away from Earth),
``AlongTrackGoal``, ``CrossTrackGoal`` and ``VelocityGoal``. ``SunGoal``
points at the Sun. ``CoordinateFMCGoal`` tilts the boresight from nadir
toward a ground coordinate by a set forward-motion-compensation (FMC) level,
which slows the boresight's sweep across the ground.
