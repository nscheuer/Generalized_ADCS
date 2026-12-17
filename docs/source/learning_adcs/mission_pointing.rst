Pointing
========

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/first_mission/ground_pass.gif" alt="The 3U CubeSat above Earth turns, mainly about its pitch axis, during the 480 s pass. Earth is drawn lit for visibility, and the ground station is not marked." style="width:80%;">

*The animation lights Earth artificially (night-vision rendering), whatever
the real lighting during the pass. The ground station is not marked.*

After detumbling, use three orthogonal reaction wheels to keep a body
boresight pointed at a fixed ground station during a communications pass.
The spacecraft is the 4 kg 3U CubeSat with one wheel along each body axis
(``ReactionWheel`` in :doc:`../backends/hardware/actuators`: 1 mN·m and
20 mN·m·s each). A ``CoordinateGoal`` (:doc:`../backends/hardware/goals`)
points body +z at the station and body +x along the flight direction, and
the controller from :doc:`earth_relative_goals` (``AttitudeController``
with ``MRPFeedbackLinearized``, ``Passthrough`` and ``L2Allocator``; see
:doc:`../backends/hardware/controllers/index`) tracks it inside an
``ADCSStateMachine`` mode.

The spacecraft has no sensors or estimator: the controller sees the true
attitude and rate. No disturbance torques act
(``DynamicsConfig(torques=[])``). The pointing errors below therefore leave
out determination error, typically 0.1° to 1° or more for a CubeSat sensor
suite, and disturbances.

The orbit is circular and equatorial with a 7000 km radius (about 620 km
altitude). The station is on the equator at 46.1° W, the longitude the
spacecraft passes over 240 s into the 480 s window. It stays above the
horizon the whole time: its elevation is 14.1° at the start and end of the
window and 88.4° at the pass.

Eight runs sample small errors around this pass, each from its own seed:
small orbit-state perturbations (10 m and 0.01 m/s standard deviation per
axis), an attitude error of 2° to 8° about a random axis, and residual rates
of up to 0.1 °/s per axis. The orbit perturbations have no visible effect,
because the controller sees the true position. The example starts after an
acquisition slew: detumbling leaves the spacecraft in an arbitrary attitude
at a few tenths of a degree per second, and a slew with the wheels, which
also absorb that body momentum (about 0.2 mN·m·s at 0.3 °/s), brings it
within a few degrees of the goal. In a continuous mission simulation, carry
each detumbling run's final state and orbit into its pointing phase. The
animation shows the first run.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/first_mission/mission_pointing.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/first_mission/mission_pointing.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/first_mission/mission_pointing.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/first_mission/mission_pointing.py
   :start-at: # Nominal pass
   :end-before: # ---------------------------------------------------------------- numbers

.. image:: ../_static/learning_adcs/first_mission/ground_pass_mc.png
   :alt: Top, the boresight error of eight runs on a log scale starts between 0.6 and 7 degrees, merges into one curve after about two minutes, rises to about 1 degree near 208 seconds, dips to 0.02 degrees at 267 seconds, rises again to 0.9 degrees near 328 seconds and ends at 0.2 degrees. Bottom, the y wheel's momentum rises to about 0.4 millinewton meter seconds at the pass and falls again; the x and z wheels stay within 0.1.
   :width: 80%
   :align: center

The boresight error is the angle between body +z and the true direction from
the spacecraft to the station. It starts between 0.58° and 7.21°; an
attitude error about an axis close to the boresight barely moves it. After
60 s the runs are between 0.18° and 0.78°, and from 123 s on they agree
within 0.01°: the initial errors are gone, and every run follows the same
curve.

That curve is not zero. The error rises to 0.972° at 208 s, just before the
pass. The lag reverses sign about 27 s after the pass: the error falls to
0.016° at 267 s, peaks again at 0.910° at 328 s, and is 0.205° at the end.
The goal itself points exactly at the station. The remaining error is
tracking lag: the goal's turn rate rises quickly as the spacecraft approaches the station and
falls again after it, and the feedback controller trails the changing rate.
Stiffer gains, or a feed-forward of the goal's angular acceleration, are
the usual ways to shrink it. This is why the pointing error should be
checked over the whole visible pass, not only at its last sample, which
here looks better (0.205°) than the worst moment (0.972°).

The pass turns the spacecraft mainly about its pitch (body y) axis, so the
y wheel stores most of the momentum, at most 0.44 mN·m·s, about 2 % of its
20 mN·m·s capacity.

The Python, C++ and Rust backends print the same numbers.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   ``CoordinateGoal(lat, lon, alt_km)`` takes a geodetic latitude and longitude
   in degrees and an altitude in kilometers. Its ``target_ecef_m`` attribute
   gives the station position in the Earth-fixed frame; rotate it with
   ``ecef_to_gcrf_matrix`` to compare the boresight with the true line of
   sight, as the script does. Record ``satellite_position`` in
   ``ResultsFormat`` to get the spacecraft position for that check.
