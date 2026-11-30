Three-Axis and Single-Axis Goals
================================

A **three-axis goal**, such as ``QuaternionGoal``, specifies the spacecraft's
complete attitude with a reference quaternion. A **single-axis goal** only
asks one body direction, such as a camera boresight, to point along a chosen
direction. Rotation around that direction is not part of the requirement.

In GenADCS every goal hands the controller a complete reference attitude, so a
single-axis goal must still say something about the rotation around its axis.
``VectorGoal(inertial_vector, body_axis, inertial_roll=..., body_roll=...)``
aligns ``body_axis`` with ``inertial_vector`` and uses the two roll references
to settle that last rotation: ``body_roll`` is turned as close as possible to
``inertial_roll``. The defaults (body +x toward inertial +x) give the same
attitude as the identity ``QuaternionGoal``. Choosing the roll references from
the current attitude gives a goal that keeps the twist the spacecraft already
has. See :doc:`../backends/hardware/goals`.

Both runs below use the 3U CubeSat, four-wheel pyramid and controller from
:doc:`reaction_wheel_pd_control`, start from the same attitude, and run for
300 s. The boresight (body +z) starts 120° from inertial +z, and the body is
also twisted 60° around the boresight.

- The **three-axis** run asks for the identity attitude, so the controller
  must point the boresight *and* remove the twist.
- The **boresight** run asks body +z to point along inertial +z. Its roll
  reference is where body +x lands after the shortest turn that carries the
  boresight onto the target, so the goal does not ask the controller to touch
  the twist.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Three-axis goal

      .. raw:: html

         <video class="adcs-video" autoplay muted loop playsinline width="100%"
                aria-label="The 3U CubeSat turns its boresight onto the target and also rotates around it until its whole attitude matches the ghosted target.">
           <source src="../_static/learning_adcs/attitude_control/three_axis_goal.mp4" type="video/mp4">
         </video>

   .. grid-item-card:: Boresight goal

      .. raw:: html

         <video class="adcs-video" autoplay muted loop playsinline width="100%"
                aria-label="The 3U CubeSat turns its boresight onto the target by the shortest path and keeps its twist around the boresight.">
           <source src="../_static/learning_adcs/attitude_control/vector_goal.mp4" type="video/mp4">
         </video>

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_control/pointing_goals.py

      # save the figure and 3-D replays, and render the videos
      python GenADCS/examples/learning_adcs/attitude_control/pointing_goals.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_control/pointing_goals.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_control/pointing_goals.py
   :start-at: # Three-axis goal
   :end-before: solver = CoupledSolver

.. admonition:: VectorGoal and the ADCS state machine
   :class: tutorial-tip

   The ADCS state machine does not accept ``VectorGoal`` yet. A fixed
   inertial direction with fixed roll references is a fixed attitude, so the
   script evaluates the goal once with ``vector_goal.reference(...)`` and
   flies the resulting quaternion with ``QuaternionGoal``.

Results
-------

The top panel shows the angle between the boresight and inertial +z. The two
runs are almost identical: the boresight error falls below 1° after 98 s with
the three-axis goal and after 97 s with the boresight goal, and both reach
zero. The bottom panel shows the angle between the whole attitude and the
three-axis target, which starts at 128.7°. The three-axis run removes it
completely. The boresight run stops at 60.00°: exactly the starting twist
around the boresight, which its goal leaves alone.

.. image:: ../_static/learning_adcs/attitude_control/pointing_goals.png
   :alt: Top, the boresight error of both runs falls from 120 degrees to zero along nearly the same curve within about 100 seconds. Bottom, the angle to the three-axis target falls from about 129 degrees to zero for the three-axis goal, but levels off at 60 degrees for the boresight goal.
   :width: 80%
   :align: center

“Free to rotate around the pointing axis” means that any final angle around
that axis satisfies a single-axis goal. It does not mean that the spacecraft
will spin around it: the controller still damps all three body rates.

.. admonition:: Choosing a goal
   :class: tutorial-tip

   A single-axis goal is generally easier to achieve, because the spacecraft
   can take the shortest turn and keep its rotation around the aligned axis.
   Choose a three-axis goal when that remaining rotation matters, such as when
   a solar panel or antenna must also face a particular direction.
