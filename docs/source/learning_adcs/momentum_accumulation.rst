Wheel Momentum Accumulation
===========================

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_control/wheel_momentum_accumulation.gif" alt="A 3U CubeSat with three reaction wheels keeps its boresight on nadir, turning once per orbit, with the camera fixed in inertial space." style="width:80%;">

Three orthogonal reaction wheels hold nadir pointing through drag, solar
radiation pressure, gravity-gradient torque and residual magnetic torque. A
reaction wheel can only move angular momentum between itself and the body.
Every disturbance torque adds momentum to the spacecraft as a whole, so to
keep the body on target the wheels must absorb it. What builds up is the
torque integrated in inertial space,
:math:`\mathbf H_I(t)-\mathbf H_I(0)=\int\mathbf R_{IB}\,\boldsymbol\tau_B\,dt`.
A nadir-pointing body turns once per orbit, so a constant body-frame torque
about body :math:`x` or :math:`z` turns with it, points the opposite way half
an orbit later and gives only bounded, cyclic momentum. Only the part with a
nonzero inertial average, such as a steady torque about the orbit normal
(body :math:`y`), builds up secularly [1]_. This controller does not unload
the wheels.

The 4 kg 3U CubeSat carries the four disturbance models from
:doc:`disturbance_torques`, with a residual dipole of
(10, 5, −7) mA m². Its center of mass sits 2 cm off the geometric center
along the long (body z) axis, which gives drag and SRP a lever arm. The orbit
is circular at 500 km, inclined 51.6°, and the run lasts two 5677 s orbits.
The wheels and controller are those of :doc:`reaction_wheel_pd_control`, with
three wheels along the body axes and a ``NadirGoal`` that points body +z at
Earth's center.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_control/momentum_accumulation.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_control/momentum_accumulation.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_control/momentum_accumulation.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_control/momentum_accumulation.py
   :start-at: # Every disturbance torque
   :end-before: class WheelMomentumMagnitudePlot

Results
-------

The top panel shows the three wheel momenta; the black line is the magnitude
of their sum. The wheels start at rest. After one orbit the magnitude is
0.385 mN m s, and after two it is 0.828 mN m s, with a largest value of
0.964 mN m s. Each wheel holds up to 20 mN m s. The wheel momenta swing with
the orbit as the cyclic part of the torques goes in and comes back out, while
the average part keeps adding up.

The script also records each disturbance torque in body coordinates.
Residual magnetic torque is by far the largest here, peaking at 603 nN m,
against 47 nN m for drag, 6.9 nN m for gravity gradient and 4.6 nN m for SRP.
Averaged over the run, the magnetic torque is still (−116, 20, −151) nN m, and
drag averages 30 nN m about body :math:`y`. These averages are what the wheels
store. At the rate of the second orbit the wheels would fill in roughly
50 orbits, which is why real missions unload them; see
:doc:`momentum_dumping`.

.. image:: ../_static/learning_adcs/attitude_control/wheel_momentum_accumulation.png
   :alt: Top, the three wheel momenta swing between about minus 0.7 and plus 0.8 mN m s over two orbits while their combined magnitude rises unevenly to nearly 1 mN m s. Bottom, the boresight stays between 3.7 and 4.0 degrees from nadir.
   :width: 80%
   :align: center

The bottom panel shows the angle between the boresight and nadir. After the
first orbit it stays between 3.66° and 4.04°. Most of that is a steady offset
from a known issue with ``NadirGoal`` in this release; see
:doc:`earth_relative_goals`.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Wheel momentum is recorded by default
   (``ResultsFormat(satellite_wheel_momenta=True)``), one column per wheel in
   N m s:

   .. code-block:: python

      run = result.satellites["sat_000"]
      run.satellite_wheel_momenta   # shape (samples, wheels)

   ``WheelMomentumPlot`` draws the columns directly, and ``WheelSpeedPlot``
   divides them by each wheel's rotor inertia.
