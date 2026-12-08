Underactuated Control: 3+1
==========================

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_control/underactuated_control.gif" alt="A 3U CubeSat with three magnetorquers and one reaction wheel tracks a ground coordinate." style="width:80%;">

A spacecraft is *underactuated* when it cannot make torque about every axis
at every instant. The 3+1 architecture pairs three magnetorquers with a
single reaction wheel. The wheel gives fast, precise torque about its axis
:math:`\hat{\mathbf a}`. The magnetorquers make torque
:math:`\boldsymbol{\tau}=\boldsymbol{m}\times\boldsymbol{B}`, which spans the
plane perpendicular to the local magnetic field, as in
:doc:`magnetorquer_only_control`. Together they have full three-axis
authority whenever the wheel axis is not perpendicular to the field
(:math:`\hat{\mathbf a}\cdot\mathbf B\ne0`); a 3+1 is underactuated only
when :math:`\hat{\mathbf a}\perp\mathbf B`, and its authority is weak when
:math:`|\hat{\mathbf a}\cdot\hat{\mathbf B}|` is near zero. A 3+1 can track a
target, such as a ground location offset from nadir,
with far less hardware than a full set of three or four wheels. This
architecture is discussed in [1]_.

The single wheel also complicates momentum management. Its momentum lies
along one body axis, and the magnetorquers can make a pure torque along that
axis only when it is perpendicular to the field, so unloading is
intermittent (wheel axis near perpendicular to the field) or costs some
pointing accuracy; a 3+1 must still unload against secular disturbances [1]_.
In GenADCS, ``HoganSchaubManagement`` with ``mtq_gain`` above zero gives the
magnetorquers to the dump law and leaves the ``LPAllocator`` only the
wheels, which would leave a 3+1 with one control axis. This example has no
disturbance torques and keeps the default ``NoDesaturation`` stage, so the
wheel is not unloaded. Compare :doc:`momentum_dumping`, where three wheels
and three magnetorquers point and unload at the same time.

LP Torque Allocation
--------------------

The ``LPAllocator`` splits the desired control torque
:math:`\boldsymbol{\tau}_{\mathrm{des}}` between the single reaction wheel
and the three magnetorquers by solving a linear program at each control step
(via ``allocate_lp``). It maximizes the achievable torque magnitude along the
desired direction :math:`\hat{\boldsymbol{\tau}}_{\mathrm{des}}` (up to
:math:`\|\boldsymbol{\tau}_{\mathrm{des}}\|`) subject to the wheel's torque
limit, the magnetorquers' dipole limits, and the instantaneous magnetic-field
constraint :math:`\boldsymbol{\tau}_{\mathrm{mtq}}=\boldsymbol{m}\times\boldsymbol{B}`,
so the applied torque remains colinear with :math:`\boldsymbol{\tau}_{\mathrm{des}}`.
At that achieved torque magnitude, a second stage minimizes the total
actuator effort, each command normalized by its limit, so redundant actuators
are not driven to their limits.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_control/underactuated_control.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_control/underactuated_control.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_control/underactuated_control.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_control/underactuated_control.py
   :start-at: # 3+1 actuators:
   :end-before: # ---------------------------------------------------------------- numbers

Results
-------

With three 0.2 A·m² magnetorquers and one 3.6 mN·m·s-class CubeSat wheel
along body +x, the 3U CubeSat starts 115.82° from the goal. The run lasts
800 s, while the target is above the horizon (it sets about 820 s in;
``CoordinateGoal`` ignores Earth occlusion, so it would keep pointing at a
target below the horizon). The error falls below 10° after 226 s and comes
within 6.51° of the goal, but the 3+1 does not hold the target through the
pass. As the spacecraft passes the target at 400 s, the goal turns quickly
and the magnetorquers cannot follow: over 400–800 s the error ranges from
6.8° to 108.3° (largest at 559 s). At least one magnetorquer is at its
200 mA·m² limit 46% of the time. Because the LP allocation keeps the applied
torque along the desired direction, the wheel's share is scaled down with
it: the wheel is barely used (0.006 mN·m peak, against its 2.3 mN·m limit). The magnetorquer limit, not the wheel,
keeps this 3+1 from tracking the target.

.. image:: ../_static/learning_adcs/attitude_control/underactuated_control.png
   :alt: Top, the whole-attitude error falls from 116 degrees to about 7 degrees by 250 seconds, climbs to 108 degrees near 560 seconds as the spacecraft passes the target, and falls back to about 9 degrees at 800 seconds. Middle, the commanded wheel torque stays within plus or minus 6 micro newton meters. Bottom, the commanded dipoles often sit at the 0.2 A m squared limit.
   :width: 80%
   :align: center

.. [1] N. Scheuer, P. McKeen, and K. Cahoy, “One Wheel Is Enough: Control
   Strategies for the 3+1 Actuator Architecture Across Small Satellite
   Mission Profiles,” 77th International Astronautical Congress (IAC 2026),
   Antalya, Türkiye, 5–9 October 2026, IAC-26-B4.6A.2.
