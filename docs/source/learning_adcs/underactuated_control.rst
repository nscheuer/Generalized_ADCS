Underactuated Control: 3+1
==========================

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_control/underactuated_control.gif" alt="A 3U CubeSat with three magnetorquers and one reaction wheel, commanded to point at a ground coordinate." style="width:80%;">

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
:math:`|\hat{\mathbf a}\cdot\hat{\mathbf B}|` is near zero. A 3+1 can
point a spacecraft, for example at a ground location offset from nadir, with
far less hardware than a full set of three or four wheels. How well it
follows a *moving* target depends on its gains and its magnetorquer
authority, and this example shows a case where it does not keep up. This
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
target below the horizon). The error falls below 10° after 226 s and reaches
its smallest value, 6.51°, at 249 s. After that, the 3+1 does not hold the
target through the pass. The error grows to 20.1° by 400 s, when the
spacecraft passes closest to the target (60.4° elevation), peaks at 108.3°
at 559 s, and is back to 8.99° at 800 s, as the target nears the horizon.

**What limits it.** The goal does not hold still. Seen from the spacecraft,
the direction to the target swings fastest at closest approach: the goal
attitude turns at about 0.004 rad/s at 250 s and 0.010 rad/s at 400 s.
``MRPFeedbackLinearized(kp=0.0001, kd=0.01)`` gives a closed loop with natural
frequency :math:`\omega_n=\sqrt{k_p}=0.01` rad/s and damping ratio
:math:`\zeta=k_d/(2\omega_n)=0.5`, so it responds over a time scale of about
:math:`1/(\zeta\omega_n)\approx200` s. A loop that slow falls behind a goal
that turns at about its own natural frequency, so the error builds up through
the pass.

Magnetorquer saturation adds to this, but it is not the whole story. At least
one magnetorquer is at its 200 mA·m² limit 46% of the time, including
380–562 s, while the error climbs to its peak. Between 249 s and 380 s,
though, no magnetorquer is at its limit and the error still grows from 6.5°
to 19.4°: there the low gains, not the hardware, set the pace. The wheel is
not the bottleneck either. Because the LP allocation keeps the applied torque
along the desired direction, the wheel's share is scaled down whenever the
magnetorquers saturate, and the wheel is barely used (0.006 mN·m peak,
against its 2.3 mN·m limit).

**Design levers.** To hold a ground target through an overhead pass, there are
three levers to try, each of which needs its own run to confirm:

- *Higher gains.* A larger :math:`k_p` raises :math:`\omega_n` toward the peak
  line-of-sight rate. It also asks for more torque, so the magnetorquers sit
  at their limit more often.
- *A less demanding pass geometry.* A target farther from the ground track, or
  a higher orbit, lowers the peak line-of-sight rate the loop has to follow.
- *More magnetorquer authority.* Larger dipoles keep the magnetorquers off
  their limit for more of the pass.

.. image:: ../_static/learning_adcs/attitude_control/underactuated_control.png
   :alt: Top, the whole-attitude error falls from 116 degrees to about 7 degrees by 250 seconds, climbs to 108 degrees near 560 seconds as the spacecraft passes the target, and falls back to about 9 degrees at 800 seconds. Middle, the commanded wheel torque stays within plus or minus 6 micro newton meters. Bottom, the commanded dipoles often sit at the 0.2 A m squared limit, but none is at the limit between about 185 and 380 seconds.
   :width: 80%
   :align: center

.. [1] N. Scheuer, P. McKeen, and K. Cahoy, “One Wheel Is Enough: Control
   Strategies for the 3+1 Actuator Architecture Across Small Satellite
   Mission Profiles,” 77th International Astronautical Congress (IAC 2026),
   Antalya, Türkiye, 5–9 October 2026, IAC-26-B4.6A.2.
