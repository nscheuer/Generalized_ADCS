Underactuated Control: 3+1
==========================

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_control/underactuated_control.gif" alt="A 3U CubeSat with three magnetorquers and one reaction wheel tracks a ground coordinate." style="width:80%;">

A spacecraft is *underactuated* when it cannot make torque about every axis
at every instant. The 3+1 architecture pairs three magnetorquers with a
single reaction wheel. The wheel gives fast, precise torque about one body
axis. The magnetorquers supply torque about the other axes, but only
perpendicular to the local magnetic field
(:math:`\boldsymbol{\tau}=\boldsymbol{m}\times\boldsymbol{B}`), as in
:doc:`magnetorquer_only_control`. Together they can track a target, such as a
ground location in daylight offset from nadir, with far less hardware than a
full set of three or four wheels. This architecture is discussed in [1]_.

The single wheel also limits momentum management. Its momentum lies along
one body axis, and it cannot be unloaded while the pointing is preserved, so
a 3+1 pointing controller runs with wheel unloading turned off. Compare
:doc:`momentum_dumping`, where three wheels and three magnetorquers point and
unload at the same time.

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

With three 0.2 A·m² magnetorquers and one CubeWheel Small+ reaction wheel along
body +x, the 3U CubeSat slews from an initial attitude error of 115.20° down
to 0.04° over 3600 s while keeping wheel torque (0.006 mN·m peak) well within
its 2.3 mN·m limit and saturating the magnetorquers at 200 mA·m² during the
initial slew.

.. image:: ../_static/learning_adcs/attitude_control/underactuated_control.png
   :alt: Top, whole-attitude error over time. Middle, commanded reaction wheel torque. Bottom, commanded magnetic dipole on x, y, and z.
   :width: 80%
   :align: center

.. [1] N. Scheuer, P. McKeen, and K. Cahoy, “One Wheel Is Enough: Control
   Strategies for the 3+1 Actuator Architecture Across Small Satellite
   Mission Profiles”.
