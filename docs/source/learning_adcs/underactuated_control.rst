Underactuated Control: 3+1
==========================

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
a 3+1 pointing controller runs with wheel unloading turned off. Compare :doc:`momentum_dumping`, where three wheels and
three magnetorquers point and unload at the same time.

.. admonition:: Simulation coming in a later release
   :class: tutorial-tip

   GenADCS does not include a 3+1 controller yet. This lesson's simulation,
   plots and animation will return when it does.

.. [1] N. Scheuer, P. McKeen, and K. Cahoy, “One Wheel Is Enough: Control
   Strategies for the 3+1 Actuator Architecture Across Small Satellite
   Mission Profiles”.
