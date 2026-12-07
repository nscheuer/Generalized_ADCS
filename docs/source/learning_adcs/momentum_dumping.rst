Wheel Momentum Dumping
======================

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_control/wheel_momentum_dumping.gif" alt="A 3U CubeSat with three reaction wheels and three magnetorquers holds nadir pointing while its stored wheel momentum is unloaded, with the camera fixed in inertial space." style="width:80%;">

Reaction wheels cannot get rid of momentum on their own: they can only trade
it with the body. To unload them, the spacecraft needs an outside torque, and
magnetorquers are the usual choice. ``HoganSchaubManagement``, the
desaturation stage of the ``AttitudeController``, commands a magnetic dipole
from the wheel momentum error
:math:`\mathbf h_{\mathrm{err}}=\mathbf h-\mathbf h^{*}` (summed along the
wheel axes, in body coordinates) and the measured field, with the classical
cross-product unloading law [1]_:

.. math::

   \mathbf m=k_m\,\frac{\mathbf h_{\mathrm{err}}\times\mathbf B}{\lVert\mathbf B\rVert^2}.

The resulting torque :math:`\mathbf m\times\mathbf B` opposes the part of
:math:`\mathbf h_{\mathrm{err}}` perpendicular to the field. As it pushes on
the body, the pointing controller holds the attitude by letting the wheels
slow down, so the momentum leaves the wheels instead of turning the
spacecraft. The controller also feeds the known dump torque
:math:`\mathbf m\times\mathbf B` forward to the wheels, subtracting it from
the torque it asks of them, so they cancel it before it becomes a pointing
error; Basilisk's ``mtbFeedforward`` module applies the same idea. The part along the field cannot be removed at that moment, but
the field direction changes around the orbit. For a set of more than three
wheels, its ``gain`` also redistributes momentum among the wheels through
their null space, following Hogan and Schaub's continuous momentum dumping
with redundant wheels [2]_.

This run is the :doc:`momentum_accumulation` setup with three magnetorquers
(0.2 A m² each) and a magnetometer added, and :math:`k_m=0.002` s⁻¹. Drag,
solar radiation pressure, gravity-gradient torque and residual magnetic
torque all remain active. The wheels start with (4, −3, 2) mN m s stored, a
magnitude of 5.385 mN m s, and the target is zero.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_control/momentum_dumping.py

      # save the figures and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_control/momentum_dumping.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_control/momentum_dumping.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_control/momentum_dumping.py
   :start-at: # Three magnetorquers (0.2 A m^2 each)
   :end-before: satellite = Satellite(

Results
-------

The combined wheel momentum is 3.152 mN m s at 1000 s and falls below half
its starting value after 1150 s. After one orbit it is 0.190 mN m s, and it ends
the second orbit at 0.201 mN m s. What remains is the balance between the
dumping torque and the disturbances that keep adding momentum.

.. image:: ../_static/learning_adcs/attitude_control/wheel_momentum_dumping.png
   :alt: Top, the three wheel momenta start at 4, minus 3 and 2 mN m s and approach zero within about 3000 seconds; their combined magnitude falls from 5.4 to about 0.2 mN m s and stays there. Bottom, the boresight rises to about 5 degrees from nadir during dumping and settles near 3.7 to 3.9 degrees.
   :width: 80%
   :align: center

After the first 500 s the boresight stays between 3.71° and 5.16° from nadir.
The largest error comes in the first 2000 s, while most of the momentum is
being unloaded. Most of the
remaining offset comes from a known issue with ``NadirGoal`` in this release;
see :doc:`earth_relative_goals`.

The magnetorquers and wheels work at the same time. The commanded dipole
peaks at 0.131 A m², below the 0.2 A m² limit, and the largest wheel command
is 8.84 µN m, far below the 1 mN m limit.

.. image:: ../_static/learning_adcs/attitude_control/wheel_momentum_dumping_commands.png
   :alt: Top, the three magnetorquer dipole commands start between about minus 0.13 and plus 0.1 A m squared and shrink toward zero after about 3000 seconds. Bottom, the three reaction wheel torque commands stay within a few micro newton meters and shrink as the momentum is unloaded.
   :width: 80%
   :align: center

.. admonition:: Tuning tip
   :class: tutorial-tip

   :math:`k_m` sets how fast momentum is unloaded: the dumping torque is
   :math:`-k_m\mathbf h_{\mathrm{err},\perp}`, so the momentum perpendicular
   to the field decays with time constant :math:`1/k_m` (500 s here). The
   effective rate is about :math:`k_m\langle\sin^2\angle(\mathbf h,\mathbf B)\rangle`,
   lower in practice: the ideal half-life is :math:`\ln 2/k_m=347` s, but this
   run takes HALFLIFE s to halve its momentum. A larger :math:`k_m` asks
   for more dipole, and a saturated magnetorquer cannot follow the law.
   Recording the commands needs
   ``ResultsFormat(commanded_magnetic_dipole=True, commanded_wheel_torque=True)``.

.. [1] P. J. Camillo and F. L. Markley, “Orbit-Averaged Behavior of Magnetic
   Control Laws for Momentum Unloading,” *Journal of Guidance and Control*,
   3(6), 563–568, 1980.
   `doi:10.2514/3.19725 <https://doi.org/10.2514/3.19725>`__.

.. [2] E. A. Hogan and H. Schaub, “Three-Axis Attitude Control Using Redundant
   Reaction Wheels with Continuous Momentum Dumping,” *Journal of Guidance,
   Control, and Dynamics*, 38(10), 1865–1871, 2015.
   `doi:10.2514/1.G000812 <https://doi.org/10.2514/1.G000812>`__.
