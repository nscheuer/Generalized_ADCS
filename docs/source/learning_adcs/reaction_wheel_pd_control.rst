Reaction Wheel PD Controller
============================

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_control/reaction_wheel_pd.gif" alt="A 3U CubeSat turning through 120 degrees with four reaction wheels until it matches the ghosted target attitude, in the GenADCS 3-D viewer." style="width:80%;">

A 4 kg 3U CubeSat starts at rest, 120° from a fixed inertial attitude, and
turns toward it with four reaction wheels. No disturbance torques act, so the
run shows the controller alone.

The controller is an
``AttitudeController`` with ``MRPFeedbackLinearized`` feedback. It describes
both attitudes with modified Rodrigues parameters (MRPs) and uses their
coordinate difference,
:math:`\mathbf e=\boldsymbol\sigma-\boldsymbol\sigma_{\mathrm{goal}}`, as
the error. This is not the MRP of the body attitude relative to the goal
(:math:`\boldsymbol\sigma_{B/R}` in Schaub and Junkins [1]_). It is zero only
at the goal, but it drives :math:`\boldsymbol\sigma` along a straight line in
MRP space, which for large errors is not the shortest rotation;
:doc:`earth_relative_goals` shows a run that first turns the long way round.
Every attitude has two MRP sets, :math:`\boldsymbol\sigma` and its shadow set
:math:`-\boldsymbol\sigma/\lVert\boldsymbol\sigma\rVert^2`. The controller
keeps :math:`\lVert\boldsymbol\sigma\rVert\le1` and uses whichever set of
:math:`\boldsymbol\sigma_{\mathrm{goal}}` is nearer to
:math:`\boldsymbol\sigma`. It then picks an angular acceleration
:math:`\boldsymbol\nu` that makes the error behave like a damped spring:

.. math::

   \ddot{\mathbf e}+K_d\,\dot{\mathbf e}+K_p\,\mathbf e=\mathbf 0 .

:math:`K_p` is the proportional (P) gain and :math:`K_d` the derivative (D)
gain. The requested body torque adds gyroscopic compensation, which cancels
the coupling between the body rate :math:`\boldsymbol\omega` and the total
angular momentum :math:`\mathbf H` of the body and its wheels:

.. math::

   \boldsymbol{\tau}_{\mathrm{cmd}}
   =\boldsymbol\omega\times\mathbf H+J\,\boldsymbol\nu .

The ``L2Allocator`` splits this torque across the wheels with the
Moore–Penrose pseudoinverse of the wheel-axis matrix :math:`A_{\mathrm{rw}}`, whose columns
are the wheel spin axes:

.. math::

   \mathbf u_{\mathrm{RW}}=A_{\mathrm{rw}}^{\dagger}\boldsymbol{\tau}_{\mathrm{cmd}}.

Here :math:`\mathbf u_{\mathrm{RW}}` is the reaction torque each wheel puts on
the body, so each wheel's own momentum changes at about :math:`-u`. This is the smallest set of wheel torques (in the least-squares
sense) that produces the requested torque. It works for any arrangement whose axes span
three-dimensional torque space, including the four-wheel pyramid here. Each
wheel command is then clipped to that wheel's torque limit. See
:doc:`../backends/hardware/controllers/index` and
:doc:`../backends/hardware/actuators`.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_control/reaction_wheel_pd_control.py

      # save the figure and 3-D replay, and render the video
      python GenADCS/examples/learning_adcs/attitude_control/reaction_wheel_pd_control.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_control/reaction_wheel_pd_control.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_control/reaction_wheel_pd_control.py
   :start-at: # Four wheels in a pyramid
   :end-before: # ---------------------------------------------------------------- numbers

A controller can sit directly on ``ADCSSubsystem``, where it runs with
``NoGoal``. Here an ``ADCSStateMachine`` with one mode, ``"point"``, pairs it
with the ``QuaternionGoal``.
The wheels start at rest, set by ``WheelMomentumState`` in the initial state.
See :doc:`../backends/hardware/state_machine`.

Results
-------

The top panel shows the angle between the true attitude and the target
(``AbsolutePointingErrorPlot(option="magnitude")``, which needs
``ResultsFormat(goal_attitude=True)``). The error falls below 10° after 62 s,
below 1° after 97 s and below 0.1° after 125 s. The body turns no faster than
2.77°/s.

The 120° turn is about body :math:`y`. Wheels 1 and 2 spin about axes in the
:math:`x`–:math:`z` plane, so the pseudoinverse leaves them idle and drives
only wheels 3 and 4. Their momentum peaks at 1.14 mN·m·s, far below the
20 mN·m·s limit. The largest commanded wheel torque is 0.163 mN·m, against a
1 mN·m limit. Because no outside torque acts, the wheels return to rest when
the body stops.

.. image:: ../_static/learning_adcs/attitude_control/reaction_wheel_pd.png
   :alt: Top, the attitude error falls smoothly from 120 degrees to near zero within about 100 seconds. Middle, wheels 3 and 4 gain about 1.1 mN m s of opposite momentum and return to zero, while wheels 1 and 2 stay at zero. Bottom, the commanded torques start at plus 0.16 mN m on wheel 3 and minus 0.16 mN m on wheel 4 and decay.
   :width: 80%
   :align: center

.. admonition:: Tuning tip
   :class: tutorial-tip

   ``MRPFeedbackLinearized(kp, kd)`` sets the error dynamics directly, in
   units of 1/s² and 1/s. For a natural frequency :math:`\omega_n` and damping
   ratio :math:`\zeta`, use :math:`K_p=\omega_n^2` and
   :math:`K_d=2\zeta\omega_n`. This example uses :math:`K_p=0.004` and
   :math:`K_d=0.12`, so :math:`\omega_n\approx0.063` rad/s and
   :math:`\zeta\approx0.95`. Higher gains turn faster but ask for more wheel
   torque and momentum.

.. admonition:: Simulation timing
   :class: tutorial-tip

   This example uses a 0.5 s step. Keep the step well below the controller's
   time constant (here about :math:`1/\omega_n\approx16` s) so the wheel
   commands and attitude response are resolved.

.. [1] H. Schaub and J. L. Junkins, *Analytical Mechanics of Space Systems*,
   4th ed., AIAA, 2018.
