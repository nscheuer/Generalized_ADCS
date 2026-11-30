Reaction Wheel
==============

.. image:: ../_static/learning_adcs/actuators/reaction_wheel_rocket_lab.png
   :alt: Rocket Lab reaction wheel assembly.
   :width: 230px
   :align: center

Photo: `Rocket Lab reaction wheels <https://rocketlabcorp.com/space-systems/satellite-components/reaction-wheels/>`_.

Accelerating a wheel transfers angular momentum to it and gives the spacecraft
an equal and opposite change. Braking the wheel transfers momentum back. With
no external torque, the total angular momentum is conserved.

GenADCS integrates the coupled body and wheels as

.. math::

   \begin{aligned}
   \mathbf{J}\dot{\boldsymbol\omega}^{\mathcal B}
   &= \boldsymbol\tau_{\mathrm{ext}}^{\mathcal B}
      - A_{\mathrm{rw}}\boldsymbol\tau_{w}
      - \boldsymbol\omega^{\mathcal B}\times
        \left(\mathbf{J}\boldsymbol\omega^{\mathcal B}
        + A_{\mathrm{rw}}\boldsymbol h\right), \\
   \dot{\boldsymbol h} &= \boldsymbol\tau_{w}.
   \end{aligned}

Here, :math:`\mathbf{J}` is the spacecraft inertia;
:math:`A_{\mathrm{rw}}` has the wheel spin axes as columns;
:math:`\boldsymbol h` is the vector of stored wheel momenta, one per wheel;
and :math:`\boldsymbol\tau_{w}` is the vector of motor torques that spin the
wheels up or down. The body feels the opposite torque,
:math:`-A_{\mathrm{rw}}\boldsymbol\tau_{w}`. The cross product includes
gyroscopic coupling to the wheel momentum. Each wheel's torque and momentum
are limited by its ``max_torque`` and ``max_momentum``. See
:doc:`../backends/propagation/attitude_propagators` and
:doc:`../backends/hardware/actuators`.

The example gives a 4 kg 3U CubeSat a single small wheel along its long
(:math:`z`) axis: rotor inertia :math:`5\times10^{-6}` kg·m², at most
:math:`3\times10^{-5}` N·m of torque. An attitude controller commands a 90°
turn about :math:`z`. The wheel speeds up, which turns the body the other way;
then the controller brakes the wheel, and the body stops at the target. No
disturbance torques are configured.

.. raw:: html

   <video class="adcs-video" autoplay muted loop playsinline width="80%"
          aria-label="The 3U CubeSat turning a quarter turn about its long axis, driven by its reaction wheel, and coming to rest.">
     <source src="../_static/learning_adcs/actuators/reaction_wheel.mp4" type="video/mp4">
   </video>

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/actuators/reaction_wheels.py

      # save the figures and 3-D replays, and render the videos
      python GenADCS/examples/learning_adcs/actuators/reaction_wheels.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/actuators/reaction_wheels.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/actuators/reaction_wheels.py
   :start-at: # One wheel on the body z axis
   :end-before: # ---------------------------------------------------------------- numbers

.. admonition:: Choosing a controller
   :class: tutorial-tip

   GenADCS controllers are built in, so they run on every backend. An
   ``AttitudeController`` combines a feedback law (here the feedback-linearized
   MRP law, with gains ``kp`` and ``kd``), a feedforward term, and an allocator
   that turns the requested body torque into wheel commands. Put it in an
   ``ADCSStateMachine`` mode together with a goal, such as a
   ``QuaternionGoal``. See :doc:`../backends/hardware/controllers` and
   :doc:`../backends/hardware/goals`.

.. image:: ../_static/learning_adcs/actuators/reaction_wheel_rates.png
   :alt: Three panels. The wheel speed rises to 75 rad/s at 15 s and decays back to zero. The body z rate mirrors it, reaching minus 0.056 rad/s and returning to zero. The commanded torque sits at the minus 3e-5 N m limit for the first 10 s, then turns positive to brake.
   :width: 80%
   :align: center

For the first 10 s the controller asks for more than the wheel can give, so
the command sits at the :math:`3\times10^{-5}` N·m limit. The wheel reaches
its top speed, 718 rpm, at 15 s, when the body turns fastest, at 3.23 °/s.
From then on, the wheel brakes and the body slows. The pointing error is
23.3° at 30 s and 2.1° at 60 s; by 150 s the body is on target and both the
body and the wheel are at rest.

The body's angular momentum about :math:`z` mirrors the wheel's at every
step: their sum stays below :math:`10^{-18}` N·m·s, while the wheel stores
up to :math:`3.8\times10^{-4}` N·m·s. The Python, C++ and Rust backends
give the same results.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Wheel speed is stored through momentum:
   :math:`\Omega_{\mathrm{wheel}} = h / J_{\mathrm{rw}}`.

   .. code-block:: python

      run = result.satellites["sat_000"]
      speed = run.satellite_wheel_momenta[-1, 0] / wheel.rotational_inertia  # rad/s

   A spacecraft with wheels needs a ``WheelMomentumState`` in its initial
   ``State``, with one momentum per wheel.

.. admonition:: Mission Recommendations
   :class: mission-recommendations

   * Align the wheel's spin axis through the spacecraft center of mass.
   * Mount the wheel near the center of mass to limit its contribution to total inertia.
   * Choose wheel axes to provide control authority about the required pointing axes,
     especially the boresight, and account for the spacecraft's largest inertia directions.
