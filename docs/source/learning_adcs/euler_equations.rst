Euler Equations
===============

.. raw:: html

   <video class="adcs-video" autoplay muted loop playsinline width="80%"
          aria-label="A 3U CubeSat spinning steadily about its largest principal axis in the GenADCS 3-D viewer.">
     <source src="../_static/learning_adcs/attitude_dynamics/largest_principal_axis.mp4" type="video/mp4">
   </video>

For a rigid spacecraft without reaction wheels, Euler's rotational equation is

.. math::

   \mathbf{J}^{\mathcal{B}}\dot{\boldsymbol{\omega}}^{\mathcal{B}}
   + \boldsymbol{\omega}^{\mathcal{B}} \times
     (\mathbf{J}^{\mathcal{B}}\boldsymbol{\omega}^{\mathcal{B}})
   = \boldsymbol{\tau}^{\mathcal{B}}.

All vectors are expressed in the spacecraft body frame :math:`\mathcal{B}`.
:math:`\mathbf{J}^{\mathcal{B}}` is the inertia matrix,
:math:`\boldsymbol{\omega}^{\mathcal{B}}` is the angular velocity, and
:math:`\boldsymbol{\tau}^{\mathcal{B}}` is the total applied torque. GenADCS
integrates this equation, with reaction-wheel momentum and quaternion
kinematics added, in its attitude and coupled propagators; see
:doc:`../backends/propagation/attitude_propagators`.

The example approximates a uniform 4 kg, 10 × 10 × 30 cm 3U spacecraft, with
principal inertias of :math:`0.0333`, :math:`0.0333`, and :math:`0.00667`
kg·m². It has no actuators, and no torques act on it, so
:math:`\boldsymbol{\tau}^{\mathcal{B}} = \mathbf{0}`.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_dynamics/euler_equations.py

      # save the figures and 3-D replays, and render the videos
      python GenADCS/examples/learning_adcs/attitude_dynamics/euler_equations.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_dynamics/euler_equations.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_dynamics/euler_equations.py
   :start-at: # A uniform 4 kg
   :end-before: for name, rate in

Principal-axis spin
-------------------

For this inertia matrix, :math:`x` and :math:`y` share the largest principal
moment; :math:`z` is the smallest. The script spins the spacecraft at 5 °/s
about each, for one full turn (72 s):

.. code-block:: python

   spin((5.0, 0.0, 0.0))   # largest principal axis
   spin((0.0, 0.0, 5.0))   # smallest principal axis

About a principal axis, the cross-product term
:math:`\boldsymbol{\omega} \times (\mathbf{J}\boldsymbol{\omega})` is zero, so
the rate stays fixed in the body. In both runs the body rate does not change
at all, and after 72 s the quaternion is :math:`-1`: the same attitude as at
the start, one full turn later.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Largest axis, :math:`\boldsymbol{\omega} = (5, 0, 0)` °/s

      .. raw:: html

         <video class="adcs-video" autoplay muted loop playsinline
                aria-label="The CubeSat turning end over end about its long side.">
           <source src="../_static/learning_adcs/attitude_dynamics/largest_principal_axis.mp4" type="video/mp4">
         </video>

      .. image:: ../_static/learning_adcs/attitude_dynamics/largest_principal_axis.png
         :alt: Quaternion components oscillating once over 72 s, and a constant body rate of 0.087 rad/s about x.
         :width: 100%

   .. grid-item-card:: Smallest axis, :math:`\boldsymbol{\omega} = (0, 0, 5)` °/s

      .. raw:: html

         <video class="adcs-video" autoplay muted loop playsinline
                aria-label="The CubeSat rolling about its long axis.">
           <source src="../_static/learning_adcs/attitude_dynamics/smallest_principal_axis.mp4" type="video/mp4">
         </video>

      .. image:: ../_static/learning_adcs/attitude_dynamics/smallest_principal_axis.png
         :alt: Quaternion components oscillating once over 72 s, and a constant body rate of 0.087 rad/s about z.
         :width: 100%

Both spins are steady in theory. Whether they stay steady when the spacecraft
is nudged off the axis is the subject of the next lesson,
:doc:`dzhanibekov_effect`.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Every recorded field is an array on the result, one row per sample:

   .. code-block:: python

      run = result.satellites["sat_000"]
      run.times_s             # seconds since the start
      run.satellite_attitude  # quaternions, scalar first
      run.satellite_rate      # body rates, rad/s

   Changing the initial ``orientation`` changes the starting attitude: for
   example ``(2**-0.5, 0.0, 2**-0.5, 0.0)`` starts the spacecraft rotated 90°
   about its body :math:`y` axis.
