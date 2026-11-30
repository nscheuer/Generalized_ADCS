Dzhanibekov Effect
==================

.. raw:: html

   <video class="adcs-video" autoplay muted loop playsinline width="80%"
          aria-label="A 3U CubeSat spinning in torque-free rotation, flipping end over end and back again.">
     <source src="../_static/learning_adcs/attitude_dynamics/full_inertia.mp4" type="video/mp4">
   </video>

The Dzhanibekov effect is the instability of torque-free rotation near the
intermediate principal axis. Here, the off-diagonal inertia terms tilt that
axis; a small perturbation grows through the
:doc:`Euler Equations <euler_equations>`:

.. math::

   \dot{\boldsymbol{\omega}}^{\mathcal{B}}
   = -(\mathbf{J}^{\mathcal{B}})^{-1}
     \left(\boldsymbol{\omega}^{\mathcal{B}} \times
     \mathbf{J}^{\mathcal{B}}\boldsymbol{\omega}^{\mathcal{B}}\right).

The example uses the same 4 kg 3U spacecraft as :doc:`euler_equations`, but
adds equal products of inertia :math:`J_{xy} = J_{yx} = 0.006` kg·m². The
principal moments become :math:`0.0393`, :math:`0.0273`, and
:math:`0.00667` kg·m², and the intermediate principal axis points along the
body direction :math:`(1, -1, 0)/\sqrt{2}`.

The initial rate, :math:`(3.5, -3.5, 0.1)` °/s, is almost exactly along that
intermediate axis, with a small :math:`z` component. No torques act.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/attitude_dynamics/dzhanibekov_effect.py

      # save the figures and 3-D replays, and render the videos
      python GenADCS/examples/learning_adcs/attitude_dynamics/dzhanibekov_effect.py --save out --video

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/attitude_dynamics/dzhanibekov_effect.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/attitude_dynamics/dzhanibekov_effect.py
   :start-at: # Two inertia matrices
   :end-before: for name, inertia in

Full and diagonal inertia
-------------------------

The script runs the same initial state for 300 s with either matrix. The
diagonal version removes the coupling between the body :math:`x` and
:math:`y` axes.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Full inertia

      .. code-block:: python

         inertia = np.array([
             [0.0333, 0.0060, 0.0],
             [0.0060, 0.0333, 0.0],
             [0.0,    0.0,    0.00667],
         ])

      .. raw:: html

         <video class="adcs-video" autoplay muted loop playsinline
                aria-label="With the full inertia matrix, the CubeSat flips end over end and back again.">
           <source src="../_static/learning_adcs/attitude_dynamics/full_inertia.mp4" type="video/mp4">
         </video>

   .. grid-item-card:: Diagonal only

      .. code-block:: python

         inertia = np.diag((
             0.0333, 0.0333, 0.00667,
         ))

      .. raw:: html

         <video class="adcs-video" autoplay muted loop playsinline
                aria-label="With only the diagonal inertia terms, the CubeSat keeps spinning steadily without a flip.">
           <source src="../_static/learning_adcs/attitude_dynamics/diagonal_inertia.mp4" type="video/mp4">
         </video>

With the diagonal matrix, :math:`x` and :math:`y` share the largest moment,
so the :math:`(1, -1, 0)` direction is a *major* principal axis, and the spin
is stable.

Angular velocity
----------------

The script plots all three body-frame angular velocity components for each
run:

.. code-block:: python

   fig, _ = plot(result, BodyAngularRatePlot(title="Body angular rate"))

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Full inertia

      .. image:: ../_static/learning_adcs/attitude_dynamics/full_inertia_rates.png
         :alt: Body rates with full inertia. The z rate stays near zero, bursts to 0.106 rad/s around 66 s and again around 196 s, while the x and y rates swap sign at each burst.
         :width: 100%

   .. grid-item-card:: Diagonal only

      .. image:: ../_static/learning_adcs/attitude_dynamics/diagonal_inertia_rates.png
         :alt: Body rates with diagonal inertia. The z rate stays constant, and the x and y rates drift slowly without changing sign.
         :width: 100%

With the full inertia matrix, the 0.1 °/s :math:`z` rate grows to 6.07 °/s.
The spacecraft flips over at about 66 s and flips back at about 196 s; at each
flip, the :math:`x` and :math:`y` rates change sign. The flips repeat for as
long as the simulation runs. Through all of this, the magnitude of the angular
momentum :math:`\mathbf{J}\boldsymbol{\omega}` stays constant to within
:math:`10^{-14}` kg·m²/s, as it must without torque.

With the diagonal matrix, :math:`\omega_z` stays at 0.1 °/s. The :math:`x`
and :math:`y` rates drift slowly because the spacecraft is axisymmetric: the
spin vector circles the body :math:`z` axis at about 0.08 °/s, but it never
flips.

The Python, C++ and Rust backends give the same rates and flip times.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Find the principal axes of any inertia matrix with NumPy. The column of
   ``axes`` that belongs to the middle moment is the unstable spin axis:

   .. code-block:: python

      moments, axes = np.linalg.eigh(inertia)   # moments in ascending order
      intermediate_axis = axes[:, 1]

   The body rates of a run are in ``result.satellites["sat_000"].satellite_rate``,
   one row per sample, in rad/s.
