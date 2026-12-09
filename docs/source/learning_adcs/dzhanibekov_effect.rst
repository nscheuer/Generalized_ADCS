Dzhanibekov Effect
==================

.. raw:: html

   <img class="adcs-video" src="../_static/learning_adcs/attitude_dynamics/intermediate_axis.gif" alt="A 10 x 20 x 30 cm box spinning in torque-free rotation about its intermediate axis, turning over and back again." style="width:80%;">

The Dzhanibekov effect is the instability of torque-free rotation about the
intermediate principal axis: the axis whose principal moment of inertia lies
between the other two. A small perturbation grows through the
:doc:`Euler Equations <euler_equations>`:

.. math::

   \dot{\boldsymbol{\omega}}^{\mathcal{B}}
   = -(\mathbf{J}^{\mathcal{B}})^{-1}
     \left(\boldsymbol{\omega}^{\mathcal{B}} \times
     \mathbf{J}^{\mathcal{B}}\boldsymbol{\omega}^{\mathcal{B}}\right).

The example is a uniform 4 kg box, 10 × 20 × 30 cm along body
:math:`x`, :math:`y`, :math:`z`. Its body axes are its principal axes, with
three distinct moments:

.. math::

   J_x = 0.0433, \qquad J_y = 0.0333, \qquad J_z = 0.0167 \ \text{kg·m}^2,

so :math:`x` is the major axis, :math:`y` the intermediate axis, and
:math:`z` the minor axis. Each moment is smaller than the sum of the other
two, as it must be for any real body.

The script spins it at 5 °/s about one body axis, with a small 0.1 °/s
nudge about each of the other two. No torques act.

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
   :start-at: # A uniform 4 kg
   :end-before: def spin(

Why the intermediate axis is unstable
-------------------------------------

Take a spin :math:`\Omega` about principal axis 2, with small rates
:math:`\delta\omega_1` and :math:`\delta\omega_3` about axes 1 and 3. Keeping
only first-order terms, Euler's equations give
:math:`J_1\,\delta\dot\omega_1 = (J_2 - J_3)\,\Omega\,\delta\omega_3` and
:math:`J_3\,\delta\dot\omega_3 = (J_1 - J_2)\,\Omega\,\delta\omega_1`, so

.. math::

   \delta\ddot{\omega}_1
   = \frac{(J_1 - J_2)(J_2 - J_3)}{J_1 J_3}\,\Omega^2\,\delta\omega_1 .

If axis 2 is the major or the minor axis, the factor is negative and
:math:`\delta\omega_1` only oscillates. If axis 2 is the intermediate axis,
the factor is positive and the perturbation grows as
:math:`e^{\lambda t}`, with
:math:`\lambda = \Omega\sqrt{(J_1 - J_2)(J_2 - J_3)/(J_1 J_3)}`. For the box
spinning at 5 °/s about :math:`y`, :math:`\lambda = 0.0419` rad/s: the nudge
grows by a factor of :math:`e` every 23.9 s.

The growth cannot go on forever. Without torque, both the kinetic energy
:math:`2T = \boldsymbol{\omega}^{\mathsf T}\mathbf{J}\boldsymbol{\omega}`
and :math:`|\mathbf{H}|^2 = |\mathbf{J}\boldsymbol{\omega}|^2` are
conserved, so the rate vector stays on the curve where the energy ellipsoid
and the momentum sphere intersect (the polhode). Near the intermediate axis
that curve runs close to the separatrix, which carries the rate vector all
the way round to the opposite end of the axis, and then back.

Intermediate, major and minor axis
----------------------------------

The script runs 1000 s from each initial rate:

.. code-block:: python

   SPINS = {
       "intermediate_axis": (0.1, 5.0, 0.1),
       "major_axis": (5.0, 0.1, 0.1),
       "minor_axis": (0.1, 0.1, 5.0),
   }

and plots the three body-frame angular velocity components of each run:

.. code-block:: python

   fig, _ = plot(result, BodyAngularRatePlot(title="Body angular rate"))

.. image:: ../_static/learning_adcs/attitude_dynamics/intermediate_axis_rates.png
   :alt: Body rates for the spin about the intermediate axis y. The y rate swings between +0.087 and -0.087 rad/s (5 deg/s), changing sign at about 104, 364, 623 and 883 s, while the x and z rates grow from 0.002 rad/s to bursts of 0.06 and 0.076 rad/s at each sign change.
   :width: 100%

The angular momentum :math:`\mathbf{H}` is fixed in inertial space. The
intermediate axis :math:`y` starts along :math:`\mathbf{H}`, turns over until
it points against :math:`\mathbf{H}` (it is half-way, perpendicular to
:math:`\mathbf{H}`, at about 104 s), then turns back (half-way again at about
364 s). The cycle repeats about every 519 s: the half-way points in this run
are at 104, 364, 623 and 883 s. In the body frame this shows up as
:math:`\omega_y` swinging between :math:`+5` and :math:`-5` °/s, with
:math:`\omega_x` and :math:`\omega_z` bursting to 3.5 and 4.3 °/s during
each turn-over. Through all of this :math:`|\mathbf{H}|` and the kinetic
energy stay constant to within :math:`10^{-14}`, as they must without torque.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Major axis, :math:`\boldsymbol{\omega} = (5, 0.1, 0.1)` °/s

      .. raw:: html

         <img class="adcs-video" src="../_static/learning_adcs/attitude_dynamics/major_axis.gif" alt="The box spinning steadily about its major axis x, the short 10 cm side.">

      .. image:: ../_static/learning_adcs/attitude_dynamics/major_axis_rates.png
         :alt: Body rates for the spin about the major axis x. The x rate stays at 0.087 rad/s (5 deg/s) and the y and z rates stay below 0.003 rad/s.
         :width: 100%

   .. grid-item-card:: Minor axis, :math:`\boldsymbol{\omega} = (0.1, 0.1, 5)` °/s

      .. raw:: html

         <img class="adcs-video" src="../_static/learning_adcs/attitude_dynamics/minor_axis.gif" alt="The box spinning steadily about its minor axis z, the long 30 cm side.">

      .. image:: ../_static/learning_adcs/attitude_dynamics/minor_axis_rates.png
         :alt: Body rates for the spin about the minor axis z. The z rate stays at 0.087 rad/s (5 deg/s) and the x and y rates stay below 0.004 rad/s.
         :width: 100%

About the major and the minor axis the same nudge stays small: the spin axis
never moves more than 1.3° (major) or 4.0° (minor) from :math:`\mathbf{H}`.

The Python, C++ and Rust backends give the same rates and turn-over times.

Energy dissipation and Explorer 1
---------------------------------

For a rigid body, spins about the major and the minor axis are both stable.
A real spacecraft is not perfectly rigid: flexing antennas, sloshing fuel and
dampers turn rotational energy into heat while :math:`|\mathbf{H}|` stays
fixed. For a given :math:`|\mathbf{H}|` the kinetic energy is lowest for a
spin about the major axis, so dissipation drives a minor-axis spinner, over
time, into a flat spin about its major axis. Explorer 1, the first US
satellite, did exactly that in 1958: launched spinning about its long minor
axis, its whip antennas flexed and it ended up tumbling end over end
[#bracewell1958]_. Spin-stabilized spacecraft therefore spin about their
major axis.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Find the principal axes of any inertia matrix with NumPy. If the three
   principal moments are distinct, the column of ``axes`` that belongs to the
   middle moment is the unstable spin axis; with a repeated moment there is no
   intermediate axis:

   .. code-block:: python

      moments, axes = np.linalg.eigh(inertia)   # moments in ascending order
      intermediate_axis = axes[:, 1]

   The body rates of a run are in ``result.satellites["sat_000"].satellite_rate``,
   one row per sample, in rad/s.

The linearized stability argument above follows the standard treatment of
torque-free rigid-body motion, e.g. F. L. Markley and J. L. Crassidis,
*Fundamentals of Spacecraft Attitude Determination and Control*, Springer,
2014.

.. [#bracewell1958] R. N. Bracewell and O. K. Garriott, "Rotation of Artificial
   Earth Satellites", *Nature* 182, 760–762, 1958.
   `doi:10.1038/182760a0 <https://doi.org/10.1038/182760a0>`__
