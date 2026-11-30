Drag-Driven Orbit Decay
=======================

Atmospheric drag gradually removes orbital energy, so a spacecraft in low
Earth orbit slowly sinks. This example propagates the same 3U CubeSat twice
from the same initial state, once with drag and once without, and shows how
the difference in semi-major axis grows over two days.

.. note::

   SGP4 is not available in GenADCS 0.3.0: ``SGP4OrbitalPropagator`` exists
   but raises ``NotImplementedError``. This lesson therefore integrates drag
   directly, with the NRLMSISE-00 atmosphere and a projected-area drag model,
   instead of through the SGP4 :math:`B^*` term. The :math:`B^*` background
   below still applies to two-line element sets (TLEs) you meet elsewhere.

.. image:: ../_static/learning_adcs/orbital_perturbations/drag_decay.png
   :alt: Difference in semi-major axis between the runs with and without drag. The orbit-averaged line falls steadily to about minus 3.9 km after two days; the unaveraged line wiggles around it with a growing amplitude.
   :width: 80%
   :align: center

The drag model
--------------

Each outer panel of the spacecraft feels a drag force

.. math::

   \mathbf{F}_i = -\tfrac12\,\rho\, C_{D,i}\, A_i
                  \max(0,\ \hat{\mathbf{n}}_i\cdot\hat{\mathbf{v}}_r)\,
                  \lVert\mathbf{v}_r\rVert\,\mathbf{v}_r,

where :math:`\rho` is the atmospheric density, :math:`C_{D,i}` and
:math:`A_i` are the panel's drag coefficient and area,
:math:`\hat{\mathbf{n}}_i` is its outward normal, and :math:`\mathbf{v}_r` is
the velocity relative to the co-rotating atmosphere. Only panels facing the
flow contribute, so the force depends on attitude. GenADCS sums these forces in
``ProjectedAreaDragForceModel``; see :doc:`../backends/dynamics/drag_model`.
The density comes from the ``NRLMSISE00`` atmosphere in the ``Environment``.

The script starts a 4 kg, 10 × 10 × 30 cm spacecraft with :math:`C_D = 2.2`
on all faces on a circular 300 km orbit inclined 50°. Both runs include J2
gravity, so the only difference between them is drag. The spacecraft holds a
fixed inertial attitude.

.. admonition:: Run it
   :class: run-it

   From the root of a clone of the repository:

   .. code-block:: bash

      python GenADCS/examples/learning_adcs/orbital_perturbations/sgp4_drag.py

      # save the figures
      python GenADCS/examples/learning_adcs/orbital_perturbations/sgp4_drag.py --save out

   Every Learning ADCS script takes ``--backend Python|C|Rust``, ``--save DIR``,
   ``--video`` and ``--show``.

.. literalinclude:: ../../../GenADCS/examples/learning_adcs/orbital_perturbations/sgp4_drag.py
   :language: python
   :caption: GenADCS/examples/learning_adcs/orbital_perturbations/sgp4_drag.py
   :start-at: # A 4 kg, 10 x 10 x 30 cm 3U CubeSat.
   :end-before: # ---------------------------------------------------------------- numbers

Results
-------

Averaged over one orbit, drag lowers the semi-major axis by about 2.0 km per
day, or 3.9 km over two days. Because a lower orbit is also a faster one, the
spacecraft with drag runs ahead: after two days the two spacecraft are 589 km
apart along the orbit. The Python, C++ and Rust backends give the same
numbers.

The unaveraged (osculating) difference wiggles twice per orbit. That is J2,
not drag: J2 makes the osculating semi-major axis oscillate, and as the two
orbits drift apart, their oscillations fall out of step.

.. image:: ../_static/learning_adcs/orbital_perturbations/drag_altitude.png
   :alt: Top, altitude between about 282 and 305 km, oscillating twice per orbit, with the lowest points slowly sinking. Bottom, atmospheric density between 2 and 4 times 10 to the minus 11 kilograms per cubic meter, varying around each orbit.
   :width: 80%
   :align: center

The altitude swings by about 20 km around each orbit, mostly because Earth is
flattened at the poles. Along the orbit, the density varies between
:math:`2.0\times10^{-11}` and :math:`4.0\times10^{-11}` kg/m³ with altitude,
latitude, and local time (the atmosphere is denser on the day side).

A quick check is the classic decay rate for a circular orbit,

.. math::

   \dot a = -\rho\,\frac{C_D A}{m}\,\sqrt{\mu a}.

With the mean density along the orbit, :math:`2.93\times10^{-11}` kg/m³, and
the average projected area of a tumbling 3U, 0.035 m², it gives 2.5 km/day:
the same size as the simulated 2.0 km/day. The simulated spacecraft does not
tumble; it presents a different area to the flow, and the co-rotating
atmosphere lowers the relative speed a little.

The B* term
-----------

SGP4 does not integrate drag forces. It stores its drag term :math:`B^*` in
line 1 of the TLE. Its usual relation to the ballistic coefficient is

.. math::

   B^* = \frac{\rho_0}{2}\frac{C_D A}{m},

where :math:`C_D` is drag coefficient, :math:`A` is effective area, and
:math:`m` is spacecraft mass. :math:`\rho_0 = 0.15696615` kg·m⁻²·ER⁻¹ is
SGP4's reference-density constant, so :math:`B^*` has units of inverse Earth
radii. See
`CelesTrak's TLE format guide <https://celestrak.org/columns/v04n03/>`_
for the TLE field and its units.

For this spacecraft, the tumble-averaged area
:math:`\overline{A} = \tfrac14\sum_i A_i = 0.035` m² gives
:math:`C_D A/m = 0.0193` m²/kg and :math:`B^* = 1.51\times10^{-3}`
ER⁻¹. The script prints this value next to the simulated decay.

.. admonition:: Tips and tricks
   :class: tutorial-tip

   Drag needs three things: panels on the ``SatelliteGeometry``, an
   atmosphere in the ``Environment``, and the force model in the
   ``DynamicsConfig``. It acts only with a coupled solver such as
   ``CoupledSolver``.

   .. code-block:: python

      environment = Environment(planetary_body=Earth(), atmosphere=NRLMSISE00())
      dynamics = DynamicsConfig(forces=[ProjectedAreaDragForceModel(geometry)], torques=[])

   Add ``atmospheric_density=True`` or ``aerodynamic_force=True`` to the
   ``ResultsFormat`` to record the density or the drag force. The same panels
   also produce a drag *torque*; see :doc:`drag_torque`.
