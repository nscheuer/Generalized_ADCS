Simulation Result
=================

``GenADCS.backends.shared.simulationresult`` defines the common result schema
returned by ``simulate()`` across all backends, along with ``ResultsFormat`` to
select which fields are recorded.

.. autoclass:: GenADCS.backends.shared.simulationresult.SimulationResult
   :members:
   :undoc-members: false
   :show-inheritance:

.. autoclass:: GenADCS.backends.shared.simulationresult.SatelliteResult
   :members:
   :undoc-members: false
   :show-inheritance:

.. autoclass:: GenADCS.backends.shared.simulationresult.ResultsFormat
   :members:
   :undoc-members: false
   :show-inheritance:

Force and torque fields
-----------------------

Every force field is in newtons in the inertial (GCRS) frame. Every torque
field is in newton metres in the body frame, about the centre of mass. Each
field has three columns and one row per recorded sample. A model that is not
in ``DynamicsConfig``, or an actuator the satellite does not carry, gives a
field of zeros.

.. list-table::
   :header-rows: 1
   :widths: 24 46 12 10

   * - Field
     - Contents
     - Frame
     - Units
   * - ``gravity_force``
     - Two-body central gravity, :math:`-\mu m \mathbf r / r^3`. Always acts, with or without a force model. Part of ``total_force``, not of ``environmental_force``.
     - Inertial
     - N
   * - ``J2_force`` ... ``J6_force``
     - One zonal term of ``ZonalForceModel`` each, without the central term.
     - Inertial
     - N
   * - ``lunisolar_force``
     - Sun and Moon third-body force of ``LunisolarForceModel``.
     - Inertial
     - N
   * - ``aerodynamic_force``
     - Drag of ``ProjectedAreaDragForceModel`` or ``SentmanDragForceModel``.
     - Inertial
     - N
   * - ``solar_radiation_force``
     - Radiation pressure of ``ProjectedAreaSRPForceModel``.
     - Inertial
     - N
   * - ``body_fixed_force``
     - Sum of the ``BodyFixedForceModel`` (leak) forces.
     - Inertial
     - N
   * - ``environmental_force``
     - Sum of the perturbing forces: the nine fields ``J2_force`` to ``body_fixed_force`` above. ``gravity_force`` is not included.
     - Inertial
     - N
   * - ``thruster_force``
     - Sum over the enabled thrusters of ``max(0, thrust + bias)`` along the misaligned thrust direction.
     - Inertial
     - N
   * - ``AOCS_force``
     - Force of the satellite's own actuators: ``thruster_force``.
     - Inertial
     - N
   * - ``total_force``
     - ``gravity_force + environmental_force + AOCS_force``.
     - Inertial
     - N
   * - ``gravity_gradient_torque``
     - ``StaticGravityGradientModel``.
     - Body
     - N m
   * - ``aerodynamic_torque``
     - ``ProjectedAreaDragTorqueModel`` or ``SentmanDragTorqueModel``.
     - Body
     - N m
   * - ``solar_radiation_torque``
     - ``ProjectedAreaSRPTorqueModel``.
     - Body
     - N m
   * - ``magnetic_torque``
     - Residual dipole torque of ``StaticResidualDipoleModel``. Not the magnetorquers.
     - Body
     - N m
   * - ``disturbance_torque``
     - Sum of the ``ConstantTorqueModel`` torques.
     - Body
     - N m
   * - ``body_fixed_torque``
     - Torque of the ``BodyFixedForceModel`` forces about the centre of mass.
     - Body
     - N m
   * - ``environmental_torque``
     - Sum of the six torque rows above.
     - Body
     - N m
   * - ``thruster_torque``
     - Sum over the enabled thrusters of ``(position - center_of_mass) x force``.
     - Body
     - N m
   * - ``magnetorquer_torque``
     - :math:`\mathbf m \times \mathbf B`, with :math:`\mathbf m` the sum of the delivered dipoles along the physical magnetorquer axes.
     - Body
     - N m
   * - ``reaction_wheel_torque``
     - Sum of the delivered motor torques along the physical wheel axes. A wheel held at its momentum limit applies none.
     - Body
     - N m
   * - ``AOCS_torque``
     - ``thruster_torque + magnetorquer_torque + reaction_wheel_torque``.
     - Body
     - N m
   * - ``total_torque``
     - ``environmental_torque + AOCS_torque``.
     - Body
     - N m

Notes:

* ``total_force`` and ``total_torque`` include the actuators. Before these
  fields were split they held the environment only: the old ``total_force``
  is now ``gravity_force + environmental_force``, and the old
  ``total_torque`` is ``environmental_torque``.
* Two-body central gravity is not part of ``environmental_force``. In low
  Earth orbit it is about four orders of magnitude larger than every other
  force, so a sum that included it would be gravity to four digits and would
  say nothing about the disturbances, or how they compare with what the
  actuators can deliver. It has its own field, ``gravity_force``.
* When the solver integrates the orbit from the recorded forces,
  ``total_force / mass`` gives the acceleration of the centre of mass.
  SGP4 prescribes the trajectory independently. In an SGP4 run the force
  fields describe the configured models evaluated along that trajectory,
  so dividing by mass can give a different acceleration.
* The torques have no such split. Central gravity exerts no torque about the
  centre of mass; ``gravity_gradient_torque`` is a disturbance like the
  others and is part of ``environmental_torque``.
* ``total_torque`` is the torque in Euler's equation for the whole satellite:
  :math:`\frac{d}{dt}\left(J_\text{bus}\,\boldsymbol\omega\right) =
  \boldsymbol\tau_\text{total} - \boldsymbol\omega \times (J \boldsymbol\omega + \sum_i \mathbf a_i h_i)`,
  with :math:`J_\text{bus}` the inertia without the rotors' spin-axis
  inertias. The gyroscopic term of the stored wheel momentum is not part of
  ``reaction_wheel_torque``. Momentum that the saturation clip moves from a
  wheel to the body between steps is an impulse and is not in it either.
* ``commanded_wheel_torque`` and ``commanded_magnetic_dipole`` record the
  controller's request for each device over the step starting at that
  sample. The plant clips each request to the device's actual rating.
  For example, if the controller model allows 20 µN m and the physical
  wheel can deliver only 10 µN m, a 20 µN m request contributes at most
  10 µN m to ``reaction_wheel_torque``, ``AOCS_torque`` and ``total_torque``.
* ``thruster_enabled`` records the flags held over the same step, one
  column per thruster (1 firing, 0 off).
* Without a controller or an ADCS or OBC state machine, requested goal,
  feedforward and reference fields contain ``NaN``. Wheel and magnetic commands
  are zero, with one column per installed device. Thrusters keep their
  configured flags.
* With the split solver and ``ignore_thruster_force=True`` the thruster force
  does not act on the orbit, and ``thruster_force`` is zero. ``thruster_torque``
  still acts.
* Magnetorquer torque fields with a controller need an environment magnetic
  model; without one, ``simulate`` raises before integrating.
* Any field can be drawn with ``Subplot("environmental_torque")``.
  ``ForcePlot`` and ``TorquePlot`` draw the totals.

.. autofunction:: GenADCS.backends.shared.simulationresult.record.record_samples
