Simulation Result
=================

``GenADCS.backends.shared.simulationresult`` defines the common result schema
returned by ``simulate()`` across all backends, along with ``ResultsFormat`` to
select which fields are recorded.

Augmented attitude filter diagnostics
-------------------------------------

For an augmented MEKF, UKF or SRUKF, request the following fields with
``ResultsFormat``. Each recorded estimator tick reports its last successful
sensor correction. The MEKF processes direction sensors first, then gyros
and trackers. The unscented filters follow sensor order. A skipped reading
leaves the last accepted correction on that tick intact. With no accepted
correction the measurement fields remain NaN.

* ``measurement_innovation`` is the pre-fit error used for the update.
  ``measurement_innovation_covariance`` is its covariance.
* ``normalized_innovation_squared`` is the squared Mahalanobis distance
  in the active measurement coordinates. It describes one correction.
  For a fixed-bias magnetometer the three-axis score includes the radial
  component. A zero radial variance leaves that score undefined.
* ``measurement_residual`` is the post-fit error. The MEKF subtracts the
  linearized effect of the full state correction. The unscented filters
  evaluate the measurement model at the updated estimate.
* ``kalman_gain`` contains the six attitude-error and angular-rate rows.
  The update itself also uses the gain rows for the augmented states.

The innovation and residual have three slots each. Reshape covariance to
3 by 3 and gain to 6 by 3 in row-major order. Unused rows or columns are
NaN. A fine sensor uses two coordinates and a coarse Sun sensor uses one.
A star tracker uses three rotation coordinates even though the input is a
quaternion.

Result classes
--------------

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
     - :math:`\mathbf m \times \mathbf B`, with :math:`\mathbf m` the sum of the commanded dipoles along the magnetorquer axes.
     - Body
     - N m
   * - ``reaction_wheel_torque``
     - Motor torque of the wheels on the body: the sum of ``axis * commanded_wheel_torque``. A wheel held at its momentum limit applies none.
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
* The actuator fields use the commands and thruster enable flags held over
  the step that starts at each sample, like ``commanded_wheel_torque`` and
  ``commanded_magnetic_dipole``. ``thruster_enabled`` records the flags, one
  column per thruster (1 firing, 0 off).
* With the split solver and ``ignore_thruster_force=True`` the thruster force
  does not act on the orbit, and ``thruster_force`` is zero. ``thruster_torque``
  still acts.
* Magnetorquer torque fields with a controller need an environment magnetic
  model; without one, ``simulate`` raises before integrating.
* Any field can be drawn with ``Subplot("environmental_torque")``.
  ``ForcePlot`` and ``TorquePlot`` draw the totals.

.. autofunction:: GenADCS.backends.shared.simulationresult.record.record_samples
