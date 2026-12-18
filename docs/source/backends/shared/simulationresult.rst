Simulation results
==================

Pass a ``ResultsFormat`` to ``simulate()`` to select arrays on any backend.
For example, this records the default attitude, body rate and wheel momenta
plus position and velocity at every fourth solver step.

.. code-block:: python

   from GenADCS import ResultsFormat, simulate

   fmt = ResultsFormat(N=4, satellite_position=True, satellite_velocity=True)
   result = simulate(satellite, environment, dynamics, state, solver, resultsformat=fmt)
   sat = result.satellites["sat_000"]
   position_m = sat.satellite_position
   speed_m_s = (sat.satellite_velocity**2).sum(axis=1)**0.5
   utc_jd = result.epoch_jd + sat.times_s / 86400.0

Reading the arrays
------------------

``SimulationResult`` stores the backend, recording interval ``N``, initial
UTC Julian date ``epoch_jd`` and a dictionary of ``SatelliteResult`` objects
keyed by ``sat_000``, ``sat_001`` and so on. Use ``result.save(path)`` and
``SimulationResult.load(path)`` to write and read HDF5 results.

Each satellite has a one-dimensional ``times_s`` array of elapsed seconds.
The first row is at zero. With ``dt=0.25``, ``N=4`` and ``tf=2.5``, the
returned times are 0, 1 and 2 seconds. Only full recording intervals count.
The recording clock is independent of the sensor and controller clock
set by ``ADCSSubsystem.N``.

With coupled DOP853, a row inside an accepted step uses dense output.
Changing the output stride leaves the integration schedule unchanged. See
:ref:`dop853-recording` for step limits and a convergence check.

* ``sat.fields`` maps each recorded name to a two-dimensional array with
  one row per time. A scalar has one column. For example, use
  ``sat.eclipse_state[:, 0]`` for a one-dimensional illumination history.
* A known field omitted from the run reads as ``None`` through its attribute.
  A requested sensor type with no installed devices has zero columns.
* A recorded array can contain ``NaN`` on individual rows. Sensor and
  estimate samples are taken on ADCS ticks. A row between ticks has no
  fresh sample. Disabled sensors, occlusions, readings outside a field
  of view and unavailable estimates can also leave missing values.
  Choose a recording interval divisible by ``ADCSSubsystem.N`` to align
  every row with a sensor tick.

Field descriptions in HDF5
--------------------------

Each sample dataset carries text attributes for ``unit`` and ``frame``.
For example, ``satellite_position`` has unit ``m`` and frame ``GCRF``.
Quaternion datasets also give ``quaternion_order``. A spacecraft attitude
maps inertial coordinates to body axes. A star tracker maps them to its
own mounted axes. Both use scalar-first Hamilton order.

.. code-block:: python

   import h5py

   result.save("orbit.h5")
   with h5py.File("orbit.h5") as file:
       for name in ("times_s", "satellite_position", "satellite_attitude"):
           print(name, dict(file["sat_000"][name].attrs))

The unit ``1`` means dimensionless and the frame ``none`` means no spatial
axes apply. Fields combining several quantities describe their components
or how the units depend on the measurement. The tables below give the
column order. For example, each GNSS receiver records three positions
in metres and three velocities in metres per second.

Monte Carlo files use the same attributes under each run, for example
``run_000/sat_000/satellite_rate``. Older files without these attributes
still load. In Python, ``ResultsFormat.field_specs["satellite_rate"].unit``
gives ``"rad/s"`` even before a run. The read-only table lives in
``GenADCS/backends/shared/simulationresult/field_specs.py``. When adding
a field, include its description there and append its Boolean option to
``ResultsFormat`` to preserve existing positional calls.

State and environment
---------------------

Inertial vectors use geocentric GCRF axes. Quaternions use scalar-first
Hamilton order ``[w, x, y, z]``. Vectors have three columns in x, y, z order
unless stated otherwise.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Field
     - Meaning and units
   * - ``satellite_attitude``
     - Unit quaternion rotating inertial components into body axes.
   * - ``satellite_rate``
     - Body angular velocity relative to inertial space, in body axes (rad/s).
   * - ``satellite_wheel_momenta``
     - Signed rotor momentum relative to the body, one column per wheel
       in installation order (N m s).
   * - ``satellite_position``, ``satellite_velocity``
     - Inertial position (m) and velocity (m/s).
   * - ``relative_earth_vector``, ``relative_sun_vector``
     - Displacements from the spacecraft to each body's centre in
       inertial axes (m). Their lengths give the distances.
   * - ``eclipse_state``
     - Visible fraction of the solar disc, from 0 in umbra to 1 in full
       sunlight. At outer contact the discs just touch and the Sun is
       fully visible. At inner contact the larger disc contains the smaller
       one. This gives umbra when the body covers the Sun and an annular
       eclipse when a ring of sunlight remains. The OBC treats both
       annular and partially overlapping discs as penumbra.
   * - ``atmospheric_density``
     - Local mass density (kg/m³).
   * - ``relative_atmospheric_velocity``
     - Spacecraft velocity minus co-rotating atmosphere velocity,
       in inertial axes (m/s).
   * - ``magnetic_field``
     - Environmental magnetic flux density in inertial axes (T).

Forces and torques
------------------

Forces are inertial vectors in newtons. Torques are body-frame vectors
in N m. The diagnostics evaluate the selected models at each recorded
state. A missing force or torque model contributes zero.

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Field
     - Contribution
   * - ``gravity_force``
     - Central, two-body gravity.
   * - ``J2_force``, ``J3_force``, ``J4_force``, ``J5_force``, ``J6_force``
     - Separate zonal gravity contributions for each degree.
   * - ``lunisolar_force``
     - Third-body perturbation from the Moon and Sun.
   * - ``aerodynamic_force``, ``aerodynamic_torque``
     - Drag and its moment about the centre of mass.
   * - ``solar_radiation_force``, ``solar_radiation_torque``
     - Solar radiation pressure and its moment about the centre of mass.
   * - ``gravity_gradient_torque``, ``magnetic_torque``
     - Gravity-gradient torque and the torque of the residual magnetic dipole.
   * - ``body_fixed_force``, ``body_fixed_torque``
     - Sum of body-fixed forces rotated to inertial axes, and their
       moment about the centre of mass in body axes.
   * - ``disturbance_torque``
     - Sum of constant torque models, including their sampled noise.
   * - ``total_force``, ``total_torque``
     - Sums of the force and torque contributions in this table, including
       central gravity in the force sum. Both exclude actuators.

For example, a firing thruster can change the propagated velocity without
appearing in ``total_force``. In that case dividing this field by mass
omits the thruster acceleration. The controller fields below report commands.

Sensor readings
---------------

The ``_clean`` field omits sensor bias and random measurement noise. It still
uses the mounted sensor geometry and visibility rules. The ``_reading``
field gives the simulated measurement. For repeated sensors of one type,
concatenate the following blocks in their order in ``adcs.sensors``.
For example, the second gyroscope occupies columns ``3:6``.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Fields
     - Columns per device
   * - ``gyroscope_clean``, ``gyroscope_reading``
     - Three angular rates in sensor axes (rad/s).
   * - ``magnetometer_clean``, ``magnetometer_reading``
     - Three magnetic field components in sensor axes (T).
   * - ``accelerometer_clean``, ``accelerometer_reading``
     - Three specific-force components in sensor axes (m/s²).
   * - ``autonomous_star_tracker_clean``, ``autonomous_star_tracker_reading``
     - Four components of the inertial-to-tracker quaternion.
   * - ``coarse_sun_sensor_clean``, ``coarse_sun_sensor_reading``
     - One scalar response in the configured sensitivity units.
   * - ``fine_sun_sensor_clean``, ``fine_sun_sensor_reading``
     - Two Sun angles in sensor axes, atan2(x, z) and atan2(y, z) in radians.
   * - ``fine_earth_sensor_clean``, ``fine_earth_sensor_reading``
     - The same two angles for the direction to Earth's centre.
   * - ``gnss_clean``, ``gnss_reading``
     - Six inertial components, position (m) followed by velocity (m/s).
   * - ``wheel_speed_reading``
     - Signed encoder speed relative to the wheel housing (rad/s), one
       column per wheel in installation order. NaN between ADCS samples
       and for missing or disabled encoders. Compare with the physical
       momentum in ``satellite_wheel_momenta``. Encoder offsets are
       included in the readings and excluded from ``sensor_biases``.
   * - ``sensor_biases``
     - True bias of every sensor at the last ADCS tick, in
       ``satellite.adcs.sensors`` order and in the units of each bias
       argument. It follows ``LinearDrift`` and ``RandomWalkBias`` and
       leaves out scale-factor errors. A star tracker applies no bias, so
       its columns are zero. The columns are the number of bias
       components: 3 for a gyroscope, magnetometer, star tracker or
       accelerometer, 1 for a coarse Sun sensor, 2 for a fine Sun or Earth
       sensor and 6 for GNSS.

Estimates and filter diagnostics
--------------------------------

Matrices are flattened in row-major order. For example, use
``sat.estimated_orbit_covariance[i].reshape(6, 6)`` for sample ``i``.
Entry (j, k) of a covariance has the product of the two component units.
Diagnostic fields depend on the active estimator and the measurement it
processed. Unsupported diagnostics and unused columns can contain ``NaN``.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Field
     - Meaning and units
   * - ``estimated_attitude``, ``estimated_rate``
     - Estimated inertial-to-body quaternion and body rate (rad/s).
   * - ``estimated_attitude_covariance``, ``estimated_rate_covariance``
     - Two 3 × 3 blocks for body rotation error (rad²) and rate error
       ((rad/s)²).
   * - ``estimated_covariance``
     - Full attitude filter covariance. A six-state filter uses three
       rotation and three rate errors. The full quaternion EKF uses
       four quaternion and three rate components. Augmented filters
       append the enabled states. For a mode with an n × n covariance,
       reshape the first n² entries. Extra columns are padded with ``NaN``.
   * - ``estimated_sensor_biases``
     - Estimated bias components in sensor-list order and in the units of
       each reading. At least one augmented filter must have a sensor
       with an estimated bias in its own hardware model. In a constellation,
       every member needs an augmented filter. A member without estimated
       biases then records zero columns.
   * - ``estimated_inertia``
     - Six body inertia entries ``[Jxx, Jyy, Jzz, Jxy, Jxz, Jyz]`` (kg m²).
   * - ``estimated_residual_dipole``, ``estimated_external_torque``
     - Body-frame residual dipole (A m²) and external torque (N m).
   * - ``estimated_position``, ``estimated_velocity``, ``estimated_orbit_covariance``
     - Inertial position (m), velocity (m/s) and 6 × 6 covariance in
       position-then-velocity order.
   * - ``measurement_innovation``, ``measurement_residual``
     - Pre-update and post-update differences in the filter's measurement
       coordinates, with space for three components each.
   * - ``measurement_innovation_covariance``, ``kalman_gain``
     - The 3 × 3 innovation covariance and 6 × 3 gain diagnostics.
       Gain entries convert measurement errors to attitude and rate errors.
   * - ``normalized_innovation_squared``, ``normalized_estimation_error_squared``
     - Dimensionless squared errors weighted by the inverse innovation
       or estimation covariance, respectively.
   * - ``expected_reading_missing``
     - Consecutive missed ADCS ticks for each fine Sun or Earth sensor
       when the estimate predicts a reading. Resets to zero on receipt
       or when the sensor is no longer expected to see the target.
       A tick without an active estimator ends the streak. After
       re-enabling estimation, the first missed reading counts as one
       even if no output row was saved during the gap.
   * - ``skipped_measurements``
     - Running count, per sensor in ``satellite.adcs.sensors`` order, of
       finite readings that the attitude filter could not use because the
       innovation covariance was singular or the prediction was not finite.
       The count includes ticks between saved rows and continues when the
       estimator changes. NaN without a valid estimator update. One
       ``RuntimeWarning`` is raised at the first skip, whether or not this
       field is recorded.

Modes and commands
------------------

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Field
     - Meaning and units
   * - ``obc_mode``, ``adcs_mode``, ``adcs_goal``
     - Active on-board computer mode, ADCS mode and goal indices.
       Each is a single numeric column.
   * - ``goal_attitude``, ``goal_rate``
     - Requested inertial-to-body quaternion and target body rate (rad/s).
   * - ``feedforward_attitude``, ``feedforward_rate``, ``feedforward_torque``
     - Controller reference quaternion, body rate (rad/s) and feedforward
       body torque (N m).
   * - ``reference_torque``
     - Body torque requested before actuator allocation (N m).
   * - ``commanded_wheel_torque``, ``commanded_magnetic_dipole``
     - Signed body torque command per wheel (N m) and dipole command per
       magnetorquer (A m²) along the mounted axes. Commands are held
       between ADCS ticks. Saturation can limit the actual effect.

When neither a controller nor an ADCS or OBC state machine is configured,
requested goal, feedforward and reference fields contain ``NaN``. Wheel and
magnetic commands are zero, with one column per installed device. Thrusters
retain their configured enable flags.

API reference
-------------

Augmented attitude filter diagnostics
-------------------------------------

For an augmented MEKF, UKF or square-root UKF (SRUKF), request the following fields with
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

.. autoclass:: GenADCS.backends.shared.simulationresult.ResultsFormat()
   :no-members:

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
* With the split solver and ``ignore_thruster_force=True`` the thruster force
  does not act on the orbit, and ``thruster_force`` is zero. ``thruster_torque``
  still acts.
* Magnetorquer torque fields with a controller need an environment magnetic
  model; without one, ``simulate`` raises before integrating.
* Any field can be drawn with ``Subplot("environmental_torque")``.
  ``ForcePlot`` and ``TorquePlot`` draw the totals.

.. autofunction:: GenADCS.backends.shared.simulationresult.record.record_samples
