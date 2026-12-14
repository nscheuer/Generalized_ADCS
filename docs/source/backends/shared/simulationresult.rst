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
       sunlight. Partial eclipse gives a value between them.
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
     - Estimated bias components of selected sensors in sensor-list order,
       in the units of each reading.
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

API reference
-------------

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

.. autofunction:: GenADCS.backends.shared.simulationresult.record.record_samples
