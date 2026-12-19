# Attitude estimation

`AttitudeMEKF` owns a nominal scalar-first Hamilton quaternion (inertial to body),
body rates, and a 6×6 covariance in `[body attitude error, body rate error]`
coordinates. `AttitudeEKF` instead uses the seven-component state
`[q0, q1, q2, q3, wx, wy, wz]` and a 7×7 covariance. Its quaternion covariance
is projected onto the unit-quaternion tangent space after prediction and update.
Neither estimator includes a bias state: each subtracts the `bias` of the sensor
in its model satellite, which is zero unless `simulate` is given one. `AugmentedAttitudeMEKF`, `AugmentedAttitudeUKF`
and `AugmentedAttitudeSRUKF` add optional blocks to the state, and estimate the
bias of every sensor built with `estimate_bias=True` (they can also estimate
inertia, a residual magnetic dipole and an external torque). The unscented
filters `AttitudeSequentialUKF`, `AttitudeBatchedUKF` and
`AttitudeSequentialSRUKF` use the same 6-state error as the MEKF; see
`docs/source/backends/hardware/estimator.md` for all of them.
`AttitudeEstimator` validates initial arrays; the estimators run prediction and sensor correction in Numba kernels
selected by `estimator/runtime.py` inside the simulation loop.

Attach either estimator with `ADCSSubsystem(estimator=AttitudeMEKF(q0, w0, P0, acceleration_psd), sensors=[...])`
or `ADCSSubsystem(estimator=AttitudeEKF(q0, w0, P0, acceleration_psd), sensors=[...])`.
The estimator runs at each subsystem tick `N * dt`, starting with the initial
readings. Enable `estimated_attitude`, `estimated_rate`, and
`estimated_covariance` in `ResultsFormat` to record its output. Covariance is
flattened row-major into 36 columns for the MEKF and 49 columns for the EKF;
samples between subsystem ticks are NaN.

The body rate is a filter state, and mounted gyroscopes are measurements of it,
like any other sensor; the filters run without a gyroscope too. They correct
attitude from available autonomous star tracker, magnetometer, coarse/fine Sun,
and fine Earth sensor measurements. Magnetometer corrections compare the
measured body-frame field with the inertial magnetic field from the configured
environment model. A magnetometer therefore requires both an enabled sensor
and `environment.magnetic_field`; merely configuring a field model does not
enable magnetic corrections. Optical direction measurements likewise use
inertial references from the environment. Disabled or unavailable readings are
skipped. `AttitudeMEKF` and `AttitudeEKF` subtract each sensor's assumed
bias; the augmented filters estimate it for sensors built with
`estimate_bias=True`.
By default (`propagation="dynamics"`) the plain and augmented filters propagate
the mean with normalized RK4 of Euler's equations for the estimator model: the
estimator inertia (`inertia`, default the satellite's), the wheel torques and
magnetorquer dipoles commanded at the previous control update, the selected
wheel momentum (measured speed times assumed rotor inertia or ideal momentum), and the disturbance torques listed in `disturbance_torques`
(default none). The EKF and MEKFs propagate the covariance with the exact
derivative of that RK4 step; the UKFs propagate sigma points over the state.
Every filter adds the Van Loan discretization of `acceleration_psd` on the
left-error Jacobian at the prior mean, and the actuator command noise
(`control_noise`, default each actuator's `noise`) held over the step, through
the exact derivative of the RK4 step with respect to the commands.
`propagation="constant_rate"` keeps the earlier model, constant body rate with
white angular acceleration, for plain filters and augmented filters estimating
only biases. `process_model.py` holds the model. `augmented_process.py` substitutes
estimated inertia or dipole, adds estimated residual torque, and uses measured
wheel impulse with full inertia when estimating physical parameters.
The options belong to each estimator object: every entry of the estimator
table, including each ADCS mode's estimator, predicts with its own model.
The recursive filters start from the attitude and rate the caller supplies.
To start from measurements, use `AttitudeQUEST.resolve` or
`AttitudeTRIAD.resolve` for the initial quaternion, or begin in a mode with
`AttitudeQUEST` or `AttitudeTRIAD` and switch to the filter, which carries the
estimate over (see below). From wide priors every filter reports too small a
covariance, and EKF or MEKF runs that start near 180° off can lock up on a
wrong attitude; the "Overconfidence from wide priors" section of
`docs/source/backends/hardware/estimator.md` gives the measured figures.

A coarse Sun sensor reading is clipped: zero in the dark, the saturation value
above it. `AttitudeEKF`, `AttitudeMEKF` and the three unscented estimators use
the moments of the clipped reading (`censored_measurement.py`), so a reading at
a limit means "at or beyond the limit" and the gain fades with the probability
that the sensor is unclipped. A reading more than 8.5 standard deviations from
both limits is used exactly as before. One reading never moves the estimate
further than the plain Kalman update on the unclipped cosine would, and the
spread of the cosine is capped at that of an unknown attitude, which keeps a
prior near 1 rad from diverging. The augmented estimators do not have this
step.

A fine Sun or fine Earth sensor returns no reading while its target is outside
the field of view. `AttitudeSequentialUKF` and `AttitudeSequentialSRUKF` skip
it by default. With `fine_sensor_no_reading_update=True` they use the silence
as "target outside the field of view" (a non-detection update): the angle from
the nearest side of the field of view to the target is conditioned on being
positive, with the moments of the truncated normal distribution
(`non_detection_moments`). The Sun sensor is used this way only while the Sun
is not eclipsed. This keeps the estimate consistent with the silence; it does
not recover a lost filter on its own.

`AttitudeQUEST` and `AttitudeTRIAD` are the non-recursive determinations: they
re-resolve attitude from one frame of vector observations at every tick instead
of propagating a state, and are cheap enough for compute-constrained operation
such as safe mode. Each direction is weighted by its sensor's noise, and the
Shuster-Oh covariance of the body-frame error is recorded (NaN on ticks
without a solution). Attach them like any other
estimator, or select them per state machine mode with
`ADCSMode(name=..., estimator=AttitudeQUEST())` — a mode change switches the
estimator on that tick and carries the live estimate into it through the named
blocks of `handoff.py` (unless `reset_estimator=True` is set on the mode);
blocks with a non-finite covariance, such as a determination without a
solution, keep the new estimator's prior, and so does the rate block when
leaving a determination (it has no rate covariance). Plain, EKF and augmented estimators
can share one state machine. Offline, `AttitudeQUEST.resolve` and `AttitudeTRIAD.resolve` return a
quaternion that warm-starts a recursive filter.

`AttitudeREQUEST(rho=1.0)` is recursive QUEST (REQUEST, Bar-Itzhack 1996):
QUEST with a memory. It keeps the attitude profile matrix of QUEST from tick to
tick, turns it with the gyroscope rate, fades it by `rho` and adds the new
directions, so directions measured at different ticks add up (a magnetometer
alone resolves the attitude once its field has turned along the orbit). It
records `F^-1 U F^-1` in the attitude block, NaN while the attitude is not
resolved, and its memory starts empty whenever a mode switches to it; see
`attitude_determination.py` and `docs/source/backends/hardware/estimator.md`.

`handoff.py` defines `AttitudeEstimate`, the exchange format between
estimators: a quaternion plus named blocks (`attitude`, `rate`,
`sensor_bias:<i>`, `inertia`, `residual_dipole`, `external_torque`) with one
joint covariance. Manual export and import apply to recursive filters.
QUEST and TRIAD participate in automatic mode changes and use `resolve`
for offline initialization. `estimator.export_estimate()` returns the configured
estimate, and `estimator.import_estimate(estimate)` returns a copy started
from it plus a report of the copied, kept and dropped blocks. The attitude
block uses the MEKF left rotation-vector error; `AttitudeEKF` converts at the
mean. The compiled kernels `export_estimate_arrays` and
`import_estimate_arrays` apply the same rules to plain arrays.
