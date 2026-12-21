# Attitude Estimator

To supply your own update function, see the [custom estimator guide](custom_estimator.md).
Use `CustomEstimator.from_python` for ordinary Python or `CustomEstimator` for
a Numba-compatible update. The filters below are the built-in implementations.

Attitude estimators fuse gyroscope, magnetometer, Sun sensor, star tracker, and Earth sensor measurements to estimate the attitude quaternion $\hat{\mathbf{q}}$ (scalar first, Hamilton product, mapping inertial vectors into the body frame) and the body rate $\hat{\boldsymbol{\omega}}$. The kinematics are

$$\dot{\mathbf{q}} = -\frac{1}{2} \begin{bmatrix} 0 \\ \boldsymbol{\omega} \end{bmatrix} \otimes \mathbf{q}.$$

The rate is a filter state and the gyroscope is a measurement of it, like any other sensor; there is no gyro-driven propagation.

Between sensor samples the plain and augmented filters (`AttitudeEKF`, `AttitudeMEKF`, `AttitudeSequentialUKF`, `AttitudeBatchedUKF`, `AttitudeSequentialSRUKF` and their augmented variants) propagate with one of two models, chosen by the `propagation` argument:

- `"dynamics"` (default, as in v0.2.2) integrates Euler's equations with normalized RK4,

  $$\dot{\boldsymbol{\omega}} = \mathbf{J}_\text{bus}^{-1}\left(\boldsymbol{\tau} - \boldsymbol{\omega} \times (\mathbf{J}\boldsymbol{\omega} + \textstyle\sum_i \mathbf{a}_i h_i)\right), \qquad \dot h_i = -u_i - J_{r,i}\,\mathbf{a}_i \cdot \dot{\boldsymbol{\omega}},$$

  where $\mathbf{J}$ is the estimator inertia (`inertia`, default the satellite's), $\mathbf{J}_\text{bus}$ is $\mathbf{J}$ without the wheel rotors' spin-axis terms, $h_i$ the selected wheel momentum (encoder speed times assumed rotor inertia or explicit ideal momentum), and $\boldsymbol{\tau}$ the wheel torques and magnetorquer dipoles commanded at the previous control update plus the disturbance torques listed in `disturbance_torques` (`"gravity_gradient"`, `"residual_dipole"`, `"drag"`, `"srp"`, `"thruster"`; default none). The disturbances use the predictor's hardware model and any explicitly supplied fixed magnetic moment. The EKF and the MEKFs propagate the covariance with the exact derivative of this RK4 step; the UKFs propagate sigma points over the state. Every filter adds the same process noise: Van Loan's discretization of $\mathbf{Q}_c = \operatorname{blkdiag}(\mathbf{0}, \texttt{acceleration\_psd})$ on the left-error Jacobian $\mathbf{F}$ at the prior mean, plus the held actuator-noise term $\boldsymbol{\Gamma}\mathbf{Q}_u\boldsymbol{\Gamma}^T$ with $\mathbf{Q}_u$ from `control_noise` (default each actuator's `noise`). $\boldsymbol{\Gamma} = \partial\mathbf{x}_{k+1}/\partial\mathbf{u}$ is the exact derivative of the RK4 step of the prior mean with respect to the held commands, through every stage and substep.
- `"constant_rate"` assumes a constant body rate with white angular acceleration of spectral density `acceleration_psd`, so the nominal state propagates as $\hat{\mathbf{q}}_{k+1} = \operatorname{Exp}(-\hat{\boldsymbol{\omega}}\,\Delta t) \otimes \hat{\mathbf{q}}_k$.

By default the estimator inherits the simulated satellite's inertia. For
each satellite, simulation preparation checks that the two triangles of
`geometry.inertia` agree within `numpy.allclose` tolerance and averages
each mirrored pair. Both the plant and a filter inheriting its inertia use
that symmetric tensor. The input geometry stays unchanged.

To study model error, supply a separate `model_satellite` or select a
satellite for one filter with `estimator_models`. Its inertia is prepared
independently. For example, the simulated satellite can have
$J_{xx}=0.10$ kg m² while the filter assumes $0.12$ kg m². An explicit
`inertia=` on the filter takes priority over its satellite.

For an explicit `inertia=`, the plain filters accept a finite $3\times3$ inertia tensor in kg m² when
$\|J-J^T\|_F \le 10^{-8}\|J\|_F$. They average the two triangles and require
the resulting tensor to be positive definite. To reject singular matrices
despite roundoff, each squared Cholesky diagonal must exceed
$192\epsilon$ times the corresponding inertia diagonal, where $\epsilon$
is double-precision machine epsilon. The stored `inertia` and the
dynamics use that same symmetric tensor. The bus inertia after subtracting
the wheel rotors' spin-axis terms must also be positive definite.

An actuator change at a sensor tick affects the **next** interval.
The filter applies the previous wheel torque, rod dipole and any modeled
thruster torque up to the change. If a wheel runs for 1 s and is then
disabled, a prediction from 0 to 2.5 s includes 1 s of acceleration and
1.5 s of coasting. Disabling it at 2.5 s preserves all 2.5 s of torque.
Only the reading at 2.5 s corrects that prediction. Between sensor ticks
the OBC sees the last sampled estimate.

An attitude estimator that needs an orbit can wait for a configured
navigation estimator's first fix under either missing-input policy.
With no navigation source, the default policy raises when an orbit is
required. Independent consumers still check their own inputs.

At the first fix the filter can propagate across a constant command.
For example, after four missed 0.25 s intervals it predicts once over 1 s
using the new orbit. A cutoff exactly at the fix preserves the whole burn.

A fix cannot provide the orbit at an earlier maneuver boundary. When
changing commands prevent replay during the initial wait, the filter
uses its prior mean and covariance at the fix and immediately corrects
them with that sample's measurements. It skips the motion during the
wait and never copies the simulated attitude or rate. Choose a prior
and covariance that cover the state expected at acquisition, or supply
an orbit prior for prediction from the start.

Once an attitude estimator has run, losing input history instead leaves
the estimate unavailable until a reset with a usable prior or fresh
attitude determination. The first-fix rule cannot clear a numerical fault.

When a predictor requests drag or solar radiation pressure, `simulate()` and `simulate_constellation()` check its environment even if the plant omits the torque. Supply a built-in `NRLMSISE00` or `SMADAtmosphere` for drag and `DE421` for `"srp"`. Compiled estimators cannot call overridden methods, so `simulate()` rejects a subclass of a built-in estimator; use `CustomEstimator` on the Python backend instead.

The `"drag"` predictor uses the projected area of the satellite panels and the configured atmospheric density. It honors custom SMAD tables and the pinned or recorded indices of NRLMSISE-00. When only the estimator models drag and the simulation has no atmosphere, the predictor uses NRLMSISE-00 with F10.7 and F10.7A at 150 sfu and Ap at 4. The `"residual_dipole"` predictor uses the selected magnetic field (IGRF-14, CHAOS-8 or WMM2025) even without a magnetometer.

(fixed-magnetic-moment)=
## Predicting a fixed magnetic moment

A dynamics filter that includes `"residual_dipole"` in `disturbance_torques`
needs an assumed body-frame moment in A m². Supplying a satellite alone
selects its hardware. The plant's magnetic moment belongs to the dynamics.
Choose the filter's value before starting the run.

```python
from GenADCS import simulate, with_model_dipole

# Keep the assumed moment fixed while varying the plant's dynamics.
model = with_model_dipole(design, [0.015, -0.006, 0.0])
run = simulate(satellite, environment, dynamics, state, solver, model_satellite=model)
```

Use `with_model_dipole(design, dynamics)` to copy the configured
`StaticResidualDipoleModel` at setup time, or zero if absent. Use
`with_model_dipole(satellite, dynamics)` when the filter knows the actual
hardware and its static moment.
A per-filter `estimator_models` entry replaces the whole model, including
the moment. Supply a wrapped model for each override that needs one.
A missing fixed moment raises `ValueError` before integration.

An augmented filter with `estimate_residual_dipole=True` predicts from
its dipole state. It needs no fixed moment. Constant-rate filters and
filters that omit this torque also need no fixed moment. Each filter's
explicit moment is recorded with its hardware model. See {ref}`replaying a model satellite <model-satellite-replay>`.

## Other prediction settings

With `"gravity_gradient"` enabled, each evaluated position must have a
nonzero radius. The estimator linearly interpolates position between ticks,
so an RK4 stage can sample the centre even when both endpoints are valid.
This raises `ValueError` in Python. Omit the term from `disturbance_torques`
when no position is available.

**Migration for direct Rust callers.** In the attitude estimator's
`process_model` module, `body_torque`, `rates`, `rk4_step`, `propagate`,
`propagate_steps` and `error_jacobians` now return `Result<T, &'static str>`.
Handle the error or propagate it before unpacking the original value,
for example `let (q, w) = propagate(q, w, &model, &inputs, dt)?;`.
The filters already return a `Result` and keep their signatures.

All three augmented filters accept the same `propagation`, `inertia`,
`disturbance_torques` and `control_noise` settings in `simulate()`. Adding
a sensor bias alone preserves the rigid-body prediction by default.
Use `propagation="constant_rate"` to match the earlier bias-only model.

Estimating inertia, residual dipole or external torque requires `"dynamics"`.
Each estimated inertia or residual dipole replaces the corresponding fixed
value, including when `"residual_dipole"` is also listed. An external torque
state represents the remaining body torque **after** the selected disturbances.
The MEKF includes derivatives with respect to these parameters in its transition
matrix. The UKF and SRUKF use each sigma point's own parameters. The random
walks add their independent variances at the end of each prediction span.

For dynamics prediction with wheels, `wheel_momentum="measured"` requires
an enabled [speed sensor](actuators.md) on every wheel. The filter uses
the sampled momentum as an input. It does not automatically increase its
covariance to account for encoder errors. When estimating inertia, residual
dipole or external torque with wheels, choose `wheel_momentum="ideal"`.
Setup rejects measured inputs for these filters because differencing noisy
readings would introduce correlated torque errors.

When estimating any of those three quantities, the filter uses the observed
wheel impulse so a motor at a limit cannot masquerade as an unknown disturbance.
For the assumed wheel axis $\mathbf{a}_i$ and the simulated momentum $h_i$
relative to the body, it uses full inertia with average reaction torque
$-\sum_i \mathbf{a}_i (h_{i,k} - h_{i,k-1}) / \Delta t$.
This torque includes the effect of body acceleration on relative wheel speed. The first sample records the starting momenta. A wheel that fills between samples contributes the impulse it delivered before reaching its limit. A wheel held at the limit for the entire interval contributes zero. Averaging preserves the impulse but approximates the attitude change when the torque varies within the interval.

Replay restores the predictor settings stored for each filter. Low-level
standalone helpers continue to accept caller-supplied torque and momentum.

The augmented filters record `normalized_estimation_error_squared` from the six attitude and rate components and the corresponding covariance block. Their innovation, gain and residual describe the last accepted measurement at that update. Without an accepted measurement these fields remain NaN.

For the Kalman filters, NEES is the squared length of the whitened six-component
attitude and rate error. The EKF first projects its quaternion covariance into
the three attitude error coordinates. A singular covariance in the six physical
coordinates makes the score unavailable (NaN). As in the innovation solve, each
Cholesky pivot before taking its square root must exceed $10^{-12}$ times the
corresponding original variance. This relative test allows very small, well
conditioned variances. Recording NEES leaves the filter state and covariance
unchanged.

The process model belongs to the estimator, not to the run: every estimator, including each ADCS mode's, carries its own propagation mode, inertia, disturbance torques and control noise, and its covariance prediction uses that model. When the state machine switches to another estimator, the new estimator's model takes over and starts without remembered inputs, so its first prediction uses the current inputs at both ends of the step.

- `AttitudeEKF` estimates the quaternion directly, with a 7×7 covariance over `[q, ω]`.
- `AttitudeMEKF` keeps a 6×6 covariance over a left (body-frame) attitude error $\delta\boldsymbol{\theta}$ and the rate error. Each update uses the Joseph form $\mathbf{P}^+ = (\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}(\mathbf{I} - \mathbf{K}\mathbf{H})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T$, folds the error into the quaternion, $\hat{\mathbf{q}} \leftarrow \operatorname{Exp}(\delta\boldsymbol{\theta}) \otimes \hat{\mathbf{q}}$, and resets the covariance with $\boldsymbol{\Gamma} = \mathbf{I} + \frac{1}{2}[\delta\boldsymbol{\theta}\times]$ on the attitude block. The equations are in the {doc}`Extended Kalman Filter lesson <../../learning_adcs/extended_kalman_filter>`. This first-order reset enlarges the covariance when single corrections approach 1 rad, as can happen with `propagation="constant_rate"` and long estimator steps under actuator torque; `simulate()` warns at setup in that case (see {doc}`filter_selection`).
- `AugmentedAttitudeMEKF`, `AugmentedAttitudeUKF` and `AugmentedAttitudeSRUKF` append optional blocks to that state, in this order: sensor biases (for each sensor with `estimate_bias=True`), the six inertia parameters, a body-frame residual magnetic dipole, and a body-frame external torque. Each block is a random walk with its own spectral density.

The magnetic field, Sun and Earth reference models use the {doc}`selected orbit <orbit_estimator>`. With `OnboardInputs(orbit="estimated")` the models require an onboard navigation solution. The physical sensors still sample the simulated environment.

## Overconfidence from wide priors

Every filter here reports too small a covariance while it acquires from a
wide prior, and the EKF and MEKF most. In a review run on all three
backends (gyroscope, magnetometer and six fine Sun sensors; initial
attitude standard deviations of 90° or more; 20 seeds for each of three
priors; 300 s), the median six-state NEES over the first 10 s was
$5 \times 10^4$ to $7 \times 10^4$ for the MEKF and EKF and about
$1.2 \times 10^3$ for the unscented filters, where a consistent filter
averages 6. Runs that started 178–179° from the truth could lock up:
2 of 180 MEKF runs and 3 of 180 EKF runs never converged in 300 s, ending
21–90° off while reporting standard deviations of millidegrees (NEES about
$10^6$). From about 179° the UKF often ended a few degrees off with a
standard deviation near 0.01°. With a star tracker, the MEKF and UKF
converged at the first update from any prior up to 180°. These numbers come
from the 3.0 review code of December 2026 and that sensor set.

A small reported covariance after acquisition from a wide prior is therefore
not evidence of a correct attitude. Start the filter from QUEST or TRIAD
(see the non-recursive determination section below), and check
NEES against truth in simulation for the initial errors you expect.

## Unscented filters

`AttitudeSequentialUKF`, `AttitudeBatchedUKF`, `AttitudeSequentialSRUKF` and the augmented UKFs use the same left-multiplicative rotation-vector error as the MEKF. They use the exact derivative of the reset map for corrections of any size. The attitude block is transported with the left Jacobian of SO(3),

$$\boldsymbol{\Gamma} = \mathbf{J}_l(\delta\boldsymbol{\theta}) = \mathbf{I} + \frac{1 - \cos\theta}{\theta^2}[\delta\boldsymbol{\theta}\times] + \frac{\theta - \sin\theta}{\theta^3}[\delta\boldsymbol{\theta}\times]^2, \quad \theta = \lVert\delta\boldsymbol{\theta}\rVert,$$

because with $\mathbf{q} = \operatorname{Exp}(\mathbf{e}) \otimes \hat{\mathbf{q}}$ and the estimate moved by $\operatorname{Exp}(\delta\boldsymbol{\theta})$, the error about the new estimate is $\mathbf{J}_l(\delta\boldsymbol{\theta})(\mathbf{e} - \delta\boldsymbol{\theta})$ to first order in $\mathbf{e} - \delta\boldsymbol{\theta}$. The MEKF's $\mathbf{I} + \frac{1}{2}[\delta\boldsymbol{\theta}\times]$ is the first-order form of this; on an isotropic covariance it scales the variance across the update by $1 + \theta^2/4$, where the exact factor is $\sin^2(\theta/2) / (\theta/2)^2$ (1.06 against 0.98 at 0.5 rad, 1.36 against 0.89 at 1.2 rad).

The Jacobian is exact as a derivative at the applied correction. Transporting
a covariance with it is still a local approximation for a distribution of
finite width. For a joint state use $G=\operatorname{diag}(J_l,I)$ and
$P^+=G P_{\rm raw} G^T$ so that correlations with rate and biases move too.
The reset leaves the current estimate unchanged. Later measurements, including
a second fine sensor at the same tick, use the transported covariance and
can produce different estimates.

:::{warning}
**Check acquisition separately from tracking.** With a broad initial
covariance a fine-sensor update can turn the estimate by 90° or more. The
sigma points do not describe the two angles over that range, and the
covariance after such an update is too small before any reset is applied.
The reset changes coordinates only after the correction. The first-order
form enlarged the covariance after a large correction and so hid part of
this. The exact reset removes that inflation. The sequential UKF and SRUKF
and the augmented UKF and SRUKF therefore underweight fine-sensor updates by
default (`fine_sensor_underweighting=True`), which reduces the gain of those
updates. Pass `fine_sensor_underweighting=False` for the plain unscented
update. The augmented filters build the term from the attitude rows of their
sigma points. A fine-sensor bias adds to the angles, so the bias, inertia,
dipole and torque rows add no curvature.

The Python sequential UKF regression test covers 20 runs from a 1 rad prior with
gyro, fine Sun and fine Earth sensor, targets 35° to 58° off boresight. With
underweighting (the default) 17 runs are below 1° within 6 ticks and the
others after 16, 46 and 214 ticks. Without it 17 are below 1° within 5 ticks,
then 57, 88 and 254. In a separate run that starts 160° off (seed 58), the
sequential UKF and SRUKF first get below 1° at tick 4 by default and at tick
105 without underweighting. At tick 30 the default attitude error is 0.096°
and the six-state normalized estimation error squared (NEES) is 12.2.
Without underweighting those values are 39.7° and about 6.2 million, and the
error falls to 0.13° by tick 150. These measurements apply to this sensor
geometry, noise sequence and initial covariance. Underweighting does not
remove the slow tail.

The augmented UKF and SRUKF give the same values on all three backends. On
seed 58 they first get below 1° at tick 4 by default, with 0.085° and a NEES
of 10.6 at tick 30. Without underweighting they need 69 ticks and are 7.2° off
with a NEES of about 95,000 at tick 30. Over the 20 off-boresight runs, all 20
are below 1° by tick 29 by default. Without underweighting one run takes more
than 300 ticks, and four runs instead of three are above the 99% NEES bound at
tick 30. A run that also estimates the gyro bias and a fine Sun sensor bias
gives bias errors and bias NEES within a few percent of the run without
underweighting.

Direct initialization from a quaternion and covariance remains supported.
With two reliable, well-separated directions, consider QUEST or TRIAD for
the initial attitude. Start the recursive filter on fresh readings to avoid
counting the same observations twice. With one direction, retain uncertainty
about rotation around it. Check recovery and reported uncertainty with the
initial errors and sensor geometry you expect in operation.
:::

For an $n$-dimensional error state they draw $2n + 1$ sigma points $\hat{\mathbf{x}} \pm \gamma\,\mathbf{S}_i$ from the Cholesky factor $\mathbf{S}$ of $\mathbf{P}$, with

$$\lambda = \alpha^2 (n + \kappa) - n, \quad \gamma = \sqrt{n + \lambda}, \quad w^m_0 = \frac{\lambda}{n + \lambda}, \quad w^c_0 = w^m_0 + 1 - \alpha^2 + \beta, \quad w^m_i = w^c_i = \frac{1}{2(n + \lambda)}.$$

The defaults are $\alpha=1$ and $\beta=2$. Six-state sequential, square-root
and batched filters default to $\kappa=0$. The augmented UKF and SRUKF use
$3-n$ when given `kappa=None`, including when no extra blocks are enabled.
An explicit value overrides the default.
Keeping $\kappa=0$ for the six-state filters is deliberate, and it costs
consistency during acquisition. In a review run that acquired from a 45°
error with a gyroscope and a magnetometer, the default was the least
consistent of eight tunings: mean NEES 30.5, against 6.9 with $\kappa=-3$
and 7.2 with $\alpha=0.5$, and 11.2% of the time above the $\chi^2$ bound
instead of 1.9%. The steady-state accuracy was the same. For wide priors,
try `kappa=-3.0` or `alpha=0.5`; both make the central weight negative, so
check that the covariance stays positive definite.

With $\alpha=1$ and $\kappa=3-n$, $\gamma=\sqrt{3}$ and every off-centre
weight is $1/6$. In standardized coordinates the two points on each axis
reproduce the Gaussian fourth moment $2(\sqrt{3})^4/6=3$. The same points
give zero for mixed fourth moments $E[x_i^2 x_j^2]$ with $i\ne j$, where
independent standard Gaussians give one. This motivates the tuning. Accuracy still depends on the nonlinear sensor model. See Julier and Uhlmann,
[Unscented Filtering and Nonlinear Estimation, Appendix II](https://www.cs.ubc.ca/~murphyk/Papers/Julier_Uhlmann_mar04.pdf).

For the augmented default, $w_0^m=1-n/3$ and $w_0^c=3-n/3$. With twelve
states these are $-3$ and $-1$. The square-root filter handles negative
covariance weight by a Cholesky downdate. Check the resulting covariance
when using broad priors or custom parameters.

### Tuning for acquisition

The augmented default keeps the nominal distance of a sigma point independent
of how many bias or dynamics states are added. Setting `kappa=0.0` restores
the previous tuning. Compare the two with the same initial errors and
measurements. In the twelve-state turning-reference test, both filters
estimate gyroscope and magnetometer biases with a 0.4 rad prior. The field
rotates about the inertial y axis at 0.01 rad/s. After 120 one-second samples
the attitude errors for seed 418 were 0.74° with $\kappa=-9$ and 0.84°
with $\kappa=0$. This example tests the state and both bias estimates
against known truth. Different priors and viewing geometries can change
the ranking.

See `test_ukf_default_tuning.py` in the conformance estimator tests for the
paired run, an independent single-update reference and a test of covariance
and state agreement between both implementations during acquisition.

### Limiting the rotation spread

The attitude part of a sigma point uses a rotation vector. Its angle $\theta$
is measured in radians. The vector part of the error quaternion has norm
$\sin(\theta/2)$ on the principal branch. Keeping that norm at or below 0.95
leaves a margin before the half-turn where the rotation vector changes branch.

To stay in the local chart let $c=2\arcsin(0.95)$ and $m=\max_i\|\mathbf S_{1:3,i}\|$,
the largest norm of the first three entries of a factor column. When
$\alpha\sqrt{n+\kappa}\,m>c$, use

$$\alpha_{\rm eff}=\frac{c}{m\sqrt{n+\kappa}}$$

for this set of points and recompute **all** weights with that value.
Otherwise use the requested $\alpha$. This does not change the stored
tuning. For each column, the two points at offsets $\pm\gamma\mathbf S_i$
contribute $2(1/(2\gamma^2))\gamma^2\mathbf S_i\mathbf S_i^T$ to the
covariance. Together they reproduce $P$, including correlations with
the other states. Shortening only individual rotations while keeping the
original weights would shrink the prior before any observation.

- The **sequential** UKF processes one sensor at a time and regenerates the sigma points from the updated covariance before each sensor. The cost grows with the number of sensors. The result depends on the sensor order. The effect is small once the attitude is known: with a fine Sun sensor and an attitude uncertainty of 0.02 rad, changing the order moved the estimate by about 0.4 standard deviations. At 0.2 rad it was about 4, and more than 30 in the worst of 60 trials. List the magnetometer before the fine Sun sensor, which kept the covariance consistent in these tests. With a large initial uncertainty, start from TRIAD or QUEST instead of relying on the order.
- The **batched** UKF stacks the valid gyroscope, magnetometer, star tracker and coarse Sun sensor readings of a sample into one update. The innovation covariance has $m$ rows and $m$ columns for $m$ accepted measurement components. When it is singular, sensor order can affect which blocks are kept. Fine Sun and fine Earth sensors are then applied one at a time, in sensor order, each with sigma points drawn again from the estimate so far, exactly as in the sequential UKF: their two angles are far from linear over a wide prior, and stacking them on the prior sigma points made the filter overconfident.
- The **square-root** UKF is sequential, but propagates and updates the Cholesky factor directly (QR decompositions and rank-1 updates), which keeps the covariance positive definite in poorly conditioned cases.

The six-state batched UKF in Rust no longer has a 256-component limit. During a simulation each sampler reuses its own storage, which grows with the largest stack it has seen. Memory for the dense innovation covariance and its factor grows quadratically with the number of components, and factoring it takes cubic time. For many simultaneous sensors, consider the sequential UKF. The stacked normalized innovation squared (NIS) uses all accepted components, while the diagnostic vectors show only the first three. If a fine sensor updates afterwards, the diagnostics describe the last update.

The filters' measurement models (sensor mounting, misalignment, known bias and noise $\mathbf{R}$), their nominal inertia (unless `inertia=` is given), the actuators' default `control_noise` and the actuator axes they use for commands and wheel momenta come from the estimator's own {ref}`model satellite <model-satellite>` when `simulate` is given one, and from the satellite itself otherwise. Without a model an estimator knows each sensor's nominal `orientation` but not its errors: it assumes zero misalignment and zero bias, while the simulated readings keep both. An augmented filter starts its bias estimates at `initial_sensor_bias` (default zero). To give the filters the true misalignment and the true bias at the start of the run, as a perfect calibration would, pass `model_satellite=satellite`.

All filters skip readings that are unavailable: a NaN reading (for example a Sun sensor in eclipse or a direction outside a fine sensor's field of view) or a reading from a disabled sensor.

A star tracker reading of `[0, 0, 0, 0]` has no attitude. The Kalman filters skip that reading and still process the other sensors at the same tick. A zero scalar component alone is valid for a half turn.

A fine Sun or fine Earth sensor reading that is finite is always used by the UKFs (sequential, batched, square-root and augmented): the reading is the gate, and their sigma points are not tested against the field of view. A sensor with a finite reading that still cannot be used (a predicted measurement that is not finite, or a singular innovation covariance) is skipped and counted (see below).

## Gyroscope and magnetometer limits

A reading of +250°/s from a gyro with a ±250°/s range means that its
**noisy, biased signal** reached at least +250°/s. The spacecraft could be
turning more slowly or much faster. In sensor coordinates the simulation uses

$$
u = h(x) + b + v, \qquad v\sim\mathcal N(0,R), \qquad
y_i = \min(L,\max(-L,u_i)).
$$

Here $h$ includes the mounting rotation, $b$ is the current sensor bias and
$L$ is the component limit. The gyro measures angular rate. The magnetometer
measures the rotated local magnetic field. Neither device subtracts the
simulated bias from the reported reading. A filter uses its own calibration
or, for an augmented filter with `estimate_bias=True` on the device, its
bias state. Bias uncertainty then contributes to the innovation covariance.

For example, take a rate of 249°/s, a bias of +1°/s and Gaussian noise with
standard deviation 1°/s. Half the samples hit the upper limit. Ignoring the
distant lower limit, the mean reading is $250-1/\sqrt{2\pi}$, about
249.60°/s. Subtracting even a perfectly known bias afterwards gives
248.60°/s. The missing positive fluctuations explain the remaining error.

Set `saturation_policy` on each attitude Kalman filter. It applies to both
devices in a simulation. A component at or beyond the filter's modeled
limit counts as saturated. If the actual sensor range is narrower than
the modeled range, the filter can miss a saturation.

| Policy | Effect at a limit |
|---|---|
| `"discard"` (default) | Ignore that axis and retain the other axes and their mutual noise covariance. If all axes saturate, there is no correction from this instrument. |
| `"censored"` | Use the one-sided information that the noisy signal reached or exceeded the bound. |
| `"as_reported"` | Reproduce the previous ordinary update, including the previous clipping of magnetic predictions. A precise sensor can pull the estimated rate to the limit even when the prior was accurate. |
| `"inflate"` | Use the reported value with increased variance. Supply a finite variance multiplier `saturation_inflation` greater than one. A factor of 100 multiplies the standard deviation by 10. |

For example, pass `saturation_policy="censored"` to `AttitudeMEKF(...)`.
For a sensitivity study pass `saturation_policy="inflate", saturation_inflation=100.0`.
Inflation scales both corresponding rows and columns of $R$ by the square
root of the multiplier. It retains correlations but can still create a
large erroneous correction. There is no generally correct multiplier.

All policies leave the recorded sensor samples unchanged. Except in
`"as_reported"`, an interior reading updates the filter against the
**unclipped prediction**, even when that prediction is outside the range.
This lets an erroneous magnetic bias recover. Saved configurations from
before these options replay with `"as_reported"`. Direct low-level kernel
calls with unconfigured sensor tables also retain the previous behavior.

### One-sided correction

First condition on the in-range components of this observation, including
their correlations with the clipped component. Write $X$ for the error
state, $U$ for the remaining scalar signal with mean $m$ and variance $s^2$,
and $c=\operatorname{Cov}(X,U)$. For a lower rail negate both $U$ and $c$
and use the positive limit. Under a joint Gaussian approximation let

$$
a = (L-m)/s, \qquad \lambda=\phi(a)/(1-\Phi(a)),
$$

where $\phi$ and $\Phi$ are the standard normal density and distribution
function. Conditioning on $U\ge L$ gives the changes

$$
\Delta\hat X = (c/s)\lambda, \qquad
\Delta P = -(cc^T/s^2)\lambda(\lambda-a).
$$

These are the conditional moments of one Gaussian bound. The implementation
uses stable truncated-normal moments and an equivalent scalar measurement so
the existing covariance and square-root updates can be used. EKFs obtain
the joint moments by linearization and UKFs use sigma points. With multiple
saturated components the filter approximates the distribution by a Gaussian
after each bound in sensor x, y, z order. Batched updates form these moments
per instrument before assembling the joint update. A censored update's
effective innovation statistic does not have the usual Gaussian chi-square
interpretation. See [Loumponias and Tsaklidis on censored measurements](https://doi.org/10.1080/02664763.2020.1810645).

## Singular innovation covariance

Every filter and backend uses one test before it solves with an innovation covariance $\mathbf{S}$. $\mathbf{S}$ is first scaled to a unit diagonal, $\hat{\mathbf{S}} = \mathbf{D}\mathbf{S}\mathbf{D}$ with $\mathbf{D} = \operatorname{diag}(\mathbf{S})^{-1/2}$, so the test does not depend on the units of the readings. $\mathbf{S}$ counts as singular when it is not finite, has a non-positive diagonal entry, or has a Cholesky pivot of $\hat{\mathbf{S}}$ at or below $10^{-12}$ (about 4500 machine epsilons). A sequential filter then skips that reading. The batched UKF keeps the sensor blocks in sensor order while the kept rows pass the test, and drops only the blocks that fail. A simulation counts the skipped readings of each sensor in the result field `skipped_measurements` and raises one `RuntimeWarning` at the first. A direct call to a filter step raises a `RuntimeWarning` for each, `measurement update of sensor i skipped (singular innovation covariance or non-finite prediction)`. The text is the same on all three backends. The square-root filters apply the same test to their factor: $S_{z,ii}^2 / \sum_j S_{z,ij}^2$ is the same scaled pivot.

### Raw three-axis magnetometer readings

A magnetometer reports a field in tesla. A tilt changes the direction of
that field. A bias can also change its apparent strength. Keep the raw
reading through the sensor model so the filter can distinguish these effects.

| Filter | Bias of this magnetometer | Measurement update |
|---|---|---|
| EKF or MEKF | Configured offset | Two conditional coordinates when eligible |
| Augmented MEKF | Fixed, even if a different sensor bias is estimated | Same two coordinates |
| Augmented MEKF | Estimated | Three raw components with bias columns in the Jacobian |
| UKF or square-root UKF, including batched and augmented variants | Fixed or estimated | All three components predicted at each sigma point |

The two-coordinate update requires a nonzero predicted field and unsaturated
predicted and observed components. Otherwise the filter retains the full
sensor model. The equivalence below applies to the unsaturated linearization.

#### A common measurement model

Write $A$ for the body-to-sensor rotation including misalignment, $C(q)$ for
the inertial-to-body rotation and $B$ for the inertial reference field.
Before saturation the model and noise covariance are

$$f(q)=A C(q) B,\qquad z=f(q)+b+v,\qquad E[v]=0,\quad R=E[vv^T]=LL^T.$$

Here $b$ is the additive offset in sensor axes. For a predicted mean
$\bar z$, let $e=z-\bar z$, $S=\operatorname{Cov}(e)$ and
$X=\operatorname{Cov}(\delta x,e)$. In covariance form the common update
before the attitude reset is

$$K=XS^{-1},\qquad \widehat{\delta x}=K e,\qquad P_{\rm raw}=P-K S K^T.$$

The filters solve for the gain. The Joseph and square-root forms implement
the covariance update differently. The choice of which components to keep
depends on how each filter predicts $X$ and $S$.

#### EKF and MEKF with a fixed offset

At the predicted attitude write $f=f(\hat q)$, $u=f/\|f\|$ and
$\bar z=f+b$. Linearizing gives $e\simeq H\,\delta x+v$,
$X=PH^T$ and $S=HPH^T+R$. For a left body-frame rotation error the attitude
block is $H_\theta=-A[C(\hat q)B]_\times$, where $[w]_\times d=w\times d$.
The EKF perturbs each of the four quaternion components and normalizes
before evaluating the field.
In either case a rotation preserves $\|f\|^2$, so $u^T H=0$.
Use the direction of $f$, before adding the offset.

Choose two orthonormal rows of $B_\perp$ perpendicular to $u$.
The radial residual $d=u^T e$ measures noise to first order.
Even when the sensor axes have independent noise, unequal variances can
correlate $d$ with $B_\perp v$. Define

$$a=u^TRu,\quad c=B_\perp Ru,\quad T=B_\perp-(c/a)u^T.$$

For $a>0$, subtracting $(c/a)d$ removes the predictable part of the
transverse noise. The two transformed residuals satisfy

$$e_2=Te,\quad H_2=TH=B_\perp H,\quad
R_2=(TL)(TL)^T=B_\perp R B_\perp^T-cc^T/a.$$

The last expression is the Schur complement. Computing the factor product
avoids subtracting nearly equal covariances. For $a=0$, positive semidefinite
$R$ implies $Ru=0$, so use $T=B_\perp$ without dividing. Isotropic noise also
gives $c=0$. The implementation never normalizes the measured vector.

For prior covariance $P$, form $S_2=H_2 P H_2^T+R_2$. The usual relative
singularity check applies to this two-dimensional solve. With
$K_2=P H_2^T S_2^{-1}$, the correction is $K_2 e_2=K e$ where $K=K_2 T$.
The transformation with rows $T$ and $u^T$ makes the full innovation
covariance block diagonal with blocks $S_2$ and $a$, because $TRu=0$.
The radial row has zero state cross-covariance. This proves equivalence
to the full linearized Kalman update whenever the latter is nonsingular.
The Joseph covariance can use either $(K,H,R)$ or $(K_2,H_2,R_2)$.

Recorded three-channel gains and innovation covariances use sensor coordinates.
Where available, the normalized innovation squared is
$e_2^T S_2^{-1}e_2+d^2/a$. A noise-free radial component leaves the
three-channel statistic undefined (NaN) even when the two-coordinate
correction succeeds.

For comparison, if $R$ is invertible, whitening by $L^{-1}$ makes the
insensitive direction proportional to $L^T u$. Adding variance along this
whitened direction corresponds to a direction proportional to $Ru$ in sensor
coordinates. Adding variance along $u$ in sensor coordinates can change the
gain unless $Ru$ is parallel to $u$.

#### Estimating the magnetometer bias

Group all other errors into $y$. With an estimated offset $\hat b$ the
augmented MEKF predicts $f+\hat b$. The measurement error is now
$e\simeq H_y\delta y+\delta b+v$. The full Jacobian $[H_y\ I_3]$ gives
$u^T e\simeq u^T\delta b+u^T v$. The radial component can update the
bias even though a rotation cannot change the field strength.

$$
\begin{aligned}
S &= H_yP_{yy}H_y^T+H_yP_{yb}+P_{by}H_y^T+P_{bb}+R,\\
K_y &= (P_{yy}H_y^T+P_{yb})S^{-1},\\
K_b &= (P_{by}H_y^T+P_{bb})S^{-1}.
\end{aligned}
$$

For independent prior errors, $P_{yb}=0$. In this one update the other
states see effective noise $R+P_{bb}$. With equal isotropic sensor and
bias variances a radial residual of 0.2 µT moves the bias by 0.1 µT along
the field. The update generally creates attitude–bias correlations.
Carry them forward. Adding $P_{bb}$ again to the sensor noise would count
that uncertainty twice. Treating a persistent offset as fresh noise at
every tick can also make repeated observations look too informative.

#### Why the UKFs keep three components

For sigma point $i$, predict $z_i=f(q_i)+b_i$ before saturation, taking
$b_i$ from that point's bias state when present. Write
$\bar z=\sum_i w_i^m z_i$ and $\Delta z_i=z_i-\bar z$. For this reading,

$$X=\sum_i w_i^c\,\delta x_i\Delta z_i^T,\qquad
S=R+\sum_i w_i^c\,\Delta z_i\Delta z_i^T.$$

Although $\|f(q_i)\|$ is constant, its component along the central field
is $\|f\|\cos\theta_i$ for angular separation $\theta_i$. Even when
symmetric points give $Xu=0$, the nonlinear predictions can correlate
radial and transverse errors. The EKF shortcut uses $Su=Ru$, which need
not hold here. Applying its noise-only transform to a UKF can change the
gain. Retaining three components also preserves the correlations with other
observations in a batched update.

More generally, for one three-component measurement with $Xu=0$ and
$u^T S u>0$, the common reduction would be

$$T_S=B_\perp-\frac{B_\perp S u}{u^T S u}u^T,\qquad
\widehat{\delta x}=X B_\perp^T(T_S S T_S^T)^{-1}T_S e.$$

Indeed $T_S S u=0$ and the discarded coordinate has zero state
cross-covariance. For the fixed-offset linearization $T_S=T$. Using the
noise factor directly avoids recovering a small radial variance from
a much larger innovation covariance. The UKFs use the full solve.

(magnetic-bias-uncertainty)=
#### Choosing a credible uncertainty

A filter without a state for this bias uses the configured initial offset.
The simulator can still vary the true bias independently. To learn an
unknown offset, set `estimate_bias=True` on the magnetometer **and** use an
augmented filter. Supply `initial_sensor_bias` in sensor order (default
zero), its covariance block in T² and `sensor_bias_psd` in T²/s for random
walk. With only this extra block the covariance is 9 × 9. The bias estimate
replaces the configured offset in the prediction.

For a small tilt in one transverse direction and independent isotropic
sensor and bias errors, the observation's approximate angular standard
deviation is $\sqrt{\sigma_v^2+\sigma_b^2}/\|f\|$. At 20 µT, 0.1 µT sensor
noise gives 0.29° if the offset is known, or 2.88° with 1 µT bias
uncertainty. These are single-reading scales. A single field cannot
distinguish every transverse bias from a tilt or observe rotation about
itself. Other directions or a changing field help separate them.

An unrealistically small bias covariance, unmodeled drift, scale-factor
error or a wrong reference field can make the attitude estimate
overconfident. This update treats the supplied field as given. Check the
{ref}`simulated bias model <sensor-bias-models>` and compare errors with
reported uncertainty across representative runs.

For a reproducible check, see the conformance test
`test_magnetic_bias_uncertainty_enters_the_joint_update`. It compares the
three augmented filters with independent updates from an initial estimate
that differs from the true bias. Its prior correlates the bias with both
attitude and angular rate.

#### Further reading

This is Gaussian conditioning applied to the raw field model. For the
unit-vector formulation see M. D. Shuster,
[Kalman Filtering of Spacecraft Attitude and the QUEST Model](https://malcolmdshuster.com/comm_1990d_J_kfq.pdf)
and Y. Cheng, J. L. Crassidis and F. L. Markley,
[Attitude Estimation for Large Field-of-View Sensors](https://ntrs.nasa.gov/citations/20050243607).
For orthogonal measurement compression see A. I. Mourikis and S. I. Roumeliotis,
[A Multi-State Constraint Kalman Filter](https://intra.ece.ucr.edu/~mourikis/tech_reports/TR_MSCKF.pdf#page=9).
For the use of magnetic magnitude in calibration see J. L. Crassidis,
K.-L. Lai and R. R. Harman,
[Real-Time Attitude-Independent Three-Axis Magnetometer Calibration](https://ntrs.nasa.gov/citations/20040031762).
For sigma-point moments see S. J. Julier and J. K. Uhlmann,
[Unscented Filtering and Nonlinear Estimation](https://www.cs.ubc.ca/~murphyk/Papers/Julier_Uhlmann_mar04.pdf).

References: S. J. Julier and J. K. Uhlmann, "Unscented Filtering and Nonlinear Estimation," *Proc. IEEE* 92(3):401–422, 2004, doi:10.1109/JPROC.2003.823141; E. A. Wan and R. van der Merwe, "The Unscented Kalman Filter for Nonlinear Estimation," *Proc. IEEE AS-SPCC Symposium*, 2000; R. van der Merwe and E. A. Wan, "The Square-Root Unscented Kalman Filter for State and Parameter-Estimation," *Proc. ICASSP*, 2001; J. L. Crassidis and F. L. Markley, "Unscented Filtering for Spacecraft Attitude Estimation," *J. Guidance, Control, and Dynamics* 26(4):536–542, 2003.

## Non-recursive determination

`AttitudeQUEST` and `AttitudeTRIAD` resolve attitude from a single frame of vector observations instead of propagating a filter state. They do not propagate between measurements and cost a fraction of one filter step, which makes them cheap enough for compute-constrained operation such as a safe mode. Attached to an `ADCSSubsystem` — or selected per mode with `ADCSMode(estimator=...)` — they run at every subsystem tick: each enabled magnetometer, fine Sun and fine Earth sensor gives one (body, reference) direction pair (a magnetometer with any raw component at or beyond its saturation limit gives none: a clipped reading is not parallel to the field), the lit coarse Sun sensors are fused by weighted least squares into one Sun direction, and a mounted gyroscope sets the rate directly. A coarse Sun sensor counts as lit when its reading minus bias exceeds three noise standard deviations (any positive reading when it is noise-free). Every direction carries an angular standard deviation $\sigma_i$ from its sensor's noise model (at least $10^{-6}$ rad). Two directions closer than $\sin\theta = 10^{-3}$ in either frame count as parallel; without a non-parallel pair the attitude is held and the attitude block of the recorded covariance is NaN, so covariance conditions cannot fire on it.

For QUEST, TRIAD and REQUEST, a diode reading its upper limit tells us the
unclipped reading was at least that large. The array fit checks the limit
in sensor units before bias correction. Only unsaturated faces supply
equalities and weights. Each clipped face tests the fitted cosine against
the limit less bias and three noise standard deviations, divided by the
response at normal incidence.

When the clean normals span a plane, their projection can leave two
possible unit directions. A clipped face can distinguish the two signs of
the component perpendicular to that plane. For a projection $p$ and signed height
$h$, the unit sphere gives $h^2 = 1 - p^T p$. The fit propagates noise
from the clean faces using $dh = -p^T dp/h$. This is a local uncertainty
estimate conditional on the chosen sign. It withholds the Sun
direction if both signs remain possible, all observations clip, the bounds
contradict the fit, or a lone independent clean axis still leaves a circle
of solutions. The minimum visible-component check still applies.


`AttitudeQUEST` implements the QUEST algorithm (Shuster–Oh): the maximum-likelihood attitude minimizing the weighted Wahba loss $\sum_i w_i \lVert \mathbf{b}_i - A(\mathbf{q})\,\mathbf{r}_i \rVert^2$ with $w_i = 1/\sigma_i^2$, from the eigenvector of the largest eigenvalue of Davenport's 4×4 matrix (Jacobi eigenvalue algorithm). It records the Shuster–Oh covariance $P = \big[\sum_i \sigma_i^{-2} (I - \mathbf{b}_i \mathbf{b}_i^\top)\big]^{-1}$ of the body-frame rotation error, the error `AttitudeMEKF` uses. In a simulation, `weights` holds one weight per ADCS sensor (in sensor-list order) that multiplies that sensor's information $1/\sigma_i^2$. `AttitudeTRIAD` builds orthonormal frames from two direction pairs and maps one onto the other: exact for consistent pairs and cheaper, but it trusts the primary pair completely and the secondary only for the rotation about it. In the loop the most precise direction is the primary, and the Shuster–Oh TRIAD covariance is recorded.

**Angular rate.** QUEST and TRIAD can determine attitude without a gyro.
For the separate body rate, QUEST, TRIAD and REQUEST use the last enabled
gyro with three finite, in-range components. A component at either limit
disqualifies that gyro before calibration or rotation into body axes.
If none qualifies, `estimated_rate` is NaN and rate-dependent consumers
follow the missing-input policy. A switch to a Kalman filter keeps its
configured rate prior and rate covariance. A valid attitude can still transfer.
REQUEST can continue turning its internal history with the last usable sample
and its noise covariance. This held rate is unavailable to control.

Both also serve offline as warm starts: `AttitudeQUEST.resolve(bodies, references)` and `AttitudeTRIAD.resolve(b1, b2, r1, r2)` return a scalar-first quaternion that initializes a recursive filter such as `AttitudeMEKF`.

`AttitudeREQUEST(rho=1.0)` is recursive QUEST (REQUEST, Bar-Itzhack). It combines directions from successive ticks. A magnetometer alone can determine attitude once its inertial field direction has turned enough along the orbit. A single fixed reference leaves rotation about that direction unknown, even if gyroscope error turns the measured vectors apart.

REQUEST uses the same directions and angular uncertainties as `AttitudeQUEST`. Each pair of body and reference directions contributes to the profile $B = \sum_i a_i\rho^j \mathbf{b}_i \mathbf{r}_i^\top$, where $a_i = 1/\sigma_i^2$ and $j$ counts subsequent direction updates. The estimator stores $B$ divided by the faded weight sum $m$. It updates $m \leftarrow \rho m + \delta m$ to keep the decay consistent. The paper's summary uses $m + \delta m$, which agrees for `rho=1`. If the gyro has an unestimated bias, $\rho = e^{-T/\tau}$ gives about $\tau$ seconds of memory when direction updates are $T$ seconds apart.

The attitude covariance is $P = F^{-1} U F^{-1}$, where $F = \sum_i a_i\rho^j (I - \mathbf{b}_i\mathbf{b}_i^\top)$ uses body directions turned into today's frame. $U$ is the covariance of the weighted attitude error. With `rho=1` and an exact gyroscope, $U=F$ and this is the Shuster–Oh covariance over every direction received so far.

The previous gyro rate turns the memory over $\Delta t$ by $\Phi = \exp(-[\boldsymbol{\omega}\times]\Delta t)$. If a reading is missing, the same sample continues to drive the turn. REQUEST keeps its noise covariance $N$ and the cross covariance $X$ of the weighted error with that sample's error. For the rotated $F$, set $L = \Delta t F\Phi$ and $Y = \Phi X$. The update is $U \leftarrow \Phi U \Phi^\top + L N L^\top + Y L^\top + L Y^\top$ and $X \leftarrow Y + L N$. A fresh sample then replaces the rate and $N$ and clears $X$. New directions fade $X$ by $\rho$ and $U$ by $\rho^2$ before adding their body information to $U$. At rest, starting with an independent sample and no direction updates, one reading held for 10 s adds $100N$ to the attitude covariance. Ten independent readings held for 1 s each add $10N$.

The estimator checks both $F$ and the inertial information $G = \sum_i a_i\rho^j (I - \mathbf{r}_i\mathbf{r}_i^\top)$. The gyro never turns $G$. For each $M$ in $F,G$, the inverse must have positive diagonal entries and the faded direction count $n$ must satisfy $n\operatorname{tr}(M^{-1}) \le 1/25$. To reject numerical rank loss even with large weights, REQUEST also requires $8\epsilon n\operatorname{tr}((M/m)^{-1}) < 1$, where $\epsilon$ is double-precision machine epsilon. Scaling all weights leaves this rank test unchanged.

Without a solution, REQUEST holds the attitude and records a NaN attitude covariance. The rate block stays zero. The memory starts empty on first use, on `reset_estimator` and on a switch to a different estimator instance. Reusing the same instance across adjacent modes preserves its history. For handover, REQUEST follows the same rules as QUEST.

Estimators selected per state machine mode switch on the sensor tick on which the mode changes, in all three backends: the state machines step first, then the new estimator is loaded, updated with that tick's readings, and handed to the controller. It starts from its own prior, and the live estimate is carried into it through the named blocks below (see *Handing an estimate between estimators*): blocks both estimators have carry their means and covariance, with cross terms; blocks only the new one has (a sensor bias, say) start at its prior; the rest are dropped; the 7×7 EKF covariance converts at the mean. A block whose covariance is not finite, as the attitude block on a QUEST or TRIAD tick without a solution, keeps the new estimator's prior covariance; its mean still carries. QUEST and TRIAD have no rate covariance, so the rate block also keeps the new estimator's prior when leaving them (the rate itself carries). Entering QUEST or TRIAD carries the attitude and rate only: they write their own attitude covariance each tick. `ADCSMode(..., reset_estimator=True)` takes the new estimator's prior instead, also when the mode keeps the same estimator. A mode without an estimator (when the subsystem has none) records NaN estimates and holds the attitude and rate; the next estimator starts from them with its own prior covariance. Plain and augmented estimators, and the EKF, can share one state machine; augmented estimators in one run must share one augmented layout (the same estimated blocks and sensor biases). The recorded `estimated_covariance` is as wide as the largest covariance of the run: a smaller one fills its first $n^2$ entries (row-major) and leaves NaN after them, and the augmented fields are NaN while a plain filter runs.

References: M. D. Shuster and S. D. Oh, "Three-Axis Attitude Determination from Vector Observations," *Journal of Guidance and Control* 4(1):70–77, 1981; G. Wahba, "A Least Squares Estimate of Satellite Attitude," *SIAM Review* 7(3):409, 1965; H. D. Black, "A Passive System for Determining the Attitude of a Satellite," *AIAA Journal* 2(7):1350–1351, 1964. I. Y. Bar-Itzhack, "REQUEST: A Recursive QUEST Algorithm for Sequential Attitude Determination," *Journal of Guidance, Control, and Dynamics* 19(5):1034–1038, 1996.

## Estimated inertia and recording

When estimating inertia, the augmented UKF and SRUKF put a floor of
$10^{-5}\,\mathrm{kg\,m^2}$ on the three diagonal moments of each propagated
sigma point, the predicted mean and the corrected state. The augmented MEKF
uses the same floor after gyro and tracker corrections. This numerical
safeguard keeps diagonal moments away from zero in the rate equations.
It leaves products of inertia unchanged, so it cannot guarantee a positive
definite tensor. The floor applies only to the estimate. It leaves the
simulated satellite's inertia unchanged.

The inertia is observable only while the satellite accelerates: the filter
compares the commanded torque with the change in rate. A run that holds one
rate gives it little to work with, and the estimate can settle far from the
truth. The `example_augmented_*_inertia.py` examples step an `AngularRateGoal`
about each body axis with an ADCS timeline for this reason.

For a plain `AttitudeMEKF`, request the full error covariance with
`record=("estimated_covariance",)` on the estimator or
`ResultsFormat(estimated_covariance=True)` on the simulation. The subsystem
estimator's constructor selection and the result flags are combined.
Each recorded row holds 36 entries in row-major order, including the
attitude–rate cross terms. The separately selectable
`estimated_attitude_covariance` and `estimated_rate_covariance` each hold
nine entries. In a run with several estimators the mode-switching rules
above determine the full width and padding.

The standalone C++ `AttitudeMEKF::sample` call takes its selection from
its explicit `fields` argument alone. Use `simulate()` for the common
recording interface across Python, C++ and Rust.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.base
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_ekf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_mekf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_batched_ukf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_sequential_ukf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_sequential_srukf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_attitude_mekf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_attitude_ukf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.augmented_attitude_srukf
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator.attitude_determination
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::estimator

.. cpp:class:: AttitudeEKF

   Extended Kalman Filter for attitude estimation.

.. cpp:class:: AttitudeMEKF

   Multiplicative Extended Kalman Filter for attitude and rate estimation.

.. cpp:class:: AttitudeBatchedUKF

   Batched Unscented Kalman Filter for attitude estimation.

.. cpp:class:: AttitudeSequentialUKF

   Sequential Unscented Kalman Filter for attitude estimation.
   With ``fine_sensor_underweighting`` on (the default), a fine Sun or Earth
   sensor update adds to its noise covariance ``R`` the covariance of the
   angle curvature that the sigma points cannot see, computed from the prior
   (the cross terms of ``(1/2) tr(H_a P H_b P)``). It scales with the fourth
   power of the prior width and has no tuning parameter. It never reaches
   exactly zero: with a 1 mrad sensor it is below 1% of ``R`` for a prior
   under about 0.01 rad.

.. cpp:class:: AttitudeSequentialSRUKF

   Sequential Square-Root Unscented Kalman Filter for attitude estimation.
   With ``fine_sensor_underweighting`` on (the default), a fine Sun or Earth
   sensor update adds to its noise covariance ``R`` the covariance of the
   angle curvature that the sigma points cannot see, computed from the prior
   (the cross terms of ``(1/2) tr(H_a P H_b P)``). It scales with the fourth
   power of the prior width and has no tuning parameter. It never reaches
   exactly zero: with a 1 mrad sensor it is below 1% of ``R`` for a prior
   under about 0.01 rad.

.. cpp:class:: AugmentedAttitudeMEKF

   Augmented MEKF with optional sensor bias, inertia, residual dipole and external torque states.

.. cpp:class:: AugmentedAttitudeUKF

   Augmented UKF with optional sensor bias, inertia, residual dipole and external torque states.
   ``fine_sensor_underweighting`` (on by default) adds the same second-order
   term as in the sequential filters, built from the attitude rows of the
   sigma points.

.. cpp:class:: AugmentedAttitudeSRUKF

   Augmented square-root UKF with optional sensor bias, inertia, residual dipole and external torque states.
   ``fine_sensor_underweighting`` (on by default) adds the same second-order
   term as in the sequential filters, built from the attitude rows of the
   sigma points.

.. cpp:function:: CensoredMoments censored_gaussian_moments(double mean, double variance, double lower, double upper)

   Moments of a clipped Gaussian.

.. cpp:function:: CensoredTerms censored_measurement_terms(double mean, double variance, double noise_variance, double lower, double floor, double ceiling)

   Predicted reading, slope and noise variance for a clipped scalar measurement.

.. cpp:function:: CensoredTerms censored_measurement_update(double reading, double mean, double variance, double noise_variance, double lower, double floor, double ceiling, double least, double greatest)

   The same terms for one reading, with the step of the prediction bounded.

.. cpp:function:: TruncatedMoments truncated_gaussian_moments(double mean, double variance, double lower)

   Mean and variance of a Gaussian known to be at or above a limit.

.. cpp:function:: TruncatedMoments non_detection_moments(double mean, double variance, double lower)

   The same after a reading that did not arrive, with a surprising silence bounded.
.. cpp:class:: AttitudeEstimate

   Quaternion, named blocks, block means and joint covariance handed between estimators.

.. cpp:class:: EstimateHandoffReport

   Block names copied, kept and dropped by ``import_estimate``.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct AttitudeEKF

   Extended Kalman Filter for attitude estimation.

.. describe:: struct AttitudeMEKF

   Multiplicative Extended Kalman Filter for attitude and rate estimation.

.. describe:: struct AttitudeBatchedUKF

   Batched Unscented Kalman Filter for attitude estimation.

.. describe:: struct AttitudeSequentialUKF

   Sequential Unscented Kalman Filter for attitude estimation.
   With ``fine_sensor_underweighting`` on (the default), a fine Sun or Earth
   sensor update adds to its noise covariance ``R`` the covariance of the
   angle curvature that the sigma points cannot see, computed from the prior
   (the cross terms of ``(1/2) tr(H_a P H_b P)``). It scales with the fourth
   power of the prior width and has no tuning parameter. It never reaches
   exactly zero: with a 1 mrad sensor it is below 1% of ``R`` for a prior
   under about 0.01 rad.

.. describe:: struct AttitudeSequentialSRUKF

   Sequential Square-Root Unscented Kalman Filter for attitude estimation.
   With ``fine_sensor_underweighting`` on (the default), a fine Sun or Earth
   sensor update adds to its noise covariance ``R`` the covariance of the
   angle curvature that the sigma points cannot see, computed from the prior
   (the cross terms of ``(1/2) tr(H_a P H_b P)``). It scales with the fourth
   power of the prior width and has no tuning parameter. It never reaches
   exactly zero: with a 1 mrad sensor it is below 1% of ``R`` for a prior
   under about 0.01 rad.

.. describe:: struct AugmentedAttitudeMEKF

   Augmented MEKF with optional sensor bias, inertia, residual dipole and external torque states.

.. describe:: struct AugmentedAttitudeUKF

   Augmented UKF with optional sensor bias, inertia, residual dipole and external torque states.
   ``fine_sensor_underweighting`` (on by default) adds the same second-order
   term as in the sequential filters, built from the attitude rows of the
   sigma points.

.. describe:: struct AugmentedAttitudeSRUKF

   Augmented square-root UKF with optional sensor bias, inertia, residual dipole and external torque states.
   ``fine_sensor_underweighting`` (on by default) adds the same second-order
   term as in the sequential filters, built from the attitude rows of the
   sigma points.

.. describe:: fn censored_gaussian_moments(mean, variance, lower, upper) -> CensoredMoments

   Moments of a clipped Gaussian.

.. describe:: fn censored_measurement_terms(mean, variance, noise_variance, lower, floor, ceiling) -> CensoredTerms

   Predicted reading, slope and noise variance for a clipped scalar measurement.

.. describe:: fn censored_measurement_update(reading, mean, variance, noise_variance, lower, floor, ceiling, least, greatest) -> CensoredTerms

   The same terms for one reading, with the step of the prediction bounded.

.. describe:: fn truncated_gaussian_moments(mean, variance, lower) -> TruncatedMoments

   Mean and variance of a Gaussian known to be at or above a limit.

.. describe:: fn non_detection_moments(mean, variance, lower) -> TruncatedMoments

   The same after a reading that did not arrive, with a surprising silence bounded.
.. describe:: struct AttitudeEstimate

   Quaternion, named blocks, block means and joint covariance handed between estimators.

.. describe:: struct EstimateHandoffReport

   Block names copied, kept and dropped by ``import_estimate``.
```

:::

::::

## Clipped coarse Sun sensor readings

A coarse Sun sensor reads

$$y = \operatorname{clip}\big(k \max(0, \mathbf{n}\cdot\hat{\mathbf{s}}) + b + v,\; 0,\; y_\text{sat}\big), \qquad v \sim \mathcal{N}(0, \sigma_v^2).$$

A reading at a limit is not a point on the cosine law: it says only that the Sun is at or beyond that limit. `AttitudeEKF`, `AttitudeMEKF`, `AttitudeSequentialUKF`, `AttitudeSequentialSRUKF` and `AttitudeBatchedUKF` therefore update on the moments of the clipped reading, in the manner of the Tobit Kalman filter. With $u = k\,\mathbf{n}\cdot\hat{\mathbf{s}} + b$ the unclipped prediction, of mean $\bar u$ and variance $S_u$ under the state uncertainty, `censored_measurement_terms` returns

- the predicted reading $\mathrm{E}[y]$;
- the slope $\lambda = \mathrm{Cov}(u, y) / S_u$, the probability that the reading follows $u$. The filters scale the measurement Jacobian, or the sigma-point deviations of $u$, by $\lambda$;
- the noise variance $\mathrm{Var}[y] - \lambda^2 S_u$ that replaces $\sigma_v^2$.

The gain is then $\mathbf{K} = \lambda\,\mathbf{P}_{xu} / \mathrm{Var}[y]$ and the covariance update removes $\mathbf{K}\,\mathrm{Var}[y]\,\mathbf{K}^\mathsf{T}$.

What this means in use:

- **Far from both limits nothing changes.** When $\bar u$ is more than 8.5 standard deviations (state and noise together) inside $(\max(b, 0),\, y_\text{sat})$ the result is exactly $(\bar u, 1, \sigma_v^2)$, and the update is the same arithmetic as without this step.
- **Near the day/night edge or saturation** the gain fades with the probability that the sensor is unclipped. A reading of zero pulls the estimate towards the dark side instead of onto the cosine law. A valid reading still corrects an estimate that had the sensor in the dark or in saturation, where the EKF and MEKF Jacobian used to be zero.
- **In the dark** the predicted reading is the dark reading $\max(0, b + v)$ and the gain is zero.

These terms give the best *linear* update over all readings, under a Gaussian $u$. Two bounds, applied by `censored_measurement_update`, keep one reading from moving the estimate further than it can justify:

- **An unclipped reading is not overshot.** A reading below saturation and more than 5 $\sigma_v$ above the dark level is $u + v$. The step of $\bar u$ is then no longer than the plain Kalman step $S_u / (S_u + \sigma_v^2)\,(y - \bar u)$: the noise variance is raised until it is. Without this, an estimate 1 standard deviation in the dark moves almost twice too far on a clearly lit reading.
- **A wide prior stays stable.** $u$ lies within $b \pm k$, so the terms are computed with $S_u$ capped at $k^2/3$, the variance of the cosine for an attitude that is not known at all. With a prior near 1 rad the linearised $S_u$ exceeds that, a clipped reading would look uninformative, and the MEKF covariance would grow without limit.

The cap is inactive for a prior below 0.57 rad.

**Acquisition near saturation.** The first bound above applies only to
interior observations. At the upper limit the MEKF can take a very large
step if its prior places the Sun behind the panel. In a test with a 75°
initial attitude error and a 0.45 rad prior standard deviation, a reading
of 0.5 at the limit left 109.34° of error after one update. A reading of
0.4999896 left 22.78°. These are first-update results for one geometry.
For wide initial errors, check acquisition separately and consider a
multi-vector initial fix before recursive tracking.

This is a limit of linearising a clipped cosine over a wide prior, and the
filters differ. In a matching first update, where the MEKF left about 109°,
the EKF left 41.28° and the sequential UKF, the SRUKF and the batched UKF
left 7.48°: their sigma points sample the unclipped cosine across the prior,
then the filter accounts for clipping in the measurement statistics. For acquisition with coarse Sun sensors
that can saturate, prefer one of the UKFs or a multi-vector initial fix, and
use the MEKF and the EKF once the attitude uncertainty is moderate. The UKFs
are not exact either: with a very wide or badly wrong prior every filter can
fail to acquire.

The sensor model, eclipse handling, the other sensors and the augmented estimators are unchanged. The augmented estimators still linearise (or pass sigma points through) the clipped cosine law. `censored_measurement_terms` and `censored_measurement_update` take their limits as arguments, so other saturating channels can use them; only the coarse Sun sensor does.

## What a reported fine-sensor angle means

A fine Sun or Earth sensor checks the **noiseless** pair of angles $h(x)$
against its rectangular field of view $F$ before adding bias and noise.
For an enabled sample with illumination and other availability conditions
satisfied, write $D$ for detection. Under additive Gaussian noise,

$$p(D=1,z\mid x)=\mathbf{1}_{h(x)\in F}\,
\mathcal{N}(z;h(x)+b,R),\qquad
P(D=0\mid x)=1-\mathbf{1}_{h(x)\in F}.$$

A 60° half-angle sensor can therefore return 60.05° from a direction
just inside the field. Keep the reported value. In contrast, a channel
that clips a noisy scalar $y$ at $U$ reports exactly $U$ with probability
$P(y\ge U\mid x)$. The latter is a censored observation.
See [Kalman filtering with censored measurements](https://arxiv.org/abs/2002.08597)
and the discussion of bounded fields and negative information in
[LeGrand and Ferrari](https://arxiv.org/abs/2207.11356).

### Fine-sensor angle prediction for broad priors

All five UKFs use the same local circular prediction for each fine Sun
or Earth angle. Behind the sensor, directions immediately to either side of
the cut at $180^\circ$ have nearly equal sines and cosines. Averaging
angles directly can put their mean on the opposite side of the circle.

Let $a_0$ be the predicted angle of the central sigma point, including its
assumed bias. With $d_k=a_k-a_0$ and the mean weights, compute

$$C=\sum_k w^m_k\cos d_k,\qquad S=\sum_k w^m_k\sin d_k.$$

For a tight cloud the prediction is $a_0+\operatorname{atan2}(S,C)$,
wrapped to the principal interval. The relative angles preserve identical
predictions exactly. With negative weights a symmetric cloud can have
$S=0$ and $C<0$, which would move the prediction by half a turn. There
is another ambiguity when a pair of rotations takes the target to the
sensor horizon. At the pole one of the two angle projections can vanish.

The implementation uses a **local approximation** in these cases. If
$C\le 10^{-12}$ it keeps $a_0$. Otherwise it limits the circular shift
in radians to $[-b,b]$, with $n$ the dimension of the error state and

$$b=\min\left(1,C,\min_{1\le i\le n}
\left(|\cos d_i|+|\cos d_{i+n}|\right)\right).$$

The bound shrinks continuously as forward support disappears or as both
members of a plus/minus pair approach a right angle from the centre.
This is a numerical safeguard for the predicted angle. It is heuristic
and can affect a broad, asymmetric prior. The innovation remains the
wrapped difference between the actual reading and the prediction.

A circular prediction alone still leaves a sign ambiguity in the gain.
A sigma point directly opposite the predicted angle $\hat a$ can have a
deviation of either $+\pi$ or $-\pi$. Picking one makes the cross-covariance
jump when a target passes behind the sensor. Dropping the point would
discard its uncertainty.

For each angle separately, let $u_k=\operatorname{wrap}(a_k-\hat a)$ and
$g_k=\pi-|u_k|$. The two nearest representations of the deviation have
lengths $\pi-g_k$ and $\pi+g_k$. Their squared lengths differ by $4\pi g_k$.
The filters treat them as ambiguous when that difference is smaller than
the second moment of the off-centre points, while keeping deviations
within $\pm\pi/2$ unchanged. Specifically, the blending width in radians is

$$B=\min\left(\frac{\pi}{2},
\frac{1}{4\pi}\sum_{k=1}^{2n} w_k^m u_k^2\right).$$

The off-centre weights are positive and equal for the mean and covariance.
The central point stays within one radian of the prediction. For $g_k\ge B$
the filter uses $u_k$ unchanged. For $g_k<B$, set $x=g_k/B$ and
$m=x(3-x^2)/2$. Give the shorter and longer representations weights
$(1+m)/2$ and $(1-m)/2$. Use their mean
$\operatorname{sign}(u_k)(\pi m-g_k)$ for the cross-covariance and the
innovation covariance. Add the remaining variance $w_k^c\pi^2(1-m^2)$ to
that angle's innovation variance. At the antipode the signed contribution
vanishes and the full variance remains. At the other end the interpolation
matches the ordinary deviation and its first derivative.

This is a local approximation that treats the two sign choices independently.
The optional underweighting adds its own covariance term. Check acquisition
separately from tracking.

An angle at a projection pole, with both arguments of its
$\operatorname{atan2}$ zero, is undefined. This happens when a sigma point
turns the target onto the sensor's y axis (for $\operatorname{atan2}(x,z)$)
or x axis (for $\operatorname{atan2}(y,z)$), 90° from the boresight. A broad
prior can put a sigma point there even for a valid reading, and near it an
arbitrarily small rotation moves the angle by up to half a turn. For each
sigma point and angle let $r$ be the distance of the unit target direction
from that axis, $\sqrt{x^2+z^2}$ or $\sqrt{y^2+z^2}$, and
$\rho=t^2(3-2t)$ with $t=\min(1, r/0.1)$. The filters treat the point's angle
as its own with probability $\rho$ and as the central point's angle $a_0$
otherwise:

- the circular sums use $\rho_k\sin d_k$ and $\rho_k\cos d_k+1-\rho_k$,
  and the pair bound uses the same projections;
- with $c$ the deviation of the central point from the prediction and $u_k$
  the deviation after the interpolation above, with remaining variance
  $v_k$, the filters use the deviation $\rho_k u_k+(1-\rho_k)c$ and add
  $w_k^m\left(\rho_k v_k+\rho_k(1-\rho_k)(u_k-c)^2\right)$ to that angle's
  innovation variance. These are the mean and variance of the mixture.

Outside the disc, $r\ge 0.1$, nothing changes. This is about 84° or more
from the boresight, well outside a typical field of view. At the pole the
point carries no information about that angle and adds no variance.
When an off-centre sigma point crosses a pole and the central point's angle
is well defined, the posterior is continuous, but it can still change
quickly there: a prior that puts a sigma point near a pole is too broad for
the angles to be described by the sigma points. This rule does not cover a
central point that is itself on a pole. The circular mean is anchored on
the centre's angle, and that anchor still jumps, inside the 0.1 disc as
well. For example, with the predicted attitude putting the target 90° from
the boresight, on the pole, a reading within a nanoradian of the boresight,
an attitude standard deviation of 0.45 per axis and rate variance
$10^{-4}$, the posteriors for the two signs of a $10^{-9}$ offset differ by
26.8° in the augmented filters without underweighting (8.4° with their
default underweighting), 18.2° in the sequential ones and 37.9° in the
batched UKF. This predates the rule (27.6° in the augmented filters
before). Such a prediction is far from the reading, which is an acquisition
case; see the acquisition advice above. With an attitude standard
deviation of $(\pi/2-\operatorname{atan}0.45)/\sqrt{3}$ per axis, rate
variance $10^{-4}$, the identity attitude and a matched reading from
$(0.45,\pm10^{-9},1)$, the augmented UKF and SRUKF estimates were 15.3° apart
and now agree. The six-state filters, at their own spread $\sqrt 6$, were
5.7° (sequential) and 6.2° (batched) apart.

The update approximates the posterior and does not integrate the visibility
indicator above. A missing sample can also have causes such as eclipse or
unscheduled sampling. Only use a non-detection as evidence about pointing when
the sensor could otherwise have seen the target.

## Fine sensor that returns no reading

A fine Sun or fine Earth sensor returns a reading only while its target is inside the field of view: both angles $\operatorname{atan2}(x, z)$ and $\operatorname{atan2}(y, z)$ of the target in the sensor frame must be within the two half-angles. By default the filters skip a sensor that returns nothing.

`AttitudeSequentialUKF` and `AttitudeSequentialSRUKF` take `fine_sensor_no_reading_update` (default `False`). When it is set, a missing reading is used as "the target is outside the field of view": a negative-information, or non-detection, update.

The field of view is a rectangular pyramid bounded by four planes through the sensor. Let $d$ be the largest of the angles from those planes to the target, positive outside. The sensor reads exactly while $d \le 0$, so silence says $d > 0$ and nothing else. The filter passes its sigma points through $d$, giving a mean $\bar d$, a variance $S_d$ and a cross-covariance $\mathbf{P}_{xd}$ with the state, and conditions on $d > 0$ with the moments of the truncated normal distribution, the fully censored case of the Tobit Kalman filter:

$$\hat{\mathbf{x}}^+ = \hat{\mathbf{x}} + \mathbf{P}_{xd}\,\frac{\mathrm{E}[d \mid d > 0] - \bar d}{S_d}, \qquad \mathbf{P}^+ = \mathbf{P} + \mathbf{P}_{xd}\,\frac{\mathrm{Var}[d \mid d > 0] - S_d}{S_d^2}\,\mathbf{P}_{xd}^\mathsf{T}.$$

What this means in use:

- **Off by default.** With the switch off nothing changes.
- **Nothing happens when the silence is expected.** With the target predicted more than 8.5 standard deviations outside the field of view the update is skipped exactly.
- **Near the edge** the estimate is pushed outwards and the covariance shrinks along that direction, by the truncated normal moments.
- **A surprising silence is bounded.** If the filter had the target more than 3 standard deviations inside, its prediction was wrong. The standard deviation of $d$ is first widened to a third of the distance to the edge (`non_detection_moments`). The estimate then moves to just outside the edge, and its spread along that direction is set by the distance it had to move (about 9 % of it) instead of collapsing; beyond about 11 standard deviations that is more than the prior spread.

The silence is used only when it can have no other cause:

- the sensor is enabled, and both half-angles are below 90 degrees;
- for the Sun sensor, the Sun is not eclipsed. The simulation passes the same eclipse test that decides whether the Sun sensors are sampled; in eclipse the update is skipped;
- the Earth sensor has no such condition: it is silent only when the Earth is out of view;
- the reading is entirely NaN. A partly finite reading is skipped as before.

Limits:

- **It does not find the attitude.** It moves the estimate until the silence is no longer surprising. In a 36-seed test of a confident estimate that was 70 to 180 degrees wrong (gyro, fine Sun and fine Earth sensors, tumbling body) it did not raise the number of runs that recovered, and with a magnetometer it lowered it from 35 to 32, because the filters ignore a later reading that the estimate has out of view.
- **Crude for a wide prior.** From about 0.5 rad the sigma points span the whole field of view; the correction is then several times too small. It is not worse than no update.
- **Blind on the sensor axis.** With the target predicted exactly on the axis every direction out is equally likely and the estimate does not move.
- The batched UKF, the EKF, the MEKF and the augmented estimators do not have this update. The offline C++ `sample` replay has no eclipse information and never applies it.
## Handing an estimate between estimators

Each recursive attitude filter can export an `AttitudeEstimate` and start a
copy of itself from one. This lets you switch filters, or reset one, without
losing the mean and covariance. The format is the same in all three backends.

Manual handoff requires an EKF, MEKF, UKF or one of their augmented or
square-root variants. QUEST and TRIAD participate in automatic mode changes
but have no configurable filter prior. For a manual warm start, use their
`resolve` methods to initialize a filter with your chosen covariance.

After a mode with no estimator, the incoming EKF expresses its prior at the
held quaternion. It converts the original 7×7 covariance to body attitude
error and rate, then lifts it at that quaternion. This preserves the three
attitude variances and the attitude–rate cross terms. Set `reset_estimator=True`
to use the configured mean and covariance together.

An `AttitudeEstimate` holds a quaternion (scalar-first Hamilton, inertial to
body) and an ordered list of named blocks, their means, and one joint
covariance over all blocks, including cross terms.

| Block | Size | Meaning |
|---|---|---|
| `attitude` | 3 | Attitude error. Its mean is always zero; the quaternion carries the attitude. |
| `rate` | 3 | Body rate [rad/s] |
| `sensor_bias:<i>` | sensor bias width | Bias of sensor `i`, its position in `ADCSSubsystem.sensors` |
| `inertia` | 6 | $[J_{xx}, J_{yy}, J_{zz}, J_{xy}, J_{xz}, J_{yz}]$ [kg m²] |
| `residual_dipole` | 3 | Body residual dipole [A m²]. Set `Environment.magnetic_field` when estimating this block, even without a magnetometer or magnetorquer. |
| `external_torque` | 3 | Body external torque [N m] |

The attitude error $\delta\boldsymbol{\theta}$ is the left (body-frame)
rotation vector of the multiplicative EKF (F. L. Markley, "Attitude Error
Representations for Kalman Filtering," JGCD 26(2), 2003,
[doi:10.2514/2.5048](https://doi.org/10.2514/2.5048); see
{doc}`../../contributing/citations`):

$$\mathbf{q}_\text{true} = \operatorname{Exp}(\delta\boldsymbol{\theta}) \otimes \hat{\mathbf{q}}, \qquad
\operatorname{Exp}(\mathbf{v}) = \begin{bmatrix} \cos(\lVert\mathbf{v}\rVert/2) \\ \sin(\lVert\mathbf{v}\rVert/2)\,\mathbf{v}/\lVert\mathbf{v}\rVert \end{bmatrix}.$$

The MEKF, UKF and SRUKF filters already use this error. `AttitudeEKF` keeps the
full quaternion with a 7×7 covariance and converts at the mean with

$$\mathbf{J}(\mathbf{q}) = 2\begin{bmatrix} -\mathbf{q}_v & q_0\mathbf{I} + [\mathbf{q}_v]_\times \end{bmatrix}\ \text{(export)}, \qquad
\mathbf{G}(\mathbf{q}) = \tfrac{1}{2}\begin{bmatrix} -\mathbf{q}_v^\mathsf{T} \\ q_0\mathbf{I} - [\mathbf{q}_v]_\times \end{bmatrix}\ \text{(import)},$$

with $\mathbf{J}\mathbf{G} = \mathbf{I}$. An EKF covariance that is not tangent to the
unit sphere loses its radial part on export; every EKF step removes it anyway.

`import_estimate` follows three rules:

- blocks that both the estimate and the target have are copied, with their cross-covariance;
- blocks only the target has keep the target's own mean and covariance, with zero cross-covariance to the copied blocks;
- blocks only the estimate has are dropped.

It returns a new estimator with the same settings (noise PSDs, UKF parameters,
diagnostics) and a report of the copied, kept and dropped block names. A
`sensor_bias` block whose width differs from the target's raises `ValueError`.
Augmented filters that estimate sensor biases need `sensors` (a sensor list or
the `ADCSSubsystem`) to name their bias blocks.

```python
estimate = mekf.export_estimate()
ukf, report = AttitudeSequentialUKF(q0, w0, P0, 1e-6).import_estimate(estimate)
aug, report = augmented.import_estimate(estimate, sensors=adcs)  # report.kept lists the bias blocks
```

The compiled loops use the same rules on their runtime state: the Numba
kernels `export_estimate_arrays` and `import_estimate_arrays` in Python, the
`export_estimate`/`import_estimate` overloads on `State` and `AugmentedState`
in C++, and the `EstimateHandoff` trait in Rust. A mode switch in a simulation
goes through `carry_estimate_arrays` (Python), `carry_estimate` (C++ and
Rust), which apply them directly from the live state of one filter to the
prior of the next and leave non-finite blocks at the prior. Process noise is
not part of the estimate: the target keeps its own.

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Attitude Batched UKF <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_batched_ukf>
Attitude Determination <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_determination>
Attitude EKF <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_ekf>
Attitude Mekf <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_mekf>
Attitude Sequential SRUKF <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_srukf>
Attitude Sequential UKF <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/attitude_sequential_ukf>
Augmented Attitude Mekf <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_mekf>
Augmented Attitude SRUKF <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_srukf>
Augmented Attitude UKF <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/augmented_attitude_ukf>
Base <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/base>
Censored Measurement <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/censored_measurement>
Direction Updates <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/direction_updates>
Handoff <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/handoff>
Process Model <../python_reference/hardware/ADCS_subsystem/estimator/attitude_estimator/process_model>
Runtime <../python_reference/hardware/ADCS_subsystem/estimator/runtime>
```

<!-- Python module pages: generated end -->
