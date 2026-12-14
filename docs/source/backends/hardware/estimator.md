# Attitude Estimator

Attitude estimators fuse gyroscope, magnetometer, Sun sensor, star tracker, and Earth sensor measurements to estimate the attitude quaternion $\hat{\mathbf{q}}$ (scalar first, Hamilton product, mapping inertial vectors into the body frame) and the body rate $\hat{\boldsymbol{\omega}}$. The kinematics are

$$\dot{\mathbf{q}} = -\frac{1}{2} \begin{bmatrix} 0 \\ \boldsymbol{\omega} \end{bmatrix} \otimes \mathbf{q}.$$

The rate is a filter state and the gyroscope is a measurement of it, like any other sensor; there is no gyro-driven propagation. Between sensor samples the filters assume a constant body rate with white angular acceleration of spectral density `acceleration_psd`, so the nominal state propagates as $\hat{\mathbf{q}}_{k+1} = \operatorname{Exp}(-\hat{\boldsymbol{\omega}}\,\Delta t) \otimes \hat{\mathbf{q}}_k$. The augmented filters switch to RK4 integration of Euler's equations (with the known inertia, applied actuator torque and wheel momentum) when an inertia, residual-dipole or external-torque block is enabled.

- `AttitudeEKF` estimates the quaternion directly, with a 7×7 covariance over `[q, ω]`.
- `AttitudeMEKF` keeps a 6×6 covariance over a left (body-frame) attitude error $\delta\boldsymbol{\theta}$ and the rate error. Each update uses the Joseph form $\mathbf{P}^+ = (\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}(\mathbf{I} - \mathbf{K}\mathbf{H})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T$, folds the error into the quaternion, $\hat{\mathbf{q}} \leftarrow \operatorname{Exp}(\delta\boldsymbol{\theta}) \otimes \hat{\mathbf{q}}$, and resets the covariance with $\boldsymbol{\Gamma} = \mathbf{I} + \frac{1}{2}[\delta\boldsymbol{\theta}\times]$ on the attitude block. The equations are in the {doc}`Extended Kalman Filter lesson <../../learning_adcs/extended_kalman_filter>`.
- `AugmentedAttitudeMEKF`, `AugmentedAttitudeUKF` and `AugmentedAttitudeSRUKF` append optional blocks to that state, in this order: sensor biases (for each sensor with `estimate_bias=True`), the six inertia parameters, a body-frame residual magnetic dipole, and a body-frame external torque. Each block is a random walk with its own spectral density.

The position and velocity used by the reference models (magnetic field, Sun and Earth vectors) are the true orbit, or the orbit estimate when an {doc}`orbit estimator <orbit_estimator>` is set with `use_estimated_orbit=True`.

## Unscented filters

`AttitudeSequentialUKF`, `AttitudeBatchedUKF`, `AttitudeSequentialSRUKF` and the augmented UKFs use the same left-multiplicative rotation-vector error as the MEKF. Their covariance reset is exact for an update of any size: the attitude block is transported with the left Jacobian of SO(3),

$$\boldsymbol{\Gamma} = \mathbf{J}_l(\delta\boldsymbol{\theta}) = \mathbf{I} + \frac{1 - \cos\theta}{\theta^2}[\delta\boldsymbol{\theta}\times] + \frac{\theta - \sin\theta}{\theta^3}[\delta\boldsymbol{\theta}\times]^2, \quad \theta = \lVert\delta\boldsymbol{\theta}\rVert,$$

because with $\mathbf{q} = \operatorname{Exp}(\mathbf{e}) \otimes \hat{\mathbf{q}}$ and the estimate moved by $\operatorname{Exp}(\delta\boldsymbol{\theta})$, the error about the new estimate is $\mathbf{J}_l(\delta\boldsymbol{\theta})(\mathbf{e} - \delta\boldsymbol{\theta})$ to first order in $\mathbf{e} - \delta\boldsymbol{\theta}$. The MEKF's $\mathbf{I} + \frac{1}{2}[\delta\boldsymbol{\theta}\times]$ is the first-order form of this; on an isotropic covariance it scales the variance across the update by $1 + \theta^2/4$, where the exact factor is $\sin^2(\theta/2) / (\theta/2)^2$ (1.06 against 0.98 at 0.5 rad, 1.36 against 0.89 at 1.2 rad).

For an $n$-dimensional error state they draw $2n + 1$ sigma points $\hat{\mathbf{x}} \pm \gamma\,\mathbf{S}_i$ from the Cholesky factor $\mathbf{S}$ of $\mathbf{P}$, with

$$\lambda = \alpha^2 (n + \kappa) - n, \quad \gamma = \sqrt{n + \lambda}, \quad w^m_0 = \frac{\lambda}{n + \lambda}, \quad w^c_0 = w^m_0 + 1 - \alpha^2 + \beta, \quad w^m_i = w^c_i = \frac{1}{2(n + \lambda)}.$$

The defaults are $\alpha = 1$ and $\beta = 2$. The six-state filters (`AttitudeSequentialUKF`, `AttitudeSequentialSRUKF`, `AttitudeBatchedUKF`) default to $\kappa = 0$: $\lambda = 0$, $w^m_0 = 0$, $w^c_0 = 2$ and $\gamma = \sqrt{6}$. The augmented filters default to `kappa=None`, which means $\kappa = 3 - n$ for their own $n$ (6 plus the augmented blocks): $\lambda = 3 - n$, $\gamma = \sqrt{3}$, $w^m_0 = 1 - n/3$, $w^c_0 = 3 - n/3$ and $w_i = 1/6$. With $n + \kappa = 3$ the sigma points match the fourth moment of a Gaussian (Julier and Uhlmann, Appendix II: $W^{(0)} = 1 - n/3$); $\beta = 2$ is the value Wan and van der Merwe give as optimal for a Gaussian prior. An explicit number for `kappa` is used as given. The attitude part of each sigma point is applied as $\operatorname{Exp}(\gamma\,\mathbf{S}_i) \otimes \hat{\mathbf{q}}$; if the widest point would rotate more than $2\arcsin 0.95$ (about 144°), the six-state UKFs shrink $\alpha$ for that step so that every point stays on the chart, and the augmented UKFs clip that point's attitude offset. `alpha`, `beta` and `kappa` are constructor arguments.

For the augmented default, the centre mean weight $w^m_0$ is negative for $n > 3$, which the transform allows. The centre covariance weight $w^c_0$ is positive below $n = 9$, zero at $n = 9$ and negative above (12 or more states, for example with two estimated three-axis biases). A negative $w^c_0$ can in principle make a predicted or innovation covariance indefinite; the square-root filters apply the centre point as a Cholesky downdate. With the default weights no indefinite covariance appeared in 180 acquisition and tracking runs of 300 ticks with 9, 12 and 16 states (120 of them with a negative centre weight), and the square-root filter matched the UKF.

### Tuning for acquisition

The spread $\gamma$ decides how a UKF behaves from a loose prior. With $\kappa = 0$ it is $\sqrt{n}$: 2.45 standard deviations for six states, 3.5 for twelve and 4 for sixteen. The augmented filters therefore default to $\kappa = 3 - n$ ($\gamma = \sqrt{3}$), and the six-state filters keep $\kappa = 0$. In tracking (a prior of 0.01 to 0.02 rad) every tuning gives the same NEES to three digits.

Share of ticks with the NEES above its 99.9% chi-square bound, $\kappa = 0$ → $\kappa = 3 - n$, with the prior errors drawn from the prior (a consistent filter gives 0.1%):

| Filter and sensors | Prior 0.2–0.3 rad | 0.5 rad | 0.8 rad | 1 rad |
|---|---|---|---|---|
| Augmented UKF, $n = 9$ (20 runs, 300 ticks) | 3.0 → 2.5% | | 44 → 33% | |
| Augmented UKF, $n = 12$ | 20 → 21% | | 51 → 19% | |
| Augmented UKF, $n = 16$ | 19 → 27% | | 66 → 33% | |
| Six-state UKF, gyroscope + magnetometer (30 runs, 600 ticks) | 1.3 → 2.4% | 5.3 → 7.9% | | 29 → 21% |
| Six-state UKF, + fine Sun and Earth sensors (30 runs, 300 ticks) | 1.3 → 1.7% | 3.1 → 4.5% | | 23 → 17% |
| Six-state UKF in `simulate()` (100 runs, 120 ticks) | 0.4 → 0.7% | 1.3 → 2.3% | 7.2 → 10.2% | 23 → 12% |

- Augmented filters: $\kappa = 3 - n$ is clearly better from 0.8 rad (with 12 states, 6 → 0 of 20 runs more than 10° off after 300 s), because $\gamma = \sqrt{n}$ put the sigma points 3 to 4 standard deviations out. At 0.3 rad the two are close, and with 16 states $\kappa = 0$ is somewhat better. Pass `kappa=0.0` to get the old behaviour.
- Six-state filters: $\kappa = 3 - n = -3$ is worse up to 0.8 rad, by a factor of 1.3 to 2 in overconfident ticks, and better only from about 1 rad (in `simulate()`, 9 → 1 of 100 runs more than 1° off after 120 s). That is why the default stays $\kappa = 0$. Pass `kappa=-3.0` when the prior is about 1 rad per axis or larger.
- A small `alpha` (0.1 or less) makes the filter behave like an EKF and is far worse from every loose prior.
- No tuning makes a Gaussian filter consistent from an error of 90° or more. Every case above 0.5 rad is overconfident in its first ticks, and in a 90° to 150° acquisition with a gyroscope, a magnetometer and fine Sun and Earth sensors about 4% of 960 runs were still more than 10° off after 600 s with either tuning. Start such a filter from a measured attitude instead (for example a TRIAD or QUEST solution), and make the prior covariance cover the real initial error.

- The **sequential** UKF processes one sensor at a time and regenerates the sigma points from the updated covariance before each sensor. The result depends slightly on the sensor order, and the cost grows with the number of sensors.
- The **batched** UKF stacks the valid gyroscope, magnetometer, star tracker and coarse Sun sensor readings of a sample into one measurement vector and one update, which does not depend on their order, at the cost of a larger innovation covariance. Fine Sun and fine Earth sensors are then applied one at a time, in sensor order, each with sigma points drawn again from the estimate so far, exactly as in the sequential UKF: their two angles are far from linear over a wide prior, and stacking them on the prior sigma points made the filter overconfident.
- The **square-root** UKF is sequential, but propagates and updates the Cholesky factor directly (QR decompositions and rank-1 updates), which keeps the covariance positive definite in poorly conditioned cases.

All filters skip readings that are unavailable: a NaN reading (for example a Sun sensor in eclipse or a direction outside a fine sensor's field of view) or a reading from a disabled sensor.

A fine Sun or fine Earth sensor reading that is finite is always used by the UKFs (sequential, batched, square-root and augmented): the reading is the gate, and their sigma points are not tested against the field of view. A sensor with a finite reading that still cannot be used (a predicted measurement that is not finite, or a singular innovation covariance) is skipped with a warning.

## Singular innovation covariance

Every filter and backend uses one test before it solves with an innovation covariance $\mathbf{S}$. $\mathbf{S}$ is first scaled to a unit diagonal, $\hat{\mathbf{S}} = \mathbf{D}\mathbf{S}\mathbf{D}$ with $\mathbf{D} = \operatorname{diag}(\mathbf{S})^{-1/2}$, so the test does not depend on the units of the readings. $\mathbf{S}$ counts as singular when it is not finite, has a non-positive diagonal entry, or has a Cholesky pivot of $\hat{\mathbf{S}}$ at or below $10^{-12}$ (about 4500 machine epsilons). A sequential filter then skips that reading, and every backend prints a warning that ends in `update skipped (innovation covariance is singular)`. The batched UKF keeps the sensor blocks in sensor order while the kept rows pass the test, and drops only the blocks that fail, with the warning `batched UKF sensor <index> update skipped (innovation covariance is singular)`. The square-root filters apply the same test to their factor: $S_{z,ii}^2 / \sum_j S_{z,ij}^2$ is the same scaled pivot.

A magnetometer cannot see a rotation about the field it measures. Its Jacobian therefore has a left null vector $\mathbf{u}$ along the predicted field, $\mathbf{H}^T\mathbf{u} = 0$, and $\mathbf{u}^T\mathbf{S}\mathbf{u} = \mathbf{u}^T\mathbf{R}\mathbf{u}$. With a very precise magnetometer $\mathbf{S}$ is numerically singular along $\mathbf{u}$, even though the reading fully determines the two other axes. When $\mathbf{R}$ is isotropic, the gain does not depend on the variance along $\mathbf{u}$ (this is the QUEST measurement model of Shuster and Oh, whose covariance is singular along the measured direction). For every three-component reading, `AttitudeEKF`, `AttitudeMEKF` and `AugmentedAttitudeMEKF` therefore take $\mathbf{u}$ as the normalized largest cross product of two columns of $\mathbf{H}$. When $\lVert\mathbf{H}^T\mathbf{u}\rVert \le 10^{-6}\lVert\mathbf{H}\rVert_F$, they add $\tfrac{1}{2}\operatorname{tr}(\mathbf{H}\mathbf{P}\mathbf{H}^T)\,\mathbf{u}\mathbf{u}^T$ to the $\mathbf{S}$ used for the gain. The covariance update keeps the true $\mathbf{R}$, and the recorded innovation covariance and NIS use the true $\mathbf{S}$ (NIS is NaN when that $\mathbf{S}$ fails the test). A magnetometer whose bias is estimated has no null direction, because the bias columns make $\mathbf{H}$ full rank, so nothing is added. The unscented filters do not need the term: their $\mathbf{P}_{zz}$ along the field holds the second-order spread of the sigma points, and with a magnetometer variance of $10^{-30}$ T² none of them met the singular test in a 90° cold start.

References: S. J. Julier and J. K. Uhlmann, "Unscented Filtering and Nonlinear Estimation," *Proc. IEEE* 92(3):401–422, 2004, doi:10.1109/JPROC.2003.823141; E. A. Wan and R. van der Merwe, "The Unscented Kalman Filter for Nonlinear Estimation," *Proc. IEEE AS-SPCC Symposium*, 2000; R. van der Merwe and E. A. Wan, "The Square-Root Unscented Kalman Filter for State and Parameter-Estimation," *Proc. ICASSP*, 2001; J. L. Crassidis and F. L. Markley, "Unscented Filtering for Spacecraft Attitude Estimation," *J. Guidance, Control, and Dynamics* 26(4):536–542, 2003.

## Non-recursive determination

`AttitudeQUEST` and `AttitudeTRIAD` resolve attitude from a single frame of vector observations instead of propagating a filter state. They do not propagate between measurements and cost a fraction of one filter step, which makes them cheap enough for compute-constrained operation such as a safe mode. Attached to an `ADCSSubsystem` — or selected per mode with `ADCSMode(estimator=...)` — they run at every subsystem tick: each enabled magnetometer, fine Sun and fine Earth sensor gives one (body, reference) direction pair, the lit coarse Sun sensors are fused by weighted least squares into one Sun direction, and a mounted gyroscope sets the rate directly. A coarse Sun sensor counts as lit when its reading minus bias exceeds three noise standard deviations (any positive reading when it is noise-free). Every direction carries an angular standard deviation $\sigma_i$ from its sensor's noise model (at least $10^{-6}$ rad). Two directions closer than $\sin\theta = 10^{-3}$ in either frame count as parallel; without a non-parallel pair the attitude is held and the attitude block of the recorded covariance is NaN, so covariance conditions cannot fire on it.

`AttitudeQUEST` implements the QUEST algorithm (Shuster–Oh): the maximum-likelihood attitude minimizing the weighted Wahba loss $\sum_i w_i \lVert \mathbf{b}_i - A(\mathbf{q})\,\mathbf{r}_i \rVert^2$ with $w_i = 1/\sigma_i^2$, from the eigenvector of the largest eigenvalue of Davenport's 4×4 matrix (Jacobi eigenvalue algorithm). It records the Shuster–Oh covariance $P = \big[\sum_i \sigma_i^{-2} (I - \mathbf{b}_i \mathbf{b}_i^\top)\big]^{-1}$ of the body-frame rotation error, the error `AttitudeMEKF` uses. In a simulation, `weights` holds one weight per ADCS sensor (in sensor-list order) that multiplies that sensor's information $1/\sigma_i^2$. `AttitudeTRIAD` builds orthonormal frames from two direction pairs and maps one onto the other: exact for consistent pairs and cheaper, but it trusts the primary pair completely and the secondary only for the rotation about it. In the loop the most precise direction is the primary, and the Shuster–Oh TRIAD covariance is recorded.

Both also serve offline as warm starts: `AttitudeQUEST.resolve(bodies, references)` and `AttitudeTRIAD.resolve(b1, b2, r1, r2)` return a scalar-first quaternion that initializes a recursive filter such as `AttitudeMEKF`.

`AttitudeREQUEST(rho=1.0)` is recursive QUEST (REQUEST, Bar-Itzhack). It combines directions from successive ticks. A magnetometer alone can determine attitude once its inertial field direction has turned enough along the orbit. A single fixed reference leaves rotation about that direction unknown, even if gyroscope error turns the measured vectors apart.

REQUEST uses the same directions and angular uncertainties as `AttitudeQUEST`. Each pair of body and reference directions contributes to the profile $B = \sum_i a_i\rho^j \mathbf{b}_i \mathbf{r}_i^\top$, where $a_i = 1/\sigma_i^2$ and $j$ counts subsequent direction updates. The estimator stores $B$ divided by the faded weight sum $m$. It updates $m \leftarrow \rho m + \delta m$ to keep the decay consistent. The paper's summary uses $m + \delta m$, which agrees for `rho=1`. If the gyro has an unestimated bias, $\rho = e^{-T/\tau}$ gives about $\tau$ seconds of memory when direction updates are $T$ seconds apart.

The attitude covariance is $P = F^{-1} U F^{-1}$, where $F = \sum_i a_i\rho^j (I - \mathbf{b}_i\mathbf{b}_i^\top)$ uses body directions turned into today's frame. $U$ is the covariance of the weighted attitude error. With `rho=1` and an exact gyroscope, $U=F$ and this is the Shuster–Oh covariance over every direction received so far.

The previous gyro rate turns the memory over $\Delta t$ by $\Phi = \exp(-[\boldsymbol{\omega}\times]\Delta t)$. If a reading is missing, the same sample continues to drive the turn. REQUEST keeps its noise covariance $N$ and the cross covariance $X$ of the weighted error with that sample's error. For the rotated $F$, set $L = \Delta t F\Phi$ and $Y = \Phi X$. The update is $U \leftarrow \Phi U \Phi^\top + L N L^\top + Y L^\top + L Y^\top$ and $X \leftarrow Y + L N$. A fresh sample then replaces the rate and $N$ and clears $X$. New directions fade $X$ by $\rho$ and $U$ by $\rho^2$ before adding their body information to $U$. At rest, starting with an independent sample and no direction updates, one reading held for 10 s adds $100N$ to the attitude covariance. Ten independent readings held for 1 s each add $10N$.

The estimator checks both $F$ and the inertial information $G = \sum_i a_i\rho^j (I - \mathbf{r}_i\mathbf{r}_i^\top)$. The gyro never turns $G$. For each $M$ in $F,G$, the inverse must have positive diagonal entries and the faded direction count $n$ must satisfy $n\operatorname{tr}(M^{-1}) \le 1/25$. To reject numerical rank loss even with large weights, REQUEST also requires $8\epsilon n\operatorname{tr}((M/m)^{-1}) < 1$, where $\epsilon$ is double-precision machine epsilon. Scaling all weights leaves this rank test unchanged.

Without a solution, REQUEST holds the attitude and records a NaN attitude covariance. The rate block stays zero. The memory starts empty on first use, on `reset_estimator` and on a switch to a different estimator instance. Reusing the same instance across adjacent modes preserves its history. For handover, REQUEST follows the same rules as QUEST.

Estimators selected per state machine mode switch on the sensor tick on which the mode changes, in all three backends: the state machines step first, then the new estimator is loaded, updated with that tick's readings, and handed to the controller. It starts from its own prior, and the live estimate is carried into it through the named blocks below (see *Handing an estimate between estimators*): blocks both estimators have carry their means and covariance, with cross terms; blocks only the new one has (a sensor bias, say) start at its prior; the rest are dropped; the 7×7 EKF covariance converts at the mean. A block whose covariance is not finite, as the attitude block on a QUEST or TRIAD tick without a solution, keeps the new estimator's prior covariance; its mean still carries. QUEST and TRIAD have no rate covariance, so the rate block also keeps the new estimator's prior when leaving them (the rate itself carries). Entering QUEST or TRIAD carries the attitude and rate only: they write their own attitude covariance each tick. `ADCSMode(..., reset_estimator=True)` takes the new estimator's prior instead, also when the mode keeps the same estimator. A mode without an estimator (when the subsystem has none) records NaN estimates and holds the attitude and rate; the next estimator starts from them with its own prior covariance. Plain and augmented estimators, and the EKF, can share one state machine; augmented estimators in one run must share one augmented layout (the same estimated blocks and sensor biases). The recorded `estimated_covariance` is as wide as the largest covariance of the run: a smaller one fills its first $n^2$ entries (row-major) and leaves NaN after them, and the augmented fields are NaN while a plain filter runs.

References: M. D. Shuster and S. D. Oh, "Three-Axis Attitude Determination from Vector Observations," *Journal of Guidance and Control* 4(1):70–77, 1981; G. Wahba, "A Least Squares Estimate of Satellite Attitude," *SIAM Review* 7(3):409, 1965; H. D. Black, "A Passive System for Determining the Attitude of a Satellite," *AIAA Journal* 2(7):1350–1351, 1964. I. Y. Bar-Itzhack, "REQUEST: A Recursive QUEST Algorithm for Sequential Attitude Determination," *Journal of Guidance, Control, and Dynamics* 19(5):1034–1038, 1996.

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
   With ``fine_sensor_underweighting`` on (default off), a fine Sun or Earth
   sensor update adds to its noise covariance ``R`` the covariance of the
   angle curvature that the sigma points cannot see, computed from the prior
   (the cross terms of ``(1/2) tr(H_a P H_b P)``). It scales with the fourth
   power of the prior width and has no tuning parameter. It never reaches
   exactly zero: with a 1 mrad sensor it is below 1% of ``R`` for a prior
   under about 0.01 rad.

.. cpp:class:: AttitudeSequentialSRUKF

   Sequential Square-Root Unscented Kalman Filter for attitude estimation.
   With ``fine_sensor_underweighting`` on (default off), a fine Sun or Earth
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

.. cpp:class:: AugmentedAttitudeSRUKF

   Augmented square-root UKF with optional sensor bias, inertia, residual dipole and external torque states.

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
   With ``fine_sensor_underweighting`` on (default off), a fine Sun or Earth
   sensor update adds to its noise covariance ``R`` the covariance of the
   angle curvature that the sigma points cannot see, computed from the prior
   (the cross terms of ``(1/2) tr(H_a P H_b P)``). It scales with the fourth
   power of the prior width and has no tuning parameter. It never reaches
   exactly zero: with a 1 mrad sensor it is below 1% of ``R`` for a prior
   under about 0.01 rad.

.. describe:: struct AttitudeSequentialSRUKF

   Sequential Square-Root Unscented Kalman Filter for attitude estimation.
   With ``fine_sensor_underweighting`` on (default off), a fine Sun or Earth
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

.. describe:: struct AugmentedAttitudeSRUKF

   Augmented square-root UKF with optional sensor bias, inertia, residual dipole and external torque states.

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

The sensor model, eclipse handling, the other sensors and the augmented estimators are unchanged. The augmented estimators still linearise (or pass sigma points through) the clipped cosine law. `censored_measurement_terms` and `censored_measurement_update` take their limits as arguments, so other saturating channels can use them; only the coarse Sun sensor does.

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
| `residual_dipole` | 3 | Body residual dipole [A m²] |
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
Runtime <../python_reference/hardware/ADCS_subsystem/estimator/runtime>
```

<!-- Python module pages: generated end -->
