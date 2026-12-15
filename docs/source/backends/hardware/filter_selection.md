# Choosing and checking an attitude filter

## Acquisition and tracking

Start with two questions. How far can the initial attitude be from truth?
Which rotations can the available sensors actually observe?

With two well-separated reference directions, QUEST or TRIAD can provide a
starting attitude. Start the recursive estimator on fresh samples to avoid
counting the same information twice. A single Sun direction leaves rotation
about the Sun line unobserved. A gyro measures rate and cannot supply that
missing absolute orientation. Keep uncertainty around that axis until another
direction or a change in geometry supplies information. Direct initialization
from a known attitude is also supported.

For a six-state multiplicative filter the first three errors are rotation
vectors in radians and the last three are rate errors in rad/s. For independent
one-sigma errors of 5° and 0.1°/s on each axis, use

```python
import numpy as np

sigma = np.deg2rad([5.0] * 3 + [0.1] * 3)
P0 = np.diag(sigma**2)
```

Use the covariance of the **initial estimate**, including any known
correlations. A tracker noise specification alone describes a different
quantity. The direct quaternion EKF uses seven states and needs its own
initial covariance. Augmented filters also need priors for their added states.

## Sequential, batched and square-root updates

- Start with the sequential UKF for mixed nonlinear observations. It draws
  new sigma points around each corrected estimate. Sensor list order can
  change the result. When comparing orders, replay the same readings for
  each physical sensor. Moving a sensor in the list also changes its
  random stream, even at a fixed seed.
- The batched UKF evaluates the measurements of a joint update about one
  prior. This avoids repeated regeneration within that update, at the cost
  of solving a larger system. Use it when simultaneous measurements are
  close to linear over the prior or when a joint innovation matters.
- The sequential SRUKF works with a Cholesky factor, using QR and rank-one
  updates and downdates. It is useful when covariance conditioning is a
  concern. It shares the sequential filter's sensitivity to nonlinear
  measurements and initial conditions.

In the repository's `run_tracking` example, the spherical spacecraft starts
with a 0.439 rad attitude error. It has a gyro, magnetometer and unobscured
star tracker. With RK4 at 0.25 s, updates every second and seed 11, all
three six-state variants on all three backends gave about 0.000222 rad
error after the initial update. The maximum error from 60 to 120 s was
about 0.000185 rad for each. This example has an immediate absolute
attitude measurement. Repeat the check with realistic outages and larger
initial errors before choosing a filter for acquisition.

## Spread and consistency

For an error dimension $n$, the nominal multiplier on a covariance-factor
column is $\alpha\sqrt{n+\kappa}$. At $n=6$, $\alpha=1$ and $\kappa=0$,
a one-radian isotropic attitude prior therefore places points about 140°
from the mean. A detector can see the target at the mean while those
predictions face away. Changing the spread changes the weights too.
Compare settings using the same initial covariance and measurements.
Report both time to acquire and consistency after acquisition. A smaller
reported covariance alone does not establish better accuracy.

Check how far a sigma point can rotate between updates due to **rate
uncertainty**. At zero nominal rate, an independent rate error with
standard deviation $\sigma_\omega$ displaces a constant-rate sigma point
by $\alpha\sqrt{n+\kappa}\,\sigma_\omega\Delta t$ radians over one filter
interval $\Delta t$. Use the effective spread if the filter reduces
$\alpha$ to limit the initial attitude offsets.

Beyond $\pi$, the shorter rotation back to the mean can point the other way.
At $2\pi$ the point returns to the same attitude. With six-state defaults,
zero initial attitude uncertainty and $\sigma_\omega=1$ rad/s on one axis,
one such turn takes $2\pi/\sqrt{6}\approx 2.57$ s. The predicted attitude
covariance can then miss the effect of that rate uncertainty. Try a shorter
filter interval with the same prior and process noise model.

For a nonsingular Gaussian innovation $r$ with covariance $S$, normalized
innovation squared (NIS) is $r^T S^{-1}r$. Compare against a chi-square
distribution with as many degrees of freedom as independent residual
components in **that update**. With two valid three-axis gyros and no other
sensors, the sequential filters record the last conditional innovation
(three components). The batched filter records NIS for the joint update
(six components). The fixed-width diagnostic vector cannot represent all
six at once. In `test_gyro_innovation.py` the corresponding scores are
3.44 and 17.18 with identical posterior rates. Evaluate consistency over
many trials, including missed and rejected readings separately.

## Resolving a spin-up

Check the time between filter updates, `dt * adcs.N`, as well as the
integration step. In a constant-rate MEKF with only a gyro, a large
unmodelled acceleration can produce large attitude corrections. The
first-order covariance reset multiplies variance perpendicular to a
correction of magnitude $d$ by $1+d^2/4$ for an isotropic block. Repeated
large corrections can drive that approximation outside its useful range.

For the wheel spin-up in `test_obc_conditions_conformance.py`, the target
rate is 0.5 rad/s. A 10 s interval spans 5 rad at that rate. The resolved case uses
0.5 s, or 0.25 rad per update. This interval is specific to that scenario.
Reduce the interval and check convergence, rate errors and covariance
together. Choose process noise consistent with the acceleration the
predictor cannot model. A small covariance can coexist with a large rate error.
