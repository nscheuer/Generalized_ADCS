# Orbit Estimator

Orbit estimators turn the readings of the satellite's GNSS receivers into an
estimate of the inertial (GCRF) position and velocity,
$\hat{\mathbf{x}} = [\hat{\mathbf{r}}, \hat{\mathbf{v}}]$, with a 6×6
covariance $\mathbf{P}$. They run at every ADCS sensor tick (every
`ADCSSubsystem.N` steps), before the attitude estimator. The same two
estimators exist in the Python, C++ and Rust backends.

- `OrbitGNSS` is a pass-through: the estimate is the first enabled receiver's
  reading and $\mathbf{P}$ is that receiver's measurement covariance. A tick
  without a reading keeps the last estimate. Before the first reading there is
  no estimate.
- `OrbitEKF(position, velocity, covariance, process_noise, gravity_degree=2)`
  is an extended Kalman filter on $\mathbf{x}$.

```{warning}
During a GNSS outage, `OrbitGNSS` holds the last position, velocity and
covariance unchanged while the spacecraft keeps moving. A held fix is still
finite, so `on_missing="inhibit"` does not detect that it is stale. An
attitude filter can predict the wrong magnetic field at that position and
report a small uncertainty even when its attitude estimate is far off.

If you expect outages, consider `OrbitEKF` and test the longest expected
gap. Check orbit error, attitude estimation error and actual pointing error
separately.
```

## Orbit EKF

Between ticks the filter predicts with one RK4 step of

$$\dot{\mathbf{r}} = \mathbf{v}, \qquad
\dot{\mathbf{v}} = -\frac{\mu}{r^3}\mathbf{r} + \mathbf{a}_{J_2}(\mathbf{r}),$$

$$\mathbf{a}_{J_2} = \frac{3 J_2 \mu R_e^2}{2 r^5}
\begin{bmatrix} x\,(5z^2/r^2 - 1) \\ y\,(5z^2/r^2 - 1) \\ z\,(5z^2/r^2 - 3) \end{bmatrix},$$

over the time since the last tick. `gravity_degree=0` drops the J2 term. The
constants are those of the GenADCS J-gravity model ($\mu = 3.986004415\times10^{14}$
m³/s², $R_e = 6378136.3$ m, $J_2 = 1.082626173852222\times10^{-3}$). Use the EGM2008
reference radius with these coefficients. The WGS 84 semi-major axis
(6378137 m) serves a different purpose in geometry and altitude calculations.
The filter omits drag and higher zonal terms, so `process_noise` must cover them.

The covariance propagates with the state transition matrix of the RK4 step
itself, built from the stage Jacobians $\mathbf{A}_i = \partial \mathbf{f} / \partial \mathbf{x}$
at the four stage states:

$$\mathbf{D}_1 = \mathbf{A}_1,\;
\mathbf{D}_2 = \mathbf{A}_2(\mathbf{I} + \tfrac{h}{2}\mathbf{D}_1),\;
\mathbf{D}_3 = \mathbf{A}_3(\mathbf{I} + \tfrac{h}{2}\mathbf{D}_2),\;
\mathbf{D}_4 = \mathbf{A}_4(\mathbf{I} + h\mathbf{D}_3),$$

$$\boldsymbol{\Phi} = \mathbf{I} + \tfrac{h}{6}(\mathbf{D}_1 + 2\mathbf{D}_2 + 2\mathbf{D}_3 + \mathbf{D}_4),
\qquad \mathbf{P}^- = \boldsymbol{\Phi}\mathbf{P}\boldsymbol{\Phi}^T + \mathbf{Q}.$$

$\mathbf{Q}$ (`process_noise`) is a discrete 6×6 matrix added once per tick.
The first tick only updates. Each finite GNSS reading $\mathbf{z}$ is a direct
measurement of $\mathbf{x}$ ($\mathbf{H} = \mathbf{I}$):

$$\mathbf{K} = \mathbf{P}^-(\mathbf{P}^- + \mathbf{R})^{-1},\quad
\hat{\mathbf{x}}^+ = \hat{\mathbf{x}}^- + \mathbf{K}(\mathbf{z} - \hat{\mathbf{x}}^-),\quad
\mathbf{P}^+ = (\mathbf{I} - \mathbf{K})\mathbf{P}^-(\mathbf{I} - \mathbf{K})^T + \mathbf{K}\mathbf{R}\mathbf{K}^T.$$

Several receivers are applied one after another, which equals the stacked
update. Disabled, masked or NaN readings are skipped; a tick with none only
predicts. GNSS bias is not estimated.

## Measurement noise

The 3.0 `GNSS` sensor measures inertial position and velocity with a full 6×6
inertial noise covariance. By default (`measurement_noise_frame="sensor"`)
that matrix is $\mathbf{R}$, cross terms included. With
`measurement_noise_frame="ecef"` the diagonal of each 3×3 block is read as
per-axis variances in Earth-fixed axes, and each block becomes
$\mathbf{C}\,\mathbf{D}\,\mathbf{C}^T$ with $\mathbf{C}$ the ECEF-to-GCRF
rotation at the measurement epoch, as GenADCS 0.2.2 did for its Earth-fixed
receiver.

## Using the estimate

```python
adcs = ADCSSubsystem(sensors=[GNSS(noise, np.zeros(6)), ...], estimator=AttitudeMEKF(...),
                     orbit_estimator=OrbitEKF(r0, v0, P0, Q))
fmt = ResultsFormat(estimated_position=True, estimated_velocity=True, estimated_orbit_covariance=True)
```

New runs take their navigation source from `OnboardInputs`. Even with
`use_estimated_orbit=False`, the default is `orbit="estimated"`. The old
flag applies only to replay of runs saved before `OnboardInputs`.

With `orbit="estimated"`, the OBC, controller and attitude filter use
onboard navigation. An orbital condition before the first
measurement requires a prior. An attitude filter may also need an orbit to
predict environmental torques or compute magnetic, Sun and Earth references.
If a required orbit is missing, the run stops unless the caller selected
`on_missing="inhibit"`. The filter cannot use a later GNSS fix to fill an
earlier interval. With `orbit="ideal"` these consumers use the simulated
orbit even if an orbit estimate is also being recorded. See
{doc}`Onboard inputs <obc_subsystem>` for the other state sources.

With an orbit estimator and the default `orbit="estimated"`, a
controller that needs an orbit uses the navigation solution after the
current GNSS sample. If no receiver has supplied a fix and the filter
has no prior, the first such command now stops the run. Older runs used
the true spacecraft position and velocity before the first fix.

For example, a spacecraft with `OrbitGNSS` can coast with its receiver
off, then enable it on entry to nadir pointing. A fix on the entry tick
is sufficient. If the mission needs to point before the first fix, supply
an `OrbitEKF` prior. After a fix, `OrbitGNSS` keeps its last solution
through a dropout. Fixed quaternion, rate and inertial vector goals need
no navigation solution. Neither do B-dot, B-cross and passive modes.

Set `onboard_inputs=OnboardInputs(orbit="ideal")` to use the physical orbit
in flight software while recording the navigation estimate. Sensor generation
and the geometric `goal_attitude` and `goal_rate` logs always use the physical
orbit. Eclipse, station and field-of-view conditions on the OBC use the
selected onboard orbit. A biased orbit prior can therefore change the
predicted time of contact without changing the physical station geometry.

The `expected_reading_missing` counter uses the orbit selected for the attitude
estimator. For example, a biased GNSS reading can put the estimated spacecraft
in sunlight while the simulated spacecraft is in eclipse. The fine Sun sensor
then returns no reading. If the filter expects the Sun in its field of view,
the counter increases. With `orbit="ideal"` the filter sees the
eclipse too, so the counter stays at zero.

`estimated_position` (3), `estimated_velocity` (3) and
`estimated_orbit_covariance` (36, row-major) are recorded at sensor ticks and
NaN before the first estimate. The `record` argument of an estimator turns
them on, like the attitude estimators. In a constellation the orbit estimator's
`record` applies only to its own satellite. A field selected on `ResultsFormat`
applies to every member and requires an orbit estimator on each one. Samples
between a member's sensor ticks contain NaN. Each estimator also has
`prepare()` and `update(estimate, measurements, measurement_noises, dt,
julian_date)` for use outside `simulate()`, and an `OrbitEstimate` has
`to_dict()` with `position`, `velocity`, `covariance` and `julian_date`.

## Differences from GenADCS 0.2.2

- The estimate is plain arrays (`OrbitEstimate`), not an `EstimatedOrbital_State`.
- The default measurement noise is the sensor's inertial 6×6 matrix; the 0.2.2
  ECEF-axis rotation is the `"ecef"` option. Position-only readings no longer
  exist, so their paths are dropped.
- The state transition matrix is the exact RK4 Jacobian. 0.2.2 returned each
  block of it transposed; the difference is below $10^{-9}$ for steps up to
  10 s and about $10^{-7}$ at 60 s.
- Joseph-form update instead of $(\mathbf{I} - \mathbf{K}\mathbf{H})\mathbf{P}$ with symmetrisation.
- `gravity_degree` (0 or 2) is new; the constants are the 3.0 gravity model's.
- The estimator runs at the sensor tick, not every step, and skips masked
  receivers; the pass-through uses the first enabled receiver.
- Choose `OnboardInputs(orbit="ideal")` where an earlier script used `use_estimated_orbit=False`.

References: O. Montenbruck and E. Gill, *Satellite Orbits*, Springer, 2000;
B. D. Tapley, B. E. Schutz and G. H. Born, *Statistical Orbit Determination*,
Elsevier, 2004; Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with
Applications to Tracking and Navigation*, Wiley, 2001 (NEES test used in the
tests).

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.base
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.orbit_gnss
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.estimator.orbit_estimator.orbit_ekf
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::estimator::orbit

.. cpp:class:: OrbitEstimator

   Validated configuration shared by the orbit estimators.

.. cpp:class:: OrbitGNSS

   GNSS pass-through orbit estimator.

.. cpp:class:: OrbitEKF

   Six-state GCRF orbit extended Kalman filter.

.. cpp:struct:: OrbitEstimate

   Run-time position, velocity and covariance estimate.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct OrbitEstimator

   Validated configuration shared by the orbit estimators (``orbit_gnss`` and ``orbit_ekf`` build it).

.. describe:: struct OrbitEstimate

   Run-time position, velocity and covariance estimate.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Base <../python_reference/hardware/ADCS_subsystem/estimator/orbit_estimator/base>
Orbit EKF <../python_reference/hardware/ADCS_subsystem/estimator/orbit_estimator/orbit_ekf>
Orbit GNSS <../python_reference/hardware/ADCS_subsystem/estimator/orbit_estimator/orbit_gnss>
Runtime <../python_reference/hardware/ADCS_subsystem/estimator/orbit_estimator/runtime>
```

<!-- Python module pages: generated end -->
