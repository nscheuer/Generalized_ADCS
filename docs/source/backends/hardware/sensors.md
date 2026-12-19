# Sensors

ADCS sensors model noisy, biased, and misaligned measurements. For a vector sensor, a common model is

$$\tilde{\mathbf{y}} = \mathbf{R}_{\mathcal S \leftarrow \mathcal B} \, \mathbf{y}_{\text{true}} + \mathbf{b} + \boldsymbol{\eta}, \quad \boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}).$$

`Gyroscope.jacobian_angular_velocity()` returns the body-to-sensor rotation
$\mathbf{R}_{\mathcal S \leftarrow \mathcal B}$, including misalignment.
It describes the ideal rate before scale-factor error and saturation.
The additive bias is already in sensor axes, so `jacobian_bias()` is the identity.

`FineSunSensor` and `FineEarthSensor` take two `fov_half_angles` in radians,
one for each sensor plane (XZ and YZ). Each must satisfy $0 < \theta \le \pi/2$.

`GNSS` readings feed the {doc}`orbit estimators <orbit_estimator>`; the
attitude estimators do not use them.

An `Accelerometer` measures specific force in m/s². Divide the sum of the
non-gravitational forces (drag, solar radiation pressure, thrust and body-fixed
forces) by the spacecraft mass. A clean sample in free fall is zero, even with
zonal gravity and the gravity of the Sun and Moon enabled.

At a plant tick, including time zero, the accelerometer sees the new
body-fixed disturbance draw held for the step beginning at that tick.
With `Solver(ignore_thruster_force=True)`, thrust still turns the spacecraft
but contributes no translational acceleration to the orbit or accelerometer.
The reading models specific force at the centre of mass. A mounting offset
does not add centripetal or tangential acceleration.

`simulate()` accepts the built-in sensor classes of any backend and copies
their settings once at the start. A subclass is rejected, because its methods
would not run during the simulation. To implement a new sensor, see
[Adding a sensor](../../contributing/adding_a_sensor.md).

Each discovered sensor module has its own API page in the list below. Sphinx
renders its public classes, methods, and mathematical docstrings from source.

(sensor-bias-models)=
## Bias models

The `bias` argument of a sensor is a constant vector or a
[bias model](../bias/index.md): `Bias`, `FixedBias`, `LinearDrift`,
`RandomWalkBias` or `ScaleFactorError`. With a model the reading is

$$\tilde{\mathbf{y}} = \operatorname{sat}\!\left((\mathbf{1} + \mathbf{f}) \odot \mathbf{R}_{\mathcal S \leftarrow \mathcal B} \, \mathbf{y}_{\text{true}} + \mathbf{b}(t) + \boldsymbol{\eta}\right),$$

where $\mathbf{f}$ is the scale-factor error and $\mathbf{b}(t)$ drifts and
random-walks as the model says. This works the same on the Python, C++ and
Rust backends.

- `sensor.bias` is the current bias vector and `sensor.bias_model` the model
  the sensor owns (a copy, sized to the sensor output).
- `simulate()` advances the bias once per sensor tick;
  `sensor.advance_bias(elapsed_seconds)` does it for a standalone sensor.
- By default the estimator uses the configured initial bias. With
  `estimate_bias=True` on a supported sensor, an augmented filter uses its
  own bias estimate. Set the initial estimate and its uncertainty in the
  {ref}`estimator configuration <magnetic-bias-uncertainty>`.
  A plain filter has no bias states.
- `AutonomousStarTracker` applies no bias: it stores and ignores a constant
  vector and raises `ValueError` for a bias model.

## Noise draws for direct kernel calls

Sensor classes and `simulate()` manage their own draws. When calling the
Rust measurement kernels through Python, pass `noise_draw` whenever
`with_noise=True`. The draw contains independent standard normal samples.
Use a scalar or a one-element array for a coarse Sun sensor, two components for a fine Sun or
Earth sensor, three for a gyroscope, accelerometer, magnetometer or star
tracker, and six for GNSS. The rotation-noise quaternion helper always
requires a three-component draw. A missing required draw raises `ValueError`.

The Python kernels also require a draw for each noisy measurement. Use a
one-element array for the coarse Sun sensor and the vector sizes above for
the other sensors. A missing draw raises `ValueError`. In native C++, the
vector, rate, acceleration and fine-direction kernels throw
`std::invalid_argument` if noise is enabled with a null draw pointer.
For a clean reading, set `with_noise=False` and omit the draw or pass
a null pointer in C++.

### Migrating native Rust calls

In `sensors::kernels`, replace the final `with_noise, draw` pair by
`MeasurementNoise::Off` for a clean reading or
`MeasurementNoise::Draw(z)` for a noisy reading. A draw is now part of the
noisy variant, so the compiler checks its presence and width. For example,
a gyroscope uses `MeasurementNoise::Draw([0.5, -1.0, 0.25])`. The rotation
noise helper takes a three-element array directly. GNSS takes a
`[f64; 6]` draw and a `[[f64; 6]; 6]` Cholesky factor, also the new type
of `GNSS::noise_cholesky`.

Construct standalone Rust sensors with `new`. Cloning a sensor copies its
current counter, then each copy advances independently. `FineSunSensor` and
`FineEarthSensor` now use distinct Rust types so each can select its own
noise stream. Keep the two heads in separate variables or a tuple if you
previously stored them in a single typed array.

(standalone-sensor-streams)=
## Standalone measurement and bias streams

On all three backends, direct sensor calls use a deterministic Philox
stream for each instrument kind. A gyroscope and a magnetometer can share
a seed without sharing errors. Two **gyroscopes** with the same seed
replay the same standard-normal draws. Use the unsigned 64-bit seed as the
device identifier within each kind. Assign distinct seeds before the first
read and reuse the same device-to-seed mapping for replay.

```python
gyro_a.seed = 13
gyro_b.seed = 14
```

The default seed is zero. Measurement noise and the random walk use
separate counters starting at zero. Calling `advance_bias` with an explicit
draw leaves the random counter unchanged. Assigning `.seed` selects a new
key without resetting either counter. In native Rust or its Python binding,
`sensor.reset_noise_seed(37)` selects the seed for both streams and restarts
only the measurement counter. Construct a fresh sensor to replay both
streams from the initial bias.

For reproducibility, the Philox stream word is `0x40000100 + k` for a
reading and `0xC0000100 + k` for a bias walk. Values of `k` from 0 to 7
identify the gyroscope, magnetometer, star tracker, coarse Sun sensor,
fine Sun sensor, fine Earth sensor, GNSS and accelerometer, in that order.
This changes seeded standalone draws. In `simulate()` the run seed,
subsystem tick and sensor list position still select each draw.

## Coarse Sun sensor acceptance

The half-angle limits light reaching the photodiode. For example, at 60°
incidence a sensor with unit sensitivity receives 0.5 through a 75° cone
and zero through a 30° cone. Direct sunlight and reflected light from
Earth are checked separately against the same cone. Bias, noise and
output clipping still apply to a shaded diode. Eclipse and disabled
sensor handling are unchanged.

The estimators apply the cone to their predicted direct signal. At a
sharp optical boundary, a local derivative cannot represent a jump in
brightness. Check acquisition with realistic pointing uncertainty when
using a narrow baffle.

## Earthshine on coarse Sun sensors

A photodiode cannot tell direct sunlight from sunlight reflected off the
Earth. `CoarseSunSensor(..., albedo=0.3)` adds this earthshine to the
reading in all three backends. Outside the cone, the contribution from
nadir is zero. When nadir lies inside the cone, the contribution is

$$y_\oplus = k\, a \left(\frac{R_\oplus}{|\mathbf{r}|}\right)^2
\max(\hat{\mathbf{r}}\cdot\hat{\mathbf{s}}_\oplus, 0)\,
\max(\mathbf{n}\cdot\hat{\mathbf{n}}_{\text{nadir}}, 0).$$

Here $k$ is the sensitivity, $a$ the albedo, $\mathbf{r}$ the satellite
position, $\hat{\mathbf{s}}_\oplus$ the Sun direction from the Earth's centre
and $\mathbf{n}$ the sensor normal. The third factor is the solar elevation
at the sub-satellite point, so the term is zero over the night side.

- `albedo` is keyword-only and defaults to 0 (off). 0.3 is the usual global
  mean. `earth_radius` defaults to 6378137 m (WGS84).
- The term is added before bias, noise and saturation. The scale-factor error
  scales it too. In eclipse the reading stays `NaN`. It draws no random
  numbers, so seeded runs keep their noise.
- `simulate()` adds it to the truth readings only. The filters predict only
  direct sunlight admitted by the cone, so earthshine is an unmodelled
  error for them.
- The measurement and Jacobian methods take an optional `position`
  (satellite, inertial, m). Then `sun_inertial` must be the satellite-to-Sun
  vector in metres. `earthshine_measurement(sun, attitude, position)` gives
  the term alone. In Rust these are the `*_at` methods.

The model is GenADCS 0.2.2's `SunSensorWithEarthshine`: the Earth is one
Lambertian point at the sub-satellite point. It leaves out the integration
over the visible disc (Bhanderi and Bak 2005), the latitude and cloud
dependence of the albedo, and the lit crescent seen from inside the umbra.
See {doc}`../../contributing/citations`.

## Star tracker exclusion angles

`AutonomousStarTracker` has no solution while either exclusion holds:

- **Sun:** the angle from the boresight (+Z) to the Sun is strictly less
  than `fov_half_angle`. This Sun exclusion half-angle defaults to 30°
  ($\pi/6$ radians). Use the specification for your tracker and baffle.
  The accepted range is $(0,\pi]$ radians. A 120° cone excludes a Sun
  100° off axis, including when it is behind the tracker. At exactly
  the configured angle the Sun alone does not block a solution.
- **Earth:** the boresight's angle from nadir is at or below
  $\arcsin(R_E/r)$ plus `earth_limb_margin`, where $r$ is the distance to
  Earth's center and $R_E = 6{,}378{,}137$ m (spherical Earth). The check is
  always applied. The default margin `0.0` rejects any boresight that
  intersects or grazes Earth; a positive margin adds clearance beyond the
  limb, even if the sum exceeds 90°. Margins must be finite and in
  $[0,\pi]$.

A 30° baffle is available on both the [ST200](https://www.aac-clyde.space/satellite-components/st200-star-tracker/)
and the [Terma T1](https://www.terma.com/media/pokirm23/2-pager-_t1-star-tracker.pdf).
Use the Sun avoidance angle for your baffle, which can differ from the
optical field of view.

Earlier builds capped the Sun exclusion at 90° even when the configured
angle was larger. Loading those saved runs preserves the cap. In an old
script with an omitted angle or an angle above 90°, use
`fov_half_angle=np.pi / 2` to keep the old behavior. Explicitly setting
`np.pi` now blocks every Sun direction except exactly opposite the boresight.

For example, a tracker with a 30° Sun exclusion and a 15° Earth limb
clearance uses `fov_half_angle=np.deg2rad(30), earth_limb_margin=np.deg2rad(15)`.

Simulation supplies the spacecraft-to-Earth vector automatically. When
calling `availability` directly, pass the full inertial vector in metres as
`earth_inertial` along with the attitude. Its norm gives $r$. A unit vector,
a nonfinite range or a range at or below the surface gives no solution.
Omitted directions are skipped.

## Star tracker gates

On top of the Sun and Earth exclusions above, two optional gates, restored
from GenADCS 0.2.2, are off by default so existing runs do not change:

- `moon_exclusion_half_angle` blinds the tracker while the Moon centre lies
  within that angle of +Z. Angles above 90° extend behind the sensor.
- `min_stars` makes the tracker report only while at least that many catalogue
  stars lie within `star_fov_half_angle` (default 10 deg) of +Z and outside
  the Earth and Moon discs. In `simulate()`, star occlusion uses the same
  6,378,137 m sphere as the boresight limb check, even when the environment
  has a different reference radius.

Set `Environment.star_catalogue` once to give all trackers a common sky.
For `min_stars > 0`, a tracker uses its own explicit catalogue first, then
the environment catalogue. If neither is set it uses `StarCatalogue.default()`,
the 30 bright stars of 0.2.2. Passing `StarCatalogue.default()` directly to
a tracker pins that catalogue even when the environment supplies another.
With `min_stars=0`, the catalogue has no effect.

```python
from GenADCS.backends.python.environment import DE421, Environment, StarCatalogue

env = Environment(ephemeris=DE421(), star_catalogue=StarCatalogue.bright_star(5.0))
tracker = AutonomousStarTracker(position, orientation, misalignment, 1.0, noise, bias,
                                np.deg2rad(30.0), min_stars=3,
                                moon_exclusion_half_angle=np.deg2rad(20.0))
```

Pass `env` to `simulate()` or `simulate_constellation()`. The simulation resolves
the catalogue at setup and leaves the original tracker unchanged. A standalone
`tracker.availability(...)` has no environment, so it uses the tracker's own
catalogue or the 30-star fallback. The saved result retains the catalogue used
by the run for `to_satellite()` and the viewer. `result.to_inputs()` returns
the tracker and the environment as they were given.

`simulate()` looks the Moon up in DE421 only when a tracker uses a gate. The
same keywords work on the C++ and Rust trackers, and each backend accepts a
`StarCatalogue` from any backend.

### Star catalogues

`StarCatalogue` (in `GenADCS.backends.<backend>.environment`) holds fixed
inertial (ICRS/J2000) star directions with visual magnitudes, sorted
brightest first. Parallax, proper motion and aberration are neglected.

- `StarCatalogue.default()`: the 30 bright navigation stars of GenADCS 0.2.2.
- `StarCatalogue.bright_star(max_vmag=6.5)`: the Yale Bright Star Catalogue,
  5th revised edition (Hoffleit and Warren 1991, CDS catalogue V/50). The CDS
  file ships unchanged with GenADCS and each backend reads it natively. 9,096
  of its 9,110 records have a position; 8,404 of those have Vmag <= 6.5.
- `StarCatalogue(directions, vmag, ids, names)` and
  `StarCatalogue.from_ra_dec(ra, dec, vmag, ids, names)` build your own.

`visible_stars(boresight, fov_half_angle, position, moon)` returns the stars in
the field of view that are not behind the Earth disc (seen from `position`) or
the Moon disc (`moon` is the Moon relative to the spacecraft, in metres).
`count_visible_stars`, `stars_in_cone` and `stars_in_region` (also
`load_sky_swath`) complete the queries.

## Other backends

::::{tab-set}

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::sensors

.. cpp:class:: Accelerometer

   Three-axis accelerometer sensor model.

.. cpp:class:: AutonomousStarTracker

   Star tracker attitude quaternion sensor model, with optional Moon
   exclusion and minimum-star gates (``set_star_gates``).

.. cpp:class:: omni::environment::StarCatalogue

   Star directions and magnitudes; reads the bundled CDS V/50 file natively.

.. cpp:class:: CoarseSunSensor

   Coarse Sun sensor cosine measurement model, with optional earthshine.

.. cpp:class:: FineEarthSensor

   Fine Earth horizon/nadir sensor model.

.. cpp:class:: FineSunSensor

   Fine Sun vector sensor model.

.. cpp:class:: GNSS

   Global Navigation Satellite System position/velocity receiver model.

.. cpp:class:: Gyroscope

   Three-axis angular-rate gyroscope sensor model.

.. cpp:class:: Magnetometer

   Three-axis magnetometer sensor model.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct Sensor

   Common three-axis sensor configuration: mounting position and orientation, misalignment, saturation limit, noise covariance, bias and bias model.

.. describe:: struct Accelerometer

   Three-axis accelerometer sensor model.

.. describe:: struct AutonomousStarTracker

   Star tracker attitude quaternion sensor model, with optional Moon
   exclusion and minimum-star gates (``set_star_gates``).

.. describe:: struct StarCatalogue

   Star directions and magnitudes; reads the bundled CDS V/50 file natively
   (crate ``genadcs-rust-star-catalogue``).

.. describe:: struct CoarseSunSensor

   Coarse Sun sensor cosine measurement model, with optional earthshine.

.. describe:: struct FineEarthSensor

   Fine Earth horizon/nadir sensor model.

.. describe:: struct FineSunSensor

   Fine Sun vector sensor model.

.. describe:: struct GNSS

   Global Navigation Satellite System position/velocity receiver model.

.. describe:: struct Gyroscope

   Three-axis angular-rate gyroscope sensor model.

.. describe:: struct Magnetometer

   Three-axis magnetometer sensor model.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Accelerometer <../python_reference/hardware/ADCS_subsystem/sensors/accelerometer>
Autonomous Star Tracker <../python_reference/hardware/ADCS_subsystem/sensors/autonomous_star_tracker>
Coarse Sun Sensor <../python_reference/hardware/ADCS_subsystem/sensors/coarse_sun_sensor>
Fine Earth Sensor <../python_reference/hardware/ADCS_subsystem/sensors/fine_earth_sensor>
Fine Sun Sensor <../python_reference/hardware/ADCS_subsystem/sensors/fine_sun_sensor>
GNSS <../python_reference/hardware/ADCS_subsystem/sensors/gnss>
Gyroscope <../python_reference/hardware/ADCS_subsystem/sensors/gyroscope>
Kernels <../python_reference/hardware/ADCS_subsystem/sensors/kernels>
Magnetometer <../python_reference/hardware/ADCS_subsystem/sensors/magnetometer>
Sensor <../python_reference/hardware/ADCS_subsystem/sensors/sensor>
Sensor Sampling <../python_reference/hardware/ADCS_subsystem/sensors/sensor_sampling>
```

<!-- Python module pages: generated end -->
