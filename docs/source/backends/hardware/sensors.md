# Sensors

ADCS sensors model noisy, biased, and misaligned measurements. For a vector sensor, a common model is

$$\tilde{\mathbf{y}} = \mathbf{R}_{\mathcal S \leftarrow \mathcal B} \, \mathbf{y}_{\text{true}} + \mathbf{b} + \boldsymbol{\eta}, \quad \boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}).$$

`GNSS` readings feed the {doc}`orbit estimators <orbit_estimator>`; the
attitude estimators do not use them.

Each discovered sensor module has its own API page in the list below. Sphinx
renders its public classes, methods, and mathematical docstrings from source.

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
- The estimator only knows the initial bias. An augmented estimator can
  estimate the bias of a sensor with `estimate_bias=True`.
- `AutonomousStarTracker` applies no bias: it stores and ignores a constant
  vector and raises `ValueError` for a bias model.

## Star tracker exclusion angles

`AutonomousStarTracker` has no solution while either exclusion holds:

- **Sun:** the Sun lies within `fov_half_angle` of the boresight (+Z).
  This cone applies to the Sun only.
- **Earth:** the boresight's angle from nadir is at or below
  $\arcsin(R_E/r)$ plus `earth_limb_margin`, where $r$ is the distance to
  Earth's center and $R_E = 6{,}378{,}137$ m (spherical Earth). The check is
  always applied. The default margin `0.0` rejects any boresight that
  intersects or grazes Earth; a positive margin adds clearance beyond the
  limb, even if the sum exceeds 90°. Margins must be finite and in
  $[0,\pi]$.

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
by the run for `to_satellite()` and the viewer.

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

   Coarse Sun sensor cosine/vector measurement model.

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
   (crate ``adcs-omni-rust-star-catalogue``).

.. describe:: struct CoarseSunSensor

   Coarse Sun sensor cosine/vector measurement model.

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
