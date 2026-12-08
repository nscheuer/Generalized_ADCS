# Sensors

ADCS sensors model noisy, biased, and misaligned measurements. For a vector sensor, a common model is

$$\tilde{\mathbf{y}} = \mathbf{C}_{s \leftarrow b} \, \mathbf{y}_{\text{true}} + \mathbf{b} + \boldsymbol{\eta}, \quad \boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \mathbf{R}).$$

Each discovered sensor module has its own API page in the list below. Sphinx
renders its public classes, methods, and mathematical docstrings from source.

## Bias models

The `bias` argument of a sensor is a constant vector or a
[bias model](../bias/index.md): `Bias`, `FixedBias`, `LinearDrift`,
`RandomWalkBias` or `ScaleFactorError`. With a model the reading is

$$\tilde{\mathbf{y}} = \operatorname{sat}\!\left((\mathbf{1} + \mathbf{f}) \odot \mathbf{C}_{s \leftarrow b} \, \mathbf{y}_{\text{true}} + \mathbf{b}(t) + \boldsymbol{\eta}\right),$$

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

## Earthshine on coarse Sun sensors

A photodiode cannot tell direct sunlight from sunlight reflected off the
Earth. `CoarseSunSensor(..., albedo=0.3)` adds this earthshine to the
reading, in all three backends:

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
- `simulate()` adds it to the truth readings only. The filters predict the
  plain cosine law, so earthshine is an unmodelled error for them.
- The measurement and Jacobian methods take an optional `position`
  (satellite, inertial, m). Then `sun_inertial` must be the satellite-to-Sun
  vector in metres. `earthshine_measurement(sun, attitude, position)` gives
  the term alone. In Rust these are the `*_at` methods.
- With an albedo, the C++ sampler gates the sensor on illumination only, as
  Python and Rust do. Without one it keeps its field-of-view gate.

The model is GenADCS 0.2.2's `SunSensorWithEarthshine`: the Earth is one
Lambertian point at the sub-satellite point. It leaves out the integration
over the visible disc (Bhanderi and Bak 2005), the latitude and cloud
dependence of the albedo, and the lit crescent seen from inside the umbra.
See {doc}`../../contributing/citations`.

## Other backends

::::{tab-set}

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::sensors

.. cpp:class:: Sensor

   Base sensor interface with sampling rate, misalignment, bias, and noise parameters.

.. cpp:class:: Accelerometer

   Three-axis accelerometer sensor model.

.. cpp:class:: AutonomousStarTracker

   Star tracker attitude quaternion sensor model.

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
.. describe:: trait Sensor

   Base sensor interface with sampling rate, misalignment, bias, and noise parameters.

.. describe:: struct Accelerometer

   Three-axis accelerometer sensor model.

.. describe:: struct AutonomousStarTracker

   Star tracker attitude quaternion sensor model.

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
