# Sensors

ADCS sensors model noisy, biased, and misaligned measurements. For a vector sensor, a common model is

$$\tilde{\mathbf{y}} = \mathbf{R}_{\mathcal S \leftarrow \mathcal B} \, \mathbf{y}_{\text{true}} + \mathbf{b} + \boldsymbol{\eta}, \quad \boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \boldsymbol{\Sigma}).$$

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

## Other backends

::::{tab-set}

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::sensors

.. cpp:class:: Accelerometer

   Three-axis accelerometer sensor model.

.. cpp:class:: AutonomousStarTracker

   Star tracker attitude quaternion sensor model.

.. cpp:class:: CoarseSunSensor

   Coarse Sun sensor cosine/vector measurement model.

.. cpp:class:: CoarseSunSensorPair

   Two opposed coarse Sun sensors along one axis: one signed, unclipped reading.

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

   Star tracker attitude quaternion sensor model.

.. describe:: struct CoarseSunSensor

   Coarse Sun sensor cosine/vector measurement model.

.. describe:: struct CoarseSunSensorPair

   Two opposed coarse Sun sensors along one axis: one signed, unclipped reading.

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

## Coarse Sun sensor pair

`CoarseSunSensorPair` is two opposed photodiodes along one axis that give one
signed reading (GenADCS 0.2.2's `SunPair`):

$$\tilde{y} = k_\pm \, (\mathbf{a} \cdot \hat{\mathbf{s}}) + b + \eta,
\qquad k_\pm = \begin{cases} k_+ & \mathbf{a} \cdot \hat{\mathbf{s}} > 0 \\
k_- & \text{otherwise,} \end{cases}$$

with $\mathbf{a}$ the unit axis and $\hat{\mathbf{s}}$ the unit Sun direction
in body axes (Markley and Crassidis 2014, Ch. 4). `sensitivity` is one gain
for both sides or a pair $(k_+, k_-)$.

- Nothing is clipped: there is no saturation, no field of view and no clamp at
  zero, so readings near $\mathbf{a} \cdot \hat{\mathbf{s}} = 0$ go negative
  with the noise. A `CoarseSunSensor` reads $\max(0, \cdot)$ instead.
- `simulate()` returns `NaN` in eclipse, and the filters skip it. Results are
  `coarse_sun_sensor_pair_clean` and `coarse_sun_sensor_pair_reading`.
- EKF and MEKF updates hold the gain fixed at the predicted side before
  adding bias. At zero projection they use the negative side. UKFs evaluate
  each sigma point on its own side. Augmented filters can estimate the
  pair's bias (`estimate_bias=True`).
- The public `jacobian_relative_quaternion` differentiates with respect to
  the three vector components of a unit quaternion. At a 180° relative
  rotation the scalar component is zero and those coordinates are singular.
  Use `jacobian_relative_angle_vector` for a derivative in rotation-vector
  coordinates at that angle.

```python
import numpy as np
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import CoarseSunSensorPair
q = np.array([1.0, 0.0, 0.0, 0.0])
pair = CoarseSunSensorPair(np.zeros(3), q, q, np.array([1.0, 0.0, 0.0]), (0.3, 0.2), 9e-8, 0.0)
```

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Accelerometer <../python_reference/hardware/ADCS_subsystem/sensors/accelerometer>
Autonomous Star Tracker <../python_reference/hardware/ADCS_subsystem/sensors/autonomous_star_tracker>
Coarse Sun Sensor <../python_reference/hardware/ADCS_subsystem/sensors/coarse_sun_sensor>
Coarse Sun Sensor Pair <../python_reference/hardware/ADCS_subsystem/sensors/coarse_sun_sensor_pair>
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
