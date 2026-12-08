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
.. describe:: trait Sensor

   Base sensor interface with sampling rate, misalignment, bias, and noise parameters.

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
- Every attitude filter uses it like a coarse Sun sensor, with the same
  signed model and the lit side's gain in the Jacobian. Augmented filters
  can estimate its bias (`estimate_bias=True`).

```python
import numpy as np
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import CoarseSunSensorPair
q = np.array([1.0, 0.0, 0.0, 0.0])
pair = CoarseSunSensorPair(np.zeros(3), q, q, np.array([1.0, 0.0, 0.0]), (0.3, 0.2), 9e-8, 0.0)
```

Ready-made sensors with sourced noise and bias values are in the {doc}`../../satellite_factory`.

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
