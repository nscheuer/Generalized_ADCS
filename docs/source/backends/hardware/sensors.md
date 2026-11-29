# Sensors

ADCS sensors model noisy, biased, and misaligned measurements of inertial/body vectors, angular rates, quaternions, and orbital state:

$$\tilde{\mathbf{y}} = \mathbf{C}_{s \leftarrow b} \, \mathbf{y}_{\text{true}} + \mathbf{b} + \boldsymbol{\eta}, \quad \boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \mathbf{R}).$$

Available sensor models include `Accelerometer`, `AutonomousStarTracker`, `CoarseSunSensor`, `FineEarthSensor`, `FineSunSensor`, `GNSS`, `Gyroscope`, and `Magnetometer`, all inheriting from `Sensor`.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.sensors.sensor
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.sensors.accelerometer
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.sensors.autonomous_star_tracker
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.sensors.coarse_sun_sensor
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.sensors.fine_earth_sensor
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.sensors.fine_sun_sensor
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.sensors.gnss
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.sensors.gyroscope
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.sensors.magnetometer
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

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

   Coarse sun sensor cosine/vector measurement model.

.. cpp:class:: FineEarthSensor

   Fine Earth horizon/nadir sensor model.

.. cpp:class:: FineSunSensor

   Fine sun vector sensor model.

.. cpp:class:: GNSS

   Global Navigation Satellite System position/velocity receiver model.

.. cpp:class:: Gyroscope

   Three-axis angular rate gyroscope sensor model.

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

   Coarse sun sensor cosine/vector measurement model.

.. describe:: struct FineEarthSensor

   Fine Earth horizon/nadir sensor model.

.. describe:: struct FineSunSensor

   Fine sun vector sensor model.

.. describe:: struct GNSS

   Global Navigation Satellite System position/velocity receiver model.

.. describe:: struct Gyroscope

   Three-axis angular rate gyroscope sensor model.

.. describe:: struct Magnetometer

   Three-axis magnetometer sensor model.
```

:::

::::
