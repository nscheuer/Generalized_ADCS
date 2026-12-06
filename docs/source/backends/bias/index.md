# Bias Backends

Sensor bias models across the Python, C++, and Rust backends.

Pass a model as the `bias` argument of a sensor. `Bias` holds the whole
record (initial value, linear drift, bounded random walk, scale-factor error);
`FixedBias`, `LinearDrift`, `RandomWalkBias` and `ScaleFactorError` are short
constructors for one effect each. A scalar model is repeated on every axis of
the sensor.

```python
from GenADCS import Bias, LinearDrift
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import Gyroscope

gyro = Gyroscope(position, orientation, misalignment, saturation, noise,
                 bias=LinearDrift(rate=2e-6, initial_value=1e-3))
combined = Bias([1e-3, 2e-3, 3e-3], std_bias=1e-5, bounds=(-0.02, 0.02),
                drift_rate=1e-6, scale_factor_error=0.01)
```

```{toctree}
:maxdepth: 1

bias
fixed_bias
linear_drift
random_walk_bias
scale_factor_error
```
