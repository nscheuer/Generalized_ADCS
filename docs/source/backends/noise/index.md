# Noise Models

The `noise` backend domain provides noise model classes: correlated Gaussian covariance noise, independent Gaussian white noise, uniform noise, quantization noise, first-order Gauss-Markov noise, and $1/f$ flicker noise.

Only two of them take part in a simulation. `Noise` (covariance noise) and `GaussianWhiteNoise` are accepted by `ConstantTorqueModel` and `BodyFixedForceModel`. Sensors use zero-mean Gaussian white noise on every backend. Pass a scalar variance as `noise_variance` to `CoarseSunSensor` and a covariance matrix as `noise` to the other sensors. No sensor or model applies the uniform, quantization, Gauss-Markov or flicker classes yet.

## Replaying direct Rust noise calls

The Rust bindings for `Noise.apply` and `GaussianWhiteNoise.apply` use
separate Philox streams. Each class shares a call counter across instances.
The default draws have changed to eliminate repeated values across calls.
To give an object its own repeatable draws, set its seed, for example
`noise.seed = 7`. Other objects then do not change its numbers. They
match Python's `Noise` with the same covariance and seed. Setting the seed
again restarts them.
Use a different seed for each instrument, or give each one a
persistent generator. For example, these two calls continue the same stream.

```python
import numpy as np
from GenADCS.backends.rust.noise import GaussianWhiteNoise

rng = np.random.default_rng(7)
noise = GaussianWhiteNoise(0.01)
first = noise.apply(np.zeros(3), 1.0, rng=rng)
second = noise.apply(np.zeros(3), 1.0, rng=rng)
```

The coupled simulation uses its own sensor indices and simulation seed.

```{toctree}
:maxdepth: 1

noise
gaussian_white_noise
uniform_noise
quantization_noise
gauss_markov_noise
flicker_noise
```
