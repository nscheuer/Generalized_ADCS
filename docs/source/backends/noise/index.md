# Noise Models

The `noise` backend domain provides noise model classes: correlated Gaussian covariance noise, independent Gaussian white noise, uniform noise, quantization noise, first-order Gauss-Markov noise, and $1/f$ flicker noise.

Only two of them take part in a simulation. `Noise` (covariance noise) and `GaussianWhiteNoise` are accepted by `ConstantTorqueModel` and `BodyFixedForceModel`. Sensors use zero-mean Gaussian white noise on every backend. Pass a scalar variance as `noise_variance` to `CoarseSunSensor` and a covariance matrix as `noise` to the other sensors. No sensor or model applies the uniform, quantization, Gauss-Markov or flicker classes yet. They store and check their parameters; their `apply` raises `NotImplementedError` on every backend.

## Replaying standalone draws

Set `noise.seed` to an integer from zero through `2**64 - 1` before
calling `Noise.apply`. This works through the Python API on the Python,
C++ and Rust backends. Assigning a seed restarts the sequence at draw zero,
even when you assign the same seed. Assign it once per run. Assigning it
on every call repeats the first sample.

```python
import numpy as np
from GenADCS import Noise

noise = Noise(1e-4 * np.eye(3))
value = np.zeros(3)
noise.seed = 7
first = noise.apply(value, 1.0)
second = noise.apply(value, 1.0)

noise.seed = 7
np.testing.assert_array_equal(noise.apply(value, 1.0), first)
np.testing.assert_array_equal(noise.apply(value, 1.0), second)
```

For a fixed seed and covariance, each backend uses the same Philox stream
for standalone draws. Small floating-point differences can occur in the
normal transform and covariance multiplication. Equivalent models given
the same seed produce the same sequence. Choose different seeds for
independent instruments.

Every backend starts each standalone object at seed zero and keeps its
own draw count, so draws from other objects do not change its sequence.
The seed must be an integer; `None` raises `ValueError`.
`GaussianWhiteNoise(sigma).apply` draws the same numbers as
`Noise(sigma**2 * np.eye(n))` with the same seed. The C++ package uses
the Python `GaussianWhiteNoise`.

Passing `rng=` uses the supplied NumPy generator for that call. It leaves
the object's draw counter unchanged. Reuse the generator for consecutive
draws.

```python
rng = np.random.default_rng(7)
first = noise.apply(value, 1.0, rng=rng)
second = noise.apply(value, 1.0, rng=rng)
```

### Compatibility with earlier development builds

C++ standalone covariance draws now use Philox stream `0x40000000`
instead of stream zero. This changes even the default C++ sequence.
Earlier Python and C++ bindings also kept the old draw position when
reassigning the seed. Keep the original build for exact replay of old
standalone sequences. Rust's default draws now follow Python's seed-zero
sequence for each object instead of a counter shared by all objects of
one class.

The integrated sensor sampler still uses the simulation seed, tick and
sensor index. Its streams are unchanged by these standalone settings.

```{toctree}
:maxdepth: 1

noise
gaussian_white_noise
uniform_noise
quantization_noise
gauss_markov_noise
flicker_noise
```
