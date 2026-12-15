# Noise Models

The `noise` backend domain provides noise model classes: correlated Gaussian covariance noise, independent Gaussian white noise, uniform noise, quantization noise, first-order Gauss-Markov noise, and $1/f$ flicker noise.

Only two of them take part in a simulation. `Noise` (covariance noise) and `GaussianWhiteNoise` are accepted by `ConstantTorqueModel` and `BodyFixedForceModel`. Sensors use zero-mean Gaussian white noise on every backend. Pass a scalar variance as `noise_variance` to `CoarseSunSensor` and a covariance matrix as `noise` to the other sensors. No sensor or model applies the uniform, quantization, Gauss-Markov or flicker classes yet.

```{toctree}
:maxdepth: 1

noise
gaussian_white_noise
uniform_noise
quantization_noise
gauss_markov_noise
flicker_noise
```
