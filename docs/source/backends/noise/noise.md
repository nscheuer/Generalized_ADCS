# Covariance Noise

## Mathematical Model

Correlated zero-mean Gaussian noise with covariance matrix $\Sigma \in \mathbb{R}^{n \times n}$ ($\Sigma \succ 0$) is sampled using its lower-triangular Cholesky factor $L$ satisfying $\Sigma = L L^\top$:

$$
\mathbf{w} = L \mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, I_n)
$$

Additive noise is applied to a nominal vector $\mathbf{x} \in \mathbb{R}^n$ as:

$$
\mathbf{y} = \mathbf{x} + \mathbf{w} = \mathbf{x} + L \mathbf{z}
$$

An optional constant offset $\boldsymbol{\mu}$ (`mean`) and per-axis limits
$[\mathbf{n}_{\min}, \mathbf{n}_{\max}]$ (`bounds`) shape the sample before it
is added. The bounds clip the noise sample, not the output:

$$
\mathbf{y} = \mathbf{x} + \mathrm{clip}\left(\boldsymbol{\mu} + L \mathbf{z},\ \mathbf{n}_{\min},\ \mathbf{n}_{\max}\right)
$$

Both default to off (zero mean, no clipping). A scalar applies to every axis,
and the limits may be infinite:

```python
import numpy as np
from GenADCS import Noise

noise = Noise(1e-6 * np.eye(3), mean=[1e-3, 0.0, 0.0], bounds=(-5e-3, 5e-3))
y = noise.apply(np.zeros(3), 0.1)
```

`Noise` copies its covariance at construction. You can reuse the input array.
The `covariance` and `cholesky_factor` properties are read-only. To change the
distribution, assign a new model, for example `torque.noise = Noise(new_covariance)`.

The matrix must be finite, symmetric and positive definite. Each pair of
off-diagonal entries must agree to within $10^{-12}$ times the product of the
two standard deviations. This keeps the test independent of the units and
variance of other axes.

For repeatable standalone draws, see the [seeding examples](index.md).

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.noise.noise
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::noise

.. cpp:class:: Noise

   Gaussian covariance noise model with Cholesky factorization.

   .. cpp:function:: explicit Noise(std::optional<Eigen::MatrixXd> covariance = std::nullopt, std::optional<Eigen::VectorXd> mean = std::nullopt, std::optional<Bounds> bounds = std::nullopt)

      Construct a Noise model from an optional covariance matrix, constant
      offset and (lower, upper) sample limits (size 1 broadcasts).

   .. cpp:function:: Eigen::VectorXd shape(Eigen::VectorXd sample) const

      Return ``clip(mean + sample, lower, upper)``.

   .. cpp:function:: Eigen::VectorXd apply(const Eigen::VectorXd& value, double dt)

      Apply additive correlated Gaussian noise to ``value``.

   .. cpp:function:: Eigen::VectorXd sample(std::uint64_t seed, std::uint64_t tick) const

      Draw a correlated zero-mean Gaussian noise sample.

   .. cpp:member:: std::optional<Eigen::MatrixXd> covariance

      Configured covariance matrix, if any.

   .. cpp:member:: std::optional<Eigen::MatrixXd> cholesky_factor

      Lower-triangular Cholesky factor of the covariance matrix, if configured.

   .. cpp:member:: std::optional<Eigen::VectorXd> mean

      Constant noise offset, if configured.

   .. cpp:member:: std::optional<Bounds> bounds

      Per-axis (lower, upper) limits on the noise sample, if configured.

   .. cpp:function:: void set_seed(std::uint64_t value)

      Set the seed and rewind the standalone draw counter to zero.

   .. cpp:member:: std::uint64_t seed

      Current seed. In native C++, call ``set_seed`` to restart sampling.
      Writing the field directly leaves ``tick`` unchanged.

   .. cpp:member:: std::uint64_t tick

      Internal simulation tick counter.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct GenADCS::noise::noise::Noise

   Gaussian covariance noise model with Cholesky factorization.

   :field covariance: ``Option<Vec<Vec<f64>>>`` — Configured covariance matrix, if any.
   :field cholesky_factor: ``Option<Vec<Vec<f64>>>`` — Lower-triangular Cholesky factor, if configured.
   :field mean: ``Option<Vec<f64>>`` — Constant noise offset, if configured.
   :field bounds: ``Option<(Vec<f64>, Vec<f64>)>`` — Per-axis (lower, upper) limits on the noise sample, if configured.
   :field seed: ``u64`` — Seed of this object's standalone draws, zero by default.
   :field tick: ``u64`` — Number of standalone draws since the seed was set.

.. describe:: fn Noise::new(covariance: Option<Vec<Vec<f64>>>) -> Result<Self, &'static str>

   Construct a ``Noise`` model from an optional positive-definite covariance matrix.

.. describe:: fn Noise::with_mean_and_bounds(self, mean: Option<Vec<f64>>, bounds: Option<(Vec<f64>, Vec<f64>)>) -> Result<Self, &'static str>

   Set a constant offset and (lower, upper) sample limits; one value broadcasts to every axis.

.. describe:: fn Noise::shape(&self, sample: Vec<f64>) -> Vec<f64>

   Return ``clip(mean + sample, lower, upper)``.

.. describe:: fn Noise::gaussian_sample(&self, seed: u64, tick: u64) -> Result<Vec<f64>, &'static str>

   Draw a correlated zero-mean Gaussian noise sample for a given ``seed`` and ``tick``.

.. describe:: fn Noise::apply_with_draw(&self, value: &[f64], draw: &[f64]) -> Result<Vec<f64>, &'static str>

   Apply correlated Gaussian noise to ``value`` using an explicit standard normal ``draw``.

.. describe:: fn Noise::set_seed(&mut self, seed: u64)

   Set the seed and restart this object's standalone draws at tick zero.

.. describe:: fn Noise::apply(&mut self, value: &[f64], _dt: f64) -> Result<Vec<f64>, &'static str>

   Apply additive correlated Gaussian noise to ``value`` and advance this object's draw counter.
```
:::

::::
