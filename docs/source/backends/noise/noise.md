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

   .. cpp:function:: explicit Noise(std::optional<Eigen::MatrixXd> covariance = std::nullopt)

      Construct a Noise model from an optional covariance matrix.

   .. cpp:function:: Eigen::VectorXd apply(const Eigen::VectorXd& value, double dt)

      Apply additive correlated Gaussian noise to ``value``.

   .. cpp:function:: Eigen::VectorXd sample(std::uint64_t seed, std::uint64_t tick) const

      Draw a correlated zero-mean Gaussian noise sample.

   .. cpp:member:: std::optional<Eigen::MatrixXd> covariance

      Configured covariance matrix, if any.

   .. cpp:member:: std::optional<Eigen::MatrixXd> cholesky_factor

      Lower-triangular Cholesky factor of the covariance matrix, if configured.

   .. cpp:member:: std::uint64_t seed

      Random seed for deterministic sampling.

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

.. describe:: fn Noise::new(covariance: Option<Vec<Vec<f64>>>) -> Result<Self, &'static str>

   Construct a ``Noise`` model from an optional positive-definite covariance matrix.

.. describe:: fn Noise::gaussian_sample(&self, seed: u64, tick: u64) -> Result<Vec<f64>, &'static str>

   Draw a correlated zero-mean Gaussian noise sample for a given ``seed`` and ``tick``.

.. describe:: fn Noise::apply_with_draw(&self, value: &[f64], draw: &[f64]) -> Result<Vec<f64>, &'static str>

   Apply correlated Gaussian noise to ``value`` using an explicit standard normal ``draw``.

.. describe:: fn Noise::apply(&self, value: &[f64], _dt: f64) -> Result<Vec<f64>, &'static str>

   Apply additive correlated Gaussian noise to ``value`` using an internal tick counter.
```
:::

::::
