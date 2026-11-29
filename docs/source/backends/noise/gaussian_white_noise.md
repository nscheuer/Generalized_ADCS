# Gaussian White Noise

## Mathematical Model

Independent zero-mean Gaussian white noise with standard deviation $\sigma \ge 0$ is modeled per component as:

$$
\mathbf{y} = \mathbf{x} + \sigma \mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, I_n)
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.noise.gaussian_white_noise
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
No standalone C++ class is defined for ``GaussianWhiteNoise``; use :cpp:class:`omni::noise::Noise` with a diagonal covariance matrix :math:`\sigma^2 I`.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct GenADCS::noise::gaussian_white_noise::GaussianWhiteNoise

   Independent zero-mean Gaussian white noise model.

   :field standard_deviation: ``f64`` — Standard deviation of each independent component.

.. describe:: fn GaussianWhiteNoise::new(standard_deviation: f64) -> Result<Self, &'static str>

   Construct a ``GaussianWhiteNoise`` model with a finite non-negative ``standard_deviation``.

.. describe:: fn GaussianWhiteNoise::apply_with_draw(&self, value: &[f64], draw: &[f64]) -> Result<Vec<f64>, &'static str>

   Apply white Gaussian noise to ``value`` using an explicit standard normal ``draw``.

.. describe:: fn GaussianWhiteNoise::apply(&self, value: &[f64], _dt: f64) -> Vec<f64>

   Apply independent Gaussian white noise to ``value`` using an internal tick counter.
```
:::

::::
