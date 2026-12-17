# Random-Walk Bias (`random_walk_bias`)

The `random_walk_bias` module models an additive scalar random-walk bias parameterized by an initial value and a diffusion rate across Python (`random_walk_bias.py`), C++ (`random_walk_bias.hpp`), and Rust (`random_walk_bias.rs`).

## Mathematical Model

Start each component at $b_0$. For diffusion rate $\sigma_b$ in bias units
per $\sqrt{\mathrm{s}}$, interval $\Delta t$ in seconds and independent
standard-normal draws $\mathbf{z}_k$, the walk and biased measurement are

$$
\mathbf{b}_{k+1} = \mathbf{b}_k + \sigma_b \sqrt{\Delta t}\,\mathbf{z}_k,
\qquad \mathbf{y}_k = \mathbf{y}_{\text{nom},k} + \mathbf{b}_k.
$$

The {ref}`standalone Python interface <standalone-bias-apply>`
uses `advance` for the increment and `apply` for the measurement. The native Rust
`RandomWalkBias::apply` helper evaluates one draw from the initial value.
Use `to_bias` and `Bias::advance` for a sequence of correlated measurements
in native Rust.

Pass `RandomWalkBias` as the `bias` of a sensor, for example `Gyroscope(..., bias=RandomWalkBias(1e-5, initial_value=1e-3))`; `simulate()` then steps the walk once per sensor tick, so its variance grows as $\sigma_b^2\,t$.

---

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.bias.random_walk_bias
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::bias

.. cpp:struct:: RandomWalkBias : Bias

   Additive random-walk sensor bias model defined in ``GenADCS/backends/cpp/bias/random_walk_bias.hpp``.

   .. cpp:function:: explicit RandomWalkBias(double standard_deviation, double initial_value = 0.0)

      Construct a random-walk bias model with diffusion rate and initial value.

   .. cpp:member:: double standard_deviation

      Random-walk diffusion rate per :math:`\sqrt{\text{s}}`.

   .. cpp:member:: double initial_value

      Initial scalar bias value.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub struct RandomWalkBias

   Additive random-walk bias parameters, defined in ``GenADCS/backends/rust/bias/random_walk_bias.rs``.

   :field standard_deviation: ``f64`` — Random-walk diffusion rate per :math:`\sqrt{\text{s}}`.
   :field initial_value: ``f64`` — Initial scalar bias value.

   .. describe:: pub fn new(standard_deviation: f64, initial_value: f64) -> Result<Self, &'static str>

      Construct a new ``RandomWalkBias``, validating finiteness and non-negative diffusion.

   .. describe:: pub fn to_bias(&self, length: usize) -> Bias

      The model record a ``length``-output sensor owns.

   .. describe:: pub fn apply(&self, values: &[f64], elapsed_seconds: f64, standard_normals: &[f64]) -> Result<Vec<f64>, &'static str>

      Apply the initial bias and scaled random-walk increments to ``values``.
```
:::

::::
