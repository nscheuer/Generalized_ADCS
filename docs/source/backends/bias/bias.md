# Bounded Random-Walk Bias (`bias`)

The `bias` module models a bounded, vector-valued sensor bias that evolves as a discrete-time random walk across all three backends (`bias.py`, `bias.cpp`/`bias.hpp`, and `bias.rs`).

## Mathematical Model

Given a current bias vector $\mathbf{b}_k \in \mathbb{R}^n$, per-axis diffusion rate $\boldsymbol{\sigma}_b \in \mathbb{R}_{\ge 0}^n$ (in units of $\text{bias} / \sqrt{\text{s}}$), and elementwise clamp bounds $[\mathbf{b}_{\min}, \mathbf{b}_{\max}]$, the bias advances over elapsed time $\Delta t \ge 0$ seconds as:

$$
\mathbf{b}_{k+1} = \operatorname{clip}\!\left(
  \mathbf{b}_k + \boldsymbol{\sigma}_b \odot \sqrt{\Delta t}\,\mathbf{z}_k,\;
  \mathbf{b}_{\min},\;
  \mathbf{b}_{\max}
\right), \qquad \mathbf{z}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_n)
$$

The continuous-time process noise power spectral density (PSD) and discrete-time process covariance over $\Delta t$ are diagonal matrices:

$$
\mathbf{S}_b = \operatorname{diag}\!\left(\sigma_{b,1}^2, \dots, \sigma_{b,n}^2\right), \qquad
\mathbf{Q}_b(\Delta t) = \mathbf{S}_b\,\Delta t
$$

When applied to a nominal measurement vector $\mathbf{y}_{\text{nom}} \in \mathbb{R}^n$, the biased measurement is:

$$
\mathbf{y} = \mathbf{y}_{\text{nom}} + \mathbf{b}_k
$$

---

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.bias.bias
   :members:
   :undoc-members: false
   :show-inheritance:
```
:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::bias

.. cpp:class:: Bias

   Bounded random-walk sensor bias model defined in ``GenADCS/backends/cpp/bias/bias.hpp``.

   .. cpp:function:: explicit Bias(Vector bias = {0.0}, Vector std_bias = {0.0}, Vector lower = {-std::numeric_limits<double>::infinity()}, Vector upper = {std::numeric_limits<double>::infinity()})

      Construct a bias model, expanding scalar vectors to match the largest input.

   .. cpp:function:: explicit operator bool() const noexcept

      Return ``true`` when either the bias or diffusion rate is non-zero.

   .. cpp:function:: Bias copy() const

      Return an independent copy of this bias model.

   .. cpp:function:: Bias broadcast_to(std::size_t length, const char *owner = "sensor") const

      Broadcast a scalar bias model to ``length`` elements.

   .. cpp:function:: Matrix process_psd() const

      Compute the diagonal continuous-time process noise PSD matrix.

   .. cpp:function:: Matrix process_covariance(double dt = 1.0) const

      Compute the discrete-time process noise covariance matrix :math:`\mathbf{Q} = \mathbf{S}_b\,\Delta t`.

   .. cpp:function:: void update(double j2000, double elapsed_seconds, const Vector &standard_normal_draw)

      Advance the bounded random walk using an external standard-normal draw.

   .. cpp:function:: Vector get_bias() const

      Return the current bias vector.

   .. cpp:function:: Vector apply(const Vector &value) const

      Add the current bias vector to ``value``.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub struct Bias

   Bounded random-walk sensor bias model defined in ``GenADCS/backends/rust/bias/bias.rs``.

   :field bias: ``Vec<f64>`` — Current flattened bias vector.
   :field std_bias: ``Vec<f64>`` — Random-walk diffusion rate per :math:`\sqrt{\text{s}}`.
   :field estimated_std_bias: ``Vec<f64>`` — Estimated bias standard deviation.
   :field last_bias_time: ``f64`` — Last update epoch in Julian centuries past J2000.0.
   :field lower_bound: ``Vec<f64>`` — Elementwise lower clamp bounds.
   :field upper_bound: ``Vec<f64>`` — Elementwise upper clamp bounds.
   :field shape: ``Vec<usize>`` — Broadcast shape of the bias array.
   :field random_tick: ``u64`` — Counter tick for deterministic Philox sampling.

   .. describe:: pub fn new(bias: Vec<f64>, std_bias: Vec<f64>, lower_bound: Vec<f64>, upper_bound: Vec<f64>, shape: Vec<usize>) -> Result<Self, String>

      Construct a bias model from already broadcast, equally sized flattened data.

   .. describe:: pub fn scalar(bias: f64, std_bias: f64) -> Self

      Construct a scalar bias model with unbounded :math:`[-\infty, +\infty]` limits.

   .. describe:: pub fn is_active(&self) -> bool

      Return ``true`` when any bias or diffusion entry is non-zero.

   .. describe:: pub fn copy(&self) -> Self

      Return an independent clone of this bias model.

   .. describe:: pub fn broadcast_to(&self, length: usize, owner: &str) -> Result<Self, String>

      Broadcast a 1-element bias model to ``length`` elements.

   .. describe:: pub fn process_psd(&self) -> Vec<Vec<f64>>

      Compute the diagonal continuous-time process noise PSD matrix.

   .. describe:: pub fn process_covariance(&self, dt: f64) -> Result<Vec<Vec<f64>>, String>

      Compute the discrete-time process noise covariance matrix :math:`\mathbf{Q} = \mathbf{S}_b\,\Delta t`.

   .. describe:: pub fn update_bias(&mut self, j2000: f64, seed: u64, stream: u32) -> Result<(), String>

      Advance with the native counter-based Philox random stream.

   .. describe:: pub fn update_bias_with_normals(&mut self, j2000: f64, standard_normals: &[f64]) -> Result<(), String>

      Advance using variates supplied by an external random source.

   .. describe:: pub fn update_bias_default(&mut self, j2000: f64) -> Result<(), String>

      Advance using the default seed and bias-specific stream.

   .. describe:: pub fn get_bias(&self, _j2000: f64) -> &[f64]

      Return a slice view of the current bias vector.

   .. describe:: pub fn apply(&self, value: &[f64]) -> Result<Vec<f64>, String>

      Add the current bias vector to ``value``.
```
:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Linear Drift <../python_reference/bias/linear_drift>
Scale Factor Error <../python_reference/bias/scale_factor_error>
```

<!-- Python module pages: generated end -->
