# Sensor Bias Model (`bias`)

The `bias` module models a vector-valued sensor bias with an initial value, a linear drift, a bounded random walk and a scale-factor error, across all three backends (`bias.py`, `bias.cpp`/`bias.hpp`, and `bias.rs`).

## Mathematical Model

Given a current bias vector $\mathbf{b}_k \in \mathbb{R}^n$, per-axis drift rate $\dot{\mathbf{b}}$ (in units of $\text{bias} / \text{s}$), per-axis diffusion rate $\boldsymbol{\sigma}_b \in \mathbb{R}_{\ge 0}^n$ (in units of $\text{bias} / \sqrt{\text{s}}$), and elementwise clamp bounds $[\mathbf{b}_{\min}, \mathbf{b}_{\max}]$, the bias advances over elapsed time $\Delta t > 0$ seconds as:

$$
\mathbf{b}_{k+1} = \operatorname{clip}\!\left(
  \mathbf{b}_k + \dot{\mathbf{b}}\,\Delta t + \boldsymbol{\sigma}_b \odot \sqrt{\Delta t}\,\mathbf{z}_k,\;
  \mathbf{b}_{\min},\;
  \mathbf{b}_{\max}
\right), \qquad \mathbf{z}_k \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_n)
$$

Nothing happens for $\Delta t \le 0$.

The continuous-time process noise power spectral density (PSD) and discrete-time process covariance over $\Delta t$ are diagonal matrices:

$$
\mathbf{S}_b = \operatorname{diag}\!\left(\sigma_{b,1}^2, \dots, \sigma_{b,n}^2\right), \qquad
\mathbf{Q}_b(\Delta t) = \mathbf{S}_b\,\Delta t
$$

When applied to a nominal measurement vector $\mathbf{y}_{\text{nom}} \in \mathbb{R}^n$, with the fractional scale-factor error $\mathbf{f}$, the biased measurement is:

$$
\mathbf{y} = (\mathbf{1} + \mathbf{f}) \odot \mathbf{y}_{\text{nom}} + \mathbf{b}_k
$$

(standalone-bias-apply)=
## Applying a standalone model in Python

On all three backends, call `model.advance(dt)` once per elapsed interval.
Then `model.apply(value, dt)` reads the current bias. Calling `apply` again
does not advance time or draw noise. Its `dt` and `rng` arguments are kept
for compatibility. Pass a flat measurement of shape `(n,)` to `Bias.apply`.
For a single channel pass `[value]` and expect a one-element vector, including
on C++. To expand a scalar bias model to a vector of length `n`, use
`model = model.broadcast_to(n)` before the first advance. Sensors do this
automatically. The Rust Python bindings also accept a vector directly on
a named scalar model. In that case every component shares the same bias,
including the same random walk.

Pass the initial bias, diffusion, drift rate, scale error and each bound
as a scalar or a nonempty vector of channel values. Scalars broadcast to
the number of channels. `Bias` rejects row, column and higher-dimensional
arrays with `ValueError`. To represent several independent sensors, create
one model per sensor.

## Using a model on a sensor

Every sensor except the star tracker accepts a model as its `bias` argument, in place of a constant vector. The sensor keeps its own copy in `bias_model`, sized to its output (a scalar model is repeated on every axis; any other size is an error), and `sensor.bias` is always the current bias vector.

- `simulate()` advances the bias once per sensor tick, also while the sensor is disabled or outside its field of view. The first sample uses the initial value. The random-walk draw for sensor $i$ at tick $k$ comes from the Philox stream `(seed, k, 0x80000000 + i)`, so a run repeats with its seed, does not depend on the other sensors, and follows the same walk on the Python, C++ and Rust backends.
- Saturation applies to the scaled, biased value. The recorded `*_clean` reading is the ideal value: it has no bias and no scale-factor error.
- The estimator is not told about the model. It keeps the sensor's initial bias; an augmented estimator can estimate the bias of a sensor with `estimate_bias=True`, and `Bias.process_psd()` gives the matching process noise.
- A {ref}`standalone sensor <standalone-sensor-streams>` is advanced with `sensor.advance_bias(elapsed_seconds)`, optionally with your own standard-normal draw.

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

   Sensor bias model (initial value, drift, bounded random walk, scale factor) defined in ``GenADCS/backends/cpp/bias/bias.hpp``.

   .. cpp:function:: explicit Bias(Vector bias = {0.0}, Vector std_bias = {0.0}, Vector lower = {-std::numeric_limits<double>::infinity()}, Vector upper = {std::numeric_limits<double>::infinity()})

      Construct a bias model, expanding scalar vectors to match the largest input.

   .. cpp:function:: explicit operator bool() const noexcept

      Return ``true`` when the bias, diffusion rate, drift rate or scale-factor error is non-zero.

   .. cpp:function:: void set_drift_rate(Vector value)

      Set the linear drift rate per second (a single value is repeated). Throws ``std::invalid_argument`` unless every entry is finite.

   .. cpp:function:: void set_scale_factor_error(Vector value)

      Set the fractional scale-factor error (a single value is repeated). Throws ``std::invalid_argument`` unless every entry is finite and greater than -1.

   .. cpp:function:: bool varies() const noexcept

      Return ``true`` when the bias changes with time (drift or random walk).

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

   .. cpp:function:: void advance(double elapsed_seconds, const Vector &standard_normal_draw)

      Advance by ``elapsed_seconds`` of drift and random walk, then clamp.

   .. cpp:function:: void advance(double elapsed_seconds, std::uint64_t seed = 0, std::uint32_t stream = BIAS_STREAM)

      Advance with a Philox draw keyed by ``(seed, internal tick, stream)``.

   .. cpp:function:: Vector get_bias() const

      Return the current bias vector.

   .. cpp:function:: Vector apply(const Vector &value) const

      Apply the model to ``value``: ``(1 + scale_factor_error) * value + bias``.

.. cpp:function:: Vector advance_bias(const Vector &current, const Vector &drift_rate, const Vector &standard_deviation, const Vector &lower, const Vector &upper, double dt_seconds, const Vector &standard_normal_draw)

   Advance a drifting, bounded random-walk bias by ``dt_seconds``.
```
:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub struct Bias

   Sensor bias model (initial value, drift, bounded random walk, scale factor) defined in ``GenADCS/backends/rust/bias/bias.rs``.

   :field bias: ``Vec<f64>`` — Current flattened bias vector.
   :field std_bias: ``Vec<f64>`` — Random-walk diffusion rate per :math:`\sqrt{\text{s}}`.
   :field estimated_std_bias: ``Vec<f64>`` — Estimated bias standard deviation.
   :field last_bias_time: ``f64`` — Last update epoch in Julian centuries past J2000.0.
   :field lower_bound: ``Vec<f64>`` — Elementwise lower clamp bounds.
   :field upper_bound: ``Vec<f64>`` — Elementwise upper clamp bounds.
   :field drift_rate: ``Vec<f64>`` — Linear drift rate per second.
   :field scale_factor_error: ``Vec<f64>`` — Fractional scale-factor (gain) error.
   :field shape: ``Vec<usize>`` — Broadcast shape of the bias array.
   :field random_tick: ``u64`` — Counter tick for deterministic Philox sampling.

   .. describe:: pub fn new(bias: Vec<f64>, std_bias: Vec<f64>, lower_bound: Vec<f64>, upper_bound: Vec<f64>, shape: Vec<usize>) -> Result<Self, String>

      Construct a bias model from already broadcast, equally sized flattened data.

   .. describe:: pub fn scalar(bias: f64, std_bias: f64) -> Self

      Construct a scalar bias model with unbounded :math:`[-\infty, +\infty]` limits.

   .. describe:: pub fn is_active(&self) -> bool

      Return ``true`` when any bias, diffusion, drift or scale-factor entry is non-zero.

   .. describe:: pub fn with_drift_rate(self, drift_rate: Vec<f64>) -> Result<Self, String>

      Set the linear drift rate per second (a single value is repeated). Every entry must be finite.

   .. describe:: pub fn with_scale_factor_error(self, fraction: Vec<f64>) -> Result<Self, String>

      Set the fractional scale-factor error (a single value is repeated). Every entry must be finite and greater than -1.

   .. describe:: pub fn varies(&self) -> bool

      Return ``true`` when the bias changes with time (drift or random walk).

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

   .. describe:: pub fn advance(&mut self, elapsed_seconds: f64, standard_normals: &[f64]) -> Result<(), String>

      Advance by ``elapsed_seconds`` of drift and random walk, then clamp.

   .. describe:: pub fn advance_seeded(&mut self, elapsed_seconds: f64, seed: u64, stream: u32) -> Result<(), String>

      Advance with a Philox draw keyed by ``(seed, internal tick, stream)``.

   .. describe:: pub fn get_bias(&self, _j2000: f64) -> &[f64]

      Return a slice view of the current bias vector.

   .. describe:: pub fn apply(&self, value: &[f64]) -> Result<Vec<f64>, String>

      Apply the model to ``value``: ``(1 + scale_factor_error) * value + bias``.

.. describe:: pub fn advance_bias(current: &[f64], drift_rate: &[f64], standard_deviation: &[f64], lower: &[f64], upper: &[f64], dt_seconds: f64, standard_normals: &[f64]) -> Result<Vec<f64>, String>

   Advance a drifting, bounded random-walk bias by ``dt_seconds``.
```
:::

::::
