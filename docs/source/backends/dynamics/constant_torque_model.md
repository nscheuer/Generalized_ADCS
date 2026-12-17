# Constant Torque Model

`ConstantTorqueModel(torque_b, noise=None)` applies a constant body-frame torque, with optional Gaussian noise drawn once per plant step. It restores the 0.2.2 `Prop_Disturbance` and the truth role of `Torque_Disturbance`. A typical use is a known truth torque for the augmented filters' `estimate_external_torque`.

```python
from GenADCS.backends.python.dynamics import ConstantTorqueModel
from GenADCS.backends.python.noise import GaussianWhiteNoise

dynamics = DynamicsConfig(torques=[ConstantTorqueModel([1e-6, 0, 0], noise=GaussianWhiteNoise(1e-7))])
```

## Mathematical Model

Over plant step $n$, from $t_n = n\,\Delta t$ to $t_{n+1}$, the body torque is held at

$$
\boldsymbol{\tau}_n = \boldsymbol{\tau}_0 + \operatorname{clip}(\boldsymbol{\mu} + L\,\mathbf{z}_n, \ell, u),
\qquad \mathbf{z}_n \sim \mathcal{N}(\mathbf{0}, I_3),
$$

and enters Euler's equation $J\dot{\boldsymbol{\omega}} = \boldsymbol{\tau} - \boldsymbol{\omega} \times J\boldsymbol{\omega}$ (Markley and Crassidis 2014, Ch. 3). $L$ is $\sigma I$ for `GaussianWhiteNoise(sigma)`, the Cholesky factor of `Noise(covariance)` for a 3x3 covariance, and zero for `noise=None`. Other noise classes raise `TypeError`. `Noise` needs a positive-definite covariance, so noise on one axis only needs a tiny variance on the other axes (0.2.2 allowed a zero standard deviation per axis).
With `Noise(covariance, mean, bounds)`, the offset $\boldsymbol{\mu}$ defaults to zero and the limits $(\ell, u)$ default to $(-\infty, +\infty)$. Each can be a scalar or a value per axis. The limits apply to the perturbation after adding the mean. For example, `bounds=(0.0, 0.0)` leaves the nominal torque unchanged. Clipping can change the effective mean and covariance.

- **Per step.** Every Runge-Kutta stage of a step sees the same draw. `CoupledDOP853Propagator` stops at every multiple of `dt` when a model has noise, so its draws match the fixed-step solvers. Without noise it steps as before.
- **Scaling.** The covariance is per plant step, so the attitude effect of the noise depends on `dt`.
- **Seeding.** $\mathbf{z}_n$ is the Philox draw for `simulate(seed=...)`, tick $n$ and stream `0x60000000 + k`. Here $k$ counts the `BodyFixedForceModel` entries in `dynamics.forces` and then the `ConstantTorqueModel` entries in `dynamics.torques`. The draws do not depend on the sensors, and the three backends draw the same values.
- **Results.** `ResultsFormat(disturbance_torque=True)` records the sum of these torques, in the body frame. The sample at time $t_n$ reports $\boldsymbol{\tau}_n$, the value held over the following step. It is included in `environmental_torque`, and so in `total_torque`.
- **Solvers.** All coupled and split solvers accept the model. A single `step()` call holds the draw of seed 0, tick 0.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.dynamics.constant_torque_model.constant
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::dynamics

.. cpp:function:: V constant_torque(const V &torque, const M &noise_factor, std::uint64_t seed, std::uint64_t tick, std::uint32_t stream = disturbance_stream, const M *profile = nullptr)

   Return the constant torque plus its noise, held over plant step ``tick`` [N m].
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub fn constant_torque(torque_b: [f64; 3], noise_factor_b: [[f64; 3]; 3], seed: u64, tick: u64, stream: u32) -> [f64; 3]

   Return the constant torque plus its noise, held over plant step ``tick`` [N m].
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Constant <../python_reference/dynamics/constant_torque_model/constant>
```

<!-- Python module pages: generated end -->
