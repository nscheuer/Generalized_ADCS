# Body-Fixed Force Model

`BodyFixedForceModel(force_b, point_b=None, noise=None)` applies an uncommanded force that is fixed in the body frame, such as a leak or outgassing. It gives both the force on the orbit and the torque about the center of mass. It restores the 0.2.2 `Thrust_Disturbance`.

```python
from GenADCS.backends.python.dynamics import BodyFixedForceModel

dynamics = DynamicsConfig(forces=[BodyFixedForceModel([1e-4, 0, 0], point_b=[0, 0.05, 0.1])])
```

## Mathematical Model

Over plant step $n$ the body force is held at $\mathbf{F}_n = \mathbf{F}_0 + \operatorname{clip}(\boldsymbol{\mu} + L\,\mathbf{z}_n, \ell, u)$, with the same noise settings as in the {doc}`constant torque model <constant_torque_model>`. With $\mathbf{p}$ the point of application and $\mathbf{c}$ the center of mass, both in the body frame, the model adds

$$
\ddot{\mathbf{r}}_i \mathrel{+}= \frac{1}{m} R_{b \leftarrow i}(\mathbf{q})^{T} \mathbf{F}_n,
\qquad
\boldsymbol{\tau}_b \mathrel{+}= (\mathbf{p} - \mathbf{c}) \times \mathbf{F}_n .
$$

With `point_b=None` the force acts through the center of mass and gives no torque. The force and the torque share one draw, so the model is one object in `dynamics.forces`, not a force and torque pair.

- **Solvers.** The coupled solvers apply both parts. The split (Keplerian) solver flies a two-body orbit, so it rejects a nonzero force; give the torque alone as a `ConstantTorqueModel` with value $(\mathbf{p} - \mathbf{c}) \times \mathbf{F}_0$. This differs from 0.2.2, which never applied the force to the orbit, so a leak there gave only its torque in every setup.
- **Results.** `body_fixed_force` (inertial frame, like the other force fields) and `body_fixed_torque` (body frame) record the sums. They are included in `environmental_force` and `environmental_torque`, and so in `total_force` and `total_torque`.
- **Tests.** The conformance tests compare the orbit change with the Clohessy-Wiltshire solution for constant thrust (Clohessy and Wiltshire 1960).

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.dynamics.body_fixed_force_model.body_fixed
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::dynamics

.. cpp:function:: std::pair<V, V> body_fixed_force(const Q &q, const V &force, const V &arm, const M &noise_factor, std::uint64_t seed, std::uint64_t tick, std::uint32_t stream = disturbance_stream, const M *profile = nullptr)

   Return the inertial force [N] and the body torque ``arm x F`` [N m].
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub fn body_fixed_force(q_b_from_i: [f64; 4], force_b: [f64; 3], arm_b: [f64; 3], noise_factor_b: [[f64; 3]; 3], seed: u64, tick: u64, stream: u32) -> ([f64; 3], [f64; 3])

   Return the inertial force [N] and the body torque ``arm_b x F`` [N m].
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Body Fixed <../python_reference/dynamics/body_fixed_force_model/body_fixed>
```

<!-- Python module pages: generated end -->
