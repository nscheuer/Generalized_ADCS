# Hogan–Schaub Desaturation

`HoganSchaubManagement` implements continuous nullspace reaction-wheel momentum management with optional magnetorquer momentum dumping, after Hogan and Schaub (JGCD 38(10), 2015). Each wheel can have its own target momentum.

## Mathematical Model

Given reaction-wheel angular momenta $\mathbf{h}_w \in \mathbb{R}^{n_{\text{rw}}}$, nullspace gain $k > 0$, and per-wheel target momenta $\mathbf{h}^* \in \mathbb{R}^{n_{\text{rw}}}$, the nullspace bias vector is:

$$
\mathbf{u}_0 = k \left(\mathbf{h}_w - \mathbf{h}^*\right)
$$

`target_momentum` takes either one number, used for every wheel ($\mathbf{h}^* = h^* \mathbf{1}$), or a sequence with one entry per wheel, in the order of `ADCSSubsystem.reaction_wheels`. A scalar gives exactly the same results as the equivalent broadcast vector.

When magnetorquer dumping is enabled ($k_m > 0$) and a valid body magnetic field $\mathbf{B}_b$ is measured ($\|\mathbf{B}_b\|_2^2 > 10^{-18}$), the net body-frame wheel momentum error and desired dipole are:

$$
\mathbf{H}_{\text{err}} = \sum_{w=1}^{n_{\text{rw}}} \hat{\mathbf{a}}_w \left(h_{w} - h^*_{w}\right), \qquad
\mathbf{m}_{\text{body}} = \frac{k_m}{\|\mathbf{B}_b\|_2^2} \left(\mathbf{H}_{\text{err}} \times \mathbf{B}_b\right)
$$

which is allocated to the magnetorquers via:

$$
\mathbf{m}_{\text{cmd}} = \operatorname{clip}\!\left(A_{\text{mtq}}^+ \mathbf{m}_{\text{body}},\, -\mathbf{m}_{\max},\, \mathbf{m}_{\max}\right)
$$

The [attitude controller](../attitude_controller.md) subtracts the predicted torque from this limited dipole before allocating wheel torques. With `LPAllocator` or `QPAllocator` the magnetorquers are reserved for dumping while it is active. All four allocators support the wheel nullspace correction even when `mtq_gain=0`. A nonzero correction requires redundant wheel axes and room within the torque limits.

## Targets and validation

The constructor checks that the target is finite and, for a sequence, one-dimensional and non-empty. When the simulation is set up, every backend also checks, for the default controller and every state-machine mode controller:

- a per-wheel target has one entry per reaction wheel, and
- $|h^*_i| \le h_{\max,i}$ for every wheel, where $h_{\max,i}$ is the wheel's `max_momentum` (equality is allowed).

Either failure raises `ValueError`.

With all wheels inside their limits, the steady state is $\mathbf{h}_w = \mathbf{h}^*$: the nullspace term removes the part of $\mathbf{h}_w - \mathbf{h}^*$ in the null space of the wheel axis matrix $A = [\hat{\mathbf{a}}_1 \cdots \hat{\mathbf{a}}_{n_{\text{rw}}}]$, and magnetorquer dumping removes $A(\mathbf{h}_w - \mathbf{h}^*)$. To store a body-frame momentum $\mathbf{h}_b$ in the wheels, use the minimum-norm per-wheel target $\mathbf{h}^* = A^+ \mathbf{h}_b$.

Version 0.2.2 took a body-frame 3-vector `h_target` instead. A body-frame target cannot say how momentum is shared across the null space of four or more wheels, so 3.0 takes the target per wheel.

```python
desat = HoganSchaubManagement(gain=0.5, target_momentum=[0.02, -0.01, 0.03, 0.015], mtq_gain=0.2)
ctrl = AttitudeController(feedback=MRPFeedbackLinearized(kp=0.05, kd=0.08), desaturation=desat)
```

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.desaturation.hoganschaubdesaturation
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: HoganSchaubManagement

   Continuous nullspace and optional magnetorquer wheel momentum management.
   ``HoganSchaubManagement(gain, target_momentum, mtq_gain)`` takes a scalar
   target; ``HoganSchaubManagement(gain, Eigen::VectorXd target_momenta, mtq_gain)``
   takes one target per wheel. ``target_vector(n_wheels)`` returns the per-wheel
   targets and ``validate_desaturation_targets`` checks them against the wheel limits.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct HoganSchaubManagement

   Continuous nullspace and optional magnetorquer wheel momentum management.
   ``HoganSchaubManagement::new(gain, target, mtq_gain)`` takes a scalar target;
   ``HoganSchaubManagement::new_per_wheel(gain, targets, mtq_gain)`` takes one target
   per wheel (``DesatTarget::PerWheel``). ``target_vector(n_wheels)`` returns the
   per-wheel targets and ``validate_desaturation_targets`` checks them against the
   wheel limits.
```

:::

::::
