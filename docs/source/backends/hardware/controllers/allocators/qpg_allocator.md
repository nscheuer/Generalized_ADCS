# QPG Allocator

`QPGAllocator` jointly allocates reaction-wheel torques and magnetorquer dipole moments by body-rate-weighted, box-constrained least squares. It weights the torque error along the spin axis differently from the transverse error. It restores 0.2.2's `MTQ_w_RW_QPG` allocation as an allocator stage of `AttitudeController`.

## Mathematical Model

With the combined torque map $M$ and command $\mathbf{u}$ of the {doc}`QP Allocator <qp_allocator>` and the estimated body rate $\boldsymbol{\omega}$, the square-root weight is

$$
W(\boldsymbol{\omega}) = I_3 + \gamma\,\frac{\boldsymbol{\omega}\boldsymbol{\omega}^\top}{\boldsymbol{\omega}^\top\boldsymbol{\omega}},
$$

and $W = I_3$ when $\|\boldsymbol{\omega}\|^2 < 10^{-12}$ or $|\gamma| < 10^{-15}$. The allocator solves

$$
\min_{\mathbf{u}} \|W(\boldsymbol{\omega})(M\mathbf{u} - \boldsymbol{\tau}_{\text{ref}})\|_2^2
$$

subject to the actuator bounds, with the same primal active-set solver as `QPAllocator`. The squared torque error along $\boldsymbol{\omega}$ is weighted by $(1+\gamma)^2$ and the transverse error by 1, so $\gamma > 0$ protects the spin-axis torque and $-1 < \gamma < 0$ relaxes it. This is the weighted least-squares allocation of Härkegård (2002); see also Johansen and Fossen (2013) and the {doc}`citations page </contributing/citations>`.

- `gamma` is required, as in 0.2.2, and must be finite. 0.2.2's example used `0.1`. `gamma = 0` gives `QPAllocator`'s problem. `gamma = -1` makes $W$ singular, so the spin-axis error is ignored.
- In `AttitudeController`, $\boldsymbol{\omega}$ is the body rate the controller receives (the estimate when an estimator runs). The request and the desaturation stage are handled as for `LPAllocator` and `QPAllocator`.

At `gamma = -1` above the rate threshold, a wheel or magnetic torque parallel to the spin axis cannot reduce the weighted error. The minimum-effort command for that actuator is zero. Before normalizing the problem, the solver treats a projected torque as zero when its largest absolute component is at most 16 times double-precision machine epsilon times the largest absolute component of its original vector. This covers rounding in the projection matrix and the three-term products. The test applies separately to the requested torque, each wheel axis and each magnetic torque per unit dipole. A weak magnetic field alone does not erase transverse authority.

The weighted achieved torque is unique. At the singular setting the unweighted spin-axis component can vary between optimal solutions. See {doc}`QPW Allocator <qpw_allocator>` for the least-effort convention.

## Usage

```python
from GenADCS.backends.python.hardware import AttitudeController, MRPFeedbackLinearized
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import QPGAllocator

ctrl = AttitudeController(feedback=MRPFeedbackLinearized(kp=0.05, kd=0.08), allocator=QPGAllocator(gamma=0.1))
```

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator.qpgallocator
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: QPGAllocator

   Body-rate-weighted QP combined RW + MTQ torque allocator. ``QPGAllocator(gamma)``; throws ``std::invalid_argument`` unless ``gamma`` is finite. Free function ``allocate_qpg(tau_ref, a_rw, a_mtq, b_body, rw_max_torque, mtq_max_dipole, omega, gamma)``.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct QPGAllocator

   Body-rate-weighted QP combined RW + MTQ torque allocator. ``QPGAllocator::new(gamma) -> Result``. Free function ``allocate_qpg(tau_ref, a_rw, a_mtq, b_body, rw_max_torque, mtq_max_dipole, omega, gamma)``.
```

:::

::::
