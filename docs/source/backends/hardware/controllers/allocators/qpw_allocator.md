# QPW Allocator

`QPWAllocator` jointly allocates reaction-wheel torques and magnetorquer dipole moments by direction-weighted, box-constrained least squares. When the requested torque cannot be met, it gives up magnitude before direction. It restores 0.2.2's `MTQ_w_RW_QPW` allocation as an allocator stage of `AttitudeController`.

## Mathematical Model

With the combined torque map $M = \begin{bmatrix} A_{\text{rw}} & -[\mathbf{B}_b]_\times A_{\text{mtq}} \end{bmatrix}$ and the stacked command $\mathbf{u} = [\mathbf{u}_{\text{rw}}; \mathbf{u}_{\text{mtq}}]$ (see {doc}`QP Allocator <qp_allocator>`), the torque error is $\mathbf{e} = M\mathbf{u} - \boldsymbol{\tau}_{\text{ref}}$. Split it along and across the requested direction $\hat{\boldsymbol{\tau}} = \boldsymbol{\tau}_{\text{ref}} / \|\boldsymbol{\tau}_{\text{ref}}\|$:

$$
P_\parallel = \hat{\boldsymbol{\tau}}\hat{\boldsymbol{\tau}}^\top, \qquad
P_\perp = I_3 - P_\parallel .
$$

The allocator solves

$$
\min_{\mathbf{u}} \; w_\parallel \|P_\parallel \mathbf{e}\|_2^2 + w_\perp \|P_\perp \mathbf{e}\|_2^2
= \min_{\mathbf{u}} \|W(M\mathbf{u} - \boldsymbol{\tau}_{\text{ref}})\|_2^2,
\qquad W = \sqrt{w_\parallel}\,P_\parallel + \sqrt{w_\perp}\,P_\perp ,
$$

subject to $|\mathbf{u}_{\text{rw}}| \le \mathbf{u}_{\text{rw},\max}$ and $|\mathbf{u}_{\text{mtq}}| \le \mathbf{m}_{\max}$. The weighted columns $WM$ and target $W\boldsymbol{\tau}_{\text{ref}}$ go to the same primal active-set solver as `QPAllocator`. This is the weighted least-squares allocation of Härkegård (2002); see also Johansen and Fossen (2013) and the {doc}`citations page </contributing/citations>`.

- `parallel_weight` $w_\parallel$ (default `1.0`) and `perpendicular_weight` $w_\perp$ (default `100.0`) are 0.2.2's values. Both weights and their ratio must be finite and positive. The direct function and compiled controller both use a parallel weight of 1 and a perpendicular weight of $w_\perp / w_\parallel$. This removes the common scale before the solver checks the torque magnitude.
- $w_\perp = w_\parallel$ gives `QPAllocator`'s problem.
- A zero request returns zero commands.
- In `AttitudeController`, the request is the feedback torque minus any known magnetorquer dump torque, and the Hogan-Schaub desaturation stage runs after allocation, as for `LPAllocator` and `QPAllocator`.

On redundant actuator sets (for example a four-wheel pyramid) the weighted optimum is not unique in $\mathbf{u}$. The achieved torque $M\mathbf{u}$ is unique, but the command chosen is whatever the shared QP solver returns.

## Usage

```python
from GenADCS.backends.python.hardware import AttitudeController, MRPFeedbackLinearized
from GenADCS.backends.python.hardware.ADCS_subsystem.controllers import QPWAllocator

ctrl = AttitudeController(feedback=MRPFeedbackLinearized(kp=0.05, kd=0.08), allocator=QPWAllocator())
```

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator.qpwallocator
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: QPWAllocator

   Direction-weighted QP combined RW + MTQ torque allocator. ``QPWAllocator(parallel_weight = 1.0, perpendicular_weight = 100.0)``; throws ``std::invalid_argument`` unless both weights and their ratio are finite and positive. Free function ``allocate_qpw(tau_ref, a_rw, a_mtq, b_body, rw_max_torque, mtq_max_dipole, parallel_weight, perpendicular_weight)``.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct QPWAllocator

   Direction-weighted QP combined RW + MTQ torque allocator. ``QPWAllocator::new(parallel_weight, perpendicular_weight) -> Result``; ``QPWAllocator::default()`` uses 1 and 100. Free function ``allocate_qpw(tau_ref, a_rw, a_mtq, b_body, rw_max_torque, mtq_max_dipole, parallel_weight, perpendicular_weight)``.
```

:::

::::
