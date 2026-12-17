# QP Allocator

`QPAllocator` jointly allocates reaction-wheel torques and magnetorquer dipole moments via box-constrained quadratic programming (primal active-set).

With [Hogan–Schaub desaturation](../desaturation/hogan_schaub_desaturation.md), the controller applies the bounded wheel nullspace correction after the solve. When magnetic dumping is active, the controller reserves the magnetorquers for dumping. The solve below then has only wheel columns and uses the [compensated torque request](../attitude_controller.md).

## Mathematical Model

Given desired body torque $\boldsymbol{\tau}_{\text{ref}} \in \mathbb{R}^3$, reaction-wheel axis matrix $A_{\text{rw}} \in \mathbb{R}^{3 \times n_{\text{rw}}}$, magnetorquer axis matrix $A_{\text{mtq}} \in \mathbb{R}^{3 \times n_{\text{mtq}}}$, and measured body magnetic field $\mathbf{B}_b \in \mathbb{R}^3$, the allocator minimizes the squared torque error:

$$
\min_{\mathbf{u}_{\text{rw}},\, \mathbf{u}_{\text{mtq}}} \;
\left\|
\begin{bmatrix} A_{\text{rw}} & -[\mathbf{B}_b]_\times A_{\text{mtq}} \end{bmatrix}
\begin{bmatrix} \mathbf{u}_{\text{rw}} \\ \mathbf{u}_{\text{mtq}} \end{bmatrix}
- \boldsymbol{\tau}_{\text{ref}}
\right\|_2^2
$$

subject to the box constraints:

$$
|\mathbf{u}_{\text{rw}}| \le \mathbf{u}_{\text{rw},\max}, \qquad
|\mathbf{u}_{\text{mtq}}| \le \mathbf{m}_{\max}
$$

In dimensionless normalized coordinates $\mathbf{u} \in [-1, 1]^{n_a}$ (each command divided by its limit) with scaled effectiveness matrix $A$ and target $\mathbf{b}$ (columns and torque divided by $\tau_{\max}$, the largest torque component any single actuator can produce), this is solved as

$$
\min_{\mathbf{u} \in [-1, 1]^{n_a}} \;
\tfrac{1}{2} \left\| A \mathbf{u} - \mathbf{b} \right\|_2^2 + \tfrac{1}{2} \mu \left\| \mathbf{u} \right\|_2^2,
\qquad \mu = 10^{-12},
$$

using a primal active-set solver. With more actuators than torque axes (for example a 4-wheel pyramid, or magnetorquers, which cannot make torque along $\mathbf{B}$), $A^\top A$ is singular and many commands give the same torque. The small effort term makes the optimum unique: among those commands the allocator returns the one with the least normalized effort $\sum_i (u_i / u_{i,\max})^2$. When the requested torque cannot be met, the residual $A\mathbf{u} - \mathbf{b}$ stays large and the effort term would amplify its rounding into the torque-free part of the command. Two things prevent this. The gradient $A^\top (A\mathbf{u} - \mathbf{b}) + \mu \mathbf{u}$ is formed with a compensated dot product. Magnetorquer columns, which are normal to $\mathbf{B}$ only up to rounding, see only the part of the residual normal to $\mathbf{B}$; this is exact, since magnetorquers cannot make torque along $\mathbf{B}$. The C++ allocator is built with `-ffp-contract=off` so that it rounds like the Python and Rust ones.

The effort term makes the achieved torque slightly smaller than the exact box-constrained least-squares torque. Along an axis whose actuators can produce at most $\sigma \tau_{\max}$ there, the relative shortfall is about $\mu / \sigma^2$, whatever the size of the requested torque. It is below $10^{-6}$ unless an axis is served only by actuators more than $10^{3}$ times weaker than the strongest one. For example, with one 20 mN·m wheel and 0.1 A·m² magnetorquers in a 42 µT field ($\sigma \approx 2 \times 10^{-4}$), the magnetorquer axes lose 1 to 4 $\times 10^{-5}$ of their torque; with a 0.3 N·m wheel and 0.05 A·m² magnetorquers ($\sigma \approx 7 \times 10^{-6}$) they lose 1 to 5 %.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator.qpallocator
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: QPAllocator

   Quadratic-programming combined reaction wheel and magnetorquer torque allocator.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct QPAllocator

   Quadratic-programming combined reaction wheel and magnetorquer torque allocator.
```

:::

::::
