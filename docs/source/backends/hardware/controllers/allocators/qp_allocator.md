# QP Allocator

`QPAllocator` jointly allocates reaction-wheel torques and magnetorquer dipole moments via box-constrained quadratic programming (primal active-set).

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

In dimensionless normalized coordinates $\mathbf{u} \in [-1, 1]^{n_a}$ with scaled effectiveness matrix $A$ and target $\mathbf{b}$, this is solved as $\min_{\mathbf{u} \in [-1, 1]^{n_a}} \frac{1}{2} \mathbf{u}^\top H \mathbf{u} - \mathbf{g}^\top \mathbf{u}$ where $H = A^\top A$ and $\mathbf{g} = A^\top \mathbf{b}$ using a primal active-set solver.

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

   Quadratic-programming combined RW + MTQ torque allocator.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct QPAllocator

   Quadratic-programming combined RW + MTQ torque allocator.
```

:::

::::
