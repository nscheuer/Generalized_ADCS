# LP Allocator

`LPAllocator` jointly allocates reaction-wheel torques and magnetorquer dipole moments via linear programming (two-phase simplex).

With [Hogan–Schaub desaturation](../desaturation/hogan_schaub_desaturation.md), the controller applies the bounded wheel nullspace correction after the solve. When magnetic dumping is active, the controller reserves the magnetorquers for dumping. The solve below then has only wheel columns and uses the [compensated torque request](../attitude_controller.md).

## Mathematical Model

Given desired body torque $\boldsymbol{\tau}_{\text{ref}} \in \mathbb{R}^3$, reaction-wheel axis matrix $A_{\text{rw}} \in \mathbb{R}^{3 \times n_{\text{rw}}}$, magnetorquer axis matrix $A_{\text{mtq}} \in \mathbb{R}^{3 \times n_{\text{mtq}}}$, and measured body magnetic field $\mathbf{B}_b \in \mathbb{R}^3$, the allocator solves:

$$
\max_{T,\, \mathbf{u}_{\text{rw}},\, \mathbf{u}_{\text{mtq}}} \; T
$$

subject to:

$$
\begin{bmatrix} A_{\text{rw}} & -[\mathbf{B}_b]_\times A_{\text{mtq}} \end{bmatrix}
\begin{bmatrix} \mathbf{u}_{\text{rw}} \\ \mathbf{u}_{\text{mtq}} \end{bmatrix}
= T \, \frac{\boldsymbol{\tau}_{\text{ref}}}{\|\boldsymbol{\tau}_{\text{ref}}\|_2}, \qquad
0 \le T \le \|\boldsymbol{\tau}_{\text{ref}}\|_2
$$

$$
|\mathbf{u}_{\text{rw}}| \le \mathbf{u}_{\text{rw},\max}, \qquad
|\mathbf{u}_{\text{mtq}}| \le \mathbf{m}_{\max}
$$

where column $j$ of $-[\mathbf{B}_b]_\times A_{\text{mtq}}$ is $\mathbf{a}_{\text{mtq}, j} \times \mathbf{B}_b$. The solver normalizes active channels to $x_k = u_k / u_{\max, k} + 1 \in [0, 2]$ and $\tilde{T} = T / \|\boldsymbol{\tau}_{\text{ref}}\|_2 \in [0, 1]$, and returns zeros if $\boldsymbol{\tau}_{\text{ref}} = \mathbf{0}$ or the problem is infeasible.

With redundant actuators the maximizing $T$ has many solutions, and a bare simplex vertex pins the extra channels at their limits. A second LP therefore fixes $T$ at its optimum $T^\star$ and minimizes the normalized effort:

$$
\min_{\mathbf{u}} \; \sum_k \frac{|u_k|}{u_{\max, k}}
\quad \text{subject to the same torque equality at } T = T^\star
\text{ and the same bounds.}
$$

It is solved with $u_k / u_{\max,k} = p_k - q_k$, $p_k, q_k \ge 0$, $p_k + q_k \le 1$. If that LP reports infeasible (round-off only), the first-stage vertex is returned.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator.lpallocator
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: LPAllocator

   Linear-programming combined reaction wheel and magnetorquer torque allocator.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct LPAllocator

   Linear-programming combined reaction wheel and magnetorquer torque allocator.
```

:::

::::
