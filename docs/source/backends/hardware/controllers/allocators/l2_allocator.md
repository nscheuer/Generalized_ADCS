# L2 Allocator

`L2Allocator` computes the minimum-$L_2$-norm reaction-wheel torque allocation with nullspace momentum desaturation.

## Mathematical Model

Given the desired body torque $\boldsymbol{\tau}_c \in \mathbb{R}^3$, reaction-wheel axis matrix $A_{\text{rw}} \in \mathbb{R}^{3 \times n_{\text{rw}}}$ with Moore-Penrose pseudoinverse $A_{\text{rw}}^+$, orthogonal nullspace projector $N = I_{n_{\text{rw}}} - A_{\text{rw}}^+ A_{\text{rw}}$, and nullspace desaturation bias $\mathbf{u}_0 \in \mathbb{R}^{n_{\text{rw}}}$, the commanded wheel torques are:

$$
\mathbf{u}_{\text{rw}} = \operatorname{clip}\!\left(A_{\text{rw}}^+ \boldsymbol{\tau}_c + N \mathbf{u}_0,\, -\mathbf{u}_{\max},\, \mathbf{u}_{\max}\right)
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator.l2allocator
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: L2Allocator

   Minimum-L2-norm Moore-Penrose pseudoinverse allocator.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct L2Allocator

   Minimum-L2-norm Moore-Penrose pseudoinverse allocator.
```

:::

::::
