# L-infinity Allocator

`LInfinityAllocator` minimizes the peak individual reaction-wheel torque ($\|\mathbf{u}\|_\infty$) across redundant wheels before applying nullspace desaturation.

## Mathematical Model

Let $\mathbf{u}_{\text{base}} = A_{\text{rw}}^+ \boldsymbol{\tau}_c$ and let $V \in \mathbb{R}^{n_{\text{rw}} \times r}$ be an orthonormal basis for $\ker(A_{\text{rw}})$, where $r = n_{\text{rw}} - \operatorname{rank}(A_{\text{rw}})$. The allocator seeks:

$$
\mathbf{u}^* = \arg\min_{\mathbf{u} = \mathbf{u}_{\text{base}} + V \mathbf{z}} \|\mathbf{u}\|_\infty
$$

- For $r = 0$, $\mathbf{u}^* = \mathbf{u}_{\text{base}}$.
- For $r = 1$ ($V = [\mathbf{v}]$), the exact 1D minimum is found by evaluating all pairwise equality points $z = -(u_{\text{base}, i} \mp u_{\text{base}, j}) / (v_i \mp v_j)$ with $|v_i \mp v_j| > 10^{-12}$.
- For $r \ge 2$, a 40-iteration subgradient descent on $\|\mathbf{u}_{\text{base}} + V \mathbf{z}\|_\infty$ is run, tracking the lowest-norm iterate $\mathbf{u}^*$.

Nullspace desaturation and per-wheel torque saturation are then applied:

$$
\mathbf{u}_{\text{rw}} = \operatorname{clip}\!\left(\mathbf{u}^* + N \mathbf{u}_0,\, -\mathbf{u}_{\max},\, \mathbf{u}_{\max}\right)
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator.linftyallocator
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: LInfinityAllocator

   Minimum-L-infinity-norm (min-max wheel torque) allocator.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct LInfinityAllocator

   Minimum-L-infinity-norm (min-max wheel torque) allocator.
```

:::

::::
