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

If the candidate exceeds a wheel limit, the allocator tries a bounded allocation that minimizes the peak fraction of available wheel torque. This can recover a feasible request when wheels have unequal limits. For two parallel wheels with limits of 0.2 and 1.0 mN m, a request of 0.8 mN m uses two thirds of each limit.

The allocator then uses the [same nullspace scaling as L2](l2_allocator.md). If the base command still exceeds a limit, it drops the desaturation bias and clips the base command.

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
