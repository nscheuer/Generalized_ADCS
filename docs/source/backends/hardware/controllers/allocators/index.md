# Allocators

Allocators distribute the desired 3-axis control torque $\boldsymbol{\tau}_c$ across the spacecraft's reaction wheels and, for combined allocators, magnetorquers.

```{toctree}
:maxdepth: 1

l2_allocator
linfty_allocator
lp_allocator
qp_allocator
qpw_allocator
qpg_allocator
```

## Mathematical Model

Allocator kinds are identified by integer constants:

- `ALLOC_L2 = 0` (`L2Allocator`): minimum-$L_2$-norm pseudoinverse allocation for reaction wheels.
- `ALLOC_LINFINITY = 1` (`LInfinityAllocator`): minimum-$L_\infty$-norm (min-max) allocation for reaction wheels.
- `ALLOC_LP = 2` (`LPAllocator`): linear-programming combined reaction-wheel and magnetorquer allocation.
- `ALLOC_QP = 3` (`QPAllocator`): quadratic-programming combined reaction-wheel and magnetorquer allocation.
- `ALLOC_QPW = 4` (`QPWAllocator`): direction-weighted QP combined allocation.
- `ALLOC_QPG = 5` (`QPGAllocator`): body-rate-weighted QP combined allocation.

An allocator's one parameter (the QPW weight ratio or the QPG `gamma`; `0` for the others) is `Allocator.to_params()[0]` and is stored in the compiled controller's last parameter slot.

Wheel-only allocators clamp commanded wheel torques to per-wheel limits (`saturate_wheels`):

$$
u_{\text{rw}, i} = \operatorname{clip}\!\left(u_i,\, -u_{\max, i},\, u_{\max, i}\right)
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.allocator.allocator
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: Allocator

   Base class for reaction-wheel and combined torque allocators.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: trait Allocator

   Base trait for reaction-wheel and combined torque allocators.
```

:::

::::
