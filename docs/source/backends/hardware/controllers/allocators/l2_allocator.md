# L2 Allocator

`L2Allocator` computes the minimum-$L_2$-norm reaction-wheel torque allocation with nullspace momentum desaturation.

## Mathematical Model

Let $A$ have the wheel axes as columns. For the requested wheel torque $\boldsymbol{\tau}_{\rm req}$, the minimum-norm command is $\mathbf u_c=A^+\boldsymbol{\tau}_{\rm req}$. The [attitude controller](../attitude_controller.md) has already accounted for any magnetic dumping torque in this request.

The allocator projects the momentum bias into the null space, $\mathbf d=(I-A^+A)\mathbf u_0$. If $\mathbf u_c$ is within the wheel limits, it uses the largest common scale that keeps every wheel within its limit.

$$
\mathbf u_{\rm rw}=\mathbf u_c+\alpha\mathbf d,\qquad
\alpha=\max\{a\in[0,1]: |u_{c,i}+a d_i|\le u_{\max,i}\text{ for every }i\}.
$$

Since $A\mathbf d=0$, scaling the whole correction preserves the allocated body torque. For example, two parallel wheels with zero requested body torque, a requested bias of $(0.5,-0.5)$ mN m and limits of $(0.2,1.0)$ mN m receive $(0.2,-0.2)$ mN m. Clipping the two independently would introduce a net torque of $-0.3$ mN m.

If the base command already exceeds a limit, the allocator drops the bias and clips the base command wheel by wheel. In this case the delivered body torque can differ from the request.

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
