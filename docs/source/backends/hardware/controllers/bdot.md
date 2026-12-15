# B-dot Controller

`BDot` is a magnetic detumbling controller that damps spacecraft angular rates using only magnetometer measurements and magnetorquers.

## Mathematical Model

Let $\mathbf{B}_b(t_k) \in \mathbb{R}^3$ be the body-frame magnetic field measured by the first enabled onboard magnetometer at control step $k$, and $\Delta t_{\text{ctrl}} > 0$ be the control period. Using a backward finite difference,

$$
\dot{\mathbf{B}}_b \approx \frac{\mathbf{B}_b(t_k) - \mathbf{B}_b(t_{k-1})}{\Delta t_{\text{ctrl}}}
$$

the desired body-frame magnetic dipole moment with scalar gain $k_B > 0$ is:

$$
\mathbf{m}_{\text{body}} = -k_B \, \dot{\mathbf{B}}_b
$$

The dipole vector is mapped to individual magnetorquer commands via the Moore-Penrose pseudoinverse $A_{\text{mtq}}^+$ and saturated to per-torquer limits $\mathbf{m}_{\max}$:

$$
\mathbf{m}_{\text{cmd}} = \operatorname{clip}\!\left(A_{\text{mtq}}^+ \mathbf{m}_{\text{body}},\, -\mathbf{m}_{\max},\, \mathbf{m}_{\max}\right)
$$

On the initial step (when no prior measurement is stored), or if $\Delta t_{\text{ctrl}} \le 0$ or no valid magnetometer reading is available, $\mathbf{m}_{\text{cmd}} = \mathbf{0}$. After a missing reading, the first valid sample starts a new pair and also commands zero.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.bdot
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: BDot

   B-dot magnetic detumbling controller.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct BDot

   B-dot magnetic detumbling controller.
```

:::

::::
