# B-cross Controller

`BCross` is a magnetic rate-damping controller that uses both magnetometer and gyroscope measurements to command a dipole orthogonal to the local magnetic field.

## Mathematical Model

Let $\mathbf{B}_b \in \mathbb{R}^3$ and $\boldsymbol{\omega}_b \in \mathbb{R}^3$ be the body-frame magnetic field and angular velocity measured by the first enabled magnetometer and gyroscope, respectively. When $\|\mathbf{B}_b\|_2^2 > 10^{-18}$, the desired body dipole moment with scalar gain $k > 0$ is:

$$
\mathbf{m}_{\text{body}} = \frac{k}{\|\mathbf{B}_b\|_2^2} \left(\boldsymbol{\omega}_b \times \mathbf{B}_b\right)
$$

The resulting magnetic torque $\boldsymbol{\tau} = \mathbf{m}_{\text{body}} \times \mathbf{B}_b = -k \, P_{\mathbf{B}_b^\perp} \boldsymbol{\omega}_b$ directly opposes the component of angular velocity perpendicular to $\mathbf{B}_b$. The dipole is allocated to individual magnetorquers via:

$$
\mathbf{m}_{\text{cmd}} = \operatorname{clip}\!\left(A_{\text{mtq}}^+ \mathbf{m}_{\text{body}},\, -\mathbf{m}_{\max},\, \mathbf{m}_{\max}\right)
$$

If either sensor reading is unavailable or $\|\mathbf{B}_b\|_2^2 \le 10^{-18}$, $\mathbf{m}_{\text{cmd}} = \mathbf{0}$.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.bcross
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: BCross

   B-cross magnetic rate-damping controller.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct BCross

   B-cross magnetic rate-damping controller.
```

:::

::::
