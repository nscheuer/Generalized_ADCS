# Hogan–Schaub Desaturation

`HoganSchaubManagement` implements continuous nullspace reaction-wheel momentum management with optional magnetorquer momentum dumping.

## Mathematical Model

Given reaction-wheel angular momenta $\mathbf{h}_w \in \mathbb{R}^{n_{\text{rw}}}$, nullspace gain $k > 0$, and target wheel momentum $h^* \in \mathbb{R}$, the nullspace bias vector is:

$$
\mathbf{u}_0 = k \left(\mathbf{h}_w - h^* \mathbf{1}\right)
$$

When magnetorquer dumping is enabled ($k_m > 0$) and a valid body magnetic field $\mathbf{B}_b$ is measured ($\|\mathbf{B}_b\|_2^2 > 10^{-18}$), the net body-frame wheel momentum error and desired dipole are:

$$
\mathbf{H}_{\text{err}} = \sum_{w=1}^{n_{\text{rw}}} \hat{\mathbf{a}}_w \left(h_{w} - h^*\right), \qquad
\mathbf{m}_{\text{body}} = \frac{k_m}{\|\mathbf{B}_b\|_2^2} \left(\mathbf{H}_{\text{err}} \times \mathbf{B}_b\right)
$$

which is allocated to the magnetorquers via:

$$
\mathbf{m}_{\text{cmd}} = \operatorname{clip}\!\left(A_{\text{mtq}}^+ \mathbf{m}_{\text{body}},\, -\mathbf{m}_{\max},\, \mathbf{m}_{\max}\right)
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.desaturation.hoganschaubdesaturation
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: HoganSchaubManagement

   Continuous nullspace and optional magnetorquer wheel momentum management.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct HoganSchaubManagement

   Continuous nullspace and optional magnetorquer wheel momentum management.
```

:::

::::
