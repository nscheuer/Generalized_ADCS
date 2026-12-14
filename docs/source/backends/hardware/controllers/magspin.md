# MagSpin Controller

`MagSpin` is a Lyapunov-based magnetorquer-only spin-stabilized vector-pointing controller (implementing Algorithm 1 from Fisch et al., IEEE Aerospace Conference, 2026, [doi:10.1109/AERO66936.2026.11519962](https://doi.org/10.1109/AERO66936.2026.11519962)).

## Mathematical Model

Let $\hat{\mathbf{a}} \in \mathbb{R}^3$ ($\|\hat{\mathbf{a}}\|_2 = 1$) be the target body spin axis, $h^* > 0$ be the target angular momentum magnitude, and $\bar{\mathbf{h}} = h^* \hat{\mathbf{a}}$. From the spacecraft inertia $J$ and angular velocity $\boldsymbol{\omega}$, the body-frame angular momentum is $\mathbf{h} = J \boldsymbol{\omega}$.

Given the goal quaternion $\mathbf{q}_{\text{goal}}$ (whose 3rd row of $R_{b \leftarrow i}(\mathbf{q}_{\text{goal}})$ defines the target inertial vector $\hat{\mathbf{s}}_i$), the unit target pointing vector in body coordinates is:

$$
\hat{\mathbf{s}}_b = \frac{R_{b \leftarrow i}(\mathbf{q}) \, \hat{\mathbf{s}}_i}{\|R_{b \leftarrow i}(\mathbf{q}) \, \hat{\mathbf{s}}_i\|_2}
$$

The spin-stabilization error $e_{\text{ss}}$ and pointing error $e_p$ are:

$$
e_{\text{ss}} = \left\|\hat{\mathbf{a}} - \frac{\mathbf{h}}{h^*}\right\|_2, \qquad
e_p = \begin{cases}
\left\|\hat{\mathbf{s}}_b - \frac{\mathbf{h}}{\|\mathbf{h}\|_2}\right\|_2, & \|\mathbf{h}\|_2 > 10^{-12}, \\
\infty, & \text{otherwise.}
\end{cases}
$$

Using the measured body magnetic field $\mathbf{B}_b$, the raw dipole direction switches between spin stabilization and momentum-vector pointing according to tolerances $\text{tol}_{\text{ss}}, \text{tol}_p > 0$:

$$
\boldsymbol{\mu}_{\text{raw}} = \begin{cases}
\mathbf{B}_b \times (\bar{\mathbf{h}} - \mathbf{h}), & e_{\text{ss}} > \text{tol}_{\text{ss}}, \\
\mathbf{B}_b \times \left(\|\mathbf{h}\|_2 \hat{\mathbf{s}}_b - \mathbf{h}\right), & e_{\text{ss}} \le \text{tol}_{\text{ss}} \text{ and } e_p > \text{tol}_p, \\
\mathbf{0}, & \text{otherwise.}
\end{cases}
$$

When $\|\boldsymbol{\mu}_{\text{raw}}\|_2 > 10^{-18}$, the desired body dipole is smoothly saturated using gain $k > 0$ and dipole limit $\mu_{\max}$ (`max_dipole`, or $\max_i m_{\max, i}$ if unset):

$$
\alpha = \begin{cases}
1, & k = \infty, \\
\tanh\!\left(\dfrac{k \, \|\boldsymbol{\mu}_{\text{raw}}\|_2}{h^*}\right), & \text{otherwise,}
\end{cases}
\qquad
\mathbf{m}_{\text{body}} = \mu_{\max} \, \alpha \, \frac{\boldsymbol{\mu}_{\text{raw}}}{\|\boldsymbol{\mu}_{\text{raw}}\|_2}
$$

Finally, $\mathbf{m}_{\text{cmd}} = \operatorname{clip}\!\left(A_{\text{mtq}}^+ \mathbf{m}_{\text{body}},\, -\mathbf{m}_{\max},\, \mathbf{m}_{\max}\right)$.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.ADCS_subsystem.controllers.magspin
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware::controllers

.. cpp:class:: MagSpin

   Magnetic spin-stabilization controller.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct MagSpin

   Magnetic spin-stabilization controller.
```

:::

::::
