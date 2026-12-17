# MagSpin Controller

`MagSpin` is a Lyapunov-based magnetorquer-only spin-stabilized vector-pointing controller (implementing Algorithm 1 from Fisch et al., IEEE Aerospace Conference, 2026, [doi:10.1109/AERO66936.2026.11519962](https://doi.org/10.1109/AERO66936.2026.11519962)).

## Mathematical Model

MagSpin controls angular momentum in two stages. In the notation of [Fisch et al., Eq. (2) and Algorithm 1](https://roboticexplorationlab.org/papers/Sun_pointing_attitude_control_paper.pdf), the rigid-body angular momentum in body coordinates is $\mathbf h = J\boldsymbol\omega$. Here $J$ is the controller's inertia tensor, the same quantity the simulation passes as `total_inertia`. The law uses all three components of $\mathbf h$. It does not add separately stored wheel momentum.

1. **Spin stabilization.** `MagSpin(axis=...)` gives the desired body direction $\hat{\mathbf a}$ for angular momentum. `target_momentum` sets its magnitude $h^* > 0$. The controller drives $\mathbf h$ toward $\bar{\mathbf h}=h^*\hat{\mathbf a}$. Transverse momentum still matters even when $\mathbf h \cdot \hat{\mathbf a} = h^*$.
2. **Momentum pointing.** Once the spin error is within tolerance, the controller compares $\mathbf h/\|\mathbf h\|_2$ with the target direction. Angular velocity and momentum can point in different directions during a maneuver. The pointing command uses the current magnitude $\|\mathbf h\|_2$.

The goal's body boresight $\hat{\mathbf b}$ and `MagSpin.axis` can differ. The goal rotation maps the requested inertial direction onto $\hat{\mathbf b}$, so the controller recovers that direction as

$$
\hat{\mathbf{s}}_i=R_{b\leftarrow i}(\mathbf q_{\rm goal})^\mathsf{T}\hat{\mathbf b}.
$$

For example, a `VectorGoal` with `body_axis=(1, 0, 0)` encodes the target in the first row of the goal rotation. A spacecraft stabilizing momentum about body $+Z$ can still use that target. The controller steers angular momentum toward it, so the $+X$ instrument may sweep around the target as the spacecraft spins. For `TwoVectorGoal` the first correspondence defines the target and the second fixes roll, which MagSpin does not control.

The unit target pointing vector in body coordinates is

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
