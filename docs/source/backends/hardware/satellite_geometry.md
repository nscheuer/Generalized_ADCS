# Satellite Geometry

`SatelliteGeometry` defines spacecraft mass $m$, body-frame inertia tensor $\mathbf{J} \in \mathbb{R}^{3 \times 3}$, center-of-mass offset $\mathbf{r}_{\text{cm}} \in \mathbb{R}^3$, and surface panels. Each `SatellitePanel` is a flat surface element with body-frame position $\mathbf{r}_p$, extrinsic XYZ Euler orientation $(\phi, \theta, \psi)$ (roll, pitch, yaw in radians, rotating local $+Z$ $[0, 0, 1]^T$ to outward unit normal $\hat{\mathbf{n}}$), dimensions $(w, h)$ (area $A = w h$), optical coefficients $(\eta_s, \eta_d, \eta_a)$ satisfying $\eta_s + \eta_d + \eta_a = 1$, and aerodynamic drag coefficient $C_d$.

## Mathematical Model

For each `SatellitePanel` with extrinsic XYZ Euler orientation $(\phi, \theta, \psi)$ (roll, pitch, yaw), the outward unit normal $\hat{\mathbf{n}}_b$ in the body frame is obtained by rotating the local $+Z$ face normal via $R_z(\psi) R_y(\theta) R_x(\phi)$:

$$
\hat{\mathbf{n}}_b = R_z(\psi) R_y(\theta) R_x(\phi) \begin{bmatrix} 0 \\ 0 \\ 1 \end{bmatrix} = \begin{bmatrix} \cos\psi \sin\theta \cos\phi + \sin\psi \sin\phi \\ \sin\psi \sin\theta \cos\phi - \cos\psi \sin\phi \\ \cos\theta \cos\phi \end{bmatrix}
$$

With width $w$, height $h$, centroid $\mathbf{p}_p$, and spacecraft center of mass $\mathbf{r}_{\text{cm}}$, the panel surface area and moment arm are:

$$
A = w h, \qquad \mathbf{r}_b = \mathbf{p}_p - \mathbf{r}_{\text{cm}}
$$

If starting from components $k$, compute the totals below before passing `mass`, `center_of_mass` and `inertia` to `SatelliteGeometry`. Each component has mass $m_k$, center $\mathbf{c}_k$ and inertia $\mathbf{J}_{\text{cm}, k}$ about its own center expressed in body axes.

$$
m = \sum_k m_k, \qquad \mathbf{r}_{\text{cm}} = \frac{1}{m} \sum_k m_k \mathbf{c}_k
$$

$$
\mathbf{J} = \sum_k \left[ \mathbf{J}_{\text{cm}, k} + m_k \left( \left(\mathbf{d}_k \cdot \mathbf{d}_k\right) \mathbf{I}_3 - \mathbf{d}_k \mathbf{d}_k^T \right) \right], \qquad \mathbf{d}_k = \mathbf{c}_k - \mathbf{r}_{\text{cm}}
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.hardware.satellite_geometry.satellite_geometry
   :members:
   :undoc-members: false
   :show-inheritance:

.. automodule:: GenADCS.backends.python.hardware.satellite_geometry.satellite_panel
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::hardware

.. cpp:struct:: SatelliteGeometry

   Satellite structural geometry and mass properties.

   .. cpp:function:: SatelliteGeometry(double mass_value, std::array<double, 9> inertia_value, std::vector<SatellitePanel> panels_value = {}, std::array<double, 3> center_of_mass_value = {0.0, 0.0, 0.0})

      Construct a SatelliteGeometry from mass, inertia tensor, panels, and center of mass.

.. cpp:struct:: SatellitePanel

   Flat surface panel used for aerodynamic and solar radiation pressure models.

   .. cpp:function:: SatellitePanel(std::array<double, 3> position_value, std::array<double, 3> orientation_value, std::array<double, 2> dimensions_value, double eta_s_value = 0.0, double eta_d_value = 0.0, double eta_a_value = 1.0, double cd_value = 2.2)

      Construct a SatellitePanel from position, extrinsic XYZ Euler orientation (roll, pitch, yaw) in radians rotating +Z [0, 0, 1] to the outward normal, dimensions, and optical/drag coefficients.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: struct SatelliteGeometry

   Rust-native physical properties of a satellite.

   :field mass: Total spacecraft mass (kg).
   :field inertia: 3x3 inertia tensor (:math:`\text{kg}\cdot\text{m}^2`).
   :field panels: Surface panels.
   :field center_of_mass: Center-of-mass offset (m).

.. describe:: struct SatellitePanel

   Rust-native surface panel used by satellite force and torque models.

   :field position: Panel center position in the body frame (m).
   :field orientation: Extrinsic XYZ Euler angles (roll, pitch, yaw) in radians rotating local +Z [0, 0, 1] to the outward panel normal in the body frame via ``Rz(yaw) * Ry(pitch) * Rx(roll)``.
   :field dimensions: Panel width and height (m).
   :field eta_s: Specular reflectivity coefficient.
   :field eta_d: Diffuse reflectivity coefficient.
   :field eta_a: Absorptivity coefficient.
   :field cd: Aerodynamic drag coefficient.
```

:::

::::

## Assumptions and limitations

- The spacecraft is rigid. Mass, inertia and centre of mass stay constant during a run, also when thrusters fire.
- Each panel is a one-sided flat rectangle. The drag and SRP models do not let panels shade each other. See [Drag model](../dynamics/drag_model.md) and [Solar radiation pressure](../dynamics/srp_model.md).

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Satellite Panel <../python_reference/hardware/satellite_geometry/satellite_panel>
```

<!-- Python module pages: generated end -->
