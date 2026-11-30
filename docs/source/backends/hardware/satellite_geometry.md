# Satellite Geometry

`SatelliteGeometry` defines spacecraft mass $m$, body-frame inertia tensor $\mathbf{J} \in \mathbb{R}^{3 \times 3}$, center-of-mass offset $\mathbf{r}_{\text{cm}} \in \mathbb{R}^3$, and surface panels. Each `SatellitePanel` is a flat surface element with body-frame position $\mathbf{r}_p$, outward unit normal $\hat{\mathbf{n}}$, dimensions $(w, h)$ (area $A = w h$), optical coefficients $(\eta_s, \eta_d, \eta_a)$ satisfying $\eta_s + \eta_d + \eta_a = 1$, and aerodynamic drag coefficient $C_d$.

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

      Construct a SatellitePanel from position, normal, dimensions, and optical/drag coefficients.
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
   :field orientation: Outward unit normal vector in the body frame.
   :field dimensions: Panel width and height (m).
   :field eta_s: Specular reflectivity coefficient.
   :field eta_d: Diffuse reflectivity coefficient.
   :field eta_a: Absorptivity coefficient.
   :field cd: Aerodynamic drag coefficient.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Satellite Panel <../python_reference/hardware/satellite_geometry/satellite_panel>
```

<!-- Python module pages: generated end -->
