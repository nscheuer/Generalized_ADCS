# Drag Model

The projected-area aerodynamic drag model computes the atmospheric drag force and torque on a faceted spacecraft geometry.

## Mathematical Model

Let $\mathbf{v}_{\text{rel}, b} = R_{b \leftarrow i}(\mathbf{q}) \mathbf{v}_{\text{rel}, i}$ be the spacecraft velocity relative to the local atmosphere in body coordinates, with speed $v = \|\mathbf{v}_{\text{rel}, b}\|_2$. For each panel $k$ with outward unit normal $\hat{\mathbf{n}}_{b,k}$, area $A_k$, drag coefficient $C_{d,k}$, and moment arm $\mathbf{r}_{b,k}$ from the center of mass, the incidence cosine is $c_k = \hat{\mathbf{n}}_{b,k} \cdot \mathbf{v}_{\text{rel}, b} / v$. Panels facing the flow ($c_k > 0$) experience a force:

$$
\mathbf{f}_{b,k} = -\frac{1}{2} \rho v A_k C_{d,k} c_k \mathbf{v}_{\text{rel}, b}
$$

The total inertial drag force and body-frame drag torque are:

$$
\mathbf{F}_i = R_{i \leftarrow b}(\mathbf{q}) \sum_{c_k > 0} \mathbf{f}_{b,k}, \qquad
\boldsymbol{\tau}_b = \sum_{c_k > 0} \mathbf{r}_{b,k} \times \mathbf{f}_{b,k}
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.dynamics.drag_model.projected_area
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::dynamics

.. cpp:function:: V drag(const V &velocity, const Q &q, double density, const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas, const Eigen::VectorXd &cd, const Eigen::MatrixXd &arms, bool torque)

   Compute projected-area aerodynamic drag force (inertial, [N]) or torque (body, [N m]).
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub fn projected_area_drag(relative_velocity_i: Vector3, q_b_from_i: Quaternion, density_kg_m3: f64, normals_b: &[Vector3], arms_b: Option<&[Vector3]>, areas_m2: &[f64], drag_coefficients: &[f64]) -> Result<(Vector3, Vector3), &'static str>

   Compute inertial-frame drag force [N] and body-frame drag torque [N m].

   :field relative_velocity_i: Spacecraft velocity relative to atmosphere in inertial coordinates [m/s].
   :field q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
   :field density_kg_m3: Atmospheric mass density [kg/m^3].
   :field normals_b: Unit outward panel normals in body coordinates.
   :field arms_b: Optional panel moment arms in body coordinates [m].
   :field areas_m2: Panel surface areas [m^2].
   :field drag_coefficients: Panel drag coefficients.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Projected Area <../python_reference/dynamics/drag_model/projected_area>
```

<!-- Python module pages: generated end -->
