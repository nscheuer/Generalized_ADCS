# Solar Radiation Pressure Model

The projected-area solar radiation pressure (SRP) model computes the photon radiation force and torque on a faceted spacecraft geometry.

## Mathematical Model

Let $\mathbf{d}_i = \mathbf{r}_{\odot,i} - \mathbf{r}_i$ be the spacecraft-to-Sun vector with distance $d = \|\mathbf{d}_i\|_2 > 0$, and $\hat{\mathbf{s}}_b = R_{b \leftarrow i}(\mathbf{q}) (\mathbf{d}_i / d)$ be the unit Sun direction in body coordinates. With solar radiation pressure at $1\;\text{AU}$ given by $P_0 = 1361 / c_0$ [Pa] and eclipse illumination factor $\nu \in [0, 1]$, the local radiation pressure is:

$$
P = P_0 \left(\frac{\text{AU}}{d}\right)^2 \nu
$$

For each sunlit panel $k$ ($c_k = \hat{\mathbf{n}}_{b,k} \cdot \hat{\mathbf{s}}_b > 0$) with area $A_k$, moment arm $\mathbf{r}_{b,k}$, and optical coefficients $(\rho_{s,k}, \rho_{d,k}, \rho_{a,k})$ (specular, diffuse, absorptive), the panel force is:

$$
\mathbf{f}_{b,k} = -P A_k c_k \left[(\rho_{a,k} + \rho_{d,k})\hat{\mathbf{s}}_b + \left(2\rho_{s,k} c_k + \frac{2}{3}\rho_{d,k}\right)\hat{\mathbf{n}}_{b,k}\right]
$$

The total inertial SRP force and body-frame SRP torque are:

$$
\mathbf{F}_i = R_{i \leftarrow b}(\mathbf{q}) \sum_{c_k > 0} \mathbf{f}_{b,k}, \qquad
\boldsymbol{\tau}_b = \sum_{c_k > 0} \mathbf{r}_{b,k} \times \mathbf{f}_{b,k}
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.dynamics.srp_model.projected_area
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::dynamics

.. cpp:function:: V srp(const V &position, const V &sun, const Q &q, const Eigen::MatrixXd &normals, const Eigen::VectorXd &areas, const Eigen::MatrixXd &optical, const Eigen::MatrixXd &arms, double illumination, bool torque)

   Compute projected-area solar radiation pressure force (inertial, [N]) or torque (body, [N m]).
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub fn projected_area_srp_force(position_i: Vector3, sun_position_i: Vector3, q_b_from_i: Quaternion, normals_b: &[Vector3], areas: &[f64], optical_coefficients: &[Vector3], illumination: f64) -> Result<Vector3, &'static str>

   Compute projected-area solar radiation pressure force in inertial coordinates [N].

   :field position_i: Spacecraft inertial position [m].
   :field sun_position_i: Sun inertial position [m].
   :field q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
   :field normals_b: Unit outward panel normals in body coordinates.
   :field areas: Panel surface areas [m^2].
   :field optical_coefficients: Panel optical coefficients (specular, diffuse, absorptive).
   :field illumination: Eclipse illumination factor in [0, 1].

.. describe:: pub fn projected_area_srp_torque(position_i: Vector3, sun_position_i: Vector3, q_b_from_i: Quaternion, normals_b: &[Vector3], arms_b: &[Vector3], areas: &[f64], optical_coefficients: &[Vector3], illumination: f64) -> Result<Vector3, &'static str>

   Compute projected-area solar radiation pressure torque in body coordinates [N m].

   :field position_i: Spacecraft inertial position [m].
   :field sun_position_i: Sun inertial position [m].
   :field q_b_from_i: Attitude quaternion transforming inertial to body coordinates.
   :field normals_b: Unit outward panel normals in body coordinates.
   :field arms_b: Panel moment arms in body coordinates [m].
   :field areas: Panel surface areas [m^2].
   :field optical_coefficients: Panel optical coefficients (specular, diffuse, absorptive).
   :field illumination: Eclipse illumination factor in [0, 1].
```

:::

::::

## Assumptions and limitations

- Panels do not shade each other. Every sunlit panel contributes its whole area.
- Panels are one-sided flat plates. A panel facing away from the Sun feels no pressure. Model a two-sided plate as two panels.
- Only the central body casts a shadow, as a sphere of radius `reference_radius` with a conical umbra and penumbra. The Moon does not eclipse the Sun, and the atmosphere does not dim sunlight near the limb.
- Only direct sunlight acts. Earth albedo, Earth infrared radiation and thermal re-emission from the spacecraft are not modelled.
- The Sun direction is geometric, without aberration or light time. The solar irradiance is fixed at 1361 W/m² at 1 AU.

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Projected Area <../python_reference/dynamics/srp_model/projected_area>
```

<!-- Python module pages: generated end -->
