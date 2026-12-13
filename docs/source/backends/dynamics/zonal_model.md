# Zonal Gravity Model

The zonal gravity model computes the central gravitational force plus selectable axisymmetric zonal harmonic perturbations $J_2$ through $J_6$.

## Which radius sets the gravity field?

The default EGM2008 zonal coefficients use a reference radius of 6,378,136.3 m.
The default `Earth().reference_radius` is 6,378,137 m, the WGS84 equatorial radius
used for the spherical eclipse model. The 0.7 m difference is intentional.

The runtime stores the body's radius. For the default field,
`ZonalForceModel.coefficients_for_radius` multiplies each coefficient by
$(R_\mathrm{EGM}/R_\mathrm{body})^n$ so that $J_n R^n$ stays constant.
Changing the body radius can therefore change eclipse timing while leaving
the default zonal acceleration unchanged.

`ZonalForceModel` uses the EGM2008 radius when `environment.j_gravity` is
`None` or the gravity model was constructed without coefficients, including
`J2()` through `J6()`. Passing an explicit coefficient array to
`JGravityModel` means the coefficients are defined at the body's
`reference_radius`, even if the numbers match the bundled values.
The read-only `uses_default_coefficients` property records that choice
before either model selects degrees. For example, selecting only J2 from a
custom J2/J3 field keeps the same radius as selecting both degrees.

Standalone `JGravityModel.evaluate` has no environment and always uses the
Earth gravity constants. Use `ZonalForceModel` to evaluate a field for a
specific body.

## Mathematical Model

For a spacecraft at inertial position $\mathbf{r}_i = [x, y, z]^T$ with radius $r = \|\mathbf{r}_i\|_2 > 0$, central body gravitational parameter $\mu$, equatorial reference radius $R$, and sine of latitude $s = z / r$, the gravitational potential with zonal harmonics $J_n$ ($n = 2, \dots, 6$) is:

$$
U(\mathbf{r}_i) = \frac{\mu}{r} \left[ 1 - \sum_{n=2}^{6} J_n \left(\frac{R}{r}\right)^n P_n(s) \right]
$$

where $P_n(s)$ is the Legendre polynomial of degree $n$. The gravitational force on a spacecraft of mass $m$ is $\mathbf{F}_i = m \nabla U(\mathbf{r}_i)$.

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.dynamics.zonal_model.zonal
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::dynamics

.. cpp:function:: V zonal(const V &position, double mass, double epoch, double mu, double radius, const Eigen::VectorXd &coefficients)

   Compute central plus J2--J6 zonal gravity force in inertial coordinates [N].
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: pub fn zonal_gravity_force_native(position_i: [f64; 3], mass: f64, _epoch_jd: f64, gravitational_parameter: f64, reference_radius: f64, zonal_coefficients: &[f64]) -> Result<[f64; 3], &'static str>

   Compute the force on a body due to a central gravity field with zonal harmonic coefficients J2 through J6 [N].

   :field position_i: Spacecraft inertial position [m].
   :field mass: Spacecraft mass [kg].
   :field _epoch_jd: Epoch in Julian days.
   :field gravitational_parameter: Central body gravitational parameter [m^3/s^2].
   :field reference_radius: Central body equatorial reference radius [m].
   :field zonal_coefficients: Zonal harmonic coefficients [J2, J3, J4, J5, J6].
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Zonal <../python_reference/dynamics/zonal_model/zonal>
```

<!-- Python module pages: generated end -->
