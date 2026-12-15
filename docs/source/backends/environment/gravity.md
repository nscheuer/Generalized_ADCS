# Body and gravity

`Environment.planetary_body` sets the central body's gravitational parameter and reference radius. `Environment.j_gravity` optionally sets the zonal harmonics J2 to J6 of that body's field.

## Planetary body

`PlanetaryBody(name, gravitational_parameter, reference_radius)` stores $\mu = GM$ in m³/s² and the equatorial reference radius in metres.

`Earth()` is the default. It uses $\mu = 3.986004415\times 10^{14}$ m³/s², the TT-compatible value of IERS Conventions (2010) that is also the scale of the EGM2008 coefficients, and the WGS 84 semi-major axis 6 378 137 m. The body supplies the central gravity of the coupled propagators, the Keplerian orbit, and the radius used for eclipse and limb geometry. Both values must be finite and positive.

## Zonal gravity

`JGravityModel(degrees=(2, 3, 4, 5, 6), coefficients=None)` selects any subset of the zonal harmonics J2 to J6. `J2()`, `J3()`, `J4()`, `J5()` and `J6()` select a single degree.

| Option | Meaning |
| --- | --- |
| `degrees` | Degrees to include, from 2 to 6. Other values raise `ValueError`. |
| `coefficients` | Five dimensionless values ordered J2, J3, J4, J5, J6, defined at the body's `reference_radius`. `None` selects the bundled coefficients. |

The bundled coefficients are the EGM2008 zonals, $J_n = -\sqrt{2n+1}\,C_{n0}$, with the reference radius 6 378 136.3 m of that model (J2 = 1.082626173852222e-3). `uses_default_coefficients` is `True` when the bundled values were selected. For the default field the runtime rescales each coefficient by $(R_\mathrm{EGM}/R_\mathrm{body})^n$ so the acceleration does not depend on the body radius. The [zonal gravity page](../dynamics/zonal_model.md) gives the potential and this scaling in full.

The inertial $z$ axis is the symmetry axis of the field. The model does not depend on the epoch.

`evaluate(position_inertial_m, epoch_jd=0.0)` returns the central plus zonal acceleration in m/s² in inertial axes. It always uses the Earth constants above, so use `ZonalForceModel` to evaluate the field for the body of an `Environment`.

To apply the field in a simulation, add a `ZonalForceModel(geometry, environment, degrees)` to `dynamics.forces`. Without it the propagators apply central gravity only, from the body.

```python
from GenADCS import Environment, J2
from GenADCS.backends.python.dynamics import ZonalForceModel

environment = Environment(j_gravity=J2())
zonal = ZonalForceModel(satellite.geometry, environment)
```

## API reference

```{eval-rst}
.. autoclass:: GenADCS.backends.python.environment.planetary_body.planetary_body.PlanetaryBody
   :members:

.. autoclass:: GenADCS.backends.python.environment.planetary_body.earth.Earth
   :show-inheritance:

.. autoclass:: GenADCS.backends.python.environment.gravity.j_gravity_model.JGravityModel
   :members: evaluate, uses_default_coefficients
```

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

J2 <../python_reference/environment/gravity/j2>
J3 <../python_reference/environment/gravity/j3>
J4 <../python_reference/environment/gravity/j4>
J5 <../python_reference/environment/gravity/j5>
J6 <../python_reference/environment/gravity/j6>
J Gravity Model <../python_reference/environment/gravity/j_gravity_model>
```

<!-- Python module pages: generated end -->
