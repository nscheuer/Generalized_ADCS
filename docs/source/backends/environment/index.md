# Environment

The `Environment` object holds the models of the space environment that a simulation reads: the central body, gravity, atmosphere, magnetic field, ephemeris and star catalogue. You pass it to `simulate(satellite, environment, dynamics, state, solver, backend=...)`.

```python
from GenADCS import CHAOS8, DE421, Earth, Environment, J2, NRLMSISE00

environment = Environment(
    planetary_body=Earth(),
    atmosphere=NRLMSISE00(),
    magnetic_field=CHAOS8(),
    ephemeris=DE421(),
)
```

Every field except `planetary_body` defaults to `None`, so a model is present only if you choose it. A force, torque or sensor that needs a model raises an error when the simulation is prepared if its model is missing; it never falls back silently.

## Models

| Field | Models | Page |
| --- | --- | --- |
| `planetary_body` | `Earth()` (default), `PlanetaryBody(name, gravitational_parameter, reference_radius)` | [Body and gravity](gravity.md) |
| `j_gravity` | `JGravityModel`, `J2` to `J6` | [Body and gravity](gravity.md) |
| `atmosphere` | `NRLMSISE00` (with `SpaceWeather`), `SMADAtmosphere` | [Atmosphere](atmosphere.md) |
| `magnetic_field` | `IGRF14`, `WMM`, `CHAOS8` | [Magnetic field](magnetic_field_model.md) |
| `ephemeris` | `DE421` | [Ephemeris](ephemeris.md) |
| `star_catalogue` | `StarCatalogue` | [Star catalogue](star_catalogue.md) |

`AtmosphericModel`, `MagneticFieldModel` and `EphemerisModel` are the base classes of those families. The `NRMLSISE` name is an alias of `NRLMSISE00`.

## Which model each feature needs

| You use | Environment field it reads | If it is missing |
| --- | --- | --- |
| `ZonalForceModel` | `planetary_body`, and `j_gravity` for custom coefficients | not applicable: `Earth()` and the EGM2008 J2 to J6 are the defaults |
| Drag models (`ProjectedAreaDragForceModel`, `SentmanDragForceModel` and their torque models) | `atmosphere` | `ValueError`: compiled drag requires `NRLMSISE00()` or `SMADAtmosphere()` |
| SRP models | `ephemeris` (Sun position, eclipse), `planetary_body` (radius) | `ValueError`: requires `DE421()` |
| `LunisolarForceModel` | `ephemeris` | `ValueError`: requires `DE421()` |
| `StaticResidualDipoleModel` | `magnetic_field` | `ValueError`: compiled residual dipole requires IGRF14, CHAOS8 or WMM |
| Magnetometer | `magnetic_field` | `ValueError`: magnetometer requires an environment magnetic model |
| Sun sensors, star tracker | `ephemeris` | `ValueError`: Sun and star tracker sensors require an ephemeris |
| Star tracker with `min_stars > 0` | `star_catalogue`, unless the tracker has its own | the tracker uses `StarCatalogue.default()` |

The errors above are the ones the Python backend raises. Sun-dependent mission-logic conditions (eclipse and Sun-angle conditions, the Sun goal) use the bundled DE421 kernel on every backend when the environment has no ephemeris.

`Environment.j_gravity` has no effect on its own. It is read when a `ZonalForceModel` is constructed, so add a `ZonalForceModel` to `dynamics.forces` to use custom coefficients.

## Units, frames and time

| Quantity | Convention |
| --- | --- |
| Position | metres, inertial (ECI, GCRF axes) |
| Epoch | UTC Julian date, except the `DE421` position, velocity and state methods, which take a TDB Julian date |
| Magnetic field | tesla, in the same inertial axes |
| Atmospheric density | kg/m³ |
| Gravity | acceleration in m/s² from the models, force in N from `ZonalForceModel` |
| `DE421` vectors | kilometres and km/s, Earth-centred |

Where a model needs the Earth's orientation (the magnetic field models and NRLMSISE-00), it converts from GCRF with the library's own frame conversions, and it takes UT1 equal to UTC. See [Reference frames](../helpers/math/frames.md) and [Time scales](../helpers/math/time.md).

The `Environment` is Earth-specific beyond the body constants. `PlanetaryBody` changes the gravitational parameter and radius that gravity, eclipse and Keplerian propagation use. The frame conversions, the Earth rotation rate that co-rotates the atmosphere (7.292115e-5 rad/s), the geodetic altitude, the magnetic field models and the ephemeris remain those of the Earth.

## Backends

Python, C++ and Rust each have a class for every model, with the same name and the same options. You build the environment from the Python classes and pass it to `simulate` with any `backend`; the native backends read each model by its class name and settings. The compiled propagators accept only the bundled models in each family: a user subclass of `AtmosphericModel`, `MagneticFieldModel` or `EphemerisModel` is not evaluated inside the compiled integration loop. Use it only for standalone calls such as `model.density(...)` or `model.field(...)`.

```{toctree}
:maxdepth: 1

gravity
atmosphere
magnetic_field_model
ephemeris
star_catalogue
```

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Environment <../python_reference/environment/environment>
Earth <../python_reference/environment/planetary_body/earth>
Planetary Body <../python_reference/environment/planetary_body/planetary_body>
```

<!-- Python module pages: generated end -->
