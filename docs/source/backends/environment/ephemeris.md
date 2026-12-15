# Ephemeris

`Environment.ephemeris` gives the Sun and Moon positions that solar radiation pressure, lunisolar third-body gravity, the Sun sensors, the star tracker's Moon gate and eclipse geometry use. One model is bundled, `DE421`, on the Python, C++ and Rust backends. `EphemerisModel` is the base class.

## DE421

`DE421(filepath=None)` reads the JPL DE421 planetary ephemeris from its SPK kernel (Chebyshev types 2 and 3) with compiled kernels. With no argument it loads the kernel bundled with the package. The kernel covers 1899-12-04 through 2053. The parsed kernel is cached per path, and an instance pickles by its path so multiprocessing workers share one copy.

| Method | Returns |
| --- | --- |
| `position_eci(target, epoch_jd_tdb, observer="earth")` | geometric target-minus-observer position in km, inertial axes |
| `velocity_eci(target, epoch_jd_tdb, observer="earth")` | the same difference for velocity, km/s |
| `state_eci(target, epoch_jd_tdb, observer="earth")` | position and velocity from one kernel traversal |
| `position(body_id, epoch_jd)`, `velocity(body_id, epoch_jd)` | Earth-centred position (km) or velocity (km/s) of `BODY_SUN`, `BODY_EARTH` or `BODY_MOON` |
| `available_bodies` | the names accepted for `target` and `observer` |

`target` and `observer` are lower-case names from `available_bodies` (the planets, `"moon"`, `"sun"` and `"earth"`) or NAIF identifiers. The epoch arguments are TDB Julian dates. The simulation converts its UTC epoch to TDB itself and multiplies the vectors by 1000 to get metres, so you need to convert only when you call the model directly: `GenADCS.backends.python.helpers.math.time.utc_jd_to_tdb_jd`.

## Eclipse

`EphemerisModel.eclipse_state(spacecraft_position_m, sun_position_m, occulting_body_radius_m, sun_radius_m)` returns `(illumination, in_umbra, in_penumbra)`. The Sun and the central body are spheres, and `illumination` is the visible fraction of the solar disc, from 0 to 1. SRP uses it as the shadow factor with the body's `reference_radius` and the Sun radius `SUN_RADIUS_M` = 695 700 000 m (IAU 2015).

## Selecting a model

```python
from GenADCS import DE421, Environment

environment = Environment(ephemeris=DE421())
environment = Environment(ephemeris=DE421("/path/to/de421.bsp"))
```

SRP, `LunisolarForceModel` and the Sun and star-tracker sensors raise `ValueError` without an ephemeris, and the compiled propagators accept `DE421` only.

For a custom kernel, pass the same `DE421` instance to `Environment` and `LunisolarForceModel` when you enable lunisolar gravity. Keep the file accessible to all workers. The Python, C++ and Rust backends use this path in coupled simulations.

The Python package includes the kernel data. Build the native extensions separately. If you call the C++ `DE421()` constructor directly, its default path is relative to the source tree used to compile it. Pass a file path explicitly when deploying the extension elsewhere.

## API reference

```{eval-rst}
.. autoclass:: GenADCS.backends.python.environment.ephemeris.ephemeris_model.EphemerisModel
   :members: position, velocity, eclipse_state, sun_position_eci

.. autoclass:: GenADCS.backends.python.environment.ephemeris.de421.de421.DE421
   :members: position_eci, velocity_eci, state_eci, available_bodies
   :show-inheritance:
```
