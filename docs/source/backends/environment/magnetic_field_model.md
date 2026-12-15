# Magnetic field

`Environment.magnetic_field` gives the geomagnetic field that the magnetometer, the residual dipole torque and the magnetorquers use. Three spherical-harmonic models are bundled, with their coefficients, on the Python, C++ and Rust backends.

| Model | Field | Valid dates (UTC) | Degree |
| --- | --- | --- | --- |
| `IGRF14()` | IGRF-14 internal field, linear interpolation between 5-year epochs | 1900-01-01 to 2030-01-01 | 13 |
| `WMM()` | NOAA World Magnetic Model 2025 with its linear secular variation | 2025-01-01 to 2029-12-31 | 12 |
| `CHAOS8(include_static=True)` | CHAOS-8.7 core field, six-point interpolation in time | decimal years 1997.1 to 2027.1 | 20 time-dependent, plus a static field to 185 |

`MagneticFieldModel` is the base class. `CHAOS8(include_static=False)` drops the degree 21 to 185 lithospheric field and keeps degree 20. A date outside the valid range raises `ValueError`.

## Inputs and outputs

`field_inertial_tesla(position_inertial_m, epoch_jd)`, also available as `field(...)`, takes an inertial (GCRF) position in metres and a UTC Julian date. It returns the field vector in tesla in the same inertial axes. The position is rotated to the Earth-fixed frame with the library's GCRF to ECEF conversion, the Gauss coefficients are evaluated at the geocentric radius, colatitude and longitude, and the result is rotated back. Only the internal (core and crust) field is modelled; there is no external or ring-current field. The evaluation raises `ValueError` for a position at the origin. UT1 is taken equal to UTC.

The field depends on the epoch. Give `State.orbit.julian_date` a date inside the valid range of the model you choose.

## Selecting a model

```python
from GenADCS import CHAOS8, Environment, IGRF14, WMM

environment = Environment(magnetic_field=IGRF14())
environment = Environment(magnetic_field=CHAOS8(include_static=False))
```

The compiled propagators evaluate `IGRF14`, `WMM` and `CHAOS8`, and no other class. Without a magnetic field, a magnetometer or a residual dipole torque raises `ValueError` on the Python backend. A user subclass of `MagneticFieldModel` works for standalone calls to `field`, not inside `simulate`.

## API reference

```{eval-rst}
.. autoclass:: GenADCS.backends.python.environment.magnetic_field_model.magnetic_field_model.MagneticFieldModel
   :members: field_inertial_tesla, field

.. autoclass:: GenADCS.backends.python.environment.magnetic_field_model.igrf14.igrf14.IGRF14
   :show-inheritance:

.. autoclass:: GenADCS.backends.python.environment.magnetic_field_model.wmm.wmm.WMM
   :show-inheritance:

.. autoclass:: GenADCS.backends.python.environment.magnetic_field_model.chaos8.chaos8.CHAOS8
   :show-inheritance:
```

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Spherical Harmonics <../python_reference/environment/magnetic_field_model/_spherical_harmonics>
Chaos8 <../python_reference/environment/magnetic_field_model/chaos8/chaos8>
Igrf14 <../python_reference/environment/magnetic_field_model/igrf14/igrf14>
Python module <../python_reference/environment/magnetic_field_model/magnetic_field_model>
Wmm <../python_reference/environment/magnetic_field_model/wmm/wmm>
```

<!-- Python module pages: generated end -->
