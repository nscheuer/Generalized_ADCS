# Atmosphere

`Environment.atmosphere` gives the neutral density that the drag models use. Two models are bundled, and both work on the Python, C++ and Rust backends.

| Model | What it is | Depends on |
| --- | --- | --- |
| `NRLMSISE00` | The NRLMSISE-00 empirical model (Picone et al., 2002), evaluated at the geodetic altitude, latitude and longitude of the spacecraft | position, UTC date, solar and geomagnetic indices |
| `SMADAtmosphere` | A tabulated density profile from *Space Mission Analysis and Design* with log-linear interpolation in altitude, as in GenADCS 0.2.2 | altitude only; the date and direction are ignored |

`AtmosphericModel` is the base class. `NRMLSISE` is an alias of `NRLMSISE00`.

All positions are inertial metres, all dates are UTC Julian dates and density is in kg/m³. The air co-rotates rigidly with the Earth at 7.292115e-5 rad/s about the inertial $z$ axis, which fixes the velocity of the spacecraft relative to the air.

## NRLMSISE00

`NRLMSISE00(*, f107=None, f107a=None, ap=None, space_weather=None)`. With no arguments it uses F10.7 = F10.7A = 150 sfu and Ap = 4, the NRLMSISE-00 reference case.

| Option | Unit | Meaning |
| --- | --- | --- |
| `f107` | sfu | Pinned 10.7 cm flux of the previous day |
| `f107a` | sfu | Pinned centred 81-day mean of F10.7 |
| `ap` | none | Pinned daily geomagnetic Ap |
| `space_weather` | | A `SpaceWeather` record of daily indices |

Each index is the pinned value if you gave one, else the recorded value for the UTC day, else the fallback (150, 150, 4). `indices(epoch_jd)` returns the `(f107, f107a, ap)` the model uses at a date. `density(position_inertial_m, epoch_jd, ...)` returns the density; its keyword arguments override the indices for that call only. `NRLMSISE00.density_geodetic` takes explicit indices and ignores the model's settings.

The compiled integrators use the daily-Ap mode only. The seven-value `ap_array` of the standalone `density` call is not used inside a simulation.

## SpaceWeather

`SpaceWeather` holds one row of F10.7, F10.7A and Ap for each UTC day. Build it with `SpaceWeather.from_csv(path)` for a CelesTrak `SW-All.csv`, `SpaceWeather.from_arrays(...)`, or `SpaceWeather.download()`. The download asks before it fetches a file when it runs in a terminal, and raises `FileNotFoundError` otherwise unless you pass `allow_download=True`. `covers(epoch_jd)` tells whether a date is inside the record, and `estimated` flags days whose F10.7 was interpolated, predicted or replaced by the 81-day mean.

The column conventions, the warnings and the data sources are listed on the [drag model page](../dynamics/drag_model.md).

## SMADAtmosphere

`SMADAtmosphere(altitude_range=None, rho_range=None)` takes node altitudes in km and densities in kg/m³. The default table has 25 nodes from 0 to 1000 km. The altitude is spherical, $\|\mathbf{r}\| - 6378.1363$ km. Below the first node the first density is returned, and above the last node the density decays with the scale height of the last interval. The nodes must be finite, with strictly increasing altitude, positive density and a density that falls over the last interval. `interpolate(altitude_km)` evaluates the profile. The profile and its equations are on the [drag model page](../dynamics/drag_model.md).

## Selecting a model

```python
from GenADCS import Environment, NRLMSISE00, SMADAtmosphere, SpaceWeather

environment = Environment(atmosphere=SMADAtmosphere())                  # table, date-independent
environment = Environment(atmosphere=NRLMSISE00(f107=180.0, ap=12.0))  # pinned indices
environment = Environment(atmosphere=NRLMSISE00(space_weather=SpaceWeather.from_csv("SW-All.csv")))
```

Drag needs an atmosphere. Without one, or with a user subclass of `AtmosphericModel`, the compiled drag path raises `ValueError`.

## API reference

```{eval-rst}
.. autoclass:: GenADCS.backends.python.environment.atmosphere.atmospheric_model.AtmosphericModel

.. autoclass:: GenADCS.backends.python.environment.atmosphere.NRMLSISE00.nrlmsise00.NRLMSISE00
   :members: indices, density, density_geodetic, FALLBACK_F107, FALLBACK_F107A, FALLBACK_AP

.. autoclass:: GenADCS.backends.python.environment.atmosphere.space_weather.space_weather.SpaceWeather
   :members: from_csv, from_arrays, download, covers, indices, end_jd

.. autoclass:: GenADCS.backends.python.environment.atmosphere.SMAD.smad.SMADAtmosphere
   :members: interpolate, log_density
```

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Nrlmsise00 Core <../python_reference/environment/atmosphere/NRMLSISE00/_nrlmsise00_core>
Nrlmsise00 Data <../python_reference/environment/atmosphere/NRMLSISE00/_nrlmsise00_data>
Nrlmsise00 <../python_reference/environment/atmosphere/NRMLSISE00/nrlmsise00>
Smad <../python_reference/environment/atmosphere/SMAD/smad>
Atmospheric Model <../python_reference/environment/atmosphere/atmospheric_model>
Space Weather <../python_reference/environment/atmosphere/space_weather/space_weather>
```

<!-- Python module pages: generated end -->
