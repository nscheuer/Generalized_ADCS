# Star catalogue

`Environment.star_catalogue` is the sky that a star tracker uses to check that enough stars are visible. It matters only for trackers with `min_stars > 0`; the other tracker options do not read a catalogue. A tracker's own `star_catalogue` takes precedence over the environment's, and with neither the run uses `StarCatalogue.default()`.

A `StarCatalogue` stores fixed inertial (ICRS/J2000) unit directions $\mathbf{s} = [\cos\delta\cos\alpha,\ \cos\delta\sin\alpha,\ \sin\delta]$ and visual magnitudes. Parallax, proper motion and aberration are neglected. Entries are sorted by magnitude, then identifier, so the first visible star is the brightest on every backend.

| Constructor | Contents |
| --- | --- |
| `StarCatalogue.default()` | 30 bright navigation stars with Hipparcos identifiers, Vmag from -1.46 to 2.27 (the GenADCS 0.2.2 catalogue) |
| `StarCatalogue.bright_star(max_vmag=6.5, path=None)` | The Yale Bright Star Catalogue, 5th revised edition, from the bundled file; 8 404 stars have a position and Vmag of 6.5 or brighter |
| `StarCatalogue(directions, vmag, ids=None, names=None)` | Your own `(n, 3)` directions and `(n,)` magnitudes |
| `StarCatalogue.from_ra_dec(ra, dec, vmag, ids=None, names=None)` | Right ascension and declination in radians |

## Queries

| Method | Returns |
| --- | --- |
| `visible_stars(boresight, fov_half_angle, position=None, moon=None, earth_radius=...)` | Indices of stars in the field of view and not behind the Earth or Moon disc. `position` and `moon` are in metres; `None` skips that occlusion. |
| `count_visible_stars(...)` | The number of such stars |
| `stars_in_cone(direction, radius, max_vmag=None)` | Indices within an angular radius, radians |
| `stars_in_region(ra_min, ra_max, dec_min, dec_max, max_vmag=None)` | Indices in a right-ascension and declination box, radians; the range wraps when `ra_min > ra_max` |

```python
from GenADCS.backends.python.environment import StarCatalogue
from GenADCS import Environment

environment = Environment(star_catalogue=StarCatalogue.bright_star(max_vmag=5.0))
```

`StarCatalogue` is not exported at the top of the `GenADCS` package; import it from `GenADCS.backends.python.environment`.

## API reference

```{eval-rst}
.. autoclass:: GenADCS.backends.python.environment.star_catalogue.star_catalogue.StarCatalogue
   :members: default, bright_star, from_ra_dec, visible_stars, count_visible_stars, stars_in_cone, stars_in_region
```

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Star Catalogue Kernels <../python_reference/environment/star_catalogue/kernels>
```

<!-- Python module pages: generated end -->
