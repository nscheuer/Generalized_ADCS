# Space-weather test fixtures

`SW-2024-03_2024-08.csv` holds the rows 2024-03-01 to 2024-08-05 of
CelesTrak's `SW-All.csv` (<https://celestrak.org/SpaceData/SW-All.csv>,
format: <https://celestrak.org/SpaceData/SpaceWx-format.php>), with the full
header so pymsis can read it. It covers the May 2024 geomagnetic storm
(daily Ap 271 on 2024-05-11) and the 400.7 sfu radio burst of 2024-07-30.
The `ISN` (sunspot number) column is blanked: SILSO publishes it under
CC BY-NC 4.0, and GenADCS does not use it.

Sources of the remaining columns:

- Kp, ap and Ap: GFZ German Research Centre for Geosciences, CC BY 4.0.
  J. Matzka et al., "The Geomagnetic Kp Index and Derived Indices of
  Geomagnetic Activity", Space Weather 19, e2020SW002641 (2021),
  doi:10.1029/2020SW002641; data doi:10.5880/Kp.0001.
- F10.7: National Research Council Canada and Natural Resources Canada
  (spaceweather.gc.ca). K. F. Tapping, "The 10.7 cm solar radio flux
  (F10.7)", Space Weather 11, 394-406 (2013), doi:10.1002/swe.20064.
- Compilation, 81-day averages and data-type flags: CelesTrak (T. S. Kelso).

Licence status: GFZ publishes Kp/ap/Ap under CC BY 4.0. No licence specific
to the F10.7 data was found: the spaceweather.gc.ca pages carry only the
Government of Canada terms (canada.ca/en/transparency/terms.html), which allow
non-commercial reproduction with attribution and require permission for
commercial redistribution. CelesTrak states no licence for its compiled file.
This 157-row factual extract is kept for tests only, with attribution; if it
must go, `SW-synthetic.csv` plus regenerated pymsis literals can replace it.

Made with:

```sh
(head -1 SW-All.csv; awk -F, 'NR>1 && $1>="2024-03-01" && $1<="2024-08-05"' SW-All.csv) \
  | awk -F, 'BEGIN{OFS=","} NR>1{$24=""} {print}' > SW-2024-03_2024-08.csv
```

`SW-synthetic.csv` is invented data in the same layout. It has a 450 sfu
burst, a 0 sfu value, a daily prediction (`PRD`), a row without Ap and a
monthly prediction (`PRM`), to test the parser's edge cases by hand.

The pymsis reference values in the tests come from
`tests/conformance/environment/atmosphere/generate_space_weather_literals.py`.
