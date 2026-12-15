# Time-Scale Conversions (`helpers.math.time`)

Julian Date and astronomical time-scale conversions (`UTC`, `TAI`, `TT`, `UT1`, `TDB`) and proleptic Gregorian calendar utilities. The UTC–TAI table starts on 1972-01-01. From its last entry on 2017-01-01 onward, the conversion holds TAI − UTC at 37 seconds.

## Mathematical Model

The astronomical time scales are related by:

$$
\text{TAI} = \text{UTC} + \Delta\text{AT}(\text{JD}_{\text{UTC}}), \qquad \text{TT} = \text{TAI} + 32.184\text{ s}, \qquad \text{UT1} = \text{UTC} + \text{DUT1},
$$

and the periodic relativistic offset between Barycentric Dynamical Time ($\text{TDB}$) and Terrestrial Time ($\text{TT}$) is:

$$
\text{TDB} - \text{TT} \approx 0.001657\,\sin g + 0.000022\,\sin(2g)\text{ s}, \qquad g = 357.53^\circ + 0.9856003^\circ\,(\text{JD}_{\text{TT}} - 2451545.0).
$$

## API Reference

::::{tab-set}

:::{tab-item} Python
:sync: python

```{eval-rst}
.. automodule:: GenADCS.backends.python.helpers.math.time.conversions
   :members:
   :undoc-members: false
   :show-inheritance:
```

:::

:::{tab-item} C++
:sync: cpp

```{eval-rst}
.. cpp:namespace:: omni::time

.. cpp:function:: double calendar_to_jd(int year, int month, int day, int hour = 0, int minute = 0, double second = 0.0)

   Convert a proleptic Gregorian calendar date/time to Julian Date.

.. cpp:function:: std::tuple<int, int, int, int, int, double> jd_to_calendar(double jd)

   Convert a Julian Date to (year, month, day, hour, minute, second).

.. cpp:function:: double utc_jd_to_tai_jd(double utc_jd)

   Convert UTC Julian Date to TAI Julian Date.

.. cpp:function:: double tai_jd_to_utc_jd(double tai_jd)

   Convert TAI Julian Date to UTC Julian Date.

.. cpp:function:: double tai_jd_to_tt_jd(double tai_jd)

   Convert TAI Julian Date to TT Julian Date.

.. cpp:function:: double tt_jd_to_tai_jd(double tt_jd)

   Convert TT Julian Date to TAI Julian Date.

.. cpp:function:: double utc_jd_to_tt_jd(double utc_jd)

   Convert UTC Julian Date to TT Julian Date.

.. cpp:function:: double tt_jd_to_utc_jd(double tt_jd)

   Convert TT Julian Date to UTC Julian Date.

.. cpp:function:: double utc_jd_to_ut1_jd(double utc_jd, double dut1_seconds)

   Convert UTC Julian Date to UT1 Julian Date given DUT1 = UT1 - UTC (s).

.. cpp:function:: double ut1_jd_to_utc_jd(double ut1_jd, double dut1_seconds)

   Convert UT1 Julian Date to UTC Julian Date given DUT1 = UT1 - UTC (s).

.. cpp:function:: double tdb_jd_to_tt_jd(double tdb_jd)

   Convert TDB Julian Date to TT Julian Date.

.. cpp:function:: double tt_jd_to_tdb_jd(double tt_jd)

   Convert TT Julian Date to TDB Julian Date.

.. cpp:function:: int day_of_year(int year, int month, int day)

   Compute the 1-based day of year for a Gregorian calendar date.
```

:::

:::{tab-item} Rust
:sync: rust

```{eval-rst}
.. describe:: calendar_to_jd_native(year: i32, month: i32, day: i32, hour: i32, minute: i32, second: f64) -> f64

   Convert a proleptic Gregorian calendar date/time to Julian Date.

.. describe:: jd_to_calendar_native(jd: f64) -> (i32, i32, i32, i32, i32, f64)

   Convert a Julian Date to ``(year, month, day, hour, minute, second)``.

.. describe:: utc_jd_to_tai_jd_native(jd: f64) -> Result<f64, &'static str>

   Convert UTC Julian Date to TAI Julian Date.

.. describe:: tai_jd_to_utc_jd_native(jd: f64) -> Result<f64, &'static str>

   Convert TAI Julian Date to UTC Julian Date.

.. describe:: tai_jd_to_tt_jd_native(jd: f64) -> f64

   Convert TAI Julian Date to TT Julian Date.

.. describe:: tt_jd_to_tai_jd_native(jd: f64) -> f64

   Convert TT Julian Date to TAI Julian Date.
```

:::

::::

<!-- Python module pages: generated start -->

## Python modules

```{toctree}
:maxdepth: 1

Time Grid <../../python_reference/helpers/math/time/_time_grid>
Time Conversions <../../python_reference/helpers/math/time/conversions>
```

<!-- Python module pages: generated end -->
