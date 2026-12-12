"""Print the erfc value table of test_censored_measurement.rs (not run by the tests).

    pip install mpmath   # test-time only; GenADCS does not depend on it
    python generate_erfc_table.py

erfc(x) is evaluated with mpmath at 50 digits and rounded to the nearest double
(subnormals included, see to_double). The points cover the three ranges of Cody's
approximation on both signs, its break points, the subnormal range above
x = 26.543 and the point beyond which erfc rounds to 0 (x = 27.226). The
points marked "worst" had the largest error of the Rust erfc in each range
on a 360 000-point scan against the same reference.
"""

import math

import mpmath as mp

mp.mp.dps = 50


def to_double(r: mp.mpf) -> float:
    """Nearest double. ``float()`` of an mpf rounds twice in the subnormal range."""
    if r != 0 and abs(r) < mp.mpf(2) ** -1022:
        return math.ldexp(int(mp.nint(r * mp.mpf(2) ** 1074)), -1074)
    return float(r)


POINTS = [
    0.0, 1e-300, 1e-20, 1.1e-16, 1e-10, 0.1, 0.25,
    0.4284609375,  # worst |x| <= 0.46875
    0.46875, 0.47, 0.5, 1.0, 1.7, 2.0, 3.0,
    3.70692095047071,  # worst 0.46875 < x <= 4
    3.999, 4.0, 4.001, 5.0, 6.0, 10.0,
    16.749654240297513,  # worst 4 < x < 26.543
    20.0, 26.0, 26.5, 26.543,
    26.543080529253025,  # worst subnormal (3 units of 2^-1074)
    26.6, 26.7, 26.8, 27.0, 27.1, 27.2, 27.22, 27.226, 27.2260171, 27.23, 27.3, 30.0, 1e3,
    -1e-10, -0.1, -0.3,
    -0.5128534995048941,  # worst -4 <= x < -0.46875
    -1.0, -2.0, -3.999, -4.001,
    -5.25410609342558,  # worst x < -4
    -10.0, -26.6, -27.3,
]


def main() -> None:
    print(f"// erfc(x) from mpmath {mp.__version__} at {mp.mp.dps} digits, rounded to the nearest")
    print("// double: generate_erfc_table.py next to this file.")
    print(f"const ERFC_MPMATH: [(f64, f64); {len(POINTS)}] = [")
    for x in POINTS:
        value = to_double(mp.erfc(mp.mpf(x)))
        print(f"    ({x!r}, {value!r}),")
    print("];")


if __name__ == "__main__":
    main()
