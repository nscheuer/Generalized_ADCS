"""Regenerate the SGP4 reference numbers used by the GenADCS SGP4 tests.

Run by hand (not collected by pytest); it needs the test-only packages
``sgp4==2.27`` and ``skyfield==1.55``.  Nothing here imports GenADCS, so the
numbers are independent of the code under test.

1. Every SGP4-VER.TLE case is propagated with ``sgp4.api.Satrec`` (the
   Vallado et al. 2006 C++ code compiled into the sgp4 wheel, WGS-72,
   opsmode 'i') over the case's start/stop/step, and the result is checked
   against the published ``tcppver.out`` (printed to 1e-8 km and 1e-9 km/s).
2. For the selected cases it prints the TLE lines, ``tsince`` [min], the
   error code and the TEME position [km] and velocity [km/s].
3. It prints GCRS position [m] and velocity [m/s] from Skyfield 1.55
   ``EarthSatellite.at`` for three TLEs, as the reference for the TEME->GCRF
   conversion.

Output is Python literals; the same numbers are pasted into
``sgp4_reference.py`` and the native C++ and Rust tests.
"""

from importlib.resources import files

import numpy as np
from sgp4.api import Satrec
from skyfield.api import EarthSatellite, load

SELECTED = (5, 4632, 6251, 11801, 14128, 20413, 23599, 28057, 28350, 29141, 33334)


def cases():
    text = (files("sgp4") / "SGP4-VER.TLE").read_text().splitlines()
    for i, line1 in enumerate(text):
        if line1.startswith("1 "):
            line2 = text[i + 1]
            start, stop, step = (float(x) for x in line2[69:].split())
            yield line1[:69], line2[:69], start, stop, step


def times(start, stop, step):
    out = [0.0]
    t = start
    while t <= stop:
        if not (t == start == 0.0):
            out.append(t)
        t += step
    if t - stop < step - 1e-6:
        out.append(stop)
    return out


def tcppver():
    rows = {}
    sat = None
    for line in (files("sgp4") / "tcppver.out").read_text().splitlines():
        if "xx" in line:
            sat = int(line.split()[0])
            continue
        fields = [float(x) for x in line.split()[:7]]
        rows.setdefault(sat, {})[fields[0]] = fields[1:]
    return rows


def main():
    published = tcppver()
    selected = []
    for line1, line2, start, stop, step in cases():
        sat = Satrec.twoline2rv(line1, line2)
        out = []
        for t in times(start, stop, step):
            err, r, v = sat.sgp4_tsince(t)
            if err and err != 6:
                out.append((t, err, None, None))
                break
            row = published.get(sat.satnum, {}).get(t)
            if row is not None:
                assert np.allclose(r, row[:3], atol=1e-7, rtol=0), (sat.satnum, t)
                assert np.allclose(v, row[3:], atol=1e-8, rtol=0), (sat.satnum, t)
            out.append((t, err, r, v))
            if err:
                break
        if sat.satnum in SELECTED:
            pick = [out[0], out[len(out) // 2], out[-1]]
            selected.append((line1, line2, sorted(set(pick), key=lambda p: p[0])))
    print("TEME_CASES = (")
    for line1, line2, rows in selected:
        print(f"    ({line1!r},\n     {line2!r},\n     (")
        for t, err, r, v in rows:
            rr = "None" if r is None else "(" + ", ".join(f"{x:.9f}" for x in r) + ")"
            vv = "None" if v is None else "(" + ", ".join(f"{x:.12f}" for x in v) + ")"
            print(f"         ({t!r}, {err}, {rr}, {vv}),")
        print("     )),")
    print(")")

    ts = load.timescale(builtin=True)
    print("GCRF_CASES = (")
    for line1, line2, _, _, _ in cases():
        sat = Satrec.twoline2rv(line1, line2)
        if sat.satnum not in (5, 28057, 11801):
            continue
        earth_sat = EarthSatellite(line1, line2, ts=ts)
        for days in (0.0, 1.25):
            jd = sat.jdsatepoch + sat.jdsatepochF + days
            t = ts.utc(2000, 1, 1.5 + (jd - 2451545.0))
            g = earth_sat.at(t)
            r = np.asarray(g.position.m)
            v = np.asarray(g.velocity.m_per_s)
            print(f"    ({line1!r},\n     {line2!r},\n     {jd!r},")
            print("     (" + ", ".join(f"{x:.4f}" for x in r) + "),")
            print("     (" + ", ".join(f"{x:.7f}" for x in v) + ")),")
    print(")")


if __name__ == "__main__":
    main()
