"""Space-weather record and NRLMSISE-00 density with recorded indices.

Expected indices are read by hand from the CelesTrak rows in
``tests/fixtures/space_weather``. Densities are pymsis 0.13 values (the
NRLMSISE-00 Fortran, ``version=0``) printed by
``tests/conformance/environment/atmosphere/generate_space_weather_literals.py``.
"""

import importlib
import io
import sys
import urllib.request
import warnings
from copy import copy
from pathlib import Path

import numpy as np
import pytest

from GenADCS.backends.python.environment.atmosphere import NRLMSISE00, SpaceWeather
from GenADCS.backends.python.environment.atmosphere.NRMLSISE00.nrlmsise00 import (
    nrlmsise00_density,
    nrlmsise00_density_geodetic,
)
from GenADCS.backends.python.helpers.math.time import calendar_to_jd
from GenADCS.backends.shared import space_weather as shared

ASSET_MANAGER = importlib.import_module("GenADCS.backends.shared.viewer.asset_manager")
FIXTURES = Path(__file__).resolve().parents[4] / "fixtures" / "space_weather"
CELESTRAK = FIXTURES / "SW-2024-03_2024-08.csv"
SYNTHETIC = FIXTURES / "SW-synthetic.csv"

# UTC JD, day of year, seconds, lat, lon, F10.7, F10.7A, Ap and pymsis
# density [kg/m^3] at 300, 400 and 550 km.
PYMSIS = (
    (2460373.5, 64, 0.0, 10.0, -60.0, 145.5, 156.7, 9.0, (2.6784000364821203e-11, 4.381049776430723e-12, 4.179348111078146e-13)),
    (2460441.0, 131, 43200.0, 45.0, 7.0, 233.2, 176.2, 105.0, (6.214549708172257e-11, 1.381878812767301e-11, 2.1353006168789435e-12)),
    (2460441.5, 132, 0.0, -30.0, 150.0, 223.4, 177.1, 271.0, (6.324731710583009e-11, 1.4198618843164201e-11, 2.1148165683937403e-12)),
    (2460442.2708333335, 132, 66600.0, 60.0, -100.0, 223.4, 177.1, 271.0, (7.892747566629055e-11, 1.8131728757309062e-11, 2.9744078294119403e-12)),
    (2460442.75, 133, 21600.0, 0.0, 0.0, 213.7, 178.0, 53.0, (4.138067319359173e-11, 6.797019544424465e-12, 6.269882616566358e-13)),
    (2460522.625, 213, 10800.0, -51.6, 20.0, 221.6, 221.7, 15.0, (3.017830429996593e-11, 4.550046537460384e-12, 3.8190999841758444e-13)),
    (2460528.4583333335, 218, 82800.0, 51.6, 200.0, 240.8, 221.6, 8.0, (4.844879358811838e-11, 1.0458616611641602e-11, 1.552341805446944e-12)),
)
UTC = {  # The epochs above as UTC timestamps, for the live pymsis check.
    2460373.5: "2024-03-04T00:00",
    2460441.0: "2024-05-10T12:00",
    2460441.5: "2024-05-11T00:00",
    2460442.2708333335: "2024-05-11T18:30",
    2460442.75: "2024-05-12T06:00",
    2460522.625: "2024-07-31T03:00",
    2460528.4583333335: "2024-08-05T23:00",
}


def test_julian_dates_in_the_reference_table_are_the_utc_epochs() -> None:
    for jd, stamp in UTC.items():
        date, time = stamp.split("T")
        y, m, d = (int(v) for v in date.split("-"))
        hh, mm = (int(v) for v in time.split(":"))
        assert calendar_to_jd(y, m, d, hh, mm) == pytest.approx(jd, abs=1e-9)


def test_celestrak_fixture_starts_on_its_second_day() -> None:
    record = SpaceWeather.from_csv(CELESTRAK)
    assert record.start_jd == calendar_to_jd(2024, 3, 2) == 2460371.5
    assert record.end_jd == calendar_to_jd(2024, 8, 6) == 2460528.5
    assert record.f107.size == record.f107a.size == record.ap.size == 157


def test_hand_read_rows_follow_pymsis_conventions() -> None:
    record = SpaceWeather.from_csv(CELESTRAK)
    # 2024-05-11: F10.7_OBS of 05-10 = 223.4, CENTER81 = 177.1, AP_AVG = 271.
    assert record.indices(2460441.5) == (223.4, 177.1, 271.0)
    # One second earlier is still 2024-05-10.
    assert record.indices(2460441.5 - 1.0 / 86400.0) == (233.2, 176.2, 105.0)
    # 2024-07-30 observed 400.7 sfu (a burst); 07-31 uses that day's CENTER81.
    assert record.indices(2460522.625)[0] == 221.6
    for row in PYMSIS:
        assert record.indices(row[0]) == row[5:8]
    assert record.covers(2460371.5) and not record.covers(2460528.5)
    with pytest.raises(ValueError, match="outside"):
        record.indices(2460371.4)


def test_synthetic_file_skips_monthly_rows_and_ends_at_missing_ap() -> None:
    record = SpaceWeather.from_csv(SYNTHETIC)
    assert record.start_jd == calendar_to_jd(2030, 1, 2)
    assert record.end_jd == calendar_to_jd(2030, 1, 5)
    # The 450 sfu burst and the 0 sfu value take their own day's CENTER81.
    np.testing.assert_array_equal(record.f107, (100.0, 120.0, 130.0))
    np.testing.assert_array_equal(record.f107a, (120.0, 130.0, 115.0))
    np.testing.assert_array_equal(record.ap, (7.0, 9.0, 11.0))
    # Flags follow the previous day: 01-01 observed, 01-02 burst, 01-03 0 sfu
    # (the 01-04 PRD flag would belong to 01-05, which is not recorded).
    np.testing.assert_array_equal(record.estimated, (False, True, True))


def test_estimated_flags_follow_the_previous_day(tmp_path: Path) -> None:
    record = SpaceWeather.from_csv(CELESTRAK)
    # Only 07-31 uses a non-observed F10.7 (07-30's burst, replaced by the mean).
    assert record.estimated.dtype == bool and record.estimated.shape == (157,)
    assert np.flatnonzero(record.estimated).tolist() == [int(2460522.5 - 2460371.5)]
    interpolated = tmp_path / "int.csv"
    interpolated.write_text(
        "DATE,AP_AVG,F10.7_OBS,F10.7_DATA_TYPE,F10.7_OBS_CENTER81\n"
        "2030-01-01,5,100.0,OBS,110.0\n2030-01-02,6,101.0,INT,111.0\n"
        "2030-01-03,7,102.0,OBS,112.0\n"
    )
    flagged = SpaceWeather.from_csv(interpolated)
    np.testing.assert_array_equal(flagged.f107, (100.0, 101.0))
    np.testing.assert_array_equal(flagged.estimated, (False, True))
    plain = SpaceWeather.from_arrays(2462503.5, [1.0, 2.0], [1.0, 2.0], [1.0, 2.0])
    np.testing.assert_array_equal(plain.estimated, (False, False))
    with pytest.raises(ValueError, match="estimated"):
        SpaceWeather.from_arrays(2462503.5, [1.0], [1.0], [1.0], estimated=[True, False])


def _space_weather_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    return [str(w.message) for w in caught if str(w.message).startswith("NRLMSISE00:")]


def test_density_warns_outside_the_record_and_on_estimated_days() -> None:
    position = np.array((6_778_137.0, 0.0, 0.0))
    model = NRLMSISE00(space_weather=SpaceWeather.from_csv(CELESTRAK))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.density(position, 2460441.5)  # 2024-05-11: observed, inside
        assert _space_weather_warnings(caught) == []
        assert model.density(position, 2460600.0) == nrlmsise00_density(position, 2460600.0)
        assert len(_space_weather_warnings(caught)) == 1
        assert "space-weather record covers" in _space_weather_warnings(caught)[0]
        model.density(position, 2460522.625)  # 2024-07-31: burst-replaced F10.7
        assert "interpolated or predicted" in _space_weather_warnings(caught)[1]
        # Pinning every index, per call or on the model, silences both.
        model.density(position, 2460600.0, f107=150.0, f107a=150.0, ap=4.0)
        NRLMSISE00(space_weather=model.space_weather, f107=1.0, f107a=1.0, ap=1.0).density(position, 2460600.0)
        NRLMSISE00().density(position, 2460600.0)
        assert len(_space_weather_warnings(caught)) == 2


def test_trimmed_columns_and_bad_files(tmp_path: Path) -> None:
    trimmed = tmp_path / "trimmed.csv"
    trimmed.write_text(
        "F10.7_OBS_CENTER81,DATE,F10.7_OBS,AP_AVG,F10.7_DATA_TYPE\n"
        "110,2030-01-01,100,5,OBS\n120,2030-01-02,101,7,OBS\n"
    )
    record = SpaceWeather.from_csv(trimmed)
    assert record.indices(record.start_jd) == (100.0, 120.0, 7.0)
    gap = tmp_path / "gap.csv"
    gap.write_text(trimmed.read_text() + "130,2030-01-04,102,9,OBS\n")
    with pytest.raises(ValueError, match="consecutive"):
        SpaceWeather.from_csv(gap)
    missing = tmp_path / "missing.csv"
    missing.write_text("DATE,AP_AVG\n2030-01-01,5\n")
    with pytest.raises(ValueError, match="missing columns"):
        SpaceWeather.from_csv(missing)
    with pytest.raises(ValueError):
        SpaceWeather(2462503.0, [1.0], [1.0], [1.0])
    with pytest.raises(ValueError):
        SpaceWeather(2462503.5, [1.0], [1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        SpaceWeather(2462503.5, [np.nan], [1.0], [1.0])


def test_pinned_then_recorded_then_fallback() -> None:
    record = SpaceWeather.from_csv(SYNTHETIC)
    assert NRLMSISE00().indices(2462504.0) == (150.0, 150.0, 4.0)
    model = NRLMSISE00(space_weather=record, ap=20.0)
    assert (model.f107, model.f107a, model.ap) == (None, None, 20.0)
    assert model.space_weather is record
    assert model.indices(2462505.0) == (120.0, 130.0, 20.0)
    assert model.indices(2462503.4) == (150.0, 150.0, 20.0)
    assert model.indices(2462506.5) == (150.0, 150.0, 20.0)
    assert (NRLMSISE00.FALLBACK_F107, NRLMSISE00.FALLBACK_F107A, NRLMSISE00.FALLBACK_AP) == (150.0, 150.0, 4.0)
    with pytest.raises(ValueError):
        NRLMSISE00(f107=np.nan)
    with pytest.raises(TypeError):
        NRLMSISE00(space_weather="SW-All.csv")  # type: ignore[arg-type]


def test_density_with_recorded_indices_matches_pymsis() -> None:
    record = SpaceWeather.from_csv(CELESTRAK)
    # The C-derived port differs from pymsis's Fortran by about 2e-6.
    for jd, doy, seconds, lat, lon, _, _, _, expected in PYMSIS:
        f107, f107a, ap = record.indices(jd)
        for altitude, reference in zip((300.0, 400.0, 550.0), expected):
            value = nrlmsise00_density_geodetic(doy, seconds, altitude, lat, lon, f107, f107a, ap, True)
            assert abs(value / reference - 1.0) < 1e-5, (jd, altitude, value, reference)


def test_model_density_uses_its_indices_and_default_is_unchanged() -> None:
    position = np.array((6_778_137.0, 0.0, 0.0))
    jd = 2460441.5
    fixed = nrlmsise00_density(position, jd)
    assert NRLMSISE00().density(position, jd) == fixed
    model = NRLMSISE00(space_weather=SpaceWeather.from_csv(CELESTRAK))
    storm = model.density(position, jd)
    assert storm == nrlmsise00_density(position, jd, 223.4, 177.1, 271.0)
    assert storm > fixed
    assert model.density(position, jd, f107=150.0, f107a=150.0, ap=4.0) == fixed


def test_live_pymsis_agrees_when_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    pymsis = pytest.importorskip("pymsis", minversion="0.13")
    from pymsis import utils

    record = SpaceWeather.from_csv(CELESTRAK)
    # pymsis 0.13 resets to a local SW-All.csv that a fresh install lacks.
    # Isolate its selection and cache so pytest restores both after this test.
    monkeypatch.setattr(utils, "_SPACE_WEATHER", copy(utils._SPACE_WEATHER))
    utils.use_space_weather_file(CELESTRAK)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for jd, doy, seconds, lat, lon, *_ in PYMSIS:
            date = np.datetime64(UTC[jd])
            f107, f107a, ap = utils.get_f107_ap(date)
            assert record.indices(jd) == (float(f107[0]), float(f107a[0]), float(ap[0, 0]))
            expected = float(np.asarray(pymsis.calculate(date, lon, lat, 400.0, version=0)).reshape(-1)[0])
            value = nrlmsise00_density_geodetic(doy, seconds, 400.0, lat, lon, *record.indices(jd), True)
            assert value == pytest.approx(expected, rel=1e-5, abs=0.0)


class _Response(io.BytesIO):
    headers: dict[str, str] = {}

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_download_uses_cache_and_asks_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENADCS_VIEWER_DIR", str(tmp_path / "genADCS" / "viewer"))
    target = tmp_path / "genADCS" / "space_weather" / "SW-All.csv"
    assert shared.space_weather_cache_dir() == target.parent
    requests: list[str] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0.0) -> _Response:
        requests.append(request.full_url)
        assert request.has_header("User-agent")
        return _Response(SYNTHETIC.read_bytes())

    monkeypatch.setattr(ASSET_MANAGER, "urlopen", fake_urlopen)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(FileNotFoundError):
        SpaceWeather.download()
    assert requests == [] and not target.exists()

    record = SpaceWeather.download(allow_download=True)
    assert requests == [shared.SPACE_WEATHER_URL]
    assert target.read_bytes() == SYNTHETIC.read_bytes()
    assert not target.with_name("SW-All.csv.part").exists()
    np.testing.assert_array_equal(record.ap, (7.0, 9.0, 11.0))

    SpaceWeather.download()  # Cached: no second request and no prompt.
    assert len(requests) == 1
    explicit = SpaceWeather.download(SYNTHETIC)
    assert explicit.start_jd == record.start_jd and len(requests) == 1


def test_download_refresh_replaces_the_cached_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENADCS_VIEWER_DIR", str(tmp_path / "genADCS" / "viewer"))
    target = tmp_path / "genADCS" / "space_weather" / "SW-All.csv"
    target.parent.mkdir(parents=True)
    target.write_bytes(CELESTRAK.read_bytes())
    requests: list[str] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0.0) -> _Response:
        requests.append(request.full_url)
        return _Response(SYNTHETIC.read_bytes())

    monkeypatch.setattr(ASSET_MANAGER, "urlopen", fake_urlopen)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert SpaceWeather.download().start_jd == 2460371.5 and requests == []
    with pytest.raises(FileNotFoundError):  # A refresh still needs consent.
        SpaceWeather.download(refresh=True)
    assert target.read_bytes() == CELESTRAK.read_bytes()
    record = SpaceWeather.download(allow_download=True, refresh=True)
    assert requests == [shared.SPACE_WEATHER_URL]
    assert record.start_jd == 2462503.5
    assert target.read_bytes() == SYNTHETIC.read_bytes()
    assert sorted(p.name for p in target.parent.iterdir()) == ["SW-All.csv"]


def test_download_prompt_can_be_declined(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENADCS_VIEWER_DIR", str(tmp_path / "viewer"))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    monkeypatch.setattr(
        ASSET_MANAGER,
        "urlopen",
        lambda *a, **k: pytest.fail("declined download must not connect"),
    )
    with pytest.raises(FileNotFoundError, match="declined"):
        SpaceWeather.download()
