from collections.abc import Callable
from typing import Any

import numpy as np
import pytest


def test_rotation_and_covariance_outputs_agree(frame_backends: Any) -> None:
    q = np.array([0.5, 0.5, 0.5, 0.5])
    vector = np.array([1.25, -3.0, 0.75])
    covariance = np.array([[4.0, 1.0, 0.0], [1.0, 2.0, 0.5], [0.0, 0.5, 3.0]])
    outputs: dict[str, tuple[Any, Any, Any]] = {}
    for name, module in frame_backends.items():
        dcm = module.inertial_to_body_matrix(q)
        outputs[name] = (
            dcm,
            module.inertial_to_body(vector, q),
            module.transform_covariance(covariance, dcm),
        )
    reference = outputs["python"]
    for result in outputs.values():
        for actual, expected in zip(result, reference):
            np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-14)


@pytest.mark.parametrize("jd", [2459123.25, 2461042.5])
def test_frame_conversion_named_helpers_agree(frame_backends: Any, jd: float) -> None:
    context = {"jd_ut1": jd, "jd_tt": jd + 0.0008, "xp": 1.2e-6, "yp": -2.3e-6}
    names = (
        "gcrf_to_ecef_matrix",
        "ecef_to_gcrf_matrix",
        "gcrf_to_teme_matrix",
        "teme_to_gcrf_matrix",
        "teme_to_ecef_matrix",
        "ecef_to_teme_matrix",
    )
    values: dict[str, Callable[[Any], Any]] = {
        "gcrf_to_ecef_matrix": lambda m: m.gcrf_to_ecef_matrix(
            context["jd_ut1"], context["jd_tt"], context["xp"], context["yp"]
        ),
        "ecef_to_gcrf_matrix": lambda m: m.ecef_to_gcrf_matrix(
            context["jd_ut1"], context["jd_tt"], context["xp"], context["yp"]
        ),
        "gcrf_to_teme_matrix": lambda m: m.gcrf_to_teme_matrix(context["jd_tt"]),
        "teme_to_gcrf_matrix": lambda m: m.teme_to_gcrf_matrix(context["jd_tt"]),
        "teme_to_ecef_matrix": lambda m: m.teme_to_ecef_matrix(
            context["jd_ut1"], context["xp"], context["yp"]
        ),
        "ecef_to_teme_matrix": lambda m: m.ecef_to_teme_matrix(
            context["jd_ut1"], context["xp"], context["yp"]
        ),
    }
    for name in names:
        results: list[Any] = [values[name](module) for module in frame_backends.values()]
        for result in results[1:]:
            np.testing.assert_allclose(result, results[0], rtol=2e-13, atol=2e-14)


def test_lvlh_geodetic_and_vector_conversion_agree(frame_backends: Any) -> None:
    p, v = np.array([7e6, -2e6, 3e6]), np.array([1e3, 6.8e3, -2e3])
    vector = np.array([-3.0, 5.0, 8.0])
    results: list[tuple[Any, Any, Any]] = []
    for module in frame_backends.values():
        lvlh = module.gcrf_to_lvlh_matrix(p, v)
        geo = module.ecef_to_geodetic(np.array([-4510000.0, 3500000.0, 3700000.0]))
        rotated = module.convert_vector(
            vector, "GCRF", "LVLH", position_gcrf=p, velocity_gcrf=v
        )
        results.append((lvlh, geo, rotated))
    for result in results[1:]:
        for actual, expected in zip(result, results[0]):
            np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-12)


def test_gcrf_to_ecef_precession_nutation_orientation_agrees(
    frame_backends: Any,
) -> None:
    # 2026-01-01T00:00:00 TT: verify all backends agree AND have the right
    # active-matrix precession/nutation sign (not mirrored).
    jd_2026 = 2461041.5
    results = []
    for module in frame_backends.values():
        t2g = np.asarray(module.teme_to_gcrf_matrix(jd_2026))
        g2e = np.asarray(module.gcrf_to_ecef_matrix(jd_2026, jd_2026, 0.0, 0.0))
        pole_in_gcrf = t2g @ np.array([0.0, 0.0, 1.0])
        equinox_in_gcrf = t2g @ np.array([1.0, 0.0, 0.0])
        assert 0.002 < pole_in_gcrf[0] < 0.004
        assert -0.007 < equinox_in_gcrf[1] < -0.004
        assert -0.004 < equinox_in_gcrf[2] < -0.002
        results.append((t2g, g2e))
    for t2g, g2e in results[1:]:
        np.testing.assert_allclose(t2g, results[0][0], rtol=2e-13, atol=2e-14)
        np.testing.assert_allclose(g2e, results[0][1], rtol=2e-13, atol=2e-14)
