"""Regression checks for benchmark epochs and unavailable runners."""

import contextlib
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_all as runner


class ReferenceTests(unittest.TestCase):
    def test_gravity_guard_checks_physical_strength(self):
        s = runner.S
        model = SimpleNamespace(gravitational_parameter=s.MU, reference_radius=s.R_GEOMETRY,
                                zonal_coefficients=[s.J2 * (s.R_EARTH / s.R_GEOMETRY)**2, 0.0])
        s.check_gravity(model)
        for key, value in (("gravitational_parameter", 3.986004418e14),
                           ("zonal_coefficients", [s.J2, 0.0]),
                           ("zonal_coefficients", [model.zonal_coefficients[0], -2.5e-6])):
            with self.subTest(key=key, value=value), patch.object(model, key, value):
                with self.assertRaisesRegex(ValueError, "gravity"):
                    s.check_gravity(model)

    def test_gravity_and_initial_orbit(self):
        s = runner.S
        self.assertEqual(s.R0[0], 6_878_137.0)
        self.assertEqual(s.MU, 398600441500000.0)
        self.assertAlmostEqual(math.hypot(*s.V0), math.sqrt(s.MU / s.R0[0]), delta=1e-10)
        strength = 1.082626173852222e-3 * 6_378_136.3**2
        self.assertTrue(math.isclose(s.J2 * s.R_EARTH**2, strength, rel_tol=1e-14))

    def test_nanosecond_epoch_offset(self):
        t = 1.0
        later = t + 29e-9
        references = runner.S.reference_solutions([t, later])
        distance = math.dist(references[t]["r"], references[later]["r"])
        self.assertAlmostEqual(distance, math.hypot(*references[t]["v"]) * 29e-9, delta=1e-8)

    def test_attitude_and_orbit_keep_their_own_epochs(self):
        t, later = 1.0, 1.0 + 29e-9
        refs = runner.run_json([sys.executable, "reference_runner.py", str(t), str(later)], 30)
        orbit, attitude = refs[str(later)], refs[str(t)]
        attitude["estimated_error"]["rate_rad_s"] = 123.0
        run = {
            "steps": 4,
            "final": {"t": later, "t_attitude": t, "r": orbit["r"], "v": orbit["v"],
                      "w": attitude["w"], "dcm_bi": attitude["dcm_bi"]},
        }
        runner._compare_final_state(run, refs)
        self.assertEqual(run["reference_time_s"], later)
        self.assertEqual(run["attitude_reference_time_s"], t)
        self.assertEqual(run["errors"]["position_m"], 0.0)
        self.assertEqual(run["errors"]["rate_rad_s"], 0.0)
        self.assertEqual(run["reference_estimated_error"]["rate_rad_s"], 123.0)
        self.assertEqual(run["reference_estimated_error"]["position_m"],
                         orbit["estimated_error"]["position_m"])

    def test_console_spread_in_steps_per_second(self):
        self.assertEqual(runner.spread_text([0.1], 100), "")
        self.assertEqual(runner.spread_text([0.2, 0.1], 100), ", range 500-1,000, n=2")
        self.assertEqual(
            runner.spread_text([0.1, 0.2, 0.1, 0.2], 100), ", middle half 500-1,000, n=4"
        )

    def test_even_sample_count_uses_the_true_median(self):
        samples = [0.1, 0.1, 0.2, 0.2]
        result = {"samples_s": samples, "final": None}
        args = ["run_all.py", "--quick", "--only", "orekit", "--repeats", "4"]
        with (
            patch.object(sys, "argv", args),
            patch.object(runner, "py", return_value=Path(sys.executable)),
            patch.object(runner, "run_json", return_value=result),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit),
        ):
            runner.main()
        self.assertAlmostEqual(result["median_s"], 0.15)
        steps = runner.S.steps_for(result["fraction"])
        self.assertAlmostEqual(result["steps_per_s"], steps / 0.15)

    def test_no_completed_runner_preserves_prior_results(self):
        self.assertEqual(runner.S.reference_solutions(iter(())), {})
        with tempfile.TemporaryDirectory() as folder:
            previous = Path(folder) / "results.json"
            previous.write_text("prior")
            args = ["run_all.py", "--quick", "--only", "orekit", "--out", str(previous)]
            for available in (False, True):
                executable = Path(sys.executable) if available else Path(folder) / "missing"
                stderr = io.StringIO()
                with (self.subTest(available=available),
                      patch.object(sys, "argv", args),
                      patch.object(runner, "py", return_value=executable),
                      patch.object(runner, "run_json", side_effect=RuntimeError("runner failed")) as run,
                      contextlib.redirect_stdout(io.StringIO()),
                      contextlib.redirect_stderr(stderr),
                      self.assertRaisesRegex(SystemExit, "No benchmark")):
                    runner.main()
                self.assertEqual(previous.read_text(), "prior")
                self.assertEqual(run.call_count, 2 if available else 0)
                if available:
                    self.assertIn("runner failed", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
