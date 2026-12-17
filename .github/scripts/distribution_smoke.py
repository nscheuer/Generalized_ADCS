"""Test the installed wheel outside the source tree, with python -I."""

import sysconfig
from importlib import import_module, metadata
from pathlib import Path

import numpy as np

import GenADCS as g


def check_extensions(root):
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    for backend, expected in (("cpp", 17), ("rust", 21)):
        modules = sorted((root / "backends" / backend).rglob("*" + suffix))
        assert len(modules) == expected, (backend, modules)
        for path in modules:
            parts = path.relative_to(root.parent).parts
            module = import_module(
                ".".join((*parts[:-1], path.name.removesuffix(suffix)))
            )
            assert Path(module.__file__).resolve() == path
        print(backend, len(modules), "installed modules")


def check_model_data(root):
    jd = 2460800.5
    kernel = root / "kernels/environment/ephemeris/de421/de421.bsp"
    for backend in ("python", "cpp", "rust"):
        env = import_module(f"GenADCS.backends.{backend}.environment")
        ephemeris = import_module(f"{env.__name__}.ephemeris")
        de421 = env.DE421()
        path = de421._path if backend == "python" else de421.filepath
        assert Path(path).resolve() == kernel
        sun = de421.position(ephemeris.BODY_SUN, jd)
        field = env.WMM().field_inertial_tesla(np.array([7e6, 0.0, 0.0]), jd)
        assert 1.4e8 < np.linalg.norm(sun) < 1.6e8
        assert 1e-5 < np.linalg.norm(field) < 8e-5
        assert len(env.StarCatalogue.bright_star()) > 1000
        env.IGRF14()
        env.CHAOS8()


def check_simulation():
    # Two-body gravity remains on even with no additional force models.
    radius = 6878137.0
    frequency = np.sqrt(g.Earth().gravitational_parameter / radius**3)
    angle = 0.5 * frequency
    expected = radius * np.array([np.cos(angle), np.sin(angle), 0.0])
    for backend in ("Python", "C", "Rust"):
        result = g.simulate(
            g.Satellite(g.SatelliteGeometry(12.0, np.diag([0.11, 0.10, 0.08]))),
            g.Environment(),
            g.DynamicsConfig(forces=[], torques=[]),
            g.State(
                g.AttitudeState([1, 0, 0, 0], [0, 0, 0]),
                g.OrbitalState.from_cartesian(
                    [radius, 0, 0], [0, frequency * radius, 0], 2461192.5
                ),
            ),
            g.CoupledSolver(g.CoupledRK4Propagator(0.25), tf=0.5, progress=False),
            backend=backend,
            seed=42,
            resultsformat=g.ResultsFormat(
                N=1, satellite_rate=True, satellite_position=True
            ),
        )
        assert result.backend == backend
        sat = result.satellites["sat_000"]
        np.testing.assert_array_equal(sat.satellite_rate, np.zeros((3, 3)))
        np.testing.assert_allclose(
            sat.satellite_position[-1], expected, atol=1e-6, rtol=0
        )
        print(backend, sat.satellite_position[-1])


if __name__ == "__main__":
    installed = metadata.distribution("GenADCS")
    root = Path(installed.locate_file("GenADCS")).resolve()
    assert Path(g.__file__).resolve() == root / "__init__.py"
    print(installed.version, g.__file__)
    check_extensions(root)
    check_model_data(root)
    check_simulation()
