"""Cross-backend differential check for the satellite presets.

A regression check only: agreement between backends is not the reference.
The independent checks live in the conformance and Python backend tests.
Fields that do not depend on random draws (truth state, disturbance torques
and clean sensor readings) must agree to round-off.
"""

import numpy as np
import pytest

import GenADCS
from GenADCS import satellite_factory

PRESETS = (
    "create_beavercube1_cubesat",
    "create_beavercube2_cubesat",
    "create_3_3_beavercube2_cubesat",
    "create_brite_austria",
    "create_estcube1_cubesat",
    "create_lightsail2",
    "create_moveii_cubesat",
    "create_rax1_cubesat",
    "create_rax2_cubesat",
)
SUN = np.array([-0.5215, -0.7829, -0.3394]) / np.linalg.norm([-0.5215, -0.7829, -0.3394])
RADIUS = 6_878_137.0

FIELDS = (
    "satellite_attitude",
    "satellite_rate",
    "gravity_gradient_torque",
    "aerodynamic_torque",
    "solar_radiation_torque",
    "magnetic_torque",
    "magnetometer_clean",
    "gyroscope_clean",
    "coarse_sun_sensor_pair_clean",
)


FORMAT = GenADCS.ResultsFormat(**{field: True for field in FIELDS})


def run_preset(name: str, backend: str) -> dict[str, np.ndarray]:
    factory = getattr(satellite_factory, name)
    preset = factory() if name in ("create_brite_austria", "create_lightsail2", "create_moveii_cubesat") else factory(rng=3)
    env = GenADCS.Environment(
        ephemeris=GenADCS.DE421(), magnetic_field=GenADCS.IGRF14(), atmosphere=GenADCS.NRLMSISE00()
    )
    speed = float(np.sqrt(env.planetary_body.gravitational_parameter / RADIUS))
    velocity = np.cross(SUN, [0.0, 0.0, 1.0])
    velocity *= speed / np.linalg.norm(velocity)
    wheels = len(preset.satellite.adcs.reaction_wheels)
    state = GenADCS.State(
        GenADCS.AttitudeState([0.9, 0.1, -0.3, 0.2] / np.linalg.norm([0.9, 0.1, -0.3, 0.2]), [0.01, -0.02, 0.015]),
        GenADCS.OrbitalState.from_cartesian(list(RADIUS * SUN), list(velocity), 2461000.5),
        internal=GenADCS.InternalState(wheel_momentum=np.zeros(wheels)) if wheels else GenADCS.InternalState(),
    )
    result = GenADCS.simulate(
        preset.satellite, env, preset.dynamics(), state,
        GenADCS.CoupledSolver(GenADCS.CoupledRK4Propagator(0.1), tf=2.0, progress=False),
        backend=backend, resultsformat=FORMAT, seed=5,
    )
    return {k: np.asarray(v, dtype=float) for k, v in result.satellites["sat_000"].fields.items()}


@pytest.mark.parametrize("name", PRESETS)
def test_presets_agree_across_backends(name: str) -> None:
    results = {backend: run_preset(name, backend) for backend in ("Python", "C", "Rust")}
    for backend in ("C", "Rust"):
        for field in FIELDS:
            np.testing.assert_allclose(
                results[backend][field],
                results["Python"][field],
                rtol=1e-9,
                atol=1e-12,
                err_msg=f"{field} differs on {backend}",
            )
