"""Demonstrate single-import backend switching and benchmark all three backends.

Build once using ``from GenADCS import ...`` (default Python frontend), then
switch execution between ``"Python"``, ``"cpp"``, and ``"rust"`` by changing
only the ``backend=`` argument to ``simulate()``.

Run from the repository root:
    venv/bin/python -m GenADCS.examples.other.benchmarks.single_import_backend_switch
"""
import argparse
import gc
from statistics import median
from time import perf_counter

import numpy as np

from GenADCS import (
    ADCSSubsystem,
    CoupledDOP853Propagator,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    IGRF14,
    NRLMSISE00,
    OnboardInputs,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    Solver,
    State,
    AttitudeState,
    simulate,
)
from GenADCS.backends.python.dynamics import (
    ProjectedAreaDragForceModel,
    StaticGravityGradientModel,
    ZonalForceModel,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator.attitude_estimator import (
    AttitudeMEKF,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)


def build_scenario(steps: int, adaptive: bool = False):
    """Construct the entire simulation once using only top-level GenADCS imports."""
    geometry = SatelliteGeometry(mass=12.0, inertia=np.diag((0.13, 0.10, 0.05)), panels=[])
    gyro = Gyroscope(
        np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]),
        10.0, 1e-6 * np.eye(3), np.zeros(3),
    )
    mag = Magnetometer(
        np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]),
        1e-3, 1e-10 * np.eye(3), np.zeros(3),
    )
    mekf = AttitudeMEKF(
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.01, -0.015, 0.02]),
        1e-4 * np.eye(6),
        1e-6 * np.eye(3),
    )
    satellite = Satellite(
        geometry=geometry,
        adcs=ADCSSubsystem(N=1, sensors=[gyro, mag], estimator=mekf),
    )
    environment = Environment(
        planetary_body=Earth(),
        atmosphere=NRLMSISE00(),
        ephemeris=DE421(),
        magnetic_field=IGRF14(),
    )
    dynamics = DynamicsConfig(
        forces=[
            ZonalForceModel(geometry, environment, degrees=(2,)),
            ProjectedAreaDragForceModel(geometry),
        ],
        torques=[StaticGravityGradientModel(geometry)],
    )
    state = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=(0.01, -0.015, 0.02)),
        orbit=OrbitalState.from_cartesian(
            position=(6878137.0, 0.0, 0.0),
            velocity=(0.0, 7612.6, 0.0),
            julian_date=2461000.5,
        ),
    )
    dt = 0.25
    propagator = CoupledDOP853Propagator(dt=dt) if adaptive else CoupledRK4Propagator(dt=dt)
    solver = Solver(
        dynamics=dynamics,
        coupled=CoupledSolver(propagator, tf=steps * dt, progress=True),
    )
    fmt = ResultsFormat(
        satellite_position=True,
        satellite_velocity=True,
        estimated_attitude=True,
        estimated_rate=True,
    )
    return satellite, environment, dynamics, state, solver, fmt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--adaptive", action="store_true")
    parser.add_argument("--backends", nargs="+", default=["Python", "cpp", "rust"])
    args = parser.parse_args()

    # Give the MEKF a known orbit for its magnetic-field reference.
    inputs = OnboardInputs(orbit="ideal")
    # Warm up each backend once (compiles Numba kernels / warms caches)
    warmup_args = build_scenario(steps=16, adaptive=args.adaptive)
    for backend in args.backends:
        simulate(
            *warmup_args[:5],
            backend=backend,
            resultsformat=warmup_args[5],
            seed=42,
            onboard_inputs=inputs,
        )

    scenario = build_scenario(steps=args.steps, adaptive=args.adaptive)
    sat, env, dyn, state, solver, fmt = scenario

    results = {}
    print(f"Benchmarking {args.steps} steps (dt=0.25s, tf={args.steps * 0.25:.1f}s), "
          f"adaptive={args.adaptive}, repeats={args.repeats}:")
    for backend in args.backends:
        samples = []
        for _ in range(args.repeats):
            gc.collect()
            t0 = perf_counter()
            res = simulate(
                sat,
                env,
                dyn,
                state,
                solver,
                backend=backend,
                resultsformat=fmt,
                seed=42,
                onboard_inputs=inputs,
            )
            samples.append(perf_counter() - t0)
        results[backend] = res
        med = median(samples)
        print(f"  {backend:>6s}: median {med:.4f} s  (runs: {', '.join(f'{s:.4f}s' for s in samples)})")

    if "Python" in results:
        ref = results["Python"].satellites["sat_000"]
        for backend, res in results.items():
            if backend == "Python":
                continue
            cur = res.satellites["sat_000"]
            pos_err = float(np.max(np.abs(cur.fields["satellite_position"] - ref.fields["satellite_position"])))
            rate_err = float(np.max(np.abs(cur.fields["satellite_rate"] - ref.fields["satellite_rate"])))
            print(f"  parity ({backend} vs Python): max_pos_err={pos_err:.3e} m, max_rate_err={rate_err:.3e} rad/s")


if __name__ == "__main__":
    main()
