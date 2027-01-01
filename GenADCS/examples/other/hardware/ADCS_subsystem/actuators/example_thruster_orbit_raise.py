"""Circular orbit raising with a telecommand-controlled Thruster.

Demonstrates:
  - Defining a Numba-compiled ``Thruster`` actuator on ``ADCSSubsystem``.
  - Turning the thruster on and off via ``OBCStateMachine`` ``Telecommand``s.
  - Raising a circular LEO orbit using ``CoupledSolver`` (``CoupledRK4Propagator``).

Run from the repository root with:
    venv/bin/python GenADCS/examples/other/hardware/ADCS_subsystem/actuators/example_thruster_orbit_raise.py
"""

import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[6]))

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
    CoupledRK4Propagator,
    CoupledSolver,
    DE421,
    DynamicsConfig,
    Earth,
    Environment,
    OrbitalState,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    State,
    Thruster,
    simulate,
)
from GenADCS.backends.shared.plotting import (
    AltitudePlot,
    ForcePlot,
    OBCModePlot,
    VelocityPlot,
    plot,
)
from GenADCS.backends.python.hardware import (
    Mode,
    OBCStateMachine,
    OBCSubsystem,
    Telecommand,
    Transition,
)


BACKEND = "Python"  # "Python", "C", or "Rust"


def main(backend: str = BACKEND, show: bool = True):
    earth = Earth()
    mu = earth.gravitational_parameter
    r0 = 6_878_137.0  # 500 km circular LEO
    v0 = math.sqrt(mu / r0)

    # The orientation quaternion maps GCRF vectors into body axes (body <- GCRF).
    # A -90 deg turn about Z puts the initial velocity (+Y GCRF) on body +X, the
    # thrust axis, so the burn is prograde.
    q_prograde = np.array(
        [math.cos(math.pi / 4.0), 0.0, 0.0, -math.sin(math.pi / 4.0)], dtype=float
    )

    thruster = Thruster(
        position=(0.0, 0.0, 0.0),
        orientation=(1.0, 0.0, 0.0),
        thrust=0.5,
        isp=220.0,
        misalignment=(0.0, 0.0, 0.0),
        noise=0.0,
        bias=0.0,
        enabled=False,
        name="main_thruster",
    )

    obc_sm = OBCStateMachine(
        modes=[
            Mode("COAST", bindings={"actuators": {"main_thruster": False}}),
            Mode("BURN", bindings={"actuators": {"main_thruster": True}}),
        ],
        initial="COAST",
        transitions=[
            Transition(
                source="COAST",
                target="BURN",
                trigger=Telecommand("THRUSTER_ON", actuators={"main_thruster": True}),
            ),
            Transition(
                source="BURN",
                target="COAST",
                trigger=Telecommand("THRUSTER_OFF", actuators={"main_thruster": False}),
            ),
        ],
        timeline=[
            (120.0, "THRUSTER_ON"),
            (420.0, "THRUSTER_OFF"),
        ],
    )

    satellite = Satellite(
        geometry=SatelliteGeometry(
            mass=12.0,
            inertia=np.diag((0.13, 0.10, 0.05)),
            panels=[],
        ),
        adcs=ADCSSubsystem(thrusters=[thruster]),
        obc=OBCSubsystem(state_machine=obc_sm, N=1),
    )

    environment = Environment(planetary_body=earth, ephemeris=DE421())
    dynamics = DynamicsConfig(forces=[], torques=[])
    state = State(
        attitude=AttitudeState(orientation=q_prograde, rates=(0.0, 0.0, 0.0)),
        orbit=OrbitalState.from_cartesian(
            position=(r0, 0.0, 0.0),
            velocity=(0.0, v0, 0.0),
            julian_date=2_461_000.5,
        ),
    )

    solver = CoupledSolver(
        CoupledRK4Propagator(dt=1.0),
        tf=600.0,
        progress=True,
    )

    result = simulate(
        satellite,
        environment,
        dynamics,
        state,
        solver,
        backend=backend,
        resultsformat=ResultsFormat(
            N=1,
            satellite_position=True,
            satellite_velocity=True,
            satellite_attitude=True,
            total_force=True,
            obc_mode=True,
        ),
    )

    sat = result.satellites["sat_000"]
    pos = np.asarray(sat.satellite_position)
    vel = np.asarray(sat.satellite_velocity)
    r_mag = np.linalg.norm(pos, axis=1)
    v_mag = np.linalg.norm(vel, axis=1)
    sma = 1.0 / (2.0 / r_mag - (v_mag ** 2) / mu)

    print(f"[{backend}] Initial SMA: {sma[0] / 1000.0:.3f} km | Final SMA: {sma[-1] / 1000.0:.3f} km")
    print(f"[{backend}] Delta SMA:   +{(sma[-1] - sma[0]):.1f} m")
    assert sma[-1] > sma[0] + 1000.0, "Expected significant orbit raise during thruster burn"

    if show:
        from GenADCS.backends.shared.viewer import viewer

        viewer(result, ephem=environment.ephemeris)

    plot(
        result,
        OBCModePlot(),
        ForcePlot(),
        AltitudePlot(),
        VelocityPlot(),
        layout=(2, 2),
        title=f"Thruster Orbit Raise via Telecommand ({backend})",
        figure_kwargs={"figsize": (14, 9)},
        show=show,
    )
    return result
    import matplotlib.pyplot as plt
    if show:
        plt.show()


if __name__ == "__main__":
    main()
