"""HeliosGrid: 12-satellite, 3-cluster Orbital Data Center (ODC) constellation.

Demonstrates 3 distinct orbital data-center clusters (4 satellites per cluster)
operating simultaneously across 3 different orbits, each with its own ADCS,
sensors/actuators, and autonomous OBC state machine:

  1. Cluster 1 — Dawn-Dusk Sun-Synchronous Compute Ring (sat_000..sat_003)
     620 km, 97.9 deg SSO. Maximizes solar power in `COMPUTE_SUN` (`SunGoal`)
     when `~InEclipse() & RateBelow(0.02)`, dumps wheel momentum / detumbles
     with magnetorquers in `THERMAL_DESAT` on `InEclipse() | WheelAbove(0.15)`,
     and downlinks to Svalbard (`InFOV`) when in view.

  2. Cluster 2 — Equatorial Low-Latency Edge Cluster (sat_004..sat_007)
     500 km, 12 deg inclination. Holds `NADIR_EDGE` (`NadirGoal`), slews to
     equatorial ground hubs (Singapore / Kourou) on `InFOV & ~InEclipse()`, and
     executes an autonomous prograde thruster station-keeping burn (`ORBIT_BURN`,
     `VelocityGoal` + `Thruster`) scheduled via OBC telecommands.

  3. Cluster 3 — Polar Archive & Relay Cluster (sat_008..sat_011)
     740 km, 82 deg polar orbit. Runs an onboard `AttitudeMEKF` (Gyroscope +
     Magnetometer), waits for `ACEBelow(0.15) & CovarianceBelow(0.05)` in
     `CALIBRATE`, then operates `NADIR_RELAY` / `POLAR_DOWNLINK` (Svalbard &
     McMurdo) and drops to `ECLIPSE_SLEEP` in Earth shadow.

All 12 satellites propagate synchronously under J2, NRLMSISE-00 drag, SRP, and
gravity-gradient / aerodynamic / SRP torques, and render in Godot with
distinct per-satellite orbit tracks and ground tracks.

Run from the repository root:
    venv/bin/python GenADCS/examples/other/constellation/large_constellation.py
"""

import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from GenADCS import (
    ADCSSubsystem,
    AttitudeState,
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
    ReactionWheel,
    ResultsFormat,
    Satellite,
    SatelliteGeometry,
    SatellitePanel,
    Solver,
    State,
    Thruster,
    WheelMomentumState,
    simulate_constellation,
)
from GenADCS.backends.python.dynamics import (
    ProjectedAreaDragForceModel,
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPForceModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    ZonalForceModel,
)
from GenADCS.backends.python.hardware import (
    FDIR,
    ACEBelow,
    ADCSMode,
    ADCSStateMachine,
    After,
    AngularRateMonitor,
    AttitudeController,
    BDot,
    CovarianceBelow,
    InEclipse,
    InFOV,
    L2Allocator,
    Magnetorquer,
    Mode,
    MRPFeedbackLinearized,
    OBCStateMachine,
    OBCSubsystem,
    Passthrough,
    RateBelow,
    Telecommand,
    Transition,
    WheelAbove,
    WheelBelow,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.estimator import AttitudeMEKF
from GenADCS.backends.python.hardware.ADCS_subsystem.goals import (
    CoordinateGoal,
    NadirGoal,
    NoGoal,
    SunGoal,
    VelocityGoal,
)
from GenADCS.backends.python.hardware.ADCS_subsystem.sensors import (
    Gyroscope,
    Magnetometer,
)
from GenADCS.backends.shared.viewer import viewer

BACKEND = "Rust"  # "Python", "C", or "Rust"
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])


def _make_geometry() -> SatelliteGeometry:
    return SatelliteGeometry(
        mass=16.0,
        inertia=np.diag((0.30, 0.26, 0.18)),
        panels=[
            SatellitePanel(position=(0.25, 0.0, 0.0), orientation=(0.0, math.pi / 2, 0.0), dimensions=(0.45, 0.65), cd=2.2),
            SatellitePanel(position=(-0.25, 0.0, 0.0), orientation=(0.0, -math.pi / 2, 0.0), dimensions=(0.45, 0.65), cd=2.2),
            SatellitePanel(position=(0.0, 0.22, 0.0), orientation=(-math.pi / 2, 0.0, 0.0), dimensions=(0.55, 0.65), cd=2.2),
            SatellitePanel(position=(0.0, -0.22, 0.0), orientation=(math.pi / 2, 0.0, 0.0), dimensions=(0.55, 0.65), cd=2.2),
            SatellitePanel(position=(0.0, 0.0, 0.32), orientation=(0.0, 0.0, 0.0), dimensions=(0.55, 0.45), cd=2.2),
            SatellitePanel(position=(0.0, 0.0, -0.32), orientation=(math.pi, 0.0, 0.0), dimensions=(0.55, 0.45), cd=2.2),
        ],
    )


def _make_wheels() -> list[ReactionWheel]:
    return [
        ReactionWheel((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1e-3, 0.01, 1.0, name="rw_x"),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1e-3, 0.01, 1.0, name="rw_y"),
        ReactionWheel((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1e-3, 0.01, 1.0, name="rw_z"),
    ]


def _make_mtqs() -> list[Magnetorquer]:
    return [
        Magnetorquer((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.6, name="mtq_x"),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.6, name="mtq_y"),
        Magnetorquer((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.6, name="mtq_z"),
    ]


def _make_controller(kp: float = 0.04, kd: float = 0.20) -> AttitudeController:
    return AttitudeController(
        feedback=MRPFeedbackLinearized(kp=kp, kd=kd),
        feedforward=Passthrough(),
        allocator=L2Allocator(),
    )


def _build_sso_compute_sat(geometry: SatelliteGeometry) -> Satellite:
    """Cluster 1: Sun-Synchronous solar-powered AI compute node."""
    svalbard = CoordinateGoal(lat=78.2, lon=15.4)
    in_svalbard = InFOV(lat=78.2, lon=15.4, max_off_nadir_deg=55.0)
    ctrl = _make_controller()
    mag = Magnetometer(
        position=np.zeros(3), orientation=IDENTITY, misalignment=IDENTITY,
        saturation_value=1.0, noise=1e-14 * np.eye(3), bias=np.zeros(3),
    )

    adcs = ADCSSubsystem(
        sensors=[mag],
        reaction_wheels=_make_wheels(),
        magnetorquers=_make_mtqs(),
        state_machine=ADCSStateMachine(
            initial="sun_compute",
            modes=[
                ADCSMode("sun_compute", goal=SunGoal(), controller=ctrl,
                         actuators={"reaction_wheels": True, "magnetorquers": False}),
                ADCSMode("downlink", goal=svalbard, controller=ctrl,
                         actuators={"reaction_wheels": True, "magnetorquers": False}),
                ADCSMode("desat", goal=NoGoal(), controller=BDot(gain=4e4),
                         actuators={"reaction_wheels": False, "magnetorquers": True}),
            ],
        ),
        N=1,
    )
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="COMPUTE_SUN",
            modes=[
                Mode("COMPUTE_SUN", bindings={"adcs": "sun_compute"}),
                Mode("DOWNLINK", bindings={"adcs": "downlink"}),
                Mode("THERMAL_DESAT", bindings={"adcs": "desat"}),
            ],
            transitions=[
                Transition("COMPUTE_SUN", "DOWNLINK", in_svalbard & ~InEclipse(), priority=10),
                Transition("DOWNLINK", "COMPUTE_SUN", ~in_svalbard | InEclipse(), priority=10),
                Transition("COMPUTE_SUN", "THERMAL_DESAT", InEclipse() | WheelAbove(0.15), priority=5),
                Transition("THERMAL_DESAT", "COMPUTE_SUN", ~InEclipse() & RateBelow(0.03) & WheelBelow(0.10)),
            ],
        ),
        fdir=FDIR(monitors=[AngularRateMonitor(max_rate=0.4)], safe_mode="THERMAL_DESAT"),
        N=2,
    )
    return Satellite(geometry=geometry, adcs=adcs, obc=obc)


def _build_edge_thruster_sat(geometry: SatelliteGeometry) -> Satellite:
    """Cluster 2: Equatorial low-latency edge node with autonomous thruster burn."""
    singapore = CoordinateGoal(lat=1.35, lon=103.8)
    in_singapore = InFOV(lat=1.35, lon=103.8, max_off_nadir_deg=55.0)
    kourou = CoordinateGoal(lat=5.2, lon=-52.8)
    in_kourou = InFOV(lat=5.2, lon=-52.8, max_off_nadir_deg=55.0)
    ctrl = _make_controller()
    thruster = Thruster(
        position=(0.0, 0.0, 0.0),
        orientation=(0.0, 0.0, 1.0),
        thrust=0.08,
        isp=220.0,
        misalignment=(0.0, 0.0, 0.0),
        noise=0.0,
        bias=0.0,
        enabled=False,
        name="arcjet",
    )

    adcs = ADCSSubsystem(
        reaction_wheels=_make_wheels(),
        thrusters=[thruster],
        state_machine=ADCSStateMachine(
            initial="nadir",
            modes=[
                ADCSMode("nadir", goal=NadirGoal(), controller=ctrl,
                         actuators={"reaction_wheels": True, "arcjet": False}),
                ADCSMode("hub_sg", goal=singapore, controller=ctrl,
                         actuators={"reaction_wheels": True, "arcjet": False}),
                ADCSMode("hub_kourou", goal=kourou, controller=ctrl,
                         actuators={"reaction_wheels": True, "arcjet": False}),
                ADCSMode("prograde", goal=VelocityGoal(), controller=ctrl,
                         actuators={"reaction_wheels": True, "arcjet": True}),
            ],
        ),
        N=1,
    )
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="NADIR_EDGE",
            modes=[
                Mode("NADIR_EDGE", bindings={"adcs": "nadir", "actuators": {"arcjet": False}}),
                Mode("HUB_SG", bindings={"adcs": "hub_sg", "actuators": {"arcjet": False}}),
                Mode("HUB_KOUROU", bindings={"adcs": "hub_kourou", "actuators": {"arcjet": False}}),
                Mode("ALIGN_BURN", bindings={"adcs": "prograde", "actuators": {"arcjet": False}}),
                Mode("ORBIT_BURN", bindings={"adcs": "prograde", "actuators": {"arcjet": True}}),
            ],
            transitions=[
                Transition("NADIR_EDGE", "HUB_SG", in_singapore & ~InEclipse(), priority=10),
                Transition("HUB_SG", "NADIR_EDGE", ~in_singapore | InEclipse(), priority=10),
                Transition("NADIR_EDGE", "HUB_KOUROU", in_kourou & ~InEclipse(), priority=9),
                Transition("HUB_KOUROU", "NADIR_EDGE", ~in_kourou | InEclipse(), priority=9),
                Transition("*", "ALIGN_BURN", Telecommand("STATION_KEEPING"), priority=20),
                Transition("ALIGN_BURN", "ORBIT_BURN", ACEBelow(0.05)),
                Transition("ORBIT_BURN", "NADIR_EDGE", After(180.0)),
            ],
            timeline=[(900.0, "STATION_KEEPING"), (3_600.0, "STATION_KEEPING")],
        ),
        N=2,
    )
    return Satellite(geometry=geometry, adcs=adcs, obc=obc)


def _build_polar_archive_sat(geometry: SatelliteGeometry) -> Satellite:
    """Cluster 3: Polar archive & relay node with MEKF covariance-gated modes."""
    mcmurdo = CoordinateGoal(lat=-77.8, lon=166.7)
    in_mcmurdo = InFOV(lat=-77.8, lon=166.7, max_off_nadir_deg=55.0)
    ctrl = _make_controller()
    gyro = Gyroscope(
        position=np.zeros(3), orientation=IDENTITY, misalignment=IDENTITY,
        saturation_value=10.0, noise=(1e-4) ** 2 * np.eye(3), bias=np.zeros(3),
    )
    mekf = AttitudeMEKF(IDENTITY, np.zeros(3), 1e-3 * np.eye(6), 1e-8 * np.eye(3))

    adcs = ADCSSubsystem(
        sensors=[gyro],
        reaction_wheels=_make_wheels(),
        estimator=mekf,
        state_machine=ADCSStateMachine(
            initial="nadir",
            modes=[
                ADCSMode("nadir", goal=NadirGoal(), controller=ctrl),
                ADCSMode("relay", goal=mcmurdo, controller=ctrl),
                ADCSMode("sun_sleep", goal=SunGoal(), controller=ctrl),
            ],
        ),
        N=1,
    )
    obc = OBCSubsystem(
        state_machine=OBCStateMachine(
            initial="CALIBRATE",
            modes=[
                Mode("CALIBRATE", bindings={"adcs": "nadir"}),
                Mode("NADIR_RELAY", bindings={"adcs": "nadir"}),
                Mode("POLAR_DOWNLINK", bindings={"adcs": "relay"}),
                Mode("ECLIPSE_SLEEP", bindings={"adcs": "sun_sleep"}),
            ],
            transitions=[
                Transition("CALIBRATE", "NADIR_RELAY", ACEBelow(0.25) & CovarianceBelow(0.05), priority=10),
                Transition("CALIBRATE", "NADIR_RELAY", After(60.0), priority=1),
                Transition("NADIR_RELAY", "POLAR_DOWNLINK", in_mcmurdo & ~InEclipse(), priority=10),
                Transition("POLAR_DOWNLINK", "NADIR_RELAY", ~in_mcmurdo | InEclipse(), priority=10),
                Transition("NADIR_RELAY", "ECLIPSE_SLEEP", InEclipse(), priority=5),
                Transition("ECLIPSE_SLEEP", "NADIR_RELAY", ~InEclipse() & RateBelow(0.05)),
            ],
        ),
        N=2,
    )
    return Satellite(geometry=geometry, adcs=adcs, obc=obc)


def _orbital_cluster_states(
    mu: float,
    epoch_jd: float,
    alt_m: float,
    inc_deg: float,
    raan_deg: float,
    base_arg_deg: float,
    n_sats: int = 4,
    phase_step_deg: float = 3.0,
) -> list[State]:
    """Generate a tight 4-satellite pearl-string + radial/cross-track cluster."""
    r0 = 6_378_137.0 + alt_m
    inc = math.radians(inc_deg)
    raan = math.radians(raan_deg)
    c_raan, s_raan = math.cos(raan), math.sin(raan)
    c_inc, s_inc = math.cos(inc), math.sin(inc)

    states = []
    for k in range(n_sats):
        u = math.radians(base_arg_deg + (k - 1.5) * phase_step_deg)
        r_i = r0 + (k - 1.5) * 80.0
        v_i = math.sqrt(mu / r_i)

        # Perifocal / orbital-plane coordinates
        xp, yp = r_i * math.cos(u), r_i * math.sin(u)
        vxp, vyp = -v_i * math.sin(u), v_i * math.cos(u)

        # Rotate by inc around X, then raan around Z
        pos = np.array([
            c_raan * xp - s_raan * c_inc * yp,
            s_raan * xp + c_raan * c_inc * yp,
            s_inc * yp + (k - 1.5) * 120.0,
        ])
        vel = np.array([
            c_raan * vxp - s_raan * c_inc * vyp,
            s_raan * vxp + c_raan * c_inc * vyp,
            s_inc * vyp,
        ])
        states.append(
            State(
                attitude=AttitudeState(
                    orientation=(1.0, 0.0, 0.0, 0.0),
                    rates=(0.004 * (k - 1.5), -0.003 * k, 0.002),
                ),
                orbit=OrbitalState.from_cartesian(
                    position=tuple(pos),
                    velocity=tuple(vel),
                    julian_date=epoch_jd,
                ),
                internal=WheelMomentumState(wheel_momentum=np.zeros(3)),
            )
        )
    return states


def main(backend: str = BACKEND, show: bool = True):
    earth = Earth()
    mu = earth.gravitational_parameter
    epoch_jd = 2_461_000.5
    geometry = _make_geometry()

    environment = Environment(
        planetary_body=earth,
        ephemeris=DE421(),
        atmosphere=NRLMSISE00(),
        magnetic_field=IGRF14(),
    )
    dynamics = DynamicsConfig(
        forces=[
            ZonalForceModel(geometry, environment, degrees=(2,)),
            ProjectedAreaDragForceModel(geometry),
            ProjectedAreaSRPForceModel(geometry),
        ],
        torques=[
            StaticGravityGradientModel(geometry),
            ProjectedAreaDragTorqueModel(geometry),
            ProjectedAreaSRPTorqueModel(geometry),
        ],
    )

    # 3 distinct Orbital Data Center clusters (4 satellites each = 12 total)
    satellites = (
        [_build_sso_compute_sat(geometry) for _ in range(4)]
        + [_build_edge_thruster_sat(geometry) for _ in range(4)]
        + [_build_polar_archive_sat(geometry) for _ in range(4)]
    )
    states = (
        _orbital_cluster_states(mu, epoch_jd, alt_m=620_000.0, inc_deg=97.9, raan_deg=90.0, base_arg_deg=15.0)
        + _orbital_cluster_states(mu, epoch_jd, alt_m=500_000.0, inc_deg=12.0, raan_deg=0.0, base_arg_deg=120.0)
        + _orbital_cluster_states(mu, epoch_jd, alt_m=740_000.0, inc_deg=82.0, raan_deg=210.0, base_arg_deg=250.0)
    )

    solver = CoupledSolver(CoupledRK4Propagator(dt=1.0), tf=11_400.0, progress=True)
    # Only the polar archive satellites carry a MEKF. All three clusters
    # assume known navigation and wheel telemetry.
    inputs = [
        OnboardInputs(orbit="ideal", wheel_momentum="ideal")
        if sat.adcs.estimator is not None
        else OnboardInputs(
            attitude="ideal", angular_rate="ideal", orbit="ideal", wheel_momentum="ideal"
        )
        for sat in satellites
    ]
    result = simulate_constellation(
        satellites,
        environment,
        dynamics,
        states,
        solver,
        backend=backend,
        onboard_inputs=inputs,
        resultsformat=ResultsFormat(
            N=10,
            satellite_position=True,
            satellite_velocity=True,
            satellite_attitude=True,
            satellite_rate=True,
            satellite_wheel_momenta=True,
            obc_mode=True,
            adcs_mode=True,
        ),
    )

    print(f"[{backend}] Simulated {len(result.satellites)} ODC satellites across 3 clusters for {result.satellites['sat_000'].times_s[-1]:.0f} s")
    for label, idx in [("Cluster 1 (SSO Compute, sat_000)", "sat_000"),
                       ("Cluster 2 (Edge+Thruster, sat_004)", "sat_004"),
                       ("Cluster 3 (Polar Archive, sat_008)", "sat_008")]:
        modes = np.unique(result.satellites[idx].obc_mode.astype(int).ravel()).tolist()
        print(f"  {label}: visited OBC mode IDs {modes}")

    if show:
        viewer(result, ephem=environment.ephemeris, model="mms")
    return result


if __name__ == "__main__":
    main()
