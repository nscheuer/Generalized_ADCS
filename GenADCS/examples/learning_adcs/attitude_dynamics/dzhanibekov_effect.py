"""Dzhanibekov effect: torque-free spin near the intermediate principal axis.

A uniform 4 kg, 10 x 20 x 30 cm box has three distinct principal moments,
Jx > Jy > Jz, along its body axes. It spins at 5 deg/s about one axis, with a
small 0.1 deg/s nudge about each of the other two. No torques act.

* About the intermediate axis (y) the nudge grows: the y axis turns over,
  from along the angular momentum to against it, and back, again and again.
* About the major axis (x) and the minor axis (z) the nudge stays small and
  the spin stays steady.

Run from the repository root:
    python GenADCS/examples/learning_adcs/attitude_dynamics/dzhanibekov_effect.py [--save DIR] [--video]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lesson import Lesson  # noqa: E402

from GenADCS import (  # noqa: E402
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
    SatellitePanel,
    State,
    simulate,
)
from GenADCS.backends.shared.plotting import BodyAngularRatePlot, plot  # noqa: E402
from GenADCS.backends.shared.viewer.render import CameraKey  # noqa: E402

lesson = Lesson(__doc__)

# Six panels give the 3-D replay the box shape (outward normal, local x/y along the body axes).
size = np.array([0.1, 0.2, 0.3])  # m
normals = {
    "+x": (0.0, np.pi / 2, 0.0), "-x": (0.0, -np.pi / 2, 0.0),
    "+y": (-np.pi / 2, 0.0, 0.0), "-y": (np.pi / 2, 0.0, 0.0),
    "+z": (0.0, 0.0, 0.0), "-z": (np.pi, 0.0, 0.0),
}
in_plane = {"x": (2, 1), "y": (0, 2), "z": (0, 1)}  # body axes of the panel's local x and y
panels = []
for name, orientation in normals.items():
    axis = "xyz".index(name[1])
    position = np.zeros(3)
    position[axis] = (1.0 if name[0] == "+" else -1.0) * size[axis] / 2
    panels.append(SatellitePanel(position=tuple(position), orientation=orientation,
                                 dimensions=tuple(size[list(in_plane[name[1]])])))

# A uniform 4 kg, 10 x 20 x 30 cm box: Jx = m (b^2 + c^2) / 12, and so on [kg m^2].
mass = 4.0
inertia = np.diag(mass / 12 * (np.sum(size**2) - size**2))  # diag(0.0433, 0.0333, 0.0167)
satellite = Satellite(geometry=SatelliteGeometry(mass=mass, inertia=inertia, panels=panels))

# 5 deg/s about one body axis, plus a 0.1 deg/s nudge about each of the other two.
SPINS = {
    "intermediate_axis": (0.1, 5.0, 0.1),
    "major_axis": (5.0, 0.1, 0.1),
    "minor_axis": (0.1, 0.1, 5.0),
}

environment = Environment(planetary_body=Earth(), ephemeris=DE421())
dynamics = DynamicsConfig(forces=[], torques=[])  # torque-free


def spin(rate_deg_s):
    """Simulate 1000 s of torque-free rotation from the identity attitude."""
    initial = State(
        attitude=AttitudeState(orientation=(1.0, 0.0, 0.0, 0.0), rates=np.deg2rad(rate_deg_s)),
        orbit=OrbitalState.from_cartesian(
            position=(7_000_000.0, 0.0, 0.0), velocity=(0.0, 7_546.0, 0.0), julian_date=2_461_000.5,
        ),
    )
    solver = CoupledSolver(CoupledRK4Propagator(dt=0.1), tf=1000.0, progress=False)
    return simulate(satellite, environment, dynamics, initial, solver, backend=lesson.backend,
                    resultsformat=ResultsFormat(satellite_position=True, satellite_velocity=True, N=10))


J1, J2, J3 = np.diag(inertia)
print(f"principal moments Jx, Jy, Jz = {J1:.4f}, {J2:.4f}, {J3:.4f} kg m^2")
# Linearized growth rate for a spin Omega about the intermediate axis y.
growth = np.deg2rad(5.0) * np.sqrt((J1 - J2) * (J2 - J3) / (J1 * J3))
print(f"intermediate-axis growth rate {growth:.4f} rad/s (e-folding time {1 / growth:.1f} s)")

for name, rate in SPINS.items():
    result = spin(rate)
    run = result.satellites["sat_000"]
    t, w = run.times_s, run.satellite_rate
    H = w @ inertia                            # body-frame angular momentum (inertia is diagonal)
    axis = int(np.argmax(np.abs(rate)))        # the spin axis
    # Angle between the spin axis and the fixed angular momentum H.
    angle = np.rad2deg(np.arccos(np.clip(H[:, axis] / np.linalg.norm(H, axis=1), -1.0, 1.0)))
    # Half-way through a turn-over the spin axis is perpendicular to H (H along it changes sign).
    crossings = [round(float(t[k])) for k in range(1, len(t)) if H[k - 1, axis] * H[k, axis] < 0]
    energy = 0.5 * np.einsum("ij,ij->i", w, H)
    print(f"{name}: largest angle between spin axis and H {angle.max():.1f} deg, "
          f"spin axis perpendicular to H at {crossings} s")
    print(f"  peak |w| about x, y, z: {np.round(np.rad2deg(np.abs(w).max(axis=0)), 2)} deg/s")
    print(f"  |H| drift {np.ptp(np.linalg.norm(H, axis=1)):.1e} kg m^2/s, "
          f"kinetic energy drift {np.ptp(energy):.1e} J")

    fig, _ = plot(
        result,
        BodyAngularRatePlot(title="Body angular rate"),
        title=f"Torque-free spin near the {name.split('_')[0]} axis",
        figure_kwargs={"figsize": (9, 4)},
    )
    lesson.figure(fig, f"{name}_rates")
    lesson.replay(result, name, ephem=environment.ephemeris, duration_s=16.0, model="box",
                  overlays={"axes_body": True},
                  keys=[CameraKey(at=0.0, mode="orbit", frame="inertial", dist_m=1.5,
                                  yaw_deg=-140.0, pitch_deg=18.0)])

lesson.done()
