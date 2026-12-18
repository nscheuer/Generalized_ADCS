# Frames, units and glossary

## Reading a state

Use **GCRF** (Geocentric Celestial Reference Frame) for the inertial axes.
GCRS is the Geocentric Celestial Reference System. Some viewer fields use
that name for the same axes. ECI means Earth-centered inertial and is a
generic description. Pass `"GCRF"` to the frame helpers.

| Slice of the coupled state | Meaning | Unit |
|---|---|---|
| `y[0:4]` | Unit quaternion mapping GCRF coordinates into the body | dimensionless |
| `y[4:7]` | Angular velocity of the body relative to GCRF, expressed in body axes | rad/s |
| `y[7:10]` | GCRF position | m |
| `y[10:13]` | GCRF velocity | m/s |
| `y[13:]` | Signed spin momentum in reaction-wheel order | N·m·s |

The packing code is in
`GenADCS/backends/python/propagation/coupled_propagators/_state_layout.py`.
For saved arrays see the [result field reference](backends/shared/simulationresult.rst).

(requested-applied-commands)=
## Requested and applied actuator commands

A controller's `requested_wheel` is the requested body torque per wheel
in N·m. `requested_dipole` is the requested magnetic dipole per
magnetorquer in A·m². The command history and the estimator's prediction
use these requests. The simulated hardware enforces its own torque and
dipole limits to obtain `applied_wheel` and `applied_dipole` for the
plant. For example, a request for 0.03 N·m with a 0.02 N·m plant limit
stays at 0.03 N·m in the command log while the dynamics receive 0.02 N·m.
The wheel momentum limit can still prevent further spin-up.

When requests already fit the plant limits, a backend may reuse their
storage. In the low-level Python and Rust plant runtimes, the existing
`wheel_commands` and `dipole_commands` arrays hold the applied values.
In the Rust control loop, fields with those same names store the requests.
In the C++ runtime the request accessors refer to those legacy array
names and the dynamics read the bounded arrays when present.

## Rotations

GenADCS uses **scalar-first Hamilton** quaternions `[w, x, y, z]`.
For attitude `q`, the direction cosine matrix (DCM) acts on a column vector
as `v_body = R(q) @ v_gcrf`. Its transpose takes body coordinates back to
GCRF. The quaternions `q` and `-q` give the same matrix. In a product
`q2 * q1`, apply `q1` first.

A positive body spin carries the body axes forward. A fixed inertial
direction therefore moves *backward* in body coordinates. Starting from
identity, a positive quarter turn around body +z maps inertial +x to body
−y. This is why the attitude predictor forms a rotation vector `-rate * dt`.

When a quaternion is supplied in JPL convention, GenADCS converts
`[x, y, z, w]` to Hamilton `[w, -x, -y, -z]`. For a unit Hamilton
quaternion `[w, v]` with `w >= 0`, `quaternion_to_mrp` returns
`v / (1 + w)`. Both `MRPPlot` and `MRPFeedbackLinearized` use the
negative of that vector to describe the body relative to GCRF.
See [rotation signs](backends/helpers/math/rotations.md).

To express a body vector in sensor axes, apply the nominal mounting
orientation first and the misalignment second. In matrix form,
`v_sensor = R(misalignment) @ R(orientation) @ v_body`.

| Frame | Definition in the [frame helpers](backends/helpers/math/frames.md) |
|---|---|
| Body | Spacecraft axes used for inertia, mounting and torque. |
| LVLH | Local vertical, local horizontal. GenADCS uses **RSW** axes. R points along position, W along position × velocity and S along W × R. In an eccentric orbit S can differ from the velocity direction. |
| ECEF | Earth-centered, Earth-fixed. The transformation uses Earth rotation and can include polar motion. |
| TEME | True equator, mean equinox. This is the native frame of SGP4 orbital propagation. Transform it before comparing to a GCRF state. |

## Units and time

Use SI units and radians unless an argument specifies otherwise. For new
public quantities, include the unit in the name when it could be ambiguous,
for example `rate_rad_s`, `torque_N_m` or `dipole_A_m2`.

Existing wheel limits `max_torque` and `max_momentum` use N·m and N·m·s,
respectively. The magnetorquer limit `max_dipole` uses A·m².

The input Julian date is in Coordinated Universal Time (UTC). Solver times
and `times_s` are elapsed seconds. The simulation queries the DE421 ephemeris
in Barycentric Dynamical Time (TDB). The lower-level frame helpers distinguish
Earth rotation time (UT1) from Terrestrial Time (TT). Use the
[time conversions](backends/helpers/math/time.md) for those arguments.

For ground targets, `CoordinateGoal`, `CoordinateFMCGoal`, `InFOV` and
`GroundStationElevationAbove` take latitude and longitude in degrees and
height above the WGS84 ellipsoid in **kilometres**. The third argument in
`CoordinateGoal(47.3769, 8.5417, 0.4)` places the target 400 m above the
ellipsoid. The orbital altitude triggers `AltitudeBelow` and `AltitudeAbove`
take `alt_m` in **metres** above the spherical reference surface.

## Glossary

| Term | Meaning |
|---|---|
| ADCS | Attitude determination and control system |
| AOCS | Attitude and orbit control system |
| OBC | On-board computer |
| FDIR | Fault detection, isolation and recovery |
| MTQ | Magnetorquer, which commands a magnetic dipole |
| MRP | Modified Rodrigues parameters, a three-component attitude representation |
| EKF / MEKF | Extended Kalman filter / multiplicative extended Kalman filter |
| UKF / SRUKF | Unscented Kalman filter / square-root unscented Kalman filter |
| RK4 | Fourth-order Runge–Kutta integrator |
| DOP853 | Explicit Dormand–Prince integrator of order eight with embedded error estimates |
| SGP4 | Simplified General Perturbations 4 orbit model |
