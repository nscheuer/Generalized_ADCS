"""Preset spacecraft ported from GenADCS 0.2.2 ``satellites/create_cubesats``.

Each preset returns a :class:`SatellitePreset`: the :class:`Satellite`, its
gravity-gradient, drag and SRP torque models (plus MOVE-II's residual dipole)
and its payload boresight. Masses, inertias, centres of mass, part lists,
box dimensions and boresights are 0.2.2's. ``estimated=True`` sets
``estimate_bias`` on sensors with bias states in the augmented attitude
filters, unless ``include_biases=False``. Random default biases draw from ``rng``
(a ``numpy.random.Generator`` or a seed), so a seed reproduces a preset.
"""

__all__ = [
    "create_beavercube1_cubesat",
    "create_beavercube2_cubesat",
    "create_3_3_beavercube2_cubesat",
    "create_brite_austria",
    "create_estcube1_cubesat",
    "create_lightsail2",
    "create_moveii_cubesat",
    "create_rax1_cubesat",
    "create_rax2_cubesat",
]

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike

from GenADCS.backends.python.bias import Bias
from GenADCS.backends.python.dynamics import (
    ProjectedAreaDragTorqueModel,
    ProjectedAreaSRPTorqueModel,
    StaticGravityGradientModel,
    StaticResidualDipoleModel,
)
from GenADCS.backends.python.hardware import Satellite, SatelliteGeometry
from GenADCS.backends.python.hardware.ADCS_subsystem import ADCSSubsystem

from .._common import RandomSource, generator
from ..actuators import (
    create_cubewheel_smallplus_rw,
    create_estcube1_magnetorquers,
    create_gnb_air_core_magnetorquers,
    create_isis_magnetorquer_board,
    create_moveii_pcb_magnetorquers,
    create_sfl_reaction_wheels,
    create_sinclair_interplanetary_momentum_wheel,
    create_stras_space_torque_rods,
)
from ..geometry import box_geometry, sail_panels
from ..preset import SatellitePreset
from ..sensors import (
    create_aeroastro_mst,
    create_adis16405_gyros,
    create_adis16405_magnetometers,
    create_analog_devices_pib_gyros,
    create_bmx055_gyros,
    create_bmx055_magnetometers,
    create_Clydespace_3U_array,
    create_elmos_sun_sensors,
    create_gnb_magnetometer,
    create_gnb_rate_sensors,
    create_gnb_sun_sensors,
    create_hamamatsu_s3931_sun_sensors,
    create_hmc5883l_magnetometers,
    create_honeywell_lightsail2_magnetometers,
    create_ICM20948_IMU,
    create_intrepid_mainboard_gyros,
    create_isis_magnetometer,
    create_itg3200_gyros,
    create_micromag3_magnetometers,
    create_nano_iss60_sun_sensors,
    create_osram_sfh2430_sun_sensors,
)

BEAVERCUBE_INERTIA = np.array(
    [
        [0.03136490806, 5.88304e-05, -0.00671361357],
        [5.88304e-05, 0.03409127827, -0.00012334756],
        [-0.00671361357, -0.00012334756, 0.01004091997],
    ]
)


def _preset(
    geometry: SatelliteGeometry,
    sensors: Sequence[object],
    boresight: ArrayLike,
    *,
    reaction_wheels: Sequence[object] = (),
    magnetorquers: Sequence[object] = (),
    residual_dipole: ArrayLike | None = None,
) -> SatellitePreset:
    torques: list[object] = [
        StaticGravityGradientModel(geometry),
        ProjectedAreaDragTorqueModel(geometry),
        ProjectedAreaSRPTorqueModel(geometry),
    ]
    if residual_dipole is not None:
        torques.append(StaticResidualDipoleModel(np.asarray(residual_dipole, dtype=float)))
    satellite = Satellite(
        geometry,
        ADCSSubsystem(
            reaction_wheels=list(reaction_wheels),
            magnetorquers=list(magnetorquers),
            sensors=list(sensors),
        ),
    )
    return SatellitePreset(satellite, torques, np.asarray(boresight, dtype=float))


def create_beavercube1_cubesat(
    estimated: bool = False, *, rng: RandomSource = None
) -> SatellitePreset:
    r"""Create a BeaverCube 1 model: 4 kg 3U, three ISIS magnetorquers, no wheels.

    Sensors are an ISIS magnetometer triad, an ICM-20948 gyro triad and two
    Clyde Space solar-array Sun-sensor pairs on +X and +Y. The disturbance
    geometry is a 0.1 x 0.1 x 0.3 m box; the boresight is +Y.
    """
    rand = generator(rng)
    mtqs = create_isis_magnetorquer_board()
    mtms = create_isis_magnetometer(estimate_bias=estimated, rng=rand)
    gyros = create_ICM20948_IMU(estimate_bias=estimated, rng=rand)
    suns = create_Clydespace_3U_array(
        np.array([1.0, 0.0, 0.0]), estimate_bias=estimated, rng=rand
    ) + create_Clydespace_3U_array(np.array([0.0, 1.0, 0.0]), estimate_bias=estimated, rng=rand)
    geometry = box_geometry((0.1, 0.1, 0.3), 4.0, BEAVERCUBE_INERTIA)
    return _preset(geometry, mtms + gyros + suns, (0.0, 1.0, 0.0), magnetorquers=mtqs)


def _beavercube2(
    wheel_axes: ArrayLike, estimated: bool, include_biases: bool, rng: RandomSource
) -> SatellitePreset:
    rand = generator(rng)
    estimate = estimated and include_biases
    zero = None if include_biases else 0.0
    mtqs = create_isis_magnetorquer_board(bias=None if include_biases else [0.0] * 3)
    rws = [
        create_cubewheel_smallplus_rw(np.asarray(axis, dtype=float), bias=zero)
        for axis in np.atleast_2d(wheel_axes)
    ]
    vector_zero = None if include_biases else np.zeros(3)
    mtms = create_isis_magnetometer(bias=vector_zero, estimate_bias=estimate, rng=rand)
    gyros = create_ICM20948_IMU(bias=vector_zero, estimate_bias=estimate, rng=rand)
    suns = [
        pair
        for axis in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        for pair in create_Clydespace_3U_array(
            axis, bias=None if include_biases else Bias(), estimate_bias=estimate, rng=rand
        )
    ]
    geometry = box_geometry((0.1, 0.1, 0.3), 4.0, BEAVERCUBE_INERTIA)
    return _preset(
        geometry, mtms + gyros + suns, (0.0, 1.0, 0.0), reaction_wheels=rws, magnetorquers=mtqs
    )


def create_beavercube2_cubesat(
    estimated: bool = False, include_biases: bool = True, *, rng: RandomSource = None
) -> SatellitePreset:
    r"""Create a BeaverCube 2 model: BeaverCube 1 plus one CubeWheel Small+ on +Z.

    ``include_biases=False`` sets every sensor and actuator bias to zero and
    turns ``estimated`` off for them, as in 0.2.2.
    """
    return _beavercube2([[0.0, 0.0, 1.0]], estimated, include_biases, rng)


def create_3_3_beavercube2_cubesat(
    estimated: bool = False, include_biases: bool = True, *, rng: RandomSource = None
) -> SatellitePreset:
    r"""Create the theoretical BeaverCube 2 variant with three CubeWheel Small+ on X, Y, Z."""
    return _beavercube2(np.eye(3), estimated, include_biases, rng)


def create_brite_austria(estimated: bool = False) -> SatellitePreset:
    r"""Create a BRITE-Austria/TUGSAT-1 spacecraft model.

    BRITE-Austria used the Generic Nanosatellite Bus with three reaction
    wheels, three magnetorquers, three rate sensors, one three-axis
    magnetometer, six dedicated Sun sensors, and one AeroAstro Miniature Star
    Tracker. The representative BRITE/GNB inertia tensor is used. No
    defensible numerical COM vector was found, so ``COM = 0``. Disturbances use
    a 20 cm cube with generic optical and aerodynamic coefficients; the
    boresight is +Z. With ``estimated=True``, the gyro, magnetometer and
    six Sun sensors contribute 12 bias states. The tracker keeps its
    measurement noise and has no bias state.
    """
    J = np.array(
        [
            [0.0465, -0.0007, 0.0004],
            [-0.0007, 0.0486, -0.0021],
            [0.0004, -0.0021, 0.0482],
        ]
    )
    rws = create_sfl_reaction_wheels()
    mtqs = create_gnb_air_core_magnetorquers()
    gyros = create_gnb_rate_sensors(estimate_bias=estimated)
    mtms = create_gnb_magnetometer(estimate_bias=estimated)
    suns = create_gnb_sun_sensors(estimate_bias=estimated)
    trackers = [create_aeroastro_mst()]
    geometry = box_geometry((0.2, 0.2, 0.2), 6.9, J)
    return _preset(
        geometry,
        gyros + mtms + suns + trackers,
        (0.0, 0.0, 1.0),
        reaction_wheels=rws,
        magnetorquers=mtqs,
    )


def create_lightsail2(estimated: bool = False) -> SatellitePreset:
    r"""Create a LightSail 2 deployed-sail spacecraft model.

    LightSail 2 used one +Y Sinclair Interplanetary momentum wheel, three
    Stras Space torque rods, two three-axis Honeywell magnetometers, three
    primary PIB gyros, three secondary mainboard gyros, and five coarse Elmos
    Sun sensors. The inertia is the published deployed-sail tensor and the
    COM comes from the LightSail-B deployed drawing. Disturbances use a 3U bus
    plus a two-sided 32 m^2 sail with approximate aluminized-Mylar optics; the
    boresight is +Z.

    Sources: Mansell et al. 2023, Aerospace 10(7) 579
    (doi:10.3390/aerospace10070579); Spencer et al. 2021, Advances in Space
    Research 67(9) (doi:10.1016/j.asr.2020.06.029).
    """
    J = np.array(
        [
            [3.79, -1.90e-4, -8.18e-4],
            [-1.90e-4, 3.79, 1.47e-3],
            [-8.18e-4, 1.47e-3, 7.33],
        ]
    )
    rw = [create_sinclair_interplanetary_momentum_wheel()]
    mtqs = create_stras_space_torque_rods()
    mtms = create_honeywell_lightsail2_magnetometers(estimate_bias=estimated)
    gyros = create_analog_devices_pib_gyros(estimate_bias=estimated) + create_intrepid_mainboard_gyros(
        estimate_bias=estimated
    )
    suns = create_elmos_sun_sensors(estimate_bias=estimated)
    geometry = box_geometry((0.1, 0.1, 0.3), 4.93, J, (0.00046, -0.00003, 0.13746))
    geometry.panels.extend(sail_panels())
    return _preset(geometry, mtms + gyros + suns, (0.0, 0.0, 1.0), reaction_wheels=rw, magnetorquers=mtqs)


def create_estcube1_cubesat(
    estimated: bool = False, *, rng: RandomSource = None
) -> SatellitePreset:
    r"""Create an ESTCube-1 magnetic-control CubeSat model.

    The flight-fitted inertia and published ADCS: two Honeywell HMC5883L
    magnetometer triads, four InvenSense ITG-3200 gyro triads, twelve Hamamatsu
    S3931 one-dimensional Sun-sensor channels (two per face), and three
    electromagnetic coils with no reaction wheels. 1U box, boresight +Z.

    Sources: Slavinskis et al. 2016, Journal of Aerospace Engineering 29
    (doi:10.1061/(ASCE)AS.1943-5525.0000504); Ehrpais et al. 2016, Acta
    Astronautica 128 (doi:10.1016/j.actaastro.2016.07.032).
    """
    rand = generator(rng)
    J = 1e-3 * np.array(
        [
            [1.813, 0.024, 0.042],
            [0.024, 1.963, 0.029],
            [0.042, 0.029, 1.796],
        ]
    )
    mtqs = create_estcube1_magnetorquers()
    mtms = [
        mtm for _ in range(2) for mtm in create_hmc5883l_magnetometers(estimate_bias=estimated, rng=rand)
    ]
    gyros = [gyro for _ in range(4) for gyro in create_itg3200_gyros(estimate_bias=estimated, rng=rand)]
    sun_axes = np.repeat(np.vstack((np.eye(3), -np.eye(3))), 2, axis=0)
    suns = [
        sun
        for axis in sun_axes
        for sun in create_hamamatsu_s3931_sun_sensors(
            axes=np.array([axis]), estimate_bias=estimated, rng=rand
        )
    ]
    geometry = box_geometry((0.1, 0.1, 0.1), 1.048, J)
    return _preset(geometry, mtms + gyros + suns, (0.0, 0.0, 1.0), magnetorquers=mtqs)


def create_moveii_cubesat(estimated: bool = False) -> SatellitePreset:
    r"""Create a MOVE-II CubeSat model.

    MOVE-II is a 1U CubeSat with a distributed magnetorquer-based ADCS: six
    ADCS PCBs carry Bosch BMX055 gyros and magnetometers, the five outer panels
    carry Solar MEMS NANO-ISS60 Sun sensors, and the ADCS panels include PCB
    magnetorquer coils. The inertia is ``diag(0.00297, 0.00330, 0.00320)
    kg m^2``; no public COM was found, so ``COM = 0``. The torques include
    the residual dipole ``[-0.001, 0.012, -0.045] A m^2``; boresight +Z.

    Source: Kiesbye et al. 2019, Hardware-In-The-Loop and Software-In-The-Loop
    Testing of the MOVE-II CubeSat, Aerospace 6(12) 130
    (doi:10.3390/aerospace6120130).
    """
    mtqs = create_moveii_pcb_magnetorquers()
    mtms = [mtm for _ in range(6) for mtm in create_bmx055_magnetometers(estimate_bias=estimated)]
    gyros = [gyro for _ in range(6) for gyro in create_bmx055_gyros(estimate_bias=estimated)]
    sun_axes = np.vstack((np.eye(3), -np.eye(2, 3)))
    suns = [
        sun
        for axis in sun_axes
        for sun in create_nano_iss60_sun_sensors(axes=np.array([axis]), estimate_bias=estimated)
    ]
    geometry = box_geometry((0.1, 0.1, 0.1), 1.2, np.diag([0.00297, 0.00330, 0.00320]))
    return _preset(
        geometry,
        mtms + gyros + suns,
        (0.0, 0.0, 1.0),
        magnetorquers=mtqs,
        residual_dipole=(-0.001, 0.012, -0.045),
    )


RAX_INERTIA = 1e-2 * np.diag([2.91058, 2.91058, 0.59261])

RAX1_SUN_SENSORS_AZ_EL_DEG = np.array(
    [[0, 0], [180, 0], [90, 0], [270, 0], [0, 90], [0, 90], [0, 90], [0, -90], [0, -90]],
    dtype=float,
)

RAX2_SUN_SENSORS_AZ_EL_DEG = np.array(
    [
        [17, -10], [0, 20], [-17, -10],
        [-162, -10], [180, 20], [162, -10],
        [72, 10], [107, 10], [90, -20],
        [-107, 10], [-72, 10], [-90, -20],
        [0, 90], [0, 90], [0, 90],
        [0, -90], [0, -90],
    ],
    dtype=float,
)


def _rax(mass: float, az_el_deg: np.ndarray, estimated: bool, rng: RandomSource) -> SatellitePreset:
    rand = generator(rng)
    gyros = create_adis16405_gyros(estimate_bias=estimated, rng=rand)
    mtms = create_adis16405_magnetometers(
        estimate_bias=estimated, rng=rand
    ) + create_micromag3_magnetometers(estimate_bias=estimated)
    suns = create_osram_sfh2430_sun_sensors(az_el_deg=az_el_deg, estimate_bias=estimated)
    geometry = box_geometry((0.1, 0.1, 0.34), mass, RAX_INERTIA)
    return _preset(geometry, mtms + gyros + suns, (0.0, 0.0, 1.0))


def create_rax1_cubesat(estimated: bool = False, *, rng: RandomSource = None) -> SatellitePreset:
    r"""Create a RAX-1 spacecraft model.

    RAX-1 was a 3U CubeSat with passive magnetic stabilization (four permanent
    magnets along body Z and two HyMu80 hysteresis strips). GenADCS has no
    passive magnetic actuator models yet, so the preset has no actuators.
    The inertia is ``1e-2 * diag(2.91058, 2.91058, 0.59261) kg m^2``; nine
    SFH2430 photodiodes; a 0.1 x 0.1 x 0.34 m box; boresight +Z.

    Source: Springmann et al. 2012, The attitude determination system of the
    RAX satellite, Acta Astronautica 75 (doi:10.1016/j.actaastro.2012.02.001).
    """
    return _rax(2.8, RAX1_SUN_SENSORS_AZ_EL_DEG, estimated, rng)


def create_rax2_cubesat(estimated: bool = False, *, rng: RandomSource = None) -> SatellitePreset:
    r"""Create a RAX-2 spacecraft model.

    RAX-2 used the RAX-1 attitude-determination hardware with the revised
    17-photodiode SFH2430 layout. Passive magnetic stabilization is not
    modelled, so the preset has no actuators.

    Source: Springmann and Cutler 2014, Flight results of a low-cost attitude
    determination system, Acta Astronautica 99
    (doi:10.1016/j.actaastro.2014.02.026).
    """
    return _rax(2.9, RAX2_SUN_SENSORS_AZ_EL_DEG, estimated, rng)
