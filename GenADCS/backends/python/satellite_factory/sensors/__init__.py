"""Sensor presets (GenADCS 0.2.2 ``satellite_factory.sensors``)."""

from .earth_horizon import (
    create_generic_earth_horizon,
    create_irst_horizon_sensor,
)
from .gnss import create_pumpkinspace_GPSRM1
from .gyroscopes import (
    create_adis16405_gyros,
    create_analog_devices_pib_gyros,
    create_bmx055_gyros,
    create_gnb_rate_sensors,
    create_ICM20948_IMU,
    create_intrepid_mainboard_gyros,
    create_itg3200_gyros,
)
from .magnetometers import (
    create_adis16405_magnetometers,
    create_bmx055_magnetometers,
    create_gnb_magnetometer,
    create_hmc5883l_magnetometers,
    create_honeywell_lightsail2_magnetometers,
    create_isis_magnetometer,
    create_micromag3_magnetometers,
)
from .star_trackers import (
    create_aeroastro_mst,
    create_bct_nst,
    create_bct_nst_quaternion,
    create_generic_star_tracker,
    create_generic_star_tracker_quaternion,
    create_terma_t1,
)
from .sun_sensors import (
    create_Clydespace_3U_array,
    create_elmos_sun_sensors,
    create_gnb_sun_sensors,
    create_hamamatsu_s3931_sun_sensors,
    create_nano_iss60_sun_sensors,
    create_osram_sfh2430_sun_sensors,
)

__all__ = [
    "create_aeroastro_mst",
    "create_analog_devices_pib_gyros",
    "create_ICM20948_IMU",
    "create_adis16405_gyros",
    "create_bmx055_gyros",
    "create_itg3200_gyros",
    "create_adis16405_magnetometers",
    "create_bmx055_magnetometers",
    "create_elmos_sun_sensors",
    "create_gnb_magnetometer",
    "create_gnb_rate_sensors",
    "create_gnb_sun_sensors",
    "create_honeywell_lightsail2_magnetometers",
    "create_isis_magnetometer",
    "create_hmc5883l_magnetometers",
    "create_intrepid_mainboard_gyros",
    "create_micromag3_magnetometers",
    "create_Clydespace_3U_array",
    "create_hamamatsu_s3931_sun_sensors",
    "create_nano_iss60_sun_sensors",
    "create_osram_sfh2430_sun_sensors",
    "create_bct_nst",
    "create_terma_t1",
    "create_generic_star_tracker",
    "create_bct_nst_quaternion",
    "create_generic_star_tracker_quaternion",
    "create_generic_earth_horizon",
    "create_irst_horizon_sensor",
    "create_pumpkinspace_GPSRM1",
]
