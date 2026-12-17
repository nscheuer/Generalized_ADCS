//! Fine Sun and fine Earth heads share the same two-axis directional model.

pub type FineSunSensor =
    super::fine_earth_sensor::FineDirectionSensor<{ super::noise_stream::FINE_SUN_SENSOR }>;
