//! Per-object Philox state for standalone sensor calls. Simulation samplers
//! use their own run seed, tick and sensor index instead.
use std::sync::atomic::{AtomicU64, Ordering};

// Stable standalone Philox stream words, shared with Python and C++.
// The high bit selects the corresponding bias walk.
pub(super) const GYROSCOPE: u32 = 0x4000_0100;
pub(super) const MAGNETOMETER: u32 = 0x4000_0101;
pub(super) const AUTONOMOUS_STAR_TRACKER: u32 = 0x4000_0102;
pub(super) const COARSE_SUN_SENSOR: u32 = 0x4000_0103;
pub(super) const FINE_SUN_SENSOR: u32 = 0x4000_0104;
pub(super) const FINE_EARTH_SENSOR: u32 = 0x4000_0105;
pub(super) const GNSS: u32 = 0x4000_0106;
pub(super) const ACCELEROMETER: u32 = 0x4000_0107;

#[derive(Debug)]
pub(super) struct NoiseStream {
    pub(super) seed: u64,
    measurement: u32,
    tick: AtomicU64,
}

impl NoiseStream {
    pub(super) fn new(measurement: u32) -> Self {
        Self {
            seed: 0,
            measurement,
            tick: AtomicU64::new(0),
        }
    }

    pub(super) fn bias_key(&self) -> (u64, u32) {
        (self.seed, self.measurement | bias_native::bias::BIAS_STREAM)
    }

    pub(super) fn reset(&mut self, seed: u64) {
        self.seed = seed;
        *self.tick.get_mut() = 0;
    }

    pub(super) fn next<const N: usize>(&self) -> [f64; N] {
        let tick = self.tick.fetch_add(1, Ordering::Relaxed);
        let values = philox_native::philox::standard_normals(self.seed, tick, self.measurement, N);
        std::array::from_fn(|i| values[i])
    }
}

// Clones replay the same next draw but subsequently advance independently.
impl Clone for NoiseStream {
    fn clone(&self) -> Self {
        Self {
            seed: self.seed,
            measurement: self.measurement,
            tick: AtomicU64::new(self.tick.load(Ordering::Relaxed)),
        }
    }
}

// Sensor equality compares configuration, independent of how often it was read.
impl PartialEq for NoiseStream {
    fn eq(&self, other: &Self) -> bool {
        self.seed == other.seed && self.measurement == other.measurement
    }
}
