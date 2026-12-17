//! Per-object Philox state for standalone sensor calls. Simulation samplers
//! use their own run seed, tick and sensor index instead.
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Default)]
pub(super) struct NoiseStream {
    seed: u64,
    tick: AtomicU64,
}

impl NoiseStream {
    pub(super) fn reset(&mut self, seed: u64) {
        self.seed = seed;
        *self.tick.get_mut() = 0;
    }

    pub(super) fn next<const N: usize>(&self) -> [f64; N] {
        let tick = self.tick.fetch_add(1, Ordering::Relaxed);
        let values = philox_native::philox::standard_normals(self.seed, tick, 0, N);
        std::array::from_fn(|i| values[i])
    }
}

// Clones replay the same next draw but subsequently advance independently.
impl Clone for NoiseStream {
    fn clone(&self) -> Self {
        Self {
            seed: self.seed,
            tick: AtomicU64::new(self.tick.load(Ordering::Relaxed)),
        }
    }
}

// Sensor equality compares configuration, independent of how often it was read.
impl PartialEq for NoiseStream {
    fn eq(&self, other: &Self) -> bool {
        self.seed == other.seed
    }
}
