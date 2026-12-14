use std::ops::Range;

#[allow(dead_code)] // Only the tolerance is needed when selecting output rows.
#[path = "helpers/math/time/time_grid.rs"]
mod time_grid;

/// Whole step count `k` of a time that ends step `k` of size `dt`.
///
/// Use the same tolerance as the solver to exclude a partial final step.
fn whole_step(time: f64, dt: f64) -> Option<i64> {
    let step = (time / dt).round();
    ((time - step * dt).abs() <= time_grid::GRID_RTOL * time.abs()).then_some(step as i64)
}

/// Indices of the rows that end a whole step `k` with `k % every == 0`.
///
/// `k = round(t / dt)` is an integer, so the selection keeps its resolution on
/// long runs.
pub fn recorded_rows(times: &[f64], dt: f64, every: usize) -> Result<Vec<usize>, &'static str> {
    if !dt.is_finite() || dt <= 0.0 || every == 0 {
        return Err("dt must be positive and every a positive integer");
    }
    Ok(times
        .iter()
        .enumerate()
        .filter(|(_, &time)| whole_step(time, dt).is_some_and(|step| step % every as i64 == 0))
        .map(|(row, _)| row)
        .collect())
}

/// A validated sampled trajectory in seconds and state-vector rows.
#[derive(Clone, Debug, PartialEq)]
pub struct SimulationTrajectory {
    pub times: Vec<f64>,
    pub states: Vec<Vec<f64>>,
    pub state_width: usize,
}

impl SimulationTrajectory {
    /// Validate a trajectory returned by a propagator.
    pub fn new(times: Vec<f64>, states: Vec<Vec<f64>>) -> Result<Self, &'static str> {
        if times.is_empty() || states.is_empty() || times.len() != states.len() {
            return Err("trajectory must contain matching non-empty times and states");
        }
        let state_width = states[0].len();
        if state_width < 13 || states.iter().any(|state| state.len() != state_width) {
            return Err("state vectors must have a consistent width of at least 13");
        }
        if times.iter().any(|time| !time.is_finite()) {
            return Err("trajectory times must be finite");
        }
        Ok(Self {
            times,
            states,
            state_width,
        })
    }

    /// Select the rows that belong in the requested fixed sampling interval.
    pub fn sampled_range(&self, interval: f64) -> Result<Range<usize>, &'static str> {
        if !interval.is_finite() || interval <= 0.0 {
            return Err("sampling interval must be finite and positive");
        }
        let last_time = *self.times.last().expect("validated non-empty times");
        let end = if whole_step(last_time, interval).is_some() {
            self.times.len()
        } else {
            self.times.len() - 1
        };
        Ok(0..end)
    }
}

#[cfg(test)]
mod tests {
    use super::{recorded_rows, SimulationTrajectory};

    fn state() -> Vec<f64> {
        vec![0.0; 13]
    }

    #[test]
    fn validates_dimensions_and_selects_aligned_samples() {
        let trajectory =
            SimulationTrajectory::new(vec![0.0, 1.0, 2.0], vec![state(), state(), state()])
                .unwrap();

        assert_eq!(trajectory.state_width, 13);
        assert_eq!(trajectory.sampled_range(1.0).unwrap(), 0..3);
    }

    #[test]
    fn excludes_final_off_grid_sample_and_rejects_bad_shapes() {
        let trajectory =
            SimulationTrajectory::new(vec![0.0, 1.0, 2.5], vec![state(), state(), state()])
                .unwrap();

        assert_eq!(trajectory.sampled_range(1.0).unwrap(), 0..2);
        assert!(SimulationTrajectory::new(vec![0.0], vec![vec![0.0; 12]]).is_err());
        assert!(SimulationTrajectory::new(vec![0.0, 1.0], vec![state()]).is_err());
        assert!(trajectory.sampled_range(0.0).is_err());
    }

    // Expected rows below come from integer arithmetic on the step index:
    // a run of `steps` steps recorded every `every` steps has rows at steps
    // 0, every, 2 * every, ... and so `steps / every + 1` of them.

    #[test]
    fn keeps_every_row_of_a_twelve_day_run() {
        // 1,060,000 s at dt = 0.1 s. RK4 rows end at step * dt.
        let (dt, steps) = (0.1, 10_600_000_usize);
        let times: Vec<f64> = (0..=steps).map(|step| step as f64 * dt).collect();

        let rows = recorded_rows(&times, dt, 1).unwrap();
        assert_eq!(rows.len(), steps + 1);
        assert!(rows.iter().enumerate().all(|(i, &row)| row == i));

        let rows = recorded_rows(&times, dt, 4).unwrap();
        assert_eq!(rows.len(), steps / 4 + 1);
        assert!(rows.iter().enumerate().all(|(i, &row)| row == 4 * i));
    }

    #[test]
    fn keeps_adaptive_stops_that_are_an_ulp_off_the_step_time() {
        // A supplied trajectory can use stop * (3 * dt) instead of (3 * stop) * dt.
        let (dt, stops) = (0.1, 3_540_000_usize);
        let interval = 3.0 * dt;
        let times: Vec<f64> = (0..=stops).map(|stop| stop as f64 * interval).collect();
        assert!(times
            .iter()
            .enumerate()
            .any(|(stop, &time)| time != (3 * stop) as f64 * dt));

        assert_eq!(recorded_rows(&times, dt, 3).unwrap().len(), stops + 1);
        let rows = recorded_rows(&times, dt, 6).unwrap();
        assert_eq!(rows.len(), stops / 2 + 1);
        assert!(rows.iter().enumerate().all(|(i, &row)| row == 2 * i));
    }

    #[test]
    fn drops_only_a_final_row_off_the_recording_grid() {
        // tf = 1.1 s is not a whole step of dt = 0.25 s.
        let times = [0.0, 0.25, 0.5, 0.75, 1.0, 1.1];
        assert_eq!(recorded_rows(&times, 0.25, 1).unwrap(), [0, 1, 2, 3, 4]);
        assert_eq!(recorded_rows(&times, 0.25, 2).unwrap(), [0, 2, 4]);
        // tf = 1.0 s is step 10 of dt = 0.1 s, which is not a multiple of 3.
        assert_eq!(
            recorded_rows(&[0.0, 0.3, 0.6, 0.9, 1.0], 0.1, 3).unwrap(),
            [0, 1, 2, 3]
        );
        // The final row holds tf itself: 0.3 is step 3 although 3 * 0.1 != 0.3.
        assert_ne!(3.0 * 0.1, 0.3);
        assert_eq!(
            recorded_rows(&[0.0, 0.1, 0.2, 0.3], 0.1, 1).unwrap(),
            [0, 1, 2, 3]
        );
        assert_eq!(recorded_rows(&[], 0.1, 1).unwrap(), Vec::<usize>::new());
    }

    #[test]
    fn rejects_an_invalid_step_or_interval() {
        assert!(recorded_rows(&[0.0], 0.0, 1).is_err());
        assert!(recorded_rows(&[0.0], f64::NAN, 1).is_err());
        assert!(recorded_rows(&[0.0], 0.1, 0).is_err());
    }
}
