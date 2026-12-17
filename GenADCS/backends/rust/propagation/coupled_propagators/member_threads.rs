//! Threads for the members of a constellation.
use super::IntegrationError;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

/// Counts a worker as finished even if it panics, so the caller never waits forever.
struct Finished<'a>(&'a Mutex<usize>, &'a Condvar);

impl Drop for Finished<'_> {
    fn drop(&mut self) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.1.notify_one();
    }
}

/// Run `step(member, k)` for `k` in `0..steps` of every member, on up to
/// `threads` threads. One thread runs a member from start to end.
///
/// The calling thread waits. It calls `poll(done)` about every 50 ms and once
/// at the end, where `done` counts the finished steps of all members. If
/// `poll` fails, the members stop and its error is returned.
///
/// If members fail, the failure at the earliest step is returned, and the
/// lowest member number wins a tie. That is the failure a loop over time, then
/// members, meets first, so it does not depend on the number of threads.
pub(super) fn run_members<M: Send, E>(
    members: &mut [M],
    steps: usize,
    threads: usize,
    step: impl Fn(&mut M, usize) -> Result<(), String> + Sync,
    mut poll: impl FnMut(usize) -> Result<(), E>,
) -> Result<(), IntegrationError<E>> {
    let count = threads.clamp(1, members.len().max(1));
    // Each slot is locked once, by the thread that runs the member.
    let slots: Vec<Mutex<&mut M>> = members.iter_mut().map(Mutex::new).collect();
    let (next, done, end) = (
        AtomicUsize::new(0),
        AtomicUsize::new(0),
        AtomicUsize::new(steps),
    );
    let failure: Mutex<Option<(usize, usize, String)>> = Mutex::new(None);
    let (finished, finished_one) = (Mutex::new(0usize), Condvar::new());

    let work = || {
        let _finished = Finished(&finished, &finished_one);
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            let Some(slot) = slots.get(index) else { break };
            let mut member = slot.lock().unwrap_or_else(PoisonError::into_inner);
            let mut k = 0;
            while k < end.load(Ordering::Relaxed) {
                if let Err(message) = step(&mut **member, k) {
                    let mut first = failure.lock().unwrap_or_else(PoisonError::into_inner);
                    let earlier = matches!(first.as_ref(), Some(f) if (f.0, f.1) <= (k, index));
                    if !earlier {
                        *first = Some((k, index, message));
                    }
                    // The others still run this step, where a lower member may fail too.
                    end.fetch_min(k + 1, Ordering::Relaxed);
                    break;
                }
                done.fetch_add(1, Ordering::Relaxed);
                k += 1;
            }
        }
    };

    let polled = std::thread::scope(|scope| {
        let mut started = 0;
        for _ in 0..count {
            match std::thread::Builder::new().spawn_scoped(scope, work) {
                Ok(_) => started += 1,
                // The system has no thread left. The ones already running do the work.
                Err(_) if started > 0 => break,
                Err(error) => {
                    return Err(IntegrationError::Native(format!(
                        "cannot start a simulation thread: {error}"
                    )))
                }
            }
        }
        let mut result = Ok(());
        loop {
            let guard = finished.lock().unwrap_or_else(PoisonError::into_inner);
            let (guard, _) = finished_one
                .wait_timeout_while(guard, Duration::from_millis(50), |n| *n < started)
                .unwrap_or_else(PoisonError::into_inner);
            let running = *guard < started;
            drop(guard);
            if result.is_ok() {
                if let Err(error) = poll(done.load(Ordering::Relaxed)) {
                    result = Err(IntegrationError::Callback(error));
                    end.store(0, Ordering::Relaxed);
                }
            }
            if !running {
                return result;
            }
        }
    });
    polled?;
    match failure.into_inner().unwrap_or_else(PoisonError::into_inner) {
        Some((_, _, message)) => Err(IntegrationError::Native(message)),
        None => Ok(()),
    }
}
