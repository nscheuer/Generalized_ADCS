use super::member_threads::run_members;
use super::IntegrationError;

const THREADS: [usize; 5] = [0, 1, 3, 8, 64];

fn quiet(_done: usize) -> Result<(), ()> {
    Ok(())
}

#[test]
fn every_member_takes_every_step_in_order() {
    for threads in THREADS {
        for count in [0, 1, 9] {
            let mut taken = vec![0usize; count];
            let mut last = 0;
            let result = run_members(
                &mut taken,
                1000,
                threads,
                |steps, k| {
                    assert_eq!(*steps, k);
                    *steps += 1;
                    Ok(())
                },
                |done| {
                    assert!(done >= last);
                    last = done;
                    Ok::<(), ()>(())
                },
            );
            assert!(result.is_ok());
            assert_eq!(last, 1000 * count);
            assert!(taken.iter().all(|steps| *steps == 1000));
        }
    }
}

#[test]
fn the_earliest_step_then_the_lowest_member_is_reported() {
    for threads in THREADS {
        for _ in 0..50 {
            let mut members: Vec<usize> = (0..8).collect();
            let result = run_members(
                &mut members,
                1000,
                threads,
                |m, k| match (*m, k) {
                    (1, 700) | (4..=6, 300) => Err(format!("{m} at {k}")),
                    _ => Ok(()),
                },
                quiet,
            );
            assert!(
                matches!(result, Err(IntegrationError::Native(message)) if message == "4 at 300")
            );
        }
    }
}

#[test]
fn a_poll_error_stops_members_that_would_run_on() {
    for threads in THREADS {
        let result = run_members(
            &mut [0usize; 4],
            usize::MAX / 8,
            threads,
            |_, _| Ok(()),
            |_| Err("stop"),
        );
        assert!(matches!(result, Err(IntegrationError::Callback("stop"))));
    }
}
