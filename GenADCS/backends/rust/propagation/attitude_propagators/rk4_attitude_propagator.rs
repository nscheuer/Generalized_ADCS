use super::super::{rk4_with_orbit, Rk4Workspace, Runtime};

/// One RK4 attitude step with the orbit frozen at `y`.
pub(crate) fn attitude_rk4(
    y: &[f64],
    jd: f64,
    dt: f64,
    runtime: &Runtime,
) -> Result<Vec<f64>, String> {
    let mut result = y.to_vec();
    let mut workspace = Rk4Workspace::new(y.len());
    rk4_with_orbit(
        &mut result,
        jd,
        dt,
        runtime,
        &mut workspace,
        |initial, _| {
            Ok(Some((
                [initial[7], initial[8], initial[9]],
                [initial[10], initial[11], initial[12]],
            )))
        },
    )?;
    Ok(result)
}
