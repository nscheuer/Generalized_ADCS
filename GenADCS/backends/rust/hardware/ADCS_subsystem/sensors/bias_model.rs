//! Shared glue between the fixed-size sensors and their bias model.
//!
//! A sensor's own `bias` field is always the current bias value; the model
//! holds the drift rate, random-walk rate, bounds and scale-factor error.
use bias_native::bias::{Bias, BIAS_STREAM};

/// Fixed model for a sensor constructed with a constant bias.
pub fn constant<const N: usize>(bias: [f64; N]) -> Bias {
    Bias::new(
        bias.to_vec(),
        vec![0.0; N],
        vec![f64::NEG_INFINITY; N],
        vec![f64::INFINITY; N],
        vec![N],
    )
    .expect("a constant bias is a valid model")
}

/// Size `model` for an `N`-output sensor (a scalar model is repeated per axis,
/// any other length is an error) and return it with its current value.
pub fn adopt<const N: usize>(model: &Bias, owner: &str) -> Result<(Bias, [f64; N]), String> {
    let owned = model.broadcast_to(N, owner)?;
    let bias = std::array::from_fn(|i| owned.bias[i]);
    Ok((owned, bias))
}

/// Advance `bias` by the model's drift and random walk. Without a draw the
/// model's own Philox stream is used.
pub fn advance<const N: usize>(
    model: &mut Bias,
    bias: &mut [f64; N],
    elapsed_seconds: f64,
    standard_normal_draw: Option<&[f64]>,
) -> Result<(), String> {
    advance_with_key(
        model,
        bias,
        elapsed_seconds,
        standard_normal_draw,
        (0, BIAS_STREAM),
    )
}

/// Use the instrument seed and bias stream without advancing the measurement counter.
pub(super) fn advance_with_key<const N: usize>(
    model: &mut Bias,
    bias: &mut [f64; N],
    elapsed_seconds: f64,
    standard_normal_draw: Option<&[f64]>,
    (seed, stream): (u64, u32),
) -> Result<(), String> {
    model.bias = bias.to_vec();
    match standard_normal_draw {
        Some(draw) => model.advance(elapsed_seconds, draw)?,
        None => model.advance_seeded(elapsed_seconds, seed, stream)?,
    }
    *bias = std::array::from_fn(|i| model.bias[i]);
    Ok(())
}

/// Current bias plus the scale-factor error of the unsaturated ideal value
/// returned by `ideal`, so that the reading is `(1 + f) h + b`.
pub fn effective<const N: usize>(
    model: &Bias,
    bias: [f64; N],
    ideal: impl FnOnce() -> [f64; N],
) -> [f64; N] {
    if model.scale_factor_error.iter().all(|f| *f == 0.0) {
        return bias;
    }
    let value = ideal();
    std::array::from_fn(|i| bias[i] + model.scale_factor_error[i] * value[i])
}
