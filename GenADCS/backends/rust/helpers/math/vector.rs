// For vectors in the same frame, skew(a) times b is the cross product a x b.
// See docs/source/CONVENTIONS.md.

/// Compute the Euclidean (L2) norm of a vector.
pub fn vector_norm(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>().sqrt()
}

/// Normalize a vector, returning a zero vector if the norm is zero.
pub fn vector_normalize(values: &[f64]) -> Vec<f64> {
    let norm = vector_norm(values);
    if norm == 0.0 {
        vec![0.0; values.len()]
    } else {
        values.iter().map(|value| value / norm).collect()
    }
}

/// Normalize a nonzero vector, returning an error if its norm is zero.
pub fn vector_unit(values: &[f64]) -> Result<Vec<f64>, &'static str> {
    let norm = vector_norm(values);
    if norm == 0.0 {
        Err("cannot normalize a zero vector")
    } else {
        Ok(values.iter().map(|value| value / norm).collect())
    }
}

/// Construct the 3x3 skew-symmetric matrix `[v]_x` of a 3D vector.
pub fn vector_skew([x, y, z]: [f64; 3]) -> [[f64; 3]; 3] {
    [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]
}
