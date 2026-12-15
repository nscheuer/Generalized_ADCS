use super::matrix_exponential::{matrix_exponential, van_loan_discretize, zero_order_hold_noise};

fn near(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (k, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance,
            "entry {k}: {a} != {e} (tol {tolerance})"
        );
    }
}

/// Fine-step reference: integrate dPhi/ds = F Phi by RK4 with step h and
/// accumulate int_0^dt Phi Qc Phi^T ds and int_0^dt Phi B ds by the trapezoid
/// rule. Independent of the Pade code.
fn reference_integrals(
    f: &[f64],
    qc: &[f64],
    b: &[f64],
    n: usize,
    m: usize,
    dt: f64,
    steps: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let h = dt / steps as f64;
    let mul = |a: &[f64], c: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] = (0..n).map(|k| a[i * n + k] * c[k * n + j]).sum();
            }
        }
        out
    };
    let integrand_q = |phi: &[f64]| -> Vec<f64> {
        let pq = mul(phi, qc);
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] = (0..n).map(|k| pq[i * n + k] * phi[j * n + k]).sum();
            }
        }
        out
    };
    let integrand_b = |phi: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n * m];
        for i in 0..n {
            for j in 0..m {
                out[i * m + j] = (0..n).map(|k| phi[i * n + k] * b[k * m + j]).sum();
            }
        }
        out
    };
    let mut phi = vec![0.0; n * n];
    for i in 0..n {
        phi[i * n + i] = 1.0;
    }
    let mut q_int = vec![0.0; n * n];
    let mut g_int = vec![0.0; n * m];
    let mut prev_q = integrand_q(&phi);
    let mut prev_g = integrand_b(&phi);
    for _ in 0..steps {
        let k1 = mul(f, &phi);
        let t: Vec<f64> = (0..n * n).map(|i| phi[i] + 0.5 * h * k1[i]).collect();
        let k2 = mul(f, &t);
        let t: Vec<f64> = (0..n * n).map(|i| phi[i] + 0.5 * h * k2[i]).collect();
        let k3 = mul(f, &t);
        let t: Vec<f64> = (0..n * n).map(|i| phi[i] + h * k3[i]).collect();
        let k4 = mul(f, &t);
        for i in 0..n * n {
            phi[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        let next_q = integrand_q(&phi);
        let next_g = integrand_b(&phi);
        for i in 0..n * n {
            q_int[i] += 0.5 * h * (prev_q[i] + next_q[i]);
        }
        for i in 0..n * m {
            g_int[i] += 0.5 * h * (prev_g[i] + next_g[i]);
        }
        prev_q = next_q;
        prev_g = next_g;
    }
    (phi, q_int, g_int)
}

#[test]
fn skew_exponential_matches_rodrigues_formula() {
    let v: [f64; 3] = [0.3, -1.1, 0.7];
    let theta = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let k = [0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0];
    let mut k2 = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            k2[i * 3 + j] = (0..3).map(|l| k[i * 3 + l] * k[l * 3 + j]).sum();
        }
    }
    let a = theta.sin() / theta;
    let c = (1.0 - theta.cos()) / (theta * theta);
    let expected: Vec<f64> = (0..9)
        .map(|i| (if i % 4 == 0 { 1.0 } else { 0.0 }) + a * k[i] + c * k2[i])
        .collect();
    near(&matrix_exponential(&k, 3).unwrap(), &expected, 1e-14);
}

#[test]
fn nilpotent_exponential_is_its_finite_series() {
    // Strictly upper triangular N: exp(N) = I + N + N^2/2 + N^3/6.
    let n = [
        0.0, 2.0, -1.0, 3.0, //
        0.0, 0.0, 4.0, 0.5, //
        0.0, 0.0, 0.0, -2.0, //
        0.0, 0.0, 0.0, 0.0,
    ];
    // N^2 has (0,2) = 8, (0,3) = 3, (1,3) = -8; N^3 has (0,3) = -16.
    let expected = [
        1.0, 2.0, -1.0 + 8.0 / 2.0, 3.0 + 3.0 / 2.0 - 16.0 / 6.0, //
        0.0, 1.0, 4.0, 0.5 - 8.0 / 2.0, //
        0.0, 0.0, 1.0, -2.0, //
        0.0, 0.0, 0.0, 1.0,
    ];
    near(&matrix_exponential(&n, 4).unwrap(), &expected, 1e-13);
}

#[test]
fn scaling_and_squaring_handles_large_norms() {
    // Diagonal entries above theta_13 force squarings; exp acts entrywise.
    let d = [12.0, 0.0, 0.0, 0.0, -30.0, 0.0, 0.0, 0.0, 0.5];
    let e = matrix_exponential(&d, 3).unwrap();
    assert!((e[0] / 12.0_f64.exp() - 1.0).abs() < 1e-13);
    assert!((e[4] / (-30.0_f64).exp() - 1.0).abs() < 1e-12);
    assert!((e[8] - 0.5_f64.exp()).abs() < 1e-14);
    assert!(matrix_exponential(&[f64::NAN], 1).is_err());
}

#[test]
fn van_loan_double_integrator_matches_closed_form() {
    let (dt, q) = (3.0, 2e-4);
    let f = [0.0, 1.0, 0.0, 0.0];
    let qc = [0.0, 0.0, 0.0, q];
    let (phi, qd) = van_loan_discretize(&f, &qc, 2, dt).unwrap();
    near(&phi, &[1.0, dt, 0.0, 1.0], 1e-15);
    let expected = [
        q * dt.powi(3) / 3.0,
        q * dt * dt / 2.0,
        q * dt * dt / 2.0,
        q * dt,
    ];
    near(&qd, &expected, 1e-17);
}

#[test]
fn van_loan_and_held_input_match_fine_step_integrals() {
    // A rotating, damped 4-state system with two inputs.
    let f = [
        -0.05, 0.4, -1.0, 0.0, //
        -0.4, -0.05, 0.0, -1.0, //
        0.0, 0.0, -0.02, 0.15, //
        0.0, 0.0, -0.15, -0.02,
    ];
    let qc = [
        1e-6, 0.0, 0.0, 0.0, //
        0.0, 2e-6, 0.0, 0.0, //
        0.0, 0.0, 3e-5, 1e-5, //
        0.0, 0.0, 1e-5, 4e-5,
    ];
    let b = [0.0, 0.0, 0.0, 0.0, 0.7, -0.2, 0.1, 0.9];
    let qu = [4e-4, 0.0, 0.0, 9e-4];
    let dt = 5.0;
    let (phi_ref, q_ref, g_ref) = reference_integrals(&f, &qc, &b, 4, 2, dt, 200_000);
    let (phi, qd) = van_loan_discretize(&f, &qc, 4, dt).unwrap();
    near(&phi, &phi_ref, 1e-12);
    let scale = q_ref.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
    near(&qd, &q_ref, 1e-9 * scale);
    let held = zero_order_hold_noise(&f, &b, &qu, 4, 2, dt).unwrap();
    let mut expected = [0.0; 16];
    for i in 0..4 {
        for j in 0..4 {
            expected[i * 4 + j] = (0..2)
                .map(|k| g_ref[i * 2 + k] * qu[k * 2 + k] * g_ref[j * 2 + k])
                .sum();
        }
    }
    let scale = expected.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
    near(&held, &expected, 1e-9 * scale);
    assert_eq!(
        zero_order_hold_noise(&f, &b, &[0.0; 4], 4, 2, dt).unwrap(),
        vec![0.0; 16]
    );
}
