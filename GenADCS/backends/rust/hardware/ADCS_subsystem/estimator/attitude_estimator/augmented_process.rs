//! Dynamics prediction for a simulated augmented filter. Parameter changes
//! belong to one interval only. The persistent model keeps its input history.

use super::augmented_attitude_mekf::{
    build_inertia, clamp_inertia_augmented, identity_dyn, matmul_dyn, matmul_nt_dyn, sym_dyn,
    AugmentedMeta, AugmentedRuntimeState,
};
use super::augmented_attitude_srukf::predicted_factor;
use super::augmented_attitude_ukf::{
    cholesky_psd_dyn, predicted_covariance, propagated_statistics,
    sigma_points_from_factor_augmented,
};
use super::base::Mat6;
use super::process_model::{
    dcm, discrete_noise, error_jacobians, interp, inverse3, norm3, propagate, rates, scale3,
    ProcessInputs, ProcessModel, GRAVITY_GRADIENT, RESIDUAL_DIPOLE, THRUSTER,
};
use math_native::matrix_exponential::matrix_exponential;
use math_native::{cross3, mv3 as mul3v, skew3 as skew};
use std::borrow::Cow;

pub(crate) struct AugmentedProcess<'a> {
    model: Cow<'a, ProcessModel>,
    inputs: ProcessInputs,
    meta: AugmentedMeta,
    known_torque: [f64; 3],
}

impl<'a> AugmentedProcess<'a> {
    pub(crate) fn new(model: &'a ProcessModel, inputs: ProcessInputs, meta: AugmentedMeta) -> Self {
        let known_torque = std::array::from_fn(|i| inputs.end[14 + i]);
        Self {
            model: Cow::Borrowed(model),
            inputs,
            meta,
            known_torque,
        }
    }

    /// Estimating the dipole switches its torque on, as the simulation does.
    fn set_parameters(&mut self, state: &[f64]) -> Result<(), &'static str> {
        let meta = self.meta;
        if meta.estimate_inertia {
            let model = self.model.to_mut();
            model.inertia = build_inertia(&state[meta.idx_inertia..]);
            let mut bus = model.inertia;
            for (axis, &jr) in model.wheel_axes.iter().zip(&model.wheel_inertias) {
                for r in 0..3 {
                    for c in 0..3 {
                        bus[r][c] -= jr * axis[r] * axis[c];
                    }
                }
            }
            model.inverse_bus = inverse3(bus)
                .filter(|a| a.iter().flatten().all(|v| v.is_finite()))
                .ok_or("singular estimated inertia during prediction")?;
        }
        if meta.estimate_residual_dipole {
            let model = self.model.to_mut();
            model.flags |= RESIDUAL_DIPOLE;
            model
                .dipole
                .copy_from_slice(&state[meta.idx_dipole..meta.idx_dipole + 3]);
        }
        if meta.estimate_external_torque {
            self.model.to_mut().flags |= THRUSTER;
            for i in 0..3 {
                self.inputs.end[14 + i] = self.known_torque[i] + state[meta.idx_torque + i];
            }
        }
        Ok(())
    }

    /// Discretize the six-state process once at the prior mean. Each
    /// additional parameter has an independent random walk.
    fn noise(
        &mut self,
        s: &AugmentedRuntimeState,
        dt: f64,
    ) -> Result<(Mat6, Vec<f64>), &'static str> {
        self.set_parameters(&s.aug_state)?;
        let (phi, qd) = discrete_noise(
            s.quaternion,
            s.rate,
            s.acceleration_psd,
            &self.model,
            &self.inputs,
            dt,
        )?;
        let n = s.n_total;
        let mut noise = vec![0.; n * n];
        for i in 0..6 {
            noise[i * n..i * n + 6].copy_from_slice(&qd[i]);
        }
        for (j, psd) in s.aug_psd.iter().enumerate() {
            noise[(6 + j) * (n + 1)] = psd * dt;
        }
        Ok((phi, noise))
    }

    /// Continuous left-error Jacobians of the model as last substituted.
    // Used by the subsystem crate's bindings, not by the simulation.
    #[allow(dead_code)]
    pub(crate) fn error_jacobians(
        &self,
        q: [f64; 4],
        w: [f64; 3],
    ) -> Result<(Mat6, Vec<f64>), &'static str> {
        error_jacobians(q, w, &self.model, &self.inputs)
    }

    /// Angular acceleration at the step start with the parameters `state`.
    #[allow(dead_code)]
    pub(crate) fn acceleration(
        &mut self,
        q: [f64; 4],
        w: [f64; 3],
        state: &[f64],
    ) -> Result<[f64; 3], &'static str> {
        self.set_parameters(state)?;
        Ok(rates(q, w, &self.inputs.momentum, &self.model, &self.inputs, 0.)?.0)
    }

    /// `d acceleration / d state`, 3 x n row-major. With
    /// `wdot = M (tau - w x (J w + sum a_i h_i))`, `M` the inverse of the bus
    /// inertia `J - sum J_i a_i a_i^T` (rebuilt from the estimated `J` when the
    /// inertia is estimated, so `dM^-1/dp_k = E_k`), `E_k = dJ/dp_k`: inertia
    /// `M (-E_k wdot - w x E_k w + k r_b x E_k r_b)`, the last term only with
    /// gravity gradient (`k = 3 mu / r^3`); residual dipole `-M [B_b]x` when
    /// the field is defined; external torque `M`; sensor biases zero.
    pub(crate) fn parameter_jacobian(
        &mut self,
        q: [f64; 4],
        w: [f64; 3],
        state: &[f64],
    ) -> Result<Vec<f64>, &'static str> {
        self.set_parameters(state)?;
        let n = state.len();
        let meta = self.meta;
        let model = &self.model;
        let inputs = &self.inputs;
        let inverse = model.inverse_bus;
        let rot = dcm(q);
        let mut columns = vec![0.; 3 * n];
        let mut set = |column: usize, value: [f64; 3]| {
            for i in 0..3 {
                columns[i * n + column] = value[i];
            }
        };
        if meta.estimate_inertia {
            let (wdot, _) = rates(q, w, &inputs.momentum, model, inputs, 0.)?;
            let gravity = model.flags & GRAVITY_GRADIENT != 0;
            let (mut radial, mut scale) = ([0.; 3], 0.);
            if gravity {
                let position = interp(&inputs.start, &inputs.end, 0, 0.);
                let r = norm3(position);
                if r == 0. {
                    return Err("gravity gradient is undefined at the body's centre");
                }
                radial = mul3v(rot, scale3(position, 1. / r));
                scale = 3. * model.mu / r.powi(3);
            }
            for k in 0..6 {
                let mut unit = [0.; 6];
                unit[k] = 1.;
                let basis = build_inertia(&unit);
                let ew = mul3v(basis, wdot);
                let gyro = cross3(w, mul3v(basis, w));
                let mut term: [f64; 3] = std::array::from_fn(|i| -ew[i] - gyro[i]);
                if gravity {
                    let gg = cross3(radial, mul3v(basis, radial));
                    for i in 0..3 {
                        term[i] += scale * gg[i];
                    }
                }
                set(meta.idx_inertia + k, mul3v(inverse, term));
            }
        }
        if meta.estimate_residual_dipole {
            let field = interp(&inputs.start, &inputs.end, 6, 0.);
            if field.iter().all(|x| x.is_finite()) {
                let block = skew(mul3v(rot, field));
                for j in 0..3 {
                    let column = mul3v(inverse, [block[0][j], block[1][j], block[2][j]]);
                    set(meta.idx_dipole + j, column.map(|x| -x));
                }
            }
        }
        if meta.estimate_external_torque {
            for j in 0..3 {
                set(
                    meta.idx_torque + j,
                    [inverse[0][j], inverse[1][j], inverse[2][j]],
                );
            }
        }
        Ok(columns)
    }

    /// Compute the cross columns of exp(F dt) only for the physical states.
    /// Sensor biases never drive angular acceleration.
    fn fill_parameter_columns(
        &mut self,
        s: &AugmentedRuntimeState,
        dt: f64,
        phi: &mut [f64],
    ) -> Result<(), &'static str> {
        let (q, w) = (s.quaternion, s.rate);
        let n = s.n_total;
        let b = self.meta.n_bias;
        let columns = self.parameter_jacobian(q, w, &s.aug_state)?;
        let (f6, _) = error_jacobians(q, w, &self.model, &self.inputs)?;
        let mut f = vec![0.; n * n];
        for i in 0..6 {
            f[i * n..i * n + 6].copy_from_slice(&f6[i]);
        }
        let m = s.aug_state.len();
        for i in 0..3 {
            f[(i + 3) * n + 6..(i + 4) * n].copy_from_slice(&columns[i * m..(i + 1) * m]);
        }
        for element in &mut f {
            *element *= dt;
        }
        let exponential = matrix_exponential(&f, n)?;
        for i in 0..6 {
            let columns = i * n + 6 + b..(i + 1) * n;
            phi[columns.clone()].copy_from_slice(&exponential[columns]);
        }
        Ok(())
    }

    pub(crate) fn predict_mekf(
        mut self,
        s: &mut AugmentedRuntimeState,
        dt: f64,
    ) -> Result<(), &'static str> {
        let (phi6, mut noise) = self.noise(s, dt)?;
        let (q, w) = propagate(s.quaternion, s.rate, &self.model, &self.inputs, dt)?;
        let n = s.n_total;
        let mut phi = identity_dyn(n);
        for i in 0..6 {
            phi[i * n..i * n + 6].copy_from_slice(&phi6[i]);
        }
        if self.meta.n_bias < self.meta.n_aug {
            self.fill_parameter_columns(s, dt, &mut phi)?;
        }
        let phi_p = matmul_dyn(&phi, n, n, &s.covariance, n);
        let covariance = matmul_nt_dyn(&phi_p, n, n, &phi, n);
        for (v, p) in noise.iter_mut().zip(covariance) {
            *v += p;
        }
        s.quaternion = q;
        s.rate = w;
        s.covariance = sym_dyn(&noise, n);
        Ok(())
    }

    /// The two UKFs share their sigma points and mean, and each uses its
    /// own covariance update, including the SRUKF's QR and signed rank-one step.
    pub(crate) fn predict_ukf(
        mut self,
        s: &mut AugmentedRuntimeState,
        dt: f64,
        [alpha, beta, kappa]: [f64; 3],
        square_root: bool,
    ) -> Result<(), &'static str> {
        let n = s.n_total;
        let factor = cholesky_psd_dyn(&s.covariance, n)?;
        let mut pts = sigma_points_from_factor_augmented(
            s.quaternion,
            s.rate,
            &s.aug_state,
            &factor,
            n,
            alpha,
            beta,
            kappa,
        )?;
        let (_, noise) = self.noise(s, dt)?;
        for k in 0..pts.w_m.len() {
            clamp_inertia_augmented(&mut pts.aug_pts[k], &self.meta);
            self.set_parameters(&pts.aug_pts[k])?;
            (pts.q_pts[k], pts.w_pts[k]) =
                propagate(pts.q_pts[k], pts.w_pts[k], &self.model, &self.inputs, dt)?;
        }
        let (q, w, state, deviations) =
            propagated_statistics(&pts.q_pts, &pts.w_pts, &pts.aug_pts, &pts.w_m, &self.meta);
        let covariance = if square_root {
            let factor = predicted_factor(&deviations, &pts.w_c, &noise, n)?;
            sym_dyn(&matmul_nt_dyn(&factor, n, n, &factor, n), n)
        } else {
            predicted_covariance(&deviations, &pts.w_c, noise, n)
        };
        s.quaternion = q;
        s.rate = w;
        s.aug_state = state;
        s.covariance = covariance;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // This file is compiled into two crates; `super::super` is the module
    // that holds `process_model` in both.
    use super::super::process_model::ENVIRONMENT_SIZE;

    #[test]
    fn estimate_inertia_wheel_command_vs_observed_impulse() {
        let state = [0.05, 0.06, 0.07, 0.0, 0.0, 0.0];
        let meta = AugmentedMeta {
            n_bias: 0,
            n_aug: 6,
            estimate_inertia: true,
            idx_inertia: 0,
            estimate_residual_dipole: false,
            idx_dipole: 0,
            estimate_external_torque: false,
            idx_torque: 0,
        };
        let mut env = [f64::NAN; ENVIRONMENT_SIZE];
        env[14] = 0.0;
        env[15] = 0.0;
        env[16] = 0.0;
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let expected = 0.001 / (0.05 - 0.003);

        let model_raw = ProcessModel::new(
            0,
            id,
            vec![[1.0, 0.0, 0.0]],
            vec![0.003],
            Vec::new(),
            &[0.0],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            [0.0; 3],
            3.986_004_415e14,
        )
        .unwrap();
        let inputs_raw = ProcessInputs {
            commands: vec![0.001],
            momentum: vec![0.0],
            start: env,
            end: env,
        };
        let mut proc_raw = AugmentedProcess::new(&model_raw, inputs_raw, meta);
        proc_raw.set_parameters(&state).unwrap();
        let (_, w_raw) = propagate(
            [1.0, 0.0, 0.0, 0.0],
            [0.0; 3],
            &proc_raw.model,
            &proc_raw.inputs,
            1.0,
        )
        .unwrap();
        assert!((w_raw[0] - expected).abs() < 1e-13);
        assert!(w_raw[1].abs() < 1e-13);
        assert!(w_raw[2].abs() < 1e-13);

        let model_imp = ProcessModel::new(
            0,
            id,
            vec![[1.0, 0.0, 0.0]],
            vec![0.0],
            Vec::new(),
            &[0.0],
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            [0.0; 3],
            3.986_004_415e14,
        )
        .unwrap();
        let inputs_imp = ProcessInputs {
            commands: vec![0.001 * 50.0 / 47.0],
            momentum: vec![0.0],
            start: env,
            end: env,
        };
        let mut proc_imp = AugmentedProcess::new(&model_imp, inputs_imp, meta);
        proc_imp.set_parameters(&state).unwrap();
        let (_, w_imp) = propagate(
            [1.0, 0.0, 0.0, 0.0],
            [0.0; 3],
            &proc_imp.model,
            &proc_imp.inputs,
            1.0,
        )
        .unwrap();
        assert!((w_imp[0] - expected).abs() < 1e-13);
    }
}
