//! Dynamics prediction for a simulated augmented filter. Parameter changes
//! belong to one interval only. The persistent model keeps its input history.

use super::augmented_attitude_mekf::{
    build_inertia, clamp_inertia_augmented, identity_dyn, matmul_dyn, matmul_nt_dyn, sym_dyn,
    AugmentedMeta, AugmentedRuntimeState,
};
use super::augmented_attitude_srukf::{predicted_factor, retain_factor, take_factor};
use super::augmented_attitude_ukf::{
    cholesky_psd_dyn, predicted_covariance, propagated_statistics,
    sigma_points_from_factor_augmented,
};
use super::base::Mat6;
use super::process_model::{
    acceleration_noise, discrete_noise, error_jacobians, error_transition, held_command_noise,
    inverse3, parameter_rate_jacobian, propagate, rates, ErrorTransition, ProcessInputs,
    ProcessModel, RESIDUAL_DIPOLE, THRUSTER,
};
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

    /// Noise of the sigma-point filters: `discrete_noise` of the six-state
    /// error at the prior mean (Van Loan acceleration noise plus the held
    /// command noise through the exact command columns of the prior mean's
    /// RK4 step, with its parameters), then an independent random walk per
    /// parameter.
    fn noise(&mut self, s: &AugmentedRuntimeState, dt: f64) -> Result<Vec<f64>, &'static str> {
        self.set_parameters(&s.aug_state)?;
        let qd = discrete_noise(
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
            noise[(6 + j) * n + 6 + j] = psd * dt;
        }
        Ok(noise)
    }

    /// The exact derivative of the RK4 step with the parameters `state`
    /// ([`error_transition`]), including the parameter columns.
    pub(crate) fn transition(
        &mut self,
        q: [f64; 4],
        w: [f64; 3],
        state: &[f64],
        dt: f64,
    ) -> Result<ErrorTransition, &'static str> {
        self.set_parameters(state)?;
        error_transition(
            q,
            w,
            &self.model,
            &self.inputs,
            dt,
            Some(&self.meta),
            state.len(),
        )
    }

    /// Mean of [`propagate`] with the parameters `state` and `steps`
    /// substeps (0: from `w`).
    // Used by the subsystem crate's bindings, not by the simulation.
    #[allow(dead_code)]
    pub(crate) fn propagate_with(
        &mut self,
        q: [f64; 4],
        w: [f64; 3],
        state: &[f64],
        dt: f64,
        steps: usize,
    ) -> Result<([f64; 4], [f64; 3]), &'static str> {
        self.set_parameters(state)?;
        let n = if steps > 0 {
            steps
        } else {
            super::process_model::substeps(w, dt)
        };
        super::process_model::propagate_steps(q, w, &self.model, &self.inputs, dt, n)
    }

    /// The model and inputs as last substituted.
    #[allow(dead_code)]
    pub(crate) fn substituted(&self) -> (&ProcessModel, &ProcessInputs) {
        (&self.model, &self.inputs)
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

    /// `d acceleration / d state`, 3 x n row-major:
    /// [`parameter_rate_jacobian`] at the step start.
    // Used by the subsystem crate's bindings, not by the simulation.
    #[allow(dead_code)]
    pub(crate) fn parameter_jacobian(
        &mut self,
        q: [f64; 4],
        w: [f64; 3],
        state: &[f64],
    ) -> Result<Vec<f64>, &'static str> {
        self.set_parameters(state)?;
        let wdot = if self.meta.estimate_inertia {
            rates(q, w, &self.inputs.momentum, &self.model, &self.inputs, 0.)?.0
        } else {
            [0.; 3]
        };
        parameter_rate_jacobian(
            q,
            w,
            wdot,
            &self.model,
            &self.inputs,
            0.,
            &self.meta,
            state.len(),
        )
    }

    /// The mean, the exact RK4 transition with the parameter columns (zero
    /// for sensor biases, identity for the parameters), the Van Loan
    /// acceleration noise plus the held command noise through the exact
    /// command columns, and a random walk per parameter.
    pub(crate) fn predict_mekf(
        mut self,
        s: &mut AugmentedRuntimeState,
        dt: f64,
    ) -> Result<(), &'static str> {
        let t = self.transition(s.quaternion, s.rate, &s.aug_state, dt)?;
        let qd = acceleration_noise(
            s.quaternion,
            s.rate,
            s.acceleration_psd,
            &self.model,
            &self.inputs,
            dt,
        )?;
        let held = held_command_noise(&t.gamma, 6, &self.model);
        let n = s.n_total;
        let m = s.aug_state.len();
        let mut phi = identity_dyn(n);
        let mut noise = vec![0.; n * n];
        for i in 0..6 {
            phi[i * n..i * n + 6].copy_from_slice(&t.phi[i]);
            phi[i * n + 6..(i + 1) * n].copy_from_slice(&t.parameters[i * m..(i + 1) * m]);
            for j in 0..6 {
                noise[i * n + j] = qd[i][j] + held[i * 6 + j];
            }
        }
        for (j, psd) in s.aug_psd.iter().enumerate() {
            noise[(6 + j) * n + 6 + j] = psd * dt;
        }
        let (q, w) = (t.quaternion, t.rate);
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
        self,
        s: &mut AugmentedRuntimeState,
        dt: f64,
        tuning: [f64; 3],
        square_root: bool,
    ) -> Result<(), &'static str> {
        self.predict_with_factor(s, dt, tuning, square_root.then_some(&mut Vec::new()))
    }

    pub(crate) fn predict_with_factor(
        mut self,
        s: &mut AugmentedRuntimeState,
        dt: f64,
        [alpha, beta, kappa]: [f64; 3],
        mut live: Option<&mut Vec<f64>>,
    ) -> Result<(), &'static str> {
        let n = s.n_total;
        let factor = match live.as_deref_mut() {
            Some(cache) => take_factor(cache, &s.covariance, n)?,
            None => cholesky_psd_dyn(&s.covariance, n)?,
        };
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
        let noise = self.noise(s, dt)?;
        for k in 0..pts.w_m.len() {
            clamp_inertia_augmented(&mut pts.aug_pts[k], &self.meta);
            self.set_parameters(&pts.aug_pts[k])?;
            (pts.q_pts[k], pts.w_pts[k]) =
                propagate(pts.q_pts[k], pts.w_pts[k], &self.model, &self.inputs, dt)?;
        }
        let (q, w, state, deviations) =
            propagated_statistics(&pts.q_pts, &pts.w_pts, &pts.aug_pts, &pts.w_m, &self.meta);
        let covariance = if let Some(cache) = live {
            let factor = predicted_factor(&deviations, &pts.w_c, &noise, n)?;
            let p = sym_dyn(&matmul_nt_dyn(&factor, n, n, &factor, n), n);
            retain_factor(cache, factor, &p, n);
            p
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
