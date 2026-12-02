//! Pure-Rust Homogeneous Self-Dual Interior-Point Method (HSD-IPM) for linear-objective
//! symmetric-cone semidefinite programs:
//!
//! ```text
//! minimize    q^T x
//! subject to  A x + s = b,   s in K
//! ```
//! where `K` is a Cartesian product of `Zero`, `Nonnegative`, `RealPsd`, and `HermitianPsd` cones.
use std::fmt;
use std::time::Instant;

use super::cones::{CompositeCone, ConeBlock, ConeSpec, collapse_cones};
use super::csc::CscMatrix;
use super::direct_kkt::DirectLdlKktSolver;

/// Status returned by the native HSD-IPM solver.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IpmStatus {
    #[default]
    Unsolved,
    Solved,
    PrimalInfeasible,
    DualInfeasible,
    AlmostSolved,
    AlmostPrimalInfeasible,
    AlmostDualInfeasible,
    MaxIterations,
    MaxTime,
    NumericalError,
    InsufficientProgress,
}

impl IpmStatus {
    pub(crate) fn is_candidate(self) -> bool {
        matches!(
            self,
            Self::Solved | Self::PrimalInfeasible | Self::DualInfeasible
        )
    }

    pub(crate) fn is_infeasible(self) -> bool {
        matches!(
            self,
            Self::PrimalInfeasible
                | Self::DualInfeasible
                | Self::AlmostPrimalInfeasible
                | Self::AlmostDualInfeasible
        )
    }

    pub(crate) fn is_errored(self) -> bool {
        matches!(self, Self::NumericalError | Self::InsufficientProgress)
    }
}

impl fmt::Display for IpmStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Decision returned by an external candidate validator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateCheck {
    Accept,
    Continue,
    InsufficientProgress,
}

type CandidateProbe<'a> = &'a mut dyn FnMut(&IpmSolution, bool) -> CandidateCheck;

/// Diagnostics about the active reduced KKT linear solver.
#[derive(Debug, Clone, Default)]
pub(crate) struct LinearSolverInfo {
    pub(crate) name: &'static str,
    pub(crate) nnz_l: usize,
}

/// Pluggable reduced KKT linear solver for `[0, A^T; A, -H_s]`.
pub(crate) trait KktSolver: Send + Sync {
    fn update(&mut self, cones: &CompositeCone, settings: &IpmSettings) -> bool;
    fn set_rhs(&mut self, rhs_x: &[f64], rhs_z: &[f64]);
    fn solve(
        &mut self,
        lhs_x: Option<&mut [f64]>,
        lhs_z: Option<&mut [f64]>,
        settings: &IpmSettings,
    ) -> bool;
    fn linear_solver_info(&self) -> LinearSolverInfo;
    fn use_affine_slack_recovery(&self) -> bool {
        false
    }
    /// Krylov (FGMRES) iterations the next solves may spend after iterative
    /// refinement stalls. Solvers without a Krylov stage ignore it.
    fn set_krylov_budget(&mut self, _iterations: usize) {}
    /// Whether the last solve met the refinement tolerance.
    fn last_solve_accurate(&self) -> bool {
        true
    }
}

/// Which IPM solve a KKT solve belongs to; sets its Krylov budget.
///
/// Near the end of a degenerate SDP the factored Schur matrix is too far from
/// the exact one in some directions (it can even need a diagonal shift to
/// factor), and iterative refinement stalls at residuals far above its
/// tolerance. Those residuals enter the step and pile up in the iterate's
/// primal residual along directions later steps can hardly correct. On the b16
/// upper-bound model the stalled solves left the objective 4e-5 off MOSEK's
/// 1e-10 reference with negative eigenvalues in Z.
///
/// Only the solves whose residuals end up in the iterate get the Krylov stage:
/// the constant right-hand side, and the step itself, solved once more as the
/// sum of the combined right-hand side and its accepted correctors when one
/// of those parts missed the tolerance (the step is linear in them). The
/// affine predictor, the combined solve and the correctors only steer the
/// step and keep plain refinement, so the iterates are unchanged wherever
/// refinement converges.
#[derive(Clone, Copy)]
enum SolveKind {
    /// The constant right-hand side `[-q; b]`, which enters every step.
    Constant,
    /// The affine predictor (centering parameter, second-order term).
    Affine,
    /// The combined step and Gondzio correctors, before the final solve.
    Steering,
    /// The combined step plus its accepted correctors as one right-hand side.
    Final,
}

/// FGMRES iterations for the solves that end up in the iterate. With 30 the
/// b16 upper-bound objective is 3.6e-7 (struct basis) / 8.6e-7 (index basis)
/// off MOSEK's 1e-10 reference. In the sweep, 20 left the index basis at
/// 1.8e-6, and 40 gave 6.9e-7 for about 20% more Schur solves.
const KRYLOV_ITERS: usize = 30;

impl SolveKind {
    fn krylov_budget(self) -> usize {
        match self {
            SolveKind::Constant | SolveKind::Final => KRYLOV_ITERS,
            SolveKind::Affine | SolveKind::Steering => 0,
        }
    }
}

/// Configuration for the native HSD-IPM solver.
#[derive(Debug, Clone)]
pub struct IpmSettings {
    pub max_iter: u32,
    pub time_limit: f64,
    pub verbose: bool,
    pub max_step_fraction: f64,
    pub tol_gap_abs: f64,
    pub tol_gap_rel: f64,
    pub tol_feas: f64,
    pub tol_infeas_abs: f64,
    pub tol_infeas_rel: f64,
    pub tol_ktratio: f64,
    pub reduced_tol_gap_abs: f64,
    pub reduced_tol_gap_rel: f64,
    pub reduced_tol_feas: f64,
    pub reduced_tol_infeas_abs: f64,
    pub reduced_tol_infeas_rel: f64,
    pub reduced_tol_ktratio: f64,
    pub equilibrate_enable: bool,
    pub equilibrate_max_iter: u32,
    pub equilibrate_min_scaling: f64,
    pub equilibrate_max_scaling: f64,
    pub min_terminate_step_length: f64,
    pub static_regularization_enable: bool,
    pub static_regularization_constant: f64,
    pub static_regularization_proportional: f64,
    pub dynamic_regularization_enable: bool,
    pub dynamic_regularization_eps: f64,
    pub dynamic_regularization_delta: f64,
    pub iterative_refinement_enable: bool,
    pub iterative_refinement_reltol: f64,
    pub iterative_refinement_abstol: f64,
    pub iterative_refinement_max_iter: u32,
    pub iterative_refinement_stop_ratio: f64,
    pub input_sparse_dropzeros: bool,
    pub max_centrality_correctors: u32,
    /// Step-length increase each Gondzio centrality corrector targets.
    pub centrality_corrector_step: f64,
    /// Gondzio's band `(lo, hi)`, as multiples of the target `sigma * mu`,
    /// outside which a corrector moves a complementarity product.
    pub centrality_corrector_bounds: (f64, f64),
    pub candidate_check_tol: Option<f64>,
}

/// Keep the execution budget separate from the fields of the public settings
/// struct so callers can still construct it with an exhaustive struct literal.
pub(crate) struct ThreadedIpmSettings {
    settings: IpmSettings,
    num_threads: usize,
}

impl IpmSettings {
    pub(crate) fn with_threads(self, num_threads: usize) -> ThreadedIpmSettings {
        ThreadedIpmSettings {
            settings: self,
            num_threads,
        }
    }
}

impl Default for IpmSettings {
    fn default() -> Self {
        Self {
            max_iter: 200,
            time_limit: f64::INFINITY,
            verbose: false,
            max_step_fraction: 0.99,
            tol_gap_abs: 1e-8,
            tol_gap_rel: 1e-8,
            tol_feas: 1e-8,
            tol_infeas_abs: 1e-8,
            tol_infeas_rel: 1e-8,
            tol_ktratio: 1e-6,
            reduced_tol_gap_abs: 5e-5,
            reduced_tol_gap_rel: 5e-5,
            reduced_tol_feas: 1e-4,
            reduced_tol_infeas_abs: 5e-12,
            reduced_tol_infeas_rel: 5e-5,
            reduced_tol_ktratio: 1e-4,
            equilibrate_enable: true,
            equilibrate_max_iter: 10,
            equilibrate_min_scaling: 1e-4,
            equilibrate_max_scaling: 1e4,
            min_terminate_step_length: 1e-4,
            static_regularization_enable: true,
            static_regularization_constant: 1e-8,
            static_regularization_proportional: f64::EPSILON * f64::EPSILON,
            dynamic_regularization_enable: true,
            dynamic_regularization_eps: 1e-13,
            dynamic_regularization_delta: 2e-7,
            iterative_refinement_enable: true,
            iterative_refinement_reltol: 1e-13,
            iterative_refinement_abstol: 1e-12,
            iterative_refinement_max_iter: 10,
            iterative_refinement_stop_ratio: 5.0,
            input_sparse_dropzeros: false,
            max_centrality_correctors: 0,
            centrality_corrector_step: 0.10,
            centrality_corrector_bounds: (0.1, 10.0),
            candidate_check_tol: None,
        }
    }
}

/// Diagonal Ruiz equilibration vectors (linear objective => `c = 1`).
pub(crate) struct Equilibration {
    pub(crate) d: Vec<f64>,
    pub(crate) dinv: Vec<f64>,
    pub(crate) e: Vec<f64>,
    pub(crate) einv: Vec<f64>,
}

impl Equilibration {
    fn new(n: usize, m: usize) -> Self {
        Self {
            d: vec![1.0; n],
            dinv: vec![1.0; n],
            e: vec![1.0; m],
            einv: vec![1.0; m],
        }
    }
}

/// Equilibrated linear-objective conic problem data.
pub(crate) struct ProblemData {
    pub(crate) q: Vec<f64>,
    pub(crate) a: CscMatrix,
    pub(crate) b: Vec<f64>,
    pub(crate) cones: Vec<ConeSpec>,
    pub(crate) n: usize,
    pub(crate) m: usize,
    pub(crate) equilibration: Equilibration,
    normq: f64,
    normb: f64,
}

impl ProblemData {
    pub(crate) fn new(
        q: &[f64],
        a: &CscMatrix,
        b: &[f64],
        cones: &[ConeSpec],
        settings: &IpmSettings,
    ) -> Self {
        let collapsed = collapse_cones(cones);
        let mut a_owned = a.clone();
        if settings.input_sparse_dropzeros {
            a_owned.dropzeros();
        }
        let q_owned = q.to_vec();
        let b_owned = b.to_vec();
        let (m, n) = (a_owned.m, a_owned.n);
        let normq = inf_norm(&q_owned);
        let normb = inf_norm(&b_owned);
        Self {
            q: q_owned,
            a: a_owned,
            b: b_owned,
            cones: collapsed,
            n,
            m,
            equilibration: Equilibration::new(n, m),
            normq,
            normb,
        }
    }

    #[cfg(test)]
    pub(crate) fn equilibrate(&mut self, cones: &CompositeCone, settings: &IpmSettings) {
        self.equilibrate_threaded(cones, settings, 1);
    }

    /// Ruiz equilibration; the passes over `A` run on up to `threads` threads
    /// with the same result as one thread.
    pub(crate) fn equilibrate_threaded(
        &mut self,
        cones: &CompositeCone,
        settings: &IpmSettings,
        threads: usize,
    ) {
        if !settings.equilibrate_enable {
            return;
        }
        let scale_min = settings.equilibrate_min_scaling;
        let scale_max = settings.equilibrate_max_scaling;

        let d = &mut self.equilibration.d;
        let e = &mut self.equilibration.e;
        let dwork = &mut self.equilibration.dinv;
        let ework = &mut self.equilibration.einv;

        for _ in 0..settings.equilibrate_max_iter {
            self.a.col_row_norms_threaded(dwork, ework, threads);

            for (dw, &di) in dwork.iter_mut().zip(d.iter()) {
                let s = if *dw == 0.0 { 1.0 } else { dw.sqrt().recip() };
                *dw = s.clamp(scale_min / di, scale_max / di);
            }
            for (ew, &ei) in ework.iter_mut().zip(e.iter()) {
                let s = if *ew == 0.0 { 1.0 } else { ew.sqrt().recip() };
                *ew = s.clamp(scale_min / ei, scale_max / ei);
            }

            self.a.lrscale_threaded(ework, Some(dwork), threads);
            hadamard_in_place(&mut self.q, dwork);
            hadamard_in_place(&mut self.b, ework);
            hadamard_in_place(d, dwork);
            hadamard_in_place(e, ework);
        }

        if cones.rectify_equilibration(ework, e) {
            self.a.lrscale_threaded(ework, None, threads);
            hadamard_in_place(&mut self.b, ework);
            hadamard_in_place(e, ework);
        }

        for (dst, &v) in self
            .equilibration
            .dinv
            .iter_mut()
            .zip(&self.equilibration.d)
        {
            *dst = v.recip();
        }
        for (dst, &v) in self
            .equilibration
            .einv
            .iter_mut()
            .zip(&self.equilibration.e)
        {
            *dst = v.recip();
        }
    }
}

/// Solution extracted in the caller's original (unequilibrated, unhomogenized) coordinates.
#[derive(Debug, Clone)]
pub struct IpmSolution {
    pub x: Vec<f64>,
    pub z: Vec<f64>,
    pub s: Vec<f64>,
    pub status: IpmStatus,
    pub obj_val: f64,
    pub obj_val_dual: f64,
    pub solve_time: f64,
    pub iterations: u32,
    pub r_prim: f64,
    pub r_dual: f64,
}

impl IpmSolution {
    fn new(n: usize, m: usize) -> Self {
        Self {
            x: vec![0.0; n],
            z: vec![0.0; m],
            s: vec![0.0; m],
            status: IpmStatus::Unsolved,
            obj_val: f64::NAN,
            obj_val_dual: f64::NAN,
            solve_time: 0.0,
            iterations: 0,
            r_prim: f64::NAN,
            r_dual: f64::NAN,
        }
    }

    fn populate_from(&mut self, data: &ProblemData, vars: &Variables, info: &IpmInfo) {
        self.status = info.status;
        let is_infeasible = info.status.is_infeasible();
        if is_infeasible {
            self.obj_val = f64::NAN;
            self.obj_val_dual = f64::NAN;
        } else {
            self.obj_val = info.cost_primal;
            self.obj_val_dual = info.cost_dual;
        }
        self.iterations = info.iterations;
        self.r_prim = info.res_primal;
        self.r_dual = info.res_dual;

        let scale_inv = if is_infeasible {
            vars.kappa.recip()
        } else {
            vars.tau.recip()
        };
        for ((dst, &xi), &di) in self.x.iter_mut().zip(&vars.x).zip(&data.equilibration.d) {
            *dst = xi * di * scale_inv;
        }
        for ((dst, &zi), &ei) in self.z.iter_mut().zip(&vars.z).zip(&data.equilibration.e) {
            *dst = zi * ei * scale_inv;
        }
        for ((dst, &si), &einv) in self.s.iter_mut().zip(&vars.s).zip(&data.equilibration.einv) {
            *dst = si * einv * scale_inv;
        }
    }
}

/// Runtime iteration metrics and convergence state.
#[derive(Debug, Clone, Default)]
pub(crate) struct IpmInfo {
    pub(crate) mu: f64,
    pub(crate) sigma: f64,
    pub(crate) step_length: f64,
    pub(crate) iterations: u32,
    pub(crate) cost_primal: f64,
    pub(crate) cost_dual: f64,
    pub(crate) res_primal: f64,
    pub(crate) res_dual: f64,
    pub(crate) res_primal_inf: f64,
    pub(crate) res_dual_inf: f64,
    pub(crate) gap_abs: f64,
    pub(crate) gap_rel: f64,
    pub(crate) ktratio: f64,
    prev_cost_primal: f64,
    prev_cost_dual: f64,
    prev_res_primal: f64,
    prev_res_dual: f64,
    prev_gap_abs: f64,
    prev_gap_rel: f64,
    stall_count: u32,
    pub(crate) solve_time: f64,
    pub(crate) status: IpmStatus,
    pub(crate) linsolver: LinearSolverInfo,
}

impl IpmInfo {
    fn update(&mut self, data: &ProblemData, vars: &Variables, res: &Residuals, elapsed_secs: f64) {
        let tau_inv = vars.tau.recip();
        let d = &data.equilibration.d;
        let e = &data.equilibration.e;
        let dinv = &data.equilibration.dinv;
        let einv = &data.equilibration.einv;

        self.cost_primal = res.dot_qx * tau_inv;
        self.cost_dual = -res.dot_bz * tau_inv;

        let mut normx = norm2_scaled(&vars.x, d);
        let mut normz = norm2_scaled(&vars.z, e);
        let mut norms = norm2_scaled(&vars.s, einv);

        self.res_primal_inf = norm2_scaled(&res.rx_inf, dinv) / normz.max(1.0);
        self.res_dual_inf = norm2_scaled(&res.rz_inf, einv) / (normx + norms).max(1.0);

        normx *= tau_inv;
        normz *= tau_inv;
        norms *= tau_inv;

        self.res_primal =
            norm2_scaled(&res.rz, einv) * tau_inv / (data.normb + normx + norms).max(1.0);
        self.res_dual =
            norm2_scaled(&res.rx, dinv) * tau_inv / (data.normq + normx + normz).max(1.0);

        self.gap_abs = (self.cost_primal - self.cost_dual).abs();
        self.gap_rel = self.gap_abs / self.cost_primal.abs().min(self.cost_dual.abs()).max(1.0);
        self.ktratio = vars.kappa * tau_inv;
        self.solve_time = elapsed_secs;
    }

    /// Distance from convergence: the largest of the gap and the primal and
    /// dual residuals, each relative to its tolerance (`<= 1` on all three
    /// is the convergence test without the kappa/tau check). Infinite when
    /// any is not finite.
    fn merit(&self, settings: &IpmSettings) -> f64 {
        let gap = (self.gap_abs / settings.tol_gap_abs).min(self.gap_rel / settings.tol_gap_rel);
        let parts = [
            gap,
            self.res_primal / settings.tol_feas,
            self.res_dual / settings.tol_feas,
        ];
        if parts.iter().all(|x| x.is_finite()) {
            parts.into_iter().fold(0.0, f64::max)
        } else {
            f64::INFINITY
        }
    }

    fn save_prev(&mut self, vars: &Variables, prev: &mut Variables) {
        self.prev_cost_primal = self.cost_primal;
        self.prev_cost_dual = self.cost_dual;
        self.prev_res_primal = self.res_primal;
        self.prev_res_dual = self.res_dual;
        self.prev_gap_abs = self.gap_abs;
        self.prev_gap_rel = self.gap_rel;
        prev.copy_from(vars);
    }

    fn reset_to_prev(&mut self, vars: &mut Variables, prev: &Variables) {
        self.cost_primal = self.prev_cost_primal;
        self.cost_dual = self.prev_cost_dual;
        self.res_primal = self.prev_res_primal;
        self.res_dual = self.prev_res_dual;
        self.gap_abs = self.prev_gap_abs;
        self.gap_rel = self.prev_gap_rel;
        vars.copy_from(prev);
    }

    fn check_termination(
        &mut self,
        res: &Residuals,
        settings: &IpmSettings,
        iter: u32,
        allow_candidate: bool,
    ) -> bool {
        self.check_convergence(
            res,
            settings.tol_gap_abs,
            settings.tol_gap_rel,
            settings.tol_feas,
            settings.tol_infeas_abs,
            settings.tol_infeas_rel,
            settings.tol_ktratio,
            IpmStatus::Solved,
            IpmStatus::PrimalInfeasible,
            IpmStatus::DualInfeasible,
        );
        if !allow_candidate && self.status.is_candidate() {
            self.status = IpmStatus::Unsolved;
        }

        if self.status == IpmStatus::Unsolved && iter > 1 {
            let degraded =
                self.res_dual > self.prev_res_dual || self.res_primal > self.prev_res_primal;
            if degraded
                && self.ktratio < f64::EPSILON * 100.0
                && (self.prev_gap_abs < settings.tol_gap_abs
                    || self.prev_gap_rel < settings.tol_gap_rel)
            {
                self.stall_count += 1;
                if self.stall_count >= 3 {
                    self.status = IpmStatus::InsufficientProgress;
                }
            } else if !degraded {
                self.stall_count = 0;
            }
            if degraded
                && self.ktratio < 1.0
                && ((self.res_dual > settings.tol_feas * 100.0
                    && self.res_dual > self.prev_res_dual * 100.0)
                    || (self.res_primal > settings.tol_feas * 100.0
                        && self.res_primal > self.prev_res_primal * 100.0))
            {
                self.status = IpmStatus::InsufficientProgress;
            }
        }

        if self.status == IpmStatus::Unsolved {
            if self.iterations >= settings.max_iter {
                self.status = IpmStatus::MaxIterations;
            } else if self.solve_time > settings.time_limit {
                self.status = IpmStatus::MaxTime;
            }
        }

        self.status != IpmStatus::Unsolved
    }

    fn post_process_almost(&mut self, res: &Residuals, settings: &IpmSettings) {
        if self.status.is_errored()
            || matches!(self.status, IpmStatus::MaxIterations | IpmStatus::MaxTime)
        {
            self.check_convergence(
                res,
                settings.reduced_tol_gap_abs,
                settings.reduced_tol_gap_rel,
                settings.reduced_tol_feas,
                settings.reduced_tol_infeas_abs,
                settings.reduced_tol_infeas_rel,
                settings.reduced_tol_ktratio,
                IpmStatus::AlmostSolved,
                IpmStatus::AlmostPrimalInfeasible,
                IpmStatus::AlmostDualInfeasible,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_convergence(
        &mut self,
        res: &Residuals,
        tol_gap_abs: f64,
        tol_gap_rel: f64,
        tol_feas: f64,
        tol_infeas_abs: f64,
        tol_infeas_rel: f64,
        tol_ktratio: f64,
        solved: IpmStatus,
        pinf: IpmStatus,
        dinf: IpmStatus,
    ) {
        if self.ktratio <= 1.0
            && (self.gap_abs < tol_gap_abs || self.gap_rel < tol_gap_rel)
            && self.res_primal < tol_feas
            && self.res_dual < tol_feas
        {
            self.status = solved;
        } else if self.ktratio > tol_ktratio.recip() * 1000.0 {
            if res.dot_bz < -tol_infeas_abs && self.res_primal_inf < -tol_infeas_rel * res.dot_bz {
                self.status = pinf;
            } else if res.dot_qx < -tol_infeas_abs
                && self.res_dual_inf < -tol_infeas_rel * res.dot_qx
            {
                self.status = dinf;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StepDirection {
    Affine,
    Combined,
}

struct Variables {
    x: Vec<f64>,
    s: Vec<f64>,
    z: Vec<f64>,
    tau: f64,
    kappa: f64,
}

impl Variables {
    fn new(n: usize, m: usize) -> Self {
        Self {
            x: vec![0.0; n],
            s: vec![0.0; m],
            z: vec![0.0; m],
            tau: 1.0,
            kappa: 1.0,
        }
    }

    fn copy_from(&mut self, other: &Self) {
        self.x.copy_from_slice(&other.x);
        self.s.copy_from_slice(&other.s);
        self.z.copy_from_slice(&other.z);
        self.tau = other.tau;
        self.kappa = other.kappa;
    }

    fn calc_mu(&self, res: &Residuals, cones: &CompositeCone) -> f64 {
        (res.dot_sz + self.tau * self.kappa) / ((cones.degree() + 1) as f64)
    }

    fn affine_step_rhs(&mut self, res: &Residuals, vars: &Self, cones: &CompositeCone) {
        self.x.copy_from_slice(&res.rx);
        self.z.copy_from_slice(&res.rz);
        cones.affine_ds(&mut self.s);
        self.tau = res.rtau;
        self.kappa = vars.tau * vars.kappa;
    }

    #[allow(clippy::too_many_arguments)]
    fn combined_step_rhs(
        &mut self,
        res: &Residuals,
        vars: &Self,
        cones: &mut CompositeCone,
        step: &mut Self,
        sigma: f64,
        mu: f64,
        m_scale: f64,
    ) {
        let sigma_mu = sigma * mu;
        let one_minus_sigma = 1.0 - sigma;
        for (dst, &rx) in self.x.iter_mut().zip(&res.rx) {
            *dst = one_minus_sigma * rx;
        }
        self.tau = one_minus_sigma * res.rtau;
        self.kappa = -sigma_mu + m_scale * step.tau * step.kappa + vars.tau * vars.kappa;

        if m_scale != 1.0 {
            for dz in &mut step.z {
                *dz *= m_scale;
            }
        }
        // Temporarily reuse `self.z` as scratch for `shift = W^-T(ds) o W(dz) - sigma*mu*e`.
        cones.combined_ds_shift(&mut self.z, &mut step.z, &mut step.s, sigma_mu);
        for (ds, &sh) in self.s.iter_mut().zip(&self.z) {
            *ds += sh;
        }
        for (dst, &rz) in self.z.iter_mut().zip(&res.rz) {
            *dst = one_minus_sigma * rz;
        }
    }

    fn calc_step_length(
        &self,
        step: &Self,
        cones: &mut CompositeCone,
        settings: &IpmSettings,
        direction: StepDirection,
    ) -> f64 {
        let a_tau = if step.tau < 0.0 {
            -self.tau / step.tau
        } else {
            f64::MAX
        };
        let a_kappa = if step.kappa < 0.0 {
            -self.kappa / step.kappa
        } else {
            f64::MAX
        };
        let cap = a_tau.min(a_kappa).min(1.0);
        let (az, a_s) = cones.step_length(&step.z, &step.s, &self.z, &self.s, cap);
        let mut alpha = az.min(a_s);
        if direction == StepDirection::Combined {
            alpha *= settings.max_step_fraction;
        }
        alpha
    }

    fn add_step(&mut self, step: &Self, alpha: f64) {
        for (v, &dv) in self.x.iter_mut().zip(&step.x) {
            *v += alpha * dv;
        }
        for (v, &dv) in self.s.iter_mut().zip(&step.s) {
            *v += alpha * dv;
        }
        for (v, &dv) in self.z.iter_mut().zip(&step.z) {
            *v += alpha * dv;
        }
        self.tau += alpha * step.tau;
        self.kappa += alpha * step.kappa;
    }

    fn symmetric_initialization(&mut self, cones: &mut CompositeCone) {
        shift_to_cone_interior(&mut self.s, cones, true);
        shift_to_cone_interior(&mut self.z, cones, false);
        self.tau = 1.0;
        self.kappa = 1.0;
    }
}

fn shift_to_cone_interior(v: &mut [f64], cones: &mut CompositeCone, primal: bool) {
    let degree = cones.degree();
    if degree == 0 {
        cones.scaled_unit_shift(v, 0.0, primal);
        return;
    }
    let (min_margin, pos_margin) = cones.margins(v);
    let target = (0.1 * pos_margin / (degree as f64)).max(1.0);
    if min_margin <= 0.0 {
        cones.scaled_unit_shift(v, -min_margin, primal);
        cones.scaled_unit_shift(v, target, primal);
    } else if min_margin < target {
        cones.scaled_unit_shift(v, target - min_margin, primal);
    } else {
        cones.scaled_unit_shift(v, 0.0, primal);
    }
}

struct Residuals {
    rx: Vec<f64>,
    rz: Vec<f64>,
    rtau: f64,
    rx_inf: Vec<f64>,
    rz_inf: Vec<f64>,
    dot_qx: f64,
    dot_bz: f64,
    dot_sz: f64,
}

impl Residuals {
    fn new(n: usize, m: usize) -> Self {
        Self {
            rx: vec![0.0; n],
            rz: vec![0.0; m],
            rtau: 1.0,
            rx_inf: vec![0.0; n],
            rz_inf: vec![0.0; m],
            dot_qx: 0.0,
            dot_bz: 0.0,
            dot_sz: 0.0,
        }
    }

    fn update(&mut self, vars: &Variables, data: &ProblemData) {
        let qx = dot(&data.q, &vars.x);
        let bz = dot(&data.b, &vars.z);
        let sz = dot(&vars.s, &vars.z);

        data.a.gemv_t(&mut self.rx_inf, &vars.z, -1.0, 0.0);

        self.rz_inf.copy_from_slice(&vars.s);
        data.a.gemv(&mut self.rz_inf, &vars.x, 1.0, 1.0);

        for ((rx, &rxi), &qi) in self.rx.iter_mut().zip(&self.rx_inf).zip(&data.q) {
            *rx = rxi - vars.tau * qi;
        }
        for ((rz, &rzi), &bi) in self.rz.iter_mut().zip(&self.rz_inf).zip(&data.b) {
            *rz = rzi - vars.tau * bi;
        }

        self.rtau = qx + bz + vars.kappa;
        self.dot_qx = qx;
        self.dot_bz = bz;
        self.dot_sz = sz;
    }
}

struct KktSystem {
    solver: Box<dyn KktSolver>,
    affine_slack_recovery: bool,
    unregularized: bool,
    x1: Vec<f64>,
    z1: Vec<f64>,
    x2: Vec<f64>,
    z2: Vec<f64>,
    z2_h_z2: f64,
    workx: Vec<f64>,
    workz: Vec<f64>,
    work_conic: Vec<f64>,
}

impl KktSystem {
    fn set_kind(&mut self, kind: SolveKind) {
        self.solver.set_krylov_budget(kind.krylov_budget());
    }

    fn accurate(&self) -> bool {
        self.solver.last_solve_accurate()
    }

    fn new(n: usize, m: usize, solver: Box<dyn KktSolver>) -> Self {
        let affine_slack_recovery = solver.use_affine_slack_recovery();
        let unregularized = solver.linear_solver_info().name != "qdldl";
        Self {
            solver,
            affine_slack_recovery,
            unregularized,
            x1: vec![0.0; n],
            z1: vec![0.0; m],
            x2: vec![0.0; n],
            z2: vec![0.0; m],
            z2_h_z2: 0.0,
            workx: vec![0.0; n],
            workz: vec![0.0; m],
            work_conic: vec![0.0; m],
        }
    }

    fn update(
        &mut self,
        data: &ProblemData,
        cones: &mut CompositeCone,
        settings: &IpmSettings,
    ) -> bool {
        if !self.solver.update(cones, settings) {
            return false;
        }
        for (dst, &qi) in self.workx.iter_mut().zip(&data.q) {
            *dst = -qi;
        }
        self.solver.set_rhs(&self.workx, &data.b);
        if !self
            .solver
            .solve(Some(&mut self.x2), Some(&mut self.z2), settings)
        {
            return false;
        }
        if self.unregularized {
            self.z2_h_z2 = cones.quad_form_hs(&self.z2);
            self.z2_h_z2.is_finite()
        } else {
            true
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve(
        &mut self,
        lhs: &mut Variables,
        rhs: &Variables,
        data: &ProblemData,
        vars: &Variables,
        cones: &mut CompositeCone,
        direction: StepDirection,
        settings: &IpmSettings,
    ) -> bool {
        self.workx.copy_from_slice(&rhs.x);

        match direction {
            StepDirection::Affine => {
                self.work_conic.copy_from_slice(&vars.s);
            }
            StepDirection::Combined => {
                cones.ds_from_dz_offset(&mut self.work_conic, &rhs.s, &mut lhs.z, &vars.z);
            }
        }
        for ((wz, &dc), &rz) in self.workz.iter_mut().zip(&self.work_conic).zip(&rhs.z) {
            *wz = dc - rz;
        }

        self.solver.set_rhs(&self.workx, &self.workz);
        if !self
            .solver
            .solve(Some(&mut self.x1), Some(&mut self.z1), settings)
        {
            return false;
        }

        let tau_num =
            rhs.tau - rhs.kappa / vars.tau + dot(&data.q, &self.x1) + dot(&data.b, &self.z1);
        let qx2 = dot(&data.q, &self.x2);
        let bz2 = dot(&data.b, &self.z2);
        let direct_den = -qx2 - bz2;
        let cancel_scale = qx2.abs() + bz2.abs();
        // For unregularized KKT solves on linear objectives, -q^T x2 - b^T z2
        // equals z2^T H_s z2 = ||W z2||_2^2 >= 0. Switch to the sum-of-squares
        // form when q^T x2 + b^T z2 loses accuracy to cancellation near optimality.
        let quad_part = if self.unregularized
            && (direct_den <= 1e-8 * cancel_scale || direct_den < 0.5 * self.z2_h_z2)
        {
            self.z2_h_z2
        } else {
            direct_den
        };
        let tau_den = vars.kappa / vars.tau + quad_part;
        let dtau = tau_num / tau_den;
        if !dtau.is_finite() {
            return false;
        }

        lhs.tau = dtau;
        for ((dst, &x1i), &x2i) in lhs.x.iter_mut().zip(&self.x1).zip(&self.x2) {
            *dst = x1i + dtau * x2i;
        }
        for ((dst, &z1i), &z2i) in lhs.z.iter_mut().zip(&self.z1).zip(&self.z2) {
            *dst = z1i + dtau * z2i;
        }

        if self.affine_slack_recovery {
            for ((dst, &bi), &rzi) in lhs.s.iter_mut().zip(&data.b).zip(&rhs.z) {
                *dst = dtau * bi - rzi;
            }
            data.a.gemv(&mut lhs.s, &lhs.x, -1.0, 1.0);
            for (cone, rng) in cones.iter().zip(&cones.ranges) {
                if matches!(cone, ConeBlock::Zero(_)) {
                    lhs.s[rng.clone()].fill(0.0);
                }
            }
        } else {
            cones.mul_hs(&mut lhs.s, &lhs.z);
            for (ds, &dc) in lhs.s.iter_mut().zip(&self.work_conic) {
                *ds = -(*ds + dc);
            }
        }

        lhs.kappa = -(rhs.kappa + vars.kappa * dtau) / vars.tau;
        lhs.kappa.is_finite()
    }

    fn solve_initial_point(
        &mut self,
        vars: &mut Variables,
        data: &ProblemData,
        settings: &IpmSettings,
    ) -> bool {
        // Linear objective (P = 0): solve `[0; b]` for `(x, -s)` and `[-q; 0]` for `z`.
        self.workx.fill(0.0);
        self.workz.copy_from_slice(&data.b);
        self.solver.set_rhs(&self.workx, &self.workz);
        if !self
            .solver
            .solve(Some(&mut vars.x), Some(&mut vars.s), settings)
        {
            return false;
        }
        for s in &mut vars.s {
            *s = -*s;
        }

        for (dst, &qi) in self.workx.iter_mut().zip(&data.q) {
            *dst = -qi;
        }
        self.workz.fill(0.0);
        self.solver.set_rhs(&self.workx, &self.workz);
        self.solver.solve(None, Some(&mut vars.z), settings)
    }
}

/// Top-level native HSD-IPM solver.
pub struct IpmSolver {
    pub(crate) data: ProblemData,
    pub(crate) cones: CompositeCone,
    pub solution: IpmSolution,
    pub(crate) info: IpmInfo,
    pub(crate) settings: IpmSettings,
    kkt: KktSystem,
    variables: Variables,
    prev_vars: Variables,
    residuals: Residuals,
    step_lhs: Variables,
    step_rhs: Variables,
}

impl IpmSolver {
    /// Construct a solver backed by the direct sparse compensated `QDLDL` KKT solver.
    pub fn new(
        q: &[f64],
        a: &CscMatrix,
        b: &[f64],
        cones: &[ConeSpec],
        settings: IpmSettings,
    ) -> Result<Self, String> {
        Self::new_with_threads(q, a, b, cones, settings, 1)
    }

    /// Construct a direct sparse KKT solver with a positive CPU thread budget.
    pub fn new_with_threads(
        q: &[f64],
        a: &CscMatrix,
        b: &[f64],
        cones: &[ConeSpec],
        settings: IpmSettings,
        num_threads: usize,
    ) -> Result<Self, String> {
        Self::new_with_kkt_solver(
            q,
            a,
            b,
            cones,
            settings.with_threads(num_threads),
            false,
            |data, composite, cfg| {
                let direct = DirectLdlKktSolver::new(&data.a, composite, cfg)?;
                Ok(Box::new(direct))
            },
        )
    }

    /// Construct a solver with a custom reduced KKT backend built over the equilibrated data.
    pub(crate) fn new_with_kkt_solver(
        q: &[f64],
        a: &CscMatrix,
        b: &[f64],
        cones: &[ConeSpec],
        execution: ThreadedIpmSettings,
        implicit_psd: bool,
        build_kkt: impl FnOnce(
            &ProblemData,
            &CompositeCone,
            &IpmSettings,
        ) -> Result<Box<dyn KktSolver>, String>,
    ) -> Result<Self, String> {
        let ThreadedIpmSettings {
            settings,
            num_threads,
        } = execution;
        if num_threads == 0 {
            return Err("num_threads must be positive".into());
        }
        crate::prof::mark("setup:problemdata_start");
        let mut data = ProblemData::new(q, a, b, cones, &settings);
        crate::prof::mark("setup:problemdata_done");
        let composite = CompositeCone::with_threads(&data.cones, implicit_psd, num_threads);
        if composite.numel() != data.m {
            return Err(format!(
                "cone dimension {} does not match constraint rows {}",
                composite.numel(),
                data.m
            ));
        }
        if data.q.len() != data.n || data.b.len() != data.m {
            return Err("incompatible objective or RHS dimensions".to_string());
        }
        data.equilibrate_threaded(&composite, &settings, num_threads);
        crate::prof::mark("setup:equilibrate_done");

        let solver = build_kkt(&data, &composite, &settings)?;
        crate::prof::mark("setup:build_kkt_done");
        let linsolver = solver.linear_solver_info();
        let (n, m) = (data.n, data.m);
        let kkt = KktSystem::new(n, m, solver);

        let info = IpmInfo {
            linsolver,
            ..IpmInfo::default()
        };

        Ok(Self {
            solution: IpmSolution::new(n, m),
            data,
            cones: composite,
            info,
            settings,
            kkt,
            variables: Variables::new(n, m),
            prev_vars: Variables::new(n, m),
            residuals: Residuals::new(n, m),
            step_lhs: Variables::new(n, m),
            step_rhs: Variables::new(n, m),
        })
    }

    /// Enable affine slack recovery on QDLDL solves containing real PSD blocks.
    pub(crate) fn enable_affine_slack_recovery_for_real_psd(&mut self) {
        let mut has_psd = false;
        for cone in self.cones.iter() {
            match cone {
                ConeBlock::RealPsd(_) => has_psd = true,
                ConeBlock::Zero(_) | ConeBlock::Nonnegative(_) | ConeBlock::SecondOrder(_) => {}
                ConeBlock::HermitianPsd(_) => return,
            }
        }
        if has_psd && self.info.linsolver.name == "qdldl" {
            self.kkt.affine_slack_recovery = true;
        }
    }

    pub fn solve(&mut self) {
        self.solve_internal(None);
    }

    /// Solve with an external validator called on every candidate optimum or certificate
    /// expressed in the caller's original input coordinates.
    pub fn solve_with_candidate_check(
        &mut self,
        mut check: impl FnMut(&IpmSolution) -> CandidateCheck,
    ) {
        self.solve_internal(Some(&mut |solution, _early| check(solution)));
    }

    pub(crate) fn solve_with_candidate_probe(
        &mut self,
        mut check: impl FnMut(&IpmSolution, bool) -> CandidateCheck,
    ) {
        self.solve_internal(Some(&mut check));
    }

    fn solve_internal(&mut self, mut check: Option<CandidateProbe<'_>>) {
        let start = Instant::now();
        self.info.status = IpmStatus::Unsolved;
        self.info.iterations = 0;
        self.info.solve_time = 0.0;
        self.info.stall_count = 0;

        let max_corr = self.settings.max_centrality_correctors;
        let corr_settings = if self.info.linsolver.name == "qdldl" {
            self.settings.clone()
        } else {
            IpmSettings {
                iterative_refinement_max_iter: self.settings.iterative_refinement_max_iter.min(1),
                ..self.settings.clone()
            }
        };
        // The combined step plus accepted correctors as one right-hand side,
        // and its solution, for the final accurate solve.
        let final_budget = SolveKind::Final.krylov_budget();
        let mut final_bufs = (final_budget > 0).then(|| {
            (
                Variables::new(self.data.n, self.data.m),
                Variables::new(self.data.n, self.data.m),
            )
        });
        let mut gondzio_bufs = (max_corr > 0).then(|| {
            (
                Variables::new(self.data.n, self.data.m),
                Variables::new(self.data.n, self.data.m),
                Variables::new(self.data.n, self.data.m),
            )
        });

        let mut iter = 0u32;
        let mut sigma = 1.0;
        let mut alpha = 0.0;
        let mut mu;
        let mut rejected_status: Option<IpmStatus> = None;
        // Best iterate once within NEAR_MERIT of convergence; the solve
        // stops after STALL_ITERS iterations without improving it.
        let mut best: Option<(f64, u32)> = None;
        let mut best_vars: Option<Variables> = None;
        let mut no_improve = 0u32;
        // mu at the last iterate that counted as progress.
        let mut progress_mu = f64::INFINITY;

        // Symmetric-cone initialization at identity scaling.
        self.cones.set_identity_scaling();
        self.kkt.solver.set_krylov_budget(0);
        let init_ok = self.kkt.update(&self.data, &mut self.cones, &self.settings)
            && self
                .kkt
                .solve_initial_point(&mut self.variables, &self.data, &self.settings);
        if init_ok {
            self.variables.symmetric_initialization(&mut self.cones);
        } else {
            self.info.status = IpmStatus::NumericalError;
            self.info.solve_time = start.elapsed().as_secs_f64();
            self.solution
                .populate_from(&self.data, &self.variables, &self.info);
            self.solution.solve_time = self.info.solve_time;
            return;
        }

        let mut __it0 = Instant::now();
        loop {
            crate::prof::add(crate::prof::ITER, __it0);
            crate::prof::flush(iter);
            __it0 = Instant::now();
            let __t = Instant::now();
            self.residuals.update(&self.variables, &self.data);
            mu = self.variables.calc_mu(&self.residuals, &self.cones);
            crate::prof::add(crate::prof::RESIDUALS, __t);

            self.info.mu = mu;
            self.info.step_length = alpha;
            self.info.sigma = sigma;
            self.info.iterations = iter;
            let __ti = Instant::now();
            self.info.update(
                &self.data,
                &self.variables,
                &self.residuals,
                start.elapsed().as_secs_f64(),
            );
            crate::prof::add(crate::prof::INFO, __ti);
            if self.settings.verbose {
                if iter == 0 {
                    eprintln!(
                        "hermiferro-ipm ({}) | n={} m={} cones={}",
                        self.info.linsolver.name,
                        self.data.n,
                        self.data.m,
                        self.cones.cones.len()
                    );
                    eprintln!(
                        "{:>4}  {:>13}  {:>13}  {:>9}  {:>9}  {:>9}  {:>9}  {:>6}",
                        "iter", "pobj", "dobj", "gap_rel", "r_prim", "r_dual", "mu", "alpha"
                    );
                }
                eprintln!(
                    "{:>4}  {:>+13.6e}  {:>+13.6e}  {:>9.2e}  {:>9.2e}  {:>9.2e}  {:>9.2e}  {:>6.3}",
                    iter,
                    self.info.cost_primal,
                    self.info.cost_dual,
                    self.info.gap_rel,
                    self.info.res_primal,
                    self.info.res_dual,
                    self.info.mu,
                    alpha,
                );
            }

            let mut is_done =
                self.info
                    .check_termination(&self.residuals, &self.settings, iter, true);
            let candidate_status = self.info.status;

            let checked = check.is_some() && candidate_status.is_candidate();
            if let (Some(validator), true) = (check.as_deref_mut(), candidate_status.is_candidate())
            {
                self.solution
                    .populate_from(&self.data, &self.variables, &self.info);
                let __t = Instant::now();
                let __decision = validator(&self.solution, false);
                crate::prof::add(crate::prof::CHECK, __t);
                match __decision {
                    CandidateCheck::Accept => {}
                    decision
                    @ (CandidateCheck::Continue | CandidateCheck::InsufficientProgress) => {
                        rejected_status = Some(candidate_status);
                        self.info.status = IpmStatus::Unsolved;
                        self.info.update(
                            &self.data,
                            &self.variables,
                            &self.residuals,
                            start.elapsed().as_secs_f64(),
                        );
                        if iter >= self.settings.max_iter {
                            self.info.status = IpmStatus::MaxIterations;
                            break;
                        }
                        if start.elapsed().as_secs_f64() > self.settings.time_limit {
                            self.info.status = IpmStatus::MaxTime;
                            break;
                        }
                        is_done = self.info.check_termination(
                            &self.residuals,
                            &self.settings,
                            iter,
                            false,
                        );
                        if !is_done && matches!(decision, CandidateCheck::InsufficientProgress) {
                            self.info.status = IpmStatus::InsufficientProgress;
                            break;
                        }
                    }
                }
            } else if !is_done
                && let (Some(validator), Some(ctol)) =
                    (check.as_deref_mut(), self.settings.candidate_check_tol)
                && self.info.ktratio <= 1.0
                && (self.info.gap_abs < ctol || self.info.gap_rel < ctol)
                && self.info.res_primal < ctol
                && self.info.res_dual < ctol
            {
                self.info.status = IpmStatus::Solved;
                self.solution
                    .populate_from(&self.data, &self.variables, &self.info);
                let __t = Instant::now();
                let __accepted = matches!(validator(&self.solution, true), CandidateCheck::Accept);
                crate::prof::add(crate::prof::CHECK, __t);
                if __accepted {
                    is_done = true;
                } else {
                    self.info.status = IpmStatus::Unsolved;
                }
            }

            if is_done {
                if self.info.status == IpmStatus::InsufficientProgress && iter > 0 {
                    self.info
                        .reset_to_prev(&mut self.variables, &self.prev_vars);
                }
                break;
            }

            let merit = self.info.merit(&self.settings);
            if merit <= NEAR_MERIT && best.is_none_or(|(b, _)| merit < b) {
                best = Some((merit, iter));
                best_vars
                    .get_or_insert_with(|| Variables::new(self.data.n, self.data.m))
                    .copy_from(&self.variables);
                no_improve = 0;
                progress_mu = mu;
            } else if checked && mu < MU_PROGRESS * progress_mu {
                // A rejected candidate already meets the IPM's own test, so
                // its merit (the residuals, at their floor) no longer
                // measures progress; the check rejected complementarity,
                // which falls with mu.
                no_improve = 0;
                progress_mu = mu;
            } else if best.is_some() {
                no_improve += 1;
                let limit = if rejected_status.is_some() && !checked {
                    STALL_AFTER_REJECTION
                } else {
                    STALL_ITERS
                };
                if no_improve >= limit {
                    self.info.status = IpmStatus::InsufficientProgress;
                    break;
                }
            }

            let __t = Instant::now();
            let __ok = self
                .cones
                .update_scaling(&self.variables.s, &self.variables.z);
            crate::prof::add(crate::prof::CONE_SCALING, __t);
            if !__ok {
                self.info.status = IpmStatus::NumericalError;
                break;
            }

            iter += 1;

            self.kkt.set_kind(SolveKind::Constant);
            let mut kkt_ok = self.kkt.update(&self.data, &mut self.cones, &self.settings);
            self.kkt.set_kind(SolveKind::Affine);

            let __t = Instant::now();
            self.step_rhs
                .affine_step_rhs(&self.residuals, &self.variables, &self.cones);
            crate::prof::add(crate::prof::RHS, __t);

            if kkt_ok {
                kkt_ok = self.kkt.solve(
                    &mut self.step_lhs,
                    &self.step_rhs,
                    &self.data,
                    &self.variables,
                    &mut self.cones,
                    StepDirection::Affine,
                    &self.settings,
                );
            }

            if kkt_ok {
                let __t = Instant::now();
                alpha = self.variables.calc_step_length(
                    &self.step_lhs,
                    &mut self.cones,
                    &self.settings,
                    StepDirection::Affine,
                );
                crate::prof::add(crate::prof::STEP_LEN, __t);
                if crate::prof::on() {
                    eprintln!("HF_PROF it={} alpha_aff={:.4}", iter, alpha);
                }
                let one_minus_alpha = 1.0 - alpha;
                sigma = one_minus_alpha * one_minus_alpha * one_minus_alpha;
                let m_scale = if iter > 1 { 1.0 } else { alpha };

                let __t = Instant::now();
                self.step_rhs.combined_step_rhs(
                    &self.residuals,
                    &self.variables,
                    &mut self.cones,
                    &mut self.step_lhs,
                    sigma,
                    mu,
                    m_scale,
                );
                crate::prof::add(crate::prof::RHS, __t);

                self.kkt.set_kind(SolveKind::Steering);
                kkt_ok = self.kkt.solve(
                    &mut self.step_lhs,
                    &self.step_rhs,
                    &self.data,
                    &self.variables,
                    &mut self.cones,
                    StepDirection::Combined,
                    &self.settings,
                );
            }
            let mut need_final = kkt_ok && !self.kkt.accurate();
            if let Some((rhs_total, _)) = final_bufs.as_mut() {
                rhs_total.copy_from(&self.step_rhs);
            }

            if !kkt_ok {
                alpha = 0.0;
                self.info.status = IpmStatus::NumericalError;
                break;
            }

            let __t = Instant::now();
            alpha = self.variables.calc_step_length(
                &self.step_lhs,
                &mut self.cones,
                &self.settings,
                StepDirection::Affine,
            );
            crate::prof::add(crate::prof::STEP_LEN, __t);
            let __tg = Instant::now();
            if let Some((corr_rhs, corr_lhs, trial_step)) = gondzio_bufs.as_mut()
                && iter > 1
                && alpha < 0.95
                && mu > 0.0
                && mu.is_finite()
            {
                let gondzio_delta = self.settings.centrality_corrector_step;
                let target_mu = (sigma * mu).max(1e-12 * mu);
                let (lo, hi) = self.settings.centrality_corrector_bounds;
                let (lo, hi) = (lo * target_mu, hi * target_mu);
                for _ in 0..max_corr {
                    let alpha_trial = (alpha + gondzio_delta).min(1.0);
                    let delta_a = alpha_trial - alpha;
                    if delta_a <= 1e-4 {
                        break;
                    }
                    corr_rhs.x.fill(0.0);
                    corr_rhs.z.fill(0.0);
                    corr_rhs.tau = 0.0;
                    let v_tk = (self.variables.tau + alpha_trial * self.step_lhs.tau)
                        * (self.variables.kappa + alpha_trial * self.step_lhs.kappa);
                    if !v_tk.is_finite() {
                        break;
                    }
                    corr_rhs.kappa = v_tk - v_tk.clamp(lo, hi);
                    if !self.cones.gondzio_rhs_shift(
                        &mut corr_rhs.s,
                        &self.step_lhs.z,
                        &self.step_lhs.s,
                        &self.variables.z,
                        &self.variables.s,
                        alpha_trial,
                        lo,
                        hi,
                    ) {
                        break;
                    }
                    if !self.kkt.solve(
                        corr_lhs,
                        corr_rhs,
                        &self.data,
                        &self.variables,
                        &mut self.cones,
                        StepDirection::Combined,
                        &corr_settings,
                    ) {
                        break;
                    }
                    trial_step.copy_from(&self.step_lhs);
                    trial_step.add_step(corr_lhs, 1.0);
                    let alpha_cand = self.variables.calc_step_length(
                        trial_step,
                        &mut self.cones,
                        &self.settings,
                        StepDirection::Affine,
                    );
                    if alpha_cand.is_finite() && alpha_cand >= alpha + 0.10 * delta_a {
                        need_final |= !self.kkt.accurate();
                        if let Some((rhs_total, _)) = final_bufs.as_mut() {
                            rhs_total.add_step(corr_rhs, 1.0);
                        }
                        self.step_lhs.copy_from(trial_step);
                        alpha = alpha_cand;
                        if alpha >= 0.99 {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
            crate::prof::add(crate::prof::GONDZIO, __tg);
            // A solve that missed the refinement tolerance leaves its residual
            // in the step and hence in the next iterate. Solve the whole step
            // once more with the Krylov stage instead of refining each part:
            // the step is linear in its right-hand sides.
            if need_final && let Some((rhs_total, final_lhs)) = final_bufs.as_mut() {
                self.kkt.set_kind(SolveKind::Final);
                if self.kkt.solve(
                    final_lhs,
                    rhs_total,
                    &self.data,
                    &self.variables,
                    &mut self.cones,
                    StepDirection::Combined,
                    &self.settings,
                ) {
                    let a = self.variables.calc_step_length(
                        final_lhs,
                        &mut self.cones,
                        &self.settings,
                        StepDirection::Affine,
                    );
                    if a.is_finite() && a > 0.0 {
                        self.step_lhs.copy_from(final_lhs);
                        alpha = a;
                    }
                }
            }
            alpha *= self.settings.max_step_fraction;
            if !alpha.is_finite() || alpha <= self.settings.min_terminate_step_length.max(0.0) {
                alpha = 0.0;
                self.info.status = IpmStatus::InsufficientProgress;
                break;
            }

            let __ts = Instant::now();
            self.info.save_prev(&self.variables, &mut self.prev_vars);
            self.variables.add_step(&self.step_lhs, alpha);
            crate::prof::add(crate::prof::TAKE_STEP, __ts);
        }

        if alpha == 0.0 {
            self.info.mu = mu;
            self.info.step_length = alpha;
            self.info.sigma = sigma;
            self.info.iterations = iter;
        }

        // An unconverged stop returns the best iterate near convergence when
        // the final one is worse (later steps can lose accuracy there).
        if (self.info.status.is_errored()
            || matches!(
                self.info.status,
                IpmStatus::MaxIterations | IpmStatus::MaxTime
            ))
            && let (Some((best_merit, best_iter)), Some(vars)) = (best, best_vars.as_ref())
            && !matches!(
                self.info.merit(&self.settings).partial_cmp(&best_merit),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            )
        {
            self.variables.copy_from(vars);
            self.residuals.update(&self.variables, &self.data);
            let iterations = self.info.iterations;
            self.info.update(
                &self.data,
                &self.variables,
                &self.residuals,
                start.elapsed().as_secs_f64(),
            );
            self.info.mu = self.variables.calc_mu(&self.residuals, &self.cones);
            self.info.iterations = iterations;
            if self.settings.verbose {
                eprintln!(
                    "returning iterate {best_iter} (merit {best_merit:.2e}), the best near convergence"
                );
            }
        }

        let terminal_status = self.info.status;
        self.info
            .post_process_almost(&self.residuals, &self.settings);
        if matches!(
            (rejected_status, self.info.status),
            (Some(IpmStatus::Solved), IpmStatus::AlmostSolved)
                | (
                    Some(IpmStatus::PrimalInfeasible),
                    IpmStatus::AlmostPrimalInfeasible
                )
                | (
                    Some(IpmStatus::DualInfeasible),
                    IpmStatus::AlmostDualInfeasible
                )
        ) {
            self.info.status = terminal_status;
        }

        self.info.solve_time = start.elapsed().as_secs_f64();
        self.solution
            .populate_from(&self.data, &self.variables, &self.info);
        self.solution.solve_time = self.info.solve_time;
        crate::prof::add(crate::prof::ITER, __it0);
        crate::prof::summary();
    }
}

/// `IpmInfo::merit` below which the best iterate is kept.
const NEAR_MERIT: f64 = 100.0;
/// Iterations without improving the best iterate near convergence before
/// the solve stops.
const STALL_ITERS: u32 = 2;
/// A rejected candidate whose mu is below this fraction of the mu at the last
/// progress counts as progress. On the b16 upper-bound model the iterates
/// meet the IPM's test from iteration 25 with r_prim ~ 1e-10, rejected on
/// complementarity (4e-7 against 1e-8); the merit stopped improving while mu
/// still fell by about 0.7 per iteration, and the solve stopped there.
/// Continuing until the residuals leave the IPM's tolerance took the objective
/// from 3.1e-7 / 4.1e-7 (struct / index basis) to 4.2e-8 / 7.1e-8 of the
/// optimum certified by a square-root QR solve. (Letting the solve also
/// continue past that, on iterates the original-data check sees only within
/// the requested tolerance, cut complementarity further but let the primal
/// residual grow, and the objective error went back up to 1.7e-7 / 4.6e-7.)
const MU_PROGRESS: f64 = 0.8;
/// The same once the original-data check has rejected a converged iterate,
/// for an iterate the check does not see (the IPM's own test fails). Such an
/// iterate can be neither accepted nor kept as the best rejected point, so
/// one that does not improve the merit either cannot be returned. On pw_P3_n
/// and pw_P2_n the next iterate did not improve anything either; stopping
/// one iteration earlier returns the same point.
const STALL_AFTER_REJECTION: u32 = 1;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        acc += x * y;
    }
    acc
}

fn hadamard_in_place(a: &mut [f64], b: &[f64]) {
    debug_assert_eq!(a.len(), b.len());
    for (x, &y) in a.iter_mut().zip(b) {
        *x *= y;
    }
}

fn inf_norm(v: &[f64]) -> f64 {
    let mut mx = 0.0_f64;
    for &x in v {
        let a = x.abs();
        if a.is_nan() {
            return f64::NAN;
        }
        if a > mx {
            mx = a;
        }
    }
    mx
}

/// Overflow-safe Euclidean 2-norm of elementwise product `a[i] * scale[i]`.
fn norm2_scaled(a: &[f64], scale: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), scale.len());
    let mut max_abs = 0.0_f64;
    for (&x, &s) in a.iter().zip(scale) {
        let v = (x * s).abs();
        if v.is_nan() {
            return f64::NAN;
        }
        if v > max_abs {
            max_abs = v;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let inv = max_abs.recip();
    let mut sum_sq = 0.0;
    for (&x, &s) in a.iter().zip(scale) {
        let t = (x * s) * inv;
        sum_sq += t * t;
    }
    max_abs * sum_sq.sqrt()
}
