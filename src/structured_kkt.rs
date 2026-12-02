//! Shared implicit-congruence block-Schur KKT solver for the native IPM.
//!
//! Eliminates `x` and cone multipliers `v` from the homogeneous KKT system
//! using a backend-supplied Schur complement `(F H F') y = F H q - t - F u`
//! and performs iterative refinement against the exact original operator.
use crate::ipm::{CompositeCone, IpmSettings, KktSolver, LinearSolverInfo};
use crate::{Error, Result, finite, linalg::Matrix};

/// Backend operations specialized by real-PSD or mixed Hermitian block layouts.
pub(crate) trait SchurBackend: Send + Sync {
    /// Returns `(n_vars, n_equalities)`.
    fn dims(&self) -> (usize, usize);

    /// Positive diagonal cone selector entries `D` (`A_cone = -diag(D)`).
    fn diagonal(&self) -> &[f64];

    /// Computes `out = F x`, where `F = E D^-1`.
    fn f_mul(&self, x: &[f64], out: &mut [f64]);

    /// Computes `out = F' y`.
    fn ft_mul(&self, y: &[f64], out: &mut [f64]);

    /// Recover primal coordinates from `E x = t`.
    fn recover_singletons(&self, _t: &[f64], _out_x: &mut [f64]) {}

    /// If available, solve for y and H v directly in square-root coordinates.
    fn solve_square_root(&mut self, _t: &[f64], _u: &[f64], _work: &mut Work) -> Result<bool> {
        Ok(false)
    }

    /// Whether the IPM should use affine slack recovery with this KKT backend.
    fn use_affine_slack_recovery(&self) -> bool;

    /// Refreshes cone scalings, assembles the Schur complement, and factors it.
    fn refresh(&mut self, cones: &CompositeCone) -> Result<()>;

    /// Solves the factored Schur system in place for `rhs`.
    fn solve_schur_in_place(&self, rhs: &mut Matrix) -> Result<()>;

    /// Applies the implicit block-diagonal cone congruence `out = H x`.
    fn apply_scaling(&mut self, x: &[f64], out: &mut [f64]) -> Result<()>;

    /// Reports linear solver metadata.
    fn solver_info(&self) -> LinearSolverInfo;
}

pub(crate) struct Work {
    pub(crate) q: Vec<f64>,
    pub(crate) h: Vec<f64>,
    pub(crate) ft: Vec<f64>,
    pub(crate) eq: Vec<f64>,
    pub(crate) rhs_y: Matrix,
}

impl Work {
    fn new(n: usize, eq: usize) -> Self {
        Self {
            q: vec![0.0; n],
            h: vec![0.0; n],
            ft: vec![0.0; n],
            eq: vec![0.0; eq],
            rhs_y: Matrix::zeros(eq, 1),
        }
    }
}

pub(crate) struct StructuredKkt<B: SchurBackend> {
    pub(crate) backend: B,
    pub(crate) rhs: Vec<f64>,
    pub(crate) solution: Vec<f64>,
    pub(crate) error: Vec<f64>,
    trial: Vec<f64>,
    hv: Vec<f64>,
    trial_hv: Vec<f64>,
    pub(crate) work: Work,
    valid: bool,
    pub(crate) factor_ready: bool,
}

impl<B: SchurBackend> StructuredKkt<B> {
    pub(crate) fn new(backend: B) -> Result<Self> {
        let (n, eq) = backend.dims();
        let size = n
            .checked_mul(2)
            .and_then(|two_n| two_n.checked_add(eq))
            .ok_or_else(|| Error::new("structured Schur system dimension overflow"))?;
        Ok(Self {
            backend,
            rhs: vec![0.0; size],
            solution: vec![0.0; size],
            error: vec![0.0; size],
            trial: vec![0.0; size],
            hv: vec![0.0; n],
            trial_hv: vec![0.0; n],
            work: Work::new(n, eq),
            valid: true,
            factor_ready: false,
        })
    }

    // Eliminate x and the cone multiplier v from the system for (x, y, v).
    // With q = D^-1 r, solve (F H F') y = F H q - t - F u.
    pub(crate) fn solve_once(
        backend: &mut B,
        rhs: &[f64],
        out: &mut [f64],
        work: &mut Work,
    ) -> Result<()> {
        let (n, eq) = backend.dims();
        let (r, t, u) = (&rhs[..n], &rhs[n..n + eq], &rhs[n + eq..]);
        let d = backend.diagonal();
        for (i, &ri) in r.iter().enumerate() {
            work.q[i] = ri / d[i];
        }
        let square_root = backend.solve_square_root(t, u, work)?;
        if !square_root {
            if work.q.iter().all(|&v| v == 0.0) {
                work.h.fill(0.0);
            } else {
                backend.apply_scaling(&work.q, &mut work.h)?;
            }
            backend.f_mul(&work.h, &mut work.eq);
            for (i, &ti) in t.iter().enumerate() {
                work.rhs_y[(i, 0)] = work.eq[i] - ti;
            }
            backend.f_mul(u, &mut work.eq);
            for i in 0..eq {
                work.rhs_y[(i, 0)] -= work.eq[i];
            }
            if eq > 0 {
                backend.solve_schur_in_place(&mut work.rhs_y)?;
            }
        }
        for i in 0..eq {
            out[n + i] = work.rhs_y[(i, 0)];
        }
        backend.ft_mul(&out[n..n + eq], &mut work.ft);
        for i in 0..n {
            out[n + eq + i] = work.ft[i] - work.q[i];
        }
        if !square_root {
            backend.apply_scaling(&out[n + eq..], &mut work.h)?;
        }
        let d = backend.diagonal();
        for i in 0..n {
            out[i] = -(work.h[i] + u[i]) / d[i];
        }
        backend.recover_singletons(t, &mut out[..n]);
        finite(out, "structured Schur solution")
    }

    // `work.h` must hold `H v` for `x`, computed by `solve_once` or the caller.
    pub(crate) fn residual_with_congruence(
        backend: &B,
        rhs: &[f64],
        x: &[f64],
        error: &mut [f64],
        work: &mut Work,
    ) -> Result<f64> {
        let (n, eq) = backend.dims();
        let (px, y, v) = (&x[..n], &x[n..n + eq], &x[n + eq..]);
        backend.ft_mul(y, &mut work.ft);
        let d = backend.diagonal();
        for i in 0..n {
            error[i] = rhs[i] + d[i] * (v[i] - work.ft[i]);
            work.q[i] = d[i] * px[i];
        }
        backend.f_mul(&work.q, &mut work.eq);
        for i in 0..eq {
            error[n + i] = rhs[n + i] - work.eq[i];
        }
        for i in 0..n {
            error[n + eq + i] = rhs[n + eq + i] + work.q[i] + work.h[i];
        }
        finite(error, "structured Schur refinement residual")?;
        Ok(crate::linalg::inf_norm(error))
    }

    #[cfg(test)]
    pub(crate) fn residual(
        backend: &mut B,
        rhs: &[f64],
        x: &[f64],
        error: &mut [f64],
        work: &mut Work,
    ) -> Result<f64> {
        let (n, eq) = backend.dims();
        backend.apply_scaling(&x[n + eq..], &mut work.h)?;
        Self::residual_with_congruence(backend, rhs, x, error, work)
    }

    fn refined(&mut self, settings: &IpmSettings) -> Result<()> {
        let backend = &mut self.backend;
        let work = &mut self.work;
        Self::solve_once(backend, &self.rhs, &mut self.solution, work)?;
        if !settings.iterative_refinement_enable {
            return Ok(());
        }
        self.hv.copy_from_slice(&work.h);
        let mut norm = Self::residual_with_congruence(
            backend,
            &self.rhs,
            &self.solution,
            &mut self.error,
            work,
        )?;
        let normb = crate::linalg::inf_norm(&self.rhs);
        let tolerance =
            settings.iterative_refinement_abstol + settings.iterative_refinement_reltol * normb;
        let first = norm;
        let mut steps = 0usize;
        let log = std::env::var_os("HF_IR_LOG").is_some();
        for _ in 0..settings.iterative_refinement_max_iter {
            steps += 1;
            if norm <= tolerance {
                break;
            }
            Self::solve_once(backend, &self.error, &mut self.trial, work)?;
            for (x, &current) in self.trial.iter_mut().zip(&self.solution) {
                *x += current;
            }
            // Accumulate `H(v + dv) = H v + H dv` using the `H dv` just computed
            // on the small correction `dv` instead of reapplying `H` to `fl(v + dv)`.
            for ((dst, &cur), &dh) in self.trial_hv.iter_mut().zip(&self.hv).zip(&work.h) {
                *dst = cur + dh;
            }
            work.h.copy_from_slice(&self.trial_hv);
            let next = Self::residual_with_congruence(
                backend,
                &self.rhs,
                &self.trial,
                &mut self.error,
                work,
            )?;
            let ratio = norm / next;
            if ratio < settings.iterative_refinement_stop_ratio {
                if ratio > 1.0 {
                    std::mem::swap(&mut self.solution, &mut self.trial);
                    std::mem::swap(&mut self.hv, &mut self.trial_hv);
                    norm = next;
                }
                break;
            }
            std::mem::swap(&mut self.solution, &mut self.trial);
            std::mem::swap(&mut self.hv, &mut self.trial_hv);
            norm = next;
        }
        if log {
            eprintln!(
                "HF_IR b {normb:.3e} tol {tolerance:.3e} r0 {first:.3e} r {norm:.3e} steps {steps}"
            );
        }
        // Match upstream's finite-result convention; original-data acceptance
        // is independently enforced after the outer solve.
        finite(&self.solution, "refined structured Schur solution")
    }
}

impl<B: SchurBackend> KktSolver for StructuredKkt<B> {
    fn use_affine_slack_recovery(&self) -> bool {
        self.backend.use_affine_slack_recovery()
    }

    fn update(&mut self, cones: &CompositeCone, _settings: &IpmSettings) -> bool {
        let __t0 = std::time::Instant::now();
        let __g = Guard(crate::prof::KKT_UPDATE, __t0);
        self.factor_ready = self.valid && self.backend.refresh(cones).is_ok();
        self.factor_ready
    }

    fn set_rhs(&mut self, x: &[f64], z: &[f64]) {
        let (n, eq) = self.backend.dims();
        if x.len() != n || z.len() != n + eq {
            self.valid = false;
            return;
        }
        self.rhs[..x.len()].copy_from_slice(x);
        self.rhs[x.len()..].copy_from_slice(z);
    }

    fn solve(
        &mut self,
        x: Option<&mut [f64]>,
        z: Option<&mut [f64]>,
        settings: &IpmSettings,
    ) -> bool {
        let __g = Guard(crate::prof::KKT_SOLVE, std::time::Instant::now());
        crate::prof::count(crate::prof::N_KKT);
        if !self.valid || !self.factor_ready || self.refined(settings).is_err() {
            return false;
        }
        let (n, eq) = self.backend.dims();
        if let Some(x) = x {
            if x.len() != n {
                return false;
            }
            x.copy_from_slice(&self.solution[..n]);
        }
        if let Some(z) = z {
            if z.len() != n + eq {
                return false;
            }
            z.copy_from_slice(&self.solution[n..]);
        }
        true
    }

    fn linear_solver_info(&self) -> LinearSolverInfo {
        self.backend.solver_info()
    }
}

struct Guard(usize, std::time::Instant);
impl Drop for Guard {
    fn drop(&mut self) {
        crate::prof::add(self.0, self.1);
    }
}
