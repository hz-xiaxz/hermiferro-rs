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

    /// Optional exact recovery of singleton-pinned primal coordinates from `E x = t`.
    fn recover_singletons(&self, _t: &[f64], _out_x: &mut [f64]) {}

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
    krylov_budget: usize,
    accurate: bool,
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
            krylov_budget: 0,
            accurate: true,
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
        backend.apply_scaling(&work.q, &mut work.h)?;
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
        for i in 0..eq {
            out[n + i] = work.rhs_y[(i, 0)];
        }
        backend.ft_mul(&out[n..n + eq], &mut work.ft);
        for i in 0..n {
            out[n + eq + i] = work.ft[i] - work.q[i];
        }
        backend.apply_scaling(&out[n + eq..], &mut work.h)?;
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
        self.accurate = true;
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
        let ir_norm = norm;
        let mut krylov = 0usize;
        let budget = self.krylov_budget;
        if norm > tolerance && budget > 0 {
            // Iterative refinement stalled: the factored Schur matrix is too
            // far from the exact one in some directions. `self.error` may hold
            // a rejected trial's residual, so recompute it for the solution.
            work.h.copy_from_slice(&self.hv);
            norm = Self::residual_with_congruence(
                backend,
                &self.rhs,
                &self.solution,
                &mut self.error,
                work,
            )?;
            let (next, its) = fgmres(
                backend,
                work,
                &self.rhs,
                &mut self.solution,
                &mut self.hv,
                &mut self.error,
                &mut self.trial,
                &mut self.trial_hv,
                norm,
                tolerance,
                budget,
            )?;
            norm = next;
            krylov = its;
        }
        self.accurate = norm <= tolerance;
        if log {
            eprintln!(
                "HF_IR b {normb:.3e} tol {tolerance:.3e} r0 {first:.3e} r {ir_norm:.3e} steps {steps} gmres {krylov} r {norm:.3e}"
            );
        }
        // Match upstream's finite-result convention; original-data acceptance
        // is independently enforced after the outer solve.
        finite(&self.solution, "refined structured Schur solution")
    }
}

impl<B: SchurBackend> KktSolver for StructuredKkt<B> {
    fn set_krylov_budget(&mut self, iterations: usize) {
        self.krylov_budget = iterations;
    }

    fn last_solve_accurate(&self) -> bool {
        self.accurate
    }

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

/// Krylov vectors kept per FGMRES cycle.
const GMRES_RESTART: usize = 30;

fn gmres_log() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("HF_IR_LOG").is_ok_and(|v| v == "2"))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Flexible GMRES on the exact structured operator, right-preconditioned by
/// the factored Schur elimination (`solve_once`), started from `solution`
/// with residual `error` (`rhs - K solution`, inf-norm `norm`).
///
/// Plain refinement contracts the error by the distance of the preconditioned
/// operator from the identity and stalls once some of its eigenvalues are far
/// from 1: near the end of a degenerate SDP the Schur matrix has a near-null
/// space below its rounding error, and a regularized factor maps those
/// directions to `lambda / delta`. FGMRES still converges there. A cycle's
/// update is kept only if it lowers the true residual, which bounds the
/// accuracy by the rounding of the operator itself. Returns the final
/// inf-norm residual and the iterations used.
#[allow(clippy::too_many_arguments)]
fn fgmres<B: SchurBackend>(
    backend: &mut B,
    work: &mut Work,
    rhs: &[f64],
    solution: &mut Vec<f64>,
    hv: &mut Vec<f64>,
    error: &mut [f64],
    trial: &mut Vec<f64>,
    trial_hv: &mut Vec<f64>,
    mut norm: f64,
    tolerance: f64,
    budget: usize,
) -> Result<(f64, usize)> {
    let size = rhs.len();
    let restart = budget.min(GMRES_RESTART);
    let zeros = vec![0.0; size];
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(restart + 1);
    let mut precond: Vec<Vec<f64>> = Vec::with_capacity(restart);
    let mut hprecond: Vec<Vec<f64>> = Vec::with_capacity(restart);
    let mut used = 0usize;
    while used < budget && norm > tolerance {
        let beta = dot(error, error).sqrt();
        if !(beta.is_finite() && beta > 0.0) {
            break;
        }
        basis.clear();
        precond.clear();
        hprecond.clear();
        basis.push(error.iter().map(|v| v / beta).collect());
        // hess[j] is column j of the Hessenberg matrix (length restart + 1).
        let mut hess: Vec<Vec<f64>> = Vec::with_capacity(restart);
        let (mut cs, mut sn) = (vec![0.0; restart], vec![0.0; restart]);
        let mut g = vec![0.0; restart + 1];
        g[0] = beta;
        let cycle = restart.min(budget - used);
        for j in 0..cycle {
            let mut z = vec![0.0; size];
            StructuredKkt::<B>::solve_once(backend, &basis[j], &mut z, work)?;
            let hz = work.h.clone();
            let mut w = vec![0.0; size];
            // `solve_once` leaves `work.h = H z_v`; K z = -(0 - K z).
            StructuredKkt::<B>::residual_with_congruence(backend, &zeros, &z, &mut w, work)?;
            for v in &mut w {
                *v = -*v;
            }
            let mut col = vec![0.0; restart + 1];
            for _ in 0..2 {
                for (i, vi) in basis.iter().enumerate() {
                    let h = dot(&w, vi);
                    col[i] += h;
                    for (wk, &vk) in w.iter_mut().zip(vi) {
                        *wk -= h * vk;
                    }
                }
            }
            let hn = dot(&w, &w).sqrt();
            col[j + 1] = hn;
            for i in 0..j {
                let t = cs[i] * col[i] + sn[i] * col[i + 1];
                col[i + 1] = -sn[i] * col[i] + cs[i] * col[i + 1];
                col[i] = t;
            }
            let r = col[j].hypot(col[j + 1]);
            let (c, s) = if r > 0.0 {
                (col[j] / r, col[j + 1] / r)
            } else {
                (1.0, 0.0)
            };
            cs[j] = c;
            sn[j] = s;
            col[j] = r;
            col[j + 1] = 0.0;
            g[j + 1] = -s * g[j];
            g[j] *= c;
            hess.push(col);
            precond.push(z);
            hprecond.push(hz);
            used += 1;
            if gmres_log() {
                eprintln!("HF_GM j {j} est {:.3e}", g[j + 1].abs());
            }
            if g[j + 1].abs() <= 0.5 * tolerance || hn.is_nan() || hn <= f64::EPSILON * beta {
                break;
            }
            basis.push(w.iter().map(|v| v / hn).collect());
        }
        let k = hess.len();
        let mut y = vec![0.0; k];
        for i in (0..k).rev() {
            let mut acc = g[i];
            for (l, yl) in y.iter().enumerate().skip(i + 1) {
                acc -= hess[l][i] * yl;
            }
            y[i] = acc / hess[i][i];
        }
        if y.iter().any(|v| !v.is_finite()) {
            break;
        }
        trial.copy_from_slice(solution);
        trial_hv.copy_from_slice(hv);
        for ((yi, z), hz) in y.iter().zip(&precond).zip(&hprecond) {
            for (t, &zk) in trial.iter_mut().zip(z) {
                *t += yi * zk;
            }
            for (t, &hk) in trial_hv.iter_mut().zip(hz) {
                *t += yi * hk;
            }
        }
        work.h.copy_from_slice(trial_hv);
        let next = StructuredKkt::<B>::residual_with_congruence(backend, rhs, trial, error, work)?;
        if gmres_log() {
            eprintln!("HF_GM cycle true {next:.3e} from {norm:.3e}");
        }
        if next.is_nan() || next >= norm {
            break;
        }
        std::mem::swap(solution, trial);
        std::mem::swap(hv, trial_hv);
        norm = next;
    }
    Ok((norm, used))
}
