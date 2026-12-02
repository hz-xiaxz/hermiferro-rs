//! General canonical conic solving through hermiferro's native HSD-IPM, with original-data checks.
use crate::ipm::{
    CandidateCheck, ConeSpec, CscMatrix, HermitianEigenChecker, IpmSettings, IpmSolution,
    IpmSolver, IpmStatus, soc_violation,
};
use crate::linalg::{self, dot, inf_norm, norm};
use crate::{CanonicalProblem, Error, Result, finite};
use serde::{Deserialize, Serialize};
use std::time::Instant;

mod rank;

#[derive(Debug, Serialize)]
pub struct Residuals {
    pub primal_affine: f64,
    pub dual_affine: f64,
    pub relative_gap: f64,
    pub complementarity: f64,
    pub primal_objective: f64,
    pub dual_objective: f64,
    pub primal_variable_objective: f64,
    pub dual_variable_objective: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GeneralSettings {
    pub tolerance: f64,
    pub max_iterations: usize,
    pub seconds: f64,
    pub chordal_decomposition: bool,
    pub block_schur: bool,
    pub num_threads: usize,
    pub block_schur_bytes: Option<usize>,
    pub verbose: bool,
    /// Build the IPM model without equality coefficients below this fraction
    /// of their row's 2-norm; 0 keeps every coefficient. Candidates are still
    /// checked against the unmodified data.
    pub drop_tolerance: f64,
}
impl Default for GeneralSettings {
    fn default() -> Self {
        Self {
            tolerance: 1e-9,
            max_iterations: 200,
            seconds: 30.0,
            chordal_decomposition: false,
            block_schur: true,
            num_threads: 1,
            block_schur_bytes: None,
            verbose: false,
            drop_tolerance: 0.0,
        }
    }
}
#[derive(Debug, Serialize)]
pub struct CertificateResiduals {
    pub normalization: f64,
    pub affine: f64,
    pub cone: f64,
}
impl CertificateResiduals {
    fn accepted(&self, tolerance: f64) -> bool {
        [self.normalization, self.affine, self.cone]
            .iter()
            .all(|v| v.is_finite() && *v <= tolerance)
    }
}
#[derive(Debug, Serialize)]
pub struct GeneralSolution {
    pub engine: String,
    pub upstream_status: String,
    pub optimizer_seconds: f64,
    pub requested_tolerance: f64,
    pub optimizer_tolerance: f64,
    pub equality_rows_removed: usize,
    pub blas_backend: String,
    pub status: String,
    pub solution_kind: String,
    pub x: Vec<f64>,
    pub s: Vec<f64>,
    pub z: Vec<f64>,
    pub iterations: usize,
    pub seconds: f64,
    pub primal_objective: Option<f64>,
    pub dual_objective: Option<f64>,
    pub internal_errors: Option<Residuals>,
    pub certificate_residuals: Option<CertificateResiduals>,
    pub primal_cone_violation: Option<f64>,
    pub dual_cone_violation: Option<f64>,
    pub kkt_backend: String,
    /// Dense or sparse factor and solve provider selected for the block-Schur path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schur_backend: Option<String>,
    pub diagnostics: Vec<String>,
}
fn multiply(p: &CanonicalProblem, x: &[f64], transpose: bool) -> Vec<f64> {
    let mut out = vec![0.; if transpose { p.c.len() } else { p.b.len() }];
    for ((&r, &c), &v) in p.a.row.iter().zip(&p.a.col).zip(&p.a.value) {
        if transpose {
            out[c] += v * x[r];
        } else {
            out[r] += v * x[c];
        }
    }
    out
}
fn cone_violation(p: &CanonicalProblem, v: &[f64], dual: bool) -> Result<f64> {
    finite(v, "candidate cone vector")?;
    let mut violation = if dual { 0.0 } else { norm(&v[..p.zero_rows]) };
    let mut offset = p.zero_rows;
    let hermitian = p.hermitian_mask()?;
    let soc = p.soc_mask(&hermitian)?;
    let mut hermitian_checker = HermitianEigenChecker::default();
    for (index, &block) in p.blocks.iter().enumerate() {
        let width = p.cone_block_width(index, hermitian[index], soc[index])?;
        let slice = &v[offset..offset + width];
        let local = if hermitian[index] {
            (-hermitian_checker.min_eigenvalue(slice, block as usize)?).max(0.0)
        } else if soc[index] {
            soc_violation(slice)
        } else if block < 0 {
            slice.iter().fold(0.0_f64, |m, x| m.max(-x))
        } else {
            let matrix = linalg::smat(slice, block as usize)?;
            (-linalg::min_eigenvalue(&matrix)?).max(0.0)
        };
        violation = violation.max(local);
        offset += width;
    }
    Ok(violation)
}
/// Check a normalized Farkas multiplier against the original canonical data.
pub fn check_primal_infeasibility(p: &CanonicalProblem, z: &[f64]) -> Result<CertificateResiduals> {
    p.validate()?;
    if z.len() != p.b.len() {
        return Err(Error::new("certificate dimension mismatch"));
    }
    finite(z, "certificate")?;
    Ok(CertificateResiduals {
        normalization: (dot(&p.b, z) + 1.0).abs(),
        affine: norm(&multiply(p, z, true)),
        cone: cone_violation(p, z, true)?,
    })
}
/// Check a normalized primal recession direction against the original data.
pub fn check_dual_infeasibility(
    p: &CanonicalProblem,
    x: &[f64],
    s: &[f64],
) -> Result<CertificateResiduals> {
    p.validate()?;
    if x.len() != p.c.len() || s.len() != p.b.len() {
        return Err(Error::new("certificate dimension mismatch"));
    }
    finite(x, "certificate")?;
    finite(s, "certificate")?;
    let mut affine = multiply(p, x, false);
    for (a, s) in affine.iter_mut().zip(s) {
        *a += s;
    }
    Ok(CertificateResiduals {
        normalization: (dot(&p.c, x) + 1.0).abs(),
        affine: norm(&affine),
        cone: cone_violation(p, s, false)?,
    })
}

/// A subset of the original equality rows, with all cone rows retained.
pub(crate) struct EqualityReduction {
    kept_rows: Vec<usize>,
    pub(crate) zero_rows: usize,
    pub(crate) a: CscMatrix,
    pub(crate) b: Vec<f64>,
}
impl EqualityReduction {
    pub(crate) fn new(p: &CanonicalProblem) -> Self {
        let mut rows = vec![Vec::new(); p.zero_rows];
        for ((&r, &c), &v) in p.a.row.iter().zip(&p.a.col).zip(&p.a.value) {
            if r < p.zero_rows && v != 0.0 {
                rows[r].push((c, v));
            }
        }
        let mut seen = std::collections::HashSet::new();
        let mut kept_rows = Vec::new();
        for (r, row) in rows.iter_mut().enumerate() {
            row.sort_unstable_by_key(|entry| entry.0);
            if row.is_empty() && p.b[r] == 0.0 {
                continue;
            }
            let leading = row.first().map_or(p.b[r], |entry| entry.1);
            let sign = if leading < 0.0 { -1.0 } else { 1.0 };
            // Normalize signed zeros only. Every nonzero coefficient retains its
            // exact magnitude; opposite rows differ solely by sign.
            let bits = |v: f64| if v == 0.0 { 0 } else { (sign * v).to_bits() };
            let key = (
                row.iter().map(|&(c, v)| (c, bits(v))).collect::<Vec<_>>(),
                bits(p.b[r]),
            );
            if seen.insert(key) {
                kept_rows.push(r);
            }
        }
        Self::from_kept_equalities(p, kept_rows)
    }

    fn from_kept_equalities(p: &CanonicalProblem, mut kept_rows: Vec<usize>) -> Self {
        let zero_rows = kept_rows.len();
        kept_rows.extend(p.zero_rows..p.b.len());
        let mut mapping = vec![usize::MAX; p.b.len()];
        for (new, &old) in kept_rows.iter().enumerate() {
            mapping[old] = new;
        }
        let mut row = Vec::new();
        let mut col = Vec::new();
        let mut value = Vec::new();
        for ((&r, &c), &v) in p.a.row.iter().zip(&p.a.col).zip(&p.a.value) {
            if mapping[r] != usize::MAX {
                row.push(mapping[r]);
                col.push(c);
                value.push(v);
            }
        }
        let a = CscMatrix::new_from_triplets(kept_rows.len(), p.c.len(), row, col, value);
        let b = kept_rows.iter().map(|&r| p.b[r]).collect();
        Self {
            kept_rows,
            zero_rows,
            a,
            b,
        }
    }
    pub(crate) fn restore(
        &self,
        p: &CanonicalProblem,
        values: &[f64],
        slack: bool,
    ) -> Result<Vec<f64>> {
        if values.len() != self.kept_rows.len() {
            return Err(Error::new(
                "IPM solver returned incompatible reduced row dimensions",
            ));
        }
        let mut original = vec![0.0; p.b.len()];
        // Embed the reduced multiplier by assigning zero to discarded rows.
        // Kept coefficients and right-hand sides are original, so A'z and b'z
        // are preserved without recovering a particular choice of multipliers.
        for (&old, &v) in self.kept_rows.iter().zip(values) {
            if !slack || old >= p.zero_rows {
                original[old] = v;
            }
        }
        Ok(original)
    }
}

pub fn solve(p: &CanonicalProblem, settings: &GeneralSettings) -> Result<GeneralSolution> {
    let started = Instant::now();
    p.validate()?;
    if settings.chordal_decomposition {
        return Err(Error::new(
            "chordal_decomposition is not supported by the native IPM engine; decompose sparsity upstream",
        ));
    }
    if !settings.tolerance.is_finite()
        || settings.tolerance <= 0.0
        || settings.tolerance >= 1.0
        || settings.max_iterations == 0
        || !settings.seconds.is_finite()
        || settings.seconds <= 0.0
        || settings.num_threads == 0
        || settings.block_schur_bytes == Some(0)
        || !(0.0..1.0).contains(&settings.drop_tolerance)
    {
        return Err(Error::new(
            "general requires 0 < tolerance < 1, positive finite seconds, positive max_iterations, positive num_threads/block_schur_bytes, and 0 <= drop_tolerance < 1",
        ));
    }
    if settings.drop_tolerance > 0.0 {
        let mut model = p.clone_without_document();
        let dropped = model.drop_small_equality_coefficients(settings.drop_tolerance);
        if dropped > 0 {
            let inner = GeneralSettings {
                drop_tolerance: 0.0,
                ..settings.clone()
            };
            let out = solve(&model, &inner)?;
            return recheck_unmodified(p, out, dropped, started);
        }
    }
    let max_iter = u32::try_from(settings.max_iterations)
        .map_err(|_| Error::new("general max_iterations exceeds u32"))?;
    let _ = u32::try_from(settings.num_threads)
        .map_err(|_| Error::new("general num_threads exceeds u32"))?;
    #[cfg(all(target_os = "linux", target_env = "gnu", feature = "native-lapack"))]
    if !p.hermitian_blocks.is_empty() {
        crate::native_lapack::check_openblas_lp64()?;
    }
    let reduction = EqualityReduction::new(p);
    let mut cones = Vec::new();
    if reduction.zero_rows > 0 {
        cones.push(ConeSpec::Zero(reduction.zero_rows));
    }
    let hermitian = p.hermitian_mask()?;
    let soc = p.soc_mask(&hermitian)?;
    for (index, &block) in p.blocks.iter().enumerate() {
        cones.push(if hermitian[index] {
            ConeSpec::HermitianPsd(block as usize)
        } else if soc[index] {
            ConeSpec::SecondOrder(block as usize)
        } else if block < 0 {
            ConeSpec::Nonnegative(block.unsigned_abs() as usize)
        } else {
            ConeSpec::RealPsd(block as usize)
        });
    }
    let tol = settings.tolerance;
    // The native IPM uses scaled norms for stopping. A fixed conservative
    // margin gives the original-data checks room to meet the requested tolerance.
    // Acceptance below uses tol exactly for every candidate.
    let optimizer_tolerance = 0.1 * tol;
    if optimizer_tolerance == 0.0 {
        return Err(Error::new(
            "general tolerance is too small for optimizer stopping",
        ));
    }
    let cfg = IpmSettings {
        verbose: settings.verbose,
        max_iter,
        time_limit: settings.seconds,
        tol_gap_abs: optimizer_tolerance,
        tol_gap_rel: optimizer_tolerance,
        tol_feas: optimizer_tolerance,
        tol_infeas_abs: optimizer_tolerance,
        tol_infeas_rel: optimizer_tolerance,
        iterative_refinement_abstol: 1e-12_f64.min(0.1 * optimizer_tolerance),
        ..IpmSettings::default()
    };
    let native_schur = settings.block_schur && !p.hermitian_blocks.is_empty();
    let mut run = SolveRun {
        p,
        started,
        requested_tolerance: tol,
        native_schur_requested: native_schur,
        block_schur_bytes: settings
            .block_schur_bytes
            .unwrap_or(crate::schur::MAX_SCHUR_BYTES),
        num_threads: crate::parallel::worker_count(settings.num_threads),
        iterations: 0,
        optimizer_seconds: 0.0,
    };
    if native_schur {
        return run.solve_hermitian(&reduction, &cones, cfg);
    }
    let backend =
        if settings.block_schur && crate::block_kkt::eligible(&reduction.a, &reduction.b, &cones) {
            KktBackend::RealSchur
        } else {
            KktBackend::Generic
        };
    if backend == KktBackend::Generic
        && p.hermitian_blocks.is_empty()
        && p.blocks
            .iter()
            .enumerate()
            .any(|(i, &block)| !soc[i] && block > 1)
    {
        return run.solve_real_psd(&reduction, &cones, cfg);
    }
    run.attempt(&reduction, &cones, cfg, backend, false)
}

#[derive(Clone, Copy, PartialEq)]
enum KktBackend {
    Generic,
    RealSchur,
    HermitianSchur,
}

#[derive(Default)]
struct CandidatePoints {
    accepted: Option<GeneralSolution>,
    best_rejected: Option<GeneralSolution>,
    first_rejection: Option<String>,
}

struct SolveRun<'a> {
    p: &'a CanonicalProblem,
    started: Instant,
    requested_tolerance: f64,
    native_schur_requested: bool,
    block_schur_bytes: usize,
    num_threads: usize,
    iterations: u32,
    optimizer_seconds: f64,
}

impl SolveRun<'_> {
    fn solve_real_psd(
        &mut self,
        reduction: &EqualityReduction,
        cones: &[ConeSpec],
        cfg: IpmSettings,
    ) -> Result<GeneralSolution> {
        let mut first = self.attempt(reduction, cones, cfg.clone(), KktBackend::Generic, false)?;
        if first.kkt_backend != "qdldl"
            || !matches!(
                first.status.as_str(),
                "almost_solved" | "insufficient_progress" | "validation_failed"
            )
            || self.iterations >= cfg.max_iter
            || self.started.elapsed().as_secs_f64() >= cfg.time_limit
        {
            return Ok(first);
        }

        let time_limit = cfg.time_limit;
        let retry = self.attempt(reduction, cones, cfg, KktBackend::Generic, true);
        let failure = match retry {
            Ok(mut out)
                if self.started.elapsed().as_secs_f64() < time_limit
                    && (out.status == "solved" || out.solution_kind.ends_with("_certificate")) =>
            {
                out.diagnostics.push(format!(
                    "Real PSD QDLDL retry affine slack recovery succeeded after {} (upstream {})",
                    first.status, first.upstream_status
                ));
                return Ok(out);
            }
            Ok(out) => format!(
                "{} (upstream {}){}",
                out.status,
                out.upstream_status,
                candidate_errors_description(&out)
            ),
            Err(error) => error.to_string(),
        };
        first.diagnostics.push(format!(
            "Real PSD QDLDL retry affine slack recovery did not produce a result within the requested accuracy and limits ({failure})"
        ));
        first.iterations = self.iterations as usize;
        first.optimizer_seconds = self.optimizer_seconds;
        first.seconds = self.started.elapsed().as_secs_f64();
        Ok(first)
    }

    fn solve_hermitian(
        &mut self,
        reduction: &EqualityReduction,
        cones: &[ConeSpec],
        cfg: IpmSettings,
    ) -> Result<GeneralSolution> {
        let ranked = (|| {
            if reduction.b[reduction.zero_rows..].iter().any(|&v| v != 0.0) {
                return Err(Error::new("Hermitian Schur requires zero cone offsets"));
            }
            let layout = crate::hermitian_kkt::Layout::new(&reduction.a, cones)?;
            reduction.reduce_rank(
                self.p,
                &layout,
                self.started,
                cfg.time_limit,
                self.num_threads,
            )
        })();
        let (reason, unsuccessful) = match ranked {
            Ok(ranked) => {
                let mut native_cones = cones.to_vec();
                if let Some(ranked) = &ranked {
                    native_cones[0] = ConeSpec::Zero(ranked.zero_rows);
                }
                let attempt = self.attempt(
                    ranked.as_ref().unwrap_or(reduction),
                    &native_cones,
                    cfg.clone(),
                    KktBackend::HermitianSchur,
                    false,
                );
                match attempt {
                    Ok(out)
                        if out.status == "solved"
                            || out.solution_kind.ends_with("_certificate")
                            || self.iterations >= cfg.max_iter
                            || self.started.elapsed().as_secs_f64() >= cfg.time_limit =>
                    {
                        return Ok(out);
                    }
                    Ok(out) => (native_failure(&out), Some(out)),
                    Err(error) if self.iterations >= cfg.max_iter => return Err(error),
                    Err(error) => (error.to_string(), None),
                }
            }
            Err(error) => (error.to_string(), None),
        };
        // Let the generic solver see the full equality system, including rows
        // with possible RHS contradictions that can enter a Farkas certificate.
        if self.started.elapsed().as_secs_f64() < cfg.time_limit
            && let Err(error) = check_generic_hermitian_allocation(cones)
        {
            if let Some(mut out) = unsuccessful {
                out.diagnostics.push(error.to_string());
                return Ok(out);
            }
            return Err(Error::new(format!(
                "Hermitian block-Schur unavailable ({reason}). {error}"
            )));
        }
        let mut out = self.attempt(reduction, cones, cfg, KktBackend::Generic, false)?;
        if out.status != "solved"
            && !out.solution_kind.ends_with("_certificate")
            && let Some(mut native) = unsuccessful
        {
            let native_err = solution_max_error(&native);
            let fallback_err = solution_max_error(&out);
            if native_err < fallback_err {
                native.iterations = self.iterations as usize;
                native.optimizer_seconds = self.optimizer_seconds;
                native.seconds = self.started.elapsed().as_secs_f64();
                native.diagnostics.push(format!(
                    "Retained Hermitian block-Schur candidate (max residual {native_err:e}) over generic QDLDL fallback ({}, max residual {fallback_err:e})",
                    out.status
                ));
                return Ok(native);
            }
            out.diagnostics
                .push(format!("Hermitian block-Schur fallback ({reason})"));
            out.diagnostics.extend(native.diagnostics);
            return Ok(out);
        }
        out.diagnostics
            .push(format!("Hermitian block-Schur fallback ({reason})"));
        if let Some(unsuccessful) = unsuccessful {
            out.diagnostics.extend(unsuccessful.diagnostics);
        }
        Ok(out)
    }

    fn attempt(
        &mut self,
        reduction: &EqualityReduction,
        cones: &[ConeSpec],
        mut cfg: IpmSettings,
        backend: KktBackend,
        real_psd_retry: bool,
    ) -> Result<GeneralSolution> {
        let p = self.p;
        let optimizer_tolerance = cfg.tol_feas;
        let started = self.started;
        cfg.max_iter -= self.iterations;
        let enforce_wall_time = self.native_schur_requested || real_psd_retry;
        if enforce_wall_time {
            cfg.time_limit -= started.elapsed().as_secs_f64();
            if cfg.time_limit <= 0.0 {
                return Ok(self.empty_solution(reduction, optimizer_tolerance));
            }
        }
        let time_limit = cfg.time_limit;
        let setup_started = Instant::now();
        let max_schur_bytes = self.block_schur_bytes;
        let num_threads = self.num_threads;
        let solver = match backend {
            KktBackend::HermitianSchur => {
                let ir_tol = (1e-3 * optimizer_tolerance).max(1e-15);
                let mut schur_cfg = cfg;
                schur_cfg.max_centrality_correctors = 1;
                schur_cfg.candidate_check_tol = Some(self.requested_tolerance);
                schur_cfg.iterative_refinement_abstol =
                    schur_cfg.iterative_refinement_abstol.min(ir_tol);
                schur_cfg.iterative_refinement_reltol =
                    schur_cfg.iterative_refinement_reltol.min(ir_tol);
                schur_cfg.iterative_refinement_stop_ratio = 2.0;
                IpmSolver::new_with_kkt_solver(
                    &p.c,
                    &reduction.a,
                    &reduction.b,
                    cones,
                    schur_cfg.with_threads(num_threads),
                    true,
                    |data, cones, settings| {
                        crate::hermitian_kkt::factory_with_options(
                            data,
                            cones,
                            settings,
                            max_schur_bytes,
                            num_threads,
                        )
                    },
                )
            }
            KktBackend::RealSchur => {
                let ir_tol = (1e-3 * optimizer_tolerance).max(1e-15);
                let mut schur_cfg = cfg;
                schur_cfg.max_centrality_correctors = 1;
                schur_cfg.candidate_check_tol = Some(self.requested_tolerance);
                schur_cfg.iterative_refinement_abstol =
                    schur_cfg.iterative_refinement_abstol.min(ir_tol);
                schur_cfg.iterative_refinement_reltol =
                    schur_cfg.iterative_refinement_reltol.min(ir_tol);
                schur_cfg.iterative_refinement_stop_ratio = 2.0;
                IpmSolver::new_with_kkt_solver(
                    &p.c,
                    &reduction.a,
                    &reduction.b,
                    cones,
                    schur_cfg.with_threads(num_threads),
                    true,
                    |data, cones, settings| {
                        crate::block_kkt::factory_with_options(
                            data,
                            cones,
                            settings,
                            max_schur_bytes,
                            num_threads,
                        )
                    },
                )
            }
            KktBackend::Generic => {
                let mut generic_cfg = cfg;
                if real_psd_retry {
                    let ir_tol = (1e-3 * optimizer_tolerance).max(1e-15);
                    generic_cfg.max_centrality_correctors = 1;
                    generic_cfg.min_terminate_step_length = 1e-6;
                    generic_cfg.candidate_check_tol = Some(self.requested_tolerance);
                    generic_cfg.iterative_refinement_abstol =
                        generic_cfg.iterative_refinement_abstol.min(ir_tol);
                    generic_cfg.iterative_refinement_reltol =
                        generic_cfg.iterative_refinement_reltol.min(ir_tol);
                }
                IpmSolver::new_with_threads(
                    &p.c,
                    &reduction.a,
                    &reduction.b,
                    cones,
                    generic_cfg,
                    num_threads,
                )
            }
        };
        let setup_seconds = setup_started.elapsed().as_secs_f64();
        let mut solver = solver.map_err(|e| {
            self.optimizer_seconds += setup_seconds;
            Error::new(format!("IPM setup: {e}"))
        })?;
        if real_psd_retry {
            solver.enable_affine_slack_recovery_for_real_psd();
        }
        if enforce_wall_time && setup_seconds >= time_limit {
            self.optimizer_seconds += setup_seconds;
            return Ok(self.empty_solution(reduction, optimizer_tolerance));
        }
        let candidates = self.solve_checked(&mut solver, reduction, optimizer_tolerance, backend);
        let raw = &solver.solution;
        self.iterations += raw.iterations;
        self.optimizer_seconds += setup_seconds + raw.solve_time;
        let mut out = if let Some(accepted) = candidates.accepted {
            accepted
        } else {
            let final_point = self.check_candidate(raw, reduction, optimizer_tolerance)?;
            // If RealSchur stalled after a rejected point, keep the lower
            // original-data error and report the actual termination status.
            if let Some(mut prior) = candidates.best_rejected
                && matches!(
                    raw.status,
                    IpmStatus::InsufficientProgress
                        | IpmStatus::NumericalError
                        | IpmStatus::AlmostSolved
                        | IpmStatus::MaxIterations
                        | IpmStatus::MaxTime
                )
                && solution_max_error(&prior) < solution_max_error(&final_point)
            {
                prior.diagnostics.push(format!(
                    "Retained real block-Schur point from iteration {} after {}",
                    prior.iterations, final_point.status
                ));
                prior.status = final_point.status;
                prior
            } else {
                final_point
            }
        };
        out.iterations = self.iterations as usize;
        out.optimizer_seconds = self.optimizer_seconds;
        out.upstream_status = status_name(raw.status).into();
        if let Some(rejection) = candidates.first_rejection {
            out.diagnostics.push(rejection);
        }
        let eq_rows = match cones.first() {
            Some(ConeSpec::Zero(m)) => *m,
            _ => 0,
        };
        let dense_lower = eq_rows.saturating_mul(eq_rows.saturating_add(1)) / 2;
        let used_sparse_schur = backend != KktBackend::Generic
            && eq_rows > 0
            && solver.info.linsolver.nnz_l < dense_lower;
        out.kkt_backend = solver.info.linsolver.name.into();
        out.schur_backend = (backend != KktBackend::Generic).then(|| {
            if used_sparse_schur {
                "sparse-colmat-0.34.0-llt".into()
            } else if cfg!(feature = "native-lapack") {
                format!("{}+dpotrs", linalg::cholesky_backend())
            } else {
                linalg::cholesky_backend().into()
            }
        });
        out.seconds = started.elapsed().as_secs_f64();
        Ok(out)
    }

    fn check_candidate(
        &self,
        raw: &IpmSolution,
        reduction: &EqualityReduction,
        optimizer_tolerance: f64,
    ) -> Result<GeneralSolution> {
        let mut out = self.empty_solution(reduction, optimizer_tolerance);
        out.x.clone_from(&raw.x);
        out.s = reduction.restore(self.p, &raw.s, true)?;
        out.z = reduction.restore(self.p, &raw.z, false)?;
        out.iterations = raw.iterations as usize;
        out.status = status_name(raw.status).into();
        check_solution(self.p, out, raw.status, self.started)
    }

    fn solve_checked(
        &self,
        solver: &mut IpmSolver,
        reduction: &EqualityReduction,
        optimizer_tolerance: f64,
        backend: KktBackend,
    ) -> CandidatePoints {
        let check_points = matches!(backend, KktBackend::RealSchur | KktBackend::HermitianSchur);
        let early_only = !check_points && !self.native_schur_requested;
        let mut points = CandidatePoints::default();
        let mut best = f64::INFINITY;
        let mut stalled = 0;
        solver.solve_with_candidate_probe(|raw: &IpmSolution, early_probe: bool| {
            if !early_probe && (early_only || (raw.status == IpmStatus::Solved && !check_points)) {
                return CandidateCheck::Accept;
            }
            let candidate = self.check_candidate(raw, reduction, optimizer_tolerance);
            if early_probe {
                if let Ok(out) = candidate
                    && out.status == "solved"
                {
                    points.accepted = Some(out);
                    return CandidateCheck::Accept;
                }
                return CandidateCheck::Continue;
            }
            let error = match candidate {
                Ok(out) if out.status == "solved" || out.solution_kind.ends_with("_certificate") => {
                    points.accepted = Some(out);
                    return CandidateCheck::Accept;
                }
                Ok(out) => {
                    let kind = match raw.status {
                        IpmStatus::PrimalInfeasible => "primal infeasibility",
                        IpmStatus::DualInfeasible => "dual infeasibility",
                        _ => "native",
                    };
                    points.first_rejection.get_or_insert_with(|| {
                        format!(
                            "Original-data checks rejected the first {kind} candidate at iteration {}{}",
                            raw.iterations,
                            candidate_errors_description(&out),
                        )
                    });
                    let error = solution_max_error(&out);
                    if backend == KktBackend::RealSchur && raw.status == IpmStatus::Solved
                        && error < points.best_rejected.as_ref().map_or(f64::INFINITY, solution_max_error)
                    {
                        points.best_rejected = Some(out);
                    }
                    error
                }
                Err(error) => {
                    points.first_rejection.get_or_insert_with(|| error.to_string());
                    f64::INFINITY
                }
            };
            // The generic path can use the remaining budget to finish a
            // certificate. The structured path can hand off if it stalls.
            if !check_points {
                return CandidateCheck::Continue;
            }
            if error < 0.99 * best {
                best = error;
                stalled = 0;
            } else {
                stalled += 1;
            }
            if stalled >= 2 {
                CandidateCheck::InsufficientProgress
            } else {
                CandidateCheck::Continue
            }
        });
        points
    }

    fn empty_solution(
        &self,
        reduction: &EqualityReduction,
        optimizer_tolerance: f64,
    ) -> GeneralSolution {
        GeneralSolution {
            engine: "hermiferro-ipm".into(),
            upstream_status: "time_limit".into(),
            optimizer_seconds: self.optimizer_seconds,
            requested_tolerance: self.requested_tolerance,
            optimizer_tolerance,
            equality_rows_removed: self.p.zero_rows - reduction.zero_rows,
            blas_backend: if cfg!(feature = "native-lapack") && !self.p.hermitian_blocks.is_empty()
            {
                if cfg!(target_os = "macos") {
                    "colmat-0.34.0+accelerate-lp64-zheevd"
                } else {
                    "colmat-0.34.0+openblas-lp64-zheevd"
                }
            } else {
                "colmat-0.34.0"
            }
            .into(),
            status: "time_limit".into(),
            solution_kind: "none".into(),
            x: Vec::new(),
            s: Vec::new(),
            z: Vec::new(),
            iterations: self.iterations as usize,
            seconds: self.started.elapsed().as_secs_f64(),
            primal_objective: None,
            dual_objective: None,
            internal_errors: None,
            certificate_residuals: None,
            primal_cone_violation: None,
            dual_cone_violation: None,
            kkt_backend: "none".into(),
            schur_backend: None,
            diagnostics: Vec::new(),
        }
    }
}

fn status_name(status: IpmStatus) -> &'static str {
    match status {
        IpmStatus::Solved => "solved",
        IpmStatus::PrimalInfeasible => "primal_infeasible",
        IpmStatus::DualInfeasible => "dual_infeasible",
        IpmStatus::AlmostSolved => "almost_solved",
        IpmStatus::AlmostPrimalInfeasible => "almost_primal_infeasible",
        IpmStatus::AlmostDualInfeasible => "almost_dual_infeasible",
        IpmStatus::MaxIterations => "iteration_limit",
        IpmStatus::MaxTime => "time_limit",
        IpmStatus::NumericalError => "numerical_error",
        IpmStatus::InsufficientProgress => "insufficient_progress",
        IpmStatus::Unsolved => "unsolved",
    }
}

fn check_solution(
    p: &CanonicalProblem,
    mut out: GeneralSolution,
    status: IpmStatus,
    started: Instant,
) -> Result<GeneralSolution> {
    let tol = out.requested_tolerance;
    let primal_cert = matches!(
        status,
        IpmStatus::PrimalInfeasible | IpmStatus::AlmostPrimalInfeasible
    );
    let dual_cert = matches!(
        status,
        IpmStatus::DualInfeasible | IpmStatus::AlmostDualInfeasible
    );
    if primal_cert || dual_cert {
        let denominator = if primal_cert {
            -dot(&p.b, &out.z)
        } else {
            -dot(&p.c, &out.x)
        };
        if denominator.is_finite() && denominator > 0.0 {
            if primal_cert {
                for z in &mut out.z {
                    *z /= denominator;
                }
                out.x.clear();
                out.s.clear();
            } else {
                for x in &mut out.x {
                    *x /= denominator;
                }
                for s in &mut out.s {
                    *s /= denominator;
                }
                out.z.clear();
            }
            let errors = if primal_cert {
                check_primal_infeasibility(p, &out.z)?
            } else {
                check_dual_infeasibility(p, &out.x, &out.s)?
            };
            if errors.accepted(tol) {
                out.solution_kind = if primal_cert {
                    "primal_infeasibility_certificate"
                } else {
                    "dual_infeasibility_certificate"
                }
                .into();
            } else {
                out.status = "certificate_check_failed".into();
                out.diagnostics
                    .push("Original-data certificate checks failed".into());
            }
            out.certificate_residuals = Some(errors);
        } else {
            out.status = "certificate_check_failed".into();
            out.diagnostics
                .push("Certificate has no positive finite normalization".into());
        }
        out.seconds = started.elapsed().as_secs_f64();
        return Ok(out);
    }
    check_point(p, out, status == IpmStatus::Solved, started)
}

fn check_generic_hermitian_allocation(cones: &[ConeSpec]) -> Result<()> {
    // QDLDL stores at least one packed f64 Hessian and several additional
    // arrays of the same length for indexing and factorization.
    let bytes = cones.iter().try_fold(0_usize, |total, cone| {
        if let ConeSpec::HermitianPsd(side) = *cone {
            let width = side.checked_mul(side)?;
            let packed = crate::psd_width(width).ok()?;
            total.checked_add(packed.checked_mul(size_of::<f64>())?)
        } else {
            Some(total)
        }
    });
    if bytes.is_none_or(|bytes| bytes > crate::schur::MAX_SCHUR_BYTES) {
        return Err(Error::new(
            "Generic QDLDL fallback would exceed the 512 MiB allocation guard for the packed Hermitian Hessian",
        ));
    }
    Ok(())
}

fn native_failure(out: &GeneralSolution) -> String {
    let mut reason = format!(
        "native solve returned {} (upstream {}, {} iterations, {:.6} optimizer seconds)",
        out.status, out.upstream_status, out.iterations, out.optimizer_seconds,
    );
    reason.push_str(&candidate_errors_description(out));
    reason
}

fn original_point_errors(out: &GeneralSolution) -> Option<[f64; 6]> {
    let errors = out.internal_errors.as_ref()?;
    Some([
        errors.primal_affine,
        errors.dual_affine,
        errors.relative_gap,
        errors.complementarity,
        out.primal_cone_violation?,
        out.dual_cone_violation?,
    ])
}

fn solution_max_error(out: &GeneralSolution) -> f64 {
    let maximum = |errors: &[f64]| {
        if errors.iter().all(|v| v.is_finite()) {
            errors.iter().copied().fold(0.0, f64::max)
        } else {
            f64::INFINITY
        }
    };
    if let Some(errors) = &out.certificate_residuals {
        maximum(&[errors.normalization, errors.affine, errors.cone])
    } else {
        original_point_errors(out).map_or(f64::INFINITY, |errors| maximum(&errors))
    }
}

fn candidate_errors_description(out: &GeneralSolution) -> String {
    if let Some(errors) = &out.certificate_residuals {
        return format!(
            ", original certificate residuals [normalization {:e}, affine {:e}, cone {:e}]",
            errors.normalization, errors.affine, errors.cone,
        );
    }
    let Some([primal, dual, gap, complementarity, primal_cone, dual_cone]) =
        original_point_errors(out)
    else {
        return String::new();
    };
    format!(
        ", original residuals [primal affine {primal:e}, dual affine {dual:e}, gap {gap:e}, complementarity {complementarity:e}, primal cone {primal_cone:e}, dual cone {dual_cone:e}]"
    )
}

#[cfg(test)]
#[test]
fn generic_hermitian_fallback_checks_packed_hessian_size() {
    assert!(check_generic_hermitian_allocation(&[ConeSpec::HermitianPsd(17)]).is_ok());
    assert!(check_generic_hermitian_allocation(&[ConeSpec::HermitianPsd(96)]).is_ok());
    assert!(
        check_generic_hermitian_allocation(&[
            ConeSpec::HermitianPsd(96),
            ConeSpec::HermitianPsd(96)
        ])
        .is_err()
    );
    assert!(check_generic_hermitian_allocation(&[ConeSpec::HermitianPsd(137)]).is_err());
    assert!(check_generic_hermitian_allocation(&[ConeSpec::HermitianPsd(usize::MAX)]).is_err());
}

/// Re-check a candidate computed with small equality coefficients removed
/// against the unmodified problem. A candidate rejected on the reduced data
/// stays rejected.
fn recheck_unmodified(
    p: &CanonicalProblem,
    mut out: GeneralSolution,
    dropped: usize,
    started: Instant,
) -> Result<GeneralSolution> {
    out.diagnostics.push(format!(
        "Dropped {dropped} equality coefficients below drop_tolerance times their row norm; original-data checks use the unmodified A"
    ));
    let tol = out.requested_tolerance;
    match out.solution_kind.as_str() {
        "point" => {
            let solved = out.status == "solved";
            return check_point(p, out, solved, started);
        }
        "primal_infeasibility_certificate" | "dual_infeasibility_certificate" => {
            let errors = if out.solution_kind.starts_with("primal") {
                check_primal_infeasibility(p, &out.z)?
            } else {
                check_dual_infeasibility(p, &out.x, &out.s)?
            };
            if !errors.accepted(tol) {
                out.status = "certificate_check_failed".into();
                out.solution_kind = "none".into();
                out.diagnostics
                    .push("Original-data certificate checks failed".into());
            }
            out.certificate_residuals = Some(errors);
        }
        _ => {}
    }
    out.seconds = started.elapsed().as_secs_f64();
    Ok(out)
}

/// Check a candidate against the original affine system and cones.
pub(crate) fn check_point(
    p: &CanonicalProblem,
    mut out: GeneralSolution,
    solved: bool,
    started: std::time::Instant,
) -> Result<GeneralSolution> {
    let tol = out.requested_tolerance;
    if out
        .x
        .iter()
        .chain(&out.s)
        .chain(&out.z)
        .any(|v| !v.is_finite())
    {
        out.x.clear();
        out.s.clear();
        out.z.clear();
        out.diagnostics.push("Nonfinite candidate discarded".into());
        out.status = "numerical_error".into();
        out.seconds = started.elapsed().as_secs_f64();
        return Ok(out);
    }
    out.solution_kind = "point".into();
    let mut primal = multiply(p, &out.x, false);
    for ((v, s), b) in primal.iter_mut().zip(&out.s).zip(&p.b) {
        *v += s - b;
    }
    let mut dual = multiply(p, &out.z, true);
    for (v, c) in dual.iter_mut().zip(&p.c) {
        *v += c;
    }
    let pobj = dot(&p.c, &out.x);
    let dobj = -dot(&p.b, &out.z);
    let scale = 1.0 + pobj.abs() + dobj.abs();
    let errors = Residuals {
        primal_affine: norm(&primal) / (1.0 + inf_norm(&p.b)),
        dual_affine: norm(&dual) / (1.0 + inf_norm(&p.c)),
        relative_gap: (pobj - dobj).abs() / scale,
        complementarity: dot(&out.s, &out.z).abs() / scale,
        primal_objective: pobj + p.objective_offset,
        dual_objective: dobj + p.objective_offset,
        primal_variable_objective: pobj,
        dual_variable_objective: dobj,
    };
    let pc = cone_violation(p, &out.s, false)? / (1.0 + inf_norm(&p.b));
    let dc = cone_violation(p, &out.z, true)? / (1.0 + inf_norm(&p.c));
    let accepted = scale.is_finite()
        && errors.primal_objective.is_finite()
        && errors.dual_objective.is_finite()
        && [
            errors.primal_affine,
            errors.dual_affine,
            errors.relative_gap,
            errors.complementarity,
            pc,
            dc,
        ]
        .iter()
        .all(|v| v.is_finite() && *v <= tol);
    if solved && !accepted {
        out.status = "validation_failed".into();
        out.diagnostics
            .push("Original-data affine, cone, gap or complementarity check failed".into());
    }
    out.primal_objective = errors
        .primal_objective
        .is_finite()
        .then_some(errors.primal_objective);
    out.dual_objective = errors
        .dual_objective
        .is_finite()
        .then_some(errors.dual_objective);
    out.internal_errors = Some(errors);
    out.primal_cone_violation = Some(pc);
    out.dual_cone_violation = Some(dc);
    out.seconds = started.elapsed().as_secs_f64();
    Ok(out)
}
