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
        for row in &mut rows {
            row.sort_unstable_by_key(|entry| entry.0);
        }
        // Rows are compared by exact sign-normalized content; a 64-bit hash
        // only groups candidates.
        let normalized = |r: usize| {
            let row = &rows[r];
            let leading = row.first().map_or(p.b[r], |entry| entry.1);
            let sign = if leading < 0.0 { -1.0 } else { 1.0 };
            // Normalize signed zeros only. Every nonzero coefficient retains its
            // exact magnitude; opposite rows differ solely by sign.
            let bits = move |v: f64| if v == 0.0 { 0 } else { (sign * v).to_bits() };
            (
                row.iter().map(move |&(c, v)| (c as u64, bits(v))),
                bits(p.b[r]),
            )
        };
        let mut groups: std::collections::HashMap<u64, Vec<usize>> =
            std::collections::HashMap::new();
        let mut kept_rows = Vec::new();
        for r in 0..rows.len() {
            if rows[r].is_empty() && p.b[r] == 0.0 {
                continue;
            }
            let (entries, rhs) = normalized(r);
            let mut hash = rhs ^ 0x9e37_79b9_7f4a_7c15;
            for (c, v) in entries {
                hash = (hash.rotate_left(5) ^ c).wrapping_mul(0x5851_f42d_4c95_7f2d);
                hash = (hash.rotate_left(5) ^ v).wrapping_mul(0x5851_f42d_4c95_7f2d);
            }
            let group = groups.entry(hash).or_default();
            let duplicate = group.iter().any(|&q| {
                let (a, ra) = normalized(q);
                let (b, rb) = normalized(r);
                ra == rb && rows[q].len() == rows[r].len() && a.eq(b)
            });
            if !duplicate {
                group.push(r);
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
    {
        return Err(Error::new(
            "general requires 0 < tolerance < 1, positive finite seconds, positive max_iterations, and positive num_threads/block_schur_bytes",
        ));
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
        charge_elapsed: false,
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
    let mut real_schur_fallback = None;
    let mut unsuccessful = None;
    if let Some(terms) = settings
        .block_schur
        .then(|| crate::block_kkt::eligible_terms(&reduction.a, &reduction.b, &cones))
        .flatten()
    {
        crate::prof::mark("rank_start");
        let __rank = run.real_schur_rank(&reduction, terms, cfg.time_limit);
        crate::prof::mark("rank_done");
        match __rank {
            Ok((overlapping, ranked)) => {
                let mut schur_cones = cones.clone();
                if let Some(ranked) = &ranked {
                    schur_cones[0] = ConeSpec::Zero(ranked.zero_rows);
                }
                let attempt = run.attempt(
                    ranked.as_ref().unwrap_or(&reduction),
                    &schur_cones,
                    cfg.clone(),
                    KktBackend::RealSchur,
                    false,
                );
                // Disjoint supports prove full row rank. Overlapping rows passed
                // only a numerical rank test, so a Schur solve that breaks down
                // may still be rescued by the generic solver.
                if !overlapping
                    || run.iterations >= cfg.max_iter
                    || run.started.elapsed().as_secs_f64() >= cfg.time_limit
                {
                    return attempt;
                }
                match attempt {
                    Ok(out) if !real_schur_broke_down(&out) => return Ok(out),
                    // The IPM converged but the original-data gate kept rejecting
                    // complementarity (s·z = gap + r_p·z − r_d·x grows with ‖z‖)
                    // until it broke down. The generic solver restarts from scratch
                    // and does not do better on these models; keep the point.
                    // The IPM stopped short of the requested tolerance but its
                    // point meets the reduced (almost) tolerances on the original
                    // data. The generic solver restarts from scratch, needs one
                    // QDLDL factor per iteration (about 40 s on a 10k-row model),
                    // and has not done better on these models; keep the point.
                    Ok(mut out) if almost_on_original(&out, &cfg) => {
                        out.diagnostics.push(format!(
                            "Skipped generic QDLDL fallback: the block-Schur point ({}) is within min(1e3 * tolerance, reduced tolerance) on the original data",
                            out.status
                        ));
                        out.status = "almost_solved".into();
                        return Ok(out);
                    }
                    Ok(mut out) if only_complementarity_failed(&out) => {
                        out.diagnostics.push(
                            "Skipped generic QDLDL fallback: the block-Schur point meets the affine, gap and cone checks and fails only complementarity".into(),
                        );
                        return Ok(out);
                    }
                    Ok(out) => {
                        real_schur_fallback = Some(native_failure(&out));
                        unsuccessful = Some(out);
                    }
                    Err(error) => real_schur_fallback = Some(error.to_string()),
                }
                if let Err(error) = check_generic_real_allocation(&cones) {
                    if let Some(mut out) = unsuccessful {
                        out.diagnostics.push(error.to_string());
                        return Ok(out);
                    }
                    let reason = real_schur_fallback.unwrap_or_default();
                    return Err(Error::new(format!(
                        "Real block-Schur failed ({reason}). {error}"
                    )));
                }
            }
            Err(error) => real_schur_fallback = Some(error.to_string()),
        }
    }
    let out = if p.hermitian_blocks.is_empty()
        && p.blocks
            .iter()
            .enumerate()
            .any(|(i, &block)| !soc[i] && block > 1)
    {
        run.solve_real_psd(&reduction, &cones, cfg)?
    } else {
        run.attempt(&reduction, &cones, cfg, KktBackend::Generic, false)?
    };
    Ok(match real_schur_fallback {
        Some(reason) => run.merge_fallback(out, unsuccessful, "Real", &reason),
        None => out,
    })
}

/// A real block-Schur result that the generic solver may improve on. Limits
/// and near-optimal statuses keep the Schur candidate.
fn real_schur_broke_down(out: &GeneralSolution) -> bool {
    matches!(
        out.status.as_str(),
        "numerical_error" | "insufficient_progress" | "unsolved"
    )
}

/// A broken-down point whose original-data errors are all within
/// `min(1e3 * requested tolerance, reduced tolerance)`: feasibility and cone
/// violation against `reduced_tol_feas`, gap and complementarity against
/// `reduced_tol_gap_rel` (1e-5 at the default 1e-8 request). Such a point has
/// stopped short of the requested accuracy rather than broken down.
fn almost_on_original(out: &GeneralSolution, cfg: &IpmSettings) -> bool {
    let cap = 1e3 * out.requested_tolerance;
    let feas = cfg.reduced_tol_feas.min(cap);
    let gap = cfg.reduced_tol_gap_rel.min(cap);
    out.solution_kind == "point"
        && original_point_errors(out).is_some_and(|[p, d, g, c, pc, dc]| {
            [p, d, g, c, pc, dc].iter().all(|v| v.is_finite())
                && p <= feas
                && d <= feas
                && g <= gap
                && c <= gap
                && pc <= feas
                && dc <= feas
        })
}

/// A broken-down point that passes every original-data check except
/// complementarity, which stays finite.
fn only_complementarity_failed(out: &GeneralSolution) -> bool {
    let tol = out.requested_tolerance;
    out.solution_kind == "point"
        && original_point_errors(out).is_some_and(|[p, d, g, c, pc, dc]| {
            c.is_finite() && c > tol && [p, d, g, pc, dc].iter().all(|v| v.is_finite() && *v <= tol)
        })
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
    // Charge time already spent (e.g. equality rank reduction) to the time
    // limit of every later IPM attempt.
    charge_elapsed: bool,
    block_schur_bytes: usize,
    num_threads: usize,
    iterations: u32,
    optimizer_seconds: f64,
}

impl SolveRun<'_> {
    /// Rows of an eligible real Gram model that share coordinates need not be
    /// independent. Remove verified dependent rows before the Schur solve.
    /// Returns whether rows overlap, and the reduction without dependent rows
    /// when any were removed.
    fn real_schur_rank(
        &mut self,
        reduction: &EqualityReduction,
        terms: Option<Vec<crate::hermitian_kkt::Coefficient>>,
        seconds: f64,
    ) -> Result<(bool, Option<EqualityReduction>)> {
        match terms {
            None => Ok((false, None)),
            Some(terms) => {
                self.charge_elapsed = true;
                Ok((
                    true,
                    reduction.reduce_rank(
                        self.p,
                        &terms,
                        self.started,
                        seconds,
                        self.block_schur_bytes,
                        self.num_threads,
                    )?,
                ))
            }
        }
    }

    /// Combines a generic fallback result with the unsuccessful block-Schur
    /// candidate, keeping the candidate when its original residuals are smaller.
    fn merge_fallback(
        &self,
        mut out: GeneralSolution,
        unsuccessful: Option<GeneralSolution>,
        label: &str,
        reason: &str,
    ) -> GeneralSolution {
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
                    "Retained {label} block-Schur candidate (max residual {native_err:e}) over generic QDLDL fallback ({}, max residual {fallback_err:e})",
                    out.status
                ));
                return native;
            }
            out.diagnostics
                .push(format!("{label} block-Schur fallback ({reason})"));
            out.diagnostics.extend(native.diagnostics);
            return out;
        }
        out.diagnostics
            .push(format!("{label} block-Schur fallback ({reason})"));
        if let Some(unsuccessful) = unsuccessful {
            out.diagnostics.extend(unsuccessful.diagnostics);
        }
        out
    }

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
            if !layout.overlapping_equalities {
                return Ok(None);
            }
            reduction.reduce_rank(
                self.p,
                &layout.f,
                self.started,
                cfg.time_limit,
                self.block_schur_bytes,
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
        let out = self.attempt(reduction, cones, cfg, KktBackend::Generic, false)?;
        Ok(self.merge_fallback(out, unsuccessful, "Hermitian", &reason))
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
        let enforce_wall_time =
            self.native_schur_requested || real_psd_retry || self.charge_elapsed;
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
                block_schur_steps(&mut schur_cfg);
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
                // Refine each KKT solve to the IPM's own (internal) tolerance, not
                // 1e-3 of it. Tighter refinement only spends Schur solves: on
                // pw_P3_n / pw_P2_n / pj_P2 it took 419 / 449 / 279 Schur solves
                // against 220 / 325 / 216, for the same iterations (one fewer on
                // the P2 problems). The objective error against HF's
                // tight-tolerance limit stayed the same on pw_P3_n and pw_P2_n
                // and went from 3.5e-7 to 9.8e-7 on pj_P2.
                let ir_tol = optimizer_tolerance;
                let mut schur_cfg = cfg;
                block_schur_steps(&mut schur_cfg);
                // Local prototype override (not for upstream).
                if let Some(n) = std::env::var("HF_NCORR").ok().and_then(|v| v.parse().ok()) {
                    schur_cfg.max_centrality_correctors = n;
                }
                schur_cfg.candidate_check_tol = Some(self.requested_tolerance);
                schur_cfg.iterative_refinement_abstol = ir_tol;
                schur_cfg.iterative_refinement_reltol = ir_tol;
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
        crate::prof::mark("ipm_setup_done");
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
        let mut previous: Option<[f64; 6]> = None;
        solver.solve_with_candidate_probe(|raw: &IpmSolution, early_probe: bool| {
            let mut at_floor = false;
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
                    let errors = original_point_errors(&out);
                    at_floor = worst_error_stalled(errors, previous);
                    previous = errors;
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
            if at_floor {
                return CandidateCheck::InsufficientProgress;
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

/// Step rule for the block-Schur paths. On the bootstrap SDPs most short steps
/// are blocked by small dual PSD blocks after the iterates lose centrality.
/// A 0.95 fraction to the boundary (instead of 0.99) and Gondzio correctors
/// that each aim 0.3 further keep the iterates better centred: with the
/// dense Schur factor, two of them took iterations 31/52/45 -> 27/45/39 on
/// pw_P2_n / pj_P2 / pw_P3_n. Since the corrector targets are capped
/// (`gondzio_delta`), more of them keep paying off: 2 -> 4 took 31/47/39 ->
/// 29/46/33 on pw_P2_n / pj_P2 / pw_P3_n (6 took 29/44/35). 16-thread wall
/// time on an Intel Xeon w9-3595X: pw_P3_n 23.2 -> 15.9 s (with the unsplit endgame),
/// pw_P2_n -10%, pj_P2 within noise. MOSEK takes 22/27/31 iterations.
///
/// Gondzio's band widened from (0.1, 10) to (0.05, 20) sigma * mu took
/// 32/28/46 -> 32/26/43 iterations on pw_P3_n / pw_P2_n / pj_P2. The
/// neighbours vary pw_P3_n by up to three iterations: (0.1, 20) 34/26/44,
/// (0.05, 10) 33/28/45, (0.07, 15) 32/28/45, (0.03, 30) 34/26/46.
fn block_schur_steps(cfg: &mut IpmSettings) {
    cfg.max_step_fraction = 0.95;
    cfg.max_centrality_correctors = 4;
    cfg.centrality_corrector_step = 0.30;
    cfg.centrality_corrector_bounds = (0.05, 20.0);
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

fn check_generic_real_allocation(cones: &[ConeSpec]) -> Result<()> {
    // Same packed-Hessian bound as the Hermitian guard, for real PSD blocks.
    let bytes = cones.iter().try_fold(0_usize, |total, cone| {
        if let ConeSpec::RealPsd(side) = *cone {
            let packed = crate::psd_width(crate::psd_width(side).ok()?).ok()?;
            total.checked_add(packed.checked_mul(size_of::<f64>())?)
        } else {
            Some(total)
        }
    });
    if bytes.is_none_or(|bytes| bytes > crate::schur::MAX_SCHUR_BYTES) {
        return Err(Error::new(
            "Generic QDLDL fallback would exceed the 512 MiB allocation guard for the packed real PSD Hessian",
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

/// Whether the largest original-data error of a rejected candidate failed to
/// improve by 1% on the previous rejected candidate. The structured solve
/// then stops: on pw_P3_n the primal affine error sat at about 5e-7 from one
/// candidate to the next (the accuracy floor of the linear solves) and the
/// further iteration only made it worse.
fn worst_error_stalled(errors: Option<[f64; 6]>, previous: Option<[f64; 6]>) -> bool {
    let (Some(errors), Some(previous)) = (errors, previous) else {
        return false;
    };
    let worst = (0..errors.len())
        .max_by(|&i, &j| errors[i].total_cmp(&errors[j]))
        .unwrap_or(0);
    errors[worst].is_finite() && errors[worst] >= 0.99 * previous[worst]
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
mod real_schur_fallback_tests {
    use super::*;
    use crate::SparseCoo;

    // Gram model in cone coordinates over blocks [3, 2, -2] (s = x).
    fn gram_model(equalities: &[(&[(usize, f64)], f64)]) -> CanonicalProblem {
        let c = vec![1., 0.3, 1., 0., 0., 1., 1., -0.2, 1., 1., 0.5];
        let (eq, n) = (equalities.len(), c.len());
        let mut b: Vec<_> = equalities.iter().map(|(_, rhs)| *rhs).collect();
        b.extend(std::iter::repeat_n(0., n));
        let mut a = SparseCoo {
            shape: [eq + n, n],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        let selector = (0..n).map(|j| (eq + j, j, -1.));
        let terms = equalities
            .iter()
            .enumerate()
            .flat_map(|(row, (terms, _))| terms.iter().map(move |&(col, value)| (row, col, value)));
        for (row, col, value) in terms.chain(selector) {
            a.row.push(row);
            a.col.push(col);
            a.value.push(value);
        }
        CanonicalProblem {
            a,
            b,
            c,
            blocks: vec![3, 2, -2],
            hermitian_blocks: Vec::new(),
            soc_blocks: Vec::new(),
            zero_rows: eq,
            objective_offset: 0.,
            source_objective_sign: 1,
            original_document: serde_json::Value::Null,
        }
    }

    fn point_with_errors(errors: [f64; 6]) -> GeneralSolution {
        let [
            primal_affine,
            dual_affine,
            relative_gap,
            complementarity,
            pc,
            dc,
        ] = errors;
        GeneralSolution {
            engine: String::new(),
            upstream_status: "numerical_error".into(),
            optimizer_seconds: 0.,
            requested_tolerance: 1e-8,
            optimizer_tolerance: 1e-9,
            equality_rows_removed: 0,
            blas_backend: String::new(),
            status: "numerical_error".into(),
            solution_kind: "point".into(),
            x: Vec::new(),
            s: Vec::new(),
            z: Vec::new(),
            iterations: 0,
            seconds: 0.,
            primal_objective: Some(0.),
            dual_objective: Some(0.),
            internal_errors: Some(Residuals {
                primal_affine,
                dual_affine,
                relative_gap,
                complementarity,
                primal_objective: 0.,
                dual_objective: 0.,
                primal_variable_objective: 0.,
                dual_variable_objective: 0.,
            }),
            certificate_residuals: None,
            primal_cone_violation: Some(pc),
            dual_cone_violation: Some(dc),
            kkt_backend: "block-schur".into(),
            schur_backend: None,
            diagnostics: Vec::new(),
        }
    }

    #[test]
    fn only_complementarity_failure_skips_the_generic_fallback() {
        // pj_P2-like: residuals and gap pass, complementarity 3e-7 > 1e-8.
        assert!(only_complementarity_failed(&point_with_errors([
            2e-10, 1e-10, 1e-11, 3e-7, 0., 0.
        ])));
        // Everything passes: not this case (and not a breakdown either).
        assert!(!only_complementarity_failed(&point_with_errors([
            2e-10, 1e-10, 1e-11, 1e-9, 0., 0.
        ])));
        // A residual, the gap or a cone check fails too: keep the fallback.
        assert!(!only_complementarity_failed(&point_with_errors([
            2e-8, 1e-10, 1e-11, 3e-7, 0., 0.
        ])));
        assert!(!only_complementarity_failed(&point_with_errors([
            2e-10, 1e-10, 1e-6, 3e-7, 0., 0.
        ])));
        assert!(!only_complementarity_failed(&point_with_errors([
            2e-10, 1e-10, 1e-11, 3e-7, 0., 1e-6
        ])));
        assert!(!only_complementarity_failed(&point_with_errors([
            2e-10,
            1e-10,
            1e-11,
            f64::NAN,
            0.,
            0.
        ])));
        let mut certificate = point_with_errors([2e-10, 1e-10, 1e-11, 3e-7, 0., 0.]);
        certificate.solution_kind = "primal_infeasibility_certificate".into();
        assert!(!only_complementarity_failed(&certificate));
    }

    fn solve_with_injected_failure(p: &CanonicalProblem) -> Result<GeneralSolution> {
        crate::block_kkt::FAIL_SETUP.with(|fail| fail.set(true));
        let result = solve(p, &GeneralSettings::default());
        crate::block_kkt::FAIL_SETUP.with(|fail| fail.set(false));
        result
    }

    #[test]
    fn failed_overlapping_real_schur_falls_back_to_qdldl() {
        let overlapping: [(&[(usize, f64)], f64); 3] = [
            (&[(0, 1.), (6, 1.), (9, 1.)], 2.),
            (&[(0, 1.), (2, 1.), (8, 1.)], 3.),
            (&[(1, 1.), (9, 1.), (10, -1.)], 0.4),
        ];
        let p = gram_model(&overlapping);
        let normal = solve(&p, &GeneralSettings::default()).unwrap();
        assert_eq!(normal.kkt_backend, "block-schur");
        let out = solve_with_injected_failure(&p).unwrap();
        assert_eq!(out.kkt_backend, "qdldl");
        assert_eq!(out.status, "solved", "{out:?}");
        assert!(
            out.diagnostics.iter().any(
                |d| d.starts_with("Real block-Schur fallback (IPM setup: injected block Schur")
            ),
            "{:?}",
            out.diagnostics
        );
        let (a, b) = (
            out.primal_objective.unwrap(),
            normal.primal_objective.unwrap(),
        );
        assert!((a - b).abs() < 1e-7 * (1. + b.abs()));

        // Disjoint supports prove full rank and keep the Schur error.
        let disjoint: [(&[(usize, f64)], f64); 2] =
            [(&[(0, 1.), (6, 1.)], 2.), (&[(2, 1.), (8, 1.)], 3.)];
        assert!(solve_with_injected_failure(&gram_model(&disjoint)).is_err());
    }

    #[test]
    fn real_schur_keeps_limits_and_near_optimal_statuses() {
        let status = |status: &str| GeneralSolution {
            status: status.into(),
            ..solve(&gram_model(&[]), &GeneralSettings::default()).unwrap()
        };
        for broken in ["numerical_error", "insufficient_progress", "unsolved"] {
            assert!(real_schur_broke_down(&status(broken)));
        }
        for kept in [
            "solved",
            "almost_solved",
            "validation_failed",
            "time_limit",
            "iteration_limit",
            "primal_infeasible",
        ] {
            assert!(!real_schur_broke_down(&status(kept)));
        }
    }

    #[test]
    fn generic_real_fallback_checks_packed_hessian_size() {
        assert!(check_generic_real_allocation(&[ConeSpec::RealPsd(76)]).is_ok());
        assert!(check_generic_real_allocation(&[ConeSpec::RealPsd(319)]).is_err());
        assert!(check_generic_real_allocation(&[ConeSpec::RealPsd(usize::MAX)]).is_err());
    }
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
