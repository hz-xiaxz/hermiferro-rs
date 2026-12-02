//! Exact Gram KKT elimination with implicit PSD scaling and a dense constraint system.
//! Equality rows need nonempty supports. Disjoint supports prove full row rank;
//! overlapping supports are rank-checked by the caller before solving (see
//! `general::rank`), and the Schur factorization rejects any remaining defect.
use crate::hermitian_kkt::Coefficient;
use crate::ipm::{
    CompositeCone, ConeBlock, ConeSpec, CscMatrix, IpmSettings, KktSolver, LinearSolverInfo,
    ProblemData,
};
use crate::linalg::{Matrix, SpdFactor};
use crate::schur::{MAX_SCHUR_BYTES, SparsePlan, SparseSchur};
use crate::schur_factor::{SparseAnalysis, SparseSchurSolver};
use crate::schur_split::{DenseColumn, SplitSchur};
use crate::structured_kkt::{SchurBackend, StructuredKkt};
use crate::{BlockPsdEquality, Error, Result, SparseCoo, block_diagonal::PsdBlockDiagonal};

struct Layout {
    n: usize,
    eq: usize,
    sides: Vec<usize>,
    d: Vec<f64>,
    // F = E D^-1 in compressed row and column form for the threaded products,
    // and the worker pool they run on (built on the first threaded product).
    // `f_csc` keeps the column-major COO order of the terms (`f_coo`).
    f_csr: Compressed,
    f_csc: Compressed,
    pool: std::sync::OnceLock<Option<rayon::ThreadPool>>,
    // Some cone coordinate appears in more than one equality row.
    overlapping: bool,
}
impl Layout {
    fn new(a: &CscMatrix, cones: &[ConeSpec]) -> Result<Self> {
        let mut eq = 0;
        let mut sides = Vec::new();
        for (index, cone) in cones.iter().enumerate() {
            match cone {
                ConeSpec::Zero(m) if index == 0 => eq = *m,
                ConeSpec::RealPsd(n) if *n > 0 => sides.push(*n),
                ConeSpec::Nonnegative(n) => sides.extend(std::iter::repeat_n(1, *n)),
                _ => {
                    return Err(Error::new(
                        "block Schur requires equality and PSD/diagonal cones",
                    ));
                }
            }
        }
        let n = sides.iter().try_fold(0usize, |sum, &n| {
            sum.checked_add(crate::psd_width(n)?)
                .ok_or_else(|| Error::new("block Schur dimension overflow"))
        })?;
        if n == 0 || a.n != n || a.m != n + eq {
            return Err(Error::new(
                "block Schur requires one variable per cone coordinate",
            ));
        }
        let mut d = vec![0.; n];
        let mut counts = vec![0usize; eq];
        let mut f = SparseCoo {
            shape: [eq, n],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        let mut overlapping = false;
        for (col, diagonal) in d.iter_mut().enumerate() {
            let first = f.row.len();
            for k in a.colptr[col]..a.colptr[col + 1] {
                let row = a.rowval[k];
                let value = a.nzval[k];
                if !value.is_finite() {
                    return Err(Error::new("nonfinite block Schur data"));
                }
                if value == 0. {
                    continue;
                }
                if row < eq {
                    overlapping |= f.row.len() != first;
                    counts[row] += 1;
                    f.row.push(row);
                    f.col.push(col);
                    f.value.push(value);
                } else {
                    if row != eq + col || *diagonal != 0. || value >= 0. {
                        return Err(Error::new(
                            "block Schur requires an exact negative diagonal cone selector",
                        ));
                    }
                    *diagonal = -value;
                }
            }
            if *diagonal == 0. {
                return Err(Error::new("block Schur cone selector omits a variable"));
            }
        }
        if counts.contains(&0) {
            return Err(Error::new("block Schur equality support is empty"));
        }
        for (v, &col) in f.value.iter_mut().zip(&f.col) {
            *v /= d[col];
        }
        crate::finite(&f.value, "scaled block constraints")?;
        let f_csr = Compressed::from_coo(eq, &f.row, &f.col, &f.value);
        let f_csc = Compressed::from_grouped(n, &f.col, f.row, f.value);
        Ok(Self {
            n,
            eq,
            sides,
            d,
            f_csr,
            f_csc,
            pool: std::sync::OnceLock::new(),
            overlapping,
        })
    }
    /// F as COO in column-major order (the order `Layout::new` read it in).
    fn f_coo(&self) -> SparseCoo {
        let nnz = self.f_csc.index.len();
        let mut col = Vec::with_capacity(nnz);
        for k in 0..self.n {
            col.extend(std::iter::repeat_n(
                k,
                self.f_csc.ptr[k + 1] - self.f_csc.ptr[k],
            ));
        }
        SparseCoo {
            shape: [self.eq, self.n],
            row: self.f_csc.index.clone(),
            col,
            value: self.f_csc.value.clone(),
        }
    }
    /// `out = F x`. Each row sums its terms in the column-major COO order, so
    /// the result is bitwise identical to the serial COO loop for every
    /// thread count.
    fn f_mul(&self, x: &[f64], out: &mut [f64], threads: usize) {
        let __t = std::time::Instant::now();
        let __g = crate::prof::Guard(crate::prof::FMUL, __t);
        self.f_csr.mul(x, out, self.pool(threads));
    }
    /// `out = F' y`, in the same per-column order as the serial COO loop.
    fn ft_mul(&self, y: &[f64], out: &mut [f64], threads: usize) {
        let __t = std::time::Instant::now();
        let __g = crate::prof::Guard(crate::prof::FMUL, __t);
        self.f_csc.mul(y, out, self.pool(threads));
    }
    /// The persistent pool for `threads` workers, if more than one and it
    /// could be built; the products run serially otherwise.
    fn pool(&self, threads: usize) -> Option<&rayon::ThreadPool> {
        self.pool
            .get_or_init(|| {
                (threads > 1)
                    .then(|| {
                        rayon::ThreadPoolBuilder::new()
                            .num_threads(threads)
                            .build()
                            .ok()
                    })
                    .flatten()
            })
            .as_ref()
    }
}

/// A sparse matrix compressed along its output dimension: `out[k]` is the sum
/// of `value[p] * x[index[p]]` over `p` in `ptr[k]..ptr[k + 1]`, in stored order.
struct Compressed {
    ptr: Vec<usize>,
    index: Vec<usize>,
    value: Vec<f64>,
}

impl Compressed {
    /// Products below this many terms per thread run on fewer threads.
    const MIN_TERMS_PER_THREAD: usize = 1 << 15;

    /// From triplets already grouped by nondecreasing `outer` (COO column order).
    fn from_grouped(len: usize, outer: &[usize], inner: Vec<usize>, value: Vec<f64>) -> Self {
        let mut ptr = vec![0usize; len + 1];
        for &k in outer {
            ptr[k + 1] += 1;
        }
        for k in 0..len {
            ptr[k + 1] += ptr[k];
        }
        debug_assert!(outer.windows(2).all(|w| w[0] <= w[1]));
        Self {
            ptr,
            index: inner,
            value,
        }
    }

    /// Stable counting sort by `outer`: terms of one output keep their triplet order.
    fn from_coo(len: usize, outer: &[usize], inner: &[usize], value: &[f64]) -> Self {
        let mut ptr = vec![0usize; len + 1];
        for &k in outer {
            ptr[k + 1] += 1;
        }
        for k in 0..len {
            ptr[k + 1] += ptr[k];
        }
        let mut next = ptr[..len].to_vec();
        let mut index = vec![0usize; inner.len()];
        let mut vals = vec![0.0; inner.len()];
        for ((&k, &i), &v) in outer.iter().zip(inner).zip(value) {
            let p = next[k];
            next[k] += 1;
            index[p] = i;
            vals[p] = v;
        }
        Self {
            ptr,
            index,
            value: vals,
        }
    }

    fn mul_range(&self, first: usize, x: &[f64], out: &mut [f64]) {
        for (k, o) in out.iter_mut().enumerate() {
            let (lo, hi) = (self.ptr[first + k], self.ptr[first + k + 1]);
            let mut acc = 0.0;
            for (&i, &v) in self.index[lo..hi].iter().zip(&self.value[lo..hi]) {
                acc += v * x[i];
            }
            *o = acc;
        }
    }

    fn mul(&self, x: &[f64], out: &mut [f64], pool: Option<&rayon::ThreadPool>) {
        let len = out.len();
        let terms = self.index.len();
        let Some(pool) = pool else {
            self.mul_range(0, x, out);
            return;
        };
        let workers = pool
            .current_num_threads()
            .min(terms / Self::MIN_TERMS_PER_THREAD)
            .max(1);
        if workers <= 1 || len < 2 * workers {
            self.mul_range(0, x, out);
            return;
        }
        // Contiguous output ranges with about equal numbers of terms.
        pool.scope(|scope| {
            let mut rest = out;
            let mut first = 0usize;
            for w in 1..=workers {
                let end = if w == workers {
                    len
                } else {
                    let target = terms * w / workers;
                    self.ptr.partition_point(|&p| p < target).clamp(first, len)
                };
                let (chunk, tail) = rest.split_at_mut(end - first);
                rest = tail;
                let start = first;
                first = end;
                if chunk.is_empty() {
                    continue;
                }
                scope.spawn(move |_| self.mul_range(start, x, chunk));
            }
        });
    }
}

#[cfg(test)]
pub(crate) fn eligible(a: &CscMatrix, b: &[f64], cones: &[ConeSpec]) -> bool {
    eligible_terms(a, b, cones).is_some()
}

/// `None` for an ineligible model; otherwise the overlapping equality terms
/// of [`layout_terms`], from one layout pass.
pub(crate) fn eligible_terms(
    a: &CscMatrix,
    b: &[f64],
    cones: &[ConeSpec],
) -> Option<Option<Vec<Coefficient>>> {
    let layout = Layout::new(a, cones).ok()?;
    (b.len() == a.m && b[layout.eq..].iter().all(|&v| v == 0.)).then(|| layout_terms(&layout))
}

/// Column-ordered equality terms of an eligible layout whose rows share
/// coordinates, for equality rank reduction. `None` for disjoint supports.
fn layout_terms(layout: &Layout) -> Option<Vec<Coefficient>> {
    if !layout.overlapping {
        return None;
    }
    let f = &layout.f_csc;
    Some(
        (0..layout.n)
            .flat_map(|column| {
                (f.ptr[column]..f.ptr[column + 1]).map(move |t| Coefficient {
                    row: f.index[t],
                    column,
                    value: f.value[t],
                })
            })
            .collect(),
    )
}

pub(crate) enum SchurStorage {
    Dense {
        buffer: Option<Matrix>,
        factor: Option<SpdFactor>,
    },
    Sparse(Box<SparseStorage>),
}

/// Sparse Schur storage: `M_s` over a fixed pattern, with the densest scalar
/// coordinates split off as a low-rank correction (`schur_split`).
pub(crate) struct SparseStorage {
    pub(crate) split: SplitSchur,
    plan: SparsePlan,
    /// Dense storage for a refresh whose sparse factorization broke down
    /// (only when the dense matrix fits the allocation guard).
    dense_fits: bool,
    fallback: Option<Matrix>,
    fallback_factor: Option<SpdFactor>,
    dense_active: bool,
    pub(crate) fallbacks: usize,
    /// Pinned rows above which a refresh is redone densely (`HF_PIN_LIMIT`).
    pin_limit: usize,
    /// Set once a probe fails: the split stays inaccurate as the IPM
    /// approaches the boundary, so later refreshes go dense directly.
    sticky_dense: bool,
    /// Symbolic analysis and assembly plan of the full pattern (no columns
    /// split off), kept from setup when dense columns were split off. The
    /// split solve loses accuracy late in the IPM; the refreshes after that
    /// use this unsplit sparse factor before falling back to dense storage.
    unsplit: Option<(SparseAnalysis, SparsePlan)>,
    max_bytes: usize,
}

/// Default for `SparseStorage::pin_limit`. Pins grow late in the IPM as the
/// split-off columns dominate rows of `M`; with many of them the Woodbury
/// step cancels O(1) terms and refinement stalls (pw_P3_n: at most 19 pins
/// while the split solve stays accurate, then 81, 258, 351, ...). On
/// pw_P2_n the split solve already loses accuracy at 17-49 pins (probe
/// residual 2e-3 to 4e-2): the IPM crawls and stops 4e-5 off the optimum.
/// With 16 it leaves the split there and ends within 3e-7; pw_P3_n is
/// unchanged (its pins jump from 15 to 46 to 218 in the last iterations).
///
/// Past the limit the refreshes use the unsplit sparse factor (`unsplit`)
/// where it is predicted to beat dense storage, else dense storage. On
/// pw_P3_n (10121 rows, 16 split-off columns) its last six iterations took
/// 8.7 s dense and take about 3 s unsplit, with the same iterates
/// (Intel Xeon w9-3595X, 16 threads). `HF_UNSPLIT=0` goes to dense directly (A/B).
const PIN_LIMIT: usize = 16;

/// How the block Schur storage is chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SchurMode {
    /// Sparse when it is predicted faster than dense, or dense does not fit.
    Auto,
    Dense,
    Sparse,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SchurOptions {
    pub(crate) mode: SchurMode,
    /// Fixed number of split-off dense columns instead of the cost-model choice.
    pub(crate) dense_cols: Option<usize>,
}

impl SchurOptions {
    /// `HF_SCHUR=auto|dense|sparse` and `HF_DENSE_COLS=k` (A/B overrides).
    pub(crate) fn from_env() -> Self {
        let mode = match std::env::var("HF_SCHUR").as_deref() {
            Ok("dense") => SchurMode::Dense,
            Ok("sparse") => SchurMode::Sparse,
            _ => SchurMode::Auto,
        };
        let dense_cols = std::env::var("HF_DENSE_COLS")
            .ok()
            .and_then(|v| v.parse().ok());
        Self { mode, dense_cols }
    }
}

/// `HF_SCHUR_QR=1`: solve ill-conditioned late iterations through a QR factor
/// of the scaled constraint basis (`square_root_fallback`), and prefer dense
/// Schur storage, the only one that has the fallback, when that basis fits
/// the Schur memory limit. Off by default: on the KLS and upper-bound
/// problems it removes the endgame stall (relative objective error b16
/// 4e-5 -> 2e-10, pw_P2_n 8e-7 -> 3e-10, pj_P2 4e-7 -> 6e-10, with clean
/// primal-dual pairs), but each QR costs O(n m^2): 2.4 s at 27570 x 3845,
/// 25-45 s at 51989 x 8249 and about 25 s at 93122 x 10121 on 16 threads,
/// so those solves take 5-60x longer. The dense Schur matrix and the basis
/// are separate allocations, each under the limit.
pub(crate) fn square_root_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HF_SCHUR_QR").as_deref() == Ok("1"))
}

pub(crate) fn schur_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HF_SCHUR_LOG").is_some())
}

mod cost {
    //! Per-refresh cost model, in seconds on one core of the reference machine
    //! (AMD EPYC 7742), for choosing dense or sparse storage. Factor rates are
    //! per flop with `m^3 / 3` flops for a dense Cholesky; assembly is the
    //! estimated kernel work of `SparseSchur::sparse_plan`. Calibrated on three
    //! bootstrap SDPs (m = 3845..10121) at 1 and 16 threads.
    //!
    //! Per-refresh time model for the storage choice. Rates refitted on
    //! 2026-12-01 to per-refresh `HF_PROF` times of pw_P2_n, pj_P2 and pw_P3_n
    //! at 1 and 16 threads (Intel Xeon w9-3595X, 16 pinned cores), with the
    //! Gram kernels (`schur::gram`) on both storages. Near ties are machine
    //! dependent: pw_P2_n at 16 threads is a tie there but 15% faster dense on
    //! an AMD EPYC 7742.

    /// Dense Cholesky, one thread (measured 51-53 GFlop/s; 375-670 at 16).
    const DENSE_RATE: f64 = 50e9;
    const DENSE_PER_THREAD: f64 = 0.5;
    /// Supernodal sparse Cholesky, one thread (42-50; 92-146 at 16).
    const SPARSE_RATE: f64 = 45e9;
    const SPARSE_PER_THREAD: f64 = 0.13;
    /// Single right-hand-side triangular solves, which do not speed up with
    /// threads: dense `2 m^2` flops per solve at 3.0-3.7 GFlop/s, sparse
    /// `4 nnz(L)` at 6.4-9.
    const DENSE_SOLVE_RATE: f64 = 3.5e9;
    const SPARSE_SOLVE_RATE: f64 = 6.5e9;
    /// Schur solves per refresh (measured 5-10 with refinement).
    const SOLVES: f64 = 8.0;
    /// Assembly work units (`SparsePlan::work`, the per-row and column
    /// kernels) per second.
    const ASM_RATE: f64 = 0.7e9;
    /// Column-at-a-time sparse assembly versus the dense path, one thread.
    const SPARSE_ASM_PENALTY: f64 = 1.25;
    /// Gram parts (`SparseSchur::gram_ns`, one-core ns): speedup per added
    /// thread (measured 3-6x at 16 threads), and their cost when the panels
    /// are scattered into sparse columns relative to dense ones.
    const GRAM_PER_THREAD: f64 = 0.25;
    const SPARSE_GRAM_PENALTY: f64 = 1.2;

    fn gram(gram_ns: f64, threads: usize) -> f64 {
        gram_ns * 1e-9 / speedup(GRAM_PER_THREAD, threads)
    }

    fn speedup(per_thread: f64, threads: usize) -> f64 {
        1.0 + per_thread * (threads.max(1) - 1) as f64
    }

    pub(super) fn dense(m: usize, asm_work: f64, gram_ns: f64, threads: usize) -> f64 {
        let m = m as f64;
        gram(gram_ns, threads)
            + asm_work / (ASM_RATE * speedup(0.2, threads))
            + m * m * m / 3.0 / (DENSE_RATE * speedup(DENSE_PER_THREAD, threads))
            + SOLVES * 2.0 * m * m / DENSE_SOLVE_RATE
    }

    /// `flops` and `nnz_l` of the sparse factor, `k` split-off columns.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sparse(
        m: usize,
        asm_work: f64,
        gram_ns: f64,
        flops: f64,
        nnz_l: f64,
        k: usize,
        threads: usize,
    ) -> f64 {
        let (m, k) = (m as f64, k as f64);
        let rate = SPARSE_RATE * speedup(SPARSE_PER_THREAD, threads);
        SPARSE_GRAM_PENALTY * gram(gram_ns, threads)
            + SPARSE_ASM_PENALTY * asm_work / (ASM_RATE * speedup(0.5, threads))
            + flops / rate
            + 4.0 * k * nnz_l / rate
            + 2.0 * m * k * k / rate
            + SOLVES * (4.0 * nnz_l + 4.0 * m * k) / SPARSE_SOLVE_RATE
    }
}

/// Smallest Schur order for which `SchurMode::Auto` considers sparse storage
/// while the dense matrix fits.
const SPARSE_MIN_ROWS: usize = 128;
/// Sparse must be predicted this much faster than dense to be chosen.
const SPARSE_MARGIN: f64 = 0.9;
/// Candidate numbers of split-off dense columns.
const DENSE_COL_CANDIDATES: [usize; 12] = [0, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256];

/// Fill-reducing ordering of the chosen pattern: AMD (from the candidate
/// analysis) or METIS nested dissection, whichever needs fewer factor flops.
/// `HF_ORDER=amd|metis` forces one.
///
/// With more than one thread the AMD pattern is factored by the tree plan,
/// which METIS orders do not use, and AMD is kept: on the bootstrap P2
/// patterns METIS halves the flops, but its work sits in left-looking updates
/// from mid-size separators, while AMD's sits in one dense root block that a
/// thread team factors well. Same-node A/B at 16 threads (AMD EPYC 7742, 16 cores):
/// pw_P2_n 15.0 vs 16.9 s and 28 vs 31 iterations, pj_P2 9.6 vs 10.5 s; on
/// a Xeon w9-3595X the two are within noise.
fn choose_ordering(amd: SparseAnalysis, threads: usize) -> SparseAnalysis {
    let mode = std::env::var("HF_ORDER").unwrap_or_default();
    if mode == "amd" || (mode != "metis" && threads > 1 && crate::schur_factor::tree_enabled()) {
        if schur_log() && mode != "amd" {
            eprintln!(
                "HF_SCHUR ordering: amd (tree plan at {threads} threads), nnz(L)={} flops={:.3e}",
                amd.nnz_l(),
                amd.factor_flops()
            );
        }
        return amd;
    }
    let started = std::time::Instant::now();
    match amd.with_nested_dissection() {
        Ok(nd) => {
            let use_nd = mode == "metis" || nd.factor_flops() < amd.factor_flops();
            if schur_log() {
                eprintln!(
                    "HF_SCHUR ordering: amd nnz(L)={} flops={:.3e} solve_nnz={:.3e} | metis nnz(L)={} flops={:.3e} solve_nnz={:.3e} ({:.2}s) -> {}",
                    amd.nnz_l(),
                    amd.factor_flops(),
                    amd.solve_nnz(),
                    nd.nnz_l(),
                    nd.factor_flops(),
                    nd.solve_nnz(),
                    started.elapsed().as_secs_f64(),
                    if use_nd { "metis" } else { "amd" }
                );
            }
            if use_nd { nd } else { amd }
        }
        Err(e) => {
            if schur_log() {
                eprintln!("HF_SCHUR ordering: metis failed ({e}), keeping amd");
            }
            amd
        }
    }
}

/// Chooses sparse storage and its dense columns, or `None` for dense.
fn select_sparse(
    assembler: &SparseSchur,
    eq: usize,
    dense_fits: bool,
    max_schur_bytes: usize,
    threads: usize,
    options: SchurOptions,
) -> Option<SparseStorage> {
    if options.mode == SchurMode::Dense
        || (options.mode == SchurMode::Auto && dense_fits && eq < SPARSE_MIN_ROWS)
    {
        return None;
    }
    let started = std::time::Instant::now();
    let mut scalars = assembler.scalar_blocks();
    scalars.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    // Dense columns touch many rows; do not split off short ones.
    let min_rows = (eq / 64).max(32);
    let ks: Vec<usize> = match options.dense_cols {
        Some(k) => vec![k.min(scalars.len())],
        None => DENSE_COL_CANDIDATES
            .iter()
            .copied()
            .filter(|&k| k == 0 || (k <= scalars.len() && scalars[k - 1].1 >= min_rows))
            .collect(),
    };
    let dense_lower = eq.saturating_mul(eq + 1) / 2;
    // Patterns denser than this cannot win against dense storage.
    let abort = (dense_fits && options.mode == SchurMode::Auto).then_some(dense_lower / 2);
    let plan0 = assembler.sparse_plan(&[]).ok()?;
    let asm_work = plan0.work;
    let gram_ns = if plan0.gram { assembler.gram_ns() } else { 0.0 };
    if schur_log() {
        eprintln!(
            "HF_SCHUR m={eq} assembly work {asm_work:.3e}, Gram parts {:.4}s one core, deferred entries {}",
            gram_ns * 1e-9,
            plan0.deferred
        );
    }
    drop(plan0);
    let dense_cost = cost::dense(eq, asm_work, gram_ns, threads);
    let nblocks = assembler.block_count();
    let mut best: Option<(f64, usize, SparseAnalysis)> = None;
    let mut unsplit: Option<(f64, SparseAnalysis)> = None;
    let mut worse = 0;
    // One candidate: pattern without the first k scalar blocks, then its
    // symbolic analysis (`None` = pattern too dense, `Some(Err)` = failed).
    // The block row sets do not depend on k: build them once and share them.
    let row_sets = assembler.block_row_sets()?;
    let analyse = |k: usize| -> Option<Result<SparseAnalysis>> {
        let mut exclude = vec![false; nblocks];
        for &(b, _) in &scalars[..k] {
            exclude[b] = true;
        }
        let (col_ptr, row_idx) = row_sets.lower_pattern(&exclude, abort)?;
        Some(SparseAnalysis::from_lower_csc(eq, col_ptr, row_idx))
    };
    // Candidates are analysed in batches on separate threads (each analysis
    // is serial) and then taken in order with the same stopping rule, so the
    // choice is the one the sequential loop makes.
    let batch = threads.clamp(1, 6);
    let mut next = 0;
    'candidates: while next < ks.len() {
        let chunk = &ks[next..(next + batch).min(ks.len())];
        next += chunk.len();
        let results: Vec<_> = if chunk.len() == 1 {
            vec![analyse(chunk[0])]
        } else {
            std::thread::scope(|scope| {
                let handles: Vec<_> = chunk
                    .iter()
                    .map(|&k| {
                        let analyse = &analyse;
                        scope.spawn(move || analyse(k))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("Schur storage analysis panicked"))
                    .collect()
            })
        };
        for (&k, result) in chunk.iter().zip(results) {
            let Some(result) = result else {
                if schur_log() {
                    eprintln!("HF_SCHUR candidate k={k}: pattern too dense");
                }
                continue;
            };
            let Ok(analysis) = result else {
                continue;
            };
            let predicted = cost::sparse(
                eq,
                asm_work,
                gram_ns,
                analysis.factor_flops(),
                analysis.solve_nnz(),
                k,
                threads,
            );
            if schur_log() {
                eprintln!(
                    "HF_SCHUR candidate k={k} nnz(M_s)={} nnz(L)={} flops={:.3e} predicted={:.4}s (dense {:.4}s) t={:.2}s",
                    analysis.nnz_a(),
                    analysis.nnz_l(),
                    analysis.factor_flops(),
                    predicted,
                    dense_cost,
                    started.elapsed().as_secs_f64()
                );
            }
            if best.as_ref().is_none_or(|(c, _, _)| predicted < *c) {
                if let Some((c, 0, a)) = best.replace((predicted, k, analysis)) {
                    unsplit = Some((c, a));
                }
                worse = 0;
            } else if k == 0 {
                unsplit = Some((predicted, analysis));
                worse += 1;
            } else {
                worse += 1;
                if worse >= 2 {
                    break 'candidates;
                }
            }
        }
    }
    // With the dense columns forced (`HF_DENSE_COLS`), the unsplit pattern
    // was not among the candidates.
    if unsplit.is_none() && best.as_ref().is_some_and(|(_, k, _)| *k > 0) {
        unsplit = analyse(0).and_then(|r| r.ok()).map(|a| {
            let c = cost::sparse(
                eq,
                asm_work,
                gram_ns,
                a.factor_flops(),
                a.solve_nnz(),
                0,
                threads,
            );
            (c, a)
        });
    }
    drop(row_sets);
    let (predicted, k, analysis) = best?;
    let chosen = match options.mode {
        SchurMode::Sparse => true,
        _ => !dense_fits || predicted < SPARSE_MARGIN * dense_cost,
    };
    if schur_log() {
        eprintln!(
            "HF_SCHUR choice: {} (k={k}, sparse {predicted:.4}s vs dense {dense_cost:.4}s per refresh, assembly work {asm_work:.3e}, threads {threads}, analysis {:.2}s)",
            if chosen { "sparse" } else { "dense" },
            started.elapsed().as_secs_f64()
        );
    }
    if !chosen {
        return None;
    }
    let analysis = choose_ordering(analysis, threads);
    let mut exclude = vec![false; nblocks];
    let mut dense = Vec::with_capacity(k);
    for &(b, _) in &scalars[..k] {
        exclude[b] = true;
        let (rows, coef) = assembler.scalar_block_column(b)?;
        dense.push(DenseColumn {
            block: b,
            rows,
            coef,
        });
    }
    let w_bytes = eq.saturating_mul(k).saturating_mul(size_of::<f64>());
    let solver =
        SparseSchurSolver::from_analysis(analysis, max_schur_bytes.saturating_sub(w_bytes)).ok()?;
    let plan = assembler.sparse_plan(&exclude).ok()?;
    // Only where the unsplit factor is predicted to beat dense storage (or
    // sparse storage is forced).
    let unsplit = if k > 0 && std::env::var("HF_UNSPLIT").as_deref() != Ok("0") {
        unsplit
            .filter(|(c, _)| options.mode == SchurMode::Sparse || !dense_fits || *c < dense_cost)
            .and_then(|(_, a)| {
                let plan = assembler.sparse_plan(&[]).ok()?;
                Some((choose_ordering(a, threads), plan))
            })
    } else {
        None
    };
    Some(SparseStorage {
        split: SplitSchur::new(solver, dense, eq),
        plan,
        dense_fits,
        fallback: None,
        fallback_factor: None,
        dense_active: false,
        fallbacks: 0,
        pin_limit: std::env::var("HF_PIN_LIMIT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(PIN_LIMIT),
        sticky_dense: false,
        unsplit,
        max_bytes: max_schur_bytes,
    })
}

pub(crate) struct BlockKktBackend {
    layout: Layout,
    scaling: PsdBlockDiagonal,
    assembler: SparseSchur,
    schur_storage: SchurStorage,
    diagonal: Vec<f64>,
    identity_diag: Vec<f64>,
    identity_active: bool,
    threads: usize,
    /// Diagonal regularization of the dense Schur factor, kept once needed.
    dense_delta: f64,
    max_schur_bytes: usize,
    square_root: Option<crate::linalg::SchurQr>,
}

impl BlockKktBackend {
    pub(crate) fn new_with_options(
        data: &ProblemData,
        max_schur_bytes: usize,
        threads: usize,
    ) -> Result<Self> {
        Self::new_with_schur_options(data, max_schur_bytes, threads, SchurOptions::from_env())
    }

    pub(crate) fn new_with_schur_options(
        data: &ProblemData,
        max_schur_bytes: usize,
        threads: usize,
        options: SchurOptions,
    ) -> Result<Self> {
        let layout = Layout::new(&data.a, &data.cones)?;
        crate::prof::mark("setup:layout_done");
        if data.b[layout.eq..].iter().any(|&v| v != 0.) {
            return Err(Error::new("block Schur requires zero cone offsets"));
        }
        let (n, eq) = (layout.n, layout.eq);
        let form = BlockPsdEquality {
            b_matrix: layout.f_coo(),
            b: vec![0.; eq],
            c: vec![0.; n],
            blocks: layout.sides.clone(),
            scales: crate::expected_scales(&layout.sides, n)?,
            objective_offset: 0.,
            source_objective_sign: 1,
        };
        let scaling = PsdBlockDiagonal::identity(&layout.sides)?;
        crate::prof::mark("setup:form_done");
        let mut assembler = SparseSchur::new_threaded(&form, threads)?;
        drop(form);
        crate::prof::mark("setup:assembler_done");
        let dense_bytes = crate::schur::required_bytes(eq)?;
        let dense_fits = dense_bytes <= max_schur_bytes;
        let mut options = options;
        if square_root_enabled()
            && options.mode == SchurMode::Auto
            && dense_fits
            && SpdFactor::schur_qr_fits(n, eq, max_schur_bytes)
        {
            options.mode = SchurMode::Dense;
        }
        let mut sparse_selected = None;
        if eq > 0 && layout.sides.len() > 1 {
            sparse_selected = select_sparse(
                &assembler,
                eq,
                dense_fits,
                max_schur_bytes,
                threads.max(1),
                options,
            );
        }
        crate::prof::mark("setup:storage_choice_done");
        // Setup is done with the per-block entry lists that DiagPart and
        // SmallPart hold copies of.
        assembler.release_fast_block_entries();
        let schur_storage = if let Some(sparse) = sparse_selected {
            SchurStorage::Sparse(Box::new(sparse))
        } else if dense_fits {
            SchurStorage::Dense {
                buffer: Some(Matrix::zeros(eq, eq)),
                factor: None,
            }
        } else if max_schur_bytes == MAX_SCHUR_BYTES {
            return Err(Error::new(
                "block Schur matrix exceeds the 512 MiB allocation guard",
            ));
        } else {
            return Err(Error::new(format!(
                "block Schur matrix requires {dense_bytes} bytes, exceeding guard {max_schur_bytes}"
            )));
        };
        // Same per-row summation order as the column-major COO.
        let mut identity_diag = vec![0.0; eq];
        for (&r, &v) in layout.f_csc.index.iter().zip(&layout.f_csc.value) {
            identity_diag[r] += v * v;
        }
        if crate::heap::trim_level() >= 1 {
            crate::heap::trim();
            crate::prof::mark("setup:trim_done");
        }
        Ok(Self {
            layout,
            scaling,
            assembler,
            schur_storage,
            diagonal: vec![0.; n],
            identity_diag,
            identity_active: false,
            threads: threads.max(1),
            dense_delta: 0.0,
            max_schur_bytes,
            square_root: None,
        })
    }
}

impl BlockKktBackend {
    fn refresh_storage(&mut self, cones: &CompositeCone) -> Result<()> {
        // Invalidate before any scaling or assembly operation can fail. The
        // old factor's allocation is safe to overwrite because refinement uses
        // the sparse original KKT operator, not the assembled Schur matrix.
        self.identity_active = false;
        self.square_root = None;
        match &mut self.schur_storage {
            SchurStorage::Dense { buffer, factor } => {
                if let Some(old_factor) = factor.take() {
                    *buffer = Some(old_factor.into_matrix());
                }
            }
            SchurStorage::Sparse(st) => {
                st.split.invalidate();
                st.dense_active = false;
                if let Some(old_factor) = st.fallback_factor.take() {
                    st.fallback = Some(old_factor.into_matrix());
                }
            }
        }
        let mut block = 0;
        // With identity scaling the Schur matrix is F F', which is diagonal
        // only when no coordinate is shared by two equality rows.
        let check_identity = matches!(self.schur_storage, SchurStorage::Dense { .. })
            && !self.layout.overlapping
            && self.layout.eq >= 32
            && self.identity_diag.iter().all(|&d| d.is_finite() && d > 0.0);
        let mut all_identity = check_identity;
        for cone in cones.iter() {
            match cone {
                ConeBlock::Zero(_) => {}
                ConeBlock::RealPsd(psd) => {
                    let g = psd.congruence_scaling();
                    if all_identity {
                        all_identity = is_identity_matrix(psd.degree(), g);
                    }
                    self.scaling.set_nt_scaling(
                        block,
                        g,
                        psd.scaling_factor(),
                        psd.scaling_is_ill_conditioned(),
                    )?;
                    block += 1;
                }
                ConeBlock::Nonnegative(nn) => {
                    let len = nn.numel();
                    nn.get_hs(&mut self.diagonal[..len]);
                    for i in 0..len {
                        let h = self.diagonal[i];
                        if !h.is_finite() || h <= 0. {
                            return Err(Error::new("invalid diagonal cone scaling"));
                        }
                        if h != 1.0 {
                            all_identity = false;
                        }
                        self.scaling.set_block_column_major(block, &[h.sqrt()])?;
                        block += 1;
                    }
                }
                ConeBlock::HermitianPsd(_) | ConeBlock::SecondOrder(_) => {
                    return Err(Error::new("unsupported cone in block Schur update"));
                }
            }
        }
        if block != self.layout.sides.len() {
            return Err(Error::new("changed block Schur cone layout"));
        }
        let eq = self.layout.eq;
        if all_identity && eq > 0 {
            self.identity_active = true;
            return Ok(());
        }
        match &mut self.schur_storage {
            SchurStorage::Dense { buffer, factor } => {
                // A failed owned factorization may consume its damaged allocation.
                // A later valid refresh allocates safely under the unchanged size guard.
                let schur = buffer.get_or_insert_with(|| Matrix::zeros(eq, eq));
                let __t0 = std::time::Instant::now();
                // Both native DPOTRF and portable faer LLT read only this triangle.
                // Refinement evaluates the original implicit KKT operator instead.
                self.assembler.assemble_blocks_lower_parallel_into(
                    &self.scaling,
                    schur,
                    self.threads,
                )?;
                crate::prof::add(crate::prof::ASSEMBLE, __t0);
                let __t1 = std::time::Instant::now();
                if eq > 0 {
                    let schur = buffer.take().expect("assembled Schur buffer");
                    let fact = factor_dense_schur(
                        &self.assembler,
                        &self.scaling,
                        schur,
                        self.threads,
                        &mut self.dense_delta,
                    )?;
                    self.square_root = square_root_fallback(
                        &self.layout,
                        &self.scaling,
                        cones,
                        self.max_schur_bytes,
                        self.threads,
                        &fact,
                        self.dense_delta > 0.0,
                    );
                    *factor = Some(fact);
                }
                crate::prof::add(crate::prof::FACTOR, __t1);
            }
            SchurStorage::Sparse(st) if st.sticky_dense => {
                let threads = self.threads;
                let schur = st.fallback.get_or_insert_with(|| Matrix::zeros(eq, eq));
                self.assembler.assemble_blocks_lower_parallel_into(
                    &self.scaling,
                    schur,
                    threads,
                )?;
                let schur = st.fallback.take().expect("assembled Schur buffer");
                let fact = factor_dense_schur(
                    &self.assembler,
                    &self.scaling,
                    schur,
                    threads,
                    &mut self.dense_delta,
                )?;
                self.square_root = square_root_fallback(
                    &self.layout,
                    &self.scaling,
                    cones,
                    self.max_schur_bytes,
                    threads,
                    &fact,
                    self.dense_delta > 0.0,
                );
                st.fallback_factor = Some(fact);
                st.dense_active = true;
            }
            SchurStorage::Sparse(st) => {
                let threads = self.threads;
                let __t0 = std::time::Instant::now();
                let (col_ptr, row_idx, values) = st.split.sparse.pattern_and_values_mut();
                // A failed assembly (a Gram kernel's scaling block without a
                // Cholesky factor) takes the same dense fallback as a failed
                // factorization.
                let assembled = self.assembler.assemble_sparse_parallel(
                    &st.plan,
                    &self.scaling,
                    col_ptr,
                    row_idx,
                    values,
                    threads,
                );
                crate::prof::add(crate::prof::ASSEMBLE, __t0);
                let __t1 = std::time::Instant::now();
                let blocks = self.scaling.blocks();
                let mut factored = assembled.and_then(|()| {
                    st.split
                        .factorize(|b| blocks[b][(0, 0)], threads, schur_log())
                });
                crate::prof::add(crate::prof::FACTOR, __t1);
                // The split solve lost accuracy (or broke down): continue with
                // the unsplit sparse factor, which has no Woodbury step for the
                // dense columns, before resorting to dense storage.
                if (factored.is_err() || st.split.pinned() > st.pin_limit)
                    && let Some((analysis, plan)) = st.unsplit.take()
                {
                    let pinned = st.split.pinned();
                    st.split.release();
                    if let Ok(solver) = SparseSchurSolver::from_analysis(analysis, st.max_bytes) {
                        st.split = SplitSchur::new(solver, Vec::new(), eq);
                        st.split.set_regularized();
                        st.plan = plan;
                        if schur_log() {
                            eprintln!(
                                "HF_SCHUR switching to unsplit sparse: {pinned} pinned rows > {} or failed factor",
                                st.pin_limit
                            );
                        }
                        let __t0 = std::time::Instant::now();
                        let (col_ptr, row_idx, values) = st.split.sparse.pattern_and_values_mut();
                        let assembled = self.assembler.assemble_sparse_parallel(
                            &st.plan,
                            &self.scaling,
                            col_ptr,
                            row_idx,
                            values,
                            threads,
                        );
                        crate::prof::add(crate::prof::ASSEMBLE, __t0);
                        let __t1 = std::time::Instant::now();
                        factored = assembled.and_then(|()| {
                            st.split
                                .factorize(|b| blocks[b][(0, 0)], threads, schur_log())
                        });
                        crate::prof::add(crate::prof::FACTOR, __t1);
                    }
                }
                if schur_log() {
                    let t = st.split.timings;
                    let ph = *self.assembler.last_phase.lock().unwrap();
                    eprintln!(
                        "HF_SCHUR phases: scalar {:.3} small {:.3} singleton {:.3} general {:.3} gather {:.3} deferred {:.3} gram {:.3} fill_wall {:.3}",
                        ph[0], ph[1], ph[2], ph[3], ph[4], ph[5], ph[6], ph[7]
                    );
                    eprintln!(
                        "HF_SCHUR refresh: rank {} pinned {} asm {:.3} factor {:.3} (+{} rounds) W {:.3} C {:.3} probe {:.1e} {}",
                        st.split.rank(),
                        st.split.pinned(),
                        __t0.elapsed().as_secs_f64() - __t1.elapsed().as_secs_f64(),
                        t[0],
                        t[3],
                        t[1],
                        t[2],
                        st.split.probe_residual,
                        match &factored {
                            Ok(()) => "ok".to_string(),
                            Err(e) => format!("failed: {e}"),
                        }
                    );
                }
                let inaccurate = factored.is_ok() && st.split.pinned() > st.pin_limit;
                // An unsplit factor that breaks down even with the largest
                // diagonal regularization is not tried again.
                if factored.is_err() && st.split.is_regularized() {
                    st.sticky_dense = true;
                }
                if (factored.is_err() || inaccurate) && st.dense_fits {
                    // The sparse factor of M_s broke down, or the split solve
                    // lost accuracy (M_s is far more singular than M near the
                    // boundary, and many pinned rows make the Woodbury step
                    // inaccurate). Use dense storage for this refresh, and for
                    // the rest of the solve once accuracy was lost.
                    if inaccurate {
                        st.sticky_dense = true;
                        // Sparse storage is not used again; free it before the
                        // dense matrix is allocated.
                        st.split.release();
                        if schur_log() {
                            eprintln!(
                                "HF_SCHUR switching to dense: {} pinned rows > {}",
                                st.split.pinned(),
                                st.pin_limit
                            );
                        }
                    }
                    st.fallbacks += 1;
                    let __t0 = std::time::Instant::now();
                    let schur = st.fallback.get_or_insert_with(|| Matrix::zeros(eq, eq));
                    self.assembler.assemble_blocks_lower_parallel_into(
                        &self.scaling,
                        schur,
                        threads,
                    )?;
                    crate::prof::add(crate::prof::ASSEMBLE, __t0);
                    let __t1 = std::time::Instant::now();
                    let schur = st.fallback.take().expect("assembled Schur buffer");
                    let fact = factor_dense_schur(
                        &self.assembler,
                        &self.scaling,
                        schur,
                        threads,
                        &mut self.dense_delta,
                    )?;
                    self.square_root = square_root_fallback(
                        &self.layout,
                        &self.scaling,
                        cones,
                        self.max_schur_bytes,
                        threads,
                        &fact,
                        self.dense_delta > 0.0,
                    );
                    st.fallback_factor = Some(fact);
                    st.dense_active = true;
                    crate::prof::add(crate::prof::FACTOR, __t1);
                } else {
                    factored?;
                }
            }
        }
        Ok(())
    }
}

impl SchurBackend for BlockKktBackend {
    fn dims(&self) -> (usize, usize) {
        (self.layout.n, self.layout.eq)
    }

    fn diagonal(&self) -> &[f64] {
        &self.layout.d
    }

    fn f_mul(&self, x: &[f64], out: &mut [f64]) {
        self.layout.f_mul(x, out, self.threads);
    }

    fn ft_mul(&self, y: &[f64], out: &mut [f64]) {
        self.layout.ft_mul(y, out, self.threads);
    }

    fn solve_square_root(
        &mut self,
        t: &[f64],
        u: &[f64],
        work: &mut crate::structured_kkt::Work,
    ) -> Result<bool> {
        let Some(qr) = &mut self.square_root else {
            return Ok(false);
        };
        if work.q.iter().all(|&v| v == 0.0) {
            work.ft.fill(0.0);
        } else {
            self.scaling.apply_root(&work.q, &mut work.ft, false)?;
        }
        self.layout.f_mul(u, &mut work.eq, self.threads);
        for ((y, &t), &fu) in work
            .rhs_y
            .col_as_slice_mut(0)
            .iter_mut()
            .zip(t)
            .zip(&work.eq)
        {
            *y = -t - fu;
        }
        qr.solve(&mut work.ft, &mut work.rhs_y);
        self.scaling.apply_root(&work.ft, &mut work.h, true)?;
        Ok(true)
    }

    fn use_affine_slack_recovery(&self) -> bool {
        // Exact Gram selector rows recover slack without amplifying roundoff
        // through the ill-conditioned cone scaling near an SDP boundary.
        true
    }

    fn refresh(&mut self, cones: &CompositeCone) -> Result<()> {
        let result = self.refresh_storage(cones);
        if crate::heap::trim_level() >= 2 {
            crate::heap::trim();
        }
        result
    }

    fn solve_schur_in_place(&self, rhs: &mut Matrix) -> Result<()> {
        if self.identity_active {
            if rhs.nrows() != self.identity_diag.len() {
                return Err(Error::new("SPD solve matrix dimension mismatch"));
            }
            for c in 0..rhs.ncols() {
                let col = rhs.col_as_slice_mut(c);
                for (v, &d) in col.iter_mut().zip(&self.identity_diag) {
                    *v /= d;
                }
            }
            return crate::linalg::check_finite(rhs);
        }
        match &self.schur_storage {
            SchurStorage::Dense { factor, .. } => {
                let __t0 = std::time::Instant::now();
                let r = factor
                    .as_ref()
                    .ok_or_else(|| Error::new("missing block Schur factor"))?
                    .solve_matrix_in_place(rhs);
                crate::prof::add(crate::prof::SCHUR_SOLVE, __t0);
                crate::prof::count(crate::prof::N_SCHUR);
                r
            }
            SchurStorage::Sparse(st) => {
                let __t0 = std::time::Instant::now();
                let r = if st.dense_active {
                    st.fallback_factor
                        .as_ref()
                        .ok_or_else(|| Error::new("missing block Schur factor"))?
                        .solve_matrix_in_place(rhs)
                } else {
                    st.split.solve_in_place(rhs)
                };
                crate::prof::add(crate::prof::SCHUR_SOLVE, __t0);
                crate::prof::count(crate::prof::N_SCHUR);
                r
            }
        }
    }

    fn apply_scaling(&mut self, x: &[f64], out: &mut [f64]) -> Result<()> {
        let __g = crate::prof::Guard(crate::prof::APPLY, std::time::Instant::now());
        let pool = self.layout.pool(self.threads);
        self.scaling.apply_pooled(x, out, self.threads, pool)
    }

    fn solver_info(&self) -> LinearSolverInfo {
        let nnz_l = match &self.schur_storage {
            SchurStorage::Dense { .. } => self.layout.eq * (self.layout.eq + 1) / 2,
            SchurStorage::Sparse(st) => st.split.sparse.nnz_l(),
        };
        LinearSolverInfo {
            name: "block-schur",
            nnz_l,
        }
    }
}

/// Factor an assembled dense Schur matrix. Near convergence the matrix can
/// lose definiteness to rounding (pw_P3_n, iteration 39 at mu = 1e-6: "matrix
/// is not positive definite"), which used to stop the IPM with a numerical
/// error well short of the requested accuracy. Then the matrix is assembled
/// again with `delta * max(diag)` added to its diagonal, for delta = 1e-14,
/// 1e-12, 1e-10 in turn, and refinement against the original KKT operator
/// corrects the regularized solves. The delta that worked is kept in `delta`
/// and applied up front at later refreshes, which then need one assembly.
fn factor_dense_schur(
    assembler: &SparseSchur,
    scaling: &PsdBlockDiagonal,
    mut schur: Matrix,
    threads: usize,
    delta: &mut f64,
) -> Result<SpdFactor> {
    const LADDER: [f64; 3] = [1e-14, 1e-12, 1e-10];
    fn regularize(schur: &mut Matrix, delta: f64) -> bool {
        let eq = schur.nrows();
        let dmax = (0..eq).map(|j| schur[(j, j)]).fold(0.0, f64::max);
        if !(dmax.is_finite() && dmax > 0.0) {
            return false;
        }
        for j in 0..eq {
            schur[(j, j)] += delta * dmax;
        }
        true
    }
    let eq = schur.nrows();
    let first = *delta;
    if first > 0.0 && !regularize(&mut schur, first) {
        return Err(Error::new("nonpositive dense Schur diagonal"));
    }
    let error = match SpdFactor::from_checked_lower_owned_with_threads(schur, threads) {
        Ok(factor) => return Ok(factor),
        Err(error) => error,
    };
    for &d in LADDER.iter().filter(|&&d| d > first) {
        let mut schur = Matrix::zeros(eq, eq);
        assembler.assemble_blocks_lower_parallel_into(scaling, &mut schur, threads)?;
        if !regularize(&mut schur, d) {
            break;
        }
        if let Ok(factor) = SpdFactor::from_checked_lower_owned_with_threads(schur, threads) {
            if schur_log() {
                eprintln!("HF_SCHUR dense factor regularized by {d:.0e} * max diag");
            }
            *delta = d;
            return Ok(factor);
        }
    }
    Err(error)
}

// W maps X to R' X R in isometric svec coordinates. The Schur matrix is
// (W F')' (W F'). Preserve small singular values by factoring W F' directly
// when cancellation in the normal equations leaves a small Cholesky pivot.
fn scaled_constraint_basis(layout: &Layout, cones: &CompositeCone, limit: usize) -> Option<Matrix> {
    let (n, eq) = (layout.n, layout.eq);
    // QR needs a tall matrix, a small Householder block and its kernel scratch.
    // Use the same padded storage sizes as colmat before allocating any of them.
    if !SpdFactor::schur_qr_fits(n, eq, limit) {
        return None;
    }
    let mut basis = Matrix::zeros(n, eq);
    // F in column (cone coordinate) order; a coordinate may sit in several rows.
    let f = &layout.f_csc;
    let terms = |col: usize| {
        f.index[f.ptr[col]..f.ptr[col + 1]]
            .iter()
            .zip(&f.value[f.ptr[col]..f.ptr[col + 1]])
    };
    let mut offset = 0;
    for cone in cones.iter() {
        match cone {
            ConeBlock::Zero(_) => (),
            ConeBlock::Nonnegative(nn) => {
                let mut h = vec![0.0; nn.numel()];
                nn.get_hs(&mut h);
                for (i, &hi) in h.iter().enumerate() {
                    for (&row, &v) in terms(offset + i) {
                        basis[(offset + i, row)] = v * hi.sqrt();
                    }
                }
                offset += h.len();
            }
            ConeBlock::RealPsd(psd) => {
                let side = psd.degree();
                let r = psd.scaling_factor();
                let mut col = offset;
                for b in 0..side {
                    for a in 0..=b {
                        for (&row, &value) in terms(col) {
                            let value = if a == b {
                                value
                            } else {
                                value * std::f64::consts::FRAC_1_SQRT_2
                            };
                            let dst = basis.col_as_slice_mut(row);
                            let mut k = offset;
                            for j in 0..side {
                                for i in 0..=j {
                                    let mut v = r[a + i * side] * r[b + j * side];
                                    if a != b {
                                        v += r[b + i * side] * r[a + j * side];
                                    }
                                    let scale = if i == j {
                                        1.0
                                    } else {
                                        std::f64::consts::SQRT_2
                                    };
                                    dst[k] += value * (scale * v);
                                    k += 1;
                                }
                            }
                        }
                        col += 1;
                    }
                }
                offset = col;
            }
            _ => return None,
        }
    }
    Some(basis)
}

/// v0.1.3's square-root fallback: when the dense Schur factor is regularized
/// or has a pivot below `sqrt(8 eps)` of the largest one
/// (cancellation in the normal equations), solve the KKT system through a QR
/// factor of `W F'` instead. Only with `HF_SCHUR_QR=1` (`square_root_enabled`).
fn square_root_fallback(
    layout: &Layout,
    scaling: &PsdBlockDiagonal,
    cones: &CompositeCone,
    limit: usize,
    threads: usize,
    fact: &SpdFactor,
    regularized: bool,
) -> Option<crate::linalg::SchurQr> {
    if !square_root_enabled() || !scaling.uses_nt_factor() {
        if schur_log() {
            eprintln!("HF_SCHUR qr-check nt_factor={}", scaling.uses_nt_factor());
        }
        return None;
    }
    let l = fact.lower();
    let eq = l.nrows();
    let (min_l, max_l) = (0..eq)
        .map(|j| l[(j, j)])
        .fold((f64::INFINITY, 0.0_f64), |(a, b), v| (a.min(v), b.max(v)));
    if schur_log() {
        eprintln!(
            "HF_SCHUR qr-check nt_factor=true regularized={regularized} min_l/max_l={:.3e}",
            min_l / max_l
        );
    }
    if !regularized && min_l >= (8.0 * f64::EPSILON).sqrt() * max_l {
        return None;
    }
    let started = std::time::Instant::now();
    let qr = crate::linalg::SchurQr::new(scaled_constraint_basis(layout, cones, limit)?, threads)
        .ok()?;
    if schur_log() {
        eprintln!(
            "HF_SCHUR square-root QR fallback ({}x{eq}) in {:.2}s",
            layout.n,
            started.elapsed().as_secs_f64()
        );
    }
    Some(qr)
}

fn is_identity_matrix(n: usize, g: &[f64]) -> bool {
    if g.len() != n.saturating_mul(n) {
        return false;
    }
    for j in 0..n {
        let col = &g[j * n..(j + 1) * n];
        for (i, &v) in col.iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            if v != expected {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
type BlockKkt = StructuredKkt<BlockKktBackend>;

#[cfg(test)]
thread_local! {
    /// Makes the real block-Schur factory fail on this thread (fallback tests).
    pub(crate) static FAIL_SETUP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn factory_with_options(
    data: &ProblemData,
    _cones: &CompositeCone,
    _settings: &IpmSettings,
    max_schur_bytes: usize,
    threads: usize,
) -> std::result::Result<Box<dyn KktSolver>, String> {
    #[cfg(test)]
    if FAIL_SETUP.with(std::cell::Cell::get) {
        return Err("injected block Schur setup failure".into());
    }
    let backend = BlockKktBackend::new_with_options(data, max_schur_bytes, threads)
        .map_err(|e| e.to_string())?;
    let solver = StructuredKkt::new(backend).map_err(|e| e.to_string())?;
    Ok(Box::new(solver))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selector(e: &[Vec<f64>], d: &[f64]) -> CscMatrix {
        let mut colptr = vec![0];
        let mut rowval = Vec::new();
        let mut nzval = Vec::new();
        for (j, &diagonal) in d.iter().enumerate() {
            for (i, row) in e.iter().enumerate() {
                if row[j] != 0. {
                    rowval.push(i);
                    nzval.push(row[j]);
                }
            }
            rowval.push(e.len() + j);
            nzval.push(-diagonal);
            colptr.push(nzval.len());
        }
        CscMatrix::new(e.len() + d.len(), d.len(), colptr, rowval, nzval)
    }

    // Independent scalar-loop congruence, including explicit svec conversion.
    fn reference_h(sides: &[usize], blocks: &[Vec<f64>], v: &[f64]) -> Vec<f64> {
        let mut out = Vec::new();
        let mut offset = 0;
        for (&side, g) in sides.iter().zip(blocks) {
            let mut x = vec![0.; side * side];
            let mut k = offset;
            for j in 0..side {
                for i in 0..=j {
                    let value = v[k] / if i == j { 1. } else { 2_f64.sqrt() };
                    x[i + j * side] = value;
                    x[j + i * side] = value;
                    k += 1;
                }
            }
            for j in 0..side {
                for i in 0..=j {
                    let mut value = 0.;
                    for a in 0..side {
                        for b in 0..side {
                            value += g[i + a * side] * x[a + b * side] * g[b + j * side];
                        }
                    }
                    out.push(value * if i == j { 1. } else { 2_f64.sqrt() });
                }
            }
            offset = k;
        }
        out
    }

    fn check_solves(cones: &[ConeSpec], e: Vec<Vec<f64>>, d: Vec<f64>, blocks: Vec<Vec<f64>>) {
        let layout = Layout::new(&selector(&e, &d), cones).unwrap();
        let mut scaling = PsdBlockDiagonal::identity(&layout.sides).unwrap();
        for (i, g) in blocks.iter().enumerate() {
            scaling.set_block_column_major(i, g).unwrap();
        }
        let form = BlockPsdEquality {
            b_matrix: layout.f_coo(),
            b: vec![0.; layout.eq],
            c: vec![0.; layout.n],
            blocks: layout.sides.clone(),
            scales: crate::expected_scales(&layout.sides, layout.n).unwrap(),
            objective_offset: 0.,
            source_objective_sign: 1,
        };
        let assembler = SparseSchur::new(&form).unwrap();
        let mut schur = Matrix::zeros(layout.eq, layout.eq);
        assembler
            .assemble_blocks_into(&scaling, &mut schur)
            .unwrap();
        let factor = if layout.eq == 0 {
            None
        } else {
            Some(SpdFactor::from_checked_symmetric(&schur).unwrap())
        };
        let n = layout.n;
        let eq = layout.eq;
        let backend = BlockKktBackend {
            layout,
            scaling,
            assembler,
            schur_storage: SchurStorage::Dense {
                buffer: None,
                factor,
            },
            diagonal: vec![0.; n],
            identity_diag: vec![1.; eq],
            identity_active: false,
            threads: 1,
            dense_delta: 0.0,
            max_schur_bytes: MAX_SCHUR_BYTES,
            square_root: None,
        };
        let mut solver = BlockKkt::new(backend).unwrap();
        let size = 2 * n + eq;
        for seed in 0..5 {
            let rhs: Vec<f64> = (0..size)
                .map(|i| (((i * 13 + seed * 7) % 23) as f64 - 11.) / 7.)
                .collect();
            let mut solution = vec![0.; size];
            BlockKkt::solve_once(&mut solver.backend, &rhs, &mut solution, &mut solver.work)
                .unwrap();
            let y = &solution[n..n + eq];
            let v = &solution[n + eq..];
            let hv = reference_h(&solver.backend.layout.sides, &blocks, v);
            let mut actual = vec![0.; size];
            for j in 0..n {
                actual[j] = e.iter().zip(y).map(|(row, yi)| row[j] * yi).sum::<f64>() - d[j] * v[j];
                actual[n + eq + j] = -d[j] * solution[j] - hv[j];
            }
            for (i, row) in e.iter().enumerate() {
                actual[n + i] = row.iter().zip(&solution[..n]).map(|(a, x)| a * x).sum();
            }
            for (i, (&got, &want)) in actual.iter().zip(&rhs).enumerate() {
                assert!(
                    (got - want).abs() < 2e-11 * (1. + want.abs()),
                    "KKT row {i}: {got} != {want}"
                );
            }
            let mut error = vec![0.; size];
            let norm = BlockKkt::residual(
                &mut solver.backend,
                &rhs,
                &solution,
                &mut error,
                &mut solver.work,
            )
            .unwrap();
            assert!(norm < 2e-11);
            // A wrong candidate must produce the actual full-system residual too.
            solution[0] += 0.25;
            BlockKkt::residual(
                &mut solver.backend,
                &rhs,
                &solution,
                &mut error,
                &mut solver.work,
            )
            .unwrap();
            assert!((error[n + eq] - 0.25 * d[0]).abs() < 2e-11);
        }
    }

    #[test]
    fn arbitrary_rhs_mixed_psd_scalar_nonuniform_selector() {
        check_solves(
            &[
                ConeSpec::Zero(2),
                ConeSpec::RealPsd(2),
                ConeSpec::Nonnegative(2),
            ],
            vec![vec![1.2, 0., -0.7, 0., 0.], vec![0., 2.1, 0., -1.3, 0.8]],
            vec![0.3, 2.7, 1.4, 0.8, 3.2],
            vec![vec![2.0, 0.6, 0.6, 1.3], vec![0.7], vec![1.8]],
        );
    }

    #[test]
    fn arbitrary_rhs_multiple_psd_blocks() {
        check_solves(
            &[
                ConeSpec::Zero(2),
                ConeSpec::RealPsd(2),
                ConeSpec::RealPsd(2),
            ],
            vec![
                vec![1., 0., -2., 0.5, 0., 0.],
                vec![0., -0.8, 0., 0., 1.7, 0.4],
            ],
            vec![0.4, 1.1, 2.3, 0.7, 3.1, 1.8],
            vec![vec![1.4, -0.35, -0.35, 2.2], vec![2.3, 0.8, 0.8, 1.1]],
        );
    }

    #[test]
    fn equality_free_and_identity_initialization() {
        check_solves(
            &[ConeSpec::RealPsd(2)],
            vec![],
            vec![0.2, 1.7, 3.],
            vec![vec![1.6, 0.4, 0.4, 0.9]],
        );
        check_solves(
            &[ConeSpec::Zero(1), ConeSpec::RealPsd(2)],
            vec![vec![1., -2., 0.5]],
            vec![0.2, 1.7, 3.],
            vec![vec![1., 0., 0., 1.]],
        );
    }

    #[test]
    fn arbitrary_rhs_overlapping_supports() {
        // Rows share PSD and diagonal coordinates within and across blocks.
        check_solves(
            &[
                ConeSpec::Zero(3),
                ConeSpec::RealPsd(2),
                ConeSpec::Nonnegative(2),
            ],
            vec![
                vec![1.2, 0.5, -0.7, 0.9, 0.],
                vec![0.4, 2.1, 0., -1.3, 0.8],
                vec![0., -0.6, 1.5, 0., 0.8],
            ],
            vec![0.3, 2.7, 1.4, 0.8, 3.2],
            vec![vec![2.0, 0.6, 0.6, 1.3], vec![0.7], vec![1.8]],
        );
        check_solves(
            &[
                ConeSpec::Zero(3),
                ConeSpec::RealPsd(2),
                ConeSpec::RealPsd(2),
            ],
            vec![
                vec![1., 0.3, -2., 0.5, 0., 0.],
                vec![1., -0.8, 0., 0.5, 1.7, 0.4],
                vec![0., 0., 0.6, 0.5, -1.1, 0.4],
            ],
            vec![0.4, 1.1, 2.3, 0.7, 3.1, 1.8],
            vec![vec![1.4, -0.35, -0.35, 2.2], vec![2.3, 0.8, 0.8, 1.1]],
        );
    }

    #[test]
    fn overlapping_layout_skips_identity_shortcut_and_matches_sparse_schur() {
        // 40 rows (above the identity shortcut threshold) over 20 PSD blocks
        // of order 2 and 40 diagonal coordinates. Row pairs share a PSD and a
        // diagonal coordinate, so F F' is not diagonal at the identity scaling,
        // while the row co-occurrence stays sparse.
        let num_blocks = 20;
        let eq = 2 * num_blocks;
        let psd_width = 3 * num_blocks;
        let n = psd_width + eq;
        let mut cones = vec![ConeSpec::Zero(eq)];
        cones.extend(std::iter::repeat_n(ConeSpec::RealPsd(2), num_blocks));
        cones.push(ConeSpec::Nonnegative(eq));
        let mut e = vec![vec![0.0; n]; eq];
        for b in 0..num_blocks {
            let next = (b + 1) % num_blocks;
            e[2 * b][3 * b] = 1.0 + 0.1 * b as f64;
            e[2 * b][3 * b + 1] = 0.5;
            e[2 * b][psd_width + 2 * b] = 0.9;
            e[2 * b + 1][3 * b] = -0.7;
            e[2 * b + 1][3 * next + 2] = 0.8;
            e[2 * b + 1][psd_width + 2 * b] = 0.4;
            e[2 * b + 1][psd_width + 2 * b + 1] = 1.1;
        }
        let d: Vec<f64> = (0..n).map(|j| 0.5 + 0.03 * j as f64).collect();
        let a = selector(&e, &d);
        let settings = IpmSettings::default();
        let data = ProblemData::new(&vec![0.1; n], &a, &vec![0.0; eq + n], &cones, &settings);
        assert!(Layout::new(&data.a, &data.cones).unwrap().overlapping);
        let mut comp = CompositeCone::new(&cones, true);
        comp.set_identity_scaling();
        let dense_backend = BlockKktBackend::new_with_options(&data, MAX_SCHUR_BYTES, 1).unwrap();
        assert!(matches!(
            dense_backend.schur_storage,
            SchurStorage::Dense { .. }
        ));
        let mut dense = BlockKkt::new(dense_backend).unwrap();
        let guard = crate::schur::required_bytes(eq).unwrap() / 2;
        let sparse_backend = BlockKktBackend::new_with_options(&data, guard, 1).unwrap();
        assert!(matches!(
            sparse_backend.schur_storage,
            SchurStorage::Sparse(_)
        ));
        let mut sparse = BlockKkt::new(sparse_backend).unwrap();
        let rhs: Vec<f64> = (0..n + eq + n)
            .map(|i| ((i * 13 % 23) as f64 - 11.0) / 7.0)
            .collect();
        for generation in 0..2 {
            if generation == 1 {
                let mut s_vec = vec![0.0; eq + n];
                let mut z_vec = vec![0.0; eq + n];
                for b in 0..num_blocks {
                    let off = eq + 3 * b;
                    s_vec[off..off + 3].copy_from_slice(&[1.5 + 0.05 * b as f64, 0.2, 2.0]);
                    z_vec[off..off + 3].copy_from_slice(&[0.8, -0.15, 1.3 + 0.04 * b as f64]);
                }
                for k in 0..eq {
                    s_vec[eq + psd_width + k] = 1.0 + 0.05 * k as f64;
                    z_vec[eq + psd_width + k] = 2.0 - 0.02 * k as f64;
                }
                assert!(comp.update_scaling(&s_vec, &z_vec));
            }
            assert!(dense.update(&comp, &settings));
            assert!(sparse.update(&comp, &settings));
            assert!(!dense.backend.identity_active);
            dense.set_rhs(&rhs[..n], &rhs[n..]);
            sparse.set_rhs(&rhs[..n], &rhs[n..]);
            let (mut xd, mut zd) = (vec![0.0; n], vec![0.0; eq + n]);
            let (mut xs, mut zs) = (vec![0.0; n], vec![0.0; eq + n]);
            assert!(dense.solve(Some(&mut xd), Some(&mut zd), &settings));
            assert!(sparse.solve(Some(&mut xs), Some(&mut zs), &settings));
            for (&a, &b) in xs.iter().chain(&zs).zip(xd.iter().chain(&zd)) {
                assert!((a - b).abs() < 1e-10 * (1.0 + b.abs()));
            }
            assert_real_kkt_residual(&data, &mut comp, &rhs, &xd, &zd);
            // The assembled Schur matrix is the original F H F' contraction.
            let SchurStorage::Dense {
                factor: Some(factor),
                ..
            } = &dense.backend.schur_storage
            else {
                panic!("expected a dense factor");
            };
            let l = factor.lower();
            let reference = original_schur(&dense);
            for j in 0..eq {
                for i in j..eq {
                    let llt: f64 = (0..=j).map(|k| l[(i, k)] * l[(j, k)]).sum();
                    let want = reference[(i, j)];
                    assert!((llt - want).abs() < 1e-10 * (1.0 + want.abs()));
                }
            }
        }
    }

    #[test]
    fn rejects_unsupported_or_rank_deficient_layouts() {
        let cones = [ConeSpec::Zero(2), ConeSpec::Nonnegative(2)];
        let shared = Layout::new(&selector(&[vec![1., 0.], vec![2., 1.]], &[1., 1.]), &cones);
        assert!(shared.unwrap().overlapping);
        assert!(Layout::new(&selector(&[vec![1., 1.], vec![0., 0.]], &[1., 1.]), &cones).is_err());
        let scalar = [ConeSpec::Nonnegative(2)];
        for d in [[0., 1.], [-1., 1.], [f64::NAN, 1.], [f64::INFINITY, 1.]] {
            assert!(Layout::new(&selector(&[], &d), &scalar).is_err());
        }
        assert!(Layout::new(&selector(&[], &[1., 1.]), &[ConeSpec::HermitianPsd(2)]).is_err());
        assert!(Layout::new(&selector(&[], &[1., 1.]), &[ConeSpec::RealPsd(2)]).is_err());
        let off_diagonal = CscMatrix::new(2, 2, vec![0, 1, 2], vec![1, 0], vec![-1., -1.]);
        assert!(Layout::new(&off_diagonal, &scalar).is_err());
        let a = selector(&[], &[1., 1.]);
        assert!(eligible(&a, &[0., 0.], &scalar));
        assert!(!eligible(&a, &[0., 1.], &scalar));
        assert!(!eligible(&a, &[0.], &scalar));
    }

    fn real_scaling_fixture() -> (BlockKkt, CompositeCone, IpmSettings, ProblemData) {
        let types = vec![
            ConeSpec::Zero(2),
            ConeSpec::RealPsd(3),
            ConeSpec::Nonnegative(2),
        ];
        let e = vec![
            vec![1.2, 0., -0.7, 0., 1.8, 0., 0.4, 0.],
            vec![0., 2.1, 0., -1.3, 0., 0.8, 0., -2.],
        ];
        let a = selector(&e, &[0.3, 2.7, 1.4, 0.8, 3.2, 0.6, 1.1, 4.]);
        let settings = IpmSettings::default();
        let mut cones = CompositeCone::new(&types, true);
        let mut b = vec![0.; 10];
        b[0] = 1.;
        b[1] = -0.4;
        let mut data = ProblemData::new(&[0.3; 8], &a, &b, &types, &settings);
        data.equilibrate(&cones, &settings);
        let backend = BlockKktBackend::new_with_options(&data, MAX_SCHUR_BYTES, 1).unwrap();
        let solver = BlockKkt::new(backend).unwrap();
        assert!(
            solver
                .backend
                .layout
                .d
                .iter()
                .any(|v| (v - solver.backend.layout.d[0]).abs() > 1e-3)
        );
        let rt = 2_f64.sqrt();
        // Strictly diagonally dominant SPD matrices S and Z that do not commute.
        let s = [0., 0., 3., 0.4 * rt, 2., -0.2 * rt, 0.3 * rt, 1.5, 1.3, 2.8];
        let z = [
            0.,
            0.,
            1.8,
            -0.3 * rt,
            2.7,
            0.2 * rt,
            0.5 * rt,
            2.1,
            0.7,
            1.6,
        ];
        assert!(cones.update_scaling(&s, &z));
        (solver, cones, settings, data)
    }

    fn assert_real_kkt_residual(
        data: &ProblemData,
        cones: &mut CompositeCone,
        rhs: &[f64],
        x: &[f64],
        z: &[f64],
    ) {
        let mut lhs_x = vec![0.; data.n];
        let mut lhs_z = vec![0.; data.m];
        let mut h = vec![0.; data.m];
        cones.mul_hs(&mut h, z);
        for j in 0..data.n {
            for k in data.a.colptr[j]..data.a.colptr[j + 1] {
                let row = data.a.rowval[k];
                lhs_x[j] += data.a.nzval[k] * z[row];
                lhs_z[row] += data.a.nzval[k] * x[j];
            }
        }
        for i in 0..data.m {
            lhs_z[i] -= h[i];
        }
        for (i, (&actual, &expected)) in lhs_x.iter().chain(&lhs_z).zip(rhs).enumerate() {
            assert!(
                (actual - expected).abs() < 5e-10 * (1. + expected.abs()),
                "real NT KKT row {i}: {actual} != {expected}"
            );
        }
    }

    #[test]
    fn square_root_schur_direction_satisfies_the_mixed_gram_kkt_system() {
        let (mut solver, mut cones, settings, data) = real_scaling_fixture();
        assert!(solver.update(&cones, &settings));
        let backend = &mut solver.backend;
        let basis = scaled_constraint_basis(&backend.layout, &cones, MAX_SCHUR_BYTES).unwrap();
        assert!(scaled_constraint_basis(&backend.layout, &cones, 1).is_none());
        backend.square_root = Some(crate::linalg::SchurQr::new(basis, 1).unwrap());
        let rhs: Vec<f64> = (0..data.n + data.m)
            .map(|i| ((i * 11 % 17) as f64 - 4.0) / 3.0)
            .collect();
        solver.set_rhs(&rhs[..data.n], &rhs[data.n..]);
        let mut x = vec![0.0; data.n];
        let mut z = vec![0.0; data.m];
        assert!(solver.solve(Some(&mut x), Some(&mut z), &settings));
        assert_real_kkt_residual(&data, &mut cones, &rhs, &x, &z);
    }

    #[test]
    fn real_nt_scaling_matches_cone_operator_and_trait_solves() {
        let (mut solver, mut cones, settings, data) = real_scaling_fixture();
        let rhs: Vec<f64> = (0..data.n + data.m)
            .map(|i| ((i * 7 % 19) as f64 - 9.) / 5.)
            .collect();
        solver.set_rhs(&rhs[..data.n], &rhs[data.n..]);
        assert!(
            !solver.solve(None, None, &settings),
            "must update factors before solving"
        );
        assert!(solver.update(&cones, &settings));
        for seed in 0..3 {
            let v: Vec<f64> = (0..data.n)
                .map(|i| (i as f64 - 3. + seed as f64) / 4.)
                .collect();
            let mut explicit_input = vec![0.; data.m];
            explicit_input[2..].copy_from_slice(&v);
            let mut expected = vec![0.; data.m];
            cones.mul_hs(&mut expected, &explicit_input);
            let mut actual = vec![0.; data.n];
            solver.backend.scaling.apply(&v, &mut actual).unwrap();
            for (&a, &b) in actual.iter().zip(&expected[2..]) {
                assert!((a - b).abs() < 1e-11 * (1. + b.abs()));
            }
        }
        let mut x = vec![0.; data.n];
        let mut z = vec![0.; data.m];
        assert!(solver.solve(Some(&mut x), Some(&mut z), &settings));
        assert_real_kkt_residual(&data, &mut cones, &rhs, &x, &z);
        let mut only_x = vec![0.; data.n];
        let mut only_z = vec![0.; data.m];
        assert!(solver.solve(Some(&mut only_x), None, &settings));
        assert!(solver.solve(None, Some(&mut only_z), &settings));
        assert_eq!(x, only_x);
        assert_eq!(z, only_z);
        assert!(solver.solve(None, None, &settings));
        let mut bad_x = vec![0.; data.n - 1];
        assert!(!solver.solve(Some(&mut bad_x), None, &settings));
        let mut bad_z = vec![0.; data.m - 1];
        assert!(!solver.solve(None, Some(&mut bad_z), &settings));
        // A shape error on output does not invalidate the factorization.
        assert!(solver.solve(Some(&mut x), Some(&mut z), &settings));
        // Exercise refreshing from a second actual cone scaling (identity initialization).
        cones.set_identity_scaling();
        assert!(solver.update(&cones, &settings));
        assert!(solver.solve(Some(&mut x), Some(&mut z), &settings));
        assert_real_kkt_residual(&data, &mut cones, &rhs, &x, &z);
    }

    #[test]
    fn trait_invalid_rhs_fails_closed() {
        let (mut solver, cones, settings, data) = real_scaling_fixture();
        assert!(solver.update(&cones, &settings));
        solver.set_rhs(&vec![0.; data.n - 1], &vec![0.; data.m]);
        assert!(!solver.solve(None, None, &settings));
        assert!(!solver.update(&cones, &settings));
    }

    fn original_schur(solver: &BlockKkt) -> Matrix {
        // The backend's assembler has released its scalar entry lists, so the
        // full-matrix reference is assembled by a fresh one.
        let layout = &solver.backend.layout;
        let form = BlockPsdEquality {
            b_matrix: layout.f_coo(),
            b: vec![0.; layout.eq],
            c: vec![0.; layout.n],
            blocks: layout.sides.clone(),
            scales: crate::expected_scales(&layout.sides, layout.n).unwrap(),
            objective_offset: 0.,
            source_objective_sign: 1,
        };
        let mut original = Matrix::zeros(layout.eq, layout.eq);
        SparseSchur::new(&form)
            .unwrap()
            .assemble_blocks_into(&solver.backend.scaling, &mut original)
            .unwrap();
        original
    }

    fn form_for_layout(layout: &Layout) -> BlockPsdEquality {
        BlockPsdEquality {
            b_matrix: layout.f_coo(),
            b: vec![0.; layout.eq],
            c: vec![0.; layout.n],
            blocks: layout.sides.clone(),
            scales: crate::expected_scales(&layout.sides, layout.n).unwrap(),
            objective_offset: 0.,
            source_objective_sign: 1,
        }
    }

    fn dense_buffer_mut(solver: &mut BlockKkt) -> &mut Option<Matrix> {
        match &mut solver.backend.schur_storage {
            SchurStorage::Dense { buffer, .. } => buffer,
            SchurStorage::Sparse(_) => panic!("expected dense Schur storage"),
        }
    }

    fn dense_parts(solver: &BlockKkt) -> (&Option<Matrix>, &Option<SpdFactor>) {
        match &solver.backend.schur_storage {
            SchurStorage::Dense { buffer, factor } => (buffer, factor),
            SchurStorage::Sparse(_) => panic!("expected dense Schur storage"),
        }
    }

    #[test]
    fn owned_schur_storage_recycles_across_scaling_updates_and_matches_borrowed_solves() {
        let (mut solver, mut cones, settings, data) = real_scaling_fixture();
        // The production lower-only refresh must never require valid upper
        // entries, including on the first factorization of its owned buffer.
        let eq = solver.backend.layout.eq;
        let buffer = dense_buffer_mut(&mut solver).as_mut().unwrap();
        for j in 0..eq {
            for i in 0..j {
                buffer[(i, j)] = f64::NAN;
            }
        }
        #[cfg(feature = "native-lapack")]
        let allocation = dense_parts(&solver).0.as_ref().unwrap().as_ptr();
        for generation in 0_usize..4 {
            if generation.is_multiple_of(2) {
                cones.set_identity_scaling();
            } else {
                let rt = 2_f64.sqrt();
                let s = [
                    0.,
                    0.,
                    3. + generation as f64 / 10.,
                    0.4 * rt,
                    2.,
                    -0.2 * rt,
                    0.3 * rt,
                    1.5,
                    1.3,
                    2.8,
                ];
                let z = [
                    0.,
                    0.,
                    1.8,
                    -0.3 * rt,
                    2.7,
                    0.2 * rt,
                    0.5 * rt,
                    2.1 + generation as f64 / 10.,
                    0.7,
                    1.6,
                ];
                assert!(cones.update_scaling(&s, &z));
            }
            assert!(solver.update(&cones, &settings));
            let (buf, fac) = dense_parts(&solver);
            assert!(buf.is_none(), "original dense Schur must not remain stored");
            #[cfg(feature = "native-lapack")]
            assert_eq!(fac.as_ref().unwrap().lower().as_ptr(), allocation);
            let _ = fac;
            let original = original_schur(&solver);
            let borrowed = SpdFactor::from_checked_symmetric(&original).unwrap();
            let mut ref_scaling = PsdBlockDiagonal::identity(&solver.backend.layout.sides).unwrap();
            for (idx, block) in solver.backend.scaling.blocks().iter().enumerate() {
                let mut col_major = Vec::with_capacity(block.nrows() * block.ncols());
                for j in 0..block.ncols() {
                    col_major.extend_from_slice(block.col_as_slice(j));
                }
                ref_scaling.set_block_column_major(idx, &col_major).unwrap();
            }
            let mut ref_backend = BlockKktBackend {
                layout: Layout::new(&data.a, &data.cones).unwrap(),
                scaling: ref_scaling,
                assembler: SparseSchur::new(&form_for_layout(&solver.backend.layout)).unwrap(),
                schur_storage: SchurStorage::Dense {
                    buffer: None,
                    factor: Some(borrowed),
                },
                diagonal: vec![0.; solver.backend.layout.n],
                identity_diag: vec![1.; solver.backend.layout.eq],
                identity_active: false,
                threads: 1,
                dense_delta: 0.0,
                max_schur_bytes: MAX_SCHUR_BYTES,
                square_root: None,
            };
            for seed in 0..3 {
                let rhs: Vec<_> = (0..data.n + data.m)
                    .map(|i| ((i * 7 + seed * 11) % 19) as f64 / 5. - 1.2)
                    .collect();
                let mut reference = vec![0.; rhs.len()];
                BlockKkt::solve_once(&mut ref_backend, &rhs, &mut reference, &mut solver.work)
                    .unwrap();
                solver.set_rhs(&rhs[..data.n], &rhs[data.n..]);
                let mut x = vec![0.; data.n];
                let mut z = vec![0.; data.m];
                assert!(solver.solve(Some(&mut x), Some(&mut z), &settings));
                for (&actual, &expected) in x.iter().chain(&z).zip(&reference) {
                    assert!((actual - expected).abs() < 1e-11 * (1. + expected.abs()));
                }
                assert_real_kkt_residual(&data, &mut cones, &rhs, &x, &z);
            }
        }
    }

    #[test]
    fn failed_owned_schur_assembly_or_factorization_invalidates_and_can_recover() {
        let (mut solver, mut cones, settings, data) = real_scaling_fixture();
        let rhs: Vec<_> = (0..data.n + data.m).map(|i| i as f64 / 7. - 0.5).collect();
        solver.set_rhs(&rhs[..data.n], &rhs[data.n..]);
        assert!(solver.update(&cones, &settings));
        for coefficient in [0., f64::MAX] {
            let mut bad = form_for_layout(&solver.backend.layout);
            bad.b_matrix.value.fill(coefficient);
            let original = std::mem::replace(
                &mut solver.backend.assembler,
                SparseSchur::new(&bad).unwrap(),
            );
            // Zero rows force factor failure. Finite enormous coefficients
            // instead force assembly's finite-contraction guard to fail.
            assert!(!solver.update(&cones, &settings));
            assert!(!solver.factor_ready);
            let (buf, fac) = dense_parts(&solver);
            assert!(fac.is_none(), "old factor must not survive failure");
            assert_eq!(buf.is_some(), coefficient != 0.);
            assert!(!solver.solve(None, None, &settings));
            solver.backend.assembler = original;
            assert!(solver.update(&cones, &settings));
            let mut x = vec![0.; data.n];
            let mut z = vec![0.; data.m];
            assert!(solver.solve(Some(&mut x), Some(&mut z), &settings));
            assert_real_kkt_residual(&data, &mut cones, &rhs, &x, &z);
        }
        // The same invalidation must happen even before assembly starts.
        // Fresh nonnegative cones have zero scaling until initialized.
        let invalid = CompositeCone::new(&data.cones, true);
        assert!(!solver.update(&invalid, &settings));
        let (buf, fac) = dense_parts(&solver);
        assert!(fac.is_none());
        assert!(buf.is_some());
        assert!(!solver.solve(None, None, &settings));
        assert!(solver.update(&cones, &settings));
        let mut x = vec![0.; data.n];
        let mut z = vec![0.; data.m];
        assert!(solver.solve(Some(&mut x), Some(&mut z), &settings));
        assert_real_kkt_residual(&data, &mut cones, &rhs, &x, &z);
    }

    fn install_inexact_factor(solver: &mut BlockKkt, multiplier: f64) {
        // Production consumes Schur storage. Reconstruct the original matrix
        // here so this test still perturbs that matrix, never the factor itself.
        let original = original_schur(solver);
        let eq = solver.backend.layout.eq;
        let perturbed = Matrix::from_fn(eq, eq, |i, j| multiplier * original[(i, j)]);
        solver.backend.schur_storage = SchurStorage::Dense {
            buffer: None,
            factor: Some(SpdFactor::from_checked_symmetric(&perturbed).unwrap()),
        };
    }

    fn initial_with_residual(solver: &mut BlockKkt) -> (Vec<f64>, f64) {
        let mut initial = vec![0.; solver.solution.len()];
        BlockKkt::solve_once(
            &mut solver.backend,
            &solver.rhs,
            &mut initial,
            &mut solver.work,
        )
        .unwrap();
        let norm = BlockKkt::residual(
            &mut solver.backend,
            &solver.rhs,
            &initial,
            &mut solver.error,
            &mut solver.work,
        )
        .unwrap();
        (initial, norm)
    }

    #[test]
    fn refinement_corrects_a_deliberately_inexact_factor() {
        let (mut solver, mut cones, mut settings, data) = real_scaling_fixture();
        settings.iterative_refinement_enable = true;
        settings.iterative_refinement_abstol = 1e-13;
        settings.iterative_refinement_reltol = 1e-13;
        settings.iterative_refinement_max_iter = 8;
        settings.iterative_refinement_stop_ratio = 2.;
        assert!(solver.update(&cones, &settings));
        // The RHS includes equality forcing, so a perturbed Schur inverse cannot
        // accidentally solve the exact KKT system on the first application.
        let rhs: Vec<f64> = (0..data.n + data.m)
            .map(|i| ((i * 11 % 29) as f64 - 14.) / 3.)
            .collect();
        solver.set_rhs(&rhs[..data.n], &rhs[data.n..]);
        install_inexact_factor(&mut solver, 1.01);
        let (_, before) = initial_with_residual(&mut solver);
        assert!(
            before > 1e-5,
            "initial factor error must trigger refinement"
        );
        let mut x = vec![0.; data.n];
        let mut z = vec![0.; data.m];
        assert!(solver.solve(Some(&mut x), Some(&mut z), &settings));
        let after = BlockKkt::residual(
            &mut solver.backend,
            &solver.rhs,
            &solver.solution,
            &mut solver.error,
            &mut solver.work,
        )
        .unwrap();
        assert!(
            after < before * 1e-8,
            "refinement residual {before} -> {after}"
        );
        assert!(after < 1e-10);
        assert_real_kkt_residual(&data, &mut cones, &rhs, &x, &z);
    }

    #[test]
    fn refinement_rejects_a_divergent_correction_but_keeps_finite_result() {
        let (mut solver, cones, mut settings, data) = real_scaling_fixture();
        settings.iterative_refinement_enable = true;
        settings.iterative_refinement_abstol = 1e-14;
        settings.iterative_refinement_reltol = 1e-14;
        settings.iterative_refinement_max_iter = 4;
        settings.iterative_refinement_stop_ratio = 2.;
        assert!(solver.update(&cones, &settings));
        let rhs: Vec<f64> = (0..data.n + data.m)
            .map(|i| ((i * 11 % 29) as f64 - 14.) / 3.)
            .collect();
        solver.set_rhs(&rhs[..data.n], &rhs[data.n..]);
        install_inexact_factor(&mut solver, 0.1);
        let (initial, before) = initial_with_residual(&mut solver);
        assert!(before > 1e-5);
        // This factor gives a correction that increases the equality residual
        // by nine. Check that premise independently before testing acceptance.
        let correction_rhs = solver.error.clone();
        let mut trial = vec![0.; initial.len()];
        BlockKkt::solve_once(
            &mut solver.backend,
            &correction_rhs,
            &mut trial,
            &mut solver.work,
        )
        .unwrap();
        for (v, &x) in trial.iter_mut().zip(&initial) {
            *v += x;
        }
        let rejected = BlockKkt::residual(
            &mut solver.backend,
            &solver.rhs,
            &trial,
            &mut solver.error,
            &mut solver.work,
        )
        .unwrap();
        assert!(rejected > 8. * before);
        assert!(
            solver.solve(None, None, &settings),
            "upstream convention accepts a finite retained result"
        );
        assert_eq!(
            solver.solution, initial,
            "worse correction must not replace the initial solution"
        );
        assert!(solver.solution.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sparse_schur_solves_chain_coupled_blocks_when_dense_exceeds_guard() {
        let num_blocks = 20;
        let eq = num_blocks * 2;
        let n = num_blocks * 3; // 2x2 PSD blocks (width 3 each)
        let mut cones = vec![ConeSpec::Zero(eq)];
        cones.extend(std::iter::repeat_n(ConeSpec::RealPsd(2), num_blocks));
        let mut e = vec![vec![0.0; n]; eq];
        for b in 0..num_blocks {
            // Each block couples row 2b (diag0) and 2b+1 (offdiag + next block's diag1)
            e[2 * b][3 * b] = 1.0;
            e[2 * b + 1][3 * b + 1] = 1.2;
            let next_b = (b + 1) % num_blocks;
            e[2 * b + 1][3 * next_b + 2] = -0.7;
        }
        let d = vec![1.0; n];
        let a = selector(&e, &d);
        let b_vec = vec![0.0; eq + n];
        let settings = IpmSettings::default();
        let data = ProblemData::new(&vec![0.1; n], &a, &b_vec, &cones, &settings);
        let mut comp = CompositeCone::new(&cones, true);
        comp.set_identity_scaling();

        let dense_bytes = crate::schur::required_bytes(eq).unwrap();
        // Force sparse path by setting guard below dense_bytes (but enough for sparse).
        let sparse_guard = dense_bytes / 2;
        let backend_sparse = BlockKktBackend::new_with_options(&data, sparse_guard, 1).unwrap();
        assert!(matches!(
            backend_sparse.schur_storage,
            SchurStorage::Sparse(_)
        ));
        let mut sparse_solver = BlockKkt::new(backend_sparse).unwrap();

        let backend_dense = BlockKktBackend::new_with_options(&data, MAX_SCHUR_BYTES, 1).unwrap();
        assert!(matches!(
            backend_dense.schur_storage,
            SchurStorage::Dense { .. }
        ));
        let mut dense_solver = BlockKkt::new(backend_dense).unwrap();

        assert!(sparse_solver.update(&comp, &settings));
        assert!(dense_solver.update(&comp, &settings));
        assert!(dense_solver.backend.identity_active);

        let rhs: Vec<f64> = (0..n + eq + n)
            .map(|i| ((i * 13 % 23) as f64 - 11.0) / 7.0)
            .collect();
        sparse_solver.set_rhs(&rhs[..n], &rhs[n..]);
        dense_solver.set_rhs(&rhs[..n], &rhs[n..]);
        let (mut xs, mut zs) = (vec![0.0; n], vec![0.0; eq + n]);
        let (mut xd, mut zd) = (vec![0.0; n], vec![0.0; eq + n]);
        assert!(sparse_solver.solve(Some(&mut xs), Some(&mut zs), &settings));
        assert!(dense_solver.solve(Some(&mut xd), Some(&mut zd), &settings));
        for (&a, &b) in xs.iter().chain(&zs).zip(xd.iter().chain(&zd)) {
            assert!((a - b).abs() < 1e-11 * (1.0 + b.abs()));
        }
        assert_real_kkt_residual(&data, &mut comp, &rhs, &xs, &zs);

        // Transition from identity scaling to non-identity NT scaling and verify dense factor takes over.
        let mut s_vec = vec![0.0; eq + n];
        let mut z_vec = vec![0.0; eq + n];
        for b in 0..num_blocks {
            let off = eq + 3 * b;
            s_vec[off] = 1.5 + 0.05 * b as f64;
            s_vec[off + 1] = 0.2;
            s_vec[off + 2] = 2.0 + 0.03 * b as f64;
            z_vec[off] = 0.8 + 0.02 * b as f64;
            z_vec[off + 1] = -0.15;
            z_vec[off + 2] = 1.3 + 0.04 * b as f64;
        }
        assert!(comp.update_scaling(&s_vec, &z_vec));
        assert!(sparse_solver.update(&comp, &settings));
        assert!(dense_solver.update(&comp, &settings));
        assert!(!dense_solver.backend.identity_active);
        sparse_solver.set_rhs(&rhs[..n], &rhs[n..]);
        dense_solver.set_rhs(&rhs[..n], &rhs[n..]);
        assert!(sparse_solver.solve(Some(&mut xs), Some(&mut zs), &settings));
        assert!(dense_solver.solve(Some(&mut xd), Some(&mut zd), &settings));
        for (&a, &b) in xs.iter().chain(&zs).zip(xd.iter().chain(&zd)) {
            assert!((a - b).abs() < 1e-11 * (1.0 + b.abs()));
        }
        assert_real_kkt_residual(&data, &mut comp, &rhs, &xd, &zd);
    }

    /// 2x2 PSD blocks on row pairs, local scalar coordinates, and four scalar
    /// coordinates that each touch about half of the rows (the dense columns).
    /// The last two rows are touched only by dense columns, so `M_s` is
    /// singular there once the dense columns are split off.
    fn split_fixture(dense_h: f64) -> (ProblemData, CompositeCone) {
        let eq = 64;
        let num_psd = (eq - 2) / 2;
        let local = eq - 2;
        let ndense = 4;
        let psd_width = 3 * num_psd;
        let n = psd_width + local + ndense;
        let mut cones = vec![ConeSpec::Zero(eq)];
        cones.extend(std::iter::repeat_n(ConeSpec::RealPsd(2), num_psd));
        cones.push(ConeSpec::Nonnegative(local + ndense));
        let mut e = vec![vec![0.0; n]; eq];
        for b in 0..num_psd {
            let next = (b + 1) % num_psd;
            e[2 * b][3 * b] = 1.0 + 0.1 * b as f64;
            e[2 * b][3 * b + 1] = 0.4;
            e[2 * b + 1][3 * b + 2] = -0.8;
            e[2 * b + 1][3 * next] = 0.3;
        }
        for r in 0..local {
            e[r][psd_width + r] = 0.9 + 0.01 * r as f64;
            if r + 1 < local {
                e[r + 1][psd_width + r] = -0.25;
            }
        }
        for c in 0..ndense {
            let col = psd_width + local + c;
            for (r, row) in e.iter_mut().enumerate() {
                if (r + c) % 2 == 0 || r % 5 == c {
                    row[col] = 0.5 + 0.1 * c as f64 - 0.01 * (r % 7) as f64;
                }
            }
        }
        // Rows eq-2 and eq-1 keep only dense coordinates, with independent coefficients.
        for c in 0..ndense {
            let col = psd_width + local + c;
            e[eq - 2][col] = if c % 2 == 0 {
                1.0 + 0.2 * c as f64
            } else {
                0.0
            };
            e[eq - 1][col] = if c % 2 == 1 {
                0.7 + 0.1 * c as f64
            } else {
                0.3
            };
        }
        let d: Vec<f64> = (0..n).map(|j| 0.6 + 0.02 * (j % 11) as f64).collect();
        let a = selector(&e, &d);
        let settings = IpmSettings::default();
        let data = ProblemData::new(&vec![0.1; n], &a, &vec![0.0; eq + n], &cones, &settings);
        let mut comp = CompositeCone::new(&cones, true);
        let mut s_vec = vec![0.0; eq + n];
        let mut z_vec = vec![0.0; eq + n];
        for b in 0..num_psd {
            let off = eq + 3 * b;
            s_vec[off] = 1.5 + 0.05 * b as f64;
            s_vec[off + 1] = 0.2;
            s_vec[off + 2] = 2.0 + 0.03 * b as f64;
            z_vec[off] = 0.8 + 0.02 * b as f64;
            z_vec[off + 1] = -0.15;
            z_vec[off + 2] = 1.3 + 0.04 * b as f64;
        }
        for k in 0..local + ndense {
            let off = eq + psd_width + k;
            // Scalings h = z / s spread over many orders of magnitude.
            let h = if k >= local {
                dense_h
            } else {
                10f64.powi((k % 9) as i32 - 4)
            };
            s_vec[off] = 1.0;
            z_vec[off] = h;
        }
        assert!(comp.update_scaling(&s_vec, &z_vec));
        (data, comp)
    }

    /// Past the pin limit a split refresh continues on the unsplit sparse
    /// factor (regularized, no pins) instead of dense storage, and its Schur
    /// and refined KKT solves match the dense factor.
    #[test]
    fn split_past_pin_limit_switches_to_unsplit_sparse() {
        let settings = IpmSettings::default();
        for dense_h in [1.0, 1e6, 1e10] {
            let (data, comp) = split_fixture(dense_h);
            let eq = Layout::new(&data.a, &data.cones).unwrap().eq;
            let dense_opts = SchurOptions {
                mode: SchurMode::Dense,
                dense_cols: None,
            };
            let mut dense = BlockKkt::new(
                BlockKktBackend::new_with_schur_options(&data, MAX_SCHUR_BYTES, 1, dense_opts)
                    .unwrap(),
            )
            .unwrap();
            assert!(dense.update(&comp, &settings));
            let rhs = Matrix::from_fn(eq, 1, |i, _| ((i * 7 % 13) as f64 - 6.0) / 5.0);
            let mut expected = rhs.clone();
            dense.backend.solve_schur_in_place(&mut expected).unwrap();
            let scale = (0..eq).fold(0.0f64, |m, i| m.max(expected[(i, 0)].abs()));
            for threads in [1, 3] {
                let opts = SchurOptions {
                    mode: SchurMode::Sparse,
                    dense_cols: Some(4),
                };
                let backend =
                    BlockKktBackend::new_with_schur_options(&data, MAX_SCHUR_BYTES, threads, opts)
                        .unwrap();
                let mut sparse = BlockKkt::new(backend).unwrap();
                {
                    let SchurStorage::Sparse(st) = &mut sparse.backend.schur_storage else {
                        panic!("expected sparse Schur storage");
                    };
                    assert!(st.unsplit.is_some(), "no unsplit analysis kept");
                    // The fixture pins at least two rows.
                    st.pin_limit = 0;
                }
                for round in 0..2 {
                    assert!(sparse.update(&comp, &settings), "h={dense_h} round {round}");
                    let SchurStorage::Sparse(st) = &sparse.backend.schur_storage else {
                        panic!("expected sparse Schur storage");
                    };
                    assert!(!st.dense_active, "h={dense_h} round {round}: went dense");
                    assert!(st.unsplit.is_none() && st.split.is_regularized());
                    assert_eq!((st.split.dense.len(), st.split.pinned()), (0, 0));
                    let mut actual = rhs.clone();
                    sparse.backend.solve_schur_in_place(&mut actual).unwrap();
                    for i in 0..eq {
                        let (a, b) = (actual[(i, 0)], expected[(i, 0)]);
                        assert!(
                            (a - b).abs() <= 1e-8 * scale,
                            "h={dense_h} t={threads} row {i}: {a} vs {b}"
                        );
                    }
                }
                let n = data.n;
                let full: Vec<f64> = (0..n + data.m)
                    .map(|i| ((i * 13 % 23) as f64 - 11.0) / 7.0)
                    .collect();
                sparse.set_rhs(&full[..n], &full[n..]);
                dense.set_rhs(&full[..n], &full[n..]);
                let (mut xs, mut zs) = (vec![0.0; n], vec![0.0; data.m]);
                let (mut xd, mut zd) = (vec![0.0; n], vec![0.0; data.m]);
                assert!(sparse.solve(Some(&mut xs), Some(&mut zs), &settings));
                assert!(dense.solve(Some(&mut xd), Some(&mut zd), &settings));
                for (&a, &b) in xs.iter().chain(&zs).zip(xd.iter().chain(&zd)) {
                    assert!(
                        (a - b).abs() < 1e-9 * (1.0 + b.abs()),
                        "h={dense_h}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn split_sparse_schur_matches_dense_factor_with_dense_columns() {
        let settings = IpmSettings::default();
        for dense_h in [1.0, 1e-6, 1e6, 1e10] {
            let (data, comp) = split_fixture(dense_h);
            let eq = Layout::new(&data.a, &data.cones).unwrap().eq;
            let dense_opts = SchurOptions {
                mode: SchurMode::Dense,
                dense_cols: None,
            };
            let mut dense = BlockKkt::new(
                BlockKktBackend::new_with_schur_options(&data, MAX_SCHUR_BYTES, 1, dense_opts)
                    .unwrap(),
            )
            .unwrap();
            assert!(dense.update(&comp, &settings));
            let rhs = Matrix::from_fn(eq, 1, |i, _| ((i * 7 % 13) as f64 - 6.0) / 5.0);
            let mut expected = rhs.clone();
            dense.backend.solve_schur_in_place(&mut expected).unwrap();
            let scale = (0..eq).fold(0.0f64, |m, i| m.max(expected[(i, 0)].abs()));
            for (k, threads) in [(0, 1), (4, 1), (4, 3), (2, 2)] {
                let opts = SchurOptions {
                    mode: SchurMode::Sparse,
                    dense_cols: Some(k),
                };
                let backend =
                    BlockKktBackend::new_with_schur_options(&data, MAX_SCHUR_BYTES, threads, opts)
                        .unwrap();
                let mut sparse = BlockKkt::new(backend).unwrap();
                assert!(sparse.update(&comp, &settings), "h={dense_h} k={k}");
                let SchurStorage::Sparse(st) = &sparse.backend.schur_storage else {
                    panic!("expected sparse Schur storage");
                };
                assert!(!st.dense_active, "h={dense_h} k={k}: fell back to dense");
                assert_eq!(st.split.dense.len(), k);
                if k == 4 {
                    // The two rows touched only by dense columns are pinned.
                    assert!(st.split.pinned() >= 2, "h={dense_h}: {}", st.split.pinned());
                }
                let mut actual = rhs.clone();
                sparse.backend.solve_schur_in_place(&mut actual).unwrap();
                for i in 0..eq {
                    let (a, b) = (actual[(i, 0)], expected[(i, 0)]);
                    assert!(
                        (a - b).abs() <= 1e-8 * scale,
                        "h={dense_h} k={k} t={threads} row {i}: {a} vs {b}"
                    );
                }
                // Full KKT solve with refinement against the original operator.
                let n = data.n;
                let full: Vec<f64> = (0..n + data.m)
                    .map(|i| ((i * 13 % 23) as f64 - 11.0) / 7.0)
                    .collect();
                sparse.set_rhs(&full[..n], &full[n..]);
                dense.set_rhs(&full[..n], &full[n..]);
                let (mut xs, mut zs) = (vec![0.0; n], vec![0.0; data.m]);
                let (mut xd, mut zd) = (vec![0.0; n], vec![0.0; data.m]);
                assert!(sparse.solve(Some(&mut xs), Some(&mut zs), &settings));
                assert!(dense.solve(Some(&mut xd), Some(&mut zd), &settings));
                for (&a, &b) in xs.iter().chain(&zs).zip(xd.iter().chain(&zd)) {
                    assert!(
                        (a - b).abs() < 1e-9 * (1.0 + b.abs()),
                        "h={dense_h} k={k}: {a} vs {b}"
                    );
                }
            }
        }
    }
}
