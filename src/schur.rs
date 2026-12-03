//! Sparse coefficient contraction for B H B'. No dense constraint matrices.
use crate::block_diagonal::PsdBlockDiagonal;
use crate::linalg::{Matrix, check_symmetric};
use crate::{BlockPsdEquality, Error, Result};
mod gram;

use colmat::{
    Accum, MatMut, MatRef, Par,
    linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul},
};

/// Default allocation guard (512 MiB) shared by dense Schur, QR, and fallback checks.
pub(crate) const MAX_SCHUR_BYTES: usize = 512 * 1024 * 1024;

/// Dense Schur matrix allocation including faer 0.24.4's 64-byte f64 column alignment.
/// Factorization and other workspaces are not included.
pub fn required_bytes(m: usize) -> Result<usize> {
    let padded_rows = m
        .checked_add(7)
        .map(|x| (x / 8) * 8)
        .ok_or_else(|| Error::new("Schur matrix size overflow"))?;
    padded_rows
        .checked_mul(m)
        .and_then(|x| x.checked_mul(8))
        .ok_or_else(|| Error::new("Schur matrix size overflow"))
}

// One upper-triangle matrix entry; off-diagonals imply the transpose entry.
#[derive(Clone)]
struct Entry {
    row: usize,
    col: usize,
    value: f64,
}
struct ColBucket {
    col: usize,
    rows: Vec<usize>,
    r: Vec<usize>,
    val: Vec<f64>,
}
struct Block {
    side: usize,
    rows: Vec<(usize, Vec<Entry>)>,
    singletons: Vec<(usize, Entry)>,
    sing_buckets: Vec<ColBucket>,
    // Per general row: distinct matrix indices of its entries and the
    // contraction kernel chosen for it by estimated cost (sparse storage).
    touched: Vec<Vec<usize>>,
    kernels: Vec<RowKernel>,
    // Kernel for every general row on dense storage: one triangular GEMM per
    // row once the block is large enough, which measured faster than the
    // per-row choice there (the cost model only pays off on sparse storage).
    dense_kernel: RowKernel,
    // Flat copy of the entries for the target contraction `<A_i, M>` of the
    // GEMM kernel: column-major offset `row + col * side` into `M` and the
    // coefficient, doubled off the diagonal (singletons: always doubled).
    // General row `p` owns `tptr[p]..tptr[p + 1]`.
    tptr: Vec<usize>,
    tidx: Vec<u32>,
    tval: Vec<f64>,
    sidx: Vec<u32>,
    sval: Vec<f64>,
}

/// Contraction kernel for one general row `j` of a block, after the F1/F2/F3
/// formulas of Fujisawa, Kojima and Nakata (Math. Program. 79, 1997). Each
/// computes `<A_i, W A_j W>` for the block's singleton rows and for the
/// general rows from `j` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowKernel {
    /// F3: contract coefficient pairs directly with entries of `W`.
    Pairs,
    /// F2: form `A_j W` on the touched indices `T` of `A_j`, then evaluate each
    /// required entry of `W A_j W` as a dot product of length `|T|`.
    Products,
    /// F1: form the upper triangle of `W A_j W` by one triangular GEMM.
    Gemm,
}

/// Cost of one GEMM multiply-add relative to a scattered scalar multiply-add.
const GEMM_FLOP_COST: f64 = 0.25;

/// Blocks below this order always use pair contraction.
const SMALL_BLOCK_SIDE: usize = 16;

/// Dense storage uses the per-row GEMM once a block has this many rows.
const DENSE_GEMM_MIN_ROWS: usize = 32;

impl RowKernel {
    /// Estimated cost of row work with this kernel (same model as `choose`).
    fn cost(self, side: usize, nnz: usize, touched: usize, targets: usize) -> f64 {
        let (side, nnz, touched, targets) =
            (side as f64, nnz as f64, touched as f64, targets as f64);
        let setup = 2.0 * nnz * side + side * touched;
        match self {
            Self::Pairs => 3.0 * nnz * targets,
            Self::Products => setup + side * touched + targets * touched,
            Self::Gemm => setup + GEMM_FLOP_COST * 0.5 * side * side * touched + targets,
        }
    }

    /// Estimated multiply-adds for a row with `nnz` entries over `touched`
    /// distinct indices that contracts against `targets` entries.
    fn choose(side: usize, nnz: usize, touched: usize, targets: usize) -> Self {
        // For small blocks the setup of F1/F2 dominates (the threshold of the
        // former whole-block GEMM path).
        if side < SMALL_BLOCK_SIDE {
            return Self::Pairs;
        }
        let (side, nnz, touched, targets) =
            (side as f64, nnz as f64, touched as f64, targets as f64);
        // Each coefficient pair reads four scattered entries of W.
        let pairs = 3.0 * nnz * targets;
        let setup = 2.0 * nnz * side + side * touched;
        let products = setup + side * touched + targets * touched;
        let gemm = setup + GEMM_FLOP_COST * 0.5 * side * side * touched + targets;
        if pairs <= products && pairs <= gemm {
            Self::Pairs
        } else if products <= gemm {
            Self::Products
        } else {
            Self::Gemm
        }
    }
}
/// Column-parallel sparse assembly plan (see `SparseSchur::sparse_plan`).
pub(crate) struct SparsePlan {
    /// Total estimated assembly work (`cost` summed).
    pub(crate) work: f64,
    /// Contributions to rows above the source column (applied after the
    /// column-parallel pass).
    pub(crate) deferred: usize,
    m: usize,
    /// Per `DiagPart` coordinate: left out (split off as a dense column).
    diag_skip: Vec<bool>,
    /// Per Schur column `j`: `(block, general row p)` of the remaining blocks
    /// whose row `p` is equality row `j` ...
    gptr: Vec<usize>,
    gent: Vec<(u32, u32)>,
    /// ... and `(block, singleton q)` likewise.
    sptr: Vec<usize>,
    sent: Vec<(u32, u32)>,
    /// Estimated work per column, for load balance.
    cost: Vec<f64>,
    /// Use the dense path's whole-row kernel choice (`HF_SPARSE_KERNEL=dense`)
    /// instead of the per-row cost model.
    dense_kernels: bool,
    /// Parts left to the Gram kernels (`schur::gram`), added after the column
    /// pass: Gram blocks, the small blocks, and the long orthant columns.
    /// `HF_SPARSE_GRAM=0` keeps them in the column pass.
    pub(crate) gram: bool,
    small_gram: bool,
    /// Value positions of the deferred entries, recorded at the first
    /// assembly with this plan (the entries come in the same order every
    /// refresh for the same column chunks). `HF_DEFER_CACHE=0` turns it off.
    deferred_cache: std::sync::Mutex<Option<DeferredCache>>,
}

/// See `SparsePlan::deferred_cache`.
struct DeferredCache {
    bounds: Vec<usize>,
    lens: Vec<usize>,
    /// Per chunk list: value position of each entry.
    pos: Vec<Vec<u32>>,
    /// Per destination chunk, per source list: entry indices in list order.
    by_dest: Vec<Vec<Vec<u32>>>,
}

fn defer_cache_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HF_DEFER_CACHE").as_deref() != Ok("0"))
}

pub struct SparseSchur {
    /// Seconds per phase of the last sparse assembly, summed over workers:
    /// scalar, small, singleton, general rows, gather, deferred (serial),
    /// Gram parts (`add_gram_sparse`, wall time).
    pub(crate) last_phase: std::sync::Mutex<[f64; 8]>,
    m: usize,
    blocks: Vec<Block>,
    diag: DiagPart,
    small: SmallPart,
    /// Blocks assembled by the whole-block Gram kernel on dense storage.
    gram: Vec<Option<gram::GramBlock>>,
    /// Set by `release_fast_block_entries`: the entry lists of the blocks
    /// that `diag` and `small` assemble are gone.
    released: bool,
}

/// The 1x1 blocks (scalar or orthant coordinates). Their lower Schur
/// contribution is A' D A with D diagonal. A large run of consecutive 1x1
/// blocks is assembled one Schur column at a time, so writes stay inside that
/// column and columns run in parallel; a small run keeps the per-block pair loop.
///
/// Each run is assembled at the position of its first block, and each entry
/// receives the same products, `(a_i a_j) w w`, in the same block order as the
/// per-block pair loop. The lower triangle is therefore bitwise identical to
/// that loop for every thread count.
#[derive(Default)]
struct DiagPart {
    /// Whether block `b` is assembled here.
    fast: Vec<bool>,
    /// Block index of each local coordinate `k`, in increasing order.
    block_of: Vec<usize>,
    /// CSC over local coordinates: sorted equality rows and coefficients.
    kptr: Vec<usize>,
    krow: Vec<usize>,
    kval: Vec<f64>,
    /// Per equality row `j`: `(k, a_jk, position of j in coordinate k's list)`,
    /// in increasing `k`.
    jptr: Vec<usize>,
    jent: Vec<(usize, f64, usize)>,
    /// Maximal ranges of local coordinates whose blocks are consecutive.
    runs: Vec<std::ops::Range<usize>>,
    /// Per run: its longest columns, assembled as one dense Gram product.
    dense: Vec<Option<gram::DenseCols>>,
    /// Whether local coordinate `k` is in a `dense` set.
    dense_k: Vec<bool>,
    /// Proportional columns (same rows, `a_k = rho_k a_r`, e.g. the x+ / x-
    /// halves of a free variable) of one run add `(sum_k rho_k^2 h_k) a_r a_r'`
    /// to the Schur matrix: `rep[k]` is the first coordinate `r` of `k`'s
    /// group, `rho2[k]` is `rho_k^2`. Members (`rep[k] != k`) are left out of
    /// `jent` and of the dense Gram columns. `HF_ORTH_MERGE=0` disables.
    rep: Vec<usize>,
    rho2: Vec<f64>,
    /// Groups with more than one coordinate: `groups[g]` lists them, `rep` first.
    groups: Vec<Vec<usize>>,
    /// Group index of each representative of a merged group.
    group_of: std::collections::HashMap<usize, usize>,
}

impl DiagPart {
    /// Below this many lower-triangle products a run uses the pair loop.
    const COLUMN_MIN_WORK: usize = 1 << 16;

    fn new(m: usize, blocks: &[Block]) -> Self {
        let mut d = DiagPart {
            fast: vec![false; blocks.len()],
            kptr: vec![0],
            ..Default::default()
        };
        let mut per_row: Vec<Vec<(usize, f64, usize)>> = vec![Vec::new(); m];
        for (b, block) in blocks.iter().enumerate() {
            if block.side != 1
                || !block.singletons.is_empty()
                || block.rows.iter().any(|(_, e)| e.len() != 1)
            {
                continue;
            }
            d.fast[b] = true;
            let k = d.block_of.len();
            if k == 0 || d.block_of[k - 1] + 1 != b {
                d.runs.push(k..k);
            }
            d.runs.last_mut().unwrap().end = k + 1;
            d.block_of.push(b);
            for (pos, (j, e)) in block.rows.iter().enumerate() {
                per_row[*j].push((k, e[0].value, pos));
                d.krow.push(*j);
                d.kval.push(e[0].value);
            }
            d.kptr.push(d.krow.len());
        }
        if d.block_of.is_empty() {
            return DiagPart::default();
        }
        d.merge_proportional();
        d.jptr.push(0);
        for r in per_row {
            d.jent
                .extend(r.into_iter().filter(|&(k, _, _)| d.rep[k] == k));
            d.jptr.push(d.jent.len());
        }
        d.dense_k = vec![false; d.block_of.len()];
        d.dense = d
            .runs
            .iter()
            .map(|run| gram::DenseCols::choose(m, run.clone(), &d.kptr, &d.krow, &d.kval, &d.rep))
            .collect();
        for cols in d.dense.iter().flatten() {
            for &k in &cols.ks {
                d.dense_k[k] = true;
            }
        }
        d
    }

    fn is_fast(&self, block: usize) -> bool {
        self.fast.get(block).copied().unwrap_or(false)
    }

    /// Finds the groups of proportional coordinates within each run (see `rep`).
    fn merge_proportional(&mut self) {
        let n = self.block_of.len();
        self.rep = (0..n).collect();
        self.rho2 = vec![1.0; n];
        if std::env::var("HF_ORTH_MERGE").as_deref() == Ok("0") {
            return;
        }
        for run in self.runs.clone() {
            let mut first: std::collections::HashMap<(&[usize], Vec<u64>), usize> =
                std::collections::HashMap::new();
            for k in run {
                let (rows, vals) = (
                    &self.krow[self.kptr[k]..self.kptr[k + 1]],
                    &self.kval[self.kptr[k]..self.kptr[k + 1]],
                );
                if vals.is_empty() || vals[0] == 0.0 || !vals[0].is_finite() {
                    continue;
                }
                let key: Vec<u64> = vals.iter().map(|&v| (v / vals[0]).to_bits()).collect();
                match first.entry((rows, key)) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(k);
                    }
                    std::collections::hash_map::Entry::Occupied(e) => {
                        let r = *e.get();
                        let rv = &self.kval[self.kptr[r]..self.kptr[r + 1]];
                        let rho = vals[0] / rv[0];
                        // Exactly proportional only (e.g. rho = -1).
                        if vals.iter().zip(rv).all(|(&v, &w)| v == rho * w) {
                            self.rep[k] = r;
                            self.rho2[k] = rho * rho;
                        }
                    }
                }
            }
        }
        for k in 0..n {
            let r = self.rep[k];
            if r != k {
                let g = match self.group_of.get(&r) {
                    Some(&g) => g,
                    None => {
                        self.groups.push(vec![r]);
                        self.group_of.insert(r, self.groups.len() - 1);
                        self.groups.len() - 1
                    }
                };
                self.groups[g].push(k);
            }
        }
        if std::env::var_os("HF_PROF").is_some() {
            let merged: usize = self.groups.iter().map(|g| g.len() - 1).sum();
            eprintln!(
                "HF_ORTH_MERGE {} groups absorb {merged} of {n} scalar coordinates",
                self.groups.len()
            );
        }
    }

    /// Diagonal scalings of the representatives: `h[k] = sum rho^2 w^2` over
    /// `k`'s group and `g[k] = sqrt(h[k])` (`w` itself, bitwise, when `k`
    /// is alone); members get 0.
    fn scalings(&self, blocks: &[&Matrix]) -> (Vec<f64>, Vec<f64>) {
        let n = self.block_of.len();
        let mut g: Vec<f64> = self.block_of.iter().map(|&b| blocks[b][(0, 0)]).collect();
        let mut h: Vec<f64> = g.iter().map(|&w| w * w).collect();
        for members in &self.groups {
            let r = members[0];
            let mut sum = h[r];
            for &k in &members[1..] {
                sum += self.rho2[k] * h[k];
                h[k] = 0.0;
                g[k] = 0.0;
            }
            h[r] = sum;
            g[r] = sum.sqrt();
        }
        debug_assert_eq!((h.len(), g.len()), (n, n));
        (h, g)
    }

    /// Effective scaling `g` of representative block `b` (see `scalings`).
    fn scalar_g(&self, b: usize, scale: impl Fn(usize) -> f64) -> f64 {
        let w = scale(b);
        let Ok(k) = self.block_of.binary_search(&b) else {
            return w;
        };
        let Some(&gi) = self.group_of.get(&k) else {
            return w;
        };
        let members = &self.groups[gi];
        let mut sum = w * w;
        for &q in &members[1..] {
            let wq = scale(self.block_of[q]);
            sum += self.rho2[q] * (wq * wq);
        }
        sum.sqrt()
    }

    /// The run whose first block is `block`, if any.
    fn run_starting_at(&self, block: usize) -> Option<std::ops::Range<usize>> {
        self.runs
            .binary_search_by_key(&block, |run| self.block_of[run.start])
            .ok()
            .map(|i| self.runs[i].clone())
    }

    /// Run entries of Schur column `j`: `(k, a_jk, position)` with `k` in `run`.
    fn column_entries(
        &self,
        run: &std::ops::Range<usize>,
        j: usize,
    ) -> impl Iterator<Item = &(usize, f64, usize)> {
        let entries = &self.jent[self.jptr[j]..self.jptr[j + 1]];
        let first = entries.partition_point(|e| e.0 < run.start);
        entries[first..].iter().take_while(|e| e.0 < run.end)
    }

    fn fill_columns(
        &self,
        run: &std::ops::Range<usize>,
        w: &[f64],
        j0: usize,
        mut cols: MatMut<'_, f64>,
    ) {
        for c in 0..cols.ncols() {
            let j = j0 + c;
            let col = cols
                .as_mut()
                .col_mut(c)
                .try_as_col_major_mut()
                .unwrap()
                .as_slice_mut();
            for &(k, a, pos) in self.column_entries(run, j) {
                if self.dense_k[k] {
                    continue;
                }
                let wk = w[k - run.start];
                for t in self.kptr[k] + pos..self.kptr[k + 1] {
                    // Same operands and order as the pair loop's (true, true) case.
                    col[self.krow[t]] += self.kval[t] * a * wk * wk;
                }
            }
        }
    }

    /// Adds the lower triangle of one run's A' D A into `out`, with D_k = w_k^2.
    fn assemble_run(
        &self,
        run: std::ops::Range<usize>,
        blocks: &[&Matrix],
        out: &mut Matrix,
        workers: usize,
    ) {
        let w: Vec<f64> = self.scalings(blocks).1[run.clone()].to_vec();
        let work: usize = run
            .clone()
            .map(|k| {
                let n = self.kptr[k + 1] - self.kptr[k];
                n * (n + 1) / 2
            })
            .sum();
        if work < Self::COLUMN_MIN_WORK {
            for k in run.clone().filter(|&k| self.rep[k] == k) {
                let wk = w[k - run.start];
                for p in self.kptr[k]..self.kptr[k + 1] {
                    let (i, a) = (self.krow[p], self.kval[p]);
                    for q in self.kptr[k]..=p {
                        out[(i, self.krow[q])] += a * self.kval[q] * wk * wk;
                    }
                }
            }
            return;
        }
        if let Some(cols) = self
            .runs
            .iter()
            .position(|r| *r == run)
            .and_then(|i| self.dense[i].as_ref())
        {
            cols.assemble(&w, run.start, &[], &mut gram::Target::Dense(out), workers)
                .expect("a dense target has no pattern to miss");
        }
        if workers <= 1 {
            self.fill_columns(&run, &w, 0, out.as_mut());
            return;
        }
        // Several chunks of roughly equal cost per worker, handed out dynamically.
        let m = out.nrows();
        let cost: Vec<usize> = (0..m)
            .map(|j| {
                self.column_entries(&run, j)
                    .filter(|&&(k, _, _)| !self.dense_k[k])
                    .map(|&(k, _, pos)| self.kptr[k + 1] - self.kptr[k] - pos)
                    .sum()
            })
            .collect();
        let nchunk = workers * 4;
        // Without the dense columns, which `cost` leaves out.
        let work: usize = cost.iter().sum();
        let mut bounds = vec![0usize];
        let mut acc = 0usize;
        for (j, &c) in cost.iter().enumerate() {
            acc += c;
            if bounds.len() < nchunk && acc * nchunk >= work * bounds.len() {
                bounds.push(j + 1);
            }
        }
        if bounds.last() != Some(&m) {
            bounds.push(m);
        }
        let mut chunks = Vec::with_capacity(bounds.len() - 1);
        let mut rem = out.as_mut();
        for edge in bounds.windows(2) {
            let (left, right) = rem.split_at_col_mut(edge[1] - edge[0]);
            chunks.push(std::sync::Mutex::new(Some((edge[0], left))));
            rem = right;
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..workers.min(chunks.len()) {
                scope.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(chunk) = chunks.get(i) else { break };
                        let (j0, cols) = chunk.lock().unwrap().take().unwrap();
                        self.fill_columns(&run, &w, j0, cols);
                    }
                });
            }
        });
    }
}
/// Blocks up to this side are assembled column by column (`SmallPart`).
const SMALL_SIDE: usize = 8;

/// Blocks of side <= `SMALL_SIDE` that `DiagPart` does not take (small PSD blocks,
/// e.g. J=3 cap blocks, and any 1x1 blocks outside a `DiagPart` run).
/// Row `i` of block `b` is its svec coefficient vector `f_i` (length
/// t = s(s+1)/2), and the block's Schur contribution is `F K F'` with
/// `K[(p,q),(r,u)] = tr(E_pq W E_ru W)`. Column `j` of the lower triangle gets
/// `f_i . (K f_j)` for the rows `i >= j` of every block that contains `j`, so
/// all writes for one column stay inside that column: cache friendly, and
/// parallel over columns without synchronisation.
#[derive(Default)]
struct SmallPart {
    /// whether block b is handled here
    fast: Vec<bool>,
    /// per local block k: global block index, side, svec length t
    block_of: Vec<usize>,
    side: Vec<usize>,
    /// rows of local block k (sorted) live in rptr[k]..rptr[k+1] of `rows`;
    /// their coefficient vectors at `fptr[k] + q * t` in `f`
    rptr: Vec<usize>,
    rows: Vec<usize>,
    fptr: Vec<usize>,
    f: Vec<f64>,
    /// per equality row j: (k, position of j in block k's row list)
    jptr: Vec<usize>,
    jent: Vec<(usize, usize)>,
    /// The same blocks for the Gram kernel (`HF_SMALL_KERNEL=k` keeps the K path).
    gram: gram::SmallGram,
}

#[inline]
fn svec_index(p: usize, q: usize) -> usize {
    let (p, q) = (p.min(q), p.max(q));
    q * (q + 1) / 2 + p
}

impl SmallPart {
    fn new(m: usize, blocks: &[Block], skip: &[bool]) -> Self {
        let mut d = SmallPart {
            fast: vec![false; blocks.len()],
            rptr: vec![0],
            fptr: vec![0],
            ..Default::default()
        };
        let mut per_row: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m];
        for (b, block) in blocks.iter().enumerate() {
            if block.side < 2 || block.side > SMALL_SIDE || skip.get(b).copied().unwrap_or(false) {
                continue;
            }
            let side = block.side;
            let t = side * (side + 1) / 2;
            let mut rows: Vec<(usize, Vec<&Entry>)> = block
                .rows
                .iter()
                .map(|(j, e)| (*j, e.iter().collect()))
                .chain(block.singletons.iter().map(|(j, e)| (*j, vec![e])))
                .collect();
            rows.sort_unstable_by_key(|(j, _)| *j);
            d.fast[b] = true;
            let k = d.block_of.len();
            d.block_of.push(b);
            d.side.push(side);
            for (pos, (j, entries)) in rows.iter().enumerate() {
                per_row[*j].push((k, pos));
                d.rows.push(*j);
                let base = d.f.len();
                d.f.resize(base + t, 0.0);
                for e in entries {
                    d.f[base + svec_index(e.row, e.col)] += e.value;
                }
            }
            d.rptr.push(d.rows.len());
            d.fptr.push(d.f.len());
        }
        d.jptr.push(0);
        for r in per_row {
            d.jent.extend(r);
            d.jptr.push(d.jent.len());
        }
        if std::env::var("HF_SMALL_KERNEL").as_deref() != Ok("k") {
            d.gram = gram::SmallGram::new(
                m,
                d.block_of
                    .iter()
                    .map(|&b| gram::GramBlock::new(&blocks[b]))
                    .collect(),
            );
        }
        d
    }

    fn is_empty(&self) -> bool {
        self.block_of.is_empty()
    }

    /// Gram kernel for all small blocks; falls back to the `K` kernel when it
    /// is disabled or a scaling block has no Cholesky factor.
    fn assemble_lower_any(&self, blocks: &[&Matrix], out: &mut Matrix, workers: usize) {
        if !self.gram.is_empty() {
            let ws: Vec<&Matrix> = self.block_of.iter().map(|&b| blocks[b]).collect();
            if self
                .gram
                .assemble_lower(&ws, &mut gram::Target::Dense(out), workers)
                .expect("a dense target has no pattern to miss")
            {
                return;
            }
        }
        self.assemble_lower(blocks, out, workers);
    }

    /// `K` of every local block from its scaling `W`, row-major t x t.
    fn kernels(&self, blocks: &[&Matrix]) -> (Vec<usize>, Vec<f64>) {
        let mut kptr = vec![0usize];
        let mut kk = Vec::new();
        for (k, &b) in self.block_of.iter().enumerate() {
            let w = blocks[b];
            let side = self.side[k];
            // unit symmetric basis E_pq as lists of (a, b) with E = sum e_a e_b'
            let mut basis: Vec<Vec<(usize, usize)>> = Vec::new();
            for q in 0..side {
                for p in 0..=q {
                    basis.push(if p == q {
                        vec![(p, p)]
                    } else {
                        vec![(p, q), (q, p)]
                    });
                }
            }
            for x in &basis {
                for y in &basis {
                    // tr(e_a e_b' W e_c e_d' W) = W[b,c] W[d,a]
                    let mut v = 0.0;
                    for &(a1, b1) in x {
                        for &(c1, d1) in y {
                            v += w[(b1, c1)] * w[(d1, a1)];
                        }
                    }
                    kk.push(v);
                }
            }
            kptr.push(kk.len());
        }
        (kptr, kk)
    }

    /// Adds the small blocks' contribution to rows `>= j` of Schur column `j`.
    #[inline]
    fn fill_column(&self, j: usize, kptr: &[usize], kk: &[f64], col: &mut [f64], g: &mut [f64]) {
        if self.jptr.is_empty() {
            return;
        }
        for &(k, pos) in &self.jent[self.jptr[j]..self.jptr[j + 1]] {
            let t = self.side[k] * (self.side[k] + 1) / 2;
            let kmat = &kk[kptr[k]..kptr[k + 1]];
            let fk = &self.f[self.fptr[k]..self.fptr[k + 1]];
            let fj = &fk[pos * t..(pos + 1) * t];
            for (r, gr) in g[..t].iter_mut().enumerate() {
                *gr = crate::linalg::dot(&kmat[r * t..(r + 1) * t], fj);
            }
            let rows = &self.rows[self.rptr[k]..self.rptr[k + 1]];
            for q in pos..rows.len() {
                col[rows[q]] += crate::linalg::dot(&fk[q * t..(q + 1) * t], &g[..t]);
            }
        }
    }

    /// Estimated cost of `fill_column(j)`.
    fn column_cost(&self, j: usize) -> f64 {
        if self.jptr.is_empty() {
            return 0.0;
        }
        self.jent[self.jptr[j]..self.jptr[j + 1]]
            .iter()
            .map(|&(k, pos)| {
                let t = self.side[k] * (self.side[k] + 1) / 2;
                ((self.rptr[k + 1] - self.rptr[k] - pos) * t + t * t) as f64
            })
            .sum()
    }

    /// Adds the small blocks' contribution to the lower triangle of `out`.
    fn assemble_lower(&self, blocks: &[&Matrix], out: &mut Matrix, workers: usize) {
        let m = out.nrows();
        let (kptr, kk) = self.kernels(blocks);
        let cost: Vec<usize> = (0..m)
            .map(|j| {
                self.jent[self.jptr[j]..self.jptr[j + 1]]
                    .iter()
                    .map(|&(k, pos)| {
                        let t = self.side[k] * (self.side[k] + 1) / 2;
                        (self.rptr[k + 1] - self.rptr[k] - pos) * t + t * t
                    })
                    .sum::<usize>()
            })
            .collect();
        let total: usize = cost.iter().sum();
        let fill = |j0: usize, cols: MatMut<'_, f64>| {
            let mut cols = cols;
            let mut g = [0.0f64; SMALL_SIDE * (SMALL_SIDE + 1) / 2];
            for c in 0..cols.ncols() {
                let j = j0 + c;
                let col = cols
                    .as_mut()
                    .col_mut(c)
                    .try_as_col_major_mut()
                    .unwrap()
                    .as_slice_mut();
                self.fill_column(j, &kptr, &kk, col, &mut g);
            }
        };
        if workers <= 1 || total < 1 << 16 {
            fill(0, out.as_mut());
            return;
        }
        let nchunk = workers * 4;
        let mut bounds = vec![0usize];
        let mut acc = 0usize;
        #[allow(clippy::needless_range_loop)] // the index is also used as a value
        for j in 0..m {
            acc += cost[j];
            if acc * nchunk >= total * bounds.len() && bounds.len() < nchunk {
                bounds.push(j + 1);
            }
        }
        if *bounds.last().unwrap() != m {
            bounds.push(m);
        }
        let mut chunks: Vec<(usize, MatMut<'_, f64>)> = Vec::new();
        let mut rem = out.as_mut();
        for w in bounds.windows(2) {
            let (left, right) = rem.split_at_col_mut(w[1] - w[0]);
            chunks.push((w[0], left));
            rem = right;
        }
        let next = std::sync::atomic::AtomicUsize::new(0);
        type Slot<'a> = std::sync::Mutex<Option<(usize, MatMut<'a, f64>)>>;
        let chunks: Vec<Slot<'_>> = chunks
            .into_iter()
            .map(|c| std::sync::Mutex::new(Some(c)))
            .collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= chunks.len() {
                            break;
                        }
                        let (j0, cols) = chunks[i].lock().unwrap().take().unwrap();
                        fill(j0, cols);
                    }
                });
            }
        });
    }
}
/// Groups one block's `(equality row, entry)` list by row and builds its
/// kernels; `rows` is in input order.
fn build_block(mut rows: Vec<(usize, Entry)>, side: usize) -> Block {
    rows.sort_by_key(|&(row, _)| row);
    let mut grouped: Vec<(usize, Vec<Entry>)> = Vec::new();
    for (row, entry) in rows {
        match grouped.last_mut() {
            Some((r, entries)) if *r == row => entries.push(entry),
            _ => grouped.push((row, vec![entry])),
        }
    }
    let rows = grouped;
    let mut general = Vec::new();
    let mut singletons = Vec::new();
    let mut bucket_map: Vec<(Vec<usize>, Vec<usize>, Vec<f64>)> = (0..side)
        .map(|_| (Vec::new(), Vec::new(), Vec::new()))
        .collect();
    for (index, entries) in rows {
        if entries.len() == 1 && entries[0].row != entries[0].col {
            let e = entries[0].clone();
            let b = &mut bucket_map[e.col];
            b.0.push(index);
            b.1.push(e.row);
            b.2.push(e.value);
            singletons.push((index, e));
        } else {
            general.push((index, entries));
        }
    }
    let sing_buckets = bucket_map
        .into_iter()
        .enumerate()
        .filter(|(_, (rs, _, _))| !rs.is_empty())
        .map(|(col, (rows, r, val))| ColBucket { col, rows, r, val })
        .collect();
    let mut seen = vec![false; side];
    let touched: Vec<Vec<usize>> = general
        .iter()
        .map(|(_, entries)| {
            // First-appearance order, as the serial dense GEMM
            // builds it, so threaded assembly is bitwise equal.
            let mut indices: Vec<usize> = Vec::new();
            for index in entries.iter().flat_map(|e| [e.row, e.col]) {
                if !seen[index] {
                    seen[index] = true;
                    indices.push(index);
                }
            }
            for &index in &indices {
                seen[index] = false;
            }
            indices
        })
        .collect();
    let mut targets = singletons.len() + general.iter().map(|(_, e)| e.len()).sum::<usize>();
    let kernels = general
        .iter()
        .zip(&touched)
        .map(|((_, entries), touched)| {
            let kernel = RowKernel::choose(side, entries.len(), touched.len(), targets);
            targets -= entries.len();
            kernel
        })
        .collect();
    let dense_kernel = if !general.is_empty()
        && side >= SMALL_BLOCK_SIDE
        && singletons.len() + general.len() >= DENSE_GEMM_MIN_ROWS
    {
        RowKernel::Gemm
    } else {
        RowKernel::Pairs
    };
    let mut tptr = Vec::with_capacity(general.len() + 1);
    let mut tidx = Vec::new();
    let mut tval = Vec::new();
    tptr.push(0);
    for (_, entries) in &general {
        for a in entries {
            tidx.push((a.row + a.col * side) as u32);
            tval.push(if a.row == a.col {
                a.value
            } else {
                2.0 * a.value
            });
        }
        tptr.push(tidx.len());
    }
    let sidx = singletons
        .iter()
        .map(|(_, a)| (a.row + a.col * side) as u32)
        .collect();
    let sval = singletons.iter().map(|(_, a)| 2.0 * a.value).collect();
    Block {
        side,
        dense_kernel,
        rows: general,
        singletons,
        sing_buckets,
        touched,
        kernels,
        tptr,
        tidx,
        tval,
        sidx,
        sval,
    }
}

/// `build_block` over all blocks, split into contiguous runs of about equal
/// entry counts across `threads`; the result does not depend on `threads`.
fn build_blocks(rows: Vec<Vec<(usize, Entry)>>, sides: &[usize], threads: usize) -> Vec<Block> {
    let total: usize = rows.iter().map(Vec::len).sum();
    let workers = threads.max(1).min(rows.len().max(1));
    if workers == 1 || total < 1 << 16 {
        return rows
            .into_iter()
            .zip(sides)
            .map(|(rows, &side)| build_block(rows, side))
            .collect();
    }
    let nchunk = 4 * workers;
    type Run = Vec<(Vec<(usize, Entry)>, usize)>;
    let mut runs: Vec<Run> = vec![Vec::new()];
    let mut acc = 0usize;
    for (list, &side) in rows.into_iter().zip(sides) {
        acc += list.len();
        runs.last_mut().unwrap().push((list, side));
        if runs.len() < nchunk && acc * nchunk >= total * runs.len() {
            runs.push(Vec::new());
        }
    }
    let slots: Vec<_> = runs
        .into_iter()
        .map(|run| std::sync::Mutex::new((Some(run), Vec::new())))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(slot) = slots.get(i) else { break };
                    let run = slot.lock().unwrap().0.take().unwrap();
                    let built: Vec<Block> = run
                        .into_iter()
                        .map(|(list, side)| build_block(list, side))
                        .collect();
                    slot.lock().unwrap().1 = built;
                }
            });
        }
    });
    slots
        .into_iter()
        .flat_map(|slot| slot.into_inner().unwrap().1)
        .collect()
}

/// Adds the deferred lower-triangle entries `(i, j, value)` (column `i`, row
/// `j > i`) from each column chunk's list. Every value receives its additions
/// in list order, chunk by chunk, so the sums are the same on any number of
/// threads: with several workers, each list is first split by destination
/// chunk (keeping its order), then each destination chunk applies its parts
/// in chunk order.
fn add_deferred(
    lists: Vec<Vec<(usize, usize, f64)>>,
    bounds: &[usize],
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &mut [f64],
    workers: usize,
) -> Result<()> {
    let outside = || Error::new("sparse Schur entry outside symbolic pattern");
    let nch = bounds.len() - 1;
    let total: usize = lists.iter().map(Vec::len).sum();
    if workers <= 1 || nch <= 1 || total < DEFERRED_PAR_MIN {
        for list in lists {
            for (i, j, value) in list {
                let rows = &row_idx[col_ptr[i]..col_ptr[i + 1]];
                let pos = rows.binary_search(&j).map_err(|_| outside())?;
                values[col_ptr[i] + pos] += value;
            }
        }
        return Ok(());
    }
    let mut chunk_of = vec![0u32; *bounds.last().unwrap()];
    for (d, edge) in bounds.windows(2).enumerate() {
        chunk_of[edge[0]..edge[1]].fill(d as u32);
    }
    let run = |tasks: usize, f: &(dyn Fn(usize) + Sync)| {
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..workers.min(tasks) {
                scope.spawn(|| {
                    loop {
                        let t = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if t >= tasks {
                            break;
                        }
                        f(t);
                    }
                });
            }
        });
    };
    type Parts = Vec<Vec<(usize, usize, f64)>>;
    let split: Vec<std::sync::Mutex<Parts>> = (0..nch)
        .map(|_| std::sync::Mutex::new(Vec::new()))
        .collect();
    run(nch, &|c| {
        let mut parts: Parts = vec![Vec::new(); nch];
        for &(i, j, value) in &lists[c] {
            parts[chunk_of[i] as usize].push((i, j, value));
        }
        *split[c].lock().unwrap() = parts;
    });
    let split: Vec<Parts> = split.into_iter().map(|p| p.into_inner().unwrap()).collect();
    let mut dest = Vec::with_capacity(nch);
    let mut rest: &mut [f64] = values;
    for edge in bounds.windows(2) {
        let len = col_ptr[edge[1]] - col_ptr[edge[0]];
        let (left, right) = std::mem::take(&mut rest).split_at_mut(len);
        dest.push(std::sync::Mutex::new(left));
        rest = right;
    }
    let bad = std::sync::atomic::AtomicBool::new(false);
    run(nch, &|d| {
        let mut vals = dest[d].lock().unwrap();
        let base = col_ptr[bounds[d]];
        for parts in &split {
            for &(i, j, value) in &parts[d] {
                let rows = &row_idx[col_ptr[i]..col_ptr[i + 1]];
                match rows.binary_search(&j) {
                    Ok(pos) => vals[col_ptr[i] - base + pos] += value,
                    Err(_) => bad.store(true, std::sync::atomic::Ordering::Relaxed),
                }
            }
        }
    });
    if bad.into_inner() {
        return Err(outside());
    }
    Ok(())
}

/// `add_deferred` with the value positions cached in the plan: the same
/// additions in the same order (bitwise the same result), without the binary
/// search of every entry's row.
fn add_deferred_cached(
    cache: &std::sync::Mutex<Option<DeferredCache>>,
    lists: Vec<Vec<(usize, usize, f64)>>,
    bounds: &[usize],
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &mut [f64],
    workers: usize,
) -> Result<()> {
    let outside = || Error::new("sparse Schur entry outside symbolic pattern");
    let nch = bounds.len() - 1;
    let lens: Vec<usize> = lists.iter().map(Vec::len).collect();
    let mut guard = cache.lock().unwrap();
    let valid = guard
        .as_ref()
        .is_some_and(|c| c.bounds == bounds && c.lens == lens);
    if !valid {
        let mut chunk_of = vec![0u32; *bounds.last().unwrap()];
        for (d, edge) in bounds.windows(2).enumerate() {
            chunk_of[edge[0]..edge[1]].fill(d as u32);
        }
        let mut pos = Vec::with_capacity(lists.len());
        let mut by_dest = vec![vec![Vec::new(); lists.len()]; nch];
        for (c, list) in lists.iter().enumerate() {
            let mut p = Vec::with_capacity(list.len());
            for (k, &(i, j, _)) in list.iter().enumerate() {
                let rows = &row_idx[col_ptr[i]..col_ptr[i + 1]];
                let at = rows.binary_search(&j).map_err(|_| outside())?;
                p.push((col_ptr[i] + at) as u32);
                by_dest[chunk_of[i] as usize][c].push(k as u32);
            }
            pos.push(p);
        }
        *guard = Some(DeferredCache {
            bounds: bounds.to_vec(),
            lens,
            pos,
            by_dest,
        });
    }
    let cache = guard.as_ref().unwrap();
    let total: usize = cache.lens.iter().sum();
    if workers <= 1 || nch <= 1 || total < DEFERRED_PAR_MIN {
        for (list, pos) in lists.iter().zip(&cache.pos) {
            for (&(_, _, value), &p) in list.iter().zip(pos) {
                values[p as usize] += value;
            }
        }
        return Ok(());
    }
    let mut dest = Vec::with_capacity(nch);
    let mut rest: &mut [f64] = values;
    for edge in bounds.windows(2) {
        let len = col_ptr[edge[1]] - col_ptr[edge[0]];
        let (left, right) = std::mem::take(&mut rest).split_at_mut(len);
        dest.push(std::sync::Mutex::new(left));
        rest = right;
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers.min(nch) {
            scope.spawn(|| {
                loop {
                    let d = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if d >= nch {
                        break;
                    }
                    let mut vals = dest[d].lock().unwrap();
                    let base = col_ptr[bounds[d]];
                    for (c, ks) in cache.by_dest[d].iter().enumerate() {
                        let (list, pos) = (&lists[c], &cache.pos[c]);
                        for &k in ks {
                            vals[pos[k as usize] as usize - base] += list[k as usize].2;
                        }
                    }
                }
            });
        }
    });
    Ok(())
}

/// Below this many deferred entries `add_deferred` stays serial.
const DEFERRED_PAR_MIN: usize = 1 << 15;

impl SparseSchur {
    pub fn new(form: &BlockPsdEquality) -> Result<Self> {
        Self::new_threaded(form, 1)
    }
    /// `new`, building the per-block kernels on `threads` threads (the result
    /// does not depend on `threads`).
    pub(crate) fn new_threaded(form: &BlockPsdEquality, threads: usize) -> Result<Self> {
        form.validate()?;
        let m = form.b.len();
        let mut locations = Vec::new();
        for (block, &n) in form.blocks.iter().enumerate() {
            for j in 0..n {
                for i in 0..=j {
                    locations.push((block, i, j));
                }
            }
        }
        // Coefficients of each block grouped by equality row (increasing),
        // each row keeping the input order.
        let mut rows: Vec<Vec<(usize, Entry)>> = vec![Vec::new(); form.blocks.len()];
        for ((&row, &col), &coef) in form
            .b_matrix
            .row
            .iter()
            .zip(&form.b_matrix.col)
            .zip(&form.b_matrix.value)
        {
            if coef == 0.0 {
                continue;
            }
            let (block, i, j) = locations[col];
            let v = coef
                / if i == j {
                    1.0
                } else {
                    std::f64::consts::SQRT_2
                };
            rows[block].push((
                row,
                Entry {
                    row: i,
                    col: j,
                    value: v,
                },
            ));
        }
        crate::prof::mark("asm_new:rows");
        let blocks = build_blocks(rows, &form.blocks, threads);
        let mut schur = Self {
            last_phase: std::sync::Mutex::new([0.0; 8]),
            m,
            blocks,
            diag: DiagPart::default(),
            small: SmallPart::default(),
            gram: Vec::new(),
            released: false,
        };
        crate::prof::mark("asm_new:blocks");
        schur.diag = DiagPart::new(m, &schur.blocks);
        crate::prof::mark("asm_new:diag");
        // HF_NO_SMALL=1 keeps the pair loop for side 2..8 blocks (bitwise equal to the serial path).
        if std::env::var_os("HF_NO_SMALL").is_none() {
            schur.small = SmallPart::new(m, &schur.blocks, &schur.diag.fast);
        }
        crate::prof::mark("asm_new:small");
        schur.gram = schur
            .blocks
            .iter()
            .enumerate()
            .map(|(b, block)| {
                let taken =
                    schur.diag.is_fast(b) || schur.small.fast.get(b).copied().unwrap_or(false);
                (!taken && block.side >= 2 && gram::GramBlock::candidate(block))
                    .then(|| gram::GramBlock::new(block))
            })
            .collect();
        crate::prof::mark("asm_new:gram");
        if crate::prof::on() {
            let gram = schur.gram.iter().flatten().filter(|g| g.wanted(1)).count();
            let gram16 = schur.gram.iter().flatten().filter(|g| g.wanted(16)).count();
            let psd = (0..schur.blocks.len())
                .filter(|&b| {
                    schur.blocks[b].side >= 2 && !schur.small.fast.get(b).copied().unwrap_or(false)
                })
                .count();
            eprintln!(
                "HF_PROF kernels gram={gram} (at 16 threads {gram16}) rows={} small={}",
                psd - gram,
                schur.small.block_of.len()
            );
        }
        Ok(schur)
    }
    /// Allocate and assemble the full symmetric Schur matrix under `max_bytes`.
    pub fn assemble_blocks(&self, scaling: &PsdBlockDiagonal, max_bytes: usize) -> Result<Matrix> {
        if scaling.blocks().len() != self.blocks.len() {
            return Err(Error::new("Schur scaling block count mismatch"));
        }
        let bytes = required_bytes(self.m)?;
        if bytes > max_bytes {
            return Err(Error::new(format!(
                "Schur matrix requires {bytes} bytes, exceeds cap {max_bytes}"
            )));
        }
        let mut out = Matrix::zeros(self.m, self.m);
        self.assemble_blocks_into(scaling, &mut out)?;
        Ok(out)
    }

    /// Assemble into an already allocated Schur matrix. Allocation caps belong
    /// to the caller, which can use `required_bytes` before creating `out`.
    pub fn assemble_blocks_into(&self, scaling: &PsdBlockDiagonal, out: &mut Matrix) -> Result<()> {
        self.assemble_matrix_refs_into::<false>(scaling.blocks().iter(), out)
    }

    /// Internal block-KKT storage: only the lower triangle is valid afterward.
    /// The untouched upper triangle must never be inspected before factoring.
    #[cfg(test)]
    pub(crate) fn assemble_blocks_lower_into(
        &self,
        scaling: &PsdBlockDiagonal,
        out: &mut Matrix,
    ) -> Result<()> {
        self.assemble_blocks_lower_parallel_into(scaling, out, 1)
    }

    /// Lower-triangle block assembly with optional thread-level parallelism across
    /// disjoint singleton columns and across general rows.
    pub(crate) fn assemble_blocks_lower_parallel_into(
        &self,
        scaling: &PsdBlockDiagonal,
        out: &mut Matrix,
        threads: usize,
    ) -> Result<()> {
        let refs: Vec<&Matrix> = scaling.blocks().iter().collect();
        self.assemble_lower_refs_parallel_into(&refs, out, threads)
    }

    fn assemble_lower_refs_parallel_into(
        &self,
        blocks: &[&Matrix],
        out: &mut Matrix,
        threads: usize,
    ) -> Result<()> {
        if blocks.len() != self.blocks.len() {
            return Err(Error::new("Schur scaling block count mismatch"));
        }
        if out.nrows() != self.m || out.ncols() != self.m {
            return Err(Error::new("Schur output dimension mismatch"));
        }
        for (block, &w) in self.blocks.iter().zip(blocks) {
            check_symmetric(w)?;
            if w.nrows() != block.side {
                return Err(Error::new("Schur scaling side mismatch"));
            }
        }
        let workers = threads.max(1);
        lower_columns_parallel(out, workers, |j, col| {
            col[j..].fill(0.0);
            true
        });
        if !self.small.is_empty() {
            let __t = std::time::Instant::now();
            self.small.assemble_lower_any(blocks, out, workers);
            crate::prof::add(crate::prof::ASM_SMALL, __t);
        }
        for (index, (block, &w)) in self.blocks.iter().zip(blocks).enumerate() {
            if self.small.fast.get(index).copied().unwrap_or(false) {
                continue;
            }
            if self.diag.is_fast(index) {
                if let Some(run) = self.diag.run_starting_at(index) {
                    let __t = std::time::Instant::now();
                    self.diag.assemble_run(run, blocks, out, workers);
                    crate::prof::add(crate::prof::ASM_DIAG, __t);
                }
                continue;
            }
            let __t = std::time::Instant::now();
            let __gp = crate::prof::Guard(crate::prof::ASM_PSD, __t);
            let __pb = PrintBlock(
                index,
                block.side,
                block.rows.len(),
                block.singletons.len(),
                __t,
            );
            if let Some(g) = self.gram.get(index).and_then(Option::as_ref)
                && g.wanted(workers)
                && g.assemble_lower(w, &mut gram::Target::Dense(out), workers)?
            {
                continue;
            }
            let n_sing = block.singletons.len();
            if workers > 1 && n_sing >= 128 {
                let mut rem = out.as_mut();
                let mut offset = 0usize;
                let mut cols: Vec<&mut [f64]> = Vec::with_capacity(n_sing);
                for (j, _) in &block.singletons {
                    let (_, right) = rem.split_at_col_mut(*j - offset);
                    let (col, rest) = right.split_at_col_mut(1);
                    cols.push(
                        col.col_mut(0)
                            .try_as_col_major_mut()
                            .unwrap()
                            .as_slice_mut(),
                    );
                    rem = rest;
                    offset = *j + 1;
                }
                let singletons = &block.singletons;
                let buckets = &block.sing_buckets;
                let chunk_size = n_sing.div_ceil(workers);
                std::thread::scope(|scope| {
                    let mut start_q = 0usize;
                    for col_chunk in cols.chunks_mut(chunk_size) {
                        let chunk_start = start_q;
                        start_q += col_chunk.len();
                        scope.spawn(move || {
                            if col_chunk.is_empty() {
                                return;
                            }
                            let first_j = singletons[chunk_start].0;
                            let mut cursors: Vec<usize> = buckets
                                .iter()
                                .map(|b| b.rows.partition_point(|&i| i < first_j))
                                .collect();
                            for (local, col_slice) in col_chunk.iter_mut().enumerate() {
                                let q = chunk_start + local;
                                let (j, b) = &singletons[q];
                                accumulate_singleton_col(
                                    *j,
                                    b,
                                    w,
                                    buckets,
                                    &mut cursors,
                                    col_slice,
                                );
                            }
                        });
                    }
                });
            } else if n_sing >= 32 {
                let buckets = &block.sing_buckets;
                let mut cursors = vec![0usize; buckets.len()];
                for (j, b) in &block.singletons {
                    let col_slice = out.col_as_slice_mut(*j);
                    accumulate_singleton_col(*j, b, w, buckets, &mut cursors, col_slice);
                }
            } else {
                for q in 0..n_sing {
                    let (j, b) = &block.singletons[q];
                    let col_slice = out.col_as_slice_mut(*j);
                    let w_br = w.col_as_slice(b.row);
                    let w_bc = w.col_as_slice(b.col);
                    for (i, a) in &block.singletons[q..] {
                        let coefficient = a.value * b.value;
                        col_slice[*i] += 2.0
                            * (coefficient * w_br[a.row] * w_bc[a.col]
                                + coefficient * w_bc[a.row] * w_br[a.col]);
                    }
                }
            }
            if workers > 1
                && block.rows.len() >= 2 * workers
                && (block.side >= SMALL_BLOCK_SIDE || general_pair_work(block) >= 1 << 16)
            {
                accumulate_general_rows_parallel(block, w, out, workers);
            } else if block.dense_kernel == RowKernel::Gemm {
                accumulate_general_via_gemm(block, w, out);
            } else {
                accumulate_general_pairs_dense(block, w, out);
            }
        }
        if !lower_columns_parallel(out, workers, |j, col| {
            col[j..].iter().all(|v| v.is_finite())
        }) {
            // Serial pass for the error of the first offending column.
            for j in 0..self.m {
                crate::finite(&out.col_as_slice(j)[j..], "Schur contraction")?;
            }
        }
        Ok(())
    }

    /// Row co-occurrence of the blocks not marked in `exclude` (indexed by
    /// block; an empty slice excludes none).
    #[cfg(test)]
    pub(crate) fn row_cooccurrence_excluding(
        &self,
        exclude: &[bool],
        abort_if_nnz_exceeds: Option<usize>,
    ) -> Option<Vec<Vec<usize>>> {
        let (col_ptr, row_idx) = self
            .block_row_sets()?
            .lower_pattern(exclude, abort_if_nnz_exceeds)?;
        Some(crate::schur_factor::csc_to_columns(&col_ptr, &row_idx))
    }

    /// Row sets of all blocks, for co-occurrence patterns with blocks left out
    /// (`None` for a single block or no equality rows).
    pub(crate) fn block_row_sets(&self) -> Option<crate::schur_factor::BlockRowSets> {
        if self.released || self.blocks.len() <= 1 || self.m == 0 {
            return None;
        }
        let mut builder = crate::schur_factor::BlockRowSetsBuilder::new(self.m);
        let mut rs: Vec<usize> = Vec::new();
        for b in &self.blocks {
            rs.clear();
            rs.extend(b.singletons.iter().map(|(r, _)| *r));
            rs.extend(b.rows.iter().map(|(r, _)| *r));
            rs.sort_unstable();
            rs.dedup();
            builder.push_block(&rs);
        }
        builder.finish()
    }

    /// Frees the entry lists of the blocks that `DiagPart` and `SmallPart`
    /// assemble from their own copies (on large models, mostly the scalar
    /// coordinates). Both block-KKT paths (`assemble_blocks_lower_parallel_into`,
    /// `assemble_sparse_parallel`) skip those lists; the full-matrix reference
    /// assembly, `sparse_plan` and the row-set builders refuse to run afterwards.
    pub(crate) fn release_fast_block_entries(&mut self) {
        for (b, block) in self.blocks.iter_mut().enumerate() {
            if self.diag.is_fast(b) || self.small.fast.get(b).copied().unwrap_or(false) {
                *block = Block {
                    side: block.side,
                    rows: Vec::new(),
                    singletons: Vec::new(),
                    sing_buckets: Vec::new(),
                    touched: Vec::new(),
                    kernels: Vec::new(),
                    tptr: Vec::new(),
                    tidx: Vec::new(),
                    tval: Vec::new(),
                    sidx: Vec::new(),
                    sval: Vec::new(),
                    dense_kernel: block.dense_kernel,
                };
            }
        }
        self.released = true;
    }

    fn check_not_released(&self) -> Result<()> {
        if self.released {
            return Err(Error::new(
                "Schur block entry lists were released after setup",
            ));
        }
        Ok(())
    }

    /// Number of cone blocks.
    pub(crate) fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Scalar (1x1) blocks assembled by `DiagPart`, as `(block, equality rows)`.
    /// These are the candidates for dense-column splitting.
    pub(crate) fn scalar_blocks(&self) -> Vec<(usize, usize)> {
        self.diag
            .block_of
            .iter()
            .enumerate()
            .filter(|&(k, _)| self.diag.rep[k] == k)
            .map(|(k, &b)| (b, self.diag.kptr[k + 1] - self.diag.kptr[k]))
            .collect()
    }

    /// Blocks of the scalar group that representative block `b` stands for
    /// (`b` first; just `b` when it was not merged).
    pub(crate) fn scalar_group_blocks(&self, b: usize) -> Vec<usize> {
        let Ok(k) = self.diag.block_of.binary_search(&b) else {
            return vec![b];
        };
        match self.diag.group_of.get(&k) {
            Some(&g) => self.diag.groups[g]
                .iter()
                .map(|&q| self.diag.block_of[q])
                .collect(),
            None => vec![b],
        }
    }

    /// Diagonal scaling of a split scalar column: `sqrt(sum rho^2 w^2)` over
    /// its merged group (`w` itself for an unmerged block).
    pub(crate) fn scalar_g(&self, b: usize, scale: impl Fn(usize) -> f64) -> f64 {
        self.diag.scalar_g(b, scale)
    }

    /// Sorted equality rows and coefficients of a scalar block's coordinate.
    pub(crate) fn scalar_block_column(&self, block: usize) -> Option<(Vec<usize>, Vec<f64>)> {
        let k = self.diag.block_of.binary_search(&block).ok()?;
        let range = self.diag.kptr[k]..self.diag.kptr[k + 1];
        Some((
            self.diag.krow[range.clone()].to_vec(),
            self.diag.kval[range].to_vec(),
        ))
    }

    /// Plan for `assemble_sparse_parallel`, leaving out the scalar blocks
    /// marked in `exclude` (indexed by block; empty excludes none).
    /// Whether block `b` is assembled by the Gram kernel (any storage).
    fn gram_takes(&self, b: usize) -> bool {
        !self.diag.is_fast(b)
            && !self.small.fast.get(b).copied().unwrap_or(false)
            && self
                .gram
                .get(b)
                .and_then(Option::as_ref)
                .is_some_and(|g| g.wanted(1))
    }

    /// Estimated one-core time (ns) of the parts the Gram kernels assemble on
    /// either storage: Gram blocks, small blocks, long orthant columns. The
    /// storage choice adds it to both estimates; `sparse_plan(..).work`
    /// counts only the rest.
    pub(crate) fn gram_ns(&self) -> f64 {
        let blocks: f64 = (0..self.blocks.len())
            .filter(|&b| self.gram_takes(b))
            .filter_map(|b| self.gram[b].as_ref())
            .map(|g| g.cost_gram)
            .sum();
        let small = self.small.gram.cost_ns();
        let orth: f64 = self.diag.dense.iter().flatten().map(|d| d.cost).sum();
        blocks + small + orth
    }

    pub(crate) fn sparse_plan(&self, exclude: &[bool]) -> Result<SparsePlan> {
        self.check_not_released()?;
        let gram = std::env::var("HF_SPARSE_GRAM").as_deref() != Ok("0");
        let small_gram = gram && !self.small.gram.is_empty();
        let left_out = |b: usize| {
            self.diag.is_fast(b)
                || self.small.fast.get(b).copied().unwrap_or(false)
                || (gram && self.gram_takes(b))
        };
        let nb = self.blocks.len();
        let excluded = |b: usize| exclude.get(b).copied().unwrap_or(false);
        if !exclude.is_empty() && exclude.len() != nb {
            return Err(Error::new("sparse Schur exclusion mask length mismatch"));
        }
        if (0..nb).any(|b| excluded(b) && !self.diag.is_fast(b)) {
            return Err(Error::new(
                "only scalar blocks can be split off the sparse Schur",
            ));
        }
        let m = self.m;
        let diag_skip: Vec<bool> = self.diag.block_of.iter().map(|&b| excluded(b)).collect();
        let mut per_row_g: Vec<Vec<(u32, u32)>> = vec![Vec::new(); m];
        let mut per_row_s: Vec<Vec<(u32, u32)>> = vec![Vec::new(); m];
        let mut cost = vec![0.0f64; m];
        for (b, block) in self.blocks.iter().enumerate() {
            if left_out(b) {
                continue;
            }
            let n_sing = block.singletons.len();
            for (q, (j, _)) in block.singletons.iter().enumerate() {
                per_row_s[*j].push((b as u32, q as u32));
                cost[*j] += 4.0 * (n_sing - q) as f64;
            }
            for (p, (j, entries)) in block.rows.iter().enumerate() {
                per_row_g[*j].push((b as u32, p as u32));
                let targets = n_sing + block.rows.len() - p;
                cost[*j] += block.kernels[p].cost(
                    block.side,
                    entries.len(),
                    block.touched[p].len(),
                    targets,
                );
            }
        }
        for (j, c) in cost.iter_mut().enumerate() {
            if !self.diag.jptr.is_empty() {
                for &(k, _, pos) in &self.diag.jent[self.diag.jptr[j]..self.diag.jptr[j + 1]] {
                    if !diag_skip[k] && !(gram && self.diag.dense_k[k]) {
                        *c += (self.diag.kptr[k + 1] - self.diag.kptr[k] - pos) as f64;
                    }
                }
            }
            if !small_gram {
                *c += self.small.column_cost(j);
            }
            *c += 1.0;
        }
        let flatten = |rows: Vec<Vec<(u32, u32)>>| {
            let mut ptr = Vec::with_capacity(m + 1);
            ptr.push(0);
            let mut ent = Vec::new();
            for r in rows {
                ent.extend(r);
                ptr.push(ent.len());
            }
            (ptr, ent)
        };
        let mut deferred = 0usize;
        for (b, block) in self.blocks.iter().enumerate() {
            if left_out(b) {
                continue;
            }
            for (j, _) in &block.rows {
                deferred += block.singletons.partition_point(|(i, _)| *i < *j);
            }
        }
        let (gptr, gent) = flatten(per_row_g);
        let (sptr, sent) = flatten(per_row_s);
        Ok(SparsePlan {
            deferred,
            work: cost.iter().sum(),
            m,
            dense_kernels: std::env::var("HF_SPARSE_KERNEL").as_deref() == Ok("dense"),
            gram,
            small_gram,
            diag_skip,
            gptr,
            gent,
            sptr,
            sent,
            cost,
            deferred_cache: std::sync::Mutex::new(None),
        })
    }

    /// Assembles the lower triangle of the Schur matrix without the excluded
    /// scalar blocks into CSC `values` over the pattern `(col_ptr, row_idx)`,
    /// which must contain every co-occurring row pair of the included blocks.
    ///
    /// Columns are filled in parallel: each worker accumulates whole columns
    /// in a private dense scratch column and gathers it into `values`. The few
    /// contributions of a general row to singleton rows above it are deferred
    /// and added afterwards in source-column order, so the result does not
    /// depend on the thread count.
    pub(crate) fn assemble_sparse_parallel(
        &self,
        plan: &SparsePlan,
        scaling: &PsdBlockDiagonal,
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &mut [f64],
        threads: usize,
    ) -> Result<()> {
        let blocks: Vec<&Matrix> = scaling.blocks().iter().collect();
        if blocks.len() != self.blocks.len() {
            return Err(Error::new("Schur scaling block count mismatch"));
        }
        let m = self.m;
        if plan.m != m || col_ptr.len() != m + 1 || values.len() != row_idx.len() {
            return Err(Error::new("sparse Schur plan dimension mismatch"));
        }
        for (block, &w) in self.blocks.iter().zip(&blocks) {
            check_symmetric(w)?;
            if w.nrows() != block.side {
                return Err(Error::new("Schur scaling side mismatch"));
            }
        }
        let hdiag: Vec<f64> = self.diag.scalings(&blocks).0;
        let (small_ptr, small_k) = if self.small.is_empty() || plan.small_gram {
            (Vec::new(), Vec::new())
        } else {
            self.small.kernels(&blocks)
        };
        let workers = threads.max(1);
        // Column chunks of roughly equal estimated cost, handed out dynamically.
        let total: f64 = plan.cost.iter().sum();
        let nchunk = if workers == 1 { 1 } else { workers * 8 };
        let mut bounds = vec![0usize];
        let mut acc = 0.0;
        for (j, &c) in plan.cost.iter().enumerate() {
            acc += c;
            if bounds.len() < nchunk && acc * nchunk as f64 >= total * bounds.len() as f64 {
                bounds.push(j + 1);
            }
        }
        if bounds.last() != Some(&m) {
            bounds.push(m);
        }
        let mut chunks = Vec::with_capacity(bounds.len() - 1);
        let mut rest: &mut [f64] = &mut *values;
        for edge in bounds.windows(2) {
            let len = col_ptr[edge[1]] - col_ptr[edge[0]];
            let (left, right) = std::mem::take(&mut rest).split_at_mut(len);
            chunks.push(std::sync::Mutex::new(Some((edge[0], edge[1], left))));
            rest = right;
        }
        let chunk_deferred: Vec<std::sync::Mutex<Vec<(usize, usize, f64)>>> = (0..chunks.len())
            .map(|_| std::sync::Mutex::new(Vec::new()))
            .collect();
        let phase = std::sync::Mutex::new([0.0f64; 6]);
        let blk_acc = std::sync::Mutex::new(Vec::<(f64, usize)>::new());
        let fill_chunk =
            |j0: usize,
             j1: usize,
             vals: &mut [f64],
             scratch: &mut [f64],
             work: &mut GeneralRowWork,
             g: &mut [f64],
             cursors: &mut Vec<usize>,
             deferred: &mut Vec<(usize, usize, f64)>,
             tt: &mut [f64; 6],
             bt: &mut [(f64, usize)],
             batches: &mut std::collections::HashMap<u32, GatherBatch>| {
                let base = col_ptr[j0];
                for j in j0..j1 {
                    let t0 = std::time::Instant::now();
                    if !self.diag.jptr.is_empty() {
                        let d = &self.diag;
                        for &(k, a, pos) in &d.jent[d.jptr[j]..d.jptr[j + 1]] {
                            if plan.diag_skip[k] || (plan.gram && d.dense_k[k]) {
                                continue;
                            }
                            let s = a * hdiag[k];
                            for t in d.kptr[k] + pos..d.kptr[k + 1] {
                                scratch[d.krow[t]] += d.kval[t] * s;
                            }
                        }
                    }
                    let t1 = std::time::Instant::now();
                    tt[0] += (t1 - t0).as_secs_f64();
                    if !self.small.is_empty() && !plan.small_gram {
                        self.small.fill_column(j, &small_ptr, &small_k, scratch, g);
                    }
                    let t2 = std::time::Instant::now();
                    tt[1] += (t2 - t1).as_secs_f64();
                    for &(b, q) in &plan.sent[plan.sptr[j]..plan.sptr[j + 1]] {
                        let block = &self.blocks[b as usize];
                        let w = blocks[b as usize];
                        let (_, bq) = &block.singletons[q as usize];
                        if block.singletons.len() >= 32 {
                            // Bucketed by coefficient column, as in the dense path:
                            // contiguous reads of W instead of four scattered ones.
                            cursors.clear();
                            cursors.extend(
                                block
                                    .sing_buckets
                                    .iter()
                                    .map(|bk| bk.rows.partition_point(|&i| i < j)),
                            );
                            accumulate_singleton_col(
                                j,
                                bq,
                                w,
                                &block.sing_buckets,
                                cursors,
                                scratch,
                            );
                            continue;
                        }
                        let w_br = w.col_as_slice(bq.row);
                        let w_bc = w.col_as_slice(bq.col);
                        let b_val = 2.0 * bq.value;
                        for (i, a) in &block.singletons[q as usize..] {
                            let coeff = a.value * b_val;
                            scratch[*i] +=
                                coeff * (w_br[a.row] * w_bc[a.col] + w_bc[a.row] * w_br[a.col]);
                        }
                    }
                    let t3 = std::time::Instant::now();
                    tt[2] += (t3 - t2).as_secs_f64();
                    for &(b, p) in &plan.gent[plan.gptr[j]..plan.gptr[j + 1]] {
                        let block = &self.blocks[b as usize];
                        let p = p as usize;
                        let kernel = if plan.dense_kernels {
                            block.dense_kernel
                        } else {
                            block.kernels[p]
                        };
                        let tb = blk_prof_on().then(std::time::Instant::now);
                        // Consecutive GEMM rows of the block whose columns lie in
                        // this chunk share one batched target gather.
                        let batched = kernel == RowKernel::Gemm && gather_batch_on() && {
                            let bb = batches.entry(b).or_default();
                            bb.holds(p) || {
                                let rows = &block.rows;
                                let mut count = 1;
                                while count < GATHER_BATCH
                                    && p + count < rows.len()
                                    && rows[p + count].0 < j1
                                    && (plan.dense_kernels
                                        || block.kernels[p + count] == RowKernel::Gemm)
                                {
                                    count += 1;
                                }
                                count > 1 && {
                                    bb.fill(block, blocks[b as usize], p, count, work);
                                    true
                                }
                            }
                        };
                        if batched {
                            let bb = &batches[&b];
                            for (i, value) in row_targets(block, p).zip(bb.row_values(block, p)) {
                                if i >= j {
                                    scratch[i] += value;
                                } else {
                                    deferred.push((i, j, value));
                                }
                            }
                        } else if kernel == RowKernel::Pairs {
                            pair_row_into_column(block, blocks[b as usize], p, scratch, deferred);
                        } else {
                            general_row_values(block, blocks[b as usize], p, kernel, work);
                            for (i, &value) in row_targets(block, p).zip(&work.vals) {
                                if i >= j {
                                    scratch[i] += value;
                                } else {
                                    deferred.push((i, j, value));
                                }
                            }
                        }
                        if let Some(tb) = tb {
                            let ki = match kernel {
                                RowKernel::Pairs => 0,
                                RowKernel::Products => 1,
                                RowKernel::Gemm => 2,
                            };
                            let slot = &mut bt[3 * b as usize + ki];
                            slot.0 += tb.elapsed().as_secs_f64();
                            slot.1 += 1;
                        }
                    }
                    let t4 = std::time::Instant::now();
                    tt[3] += (t4 - t3).as_secs_f64();
                    for t in col_ptr[j]..col_ptr[j + 1] {
                        let r = row_idx[t];
                        vals[t - base] = scratch[r];
                        scratch[r] = 0.0;
                    }
                    tt[4] += t4.elapsed().as_secs_f64();
                    debug_assert!(
                        scratch.iter().all(|&x| x == 0.0),
                        "sparse Schur contribution outside the pattern in column {j}"
                    );
                }
            };
        let run_worker = || {
            let mut scratch = vec![0.0; m];
            let mut work = GeneralRowWork::default();
            let mut g = [0.0f64; SMALL_SIDE * (SMALL_SIDE + 1) / 2];
            let mut cursors = Vec::new();
            let mut tt = [0.0f64; 6];
            let mut bt = vec![(0.0f64, 0usize); 3 * self.blocks.len()];
            let mut batches = std::collections::HashMap::new();
            for (c, chunk) in chunks.iter().enumerate() {
                let Some((j0, j1, vals)) = chunk.lock().unwrap().take() else {
                    continue;
                };
                let mut deferred = chunk_deferred[c].lock().unwrap();
                fill_chunk(
                    j0,
                    j1,
                    vals,
                    &mut scratch,
                    &mut work,
                    &mut g,
                    &mut cursors,
                    &mut deferred,
                    &mut tt,
                    &mut bt,
                    &mut batches,
                );
            }
            let mut total = phase.lock().unwrap();
            for (a, b) in total.iter_mut().zip(tt) {
                *a += b;
            }
            if blk_prof_on() {
                let mut acc = blk_acc.lock().unwrap();
                acc.resize(bt.len(), (0.0, 0));
                for (a, b) in acc.iter_mut().zip(&bt) {
                    a.0 += b.0;
                    a.1 += b.1;
                }
            }
        };
        let t_fill = std::time::Instant::now();
        if workers == 1 || chunks.len() <= 1 {
            run_worker();
        } else {
            std::thread::scope(|scope| {
                for _ in 0..workers.min(chunks.len()) {
                    scope.spawn(run_worker);
                }
            });
        }
        let fill_wall = t_fill.elapsed().as_secs_f64();
        drop(chunks);
        if blk_prof_on() {
            let acc = blk_acc.into_inner().unwrap();
            let mut line = format!(
                "HF_GENBLK gemm={:.4} targets={:.4}",
                GEMM_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
                TGT_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9
            );
            for (b, block) in self.blocks.iter().enumerate() {
                let r = &acc[3 * b..3 * b + 3];
                if r.iter().all(|x| x.1 == 0) {
                    continue;
                }
                line.push_str(&format!(
                    " b{b}/s{}:P{}/{:.4},F{}/{:.4},G{}/{:.4}",
                    block.side, r[0].1, r[0].0, r[1].1, r[1].0, r[2].1, r[2].0
                ));
            }
            eprintln!("{line}");
        }
        // Chunks hold increasing column ranges and each lists its entries in
        // column order, so this order does not depend on the thread count.
        let t5 = std::time::Instant::now();
        let lists: Vec<_> = chunk_deferred
            .into_iter()
            .map(|list| list.into_inner().unwrap())
            .collect();
        if defer_cache_on() && values.len() < u32::MAX as usize {
            add_deferred_cached(
                &plan.deferred_cache,
                lists,
                &bounds,
                col_ptr,
                row_idx,
                values,
                workers,
            )?;
        } else {
            add_deferred(lists, &bounds, col_ptr, row_idx, values, workers)?;
        }
        let tt = phase.into_inner().unwrap();
        let mut ph = [0.0; 8];
        ph[..6].copy_from_slice(&tt);
        ph[5] = t5.elapsed().as_secs_f64();
        let t6 = std::time::Instant::now();
        if plan.gram {
            self.add_gram_sparse(plan, &blocks, col_ptr, row_idx, values, workers)?;
        }
        ph[6] = t6.elapsed().as_secs_f64();
        ph[7] = fill_wall;
        *self.last_phase.lock().unwrap() = ph;
        crate::finite(values, "Schur contraction")
    }

    /// Adds the parts the plan leaves to the Gram kernels into the CSC values,
    /// after the column pass: small blocks, long orthant columns of each run
    /// (not the split-off ones), then the Gram blocks in block order. Fails if
    /// a scaling block has no Cholesky factor; the caller then falls back to
    /// dense storage for the refresh.
    fn add_gram_sparse(
        &self,
        plan: &SparsePlan,
        blocks: &[&Matrix],
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &mut [f64],
        workers: usize,
    ) -> Result<()> {
        let no_factor = || Error::new("Gram Schur kernel: scaling block has no Cholesky factor");
        let mut target = gram::Target::Sparse {
            col_ptr,
            row_idx,
            values,
        };
        if plan.small_gram {
            let ws: Vec<&Matrix> = self.small.block_of.iter().map(|&b| blocks[b]).collect();
            if !self.small.gram.assemble_lower(&ws, &mut target, workers)? {
                return Err(no_factor());
            }
        }
        let diag_g = self.diag.scalings(blocks).1;
        for (run, dense) in self.diag.runs.iter().zip(&self.diag.dense) {
            if let Some(cols) = dense {
                let w: Vec<f64> = diag_g[run.clone()].to_vec();
                cols.assemble(&w, run.start, &plan.diag_skip, &mut target, workers)?;
            }
        }
        let grams: Vec<_> = self
            .gram
            .iter()
            .enumerate()
            .filter_map(|(b, g)| match g {
                Some(g) if self.gram_takes(b) => Some((g, blocks[b])),
                _ => None,
            })
            .collect();
        if !grams.is_empty() && !gram::assemble_blocks_lower(&grams, &mut target, workers)? {
            return Err(no_factor());
        }
        Ok(())
    }

    /// Serial reference: assemble directly into a sparse lower-triangle Schur
    /// solver through its per-entry interface.
    #[cfg(test)]
    pub(crate) fn assemble_blocks_sparse_into(
        &self,
        scaling: &PsdBlockDiagonal,
        sparse: &mut crate::schur_factor::SparseSchurSolver,
    ) -> Result<()> {
        self.check_not_released()?;
        let blocks = scaling.blocks();
        if blocks.len() != self.blocks.len() {
            return Err(Error::new("Schur scaling block count mismatch"));
        }
        for (block, w) in self.blocks.iter().zip(blocks) {
            check_symmetric(w)?;
            if w.nrows() != block.side {
                return Err(Error::new("Schur scaling side mismatch"));
            }
        }
        sparse.clear_values();
        let mut work = GeneralRowWork::default();
        for (block, w) in self.blocks.iter().zip(blocks) {
            for q in 0..block.singletons.len() {
                let (j, b) = &block.singletons[q];
                let w_br = w.col_as_slice(b.row);
                let w_bc = w.col_as_slice(b.col);
                let b_val = 2.0 * b.value;
                sparse.with_col(*j, |col| {
                    for (i, a) in &block.singletons[q..] {
                        let coeff = a.value * b_val;
                        col[*i] += coeff * (w_br[a.row] * w_bc[a.col] + w_bc[a.row] * w_br[a.col]);
                    }
                });
            }
            for (p, (j, _)) in block.rows.iter().enumerate() {
                general_row_values(block, w, p, block.kernels[p], &mut work);
                for (i, &value) in row_targets(block, p).zip(&work.vals) {
                    sparse.add_entry(i, *j, value)?;
                }
            }
        }
        Ok(())
    }

    fn assemble_matrix_refs_into<'a, const LOWER_ONLY: bool>(
        &self,
        scaling: impl ExactSizeIterator<Item = &'a Matrix> + Clone,
        out: &mut Matrix,
    ) -> Result<()> {
        self.check_not_released()?;
        if scaling.len() != self.blocks.len() {
            return Err(Error::new("Schur scaling block count mismatch"));
        }
        if out.nrows() != self.m || out.ncols() != self.m {
            return Err(Error::new("Schur output dimension mismatch"));
        }
        for (block, w) in self.blocks.iter().zip(scaling.clone()) {
            check_symmetric(w)?;
            if w.nrows() != block.side {
                return Err(Error::new("Schur scaling side mismatch"));
            }
        }
        if LOWER_ONLY {
            for j in 0..self.m {
                for i in j..self.m {
                    out[(i, j)] = 0.0;
                }
            }
        } else {
            out.fill(0.0);
        }
        for (block, w) in self.blocks.iter().zip(scaling) {
            // Traverse singleton output columns in order. No pair descriptors
            // or dense constraint matrices are stored.
            for q in 0..block.singletons.len() {
                let (j, b) = &block.singletons[q];
                for (i, a) in &block.singletons[q..] {
                    let coefficient = a.value * b.value;
                    let value = 2.0
                        * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                            + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)]);
                    add_entry::<LOWER_ONLY>(out, *i, *j, value)?;
                }
            }
            for (i, a) in &block.singletons {
                for (j, entries) in &block.rows {
                    let mut value = 0.0;
                    for b in entries {
                        let coefficient = a.value * b.value;
                        value += if b.row == b.col {
                            2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.row)])
                        } else {
                            2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                                + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)])
                        };
                    }
                    add_entry::<LOWER_ONLY>(out, *i, *j, value)?;
                }
            }
            for (p, (i, ai)) in block.rows.iter().enumerate() {
                for (j, aj) in &block.rows[..=p] {
                    let mut value = 0.0;
                    for a in ai {
                        for b in aj {
                            // Each off-diagonal entry represents both symmetric positions.
                            let coefficient = a.value * b.value;
                            let contraction = match (a.row == a.col, b.row == b.col) {
                                (true, true) => coefficient * w[(a.row, b.row)] * w[(a.row, b.row)],
                                (true, false) => {
                                    2.0 * (coefficient * w[(a.row, b.row)] * w[(a.row, b.col)])
                                }
                                (false, true) => {
                                    2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.row)])
                                }
                                (false, false) => {
                                    2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                                        + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)])
                                }
                            };
                            value += contraction;
                        }
                    }
                    add_entry::<LOWER_ONLY>(out, *i, *j, value)?;
                }
            }
        }
        Ok(())
    }
}

/// Runs `f(j, column j)` over all columns of `out` on up to `workers` threads,
/// in contiguous column ranges of about equal lower-triangle area. Returns
/// whether every call returned `true`.
fn lower_columns_parallel(
    out: &mut Matrix,
    workers: usize,
    f: impl Fn(usize, &mut [f64]) -> bool + Sync,
) -> bool {
    let m = out.ncols();
    let area = m * (m + 1) / 2;
    let workers = workers.min(area / (1 << 18)).max(1);
    let run = |j0: usize, mut cols: MatMut<'_, f64>| {
        let mut ok = true;
        for c in 0..cols.ncols() {
            let col = cols
                .as_mut()
                .col_mut(c)
                .try_as_col_major_mut()
                .unwrap()
                .as_slice_mut();
            ok &= f(j0 + c, col);
        }
        ok
    };
    if workers <= 1 {
        return run(0, out.as_mut());
    }
    let mut chunks = Vec::with_capacity(workers);
    let mut rest = out.as_mut();
    let (mut j0, mut done) = (0usize, 0usize);
    for w in 1..=workers {
        let target = area * w / workers;
        let mut j1 = j0;
        while j1 < m && (done < target || w == workers) {
            done += m - j1;
            j1 += 1;
        }
        let (left, right) = rest.split_at_col_mut(j1 - j0);
        chunks.push((j0, left));
        rest = right;
        j0 = j1;
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|(j0, cols)| scope.spawn(move || run(j0, cols)))
            .collect();
        handles
            .into_iter()
            .all(|h| h.join().expect("Schur column worker panicked"))
    })
}

/// Coefficient pairs the pair kernel contracts for the general rows of a block.
fn general_pair_work(block: &Block) -> usize {
    let general: usize = block.rows.iter().map(|(_, e)| e.len()).sum();
    let all = general + block.singletons.len();
    general.saturating_mul(all)
}

pub(crate) static GEMM_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static TGT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn blk_prof_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HF_PROF_BLOCKS").is_some())
}

/// Local-only profiling: `HF_PROF_BLOCKS=1` prints each PSD block's assembly time.
struct PrintBlock(usize, usize, usize, usize, std::time::Instant);
impl Drop for PrintBlock {
    fn drop(&mut self) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ON.get_or_init(|| std::env::var_os("HF_PROF_BLOCKS").is_some()) {
            eprintln!(
                "HF_BLK b={} side={} general_rows={} singletons={} t={:.4}",
                self.0,
                self.1,
                self.2,
                self.3,
                self.4.elapsed().as_secs_f64()
            );
        }
    }
}

fn accumulate_singleton_col(
    j: usize,
    b: &Entry,
    w: &Matrix,
    buckets: &[ColBucket],
    cursors: &mut [usize],
    col_slice: &mut [f64],
) {
    let w_br = w.col_as_slice(b.row);
    let w_bc = w.col_as_slice(b.col);
    let two_b = 2.0 * b.value;
    for (bkt, cursor) in buckets.iter().zip(cursors.iter_mut()) {
        let mut start = *cursor;
        while start < bkt.rows.len() && bkt.rows[start] < j {
            start += 1;
        }
        *cursor = start;
        if start == bkt.rows.len() {
            continue;
        }
        let s1 = two_b * w_bc[bkt.col];
        let s2 = two_b * w_br[bkt.col];
        let rows = &bkt.rows[start..];
        let rs = &bkt.r[start..];
        let vals = &bkt.val[start..];
        for ((&i, &r), &val) in rows.iter().zip(rs).zip(vals) {
            col_slice[i] += val * (s1 * w_br[r] + s2 * w_bc[r]);
        }
    }
}

/// Reusable buffers for `general_row_values`.
#[derive(Default)]
struct GeneralRowWork {
    slot: Vec<usize>,
    // (A_j W) restricted to touched rows, row-major |T| x side.
    vt: Vec<f64>,
    // Its transpose, so that each column of A_j W is contiguous.
    vc: Vec<f64>,
    // W[T, :] transposed (side x |T| row-major), or W[:, T] for the GEMM.
    u: Vec<f64>,
    m: Vec<f64>,
    // Values for the current source row, in `row_targets` order.
    vals: Vec<f64>,
}

/// Grow `buffer` to at least `len` without clearing reused contents.
fn scratch(buffer: &mut Vec<f64>, len: usize) -> &mut [f64] {
    if buffer.len() < len {
        buffer.resize(len, 0.0);
    }
    &mut buffer[..len]
}

/// One coefficient-pair term of `<A_a, W A_b W>` (F3).
#[inline]
fn pair_contraction(a: &Entry, b: &Entry, w: &Matrix) -> f64 {
    let coefficient = a.value * b.value;
    match (a.row == a.col, b.row == b.col) {
        (true, true) => coefficient * w[(a.row, b.row)] * w[(a.row, b.row)],
        (true, false) => 2.0 * (coefficient * w[(a.row, b.row)] * w[(a.row, b.col)]),
        (false, true) => 2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.row)]),
        (false, false) => {
            2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)])
        }
    }
}

/// Schur rows that receive a value from general row `p`: every singleton row
/// of the block, then the general rows from `p` on (`general_row_values` order).
fn row_targets(block: &Block, p: usize) -> impl Iterator<Item = usize> + '_ {
    block
        .singletons
        .iter()
        .map(|(i, _)| *i)
        .chain(block.rows[p..].iter().map(|(i, _)| *i))
}

/// Contract `<A_i, M>` for the targets of general row `p`, where `m(r, c)`
/// reads the symmetric `M = W A_j W` at `r <= c`.
#[inline]
fn target_values(block: &Block, p: usize, m: impl Fn(usize, usize) -> f64, vals: &mut Vec<f64>) {
    vals.extend(
        block
            .singletons
            .iter()
            .map(|(_, a)| 2.0 * a.value * m(a.row, a.col)),
    );
    vals.extend(block.rows[p..].iter().map(|(_, ai)| {
        ai.iter()
            .map(|a| {
                if a.row == a.col {
                    a.value * m(a.row, a.row)
                } else {
                    2.0 * a.value * m(a.row, a.col)
                }
            })
            .fold(0.0, |acc, x| acc + x)
    }));
}

fn old_targets() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HF_OLD_TARGETS").is_some())
}

/// `target_values` for a column-major `M` read through the flat offsets
/// (same products and summation order, so bitwise the same values).
#[inline]
fn target_values_flat(block: &Block, p: usize, m: &[f64], vals: &mut Vec<f64>) {
    let m = &m[..block.side * block.side];
    vals.extend(
        block
            .sidx
            .iter()
            .zip(&block.sval)
            .map(|(&k, &v)| v * m[k as usize]),
    );
    let (tidx, tval) = (&block.tidx, &block.tval);
    vals.extend(block.tptr[p..].windows(2).map(|w| {
        tidx[w[0]..w[1]]
            .iter()
            .zip(&tval[w[0]..w[1]])
            .map(|(&k, &v)| v * m[k as usize])
            .fold(0.0, |acc, x| acc + x)
    }));
}

/// Pair contraction (F3) of general row `p` (Schur column `j`) against its
/// `row_targets`, written straight into the scratch column for rows `>= j`
/// and into `deferred` for singleton rows above it. Same loop bodies as
/// `accumulate_general_pairs_dense`; the buffered `general_row_values` path
/// measured twice as slow for the many small blocks.
#[inline(always)]
fn pair_row_into_column(
    block: &Block,
    w: &Matrix,
    p: usize,
    col: &mut [f64],
    deferred: &mut Vec<(usize, usize, f64)>,
) {
    let (j, aj) = (&block.rows[p].0, &block.rows[p].1);
    let j = *j;
    for (i, a) in &block.singletons {
        let mut value = 0.0;
        for b in aj {
            let coefficient = a.value * b.value;
            value += if b.row == b.col {
                2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.row)])
            } else {
                2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                    + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)])
            };
        }
        if *i >= j {
            col[*i] += value;
        } else {
            deferred.push((*i, j, value));
        }
    }
    for (i, ai) in &block.rows[p..] {
        let mut value = 0.0;
        for a in ai {
            for b in aj {
                let coefficient = a.value * b.value;
                let contraction = match (a.row == a.col, b.row == b.col) {
                    (true, true) => coefficient * w[(a.row, b.row)] * w[(a.row, b.row)],
                    (true, false) => 2.0 * (coefficient * w[(a.row, b.row)] * w[(a.row, b.col)]),
                    (false, true) => 2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.row)]),
                    (false, false) => {
                        2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                            + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)])
                    }
                };
                value += contraction;
            }
        }
        col[*i] += value;
    }
}

/// Serial dense lower-triangle pair contraction of the general rows of a
/// small block (the loops of the previous release, unchanged; calling
/// `pair_contraction` here measured slower on many small blocks).
#[inline(always)]
fn accumulate_general_pairs_dense(block: &Block, w: &Matrix, out: &mut Matrix) {
    for (i, a) in &block.singletons {
        for (j, entries) in &block.rows {
            let mut value = 0.0;
            for b in entries {
                let coefficient = a.value * b.value;
                value += if b.row == b.col {
                    2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.row)])
                } else {
                    2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                        + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)])
                };
            }
            let (row, col) = ((*i).max(*j), (*i).min(*j));
            out[(row, col)] += value;
        }
    }
    for (p, (i, ai)) in block.rows.iter().enumerate() {
        for (j, aj) in &block.rows[..=p] {
            let mut value = 0.0;
            for a in ai {
                for b in aj {
                    let coefficient = a.value * b.value;
                    let contraction = match (a.row == a.col, b.row == b.col) {
                        (true, true) => coefficient * w[(a.row, b.row)] * w[(a.row, b.row)],
                        (true, false) => {
                            2.0 * (coefficient * w[(a.row, b.row)] * w[(a.row, b.col)])
                        }
                        (false, true) => {
                            2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.row)])
                        }
                        (false, false) => {
                            2.0 * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                                + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)])
                        }
                    };
                    value += contraction;
                }
            }
            let (row, col) = ((*i).max(*j), (*i).min(*j));
            out[(row, col)] += value;
        }
    }
}

/// Serial dense lower-triangle assembly of the general rows of a block by one
/// triangular GEMM per row (the loop of the previous release, unchanged: on
/// dense storage it measured faster than the shared per-row value buffer).
fn accumulate_general_via_gemm(block: &Block, w: &Matrix, out: &mut Matrix) {
    let side = block.side;
    let mut slot = vec![usize::MAX; side];
    let mut touched = Vec::with_capacity(side);
    let mut u_buf = Vec::new();
    let mut vt_buf = Vec::new();
    let mut m_buf = vec![0.0; side * side];
    let batch_on = gather_batch_on() && block.tptr.len() == block.rows.len() + 1;
    let mut batch = GatherBatch::default();
    let mut work = GeneralRowWork::default();

    for (p, (j, entries)) in block.rows.iter().enumerate() {
        if entries.is_empty() {
            continue;
        }
        if batch_on {
            let count = GATHER_BATCH.min(block.rows.len() - p);
            if !batch.holds(p) && count > 1 {
                batch.fill(block, w, p, count, &mut work);
            }
            if batch.holds(p) {
                // Same values as the flat loop below, added in the same order.
                let split = block.singletons.partition_point(|(i, _)| *i < *j);
                let mut vals = batch.row_values(block, p);
                for (i, _) in &block.singletons[..split] {
                    out[(*j, *i)] += vals.next().unwrap();
                }
                let col_j = out.col_as_slice_mut(*j);
                let targets = block.singletons[split..]
                    .iter()
                    .map(|(i, _)| *i)
                    .chain(block.rows[p..].iter().map(|(i, _)| *i));
                for (i, v) in targets.zip(vals) {
                    col_j[i] += v;
                }
                continue;
            }
        }
        for e in entries {
            if slot[e.row] == usize::MAX {
                slot[e.row] = touched.len();
                touched.push(e.row);
            }
            if slot[e.col] == usize::MAX {
                slot[e.col] = touched.len();
                touched.push(e.col);
            }
        }
        let mr = touched.len();
        u_buf.resize(side * mr, 0.0);
        vt_buf.resize(mr * side, 0.0);
        vt_buf[..mr * side].fill(0.0);
        for (local, &idx) in touched.iter().enumerate() {
            u_buf[local * side..(local + 1) * side].copy_from_slice(w.col_as_slice(idx));
        }
        for e in entries {
            let lr = slot[e.row];
            let w_c = w.col_as_slice(e.col);
            let vt_r = &mut vt_buf[lr * side..(lr + 1) * side];
            for (dst, &src) in vt_r.iter_mut().zip(w_c) {
                *dst += e.value * src;
            }
            if e.row != e.col {
                let lc = slot[e.col];
                let w_r = w.col_as_slice(e.row);
                let vt_c = &mut vt_buf[lc * side..(lc + 1) * side];
                for (dst, &src) in vt_c.iter_mut().zip(w_r) {
                    *dst += e.value * src;
                }
            }
        }
        for &idx in &touched {
            slot[idx] = usize::MAX;
        }
        touched.clear();

        triangular_matmul(
            MatMut::from_column_major_slice_mut(&mut m_buf, side, side),
            BlockStructure::TriangularUpper,
            Accum::Replace,
            MatRef::from_column_major_slice(&u_buf[..side * mr], side, mr),
            BlockStructure::Rectangular,
            MatRef::from_row_major_slice(&vt_buf[..mr * side], mr, side),
            BlockStructure::Rectangular,
            1.0,
            Par::Seq,
        );

        let split = block.singletons.partition_point(|(i, _)| *i < *j);
        if old_targets() || block.tptr.len() != block.rows.len() + 1 {
            for (i, a) in &block.singletons[..split] {
                out[(*j, *i)] += 2.0 * a.value * m_buf[a.row + a.col * side];
            }
            let col_j = out.col_as_slice_mut(*j);
            for (i, a) in &block.singletons[split..] {
                col_j[*i] += 2.0 * a.value * m_buf[a.row + a.col * side];
            }
            for (i, ai) in &block.rows[p..] {
                let mut value = 0.0;
                for a in ai {
                    let m_val = m_buf[a.row + a.col * side];
                    value += if a.row == a.col {
                        a.value * m_val
                    } else {
                        2.0 * a.value * m_val
                    };
                }
                col_j[*i] += value;
            }
            continue;
        }
        // Flat offsets (`Block::tidx`): the same products in the same order.
        let m_buf = &m_buf[..side * side];
        for ((i, _), (&k, &v)) in block.singletons[..split]
            .iter()
            .zip(block.sidx.iter().zip(&block.sval))
        {
            out[(*j, *i)] += v * m_buf[k as usize];
        }
        let col_j = out.col_as_slice_mut(*j);
        for ((i, _), (&k, &v)) in block.singletons[split..]
            .iter()
            .zip(block.sidx[split..].iter().zip(&block.sval[split..]))
        {
            col_j[*i] += v * m_buf[k as usize];
        }
        for ((i, _), w) in block.rows[p..].iter().zip(block.tptr[p..].windows(2)) {
            let mut value = 0.0;
            for (&k, &v) in block.tidx[w[0]..w[1]].iter().zip(&block.tval[w[0]..w[1]]) {
                value += v * m_buf[k as usize];
            }
            col_j[*i] += value;
        }
    }
}

/// Dense lower-triangle assembly of general rows that spreads them
/// general rows over `workers` threads, interleaved for load balance (earlier
/// rows have more targets). Each general row `j` owns column `j` of the lower
/// triangle for every target `i >= j`; the few singleton targets `i < j` land in
/// other columns and are added afterwards in row order. Row kernels, touched
/// order and summation match `accumulate_general_via_gemm` and
/// `accumulate_general_pairs_dense`, so the result is bitwise identical to
/// the serial assembly.
fn accumulate_general_rows_parallel(block: &Block, w: &Matrix, out: &mut Matrix, workers: usize) {
    let mut per_worker: Vec<Vec<(usize, &mut [f64])>> = (0..workers).map(|_| Vec::new()).collect();
    let mut rest = out.as_mut();
    let mut offset = 0usize;
    // General rows are sorted by Schur index, so their columns are disjoint.
    for (p, (j, _)) in block.rows.iter().enumerate() {
        let (_, right) = rest.split_at_col_mut(*j - offset);
        let (col, tail) = right.split_at_col_mut(1);
        let column = col
            .col_mut(0)
            .try_as_col_major_mut()
            .expect("Schur matrix columns are contiguous")
            .as_slice_mut();
        // Groups of `GATHER_BATCH` consecutive rows share a batched gather.
        per_worker[(p / GATHER_BATCH) % workers].push((p, column));
        rest = tail;
        offset = *j + 1;
    }
    let mut deferred: Vec<(usize, usize, f64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = per_worker
            .into_iter()
            .map(|rows| {
                scope.spawn(move || {
                    let mut work = GeneralRowWork::default();
                    let mut batch = GatherBatch::default();
                    let batched = block.dense_kernel == RowKernel::Gemm && gather_batch_on();
                    let mut deferred = Vec::new();
                    for (p, column) in rows {
                        let j = block.rows[p].0;
                        if batched && !batch.holds(p) {
                            let end = ((p / GATHER_BATCH + 1) * GATHER_BATCH).min(block.rows.len());
                            if end - p > 1 {
                                batch.fill(block, w, p, end - p, &mut work);
                            }
                        }
                        if batched && batch.holds(p) {
                            work.vals.clear();
                            work.vals.extend(batch.row_values(block, p));
                        } else {
                            general_row_values(block, w, p, block.dense_kernel, &mut work);
                        }
                        for (i, &value) in row_targets(block, p).zip(&work.vals) {
                            if i >= j {
                                column[i] += value;
                            } else {
                                deferred.push((i, j, value));
                            }
                        }
                    }
                    deferred
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("Schur assembly worker panicked"))
            .collect()
    });
    // Stable by source column, which restores the serial accumulation order.
    deferred.sort_by_key(|&(_, j, _)| j);
    for (i, j, value) in deferred {
        out[(j, i)] += value;
    }
}

/// `V = A_p W` on the touched rows `T` of general row `p`, row-major
/// `|T| x side` in `work.vt`; returns `|T|`. Off-diagonal entries are symmetric.
fn touched_times_w(block: &Block, w: &Matrix, p: usize, work: &mut GeneralRowWork) -> usize {
    let side = block.side;
    let entries = &block.rows[p].1;
    let touched = &block.touched[p];
    if work.slot.len() != side {
        work.slot.clear();
        work.slot.resize(side, usize::MAX);
    }
    let mr = touched.len();
    for (local, &index) in touched.iter().enumerate() {
        work.slot[index] = local;
    }
    let vt = scratch(&mut work.vt, mr * side);
    vt.fill(0.0);
    for e in entries {
        let row = work.slot[e.row];
        let target = &mut vt[row * side..(row + 1) * side];
        for (dst, &src) in target.iter_mut().zip(w.col_as_slice(e.col)) {
            *dst += e.value * src;
        }
        if e.row != e.col {
            let col = work.slot[e.col];
            let target = &mut vt[col * side..(col + 1) * side];
            for (dst, &src) in target.iter_mut().zip(w.col_as_slice(e.row)) {
                *dst += e.value * src;
            }
        }
    }
    for &index in touched {
        work.slot[index] = usize::MAX;
    }
    mr
}

/// Upper triangle of `M = W A_p W` (column-major `side x side`) in `work.m`
/// by one triangular GEMM `W[:, T] (A_p W)[T, :]`.
fn gemm_row_m(block: &Block, w: &Matrix, p: usize, work: &mut GeneralRowWork) {
    let side = block.side;
    let touched = &block.touched[p];
    let mr = touched_times_w(block, w, p, work);
    // Every entry of u is overwritten, so reuse without zeroing.
    let u = scratch(&mut work.u, side * mr);
    for (local, &index) in touched.iter().enumerate() {
        u[local * side..(local + 1) * side].copy_from_slice(w.col_as_slice(index));
    }
    let m = scratch(&mut work.m, side * side);
    triangular_matmul(
        MatMut::from_column_major_slice_mut(m, side, side),
        BlockStructure::TriangularUpper,
        Accum::Replace,
        MatRef::from_column_major_slice(&work.u[..side * mr], side, mr),
        BlockStructure::Rectangular,
        MatRef::from_row_major_slice(&work.vt[..mr * side], mr, side),
        BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
}

/// Rows per batched target gather.
const GATHER_BATCH: usize = 8;

fn gather_batch_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("HF_GATHER_BATCH").as_deref() != Ok("0") && !old_targets())
}

/// Target values of up to `GATHER_BATCH` consecutive GEMM rows `p0..p0 + count`
/// of one block, from one pass over the flat target lists. Slot `t` of target
/// `q` (singletons first, then general rows `p0..`) is `vals[q * B + t]`.
/// Each slot sums the same products in the same order as
/// `target_values_flat`, so the values are bitwise the per-row ones.
#[derive(Default)]
struct GatherBatch {
    p0: usize,
    count: usize,
    mb: Vec<f64>,
    vals: Vec<f64>,
}

impl GatherBatch {
    fn fill(
        &mut self,
        block: &Block,
        w: &Matrix,
        p0: usize,
        count: usize,
        work: &mut GeneralRowWork,
    ) {
        const B: usize = GATHER_BATCH;
        let side2 = block.side * block.side;
        let tg = blk_prof_on().then(std::time::Instant::now);
        self.mb.clear();
        self.mb.resize(side2 * B, 0.0);
        for t in 0..count {
            gemm_row_m(block, w, p0 + t, work);
            for (dst, &src) in self.mb.iter_mut().skip(t).step_by(B).zip(&work.m[..side2]) {
                *dst = src;
            }
        }
        let tt = tg.map(|t| {
            GEMM_NS.fetch_add(
                t.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            std::time::Instant::now()
        });
        let mb = &self.mb;
        let slot = |k: u32| -> &[f64; B] {
            let k = k as usize * B;
            mb[k..k + B].try_into().unwrap()
        };
        let rows = block.rows.len();
        self.vals.clear();
        self.vals.reserve((block.singletons.len() + rows - p0) * B);
        for (&k, &v) in block.sidx.iter().zip(&block.sval) {
            let m = slot(k);
            self.vals.extend((0..B).map(|t| v * m[t]));
        }
        let (tidx, tval) = (&block.tidx, &block.tval);
        for r in p0..rows {
            let mut acc = [0.0f64; B];
            for e in block.tptr[r]..block.tptr[r + 1] {
                let (m, v) = (slot(tidx[e]), tval[e]);
                for t in 0..B {
                    acc[t] += v * m[t];
                }
            }
            self.vals.extend_from_slice(&acc);
        }
        self.p0 = p0;
        self.count = count;
        if let Some(t) = tt {
            TGT_NS.fetch_add(
                t.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }

    /// Values of row `p` (in the batch) in `row_targets` order.
    fn row_values<'a>(&'a self, block: &Block, p: usize) -> impl Iterator<Item = f64> + 'a {
        const B: usize = GATHER_BATCH;
        let t = p - self.p0;
        let ns = block.singletons.len();
        let general = block.rows.len() - p;
        (0..ns)
            .chain((0..general).map(move |i| ns + t + i))
            .map(move |q| self.vals[q * B + t])
    }

    fn holds(&self, p: usize) -> bool {
        self.count > 0 && (self.p0..self.p0 + self.count).contains(&p)
    }
}

/// Fill `work.vals` with the contributions of general row `p` of the block to
/// its `row_targets`, using `kernel`.
fn general_row_values(
    block: &Block,
    w: &Matrix,
    p: usize,
    kernel: RowKernel,
    work: &mut GeneralRowWork,
) {
    let side = block.side;
    let entries = &block.rows[p].1;
    work.vals.clear();
    if kernel == RowKernel::Pairs {
        work.vals.extend(block.singletons.iter().map(|(_, a)| {
            entries
                .iter()
                .map(|b| pair_contraction(a, b, w))
                .fold(0.0, |acc, x| acc + x)
        }));
        work.vals.extend(block.rows[p..].iter().map(|(_, ai)| {
            let mut value = 0.0;
            for a in ai {
                for b in entries {
                    value += pair_contraction(a, b, w);
                }
            }
            value
        }));
        return;
    }
    if kernel == RowKernel::Gemm {
        let tg = blk_prof_on().then(std::time::Instant::now);
        gemm_row_m(block, w, p, work);
        let m = &work.m;
        let tt = tg.map(|t| {
            GEMM_NS.fetch_add(
                t.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            std::time::Instant::now()
        });
        // Only the upper triangle is formed; svec entries have row <= col.
        if old_targets() {
            target_values(block, p, |r, c| m[r + c * side], &mut work.vals);
        } else {
            target_values_flat(block, p, m, &mut work.vals);
        }
        if let Some(t) = tt {
            TGT_NS.fetch_add(
                t.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    } else {
        let touched = &block.touched[p];
        let mr = touched_times_w(block, w, p, work);
        let u = scratch(&mut work.u, side * mr);
        let vc = scratch(&mut work.vc, side * mr);
        for (local, &index) in touched.iter().enumerate() {
            let row = &work.vt[local * side..(local + 1) * side];
            for (c, &v) in row.iter().enumerate() {
                vc[c * mr + local] = v;
            }
            for (r, &v) in w.col_as_slice(index).iter().enumerate() {
                u[r * mr + local] = v;
            }
        }
        let (u, vc) = (&work.u, &work.vc);
        target_values(
            block,
            p,
            |r, c| crate::linalg::dot(&u[r * mr..(r + 1) * mr], &vc[c * mr..(c + 1) * mr]),
            &mut work.vals,
        );
    }
}

fn add_entry<const LOWER_ONLY: bool>(
    out: &mut Matrix,
    i: usize,
    j: usize,
    value: f64,
) -> Result<()> {
    let (row, col) = if LOWER_ONLY {
        (i.max(j), i.min(j))
    } else {
        (i, j)
    };
    let sum = out[(row, col)] + value;
    if !sum.is_finite() {
        return Err(Error::new("nonfinite Schur contraction"));
    }
    out[(row, col)] = sum;
    if !LOWER_ONLY {
        out[(j, i)] = sum;
    }
    Ok(())
}

#[cfg(test)]
mod lower_tests {
    use super::*;
    use crate::linalg::SpdFactor;

    fn fixture() -> (BlockPsdEquality, PsdBlockDiagonal) {
        // Interleaved singleton/general rows in both non-scalar blocks.
        // Several row pairs receive contributions from all three blocks.
        let rows: [&[(usize, f64)]; 7] = [
            &[(0, 1.2), (1, -0.4), (4, 0.7), (11, -0.8), (16, 0.3)],
            &[(3, -0.9), (10, 0.5), (14, 1.1), (16, -0.2)],
            &[(7, 0.6), (13, -1.2), (16, 0.4)],
            &[
                (2, 0.8),
                (5, -0.3),
                (9, 1.3),
                (11, 0.2),
                (15, -0.7),
                (16, 0.),
            ],
            &[(1, -0.5), (10, 0.9), (12, 0.4)],
            &[(6, 0.7), (8, -0.6), (14, 0.8)],
            &[(0, -0.2), (11, 0.6), (16, -0.9)],
        ];
        let mut b_matrix = crate::SparseCoo {
            shape: [rows.len(), 17],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        for (row, entries) in rows.iter().enumerate() {
            for &(col, value) in *entries {
                b_matrix.row.push(row);
                b_matrix.col.push(col);
                b_matrix.value.push(value);
            }
        }
        let blocks = vec![4, 3, 1];
        let form = BlockPsdEquality {
            b_matrix,
            b: vec![0.; rows.len()],
            c: vec![0.; 17],
            scales: crate::expected_scales(&blocks, 17).unwrap(),
            blocks: blocks.clone(),
            objective_offset: 0.,
            source_objective_sign: 1,
        };
        let scaling = PsdBlockDiagonal::identity(&blocks).unwrap();
        (form, scaling)
    }

    fn update_scaling(scaling: &mut PsdBlockDiagonal, generation: usize) {
        for block in 0..scaling.blocks().len() {
            let n = scaling.blocks()[block].nrows();
            let v = |i: usize| {
                let sign = if i.is_multiple_of(2) { 1. } else { -1. };
                sign * (i + 1) as f64 / (7. * n as f64)
            };
            let values: Vec<_> = (0..n)
                .flat_map(|j| {
                    (0..n).map(move |i| {
                        v(i) * v(j)
                            + if i == j {
                                1. + i as f64 / 5. + generation as f64 / 9.
                            } else {
                                0.
                            }
                    })
                })
                .collect();
            scaling.set_block_column_major(block, &values).unwrap();
        }
    }

    // Independent sparse B * H(B' * x) action, without Schur contraction.
    fn operator(form: &BlockPsdEquality, scaling: &mut PsdBlockDiagonal, x: &[f64]) -> Vec<f64> {
        let b = &form.b_matrix;
        let mut bt_x = vec![0.; b.shape[1]];
        for k in 0..b.value.len() {
            bt_x[b.col[k]] += b.value[k] * x[b.row[k]];
        }
        let mut h = vec![0.; bt_x.len()];
        scaling.apply(&bt_x, &mut h).unwrap();
        let mut result = vec![0.; b.shape[0]];
        for k in 0..b.value.len() {
            result[b.row[k]] += b.value[k] * h[b.col[k]];
        }
        result
    }

    #[test]
    fn lower_assembly_matches_symmetric_and_factorization_ignores_poisoned_upper() {
        let (form, mut scaling) = fixture();
        let kernel = SparseSchur::new(&form).unwrap();
        assert!(
            kernel.blocks[..2]
                .iter()
                .all(|b| !b.rows.is_empty() && !b.singletons.is_empty())
        );
        let m = form.b.len();
        let poison = f64::from_bits(0x7ff8_0000_0000_0042);
        let mut lower = Matrix::zeros(m, m);
        for generation in 0..5 {
            update_scaling(&mut scaling, generation);
            for j in 0..m {
                for i in 0..m {
                    lower[(i, j)] = if i < j { poison } else { -987. };
                }
            }
            let mut symmetric = Matrix::from_fn(m, m, |_, _| f64::NAN);
            kernel
                .assemble_blocks_into(&scaling, &mut symmetric)
                .unwrap();
            kernel
                .assemble_blocks_lower_into(&scaling, &mut lower)
                .unwrap();
            for j in 0..m {
                for i in 0..m {
                    assert!(symmetric[(i, j)].is_finite());
                    assert_eq!(symmetric[(i, j)].to_bits(), symmetric[(j, i)].to_bits());
                    if i >= j {
                        // Lower assembly may use F1/F2 kernels with different rounding.
                        let (actual, expected) = (lower[(i, j)], symmetric[(i, j)]);
                        assert!(
                            (actual - expected).abs() <= 1e-13 * (1. + expected.abs()),
                            "lower mismatch at ({i},{j}), generation {generation}"
                        );
                    } else {
                        assert_eq!(
                            lower[(i, j)].to_bits(),
                            poison.to_bits(),
                            "upper was touched"
                        );
                    }
                }
            }
            #[cfg(feature = "native-lapack")]
            let allocation = lower.as_ptr();
            let factor = SpdFactor::from_checked_symmetric_owned(lower).unwrap();
            #[cfg(feature = "native-lapack")]
            assert_eq!(factor.lower().as_ptr(), allocation);
            let reference = SpdFactor::new(&symmetric).unwrap();
            let known: Vec<_> = (0..m).map(|i| i as f64 / 6. - 0.3).collect();
            let rhs = operator(&form, &mut scaling, &known);
            let actual = factor.solve(&rhs).unwrap();
            let expected = reference.solve(&rhs).unwrap();
            let product = operator(&form, &mut scaling, &actual);
            for i in 0..m {
                assert!((actual[i] - expected[i]).abs() < 1e-12 * (1. + expected[i].abs()));
                assert!((actual[i] - known[i]).abs() < 2e-11);
                assert!((product[i] - rhs[i]).abs() < 2e-11 * (1. + rhs[i].abs()));
            }
            lower = factor.into_matrix();
        }
    }

    #[test]
    fn lower_assembly_keeps_shape_finite_guards_and_recovers_after_partial_failure() {
        let (form, mut scaling) = fixture();
        update_scaling(&mut scaling, 0);
        let kernel = SparseSchur::new(&form).unwrap();
        let m = form.b.len();
        let poison = f64::from_bits(0x7ff8_0000_0000_0063);
        let mut lower = Matrix::from_fn(m, m, |i, j| if i < j { poison } else { 91. });
        let wrong = PsdBlockDiagonal::identity(&[4, 3]).unwrap();
        assert!(
            kernel
                .assemble_blocks_lower_into(&wrong, &mut lower)
                .is_err()
        );
        assert!(
            kernel
                .assemble_blocks_lower_into(&scaling, &mut Matrix::zeros(m, m - 1))
                .is_err()
        );
        let mut overflowing = form.clone();
        overflowing.b_matrix.value.fill(f64::MAX);
        let bad = SparseSchur::new(&overflowing).unwrap();
        assert!(
            bad.assemble_blocks_lower_into(&scaling, &mut lower)
                .is_err()
        );
        assert!(
            bad.assemble_blocks_into(&scaling, &mut Matrix::zeros(m, m))
                .is_err()
        );
        for j in 0..m {
            for i in 0..j {
                assert_eq!(lower[(i, j)].to_bits(), poison.to_bits());
            }
        }
        kernel
            .assemble_blocks_lower_into(&scaling, &mut lower)
            .unwrap();
        let mut symmetric = Matrix::zeros(m, m);
        kernel
            .assemble_blocks_into(&scaling, &mut symmetric)
            .unwrap();
        for j in 0..m {
            for i in j..m {
                let (actual, expected) = (lower[(i, j)], symmetric[(i, j)]);
                assert!((actual - expected).abs() <= 1e-13 * (1. + expected.abs()));
            }
        }
    }

    #[test]
    fn every_row_kernel_matches_reference_dense_and_sparse() {
        let (form, mut scaling) = fixture();
        update_scaling(&mut scaling, 3);
        let m = form.b.len();
        let mut reference = Matrix::zeros(m, m);
        SparseSchur::new(&form)
            .unwrap()
            .assemble_blocks_into(&scaling, &mut reference)
            .unwrap();
        let all_rows: Vec<Vec<usize>> = (0..m).map(|j| (j..m).collect()).collect();
        for kernel in [RowKernel::Pairs, RowKernel::Products, RowKernel::Gemm] {
            let mut forced = SparseSchur::new(&form).unwrap();
            for block in &mut forced.blocks {
                block.kernels.fill(kernel);
                block.dense_kernel = kernel;
            }
            assert!(forced.blocks.iter().any(|b| !b.rows.is_empty()));
            let mut lower = Matrix::zeros(m, m);
            forced
                .assemble_blocks_lower_into(&scaling, &mut lower)
                .unwrap();
            let mut sparse =
                crate::schur_factor::SparseSchurSolver::try_new(m, &all_rows, MAX_SCHUR_BYTES, 1)
                    .unwrap();
            forced
                .assemble_blocks_sparse_into(&scaling, &mut sparse)
                .unwrap();
            sparse.factorize().unwrap();
            let dense = crate::linalg::SpdFactor::from_checked_symmetric(&reference).unwrap();
            let rhs = Matrix::from_fn(m, 1, |i, _| i as f64 / 3. - 1.);
            let mut from_sparse = rhs.clone();
            sparse.solve_in_place(&mut from_sparse).unwrap();
            let from_dense = dense.solve_matrix(&rhs).unwrap();
            for j in 0..m {
                for i in j..m {
                    let (actual, expected) = (lower[(i, j)], reference[(i, j)]);
                    assert!(
                        (actual - expected).abs() <= 1e-13 * (1. + expected.abs()),
                        "{kernel:?} ({i},{j}): {actual} != {expected}"
                    );
                }
                let (actual, expected) = (from_sparse[(j, 0)], from_dense[(j, 0)]);
                assert!((actual - expected).abs() <= 1e-11 * (1. + expected.abs()));
            }
        }
    }

    #[test]
    fn row_kernel_choice_follows_row_density() {
        // Few targets favour pair contraction; dense rows against many targets
        // favour products, and the GEMM once most of W A_j W is needed.
        assert_eq!(RowKernel::choose(76, 2, 3, 40), RowKernel::Pairs);
        // Small blocks keep pair contraction, whatever the row density.
        assert_eq!(RowKernel::choose(11, 60, 11, 5_000), RowKernel::Pairs);
        assert_eq!(RowKernel::choose(76, 80, 60, 400), RowKernel::Products);
        assert_eq!(RowKernel::choose(76, 300, 76, 12_000), RowKernel::Gemm);
    }

    #[test]
    fn bucketed_singletons_and_general_rows_match_reference_serial_and_parallel() {
        let side = 20usize;
        let width = side * (side + 1) / 2;
        let svec_of = |i: usize, j: usize| {
            let (r, c) = if i <= j { (i, j) } else { (j, i) };
            c * (c + 1) / 2 + r
        };
        let mut row_entries: Vec<Vec<(usize, f64)>> = Vec::new();
        // Mix >= 128 off-diagonal singletons interleaved with multi-entry general rows
        // (containing diagonal, off-diagonal, and shared-index entries).
        let mut singleton_count = 0usize;
        for j in 1..side {
            for i in 0..j {
                if singleton_count < 140 && !(i + j).is_multiple_of(7) {
                    let v = 0.4 + ((i * 5 + j * 3) % 11) as f64 / 10.0;
                    row_entries.push(vec![(svec_of(i, j), v)]);
                    singleton_count += 1;
                }
                if singleton_count > 0 && singleton_count.is_multiple_of(14) {
                    let d = (singleton_count / 14) % side;
                    let d2 = (d + 3) % side;
                    let d3 = (d + 7) % side;
                    row_entries.push(vec![
                        (svec_of(d, d), 1.1),
                        (svec_of(d, d2), -0.6),
                        (svec_of(d2, d3), 0.8),
                        (svec_of(d3, d3), -0.3),
                    ]);
                }
            }
        }
        // Add a single-diagonal general row too.
        row_entries.push(vec![(svec_of(0, 0), 1.0)]);

        let m = row_entries.len();
        let mut b_matrix = crate::SparseCoo {
            shape: [m, width],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        for (r, entries) in row_entries.iter().enumerate() {
            for &(c, v) in entries {
                b_matrix.row.push(r);
                b_matrix.col.push(c);
                b_matrix.value.push(v);
            }
        }
        let blocks = vec![side];
        let form = BlockPsdEquality {
            b_matrix,
            b: vec![0.0; m],
            c: vec![0.0; width],
            scales: crate::expected_scales(&blocks, width).unwrap(),
            blocks: blocks.clone(),
            objective_offset: 0.0,
            source_objective_sign: 1,
        };
        let mut scaling = PsdBlockDiagonal::identity(&blocks).unwrap();
        update_scaling(&mut scaling, 2);
        let kernel = SparseSchur::new(&form).unwrap();
        assert!(kernel.blocks[0].singletons.len() >= 128);
        assert!(!kernel.blocks[0].rows.is_empty());

        let mut reference = Matrix::zeros(m, m);
        kernel
            .assemble_blocks_into(&scaling, &mut reference)
            .unwrap();

        let poison = f64::from_bits(0x7ff8_0000_0000_0055);
        // Two or more threads split both singleton columns and general rows
        // (each general row is a source for singletons on both sides of it).
        let general = kernel.blocks[0].rows.len();
        assert!(general >= 8, "fixture needs enough general rows to split");
        let mut serial = None;
        for threads in [1usize, 2, 3, 4] {
            let mut lower = Matrix::from_fn(m, m, |i, j| if i < j { poison } else { -123.0 });
            kernel
                .assemble_blocks_lower_parallel_into(&scaling, &mut lower, threads)
                .unwrap();
            let serial = serial.get_or_insert_with(|| lower.clone());
            for j in 0..m {
                for i in 0..m {
                    if i >= j {
                        assert_eq!(
                            lower[(i, j)].to_bits(),
                            serial[(i, j)].to_bits(),
                            "threads={threads} differs from serial at ({i},{j})"
                        );
                        let expected = reference[(i, j)];
                        let actual = lower[(i, j)];
                        let diff = (actual - expected).abs();
                        assert!(
                            diff <= 1e-12 * (1.0 + expected.abs()),
                            "threads={threads} mismatch at ({i},{j}): actual={actual} expected={expected} diff={diff}"
                        );
                    } else {
                        assert_eq!(lower[(i, j)].to_bits(), poison.to_bits());
                    }
                }
            }
        }
    }

    /// Gram blocks of the given sides plus pseudo-random sparse rows; every
    /// scaling block gets a distinct SPD value.
    fn diag_fixture(blocks: &[usize], m: usize) -> (BlockPsdEquality, PsdBlockDiagonal) {
        let ncols: usize = blocks.iter().map(|&n| n * (n + 1) / 2).sum();
        let mut b_matrix = crate::SparseCoo {
            shape: [m, ncols],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        for col in 0..ncols {
            for row in 0..m {
                let h = (row * 2_654_435_761 + col * 40_503 + 17) % 97;
                if h < 25 {
                    b_matrix.row.push(row);
                    b_matrix.col.push(col);
                    b_matrix.value.push((h as f64 - 12.) / 7.);
                }
            }
        }
        let form = BlockPsdEquality {
            b_matrix,
            b: vec![0.; m],
            c: vec![0.; ncols],
            scales: crate::expected_scales(blocks, ncols).unwrap(),
            blocks: blocks.to_vec(),
            objective_offset: 0.,
            source_objective_sign: 1,
        };
        let mut scaling = PsdBlockDiagonal::identity(blocks).unwrap();
        for (b, &n) in blocks.iter().enumerate() {
            let values: Vec<_> = (0..n * n)
                .map(|t| {
                    let (i, j) = (t % n, t / n);
                    let off = 0.1 / (1 + i + j) as f64;
                    if i == j {
                        0.4 + (b % 11) as f64 / 7. + off
                    } else {
                        off
                    }
                })
                .collect();
            scaling.set_block_column_major(b, &values).unwrap();
        }
        (form, scaling)
    }

    #[test]
    fn scalar_block_assembly_matches_pair_loop_at_every_thread_count() {
        let m = 120;
        // One run of 1x1 blocks between Gram blocks, and four runs separated by
        // Gram blocks, mixing column-assembled (large) and pair-loop (small) runs.
        let contiguous: Vec<usize> = [vec![3], vec![1; 400], vec![4, 2]].concat();
        let mixed: Vec<usize> = [
            vec![1; 200],
            vec![3],
            vec![1; 5],
            vec![2],
            vec![1; 250],
            vec![4],
            vec![1; 3],
        ]
        .concat();
        for (blocks, runs) in [(contiguous, 1), (mixed, 4)] {
            let (form, scaling) = diag_fixture(&blocks, m);
            let kernel = SparseSchur::new(&form).unwrap();
            let diag = &kernel.diag;
            assert_eq!(
                diag.block_of.len(),
                blocks.iter().filter(|&&n| n == 1).count()
            );
            assert_eq!(diag.runs.len(), runs);
            let work = |run: &std::ops::Range<usize>| {
                run.clone()
                    .map(|k| {
                        (diag.kptr[k + 1] - diag.kptr[k]) * (diag.kptr[k + 1] - diag.kptr[k] + 1)
                            / 2
                    })
                    .sum::<usize>()
            };
            // The column split (threaded or not) is exercised; so is the pair loop
            // when there are several runs.
            assert!(
                diag.runs
                    .iter()
                    .any(|r| work(r) >= DiagPart::COLUMN_MIN_WORK)
            );
            assert_eq!(
                diag.runs
                    .iter()
                    .any(|r| work(r) < DiagPart::COLUMN_MIN_WORK),
                runs > 1
            );
            let mut reference = Matrix::zeros(m, m);
            kernel
                .assemble_blocks_into(&scaling, &mut reference)
                .unwrap();
            let poison = f64::from_bits(0x7ff8_0000_0000_0077);
            // The scalar runs add the same products as the pair loop but in a
            // different order, so they agree with it to rounding; every thread
            // count must give the same bits as one thread.
            let mut first: Option<Matrix> = None;
            for threads in [1usize, 3, 8] {
                let mut lower = Matrix::from_fn(m, m, |i, j| if i < j { poison } else { 5. });
                kernel
                    .assemble_blocks_lower_parallel_into(&scaling, &mut lower, threads)
                    .unwrap();
                for j in 0..m {
                    for i in 0..m {
                        let (actual, expected) = (lower[(i, j)], reference[(i, j)]);
                        if i < j {
                            assert_eq!(actual.to_bits(), poison.to_bits(), "upper was touched");
                            continue;
                        }
                        assert!(
                            (actual - expected).abs() <= 1e-13 * expected.abs().max(1.0),
                            "threads={threads} ({i},{j}): {actual} vs {expected}"
                        );
                        if let Some(first) = &first {
                            assert_eq!(
                                actual.to_bits(),
                                first[(i, j)].to_bits(),
                                "threads={threads} ({i},{j}) differs from one thread"
                            );
                        }
                    }
                }
                first.get_or_insert(lower);
            }
        }
    }

    /// A side-10 block with singleton and general rows, a side-4 block, a
    /// side-12 block, and scalar coordinates touching many rows.
    fn split_assembly_fixture() -> (BlockPsdEquality, PsdBlockDiagonal) {
        let m = 72;
        let blocks = vec![10, 1, 1, 4, 1, 12, 1, 1, 1];
        let widths: Vec<usize> = blocks.iter().map(|&n| n * (n + 1) / 2).collect();
        let offsets: Vec<usize> = widths
            .iter()
            .scan(0, |acc, &w| {
                let o = *acc;
                *acc += w;
                Some(o)
            })
            .collect();
        let ncols: usize = widths.iter().sum();
        let svec_of = |i: usize, j: usize| {
            let (r, c) = if i <= j { (i, j) } else { (j, i) };
            c * (c + 1) / 2 + r
        };
        let mut b_matrix = crate::SparseCoo {
            shape: [m, ncols],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        let mut push = |r: usize, c: usize, v: f64| {
            b_matrix.row.push(r);
            b_matrix.col.push(c);
            b_matrix.value.push(v);
        };
        for r in 0..m {
            let v = |k: usize| 0.3 + ((r * 7 + k * 5) % 11) as f64 / 9.0;
            // Large blocks: singletons on most rows, general rows on every third.
            for (b, side) in [(0usize, 10usize), (5, 12)] {
                if (r + b) % 4 == 3 {
                    continue;
                }
                let (i, j) = (r % side, (r * 3 + 1 + b) % side);
                if r % 3 == 0 || i == j {
                    push(r, offsets[b] + svec_of(i, i), v(1));
                    push(r, offsets[b] + svec_of(i, (i + 2) % side), -v(2));
                    push(
                        r,
                        offsets[b] + svec_of((i + 5) % side, (i + 5) % side),
                        v(3),
                    );
                } else {
                    push(r, offsets[b] + svec_of(i, j), v(4));
                }
            }
            if r % 2 == 0 {
                push(r, offsets[3] + svec_of(r % 4, (r / 2) % 4), v(5));
            }
            // Scalar coordinates: blocks 1, 2 touch most rows (dense columns).
            for (b, period) in [(1usize, 1usize), (2, 2), (4, 5), (6, 7), (7, 3), (8, 11)] {
                if r % period == 0 || (b <= 2 && r % 3 != 1) {
                    push(r, offsets[b], v(b) - 0.6);
                }
            }
        }
        let form = BlockPsdEquality {
            b_matrix,
            b: vec![0.; m],
            c: vec![0.; ncols],
            scales: crate::expected_scales(&blocks, ncols).unwrap(),
            blocks: blocks.clone(),
            objective_offset: 0.,
            source_objective_sign: 1,
        };
        let mut scaling = PsdBlockDiagonal::identity(&blocks).unwrap();
        update_scaling(&mut scaling, 3);
        (form, scaling)
    }

    #[test]
    fn batched_gather_is_bitwise_the_per_row_gather() {
        let (form, scaling) = split_assembly_fixture();
        let kernel = SparseSchur::new(&form).unwrap();
        let mut checked = 0;
        for (b, block) in kernel.blocks.iter().enumerate() {
            let rows = block.rows.len();
            if rows < 2 || block.tptr.is_empty() {
                continue;
            }
            let w = &scaling.blocks()[b];
            let mut work = GeneralRowWork::default();
            let mut batch = GatherBatch::default();
            for p0 in 0..rows {
                let count = GATHER_BATCH.min(rows - p0);
                batch.fill(block, w, p0, count, &mut work);
                for p in p0..p0 + count {
                    assert!(batch.holds(p));
                    general_row_values(block, w, p, RowKernel::Gemm, &mut work);
                    let batched: Vec<f64> = batch.row_values(block, p).collect();
                    assert_eq!(batched.len(), work.vals.len());
                    for (a, e) in batched.iter().zip(&work.vals) {
                        assert_eq!(a.to_bits(), e.to_bits(), "block {b} p0 {p0} p {p}");
                    }
                    checked += 1;
                }
                assert!(!batch.holds(p0 + count));
            }
        }
        assert!(checked > 100, "{checked}");
    }

    #[test]
    fn parallel_sparse_assembly_matches_dense_with_and_without_dense_columns() {
        let (form, scaling) = split_assembly_fixture();
        let kernel = SparseSchur::new(&form).unwrap();
        let m = form.b.len();
        // Large blocks with many singletons take the bucketed singleton kernel.
        assert!(
            kernel
                .blocks
                .iter()
                .any(|b| b.side > SMALL_SIDE && b.singletons.len() >= 32)
        );
        let mut dense = Matrix::zeros(m, m);
        kernel
            .assemble_blocks_lower_parallel_into(&scaling, &mut dense, 1)
            .unwrap();
        let nb = kernel.blocks.len();
        for excluded in [vec![], vec![1usize, 2]] {
            let mut exclude = vec![false; nb];
            for &b in &excluded {
                exclude[b] = true;
            }
            let col_rows = kernel.row_cooccurrence_excluding(&exclude, None).unwrap();
            let plan = kernel.sparse_plan(&exclude).unwrap();
            let mut reference: Option<Vec<f64>> = None;
            for threads in [1, 2, 5] {
                let mut solver = crate::schur_factor::SparseSchurSolver::try_new(
                    m,
                    &col_rows,
                    MAX_SCHUR_BYTES,
                    1,
                )
                .unwrap();
                let (col_ptr, row_idx, values) = solver.pattern_and_values_mut();
                values.fill(f64::NAN);
                kernel
                    .assemble_sparse_parallel(&plan, &scaling, col_ptr, row_idx, values, threads)
                    .unwrap();
                // Bitwise identical for every thread count.
                match &reference {
                    None => reference = Some(values.to_vec()),
                    Some(r) => assert!(
                        r.iter()
                            .zip(values.iter())
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "threads={threads}"
                    ),
                }
                // M_s + U U' equals the dense lower triangle.
                let mut full = Matrix::zeros(m, m);
                for j in 0..m {
                    for t in col_ptr[j]..col_ptr[j + 1] {
                        full[(row_idx[t], j)] = values[t];
                    }
                }
                for &b in &excluded {
                    let (rows, coef) = kernel.scalar_block_column(b).unwrap();
                    let g = scaling.blocks()[b][(0, 0)];
                    for (p, &i) in rows.iter().enumerate() {
                        for (q, &j) in rows.iter().enumerate() {
                            if i >= j {
                                full[(i, j)] += coef[p] * coef[q] * g * g;
                            }
                        }
                    }
                }
                for j in 0..m {
                    for i in j..m {
                        let (a, e) = (full[(i, j)], dense[(i, j)]);
                        assert!(
                            (a - e).abs() <= 1e-12 * (1.0 + e.abs()),
                            "excluded {excluded:?} t={threads} ({i},{j}): {a} vs {e}"
                        );
                    }
                }
            }
        }
        // Only scalar blocks can be split off.
        let mut bad = vec![false; nb];
        bad[0] = true;
        assert!(kernel.sparse_plan(&bad).is_err());
    }
}

#[cfg(test)]
mod orth_merge_tests {
    use super::*;

    /// A side-3 block, 400 scalar coordinates in x+/x- pairs, a side-2 block.
    /// Odd coordinate `k` copies `k - 1` times -1 (0.5 when `k % 8 == 1`),
    /// except `k % 16 == 15`, which has the same rows but is not proportional.
    /// Pairs with `(k / 2) % 20 == 0` touch most rows.
    fn pair_fixture() -> (BlockPsdEquality, PsdBlockDiagonal) {
        let m = 120;
        let blocks: Vec<usize> = [vec![3], vec![1; 400], vec![2]].concat();
        let ncols: usize = blocks.iter().map(|&n| n * (n + 1) / 2).sum();
        let mut b_matrix = crate::SparseCoo {
            shape: [m, ncols],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        for col in 0..ncols {
            let scalar = (6..406).contains(&col);
            let (base, k) = if scalar {
                (6 + (col - 6) / 2 * 2, col - 6)
            } else {
                (col, 0)
            };
            for row in 0..m {
                let h = (row * 2_654_435_761 + base * 40_503 + 17) % 1_000_003 % 97;
                let cut = if scalar && (k / 2) % 20 == 0 { 80 } else { 25 };
                if h < cut {
                    let mut v = (h as f64 - 12.) / 7.;
                    if v == 0.0 {
                        v = 0.25;
                    }
                    if scalar && k % 2 == 1 {
                        v *= if k % 8 == 1 { 0.5 } else { -1.0 };
                        if k % 16 == 15
                            && row
                                == (0..m)
                                    .find(|&r| {
                                        (r * 2_654_435_761 + base * 40_503 + 17) % 1_000_003 % 97
                                            < cut
                                    })
                                    .unwrap()
                        {
                            v *= 1.5;
                        }
                    }
                    b_matrix.row.push(row);
                    b_matrix.col.push(col);
                    b_matrix.value.push(v);
                }
            }
        }
        let form = BlockPsdEquality {
            b_matrix,
            b: vec![0.; m],
            c: vec![0.; ncols],
            scales: crate::expected_scales(&blocks, ncols).unwrap(),
            blocks: blocks.clone(),
            objective_offset: 0.,
            source_objective_sign: 1,
        };
        let mut scaling = PsdBlockDiagonal::identity(&blocks).unwrap();
        for (b, &n) in blocks.iter().enumerate() {
            let values: Vec<_> = (0..n * n)
                .map(|t| {
                    let (i, j) = (t % n, t / n);
                    let off = 0.1 / (1 + i + j) as f64;
                    if i == j {
                        0.4 + (b % 11) as f64 / 7. + off
                    } else {
                        off
                    }
                })
                .collect();
            scaling.set_block_column_major(b, &values).unwrap();
        }
        (form, scaling)
    }

    #[test]
    fn merged_orthant_pairs_match_reference_dense_and_split() {
        if std::env::var("HF_ORTH_MERGE").as_deref() == Ok("0") {
            return;
        }
        let (form, scaling) = pair_fixture();
        let m = form.b.len();
        let kernel = SparseSchur::new(&form).unwrap();
        let diag = &kernel.diag;
        // Pairs merge (scalar k sits at block k + 1); the perturbed ones do not.
        assert_eq!(diag.block_of.len(), 400);
        for k in 0..400 {
            let merged = k % 2 == 1 && k % 16 != 15;
            assert_eq!(diag.rep[k], if merged { k - 1 } else { k }, "k={k}");
            if merged {
                let rho = if k % 8 == 1 { 0.25 } else { 1.0 };
                assert_eq!(diag.rho2[k], rho);
            }
        }
        assert_eq!(kernel.scalar_blocks().len(), 400 - 175);
        let mut reference = Matrix::zeros(m, m);
        kernel
            .assemble_blocks_into(&scaling, &mut reference)
            .unwrap();
        let close = |a: f64, e: f64| (a - e).abs() <= 1e-12 * (1.0 + e.abs());
        for threads in [1usize, 3, 8] {
            let mut lower = Matrix::zeros(m, m);
            kernel
                .assemble_blocks_lower_parallel_into(&scaling, &mut lower, threads)
                .unwrap();
            for j in 0..m {
                for i in j..m {
                    assert!(
                        close(lower[(i, j)], reference[(i, j)]),
                        "threads={threads} ({i},{j}): {} vs {}",
                        lower[(i, j)],
                        reference[(i, j)]
                    );
                }
            }
        }
        // Split off the three longest scalar groups as Woodbury columns
        // scaled by `scalar_g`.
        let mut scalars = kernel.scalar_blocks();
        scalars.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let split: Vec<usize> = scalars[..3].iter().map(|s| s.0).collect();
        let mut exclude = vec![false; kernel.block_count()];
        for &b in &split {
            let group = kernel.scalar_group_blocks(b);
            assert_eq!(group[0], b);
            assert_eq!(group.len(), 2, "longest columns are merged pairs");
            for q in group {
                exclude[q] = true;
            }
        }
        let col_rows = kernel.row_cooccurrence_excluding(&exclude, None).unwrap();
        let plan = kernel.sparse_plan(&exclude).unwrap();
        let mut solver =
            crate::schur_factor::SparseSchurSolver::try_new(m, &col_rows, MAX_SCHUR_BYTES, 1)
                .unwrap();
        let (col_ptr, row_idx, values) = solver.pattern_and_values_mut();
        kernel
            .assemble_sparse_parallel(&plan, &scaling, col_ptr, row_idx, values, 3)
            .unwrap();
        let mut full = Matrix::zeros(m, m);
        for j in 0..m {
            for t in col_ptr[j]..col_ptr[j + 1] {
                full[(row_idx[t], j)] = values[t];
            }
        }
        for &b in &split {
            let (rows, coef) = kernel.scalar_block_column(b).unwrap();
            let g = kernel.scalar_g(b, |q| scaling.blocks()[q][(0, 0)]);
            for (p, &i) in rows.iter().enumerate() {
                for (q, &j) in rows.iter().enumerate() {
                    if i >= j {
                        full[(i, j)] += coef[p] * coef[q] * g * g;
                    }
                }
            }
        }
        for j in 0..m {
            for i in j..m {
                assert!(
                    close(full[(i, j)], reference[(i, j)]),
                    "split ({i},{j}): {} vs {}",
                    full[(i, j)],
                    reference[(i, j)]
                );
            }
        }
    }
}

#[cfg(test)]
mod deferred_tests {
    use super::*;

    /// Threaded deferred adds give bitwise the serial sums; an entry outside
    /// the pattern is an error on both paths.
    #[test]
    fn add_deferred_matches_serial() {
        let m = 600usize;
        let mut state = 0x2545f4914f6cdd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut col_ptr = vec![0usize];
        let mut row_idx = Vec::new();
        for j in 0..m {
            let mut rows: Vec<usize> = vec![j];
            for _ in 0..20 {
                rows.push(j + (next() % (m - j) as u64) as usize);
            }
            rows.sort_unstable();
            rows.dedup();
            row_idx.extend(rows);
            col_ptr.push(row_idx.len());
        }
        let bounds = vec![0, 37, 150, 151, 400, m];
        // Each chunk lists entries for rows j in its range, columns i < j.
        let mut lists = vec![Vec::new(); bounds.len() - 1];
        for _ in 0..60_000 {
            let i = (next() % m as u64) as usize;
            let rows = &row_idx[col_ptr[i]..col_ptr[i + 1]];
            let j = rows[(next() % rows.len() as u64) as usize];
            if j == i {
                continue;
            }
            let c = bounds
                .windows(2)
                .position(|e| e[0] <= j && j < e[1])
                .unwrap();
            lists[c].push((i, j, (next() % 2001) as f64 / 997.0 - 1.0));
        }
        let base: Vec<f64> = (0..row_idx.len()).map(|k| k as f64 * 0.25).collect();
        let mut serial = base.clone();
        add_deferred(lists.clone(), &bounds, &col_ptr, &row_idx, &mut serial, 1).unwrap();
        for workers in [2, 3, 8] {
            let mut par = base.clone();
            add_deferred(
                lists.clone(),
                &bounds,
                &col_ptr,
                &row_idx,
                &mut par,
                workers,
            )
            .unwrap();
            assert!(
                serial
                    .iter()
                    .zip(&par)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        // The cached positions: recorded on the first call, reused on the
        // next ones, bitwise the uncached result at every worker count.
        for workers in [1, 2, 3, 8] {
            let cache = std::sync::Mutex::new(None);
            for _round in 0..3 {
                let mut cached = base.clone();
                add_deferred_cached(
                    &cache,
                    lists.clone(),
                    &bounds,
                    &col_ptr,
                    &row_idx,
                    &mut cached,
                    workers,
                )
                .unwrap();
                assert!(cache.lock().unwrap().is_some());
                assert!(
                    serial
                        .iter()
                        .zip(&cached)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "workers {workers}"
                );
            }
        }
        let mut bad = lists.clone();
        let missing = (0..m)
            .find_map(|i| {
                let rows = &row_idx[col_ptr[i]..col_ptr[i + 1]];
                (i + 1..m)
                    .find(|j| rows.binary_search(j).is_err())
                    .map(|j| (i, j))
            })
            .unwrap();
        bad.last_mut().unwrap().push((missing.0, missing.1, 1.0));
        let mut v = base.clone();
        assert!(add_deferred(bad.clone(), &bounds, &col_ptr, &row_idx, &mut v, 1).is_err());
        let mut v = base;
        assert!(add_deferred(bad, &bounds, &col_ptr, &row_idx, &mut v, 4).is_err());
    }
}
