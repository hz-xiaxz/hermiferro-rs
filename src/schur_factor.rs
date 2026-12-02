//! Sparse symmetric positive-definite Schur solver backed by `colmat::sparse` Cholesky.
//!
//! Uses AMD fill-reducing symbolic analysis cached once per problem, with
//! pre-allocated numeric factor and scratch buffers reused across IPM iterations.
use crate::linalg::{Matrix, check_finite};
use crate::{Error, Result, finite};
use colmat::dyn_stack::{MemBuffer, MemStack, StackReq};
use colmat::linalg::cholesky::llt::factor::LltError;
use colmat::sparse::linalg::cholesky::{
    LltRef, SymbolicCholesky, SymbolicCholeskyRaw, factorize_symbolic_cholesky,
};
use colmat::sparse::{SparseColMatRef, SymbolicSparseColMat};
use colmat::{Conj, Par, Side};
use std::sync::Mutex;

/// Maximum lower-triangle density (20%) for considering sparse Cholesky when dense
/// already fits in memory.
pub(crate) const SPARSE_DENSITY_NUMERATOR: usize = 1;
pub(crate) const SPARSE_DENSITY_DENOMINATOR: usize = 5;

/// Builds the sorted lower-triangle block co-occurrence pattern for `eq` rows.
///
/// Each element of `block_rows` is a sorted slice of distinct equality row indices
/// participating in one PSD block. Returns `None` if `abort_if_nnz_exceeds` is hit.
pub(crate) fn lower_cooccurrence_from_blocks<'a>(
    eq: usize,
    block_rows: impl IntoIterator<Item = &'a [usize]>,
    abort_if_nnz_exceeds: Option<usize>,
) -> Option<Vec<Vec<usize>>> {
    lower_cooccurrence_bitset(eq, block_rows, abort_if_nnz_exceeds)
}

/// Sorted distinct equality rows of each block and, per row, the blocks that
/// contain it. Built once and shared (read-only) by every storage-choice
/// candidate; each candidate only excludes some blocks.
pub(crate) struct BlockRowSets {
    eq: usize,
    words: usize,
    /// Block `b`'s rows are `rows[rptr[b]..rptr[b + 1]]`.
    rptr: Vec<usize>,
    rows: Vec<u32>,
    /// Row `r` lies in the blocks `blocks[bptr[r]..bptr[r + 1]]`, ascending.
    bptr: Vec<usize>,
    blocks: Vec<u32>,
    /// Per block, the start of its row bitset in `bits` (in words) for blocks
    /// with many rows, or `NARROW` for blocks whose rows are set one by one.
    wide: Vec<usize>,
    bits: Vec<u64>,
}

const NARROW: usize = usize::MAX;

/// Accumulates blocks for [`BlockRowSets`].
pub(crate) struct BlockRowSetsBuilder {
    eq: usize,
    rptr: Vec<usize>,
    rows: Vec<u32>,
}

impl BlockRowSetsBuilder {
    pub(crate) fn new(eq: usize) -> Self {
        Self {
            eq,
            rptr: vec![0],
            rows: Vec::new(),
        }
    }

    /// Adds one block; `rows` must be sorted, distinct and `< eq`.
    pub(crate) fn push_block(&mut self, rows: &[usize]) {
        debug_assert!(rows.windows(2).all(|w| w[0] < w[1]));
        debug_assert!(rows.last().is_none_or(|&r| r < self.eq));
        self.rows.extend(rows.iter().map(|&r| r as u32));
        self.rptr.push(self.rows.len());
    }

    /// `None` when the row or block count does not fit the u32 indices.
    pub(crate) fn finish(self) -> Option<BlockRowSets> {
        let Self { eq, rptr, rows } = self;
        let nblocks = rptr.len() - 1;
        if eq >= u32::MAX as usize || nblocks >= u32::MAX as usize {
            return None;
        }
        let words = eq.div_ceil(64);
        let mut bptr = vec![0usize; eq + 1];
        for &r in &rows {
            bptr[r as usize + 1] += 1;
        }
        for r in 0..eq {
            bptr[r + 1] += bptr[r];
        }
        let mut next = bptr[..eq].to_vec();
        let mut blocks = vec![0u32; rows.len()];
        // A block with many rows is cheaper to OR in as a bitset than to set
        // row by row.
        let wide_rows = (words / 2).max(8);
        let mut wide = vec![NARROW; nblocks];
        let nwide = (0..nblocks)
            .filter(|&b| rptr[b + 1] - rptr[b] >= wide_rows)
            .count();
        let mut bits = vec![0u64; nwide * words];
        let mut used = 0usize;
        for b in 0..nblocks {
            let rs = &rows[rptr[b]..rptr[b + 1]];
            for &r in rs {
                blocks[next[r as usize]] = b as u32;
                next[r as usize] += 1;
            }
            if rs.len() >= wide_rows {
                wide[b] = used;
                let w = &mut bits[used..used + words];
                for &r in rs {
                    w[r as usize / 64] |= 1u64 << (r % 64);
                }
                used += words;
            }
        }
        Some(BlockRowSets {
            eq,
            words,
            rptr,
            rows,
            bptr,
            blocks,
            wide,
            bits,
        })
    }
}

impl BlockRowSets {
    /// Lower-triangle co-occurrence pattern of the blocks not marked in
    /// `exclude` (indexed by block; missing entries are kept), as CSC
    /// `(col_ptr, row_idx)` with sorted rows and the diagonal in every column:
    /// column j is the union of the row sets (rows `>= j`) of the blocks that
    /// contain row j. `None` once the running nnz exceeds `abort_if_nnz_exceeds`.
    pub(crate) fn lower_pattern(
        &self,
        exclude: &[bool],
        abort_if_nnz_exceeds: Option<usize>,
    ) -> Option<(Vec<usize>, Vec<usize>)> {
        let (eq, words) = (self.eq, self.words);
        let mut acc = vec![0u64; words];
        let mut col_ptr = Vec::with_capacity(eq + 1);
        col_ptr.push(0usize);
        let mut row_idx: Vec<usize> = Vec::new();
        for j in 0..eq {
            let w0 = j / 64;
            acc[w0..].fill(0);
            acc[w0] |= 1u64 << (j % 64);
            for &b in &self.blocks[self.bptr[j]..self.bptr[j + 1]] {
                let b = b as usize;
                if exclude.get(b).copied().unwrap_or(false) {
                    continue;
                }
                let start = self.wide[b];
                if start != NARROW {
                    let src = &self.bits[start..start + words];
                    for (d, s) in acc[w0..].iter_mut().zip(&src[w0..]) {
                        *d |= *s;
                    }
                } else {
                    let rs = &self.rows[self.rptr[b]..self.rptr[b + 1]];
                    let from = rs.partition_point(|&r| (r as usize) < j);
                    for &r in &rs[from..] {
                        acc[r as usize / 64] |= 1u64 << (r % 64);
                    }
                }
            }
            acc[w0] &= !0u64 << (j % 64);
            let count: usize = acc[w0..].iter().map(|x| x.count_ones() as usize).sum();
            if let Some(limit) = abort_if_nnz_exceeds
                && row_idx.len().saturating_add(count) > limit
            {
                return None;
            }
            row_idx.reserve(count);
            for (k, &x) in acc[w0..].iter().enumerate() {
                let mut x = x;
                while x != 0 {
                    row_idx.push((w0 + k) * 64 + x.trailing_zeros() as usize);
                    x &= x - 1;
                }
            }
            col_ptr.push(row_idx.len());
        }
        row_idx.shrink_to_fit();
        Some((col_ptr, row_idx))
    }
}

/// Splits a CSC pattern into one row list per column.
pub(crate) fn csc_to_columns(col_ptr: &[usize], row_idx: &[usize]) -> Vec<Vec<usize>> {
    col_ptr
        .windows(2)
        .map(|w| row_idx[w[0]..w[1]].to_vec())
        .collect()
}

/// Same result as the pair-pushing loop (sorted distinct rows `>= j` per column,
/// same abort rule in the same column order), via [`BlockRowSets`].
fn lower_cooccurrence_bitset<'a>(
    eq: usize,
    block_rows: impl IntoIterator<Item = &'a [usize]>,
    abort_if_nnz_exceeds: Option<usize>,
) -> Option<Vec<Vec<usize>>> {
    let mut builder = BlockRowSetsBuilder::new(eq);
    for rows in block_rows {
        builder.push_block(rows);
    }
    let (col_ptr, row_idx) = builder.finish()?.lower_pattern(&[], abort_if_nnz_exceeds)?;
    Some(csc_to_columns(&col_ptr, &row_idx))
}

/// METIS nested-dissection ordering (`perm[new] = old`) of the graph of a
/// lower-triangle pattern (the diagonal is dropped).
fn nested_dissection(a: &SymbolicSparseColMat<usize>) -> Result<Vec<usize>> {
    let n = a.ncols();
    let col_ptr = a.col_ptr();
    let row_idx = a.row_idx();
    let mut degree = vec![0usize; n];
    for j in 0..n {
        for &r in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            if r != j {
                degree[j] += 1;
                degree[r] += 1;
            }
        }
    }
    let edges: usize = degree.iter().sum();
    if edges > i32::MAX as usize || n > i32::MAX as usize {
        return Err(Error::new("pattern too large for 32-bit METIS"));
    }
    let mut xadj = vec![0i32; n + 1];
    for j in 0..n {
        xadj[j + 1] = xadj[j] + degree[j] as i32;
    }
    let mut next: Vec<usize> = xadj[..n].iter().map(|&x| x as usize).collect();
    let mut adjncy = vec![0i32; edges];
    for j in 0..n {
        for &r in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            if r != j {
                adjncy[next[j]] = r as i32;
                next[j] += 1;
                adjncy[next[r]] = j as i32;
                next[r] += 1;
            }
        }
    }
    let mut nvtxs = n as i32;
    let mut perm = vec![0i32; n];
    let mut iperm = vec![0i32; n];
    // SAFETY: xadj/adjncy describe an n-vertex graph, perm/iperm have length n,
    // and null vertex weights and options select METIS defaults.
    let status = unsafe {
        metis_sys::METIS_NodeND(
            &mut nvtxs,
            xadj.as_mut_ptr(),
            adjncy.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            perm.as_mut_ptr(),
            iperm.as_mut_ptr(),
        )
    };
    if status != metis_sys::rstatus_et_METIS_OK {
        return Err(Error::new(format!("METIS_NodeND failed ({status})")));
    }
    Ok(perm.into_iter().map(|p| p as usize).collect())
}

/// Symbolic analysis (AMD ordering and elimination structure) of a lower-triangle
/// pattern, with the operation counts used to choose between dense and sparse
/// storage before any numeric memory is allocated.
pub(crate) struct SparseAnalysis {
    eq: usize,
    symbolic_a: SymbolicSparseColMat<usize>,
    symbolic_llt: SymbolicCholesky<usize>,
    /// Ordered by METIS nested dissection rather than AMD.
    nested_dissection: bool,
}

impl SparseAnalysis {
    pub(crate) fn new(eq: usize, col_rows: &[Vec<usize>]) -> Result<Self> {
        if eq == 0 || col_rows.len() != eq {
            return Err(Error::new("invalid sparse Schur dimensions"));
        }
        let mut col_ptr = Vec::with_capacity(eq + 1);
        col_ptr.push(0usize);
        let mut total_nnz = 0usize;
        for rows in col_rows {
            total_nnz = total_nnz
                .checked_add(rows.len())
                .ok_or_else(|| Error::new("sparse Schur nnz overflow"))?;
            col_ptr.push(total_nnz);
        }
        let mut row_idx = Vec::new();
        row_idx
            .try_reserve_exact(total_nnz)
            .map_err(|_| Error::new("cannot allocate sparse Schur indices"))?;
        for rows in col_rows {
            row_idx.extend_from_slice(rows);
        }
        Self::from_lower_csc(eq, col_ptr, row_idx)
    }

    /// Same as [`Self::new`] from a CSC lower pattern, without copying it.
    pub(crate) fn from_lower_csc(
        eq: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
    ) -> Result<Self> {
        if eq == 0 || col_ptr.len() != eq + 1 || col_ptr[eq] != row_idx.len() {
            return Err(Error::new("invalid sparse Schur dimensions"));
        }
        for j in 0..eq {
            let rows = &row_idx[col_ptr[j]..col_ptr[j + 1]];
            let mut prev = None;
            let mut has_diag = false;
            for &r in rows {
                if r < j || r >= eq {
                    return Err(Error::new("sparse Schur row index out of lower triangle"));
                }
                if let Some(p) = prev
                    && r <= p
                {
                    return Err(Error::new(
                        "sparse Schur column rows must be strictly sorted",
                    ));
                }
                if r == j {
                    has_diag = true;
                }
                prev = Some(r);
            }
            if !has_diag {
                return Err(Error::new("sparse Schur column missing diagonal entry"));
            }
        }
        let symbolic_a = SymbolicSparseColMat::new_checked(eq, eq, col_ptr, None, row_idx);
        let symbolic_llt = factorize_symbolic_cholesky(
            symbolic_a.as_ref(),
            Side::Lower,
            Default::default(),
            Default::default(),
        )
        .map_err(|e| Error::new(format!("sparse Schur symbolic Cholesky failed: {e:?}")))?;
        Ok(Self {
            eq,
            symbolic_a,
            symbolic_llt,
            nested_dissection: false,
        })
    }

    /// The same pattern ordered by METIS nested dissection instead of AMD.
    pub(crate) fn with_nested_dissection(&self) -> Result<Self> {
        let perm = nested_dissection(&self.symbolic_a)?;
        let inverse = {
            let mut inv = vec![0usize; self.eq];
            for (new, &old) in perm.iter().enumerate() {
                inv[old] = new;
            }
            inv
        };
        let ordering = colmat::sparse::linalg::cholesky::SymmetricOrdering::Custom(
            colmat::perm::PermRef::new_checked(&perm, &inverse, self.eq),
        );
        let symbolic_llt = factorize_symbolic_cholesky(
            self.symbolic_a.as_ref(),
            Side::Lower,
            ordering,
            Default::default(),
        )
        .map_err(|e| Error::new(format!("sparse Schur symbolic Cholesky failed: {e:?}")))?;
        Ok(Self {
            eq: self.eq,
            symbolic_a: self.symbolic_a.clone(),
            symbolic_llt,
            nested_dissection: true,
        })
    }

    /// Stored entries of the lower-triangle pattern.
    pub(crate) fn nnz_a(&self) -> usize {
        self.symbolic_a.row_idx().len()
    }

    /// Stored entries of the Cholesky factor (supernodal storage counts the
    /// full diagonal blocks).
    pub(crate) fn nnz_l(&self) -> usize {
        self.symbolic_llt.len_val()
    }

    /// Factorization flops, `sum_j c_j^2` over the column counts `c_j` of L
    /// (`m^3 / 3` for a dense matrix).
    pub(crate) fn factor_flops(&self) -> f64 {
        let mut flops = 0.0;
        match self.symbolic_llt.raw() {
            SymbolicCholeskyRaw::Simplicial(s) => {
                for w in s.col_ptr().windows(2) {
                    let c = (w[1] - w[0]) as f64;
                    flops += c * c;
                }
            }
            SymbolicCholeskyRaw::Supernodal(s) => {
                for k in 0..s.n_supernodes() {
                    let ncols = s.supernode_end()[k] - s.supernode_begin()[k];
                    let below = s.supernode(k).pattern().len();
                    for i in 0..ncols {
                        let c = (ncols - i + below) as f64;
                        flops += c * c;
                    }
                }
            }
        }
        flops
    }

    /// Nonzeros of L in the triangular solves (column counts, not padded blocks).
    pub(crate) fn solve_nnz(&self) -> f64 {
        match self.symbolic_llt.raw() {
            SymbolicCholeskyRaw::Simplicial(s) => s.len_val() as f64,
            SymbolicCholeskyRaw::Supernodal(s) => {
                let mut nnz = 0.0;
                for k in 0..s.n_supernodes() {
                    let ncols = s.supernode_end()[k] - s.supernode_begin()[k];
                    let below = s.supernode(k).pattern().len();
                    nnz += (ncols * (ncols + 1) / 2 + ncols * below) as f64;
                }
                nnz
            }
        }
    }
}

/// `HF_TREE=0` keeps colmat's sequential supernodal factor.
pub(crate) fn tree_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HF_TREE").is_none_or(|v| v != "0"))
}

/// With the tree factor, single-RHS solves use the tree-parallel solve with
/// the pipelined dense root. `HF_TREE_SOLVE=0` keeps colmat's serial solve.
fn tree_solve_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HF_TREE_SOLVE").is_none_or(|v| v != "0"))
}

/// Reusable sparse lower-triangle CSC buffer paired with its AMD-ordered Cholesky factor.
pub(crate) struct SparseSchurSolver {
    eq: usize,
    symbolic_a: SymbolicSparseColMat<usize>,
    values: Vec<f64>,
    symbolic_llt: SymbolicCholesky<usize>,
    numeric: Vec<f64>,
    factor_scratch: MemBuffer,
    solve_scratch: Mutex<MemBuffer>,
    col_buf: Vec<f64>,
    factored: bool,
    threads: usize,
    /// Tree-parallel numeric factor plan for the current thread count.
    tree: Option<crate::schur_tree::TreePlan>,
    /// METIS-ordered factor: the tree plan measured slower than colmat's
    /// team factor on these (pw_P2_n, pj_P2 on a Xeon w9-3595X), so it is not used.
    nested_dissection: bool,
}

impl SparseSchurSolver {
    /// Analyzes the lower-triangle sparsity pattern and pre-allocates numeric storage.
    ///
    /// Returns an error if the sparse matrix plus Cholesky factor would exceed
    /// `max_bytes`.
    pub(crate) fn try_new(
        eq: usize,
        col_rows: &[Vec<usize>],
        max_bytes: usize,
        threads: usize,
    ) -> Result<Self> {
        Self::from_analysis(SparseAnalysis::new(eq, col_rows)?, max_bytes)?.with_threads(threads)
    }

    /// Thread budget for `assemble` and `factorize` (upstream rule: one thread
    /// below 128 rows, a team for factors with at least 100k entries).
    pub(crate) fn with_threads(mut self, threads: usize) -> Result<Self> {
        self.threads = if self.eq >= 128 {
            crate::parallel::worker_count(threads)
        } else {
            1
        };
        if self.threads > 1 && self.numeric.len() >= 100_000 {
            let req = self.symbolic_llt.factorize_numeric_llt_scratch::<f64>(
                colmat::ParShape::team(self.threads),
                Default::default(),
            );
            self.factor_scratch = MemBuffer::try_new(req)
                .map_err(|_| Error::new("cannot allocate sparse Schur factor scratch"))?;
        }
        Ok(self)
    }

    /// Allocates numeric storage for an analyzed pattern under `max_bytes`.
    pub(crate) fn from_analysis(analysis: SparseAnalysis, max_bytes: usize) -> Result<Self> {
        let SparseAnalysis {
            eq,
            symbolic_a,
            symbolic_llt,
            nested_dissection,
        } = analysis;
        let total_nnz = symbolic_a.row_idx().len();
        let len_val = symbolic_llt.len_val();
        let required_bytes = total_nnz
            .checked_add(len_val)
            .and_then(|entries| entries.checked_mul(size_of::<f64>()))
            .ok_or_else(|| Error::new("sparse Schur memory size overflow"))?;
        if required_bytes > max_bytes {
            return Err(Error::new(format!(
                "sparse Schur factor requires {required_bytes} bytes, exceeding guard {max_bytes}"
            )));
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(total_nnz)
            .map_err(|_| Error::new("cannot allocate sparse Schur values"))?;
        values.resize(total_nnz, 0.0);

        let mut numeric = Vec::new();
        numeric
            .try_reserve_exact(len_val)
            .map_err(|_| Error::new("cannot allocate sparse Schur factor"))?;
        numeric.resize(len_val, 0.0);

        let factor_req =
            symbolic_llt.factorize_numeric_llt_scratch::<f64>(Par::Seq.shape(), Default::default());
        let factor_scratch = MemBuffer::try_new(factor_req)
            .map_err(|_| Error::new("cannot allocate sparse Schur factor scratch"))?;
        let solve_req = symbolic_llt.solve_in_place_scratch::<f64>(1, Par::Seq.shape());
        let solve_scratch = MemBuffer::try_new(solve_req)
            .map_err(|_| Error::new("cannot allocate sparse Schur solve scratch"))?;
        Ok(Self {
            eq,
            symbolic_a,
            values,
            symbolic_llt,
            numeric,
            factor_scratch,
            solve_scratch: Mutex::new(solve_scratch),
            col_buf: vec![0.0; eq],
            factored: false,
            threads: 1,
            tree: None,
            nested_dissection,
        })
    }

    /// Pattern and mutable values together, for column-parallel assembly.
    pub(crate) fn pattern_and_values_mut(&mut self) -> (&[usize], &[usize], &mut [f64]) {
        self.factored = false;
        (
            self.symbolic_a.col_ptr(),
            self.symbolic_a.row_idx(),
            &mut self.values,
        )
    }

    /// `out = A x` for the symmetric matrix whose lower triangle is stored.
    pub(crate) fn sym_matvec(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        let col_ptr = self.symbolic_a.col_ptr();
        let row_idx = self.symbolic_a.row_idx();
        for j in 0..self.eq {
            let xj = x[j];
            let mut acc = 0.0;
            for t in col_ptr[j]..col_ptr[j + 1] {
                let (i, a) = (row_idx[t], self.values[t]);
                if i == j {
                    acc += a * xj;
                } else {
                    out[i] += a * xj;
                    acc += a * x[i];
                }
            }
            out[j] += acc;
        }
    }

    /// Current diagonal entry `(j, j)` of the assembled matrix.
    pub(crate) fn diag(&self, j: usize) -> f64 {
        self.values[self.symbolic_a.col_ptr()[j]]
    }

    /// Scales the assembled matrix symmetrically, `A <- diag(s) A diag(s)`.
    pub(crate) fn scale_symmetric(&mut self, s: &[f64], threads: usize) {
        self.factored = false;
        let col_ptr = self.symbolic_a.col_ptr();
        let row_idx = self.symbolic_a.row_idx();
        // Value ranges cut across columns; each entry gets the same product.
        crate::parallel::for_chunks_mut(&mut self.values, threads, |off, vals| {
            let end = off + vals.len();
            let mut j = col_ptr.partition_point(|&p| p <= off) - 1;
            let mut t = off;
            while t < end {
                let stop = col_ptr[j + 1].min(end);
                let sj = s[j];
                for tt in t..stop {
                    vals[tt - off] *= s[row_idx[tt]] * sj;
                }
                t = stop;
                j += 1;
            }
        });
    }

    /// Numeric LLT (thread team of `threads` members for the dense supernode
    /// kernels). Returns `Ok(Ok(small))` with the original indices of pivots
    /// `<= eps` (`L_pp^2 <= eps`), or `Ok(Err(p))` when pivot `p` (original
    /// index) is not positive.
    ///
    /// colmat's dynamic pivot regularization is not used: in colmat 0.34 a
    /// replaced pivot keeps `d_p / sqrt(delta)` on the diagonal of L while the
    /// column below is scaled by `1 / sqrt(delta)`, and the supernodal kernel
    /// then solves the block below the diagonal against that inconsistent L.
    pub(crate) fn factorize_checked(
        &mut self,
        threads: usize,
        eps: f64,
    ) -> Result<std::result::Result<Vec<usize>, usize>> {
        self.factored = false;
        if !crate::parallel::all_finite(&self.values, threads) {
            return Err(Error::new("sparse Schur matrix must be finite"));
        }
        if threads > 1 && tree_enabled() && !self.nested_dissection {
            if self.tree.as_ref().is_none_or(|t| t.threads != threads) {
                self.tree =
                    crate::schur_tree::TreePlan::new(&self.symbolic_a, &self.symbolic_llt, threads);
            }
        } else {
            self.tree = None;
        }
        let mat = SparseColMatRef::new(self.symbolic_a.as_ref(), &self.values);
        let symbolic = &self.symbolic_llt;
        let numeric = &mut self.numeric;
        let factor_scratch = &mut self.factor_scratch;
        let large = numeric.len() >= 100_000;
        let outcome = if let Some(tree) = &self.tree {
            tree.factor(&self.values, numeric)
                .map_err(|index| LltError::NonPositivePivot { index })
        } else {
            crate::parallel::with_par(threads, large, |par| {
                let mut team_mem;
                let stack = if matches!(par, Par::Seq) {
                    MemStack::new(factor_scratch)
                } else {
                    let req = symbolic
                        .factorize_numeric_llt_scratch::<f64>(par.shape(), Default::default());
                    team_mem = MemBuffer::try_new(req)
                        .map_err(|_| Error::new("cannot allocate sparse Schur factor scratch"))?;
                    MemStack::new(&mut team_mem)
                };
                Ok::<_, Error>(
                    symbolic
                        .factorize_numeric_llt::<f64>(
                            numeric,
                            mat,
                            Side::Lower,
                            Default::default(),
                            par,
                            stack,
                            Default::default(),
                        )
                        .map(|_| ()),
                )
            })?
        };
        let to_original = |p: usize| match self.symbolic_llt.perm() {
            Some(perm) => perm.arrays().0[p],
            None => p,
        };
        if let Err(LltError::NonPositivePivot { index }) = outcome {
            return Ok(Err(to_original(index)));
        }
        if !crate::parallel::all_finite(&self.numeric, threads) {
            return Err(Error::new("sparse Schur Cholesky factor must be finite"));
        }
        let small = self.pivots_at_most(eps);
        self.factored = true;
        Ok(Ok(small))
    }

    /// Original indices of the pivots with `L_pp^2 <= eps` in the current
    /// numeric factor.
    pub(crate) fn pivots_at_most(&self, eps: f64) -> Vec<usize> {
        let cut = eps.sqrt();
        let to_original = |p: usize| match self.symbolic_llt.perm() {
            Some(perm) => perm.arrays().0[p],
            None => p,
        };
        let mut small = Vec::new();
        match self.symbolic_llt.raw() {
            SymbolicCholeskyRaw::Simplicial(sym) => {
                let (cp, ri) = (sym.col_ptr(), sym.row_idx());
                for jp in 0..self.eq {
                    if let Some(t) = (cp[jp]..cp[jp + 1]).find(|&t| ri[t] == jp)
                        && self.numeric[t] <= cut
                    {
                        small.push(to_original(jp));
                    }
                }
            }
            SymbolicCholeskyRaw::Supernodal(sym) => {
                for k in 0..sym.n_supernodes() {
                    let start = sym.supernode_begin()[k];
                    let ncols = sym.supernode_end()[k] - start;
                    let nrows = ncols + sym.supernode(k).pattern().len();
                    let base = sym.col_ptr_for_val()[k];
                    // Supernode values are column-major `nrows x ncols`.
                    debug_assert_eq!(sym.col_ptr_for_val()[k + 1] - base, nrows * ncols);
                    for i in 0..ncols {
                        if self.numeric[base + i * nrows + i] <= cut {
                            small.push(to_original(start + i));
                        }
                    }
                }
            }
        }
        small
    }

    /// Solves for every column of `rhs` (`eq x k`) at once, with a thread team.
    pub(crate) fn solve_many_in_place(&self, rhs: &mut Matrix, threads: usize) -> Result<()> {
        if !self.factored {
            return Err(Error::new("missing sparse Schur Cholesky factor"));
        }
        if rhs.nrows() != self.eq {
            return Err(Error::new("sparse Schur solve dimension mismatch"));
        }
        if rhs.ncols() == 0 {
            return Ok(());
        }
        // Independent serial solves on column chunks: colmat's team-parallel
        // multi-RHS solve measured slow and erratic here.
        let k = rhs.ncols();
        let llt = LltRef::new(&self.symbolic_llt, &self.numeric);
        let workers = threads.max(1).min(k);
        let chunk = k.div_ceil(workers);
        let solve = |mut block: colmat::MatMut<'_, f64>| -> Result<()> {
            let req = self
                .symbolic_llt
                .solve_in_place_scratch::<f64>(block.ncols(), Par::Seq.shape());
            let mut mem = MemBuffer::try_new(req)
                .map_err(|_| Error::new("cannot allocate sparse Schur solve scratch"))?;
            llt.solve_in_place_with_conj(
                Conj::No,
                block.as_mut(),
                Par::Seq,
                MemStack::new(&mut mem),
            );
            Ok(())
        };
        if workers == 1 {
            solve(rhs.as_mut())?;
        } else {
            let mut blocks = Vec::with_capacity(workers);
            let mut rest = rhs.as_mut();
            while rest.ncols() > 0 {
                let take = chunk.min(rest.ncols());
                let (left, right) = rest.split_at_col_mut(take);
                blocks.push(left);
                rest = right;
            }
            std::thread::scope(|scope| {
                let handles: Vec<_> = blocks
                    .into_iter()
                    .map(|b| scope.spawn(|| solve(b)))
                    .collect();
                handles
                    .into_iter()
                    .try_for_each(|h| h.join().expect("sparse Schur solve worker panicked"))
            })?;
        }
        check_finite(rhs)
    }

    pub(crate) fn nnz_l(&self) -> usize {
        self.symbolic_llt.len_val()
    }

    /// Frees the numeric storage (values, factor, scratch, tree plan); the
    /// symbolic analysis stays. For a solve that has moved to dense storage
    /// for good: the solver must not be assembled or factored again.
    pub(crate) fn release_numeric(&mut self) {
        self.values = Vec::new();
        self.numeric = Vec::new();
        self.factor_scratch = MemBuffer::new(StackReq::EMPTY);
        self.solve_scratch = Mutex::new(MemBuffer::new(StackReq::EMPTY));
        self.col_buf = Vec::new();
        self.tree = None;
        self.factored = false;
    }

    pub(crate) fn is_factored(&self) -> bool {
        self.factored
    }

    pub(crate) fn clear_values(&mut self) {
        self.factored = false;
        self.values.fill(0.0);
    }

    pub(crate) fn invalidate(&mut self) {
        self.factored = false;
    }

    pub(crate) fn add_diag(&mut self, row: usize, value: f64) {
        let start = self.symbolic_a.col_ptr()[row];
        debug_assert_eq!(self.symbolic_a.row_idx()[start], row);
        self.values[start] += value;
    }

    /// Invokes `f` with a zeroed scratch column of length `eq`, then scatters the
    /// entries in `col`'s sparsity pattern into the sparse matrix and re-zeros them.
    ///
    /// Callers must only write into rows present in `col`'s sparsity pattern (in
    /// particular `r >= col` within the block co-occurrence graph).
    #[cfg(test)]
    pub(crate) fn with_col(&mut self, col: usize, f: impl FnOnce(&mut [f64])) {
        f(&mut self.col_buf);
        let start = self.symbolic_a.col_ptr()[col];
        let end = self.symbolic_a.col_ptr()[col + 1];
        let row_idx = &self.symbolic_a.row_idx()[start..end];
        let vals = &mut self.values[start..end];
        for (dst, &r) in vals.iter_mut().zip(row_idx) {
            let v = self.col_buf[r];
            if v != 0.0 {
                *dst += v;
                self.col_buf[r] = 0.0;
            }
        }
    }

    /// Adds a single `(row, col)` contribution into the lower triangle (`row >= col`).
    #[cfg(test)]
    pub(crate) fn add_entry(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        let (r, c) = if row >= col { (row, col) } else { (col, row) };
        let start = self.symbolic_a.col_ptr()[c];
        let end = self.symbolic_a.col_ptr()[c + 1];
        let rows = &self.symbolic_a.row_idx()[start..end];
        let pos = rows
            .binary_search(&r)
            .map_err(|_| Error::new("sparse Schur entry outside symbolic pattern"))?;
        let sum = self.values[start + pos] + value;
        if !sum.is_finite() {
            return Err(Error::new("nonfinite sparse Schur contraction"));
        }
        self.values[start + pos] = sum;
        Ok(())
    }

    /// Each worker scatters into its own CSC columns. The symbolic pattern
    /// and order of block contributions within each column stay fixed.
    pub(crate) fn assemble(
        &mut self,
        fill: impl Fn(SparseColumns<'_>) -> Result<()> + Sync,
    ) -> Result<()> {
        self.clear_values();
        let ptr = self.symbolic_a.col_ptr();
        let rows = self.symbolic_a.row_idx();
        let eq = self.eq;
        if self.threads <= 1 {
            return fill(SparseColumns {
                first: 0,
                ptr,
                rows,
                values: &mut self.values,
                buf: &mut self.col_buf,
            });
        }
        let width = eq.div_ceil(self.threads);
        std::thread::scope(|scope| {
            let mut values = self.values.as_mut_slice();
            let mut jobs = Vec::new();
            for first in (0..eq).step_by(width) {
                let end = eq.min(first + width);
                let chunk = values.split_off_mut(..ptr[end] - ptr[first]).unwrap();
                let fill = &fill;
                jobs.push(scope.spawn(move || {
                    fill(SparseColumns {
                        first,
                        ptr: &ptr[first..=end],
                        rows,
                        values: chunk,
                        buf: &mut vec![0.; eq],
                    })
                }));
            }
            for job in jobs {
                job.join().unwrap()?;
            }
            Ok(())
        })
    }

    pub(crate) fn factorize(&mut self) -> Result<()> {
        self.factored = false;
        finite(&self.values, "sparse Schur matrix")?;
        let mat = SparseColMatRef::new(self.symbolic_a.as_ref(), &self.values);
        crate::parallel::with_par(self.threads, self.numeric.len() >= 100_000, |par| {
            self.symbolic_llt
                .factorize_numeric_llt::<f64>(
                    &mut self.numeric,
                    mat,
                    Side::Lower,
                    Default::default(),
                    par,
                    MemStack::new(&mut self.factor_scratch),
                    Default::default(),
                )
                .map(|_| ())
        })
        .map_err(|e| Error::new(format!("sparse Schur Cholesky failed: {e:?}")))?;
        finite(&self.numeric, "sparse Schur Cholesky factor")?;
        self.factored = true;
        Ok(())
    }

    pub(crate) fn solve_in_place(&self, rhs: &mut Matrix) -> Result<()> {
        if !self.factored {
            return Err(Error::new("missing sparse Schur Cholesky factor"));
        }
        if rhs.nrows() != self.eq || rhs.ncols() != 1 {
            return Err(Error::new("sparse Schur solve dimension mismatch"));
        }
        check_finite(rhs)?;
        if let Some(tree) = self.tree.as_ref().filter(|_| tree_solve_enabled()) {
            tree.solve(&self.numeric, rhs.col_as_slice_mut(0));
            return check_finite(rhs);
        }
        let mut scratch = self
            .solve_scratch
            .lock()
            .map_err(|_| Error::new("sparse Schur scratch lock poisoned"))?;
        LltRef::new(&self.symbolic_llt, &self.numeric).solve_in_place_with_conj(
            Conj::No,
            rhs.as_mut(),
            Par::Seq,
            MemStack::new(&mut scratch),
        );
        check_finite(rhs)
    }
}

pub(crate) struct SparseColumns<'a> {
    first: usize,
    ptr: &'a [usize],
    rows: &'a [usize],
    values: &'a mut [f64],
    buf: &'a mut [f64],
}

impl SparseColumns<'_> {
    pub(crate) fn range(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.ptr.len() - 1
    }

    pub(crate) fn add_diag(&mut self, col: usize, value: f64) {
        if self.range().contains(&col) {
            let start = self.ptr[col - self.first];
            debug_assert_eq!(self.rows[start], col);
            self.values[start - self.ptr[0]] += value;
        }
    }

    /// The callback writes the column at global row indices. Only its
    /// symbolic entries need to be scattered and cleared.
    pub(crate) fn with_col(&mut self, col: usize, f: impl FnOnce(&mut [f64])) {
        if !self.range().contains(&col) {
            return;
        }
        let j = col - self.first;
        let start = self.ptr[j];
        let end = self.ptr[j + 1];
        f(self.buf);
        let vals = &mut self.values[start - self.ptr[0]..end - self.ptr[0]];
        for (dst, &row) in vals.iter_mut().zip(&self.rows[start..end]) {
            *dst += std::mem::take(&mut self.buf[row]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SpdFactor;

    #[test]
    fn nested_dissection_ordering_solves_like_amd() {
        // 2-D 5-point grid Laplacian plus a shift: nested dissection's home ground.
        let side = 24usize;
        let n = side * side;
        let col_rows: Vec<Vec<usize>> = (0..n)
            .map(|j| {
                let mut rows = vec![j];
                if j % side + 1 < side {
                    rows.push(j + 1);
                }
                if j + side < n {
                    rows.push(j + side);
                }
                rows
            })
            .collect();
        let amd = SparseAnalysis::new(n, &col_rows).unwrap();
        let nd = amd.with_nested_dissection().unwrap();
        assert_eq!(nd.nnz_a(), amd.nnz_a());
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();
        let mut solutions = Vec::new();
        for analysis in [amd, nd] {
            let mut solver = SparseSchurSolver::from_analysis(analysis, 1 << 30).unwrap();
            let (col_ptr, row_idx, values) = solver.pattern_and_values_mut();
            for j in 0..n {
                for t in col_ptr[j]..col_ptr[j + 1] {
                    values[t] = if row_idx[t] == j { 4.5 } else { -1.0 };
                }
            }
            solver.factorize().unwrap();
            let mut x = Matrix::from_fn(n, 1, |i, _| rhs[i]);
            solver.solve_in_place(&mut x).unwrap();
            solutions.push(x);
        }
        let diff = (0..n)
            .map(|i| (solutions[0][(i, 0)] - solutions[1][(i, 0)]).abs())
            .fold(0.0, f64::max);
        assert!(diff < 1e-12, "{diff}");
    }

    #[test]
    fn sparse_schur_matches_dense_factor_on_banded_spd_and_rejects_indefinite() {
        let eq = 24;
        // Overlapping 4-row cliques forming a banded SPD matrix.
        let cliques: Vec<Vec<usize>> = (0..eq - 3).map(|i| vec![i, i + 1, i + 2, i + 3]).collect();
        let col_rows =
            lower_cooccurrence_from_blocks(eq, cliques.iter().map(Vec::as_slice), None).unwrap();
        let mut sparse = SparseSchurSolver::try_new(eq, &col_rows, 1024 * 1024, 1).unwrap();
        assert!(sparse.nnz_l() < eq * (eq + 1) / 2);

        let mut dense = Matrix::zeros(eq, eq);
        sparse.clear_values();
        for (c_idx, clique) in cliques.iter().enumerate() {
            for (q, &col) in clique.iter().enumerate() {
                sparse.with_col(col, |buf| {
                    for (p, &row) in clique[q..].iter().enumerate() {
                        let v = if row == col {
                            2.5 + 0.05 * c_idx as f64
                        } else {
                            0.15 * ((p + q + c_idx) % 3) as f64 - 0.1
                        };
                        buf[row] += v;
                        dense[(row, col)] += v;
                        if row != col {
                            dense[(col, row)] += v;
                        }
                    }
                });
            }
        }
        sparse.factorize().unwrap();
        let dense_factor = SpdFactor::new(&dense).unwrap();
        let rhs_vec: Vec<f64> = (0..eq).map(|i| ((i * 7) % 13) as f64 / 4.0 - 1.5).collect();
        let expected = dense_factor.solve(&rhs_vec).unwrap();
        let mut rhs = Matrix::from_fn(eq, 1, |i, _| rhs_vec[i]);
        sparse.solve_in_place(&mut rhs).unwrap();
        for i in 0..eq {
            assert!(
                (rhs[(i, 0)] - expected[i]).abs() < 1e-12,
                "mismatch at {i}: {} vs {}",
                rhs[(i, 0)],
                expected[i]
            );
        }

        // Non-SPD matrix fails cleanly and invalidates the solver.
        sparse.clear_values();
        sparse.add_diag(0, -1.0);
        assert!(sparse.factorize().is_err());
        assert!(sparse.solve_in_place(&mut rhs).is_err());
    }
}

#[cfg(test)]
mod tree_tests {
    use super::*;

    /// Grid Laplacian plus random couplings: big enough for a supernodal factor.
    fn grid(k: usize, shift: f64) -> (Vec<Vec<usize>>, Vec<Vec<f64>>) {
        let n = k * k;
        let mut state = 0x853c49e6748fea9bu64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut cols: Vec<std::collections::BTreeMap<usize, f64>> = vec![Default::default(); n];
        #[allow(clippy::needless_range_loop)] // the index is also used as a value
        for i in 0..n {
            let (x, y) = (i % k, i / k);
            if x + 1 < k {
                cols[i].insert(i + 1, -1.0);
            }
            if y + 1 < k {
                cols[i].insert(i + k, -1.0);
            }
            for _ in 0..2 {
                let j = (next() % n as u64) as usize;
                if j > i {
                    cols[i].insert(j, -0.5 * ((next() % 1000) as f64 / 1000.0));
                }
            }
        }
        let mut rowsum = vec![0.0; n];
        for (i, c) in cols.iter().enumerate() {
            for (&j, &v) in c {
                rowsum[i] += v.abs();
                rowsum[j] += v.abs();
            }
        }
        let mut rows = Vec::with_capacity(n);
        let mut vals = Vec::with_capacity(n);
        for (i, c) in cols.into_iter().enumerate() {
            let mut r = vec![i];
            let mut v = vec![rowsum[i] + shift];
            for (j, x) in c {
                r.push(j);
                v.push(x);
            }
            rows.push(r);
            vals.push(v);
        }
        (rows, vals)
    }

    fn load(s: &mut SparseSchurSolver, vals: &[Vec<f64>]) {
        let (_, _, values) = s.pattern_and_values_mut();
        let flat: Vec<f64> = vals.iter().flatten().copied().collect();
        values.copy_from_slice(&flat);
    }

    #[test]
    fn tree_factor_matches_colmat() {
        let (rows, vals) = grid(60, 0.5);
        let mut s = SparseSchurSolver::try_new(rows.len(), &rows, 1 << 30, 1).unwrap();
        assert!(matches!(
            s.symbolic_llt.raw(),
            SymbolicCholeskyRaw::Supernodal(_)
        ));
        load(&mut s, &vals);
        assert!(s.factorize_checked(1, 0.0).unwrap().is_ok());
        let reference = s.numeric.clone();
        for threads in [2, 4, 16] {
            load(&mut s, &vals);
            assert!(s.factorize_checked(threads, 0.0).unwrap().is_ok());
            assert!(s.tree.is_some());
            let scale = reference.iter().fold(0.0f64, |a, &x| a.max(x.abs()));
            let err = reference
                .iter()
                .zip(&s.numeric)
                .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
            assert!(err <= 1e-12 * scale, "threads {threads}: max diff {err}");
        }
        // Solves: the tree solve agrees with colmat's on the same factor and
        // repeats bitwise (called directly; it is off by default).
        let n = rows.len();
        let b = Matrix::from_fn(n, 1, |i, _| ((i * 37 + 11) % 101) as f64 / 50.0 - 1.0);
        for threads in [2, 5, 16] {
            load(&mut s, &vals);
            assert!(s.factorize_checked(threads, 0.0).unwrap().is_ok());
            let tree = s.tree.as_ref().unwrap();
            // The root is wide enough for the pipelined solves.
            assert!(tree.widest_top() >= 512);
            let mut x = b.clone();
            tree.solve(&s.numeric, x.col_as_slice_mut(0));
            let mut again = b.clone();
            tree.solve(&s.numeric, again.col_as_slice_mut(0));
            assert_eq!(x.col_as_slice(0), again.col_as_slice(0));
            let tree = s.tree.take();
            let mut reference = b.clone();
            s.solve_in_place(&mut reference).unwrap();
            s.tree = tree;
            let scale = reference
                .col_as_slice(0)
                .iter()
                .fold(0.0f64, |a, &v| a.max(v.abs()));
            let err = reference
                .col_as_slice(0)
                .iter()
                .zip(x.col_as_slice(0))
                .fold(0.0f64, |a, (p, q)| a.max((p - q).abs()));
            assert!(err <= 1e-11 * scale, "threads {threads}: solve diff {err}");
            // Every supernode pipelined, with narrow panels, so that panels
            // outnumber workers and supernodes have rows below.
            for nb in [1, 3, 8, 64] {
                s.tree.as_mut().unwrap().pipeline_all(nb);
                let mut y = b.clone();
                let tree = s.tree.as_ref().unwrap();
                tree.solve(&s.numeric, y.col_as_slice_mut(0));
                let err = reference
                    .col_as_slice(0)
                    .iter()
                    .zip(y.col_as_slice(0))
                    .fold(0.0f64, |a, (p, q)| a.max((p - q).abs()));
                assert!(
                    err <= 1e-11 * scale,
                    "threads {threads}, nb {nb}: solve diff {err}"
                );
            }
            s.tree = None;
        }
        // An indefinite matrix: both report the same pivot.
        let (rows, mut vals) = grid(60, 0.5);
        vals[1234][0] = -5.0;
        load(&mut s, &vals);
        let serial = s.factorize_checked(1, 0.0).unwrap();
        assert!(serial.is_err());
        for threads in [3, 16] {
            load(&mut s, &vals);
            assert_eq!(s.factorize_checked(threads, 0.0).unwrap(), serial);
        }
        let _ = rows;
    }
}
