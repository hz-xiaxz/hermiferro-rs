//! Sparse symmetric positive-definite Schur solver backed by `colmat::sparse` Cholesky.
//!
//! Uses AMD fill-reducing symbolic analysis cached once per problem, with
//! pre-allocated numeric factor and scratch buffers reused across IPM iterations.
use crate::linalg::{Matrix, check_finite};
use crate::{Error, Result, finite};
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::sparse::linalg::cholesky::{LltRef, SymbolicCholesky, factorize_symbolic_cholesky};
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

/// Same result as the pair-pushing loop (sorted distinct rows `>= j` per column,
/// same abort rule in the same column order), from a bitset union per column:
/// column j is the union of the row sets of the blocks that contain row j.
fn lower_cooccurrence_bitset<'a>(
    eq: usize,
    block_rows: impl IntoIterator<Item = &'a [usize]>,
    abort_if_nnz_exceeds: Option<usize>,
) -> Option<Vec<Vec<usize>>> {
    let words = eq.div_ceil(64);
    let blocks: Vec<&[usize]> = block_rows.into_iter().collect();
    // bitset per block, and the blocks containing each row
    let mut bits = vec![0u64; blocks.len() * words];
    let mut per_row: Vec<Vec<u32>> = vec![Vec::new(); eq];
    for (b, rows) in blocks.iter().enumerate() {
        let w = &mut bits[b * words..(b + 1) * words];
        for &r in rows.iter() {
            w[r / 64] |= 1u64 << (r % 64);
            per_row[r].push(b as u32);
        }
    }
    let mut acc = vec![0u64; words];
    let mut cols = Vec::with_capacity(eq);
    let mut total_nnz = 0usize;
    for j in 0..eq {
        let w0 = j / 64;
        acc[w0..].fill(0);
        acc[w0] |= 1u64 << (j % 64);
        for &b in &per_row[j] {
            let src = &bits[b as usize * words..(b as usize + 1) * words];
            for (d, s) in acc[w0..].iter_mut().zip(&src[w0..]) {
                *d |= *s;
            }
        }
        acc[w0] &= !0u64 << (j % 64);
        let count: usize = acc[w0..].iter().map(|x| x.count_ones() as usize).sum();
        total_nnz = total_nnz.saturating_add(count);
        if let Some(limit) = abort_if_nnz_exceeds
            && total_nnz > limit
        {
            return None;
        }
        let mut col = Vec::with_capacity(count);
        for (k, &x) in acc[w0..].iter().enumerate() {
            let mut x = x;
            while x != 0 {
                col.push((w0 + k) * 64 + x.trailing_zeros() as usize);
                x &= x - 1;
            }
        }
        cols.push(col);
    }
    Some(cols)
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
}

impl SparseSchurSolver {
    /// Analyzes the lower-triangle sparsity pattern and pre-allocates numeric storage.
    ///
    /// Returns an error if the sparse matrix plus Cholesky factor would exceed
    /// `max_bytes`.
    pub(crate) fn try_new(eq: usize, col_rows: &[Vec<usize>], max_bytes: usize) -> Result<Self> {
        if eq == 0 || col_rows.len() != eq {
            return Err(Error::new("invalid sparse Schur dimensions"));
        }
        let mut col_ptr = Vec::with_capacity(eq + 1);
        col_ptr.push(0usize);
        let mut total_nnz = 0usize;
        for (j, rows) in col_rows.iter().enumerate() {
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
        let symbolic_a = SymbolicSparseColMat::new_checked(eq, eq, col_ptr, None, row_idx);
        let symbolic_llt = factorize_symbolic_cholesky(
            symbolic_a.as_ref(),
            Side::Lower,
            Default::default(),
            Default::default(),
        )
        .map_err(|e| Error::new(format!("sparse Schur symbolic Cholesky failed: {e:?}")))?;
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
        })
    }

    pub(crate) fn nnz_l(&self) -> usize {
        self.numeric.len()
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

    pub(crate) fn factorize(&mut self) -> Result<()> {
        self.factored = false;
        finite(&self.values, "sparse Schur matrix")?;
        let mat = SparseColMatRef::new(self.symbolic_a.as_ref(), &self.values);
        self.symbolic_llt
            .factorize_numeric_llt::<f64>(
                &mut self.numeric,
                mat,
                Side::Lower,
                Default::default(),
                Par::Seq,
                MemStack::new(&mut self.factor_scratch),
                Default::default(),
            )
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::SpdFactor;

    #[test]
    fn sparse_schur_matches_dense_factor_on_banded_spd_and_rejects_indefinite() {
        let eq = 24;
        // Overlapping 4-row cliques forming a banded SPD matrix.
        let cliques: Vec<Vec<usize>> = (0..eq - 3).map(|i| vec![i, i + 1, i + 2, i + 3]).collect();
        let col_rows =
            lower_cooccurrence_from_blocks(eq, cliques.iter().map(Vec::as_slice), None).unwrap();
        let mut sparse = SparseSchurSolver::try_new(eq, &col_rows, 1024 * 1024).unwrap();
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
