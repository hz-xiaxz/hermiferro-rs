//! Minimal column-major sparse `f64` matrix (`CSC`) for the native SDP IPM.

/// Compressed sparse column (CSC) matrix of `f64` values.
#[derive(Debug, Clone, PartialEq)]
pub struct CscMatrix {
    pub m: usize,
    pub n: usize,
    pub colptr: Vec<usize>,
    pub rowval: Vec<usize>,
    pub nzval: Vec<f64>,
}

impl CscMatrix {
    pub fn new(
        m: usize,
        n: usize,
        colptr: Vec<usize>,
        rowval: Vec<usize>,
        nzval: Vec<f64>,
    ) -> Self {
        debug_assert_eq!(colptr.len(), n + 1);
        debug_assert_eq!(rowval.len(), nzval.len());
        debug_assert_eq!(colptr[n], rowval.len());
        Self {
            m,
            n,
            colptr,
            rowval,
            nzval,
        }
    }

    pub(crate) fn spalloc(m: usize, n: usize, nnz: usize) -> Self {
        Self {
            m,
            n,
            colptr: vec![0; n + 1],
            rowval: vec![0; nnz],
            nzval: vec![0.0; nnz],
        }
    }

    /// Build a sorted, duplicate-summed CSC matrix from 0-based COO triplets.
    pub fn new_from_triplets(
        m: usize,
        n: usize,
        rows: Vec<usize>,
        cols: Vec<usize>,
        vals: Vec<f64>,
    ) -> Self {
        debug_assert_eq!(rows.len(), cols.len());
        debug_assert_eq!(rows.len(), vals.len());
        let mut counts = vec![0usize; n];
        for &c in &cols {
            counts[c] += 1;
        }
        let mut colptr = Vec::with_capacity(n + 1);
        colptr.push(0);
        let mut acc = 0usize;
        for &cnt in &counts {
            acc += cnt;
            colptr.push(acc);
        }
        let mut entries = vec![(0usize, 0.0f64); rows.len()];
        let mut cursor = colptr[..n].to_vec();
        for ((&r, &c), &v) in rows.iter().zip(&cols).zip(&vals) {
            let pos = cursor[c];
            entries[pos] = (r, v);
            cursor[c] = pos + 1;
        }
        let mut rowval = Vec::with_capacity(rows.len());
        let mut nzval = Vec::with_capacity(rows.len());
        let mut out_colptr = Vec::with_capacity(n + 1);
        out_colptr.push(0);
        for j in 0..n {
            let slice = &mut entries[colptr[j]..colptr[j + 1]];
            slice.sort_unstable_by_key(|&(r, _)| r);
            let mut idx = 0;
            while idx < slice.len() {
                let row = slice[idx].0;
                let mut sum = slice[idx].1;
                idx += 1;
                while idx < slice.len() && slice[idx].0 == row {
                    sum += slice[idx].1;
                    idx += 1;
                }
                rowval.push(row);
                nzval.push(sum);
            }
            out_colptr.push(rowval.len());
        }
        Self {
            m,
            n,
            colptr: out_colptr,
            rowval,
            nzval,
        }
    }

    pub(crate) fn nnz(&self) -> usize {
        self.nzval.len()
    }

    pub(crate) fn dropzeros(&mut self) -> usize {
        let mut write = 0usize;
        let mut col_start = 0usize;
        for j in 0..self.n {
            let col_end = self.colptr[j + 1];
            self.colptr[j] = write;
            for k in col_start..col_end {
                let v = self.nzval[k];
                if v != 0.0 {
                    self.rowval[write] = self.rowval[k];
                    self.nzval[write] = v;
                    write += 1;
                }
            }
            col_start = col_end;
        }
        let dropped = self.nzval.len() - write;
        self.colptr[self.n] = write;
        self.rowval.truncate(write);
        self.nzval.truncate(write);
        dropped
    }

    /// `y = alpha * A * x + beta * y`
    pub(crate) fn gemv(&self, y: &mut [f64], x: &[f64], alpha: f64, beta: f64) {
        debug_assert_eq!(y.len(), self.m);
        debug_assert_eq!(x.len(), self.n);
        if beta == 0.0 {
            y.fill(0.0);
        } else if beta != 1.0 {
            for yi in y.iter_mut() {
                *yi *= beta;
            }
        }
        for (j, &xj) in x.iter().enumerate() {
            let ax = alpha * xj;
            if ax == 0.0 {
                continue;
            }
            for k in self.colptr[j]..self.colptr[j + 1] {
                y[self.rowval[k]] += ax * self.nzval[k];
            }
        }
    }

    /// `y = alpha * A^T * x + beta * y`
    pub(crate) fn gemv_t(&self, y: &mut [f64], x: &[f64], alpha: f64, beta: f64) {
        debug_assert_eq!(y.len(), self.n);
        debug_assert_eq!(x.len(), self.m);
        for (j, yj) in y.iter_mut().enumerate() {
            let mut sum = 0.0;
            for k in self.colptr[j]..self.colptr[j + 1] {
                sum += self.nzval[k] * x[self.rowval[k]];
            }
            *yj = if beta == 0.0 {
                alpha * sum
            } else {
                alpha * sum + beta * *yj
            };
        }
    }

    /// Symmetric upper-triangular matvec: `y = alpha * sym(self) * x + beta * y`.
    /// Assumes `self` is square and stores only entries with `row <= col`.
    pub(crate) fn sym_triu_mv(&self, y: &mut [f64], x: &[f64], alpha: f64, beta: f64) {
        debug_assert_eq!(self.m, self.n);
        debug_assert_eq!(y.len(), self.n);
        debug_assert_eq!(x.len(), self.n);
        if beta == 0.0 {
            y.fill(0.0);
        } else if beta != 1.0 {
            for yi in y.iter_mut() {
                *yi *= beta;
            }
        }
        for j in 0..self.n {
            let xj = alpha * x[j];
            let mut yj_add = 0.0;
            for k in self.colptr[j]..self.colptr[j + 1] {
                let i = self.rowval[k];
                let v = self.nzval[k];
                if i == j {
                    yj_add += v * xj;
                } else {
                    debug_assert!(i < j);
                    y[i] += v * xj;
                    yj_add += alpha * v * x[i];
                }
            }
            y[j] += yj_add;
        }
    }

    /// Left-right diagonal scaling in place: `A <- diag(l) * A * diag(r)`.
    pub(crate) fn lrscale(&mut self, l: &[f64], r: &[f64]) {
        debug_assert_eq!(l.len(), self.m);
        debug_assert_eq!(r.len(), self.n);
        for (j, &rj) in r.iter().enumerate() {
            for k in self.colptr[j]..self.colptr[j + 1] {
                self.nzval[k] *= l[self.rowval[k]] * rj;
            }
        }
    }

    /// Left diagonal scaling in place: `A <- diag(l) * A`.
    pub(crate) fn lscale(&mut self, l: &[f64]) {
        debug_assert_eq!(l.len(), self.m);
        for j in 0..self.n {
            for k in self.colptr[j]..self.colptr[j + 1] {
                self.nzval[k] *= l[self.rowval[k]];
            }
        }
    }

    /// Infinity norm of each column (`out[j] = max_i |A_ij|`).
    pub(crate) fn col_norms(&self, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.n);
        for (j, slot) in out.iter_mut().enumerate() {
            let mut mx = 0.0_f64;
            for &v in &self.nzval[self.colptr[j]..self.colptr[j + 1]] {
                mx = mx.max(v.abs());
            }
            *slot = mx;
        }
    }

    /// Infinity norm of each row (`out[i] = max_j |A_ij|`).
    pub(crate) fn row_norms(&self, out: &mut [f64]) {
        debug_assert_eq!(out.len(), self.m);
        out.fill(0.0);
        for j in 0..self.n {
            for k in self.colptr[j]..self.colptr[j + 1] {
                let r = self.rowval[k];
                let a = self.nzval[k].abs();
                if a > out[r] {
                    out[r] = a;
                }
            }
        }
    }
}
