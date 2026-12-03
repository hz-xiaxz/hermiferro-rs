//! Per-row contraction kernels of a block's general rows (F1/F2/F3, see
//! `RowKernel`) and of its singleton rows. Both storages use them:
//! `general_row_into` adds one general row `p` (Schur column `j`) into a
//! column indexed by Schur row, and hands the few targets above `j` back as
//! deferred entries.
use super::block::{Block, ColBucket, Entry, RowKernel};
use crate::linalg::Matrix;
use colmat::{
    Accum, MatMut, MatRef, Par,
    linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul},
};

/// Deferred lower-triangle entries `(i, j, value)`: row `j` of Schur column
/// `i < j`, from general row `j`.
pub(super) type Deferred = Vec<(usize, usize, f64)>;

/// Reusable per-thread buffers of the general-row kernels.
#[derive(Default)]
pub(super) struct RowWork {
    slot: Vec<usize>,
    /// `A_p W` on the touched rows `T`, row-major `|T| x side`.
    vt: Vec<f64>,
    /// Its transpose, so that each column of `A_p W` is contiguous.
    vc: Vec<f64>,
    /// `W[T, :]` transposed (`side x |T|` row-major), or `W[:, T]` for the GEMM.
    u: Vec<f64>,
    /// Upper triangle of `W A_p W`, column-major `side x side`.
    m: Vec<f64>,
    /// Values of the current row, in `Block::row_targets` order.
    pub(super) vals: Vec<f64>,
}

/// Grow `buffer` to at least `len` without clearing reused contents.
fn scratch(buffer: &mut Vec<f64>, len: usize) -> &mut [f64] {
    if buffer.len() < len {
        buffer.resize(len, 0.0);
    }
    &mut buffer[..len]
}

/// Adds general row `p` of `block` (Schur column `j`) with `kernel`: targets
/// `i >= j` into `col[i]`, targets above `j` to `deferred`. For a GEMM row not
/// held by `batch`, the next `batch_len` rows (`p` included) share one batched
/// target gather when `batch_len > 1`. Every path adds, per target, the same
/// products in the same order, so the choice of path and batch never changes
/// a bit.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn general_row_into(
    block: &Block,
    w: &Matrix,
    p: usize,
    kernel: RowKernel,
    batch_len: usize,
    work: &mut RowWork,
    batch: &mut GatherBatch,
    col: &mut [f64],
    deferred: &mut Deferred,
) {
    let j = block.rows[p].0;
    let mut add = |i: usize, value: f64| {
        if i >= j {
            col[i] += value;
        } else {
            deferred.push((i, j, value));
        }
    };
    match kernel {
        RowKernel::Pairs => pair_row(block, w, p, add),
        RowKernel::Gemm
            if batch.holds(p)
                || (batch_len > 1 && {
                    batch.fill(block, w, p, batch_len, work);
                    true
                }) =>
        {
            for (i, value) in block.row_targets(p).zip(batch.row_values(block, p)) {
                add(i, value);
            }
        }
        _ => {
            general_row_values(block, w, p, kernel, work);
            for (i, &value) in block.row_targets(p).zip(&work.vals) {
                add(i, value);
            }
        }
    }
}

/// F3: pair contraction of general row `p` against its row targets, value by
/// value into `add(target, value)`.
#[inline(always)]
fn pair_row(block: &Block, w: &Matrix, p: usize, mut add: impl FnMut(usize, f64)) {
    let aj = &block.rows[p].1;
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
        add(*i, value);
    }
    for (i, ai) in &block.rows[p..] {
        let mut value = 0.0;
        for a in ai {
            for b in aj {
                value += pair_term(a, b, w);
            }
        }
        add(*i, value);
    }
}

/// One coefficient-pair term of `<A_a, W A_b W>`.
#[inline(always)]
fn pair_term(a: &Entry, b: &Entry, w: &Matrix) -> f64 {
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

/// Fill `work.vals` with the contributions of general row `p` to its row
/// targets, using the F2 (`Products`) or F1 (`Gemm`) kernel.
pub(super) fn general_row_values(
    block: &Block,
    w: &Matrix,
    p: usize,
    kernel: RowKernel,
    work: &mut RowWork,
) {
    work.vals.clear();
    match kernel {
        RowKernel::Gemm => {
            gemm_row_m(block, w, p, work);
            target_values_flat(block, p, &work.m, &mut work.vals);
        }
        RowKernel::Products => {
            let side = block.side;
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
            let m = |r: usize, c: usize| {
                crate::linalg::dot(&u[r * mr..(r + 1) * mr], &vc[c * mr..(c + 1) * mr])
            };
            work.vals.extend(
                block
                    .singletons
                    .iter()
                    .map(|(_, a)| 2.0 * a.value * m(a.row, a.col)),
            );
            work.vals.extend(block.rows[p..].iter().map(|(_, ai)| {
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
        RowKernel::Pairs => unreachable!("pair rows go through `general_row_into`"),
    }
}

/// `<A_i, M>` for the row targets of general row `p`, with `M` column-major
/// (upper triangle valid), read through the block's flat target lists.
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

/// `V = A_p W` on the touched rows `T` of general row `p`, row-major
/// `|T| x side` in `work.vt`; returns `|T|`. Off-diagonal entries are symmetric.
fn touched_times_w(block: &Block, w: &Matrix, p: usize, work: &mut RowWork) -> usize {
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
fn gemm_row_m(block: &Block, w: &Matrix, p: usize, work: &mut RowWork) {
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
pub(super) const GATHER_BATCH: usize = 8;

/// Target values of up to `GATHER_BATCH` consecutive GEMM rows `p0..p0 + count`
/// of one block, from one pass over the flat target lists. Slot `t` of target
/// `q` (singletons first, then general rows `p0..`) is `vals[q * B + t]`.
/// Each slot sums the same products in the same order as the per-row gather
/// (`target_values_flat`), so the values are bitwise the per-row ones.
#[derive(Default)]
pub(super) struct GatherBatch {
    p0: usize,
    count: usize,
    mb: Vec<f64>,
    vals: Vec<f64>,
}

impl GatherBatch {
    pub(super) fn fill(
        &mut self,
        block: &Block,
        w: &Matrix,
        p0: usize,
        count: usize,
        work: &mut RowWork,
    ) {
        const B: usize = GATHER_BATCH;
        let side2 = block.side * block.side;
        self.mb.clear();
        self.mb.resize(side2 * B, 0.0);
        for t in 0..count {
            gemm_row_m(block, w, p0 + t, work);
            for (dst, &src) in self.mb.iter_mut().skip(t).step_by(B).zip(&work.m[..side2]) {
                *dst = src;
            }
        }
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
    }

    /// Values of row `p` (in the batch) in `row_targets` order.
    pub(super) fn row_values<'a>(
        &'a self,
        block: &Block,
        p: usize,
    ) -> impl Iterator<Item = f64> + 'a {
        const B: usize = GATHER_BATCH;
        let t = p - self.p0;
        let ns = block.singletons.len();
        let general = block.rows.len() - p;
        (0..ns)
            .chain((0..general).map(move |i| ns + t + i))
            .map(move |q| self.vals[q * B + t])
    }

    pub(super) fn holds(&self, p: usize) -> bool {
        self.count > 0 && (self.p0..self.p0 + self.count).contains(&p)
    }
}

/// Singleton row `b` (Schur column `j`) against the block's singleton rows
/// `i >= j`, by coefficient-column buckets: contiguous reads of `W` instead
/// of four scattered ones. `cursors[k]` is a lower bound of bucket `k`'s
/// first row `>= j` and is advanced to it.
pub(super) fn singleton_col_bucketed(
    j: usize,
    b: &Entry,
    w: &Matrix,
    buckets: &[ColBucket],
    cursors: &mut [usize],
    col: &mut [f64],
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
            col[i] += val * (s1 * w_br[r] + s2 * w_bc[r]);
        }
    }
}
