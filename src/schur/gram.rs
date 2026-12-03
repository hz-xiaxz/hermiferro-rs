//! Whole-block Gram assembly of the dense lower Schur triangle.
//!
//! With the block scaling factored as `W = L L'`, the contribution of a PSD
//! block to Schur entry `(i, j)` is
//! `<A_i, W A_j W> = <L' A_i L, L' A_j L> = x_i . x_j`, where
//! `x_i = svec(L' A_i L)` (off-diagonal entries times `sqrt 2`). Stacking the
//! `x_i` of the block's rows (singleton and general alike) as the rows of
//! `X` (`R x t`, `t = side (side + 1) / 2`), the block adds the lower triangle
//! of `X X'` at its rows. That is one SYRK per block instead of per-pair
//! contractions, done here in fixed-width column panels.
//!
//! Panel `[j0, j1)` of the local triangle is `X[j0.., :] X[j0..j1, :]'`, one
//! sequential GEMM that writes only the Schur columns of local rows
//! `j0..j1`. Panels therefore run on any number of threads without locks, and
//! because the panel partition does not depend on the thread count, the result
//! is bitwise identical for every thread count.
use super::{Block, Entry, Matrix};
use crate::{Error, Result};
use colmat::{Accum, MatMut, MatRef, Par};

/// Where the kernels add the lower Schur triangle: a dense matrix, or a CSC
/// lower triangle over a fixed pattern (sorted rows per column, diagonal
/// included), as in sparse Schur storage.
pub(crate) enum Target<'a> {
    Dense(&'a mut Matrix),
    Sparse {
        col_ptr: &'a [usize],
        row_idx: &'a [usize],
        values: &'a mut [f64],
    },
}

/// One Schur column of a `Target`.
enum Col<'a> {
    Dense(&'a mut [f64]),
    /// Pattern rows and values of the column.
    Sparse(&'a [usize], &'a mut [f64]),
}

impl Col<'_> {
    /// Adds `(row, value)` pairs, rows increasing. Returns `false` if a row
    /// is outside a sparse column's pattern (its value is dropped).
    #[inline]
    fn add(&mut self, items: impl Iterator<Item = (usize, f64)>) -> bool {
        match self {
            Col::Dense(col) => {
                for (r, v) in items {
                    col[r] += v;
                }
                true
            }
            Col::Sparse(rows, vals) => {
                // Start at the first item's row: a column of a small block or
                // panel is short next to the Schur column it lands in.
                let mut items = items.peekable();
                let mut pos = match items.peek() {
                    Some(&(r0, _)) => rows.partition_point(|&x| x < r0),
                    None => return true,
                };
                let mut ok = true;
                for (r, v) in items {
                    // Gallop to the first pattern row >= r.
                    if pos < rows.len() && rows[pos] < r {
                        let mut step = 1usize;
                        let mut lo = pos + 1;
                        while lo + step < rows.len() && rows[lo + step - 1] < r {
                            lo += step;
                            step *= 2;
                        }
                        let hi = (lo + step).min(rows.len());
                        pos = lo + rows[lo..hi].partition_point(|&x| x < r);
                    }
                    if pos < rows.len() && rows[pos] == r {
                        vals[pos] += v;
                    } else if v != 0.0 {
                        if std::env::var_os("HF_GRAM_DEBUG").is_some() {
                            eprintln!("HF_GRAM outside pattern: row {r} value {v:e}");
                        }
                        ok = false;
                    }
                }
                ok
            }
        }
    }
}

/// Consecutive columns `c0..` of a `Target`, owned by one worker.
enum Chunk<'a> {
    Dense(usize, MatMut<'a, f64>),
    Sparse {
        c0: usize,
        col_ptr: &'a [usize],
        row_idx: &'a [usize],
        vals: &'a mut [f64],
    },
}

impl Chunk<'_> {
    fn col(&mut self, j: usize) -> Col<'_> {
        match self {
            Chunk::Dense(c0, cols) => Col::Dense(
                cols.as_mut()
                    .col_mut(j - *c0)
                    .try_as_col_major_mut()
                    .expect("Schur matrix columns are contiguous")
                    .as_slice_mut(),
            ),
            Chunk::Sparse {
                c0,
                col_ptr,
                row_idx,
                vals,
            } => {
                let base = col_ptr[*c0];
                let range = col_ptr[j]..col_ptr[j + 1];
                Col::Sparse(
                    &row_idx[range.clone()],
                    &mut vals[range.start - base..range.end - base],
                )
            }
        }
    }
}

impl Target<'_> {
    /// Sinks for the distinct, increasing columns `cols`.
    fn columns(&mut self, cols: &[usize]) -> Vec<Col<'_>> {
        let mut out = Vec::with_capacity(cols.len());
        match self {
            Target::Dense(m) => {
                let mut rest = m.as_mut();
                let mut offset = 0usize;
                for &j in cols {
                    let (_, right) = rest.split_at_col_mut(j - offset);
                    let (col, tail) = right.split_at_col_mut(1);
                    out.push(Col::Dense(
                        col.col_mut(0)
                            .try_as_col_major_mut()
                            .expect("Schur matrix columns are contiguous")
                            .as_slice_mut(),
                    ));
                    rest = tail;
                    offset = j + 1;
                }
            }
            Target::Sparse {
                col_ptr,
                row_idx,
                values,
            } => {
                let mut rest: &mut [f64] = &mut values[..];
                let mut offset = 0usize;
                for &j in cols {
                    let (_, right) = std::mem::take(&mut rest).split_at_mut(col_ptr[j] - offset);
                    let (col, tail) = right.split_at_mut(col_ptr[j + 1] - col_ptr[j]);
                    out.push(Col::Sparse(&row_idx[col_ptr[j]..col_ptr[j + 1]], col));
                    rest = tail;
                    offset = col_ptr[j + 1];
                }
            }
        }
        out
    }

    /// Chunks for the consecutive column ranges `bounds[c]..bounds[c + 1]`.
    fn chunks(&mut self, bounds: &[usize]) -> Vec<Chunk<'_>> {
        let mut out = Vec::with_capacity(bounds.len().saturating_sub(1));
        match self {
            Target::Dense(m) => {
                let mut rest = m.as_mut();
                for c in bounds.windows(2) {
                    let (left, right) = rest.split_at_col_mut(c[1] - c[0]);
                    out.push(Chunk::Dense(c[0], left));
                    rest = right;
                }
            }
            Target::Sparse {
                col_ptr,
                row_idx,
                values,
            } => {
                let mut rest: &mut [f64] = &mut values[..];
                for c in bounds.windows(2) {
                    let (left, right) =
                        std::mem::take(&mut rest).split_at_mut(col_ptr[c[1]] - col_ptr[c[0]]);
                    out.push(Chunk::Sparse {
                        c0: c[0],
                        col_ptr,
                        row_idx,
                        vals: left,
                    });
                    rest = right;
                }
            }
        }
        out
    }
}

fn outside_pattern() -> Error {
    Error::new("Gram Schur contribution outside the sparse pattern")
}

/// Local columns per GEMM panel.
const PANEL: usize = 48;

/// Blocks of at least this side form `X` by GEMM (`form_gemm`).
const GEMM_FORM_SIDE: usize = 16;

/// `HF_GRAM_FORM=entries` keeps the entry-wise formation for every side.
fn form_gemm_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HF_GRAM_FORM").as_deref() != Ok("entries"))
}

/// Formation runs on several threads above this many multiply-adds.
const FORM_PARALLEL_WORK: usize = 1 << 20;

/// One block assembled by the Gram kernel.
pub(super) struct GramBlock {
    pub(super) side: usize,
    /// Schur rows of the block in increasing order.
    rows: Vec<usize>,
    /// Entries `(r, c, v)` of local row `q` at `ptr[q]..ptr[q + 1]`, with
    /// `A = v E_rr` when `r == c` and `A = v (E_rc + E_cr)` otherwise.
    ptr: Vec<usize>,
    ent: Vec<(usize, usize, f64)>,
    /// Estimated one-core time (ns) of this kernel and of the per-row kernels.
    pub(super) cost_gram: f64,
    cost_rows: f64,
}

/// Gram panel time relative to the per-row kernels on `workers` threads.
/// Kept at 1: a thread-dependent choice (Gram scaled by 0.6 at 16 threads,
/// fitted on pw_P3_n) was 5% faster there but made the result depend on the
/// thread count and ended pw_P3_n with a 100x larger relative gap (7e-9).
fn gram_scale(_workers: usize) -> f64 {
    1.0
}

/// Which kernel assembles a block on dense storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DenseChoice {
    /// The previous per-row kernels (`Block::dense_kernel`).
    Rows,
    Gram,
}

/// `HF_ASM_KERNEL=gram|rows|auto` (default auto) overrides the cost model.
fn forced_choice() -> Option<DenseChoice> {
    static V: std::sync::OnceLock<Option<DenseChoice>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("HF_ASM_KERNEL").as_deref() {
        Ok("gram") => Some(DenseChoice::Gram),
        Ok("rows") => Some(DenseChoice::Rows),
        _ => None,
    })
}

impl GramBlock {
    pub(super) fn new(block: &Block) -> Self {
        let mut rows: Vec<(usize, Vec<&Entry>)> = block
            .rows
            .iter()
            .map(|(j, e)| (*j, e.iter().collect()))
            .chain(block.singletons.iter().map(|(j, e)| (*j, vec![e])))
            .collect();
        rows.sort_unstable_by_key(|(j, _)| *j);
        let mut ptr = Vec::with_capacity(rows.len() + 1);
        ptr.push(0);
        let mut ent = Vec::new();
        for (_, entries) in &rows {
            ent.extend(entries.iter().map(|e| (e.row, e.col, e.value)));
            ptr.push(ent.len());
        }
        let (cost_gram, cost_rows) = Self::costs(block);
        Self {
            side: block.side,
            rows: rows.into_iter().map(|(j, _)| j).collect(),
            ptr,
            ent,
            cost_gram,
            cost_rows,
        }
    }

    /// Whether this kernel should assemble the block on `workers` threads.
    pub(super) fn wanted(&self, workers: usize) -> bool {
        match forced_choice() {
            Some(choice) => choice == DenseChoice::Gram,
            None => self.cost_gram * gram_scale(workers) < self.cost_rows,
        }
    }

    /// Whether the Gram kernel can win at some thread count (`HF_ASM_KERNEL`
    /// forces it either way).
    pub(super) fn candidate(block: &Block) -> bool {
        match forced_choice() {
            Some(choice) => choice == DenseChoice::Gram,
            None => {
                let (gram, rows) = Self::costs(block);
                gram * gram_scale(usize::MAX) < rows
            }
        }
    }

    /// Picks the cheaper kernel by estimated time in ns on one core, fitted to
    /// per-block timings on pw_P3_n (AMD EPYC 7742): the Gram panels run at
    /// about 30 GFlop/s (`R^2 t` flops), the per-row GEMM kernel costs about
    /// 1 ns per (target pair, target entry), and the pair kernel about 3 ns per
    /// coefficient pair.
    fn costs(block: &Block) -> (f64, f64) {
        let side = block.side as f64;
        let t = side * (side + 1.0) / 2.0;
        let r = (block.rows.len() + block.singletons.len()) as f64;
        let nnz = (block.rows.iter().map(|(_, e)| e.len()).sum::<usize>() + block.singletons.len())
            as f64;
        let pairs = r * (r + 1.0) / 2.0;
        let mean = nnz / r.max(1.0);
        let touched = side.min(2.0 * mean);
        let form = if block.side >= GEMM_FORM_SIDE {
            r * 0.03 * side * side * touched
        } else {
            nnz * t
        };
        let gram = 0.03 * r * r * t + pairs + form + 2000.0 * (r / PANEL as f64).ceil();
        let rows = if block.dense_kernel == super::RowKernel::Gemm {
            let general = block.rows.len() as f64;
            general * 0.03 * side * side * touched + pairs * mean
        } else {
            3.0 * pairs * mean * mean
        };
        (gram, rows)
    }

    /// Lower Cholesky factor of `w`, row-major (`l[r * side + p] = L[r, p]`),
    /// or `None` if `w` is not numerically positive definite.
    fn factor(&self, w: &Matrix) -> Option<Vec<f64>> {
        let n = self.side;
        let mut l = vec![0.0; n * n];
        for j in 0..n {
            let mut d = w[(j, j)];
            for k in 0..j {
                d -= l[j * n + k] * l[j * n + k];
            }
            if d.is_nan() || d <= 0.0 || !d.is_finite() {
                return None;
            }
            let d = d.sqrt();
            l[j * n + j] = d;
            for i in j + 1..n {
                let mut s = w[(i, j)];
                for k in 0..j {
                    s -= l[i * n + k] * l[j * n + k];
                }
                l[i * n + j] = s / d;
            }
        }
        Some(l)
    }

    /// Rows `q0..q0 + x.len() / t` of `X` into `x` (row-major, `t` columns).
    fn form(&self, l: &[f64], q0: usize, x: &mut [f64]) {
        if self.side >= GEMM_FORM_SIDE && form_gemm_on() {
            self.form_gemm(l, q0, x);
            return;
        }
        let n = self.side;
        let t = n * (n + 1) / 2;
        for (dq, xq) in x.chunks_exact_mut(t).enumerate() {
            let q = q0 + dq;
            xq.fill(0.0);
            for &(r, c, v) in &self.ent[self.ptr[q]..self.ptr[q + 1]] {
                let lr = &l[r * n..(r + 1) * n];
                if r == c {
                    // B[p, pp] = v L[r, p] L[r, pp]; L[r, pp] = 0 for pp > r.
                    for pp in 0..=r {
                        let s = v * lr[pp];
                        let base = pp * (pp + 1) / 2;
                        for (dst, &lp) in xq[base..=base + pp].iter_mut().zip(&lr[..=pp]) {
                            *dst += s * lp;
                        }
                    }
                } else {
                    // B[p, pp] = v (L[r, p] L[c, pp] + L[c, p] L[r, pp]); both
                    // terms vanish for pp > max(r, c).
                    let lc = &l[c * n..(c + 1) * n];
                    for pp in 0..=r.max(c) {
                        let (sc, sr) = (v * lc[pp], v * lr[pp]);
                        let base = pp * (pp + 1) / 2;
                        for ((dst, &a), &b) in xq[base..=base + pp]
                            .iter_mut()
                            .zip(&lr[..=pp])
                            .zip(&lc[..=pp])
                        {
                            *dst += a * sc + b * sr;
                        }
                    }
                }
            }
            for pp in 1..n {
                let base = pp * (pp + 1) / 2;
                for dst in &mut xq[base..base + pp] {
                    *dst *= std::f64::consts::SQRT_2;
                }
            }
        }
    }

    /// `form` by GEMM: `B = L' (A L)` restricted to the touched indices `T`
    /// of the row, `(A L)[a, :] = sum over entries at a of v L[other, :]`.
    fn form_gemm(&self, l: &[f64], q0: usize, x: &mut [f64]) {
        let n = self.side;
        let t = n * (n + 1) / 2;
        let mut slot = vec![usize::MAX; n];
        let mut touched: Vec<usize> = Vec::with_capacity(n);
        let mut lt: Vec<f64> = Vec::new();
        let mut mt: Vec<f64> = Vec::new();
        let mut b = vec![0.0; n * n];
        for (dq, xq) in x.chunks_exact_mut(t).enumerate() {
            let q = q0 + dq;
            let entries = &self.ent[self.ptr[q]..self.ptr[q + 1]];
            for &(r, c, _) in entries {
                for a in [r, c] {
                    if slot[a] == usize::MAX {
                        slot[a] = touched.len();
                        touched.push(a);
                    }
                }
            }
            let k = touched.len();
            // Row-major |T| x n: L[T, :] and (A L)[T, :].
            lt.clear();
            for &a in &touched {
                lt.extend_from_slice(&l[a * n..(a + 1) * n]);
            }
            mt.clear();
            mt.resize(k * n, 0.0);
            for &(r, c, v) in entries {
                let (sr, sc) = (slot[r], slot[c]);
                for (dst, &src) in mt[sr * n..(sr + 1) * n]
                    .iter_mut()
                    .zip(&l[c * n..(c + 1) * n])
                {
                    *dst += v * src;
                }
                if r != c {
                    for (dst, &src) in mt[sc * n..(sc + 1) * n]
                        .iter_mut()
                        .zip(&l[r * n..(r + 1) * n])
                    {
                        *dst += v * src;
                    }
                }
            }
            for &a in &touched {
                slot[a] = usize::MAX;
            }
            touched.clear();
            colmat::linalg::matmul::triangular::matmul(
                MatMut::from_column_major_slice_mut(&mut b, n, n),
                colmat::linalg::matmul::triangular::BlockStructure::TriangularUpper,
                Accum::Replace,
                MatRef::from_row_major_slice(&lt[..k * n], k, n).transpose(),
                colmat::linalg::matmul::triangular::BlockStructure::Rectangular,
                MatRef::from_row_major_slice(&mt[..k * n], k, n),
                colmat::linalg::matmul::triangular::BlockStructure::Rectangular,
                1.0,
                Par::Seq,
            );
            for pp in 0..n {
                let base = pp * (pp + 1) / 2;
                let col = &b[pp * n..pp * n + pp + 1];
                for (p, (dst, &v)) in xq[base..=base + pp].iter_mut().zip(col).enumerate() {
                    *dst = if p == pp {
                        v
                    } else {
                        std::f64::consts::SQRT_2 * v
                    };
                }
            }
        }
    }

    /// Adds the block's lower contribution into `out`. Returns `false`, with
    /// `out` untouched, when `w` has no Cholesky factor; the caller then uses
    /// the per-row kernels, which do not need one.
    pub(super) fn assemble_lower(
        &self,
        w: &Matrix,
        out: &mut Target<'_>,
        workers: usize,
    ) -> Result<bool> {
        let Some(l) = self.factor(w) else {
            return Ok(false);
        };
        let n = self.side;
        let t = n * (n + 1) / 2;
        let r = self.rows.len();
        if r == 0 {
            return Ok(true);
        }
        let __t = std::time::Instant::now();
        let mut x = vec![0.0; r * t];
        let form_work = self.ent.len() * t;
        let form_workers = if form_work >= FORM_PARALLEL_WORK {
            workers.min(r)
        } else {
            1
        };
        if form_workers <= 1 {
            self.form(&l, 0, &mut x);
        } else {
            let per = r.div_ceil(form_workers);
            std::thread::scope(|scope| {
                for (k, chunk) in x.chunks_mut(per * t).enumerate() {
                    let l = &l;
                    scope.spawn(move || self.form(l, k * per, chunk));
                }
            });
        }

        let __form = __t.elapsed().as_secs_f64();
        let __pb = PrintGram(self.side, r, __form, std::time::Instant::now());
        add_lower_panels(&self.rows, &x, t, out, workers)?;
        Ok(true)
    }
}

/// `GramBlock::assemble_lower` for several blocks at once, with the same
/// arithmetic: each block forms `X` with the same row chunks, and every
/// block's fixed-width panel products run as one pool of tasks. The panels
/// are then added by target column, each worker owning a range of Schur
/// columns and adding the blocks in the given order, so every entry receives
/// the same additions in the same order as block after block. `Ok(false)`
/// if a scaling block has no Cholesky factor (nothing is added then).
pub(super) fn assemble_blocks_lower(
    blocks: &[(&GramBlock, &Matrix)],
    out: &mut Target<'_>,
    workers: usize,
) -> Result<bool> {
    let mut factors = Vec::with_capacity(blocks.len());
    for (g, w) in blocks {
        match g.factor(w) {
            Some(l) => factors.push(l),
            None => return Ok(false),
        }
    }
    let workers = workers.max(1);
    // X of every block, formed in the row chunks `assemble_lower` uses.
    let mut xs: Vec<Vec<f64>> = blocks
        .iter()
        .map(|(g, _)| {
            let t = g.side * (g.side + 1) / 2;
            vec![0.0; g.rows.len() * t]
        })
        .collect();
    {
        let mut forms: Vec<(usize, usize, &mut [f64])> = Vec::new();
        for (b, x) in xs.iter_mut().enumerate() {
            let g = blocks[b].0;
            let (r, t) = (g.rows.len(), g.side * (g.side + 1) / 2);
            if r == 0 {
                continue;
            }
            let form_workers = if g.ent.len() * t >= FORM_PARALLEL_WORK {
                workers.min(r)
            } else {
                1
            };
            let per = r.div_ceil(form_workers);
            for (k, chunk) in x.chunks_mut(per * t).enumerate() {
                forms.push((b, k * per, chunk));
            }
        }
        run_pool(workers, forms, |(b, q0, chunk)| {
            blocks[b].0.form(&factors[b], q0, chunk)
        });
    }
    // Panel products C' (width x height) = X[j0..j0 + width] X[j0..]'.
    let mut tasks = Vec::new();
    for (b, (g, _)) in blocks.iter().enumerate() {
        let r = g.rows.len();
        for j0 in (0..r).step_by(PANEL) {
            tasks.push((b, j0, PANEL.min(r - j0)));
        }
    }
    let bufs: Vec<std::sync::Mutex<Vec<f64>>> = tasks
        .iter()
        .map(|_| std::sync::Mutex::new(Vec::new()))
        .collect();
    {
        // Largest first.
        let mut order: Vec<usize> = (0..tasks.len()).collect();
        let size = |i: usize| {
            let (b, j0, _) = tasks[i];
            blocks[b].0.rows.len() - j0
        };
        order.sort_by(|&a, &b| size(b).cmp(&size(a)).then(a.cmp(&b)));
        run_pool(workers, order, |i| {
            let (b, j0, width) = tasks[i];
            let g = blocks[b].0;
            let t = g.side * (g.side + 1) / 2;
            let height = g.rows.len() - j0;
            let x = &xs[b];
            let mut buf = vec![0.0; height * width];
            colmat::linalg::matmul::matmul(
                MatMut::from_column_major_slice_mut(&mut buf[..], width, height),
                Accum::Replace,
                MatRef::from_row_major_slice(&x[j0 * t..(j0 + width) * t], width, t),
                MatRef::from_row_major_slice(&x[j0 * t..], height, t).transpose(),
                1.0,
                Par::Seq,
            );
            *bufs[i].lock().unwrap() = buf;
        });
    }
    let bufs: Vec<Vec<f64>> = bufs.into_iter().map(|b| b.into_inner().unwrap()).collect();
    // Target columns: (column, block, task, jj), in block order per column.
    let mut targets: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (i, &(b, j0, width)) in tasks.iter().enumerate() {
        let rows = &blocks[b].0.rows;
        for jj in 0..width {
            targets.push((rows[j0 + jj], b, i, jj));
        }
    }
    targets.sort_unstable();
    let m = match out {
        Target::Dense(mat) => mat.ncols(),
        Target::Sparse { col_ptr, .. } => col_ptr.len() - 1,
    };
    let work =
        |&(_, b, i, jj): &(usize, usize, usize, usize)| blocks[b].0.rows.len() - tasks[i].1 - jj;
    let total: usize = targets.iter().map(work).sum();
    let nchunk = (8 * workers).max(1);
    let mut bounds = vec![0usize];
    let mut starts = vec![0usize];
    let mut acc = 0usize;
    for (k, tgt) in targets.iter().enumerate() {
        acc += work(tgt);
        let next_col = targets.get(k + 1).map(|t| t.0);
        if bounds.len() < nchunk
            && acc * nchunk >= total * bounds.len()
            && next_col.is_some_and(|c| c != tgt.0)
        {
            bounds.push(tgt.0 + 1);
            starts.push(k + 1);
        }
    }
    bounds.push(m);
    starts.push(targets.len());
    let missing = std::sync::atomic::AtomicBool::new(false);
    let chunks: Vec<_> = out.chunks(&bounds).into_iter().enumerate().collect();
    run_pool(workers, chunks, |(c, mut chunk)| {
        for &(col, b, i, jj) in &targets[starts[c]..starts[c + 1]] {
            let rows = &blocks[b].0.rows;
            let (_, j0, width) = tasks[i];
            let height = rows.len() - j0;
            let buf = &bufs[i];
            let items = (jj..height).map(|ii| (rows[j0 + ii], buf[jj + ii * width]));
            if !chunk.col(col).add(items) {
                missing.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    });
    if missing.into_inner() {
        return Err(outside_pattern());
    }
    Ok(true)
}

/// Runs `f` on every item on `workers` threads, items handed out in order.
fn run_pool<T: Send>(workers: usize, items: Vec<T>, f: impl Fn(T) + Sync) {
    if workers <= 1 || items.len() <= 1 {
        items.into_iter().for_each(f);
        return;
    }
    let slots: Vec<std::sync::Mutex<Option<T>>> = items
        .into_iter()
        .map(|t| std::sync::Mutex::new(Some(t)))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers.min(slots.len()) {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(slot) = slots.get(i) else { break };
                    let item = slot.lock().unwrap().take().unwrap();
                    f(item);
                }
            });
        }
    });
}

/// Adds the lower triangle of `X X'` into `out` at the Schur indices `rows`
/// (sorted, distinct), with `X` row-major `rows.len() x t`. Fixed-width
/// column panels, each written by one thread, so the result is the same for
/// every thread count.
pub(super) fn add_lower_panels(
    rows: &[usize],
    x: &[f64],
    t: usize,
    out: &mut Target<'_>,
    workers: usize,
) -> Result<()> {
    let r = rows.len();
    // Schur columns of the rows, in local order.
    let mut cols = out.columns(rows);
    let missing = std::sync::atomic::AtomicBool::new(false);
    let mut panels: Vec<(usize, &mut [Col<'_>])> = Vec::new();
    let mut j0 = 0usize;
    for chunk in cols.chunks_mut(PANEL) {
        let width = chunk.len();
        panels.push((j0, chunk));
        j0 += width;
    }
    let run = |j0: usize, cols: &mut [Col<'_>], buf: &mut Vec<f64>| {
        let width = cols.len();
        let height = r - j0;
        buf.resize(height * width, 0.0);
        // C' (width x height) = X[j0..j0 + width, :] X[j0.., :]': this
        // orientation measured about 1.5x faster at 16 threads.
        colmat::linalg::matmul::matmul(
            MatMut::from_column_major_slice_mut(&mut buf[..height * width], width, height),
            Accum::Replace,
            MatRef::from_row_major_slice(&x[j0 * t..(j0 + width) * t], width, t),
            MatRef::from_row_major_slice(&x[j0 * t..], height, t).transpose(),
            1.0,
            Par::Seq,
        );
        for (jj, col) in cols.iter_mut().enumerate() {
            let items = (jj..height).map(|ii| (rows[j0 + ii], buf[jj + ii * width]));
            if !col.add(items) {
                missing.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
    };
    let nworkers = workers.min(panels.len());
    if nworkers <= 1 {
        let mut buf = Vec::new();
        for (j0, cols) in panels {
            run(j0, cols, &mut buf);
        }
    } else {
        // Panels come in decreasing size; hand them out in that order.
        let next = std::sync::atomic::AtomicUsize::new(0);
        type Slot<'a, 'b> = std::sync::Mutex<Option<(usize, &'a mut [Col<'b>])>>;
        let panels: Vec<Slot<'_, '_>> = panels
            .into_iter()
            .map(|p| std::sync::Mutex::new(Some(p)))
            .collect();
        std::thread::scope(|scope| {
            for _ in 0..nworkers {
                scope.spawn(|| {
                    let mut buf = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(panel) = panels.get(i) else { break };
                        let (j0, cols) = panel.lock().unwrap().take().unwrap();
                        run(j0, cols, &mut buf);
                    }
                });
            }
        });
    }
    if missing.into_inner() {
        return Err(outside_pattern());
    }
    Ok(())
}

/// The longest columns of a run of 1x1 (orthant) blocks, assembled as one
/// dense Gram product: with `x_ik = a_ik w_k` on the union `U` of their rows,
/// their contribution `sum_k w_k^2 a_k a_k'` is the lower triangle of `X X'`
/// at `U`. The run's remaining columns keep the sparse column fill.
pub(super) struct DenseCols {
    /// Local coordinates `k` taken here, increasing.
    pub(super) ks: Vec<usize>,
    /// Union of their rows, sorted.
    rows: Vec<usize>,
    /// Entries `(position in rows, a)` of `ks[c]` at `ptr[c]..ptr[c + 1]`.
    ptr: Vec<usize>,
    ent: Vec<(usize, f64)>,
    /// Estimated one-core time (ns) of `assemble`.
    pub(super) cost: f64,
}

impl DenseCols {
    /// Columns of at least `tau` rows for the `tau` with the largest
    /// estimated saving (ns on one core: 1.2 per sparse pair update, the
    /// Gram panels at 30 GFlop/s), or `None` if no split saves time.
    /// `HF_ORTH_DENSE=0` disables the split.
    pub(super) fn choose(
        m: usize,
        run: std::ops::Range<usize>,
        kptr: &[usize],
        krow: &[usize],
        kval: &[f64],
        rep: &[usize],
    ) -> Option<Self> {
        if std::env::var("HF_ORTH_DENSE").as_deref() == Ok("0") {
            return None;
        }
        let len = |k: usize| kptr[k + 1] - kptr[k];
        let mut stamp = vec![usize::MAX; m];
        let mut best: Option<(f64, usize, f64)> = None;
        for (i, tau) in [64usize, 128, 256, 512, 1024, 2048].into_iter().enumerate() {
            let (mut cols, mut union, mut saved) = (0usize, 0usize, 0.0f64);
            for k in run.clone().filter(|&k| rep[k] == k && len(k) >= tau) {
                cols += 1;
                saved += 1.2 * (len(k) * (len(k) + 1) / 2) as f64;
                for &j in &krow[kptr[k]..kptr[k + 1]] {
                    if stamp[j] != i {
                        stamp[j] = i;
                        union += 1;
                    }
                }
            }
            if cols < 8 {
                continue;
            }
            let u = union as f64;
            let dense = 0.033 * u * u * cols as f64
                + 0.5 * u * u
                + u * cols as f64
                + 2000.0 * (u / PANEL as f64).ceil();
            let gain = saved - dense;
            if gain > 0.0 && best.is_none_or(|(g, _, _)| gain > g) {
                best = Some((gain, tau, dense));
            }
        }
        let (_, tau, cost) = best?;
        let ks: Vec<usize> = run.filter(|&k| rep[k] == k && len(k) >= tau).collect();
        let mut rows: Vec<usize> = ks
            .iter()
            .flat_map(|&k| krow[kptr[k]..kptr[k + 1]].iter().copied())
            .collect();
        rows.sort_unstable();
        rows.dedup();
        let mut ptr = vec![0usize];
        let mut ent = Vec::new();
        for &k in &ks {
            for (&j, &a) in krow[kptr[k]..kptr[k + 1]]
                .iter()
                .zip(&kval[kptr[k]..kptr[k + 1]])
            {
                ent.push((rows.binary_search(&j).unwrap(), a));
            }
            ptr.push(ent.len());
        }
        Some(Self {
            ks,
            rows,
            ptr,
            ent,
            cost,
        })
    }

    /// Adds the columns' contribution; `w[k - first]` is the scaling of `k`.
    /// Columns with `skip[k]` (split off the sparse Schur) contribute nothing.
    pub(super) fn assemble(
        &self,
        w: &[f64],
        first: usize,
        skip: &[bool],
        out: &mut Target<'_>,
        workers: usize,
    ) -> Result<()> {
        let t = self.ks.len();
        let mut x = vec![0.0; self.rows.len() * t];
        for (c, &k) in self.ks.iter().enumerate() {
            if skip.get(k).copied().unwrap_or(false) {
                continue;
            }
            let wk = w[k - first];
            for &(u, a) in &self.ent[self.ptr[c]..self.ptr[c + 1]] {
                x[u * t + c] = a * wk;
            }
        }
        add_lower_panels(&self.rows, &x, t, out, workers)
    }
}

/// Gram assembly of many small blocks at once (the blocks of `SmallPart`).
///
/// The global Schur columns are cut into a fixed grid of chunks (independent
/// of the thread count). A chunk owns its columns: for every block with rows
/// in it, at local positions `p0..p1` (contiguous, rows being sorted), it adds
/// the panel `X[p0.., :] X[p0..p1, :]'` by one GEMM. Blocks are visited in
/// increasing order within a chunk, so each entry receives its block
/// contributions in the same order for every thread count.
#[derive(Default)]
pub(super) struct SmallGram {
    blocks: Vec<GramBlock>,
    /// Offset of block k's `X` (rows x t, row-major) in the shared buffer.
    xptr: Vec<usize>,
    /// Chunk c covers global columns `bounds[c]..bounds[c + 1]`.
    bounds: Vec<usize>,
    /// Panels `(k, p0, p1)` of chunk c at `pptr[c]..pptr[c + 1]`.
    pptr: Vec<usize>,
    panels: Vec<(usize, usize, usize)>,
}

/// Fixed number of column chunks of `SmallGram` (by equal estimated work);
/// best of 16..192 on pj_P2 at 1 and 16 threads.
const SMALL_CHUNKS: usize = 48;

impl SmallGram {
    pub(super) fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Estimated one-core time (ns) of `assemble_lower`.
    pub(super) fn cost_ns(&self) -> f64 {
        self.blocks.iter().map(|b| b.cost_gram).sum()
    }

    pub(super) fn new(m: usize, blocks: Vec<GramBlock>) -> Self {
        let mut xptr = vec![0usize];
        for b in &blocks {
            let t = b.side * (b.side + 1) / 2;
            xptr.push(xptr.last().unwrap() + b.rows.len() * t);
        }
        // Lower-triangle work of global column j: rows below j in each block, times t.
        let mut cost = vec![0usize; m];
        for b in &blocks {
            let t = b.side * (b.side + 1) / 2;
            for (pos, &j) in b.rows.iter().enumerate() {
                cost[j] += (b.rows.len() - pos) * t + 16;
            }
        }
        let total: usize = cost.iter().sum();
        let nchunks = SMALL_CHUNKS;
        let mut bounds = vec![0usize];
        let mut acc = 0usize;
        for (j, &c) in cost.iter().enumerate() {
            acc += c;
            if bounds.len() < nchunks && acc * nchunks >= total * bounds.len() {
                bounds.push(j + 1);
            }
        }
        if *bounds.last().unwrap() != m {
            bounds.push(m);
        }
        let mut pptr = vec![0usize];
        let mut panels = Vec::new();
        for c in bounds.windows(2) {
            for (k, b) in blocks.iter().enumerate() {
                let p0 = b.rows.partition_point(|&j| j < c[0]);
                let p1 = b.rows.partition_point(|&j| j < c[1]);
                if p1 > p0 {
                    panels.push((k, p0, p1));
                }
            }
            pptr.push(panels.len());
        }
        Self {
            blocks,
            xptr,
            bounds,
            pptr,
            panels,
        }
    }

    /// Adds the lower contribution of every block (`ws[k]` is block k's
    /// scaling). Returns `false`, with `out` untouched, if some scaling has no
    /// Cholesky factor.
    pub(super) fn assemble_lower(
        &self,
        ws: &[&Matrix],
        out: &mut Target<'_>,
        workers: usize,
    ) -> Result<bool> {
        let mut factors = Vec::with_capacity(self.blocks.len());
        for (b, w) in self.blocks.iter().zip(ws) {
            match b.factor(w) {
                Some(l) => factors.push(l),
                None => return Ok(false),
            }
        }
        let t_form = std::time::Instant::now();
        let mut x = vec![0.0; *self.xptr.last().unwrap()];
        // Formation, over contiguous block ranges of about equal size.
        {
            let mut parts: Vec<(usize, &mut [f64])> = Vec::new();
            let mut rest = &mut x[..];
            for k in 0..self.blocks.len() {
                let (head, tail) = rest.split_at_mut(self.xptr[k + 1] - self.xptr[k]);
                parts.push((k, head));
                rest = tail;
            }
            let form = |chunk: &mut [(usize, &mut [f64])]| {
                for (k, xk) in chunk.iter_mut() {
                    self.blocks[*k].form(&factors[*k], 0, xk);
                }
            };
            let nform = workers.min(parts.len() / 8).max(1);
            if nform <= 1 {
                form(&mut parts);
            } else {
                let per = parts.len().div_ceil(nform);
                std::thread::scope(|scope| {
                    for chunk in parts.chunks_mut(per) {
                        scope.spawn(move || form(chunk));
                    }
                });
            }
        }
        let form_s = t_form.elapsed().as_secs_f64();
        let t_chunks = std::time::Instant::now();
        let chunk_max = std::sync::Mutex::new((0.0f64, 0usize));
        let x = &x;
        let missing = std::sync::atomic::AtomicBool::new(false);
        let m = *self.bounds.last().unwrap();
        let run_inner =
            |c: usize, mut cols: Chunk<'_>, buf: &mut Vec<f64>, scratch: &mut Vec<f64>| {
                let panels = &self.panels[self.pptr[c]..self.pptr[c + 1]];
                let (c0, c1) = (self.bounds[c], self.bounds[c + 1]);
                // On sparse storage, add into a dense scratch of the chunk's
                // columns (rows c0..m) and gather once, when the scratch is not
                // much larger than the updates: a search per update into a long
                // sparse column costs far more than the update.
                let rows = m - c0;
                let updates: usize = panels
                    .iter()
                    .map(|&(k, p0, p1)| (self.blocks[k].rows.len() - p0) * (p1 - p0))
                    .sum();
                if matches!(cols, Chunk::Sparse { .. }) && (c1 - c0) * rows <= 4 * updates {
                    scratch.clear();
                    scratch.resize((c1 - c0) * rows, 0.0);
                    let mut dense = Chunk::Dense(
                        c0,
                        MatMut::from_column_major_slice_mut(&mut scratch[..], rows, c1 - c0),
                    );
                    self.add_panels(panels, x, &mut dense, buf, c0);
                    for j in c0..c1 {
                        let col = &scratch[(j - c0) * rows..(j - c0 + 1) * rows];
                        let Col::Sparse(prow, pval) = cols.col(j) else {
                            unreachable!()
                        };
                        let mut pos = 0usize;
                        for (i, &v) in col.iter().enumerate().skip(j - c0) {
                            let r = i + c0;
                            while pos < prow.len() && prow[pos] < r {
                                pos += 1;
                            }
                            if pos < prow.len() && prow[pos] == r {
                                pval[pos] += v;
                            } else if v != 0.0 {
                                missing.store(true, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                    }
                    return;
                }
                if !self.add_panels(panels, x, &mut cols, buf, 0) {
                    missing.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            };
        let run = |c: usize, cols: Chunk<'_>, buf: &mut Vec<f64>, scratch: &mut Vec<f64>| {
            let t = std::time::Instant::now();
            run_inner(c, cols, buf, scratch);
            let e = t.elapsed().as_secs_f64();
            let mut g = chunk_max.lock().unwrap();
            if e > g.0 {
                *g = (e, c);
            }
        };
        let nchunk = self.bounds.len() - 1;
        let chunks: Vec<(usize, Chunk<'_>)> =
            out.chunks(&self.bounds).into_iter().enumerate().collect();
        let nworkers = workers.min(nchunk);
        if nworkers <= 1 {
            let (mut buf, mut scratch) = (Vec::new(), Vec::new());
            for (c, cols) in chunks {
                run(c, cols, &mut buf, &mut scratch);
            }
        } else {
            // Largest first: on sparse storage a chunk's dense scratch (its
            // columns times the rows below) can cost more than its updates.
            // The order does not change any chunk's arithmetic.
            let sparse = matches!(chunks.first(), Some((_, Chunk::Sparse { .. })));
            let cost = |c: usize| {
                let (c0, c1) = (self.bounds[c], self.bounds[c + 1]);
                let updates: usize = self.panels[self.pptr[c]..self.pptr[c + 1]]
                    .iter()
                    .map(|&(k, p0, p1)| (self.blocks[k].rows.len() - p0) * (p1 - p0))
                    .sum();
                let scratch = (c1 - c0) * (m - c0);
                if sparse && scratch <= 4 * updates {
                    updates + scratch
                } else {
                    updates
                }
            };
            let mut chunks = chunks;
            chunks.sort_by_cached_key(|(c, _)| (std::cmp::Reverse(cost(*c)), *c));
            let next = std::sync::atomic::AtomicUsize::new(0);
            let chunks: Vec<_> = chunks
                .into_iter()
                .map(|c| std::sync::Mutex::new(Some(c)))
                .collect();
            std::thread::scope(|scope| {
                for _ in 0..nworkers {
                    scope.spawn(|| {
                        let (mut buf, mut scratch) = (Vec::new(), Vec::new());
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(chunk) = chunks.get(i) else { break };
                            let (c, cols) = chunk.lock().unwrap().take().unwrap();
                            run(c, cols, &mut buf, &mut scratch);
                        }
                    });
                }
            });
        }
        if crate::prof::on() {
            let (cmax, c) = *chunk_max.lock().unwrap();
            eprintln!(
                "HF_SMALLGRAM form {form_s:.4} chunks {:.4} slowest chunk {cmax:.4} (#{c} of {nchunk}, cols {}..{})",
                t_chunks.elapsed().as_secs_f64(),
                self.bounds[c],
                self.bounds[c + 1]
            );
        }
        if missing.into_inner() {
            return Err(outside_pattern());
        }
        Ok(true)
    }

    /// Adds `panels` into `cols`; with `row0 > 0`, `cols` is a dense scratch
    /// whose row i is Schur row `row0 + i`. Returns `false` if a sparse
    /// column lacks a row.
    fn add_panels(
        &self,
        panels: &[(usize, usize, usize)],
        x: &[f64],
        cols: &mut Chunk<'_>,
        buf: &mut Vec<f64>,
        row0: usize,
    ) -> bool {
        let mut ok = true;
        for &(k, p0, p1) in panels {
            let b = &self.blocks[k];
            let t = b.side * (b.side + 1) / 2;
            let xk = &x[self.xptr[k]..self.xptr[k + 1]];
            let (height, width) = (b.rows.len() - p0, p1 - p0);
            buf.resize(height * width, 0.0);
            // C' (width x height), as in `GramBlock::assemble_lower`.
            colmat::linalg::matmul::matmul(
                MatMut::from_column_major_slice_mut(&mut buf[..height * width], width, height),
                Accum::Replace,
                MatRef::from_row_major_slice(&xk[p0 * t..p1 * t], width, t),
                MatRef::from_row_major_slice(&xk[p0 * t..], height, t).transpose(),
                1.0,
                Par::Seq,
            );
            for jj in 0..width {
                let items = (jj..height).map(|ii| (b.rows[p0 + ii] - row0, buf[jj + ii * width]));
                ok &= cols.col(b.rows[p0 + jj]).add(items);
            }
        }
        ok
    }
}

/// Local-only profiling (`HF_PROF_BLOCKS=1`): formation and panel time of a Gram block.
struct PrintGram(usize, usize, f64, std::time::Instant);
impl Drop for PrintGram {
    fn drop(&mut self) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *ON.get_or_init(|| std::env::var_os("HF_PROF_BLOCKS").is_some()) {
            eprintln!(
                "HF_GRAM side={} rows={} form={:.4} panels={:.4}",
                self.0,
                self.1,
                self.2,
                self.3.elapsed().as_secs_f64()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::SparseSchur;
    use super::{GramBlock, PANEL, Target, assemble_blocks_lower};
    use crate::block_diagonal::PsdBlockDiagonal;
    use crate::linalg::Matrix;
    use crate::{BlockPsdEquality, SparseCoo};

    /// Blocks of side 9 and 12 (dense Gram kernel), one 1x1 block, and small
    /// blocks of side 3, 5 and 8 (`SmallPart`), with general rows, off-diagonal
    /// singletons, and rows on several blocks.
    fn fixture(m: usize) -> (BlockPsdEquality, Vec<usize>) {
        let blocks = vec![9usize, 12, 1, 3, 5, 8, 17];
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
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut triplets = Vec::new();
        for row in 0..m {
            for (b, &n) in blocks.iter().enumerate() {
                if b == 2 || next() % 3 != 0 || n == 1 {
                    if b == 2 && row % 4 == 0 {
                        triplets.push((offsets[b], row, 0.7 + (row % 5) as f64 / 7.));
                    }
                    continue;
                }
                let count = if next() % 3 == 0 {
                    1
                } else {
                    1 + (next() % 6) as usize
                };
                let mut cols: Vec<usize> = (0..count)
                    .map(|_| {
                        let (i, j) = loop {
                            let i = (next() % n as u64) as usize;
                            let j = (next() % n as u64) as usize;
                            // single-entry rows are off-diagonal singletons
                            if count > 1 || i != j {
                                break (i.min(j), i.max(j));
                            }
                        };
                        offsets[b] + j * (j + 1) / 2 + i
                    })
                    .collect();
                cols.sort_unstable();
                cols.dedup();
                for c in cols {
                    let v = ((next() % 2000) as f64 / 1000.) - 1.;
                    triplets.push((c, row, if v == 0. { 0.5 } else { v }));
                }
            }
        }
        triplets.sort_by_key(|&(c, r, _)| (c, r));
        let mut b_matrix = SparseCoo {
            shape: [m, ncols],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        for (c, r, v) in triplets {
            b_matrix.row.push(r);
            b_matrix.col.push(c);
            b_matrix.value.push(v);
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
        (form, blocks)
    }

    fn scaling(blocks: &[usize], definite: bool) -> PsdBlockDiagonal {
        let mut s = PsdBlockDiagonal::identity(blocks).unwrap();
        for (b, &n) in blocks.iter().enumerate() {
            let v = |i: usize| ((i * 7 + b) % 5) as f64 / 5. - 0.4;
            let values: Vec<f64> = (0..n)
                .flat_map(|j| {
                    (0..n).map(move |i| {
                        let diag = if definite || i != 0 {
                            1. + i as f64 / 9.
                        } else {
                            -0.5
                        };
                        v(i) * v(j) + if i == j { diag } else { 0. }
                    })
                })
                .collect();
            s.set_block_column_major(b, &values).unwrap();
        }
        s
    }

    /// Sparse (CSC) assembly with the scalar blocks `excluded` split off, plus
    /// their `a a' w^2` added back, matches the dense lower assembly, and is
    /// bitwise identical for every thread count.
    fn check_sparse_matches_dense(
        kernel: &SparseSchur,
        scaling: &PsdBlockDiagonal,
        excluded: &[usize],
    ) {
        let m = kernel.m;
        let mut dense = Matrix::zeros(m, m);
        kernel
            .assemble_blocks_lower_parallel_into(scaling, &mut dense, 1)
            .unwrap();
        let nb = kernel.blocks.len();
        let mut exclude = vec![false; nb];
        for &b in excluded {
            exclude[b] = true;
        }
        let col_rows = kernel.row_cooccurrence_excluding(&exclude, None).unwrap();
        let plan = kernel.sparse_plan(&exclude).unwrap();
        assert!(plan.gram);
        let mut first: Option<Vec<f64>> = None;
        for threads in [1usize, 2, 5, 16] {
            let mut solver = crate::schur_factor::SparseSchurSolver::try_new(
                m,
                &col_rows,
                crate::schur::MAX_SCHUR_BYTES,
                1,
            )
            .unwrap();
            let (col_ptr, row_idx, values) = solver.pattern_and_values_mut();
            values.fill(f64::NAN);
            kernel
                .assemble_sparse_parallel(&plan, scaling, col_ptr, row_idx, values, threads)
                .unwrap();
            match &first {
                None => first = Some(values.to_vec()),
                Some(r) => assert!(
                    r.iter()
                        .zip(values.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "threads={threads}"
                ),
            }
            let mut full = Matrix::zeros(m, m);
            for j in 0..m {
                for t in col_ptr[j]..col_ptr[j + 1] {
                    full[(row_idx[t], j)] = values[t];
                }
            }
            for &b in excluded {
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

    #[test]
    fn sparse_assembly_with_gram_blocks_matches_dense() {
        let (form, blocks) = fixture(400);
        let mut kernel = SparseSchur::new(&form).unwrap();
        // Every block on the Gram kernel, whatever the cost model says
        // (small and 1x1 blocks stay with their own parts).
        kernel.gram = kernel
            .blocks
            .iter()
            .map(|b| {
                let mut g = GramBlock::new(b);
                g.cost_gram = 0.0;
                Some(g)
            })
            .collect();
        assert!((0..blocks.len()).filter(|&b| kernel.gram_takes(b)).count() >= 3);
        assert!(!kernel.small.gram.is_empty());
        check_sparse_matches_dense(&kernel, &scaling(&blocks, true), &[]);
    }

    /// The pooled pass over several Gram blocks is bitwise the block-by-block
    /// pass, on a sparse full-lower pattern with nonzero starting values.
    #[test]
    fn pooled_gram_blocks_match_block_by_block() {
        let (form, blocks) = fixture(400);
        let kernel = SparseSchur::new(&form).unwrap();
        let s = scaling(&blocks, true);
        let grams: Vec<GramBlock> = kernel
            .blocks
            .iter()
            .filter(|b| b.side >= 2)
            .map(GramBlock::new)
            .collect();
        let ws: Vec<&Matrix> = kernel
            .blocks
            .iter()
            .zip(s.blocks())
            .filter(|(b, _)| b.side >= 2)
            .map(|(_, w)| w)
            .collect();
        assert!(grams.len() >= 4 && grams.iter().any(|g| g.rows.len() > PANEL));
        let m = kernel.m;
        let mut col_ptr = vec![0usize];
        let mut row_idx = Vec::new();
        for j in 0..m {
            row_idx.extend(j..m);
            col_ptr.push(row_idx.len());
        }
        let start: Vec<f64> = (0..row_idx.len())
            .map(|k| ((k * 7919) % 1000) as f64 * 1e-3)
            .collect();
        let mut serial = start.clone();
        {
            let mut target = Target::Sparse {
                col_ptr: &col_ptr,
                row_idx: &row_idx,
                values: &mut serial,
            };
            for (g, w) in grams.iter().zip(&ws) {
                assert!(g.assemble_lower(w, &mut target, 4).unwrap());
            }
        }
        let pairs: Vec<(&GramBlock, &Matrix)> = grams.iter().zip(ws.iter().copied()).collect();
        for workers in [1, 3, 16] {
            let mut pooled = start.clone();
            let mut target = Target::Sparse {
                col_ptr: &col_ptr,
                row_idx: &row_idx,
                values: &mut pooled,
            };
            assert!(assemble_blocks_lower(&pairs, &mut target, workers).unwrap());
            assert!(
                serial
                    .iter()
                    .zip(&pooled)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "workers {workers}"
            );
        }
    }

    /// One run of 300 1x1 blocks over 200 rows: 40 long columns (150 rows)
    /// taken by the dense split, the rest short.
    /// With `halves`, every column draws its rows from one half of the rows,
    /// so the dense split's union product has structural zeros (pairs across
    /// the halves) that lie outside the sparse pattern.
    fn orthant_fixture(halves: bool) -> (SparseSchur, PsdBlockDiagonal) {
        let (m, n) = (200usize, 300usize);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut b_matrix = SparseCoo {
            shape: [m, n],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        for col in 0..n {
            let long = col % 7 == 3 && col < 7 * 40;
            let len = match (long, halves) {
                (true, false) => 150,
                (true, true) => 400,
                (false, _) => 1 + (next() % 12) as usize,
            };
            let (lo, span) = if halves {
                ((col / 7) % 2 * (m / 2), m / 2)
            } else {
                (0, m)
            };
            let mut rows: Vec<usize> = (0..len)
                .map(|_| lo + (next() % span as u64) as usize)
                .collect();
            rows.sort_unstable();
            rows.dedup();
            for r in rows {
                b_matrix.row.push(r);
                b_matrix.col.push(col);
                b_matrix
                    .value
                    .push(((next() % 2000) as f64 / 1000.) - 0.999);
            }
        }
        let blocks = vec![1usize; n];
        let form = BlockPsdEquality {
            b_matrix,
            b: vec![0.; m],
            c: vec![0.; n],
            scales: crate::expected_scales(&blocks, n).unwrap(),
            blocks: blocks.clone(),
            objective_offset: 0.,
            source_objective_sign: 1,
        };
        let kernel = SparseSchur::new(&form).unwrap();
        let taken = kernel
            .diag
            .dense
            .iter()
            .flatten()
            .map(|d| d.ks.len())
            .sum::<usize>();
        assert!(taken >= 30, "dense split took {taken} columns");
        let mut s = PsdBlockDiagonal::identity(&blocks).unwrap();
        for b in 0..n {
            s.set_block_column_major(b, &[0.5 + (b % 13) as f64 / 10.])
                .unwrap();
        }
        (kernel, s)
    }

    #[test]
    fn dense_orthant_columns_match_reference_and_every_thread_count() {
        // One run of 300 1x1 blocks over 200 rows: 40 long columns (150 rows)
        // taken by the dense split, the rest short.
        let (kernel, s) = orthant_fixture(false);
        let m = kernel.m;
        let mut reference = Matrix::zeros(m, m);
        kernel.assemble_blocks_into(&s, &mut reference).unwrap();
        let mut first: Option<Matrix> = None;
        for threads in [1usize, 2, 7, 16] {
            let mut lower = Matrix::from_fn(m, m, |i, j| if i < j { 0.25 } else { 3. });
            kernel
                .assemble_blocks_lower_parallel_into(&s, &mut lower, threads)
                .unwrap();
            let first = first.get_or_insert_with(|| lower.clone());
            for j in 0..m {
                for i in 0..m {
                    let (actual, expected) = (lower[(i, j)], reference[(i, j)]);
                    if i < j {
                        assert_eq!(actual, 0.25);
                        continue;
                    }
                    assert_eq!(
                        actual.to_bits(),
                        first[(i, j)].to_bits(),
                        "threads={threads}"
                    );
                    assert!(
                        (actual - expected).abs() <= 1e-12 * (1. + expected.abs()),
                        "threads={threads} ({i},{j}): {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn sparse_assembly_with_dense_orthant_columns_matches_dense() {
        for halves in [false, true] {
            let (kernel, s) = orthant_fixture(halves);
            let dense: Vec<usize> = kernel
                .diag
                .dense
                .iter()
                .flatten()
                .flat_map(|d| d.ks.clone())
                .collect();
            // Split two of the long columns off the sparse Schur (Woodbury), and none.
            let split: Vec<usize> = dense[..2]
                .iter()
                .map(|&k| kernel.diag.block_of[k])
                .collect();
            check_sparse_matches_dense(&kernel, &s, &[]);
            check_sparse_matches_dense(&kernel, &s, &split);
        }
    }

    #[test]
    fn gram_blocks_match_reference_and_every_thread_count() {
        let m = 400;
        let (form, blocks) = fixture(m);
        let mut kernel = SparseSchur::new(&form).unwrap();
        kernel.gram = kernel
            .blocks
            .iter()
            .map(|b| {
                (b.side >= 2).then(|| {
                    let mut g = GramBlock::new(b);
                    g.cost_gram = 0.0;
                    g
                })
            })
            .collect();
        // Several panels per block, and both singleton and general rows.
        assert!(!kernel.small.gram.is_empty());
        for b in kernel.gram.iter().flatten().filter(|b| b.side > 8) {
            assert!(b.rows.len() > 2 * super::PANEL, "rows {}", b.rows.len());
        }
        assert!(
            kernel.blocks[..2]
                .iter()
                .all(|b| !b.singletons.is_empty() && !b.rows.is_empty())
        );
        for definite in [true, false] {
            let scaling = scaling(&blocks, definite);
            let mut reference = Matrix::zeros(m, m);
            kernel
                .assemble_blocks_into(&scaling, &mut reference)
                .unwrap();
            let poison = f64::from_bits(0x7ff8_0000_0000_0099);
            let mut first: Option<Matrix> = None;
            for threads in [1usize, 2, 5, 16] {
                let mut lower = Matrix::from_fn(m, m, |i, j| if i < j { poison } else { 3. });
                kernel
                    .assemble_blocks_lower_parallel_into(&scaling, &mut lower, threads)
                    .unwrap();
                let first = first.get_or_insert_with(|| lower.clone());
                for j in 0..m {
                    for i in 0..m {
                        let (actual, expected) = (lower[(i, j)], reference[(i, j)]);
                        if i < j {
                            assert_eq!(actual.to_bits(), poison.to_bits());
                            continue;
                        }
                        assert_eq!(
                            actual.to_bits(),
                            first[(i, j)].to_bits(),
                            "threads={threads}"
                        );
                        assert!(
                            (actual - expected).abs() <= 1e-12 * (1. + expected.abs()),
                            "definite={definite} threads={threads} ({i},{j}): {actual} vs {expected}"
                        );
                    }
                }
            }
        }
    }
}
