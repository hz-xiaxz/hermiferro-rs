//! Assembly into a dense Schur matrix: the block-KKT lower-triangle path and
//! the full symmetric reference.
use super::block::{Block, RowKernel, SMALL_BLOCK_SIDE};
use super::rows::{self, GATHER_BATCH, GatherBatch, RowWork};
use super::{SparseSchur, gram, par};
use crate::block_diagonal::PsdBlockDiagonal;
use crate::linalg::Matrix;
use crate::{Error, Result};

impl SparseSchur {
    /// Assemble the full symmetric Schur matrix into an already allocated
    /// `out` (a reference: every block by the plain pair formulas). Allocation
    /// caps belong to the caller, which can use `required_bytes` first.
    pub fn assemble_blocks_into(&self, scaling: &PsdBlockDiagonal, out: &mut Matrix) -> Result<()> {
        self.check_not_released()?;
        let blocks: Vec<&Matrix> = scaling.blocks().iter().collect();
        self.check_scalings(&blocks)?;
        self.check_output(out)?;
        out.fill(0.0);
        let mut add = |i: usize, j: usize, value: f64| -> Result<()> {
            let sum = out[(i, j)] + value;
            if !sum.is_finite() {
                return Err(Error::new("nonfinite Schur contraction"));
            }
            out[(i, j)] = sum;
            out[(j, i)] = sum;
            Ok(())
        };
        for (block, w) in self.blocks.iter().zip(blocks) {
            for q in 0..block.singletons.len() {
                let (j, b) = &block.singletons[q];
                for (i, a) in &block.singletons[q..] {
                    let coefficient = a.value * b.value;
                    let value = 2.0
                        * (coefficient * w[(a.row, b.row)] * w[(a.col, b.col)]
                            + coefficient * w[(a.row, b.col)] * w[(a.col, b.row)]);
                    add(*i, *j, value)?;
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
                    add(*i, *j, value)?;
                }
            }
            for (p, (i, ai)) in block.rows.iter().enumerate() {
                for (j, aj) in &block.rows[..=p] {
                    let mut value = 0.0;
                    for a in ai {
                        for b in aj {
                            // Each off-diagonal entry represents both symmetric positions.
                            let coefficient = a.value * b.value;
                            value += match (a.row == a.col, b.row == b.col) {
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
                        }
                    }
                    add(*i, *j, value)?;
                }
            }
        }
        Ok(())
    }

    /// Lower-triangle assembly into dense block-KKT storage on `threads`
    /// threads; the result does not depend on `threads`. Only the lower
    /// triangle is valid afterward: the untouched upper triangle must never
    /// be inspected before factoring.
    pub(crate) fn assemble_blocks_lower_parallel_into(
        &self,
        scaling: &PsdBlockDiagonal,
        out: &mut Matrix,
        threads: usize,
    ) -> Result<()> {
        let blocks: Vec<&Matrix> = scaling.blocks().iter().collect();
        self.check_scalings(&blocks)?;
        self.check_output(out)?;
        let workers = threads.max(1);
        par::lower_columns(out, workers, |j, col| {
            col[j..].fill(0.0);
            true
        });
        if !self.small.is_empty() {
            let t = std::time::Instant::now();
            self.small.assemble_dense(&blocks, out, workers);
            crate::prof::add(crate::prof::ASM_SMALL, t);
        }
        for (index, (block, &w)) in self.blocks.iter().zip(&blocks).enumerate() {
            if self.small.takes(index) {
                continue;
            }
            if self.diag.is_fast(index) {
                if let Some(run) = self.diag.run_starting_at(index) {
                    let t = std::time::Instant::now();
                    self.diag.assemble_run(run, &blocks, out, workers);
                    crate::prof::add(crate::prof::ASM_DIAG, t);
                }
                continue;
            }
            let _prof = crate::prof::Guard(crate::prof::ASM_PSD, std::time::Instant::now());
            // The Gram kernel needs a Cholesky factor of `w`; without one the
            // per-row kernels take the block.
            if let Some(g) = self.gram.get(index).and_then(Option::as_ref)
                && g.wanted(workers)
                && g.assemble_lower(w, &mut gram::Target::Dense(out), workers)?
            {
                continue;
            }
            singletons_dense(block, w, out, workers);
            let row_workers = if workers > 1
                && block.rows.len() >= 2 * workers
                && (block.side >= SMALL_BLOCK_SIDE || block.general_pair_work() >= 1 << 16)
            {
                workers
            } else {
                1
            };
            general_rows_dense(block, w, out, row_workers);
        }
        if !par::lower_columns(out, workers, |j, col| {
            col[j..].iter().all(|v| v.is_finite())
        }) {
            // Serial pass for the error of the first offending column.
            for j in 0..self.m {
                crate::finite(&out.col_as_slice(j)[j..], "Schur contraction")?;
            }
        }
        Ok(())
    }

    /// `assemble_blocks_lower_parallel_into` on one thread.
    #[cfg(test)]
    pub(crate) fn assemble_blocks_lower_into(
        &self,
        scaling: &PsdBlockDiagonal,
        out: &mut Matrix,
    ) -> Result<()> {
        self.assemble_blocks_lower_parallel_into(scaling, out, 1)
    }

    fn check_output(&self, out: &Matrix) -> Result<()> {
        if out.nrows() != self.m || out.ncols() != self.m {
            return Err(Error::new("Schur output dimension mismatch"));
        }
        Ok(())
    }
}

/// The singleton rows of a block against each other, column by column. With
/// 32 or more they go by coefficient-column buckets, on `workers` threads
/// over contiguous column ranges from 128 on.
fn singletons_dense(block: &Block, w: &Matrix, out: &mut Matrix, workers: usize) {
    let n = block.singletons.len();
    if n < 32 {
        for q in 0..n {
            let (j, b) = &block.singletons[q];
            let col = out.col_as_slice_mut(*j);
            let w_br = w.col_as_slice(b.row);
            let w_bc = w.col_as_slice(b.col);
            for (i, a) in &block.singletons[q..] {
                let coefficient = a.value * b.value;
                col[*i] += 2.0
                    * (coefficient * w_br[a.row] * w_bc[a.col]
                        + coefficient * w_bc[a.row] * w_br[a.col]);
            }
        }
        return;
    }
    let workers = if workers > 1 && n >= 128 { workers } else { 1 };
    let cols = par::columns(out.as_mut(), block.singletons.iter().map(|(j, _)| *j));
    let per = n.div_ceil(workers);
    let mut chunks = Vec::new();
    let mut cols = cols.into_iter();
    for q0 in (0..n).step_by(per) {
        chunks.push((q0, cols.by_ref().take(per).collect::<Vec<_>>()));
    }
    par::for_each(workers, chunks, |(q0, cols)| {
        let first_j = block.singletons[q0].0;
        let mut cursors: Vec<usize> = block
            .sing_buckets
            .iter()
            .map(|b| b.rows.partition_point(|&i| i < first_j))
            .collect();
        for (q, col) in (q0..).zip(cols) {
            let (j, b) = &block.singletons[q];
            rows::singleton_col_bucketed(*j, b, w, &block.sing_buckets, &mut cursors, col);
        }
    });
}

/// The general rows of a block with its dense-storage kernel, on `workers`
/// threads. Row `p` owns Schur column `j = rows[p].0` for its targets
/// `i >= j`; groups of `GATHER_BATCH` rows go to the workers in turn (and
/// share a batched gather with the GEMM kernel). The few singleton targets
/// above `j` are added afterwards by source column, which restores the
/// serial order, so the result does not depend on `workers`.
fn general_rows_dense(block: &Block, w: &Matrix, out: &mut Matrix, workers: usize) {
    if block.rows.is_empty() {
        return;
    }
    let kernel = block.dense_kernel;
    let nrows = block.rows.len();
    let mut per_worker: Vec<Vec<(usize, &mut [f64])>> = (0..workers).map(|_| Vec::new()).collect();
    let cols = par::columns(out.as_mut(), block.rows.iter().map(|(j, _)| *j));
    for (p, col) in cols.into_iter().enumerate() {
        per_worker[(p / GATHER_BATCH) % workers].push((p, col));
    }
    let lists = par::run_pool(
        workers,
        per_worker,
        || (RowWork::default(), GatherBatch::default(), Vec::new()),
        |(work, batch, deferred), assigned| {
            for (p, col) in assigned {
                let group_end = ((p / GATHER_BATCH + 1) * GATHER_BATCH).min(nrows);
                let batch_len = if kernel == RowKernel::Gemm {
                    group_end - p
                } else {
                    1
                };
                rows::general_row_into(block, w, p, kernel, batch_len, work, batch, col, deferred);
            }
        },
    );
    let mut deferred: Vec<(usize, usize, f64)> =
        lists.into_iter().flat_map(|(_, _, d)| d).collect();
    // Stable by source column, which restores the serial accumulation order.
    deferred.sort_by_key(|&(_, j, _)| j);
    for (i, j, value) in deferred {
        out[(j, i)] += value;
    }
}
