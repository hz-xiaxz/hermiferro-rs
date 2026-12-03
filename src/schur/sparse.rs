//! Column-parallel assembly of the lower Schur triangle into sparse (CSC)
//! storage over a fixed pattern, with scalar blocks optionally split off.
use super::block::RowKernel;
use super::deferred::DeferredCache;
use super::rows::{self, Deferred, GATHER_BATCH, GatherBatch, RowWork};
use super::{SparseSchur, gram, par};
use crate::block_diagonal::PsdBlockDiagonal;
use crate::linalg::Matrix;
use crate::{Error, Result};
use std::collections::HashMap;
use std::time::Instant;

/// Plan for `SparseSchur::assemble_sparse_parallel` (see `sparse_plan`).
///
/// The column pass assembles the scalar runs' short columns, the singleton
/// rows and the general rows of the per-row blocks. The Gram kernels
/// (`schur::gram`) add the rest afterwards: the small blocks, the long
/// orthant columns of each run and the Gram blocks.
pub(crate) struct SparsePlan {
    /// Total estimated assembly work (`cost` summed).
    pub(crate) work: f64,
    /// Contributions to rows above the source column (applied after the
    /// column-parallel pass).
    pub(crate) deferred: usize,
    m: usize,
    /// Per `DiagPart` coordinate: left out (split off as a dense column).
    diag_skip: Vec<bool>,
    /// Per Schur column `j`: `(block, general row p)` of the column-pass
    /// blocks whose row `p` is equality row `j` ...
    gptr: Vec<usize>,
    gent: Vec<(u32, u32)>,
    /// ... and `(block, singleton q)` likewise.
    sptr: Vec<usize>,
    sent: Vec<(u32, u32)>,
    /// Estimated work per column, for load balance.
    cost: Vec<f64>,
    deferred_cache: DeferredCache,
}

/// Seconds per phase of the last sparse assembly; the column-pass phases are
/// summed over workers.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct AsmPhases {
    pub(crate) scalar: f64,
    pub(crate) singleton: f64,
    pub(crate) general: f64,
    pub(crate) gather: f64,
    /// Deferred entries (after the column pass).
    pub(crate) deferred: f64,
    /// The Gram kernels' parts (`add_gram_sparse`).
    pub(crate) gram: f64,
    /// Wall time of the column pass.
    pub(crate) fill_wall: f64,
}

/// Per-worker state of the column pass.
#[derive(Default)]
struct Worker {
    scratch: Vec<f64>,
    work: RowWork,
    cursors: Vec<usize>,
    /// Batched gathers by block: the rows of a block interleave with other
    /// blocks' rows across the columns of a chunk.
    batches: HashMap<u32, GatherBatch>,
    phases: AsmPhases,
}

impl SparseSchur {
    /// Plan for `assemble_sparse_parallel`, leaving out the scalar blocks
    /// marked in `exclude` (indexed by block; empty excludes none).
    pub(crate) fn sparse_plan(&self, exclude: &[bool]) -> Result<SparsePlan> {
        self.check_not_released()?;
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
        let mut deferred = 0usize;
        for (b, block) in self.blocks.iter().enumerate() {
            if !self.in_column_pass(b) {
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
                deferred += block.singletons.partition_point(|(i, _)| *i < *j);
            }
        }
        for (j, c) in cost.iter_mut().enumerate() {
            if !self.diag.jptr.is_empty() {
                for &(k, _, pos) in &self.diag.jent[self.diag.jptr[j]..self.diag.jptr[j + 1]] {
                    if !diag_skip[k] && !self.diag.dense_k[k] {
                        *c += (self.diag.kptr[k + 1] - self.diag.kptr[k] - pos) as f64;
                    }
                }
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
        let (gptr, gent) = flatten(per_row_g);
        let (sptr, sent) = flatten(per_row_s);
        Ok(SparsePlan {
            deferred,
            work: cost.iter().sum(),
            m,
            diag_skip,
            gptr,
            gent,
            sptr,
            sent,
            cost,
            deferred_cache: DeferredCache::default(),
        })
    }

    /// Whether the column pass assembles block `b`'s rows (not the scalar
    /// runs, the small blocks or the Gram blocks).
    fn in_column_pass(&self, b: usize) -> bool {
        !self.diag.is_fast(b) && !self.small.takes(b) && !self.gram_takes(b)
    }

    /// Assembles the lower triangle of the Schur matrix without the excluded
    /// scalar blocks into CSC `values` over the pattern `(col_ptr, row_idx)`,
    /// which must contain every co-occurring row pair of the included blocks.
    ///
    /// Columns are filled in parallel: each worker accumulates whole columns
    /// in a private dense scratch column and gathers it into `values`. The few
    /// contributions of a general row to singleton rows above it are deferred
    /// and added afterwards in source-column order, then the Gram kernels add
    /// their parts; the result does not depend on the thread count.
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
        self.check_scalings(&blocks)?;
        let m = self.m;
        if plan.m != m || col_ptr.len() != m + 1 || values.len() != row_idx.len() {
            return Err(Error::new("sparse Schur plan dimension mismatch"));
        }
        let workers = threads.max(1);
        let hdiag = self.diag.scalings(&blocks).0;
        // Column chunks of roughly equal estimated cost, handed out dynamically.
        let bounds = par::balanced_bounds(&plan.cost, if workers == 1 { 1 } else { workers * 8 });
        let chunks: Vec<_> = par::value_ranges(values, col_ptr, &bounds)
            .into_iter()
            .enumerate()
            .collect();
        let lists: Vec<std::sync::Mutex<Deferred>> = (0..chunks.len())
            .map(|_| std::sync::Mutex::new(Vec::new()))
            .collect();
        let t_fill = Instant::now();
        let states = par::run_pool(
            workers,
            chunks,
            || Worker {
                scratch: vec![0.0; m],
                ..Default::default()
            },
            |worker, (c, vals)| {
                let mut deferred = lists[c].lock().unwrap();
                self.fill_chunk(
                    plan,
                    &blocks,
                    &hdiag,
                    (bounds[c], bounds[c + 1]),
                    col_ptr,
                    row_idx,
                    vals,
                    worker,
                    &mut deferred,
                );
            },
        );
        let mut ph = AsmPhases {
            fill_wall: t_fill.elapsed().as_secs_f64(),
            ..Default::default()
        };
        for s in &states {
            ph.scalar += s.phases.scalar;
            ph.singleton += s.phases.singleton;
            ph.general += s.phases.general;
            ph.gather += s.phases.gather;
        }
        // Chunks hold increasing column ranges and each lists its entries in
        // column order, so this order does not depend on the thread count.
        let t = Instant::now();
        let lists: Vec<Deferred> = lists.into_iter().map(|l| l.into_inner().unwrap()).collect();
        plan.deferred_cache
            .add(&lists, &bounds, col_ptr, row_idx, values, workers)?;
        ph.deferred = t.elapsed().as_secs_f64();
        let t = Instant::now();
        self.add_gram_sparse(plan, &blocks, col_ptr, row_idx, values, workers)?;
        ph.gram = t.elapsed().as_secs_f64();
        *self.last_phase.lock().unwrap() = ph;
        crate::finite(values, "Schur contraction")
    }

    /// The column pass over Schur columns `j0..j1` into their CSC values
    /// `vals`, with `worker`'s scratch column (all zero between columns).
    #[allow(clippy::too_many_arguments)]
    fn fill_chunk(
        &self,
        plan: &SparsePlan,
        blocks: &[&Matrix],
        hdiag: &[f64],
        (j0, j1): (usize, usize),
        col_ptr: &[usize],
        row_idx: &[usize],
        vals: &mut [f64],
        worker: &mut Worker,
        deferred: &mut Deferred,
    ) {
        let Worker {
            scratch,
            work,
            cursors,
            batches,
            phases,
        } = worker;
        let base = col_ptr[j0];
        let d = &self.diag;
        for j in j0..j1 {
            let t0 = Instant::now();
            // Scalar runs: the short columns (the long ones are Gram parts).
            if !d.jptr.is_empty() {
                for &(k, a, pos) in &d.jent[d.jptr[j]..d.jptr[j + 1]] {
                    if plan.diag_skip[k] || d.dense_k[k] {
                        continue;
                    }
                    let s = a * hdiag[k];
                    for t in d.kptr[k] + pos..d.kptr[k + 1] {
                        scratch[d.krow[t]] += d.kval[t] * s;
                    }
                }
            }
            let t1 = Instant::now();
            for &(b, q) in &plan.sent[plan.sptr[j]..plan.sptr[j + 1]] {
                let block = &self.blocks[b as usize];
                let w = blocks[b as usize];
                let (_, bq) = &block.singletons[q as usize];
                if block.singletons.len() >= 32 {
                    cursors.clear();
                    cursors.extend(
                        block
                            .sing_buckets
                            .iter()
                            .map(|bk| bk.rows.partition_point(|&i| i < j)),
                    );
                    rows::singleton_col_bucketed(j, bq, w, &block.sing_buckets, cursors, scratch);
                    continue;
                }
                let w_br = w.col_as_slice(bq.row);
                let w_bc = w.col_as_slice(bq.col);
                let b_val = 2.0 * bq.value;
                for (i, a) in &block.singletons[q as usize..] {
                    let coeff = a.value * b_val;
                    scratch[*i] += coeff * (w_br[a.row] * w_bc[a.col] + w_bc[a.row] * w_br[a.col]);
                }
            }
            let t2 = Instant::now();
            for &(b, p) in &plan.gent[plan.gptr[j]..plan.gptr[j + 1]] {
                let block = &self.blocks[b as usize];
                let p = p as usize;
                let kernel = block.kernels[p];
                // Consecutive GEMM rows of the block whose columns lie in
                // this chunk share one batched target gather.
                let mut batch_len = 1;
                if kernel == RowKernel::Gemm {
                    while batch_len < GATHER_BATCH
                        && p + batch_len < block.rows.len()
                        && block.rows[p + batch_len].0 < j1
                        && block.kernels[p + batch_len] == RowKernel::Gemm
                    {
                        batch_len += 1;
                    }
                }
                rows::general_row_into(
                    block,
                    blocks[b as usize],
                    p,
                    kernel,
                    batch_len,
                    work,
                    batches.entry(b).or_default(),
                    scratch,
                    deferred,
                );
            }
            let t3 = Instant::now();
            for t in col_ptr[j]..col_ptr[j + 1] {
                let r = row_idx[t];
                vals[t - base] = scratch[r];
                scratch[r] = 0.0;
            }
            debug_assert!(
                scratch.iter().all(|&x| x == 0.0),
                "sparse Schur contribution outside the pattern in column {j}"
            );
            phases.scalar += (t1 - t0).as_secs_f64();
            phases.singleton += (t2 - t1).as_secs_f64();
            phases.general += (t3 - t2).as_secs_f64();
            phases.gather += t3.elapsed().as_secs_f64();
        }
    }

    /// Adds the parts the column pass leaves to the Gram kernels into the
    /// CSC values: small blocks, long orthant columns of each run (not the
    /// split-off ones), then the Gram blocks in block order. Fails if a
    /// scaling block has no Cholesky factor; the caller then falls back to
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
        if !self.small.is_empty()
            && !self.small.gram.assemble_lower(
                &self.small.scalings(blocks),
                &mut target,
                workers,
            )?
        {
            return Err(no_factor());
        }
        let diag_g = self.diag.scalings(blocks).1;
        for (run, dense) in self.diag.runs.iter().zip(&self.diag.dense) {
            if let Some(cols) = dense {
                cols.assemble(
                    &diag_g[run.clone()],
                    run.start,
                    &plan.diag_skip,
                    &mut target,
                    workers,
                )?;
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

    /// Serial reference: assemble every block's per-row kernels directly
    /// into a sparse lower-triangle Schur solver through its per-entry
    /// interface.
    #[cfg(test)]
    pub(crate) fn assemble_blocks_sparse_into(
        &self,
        scaling: &PsdBlockDiagonal,
        sparse: &mut crate::schur_factor::SparseSchurSolver,
    ) -> Result<()> {
        self.check_not_released()?;
        let blocks: Vec<&Matrix> = scaling.blocks().iter().collect();
        self.check_scalings(&blocks)?;
        sparse.clear_values();
        let mut work = RowWork::default();
        let mut col = vec![0.0; self.m];
        for (block, &w) in self.blocks.iter().zip(&blocks) {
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
            for (p, &(j, _)) in block.rows.iter().enumerate() {
                let mut deferred = Vec::new();
                rows::general_row_into(
                    block,
                    w,
                    p,
                    block.kernels[p],
                    1,
                    &mut work,
                    &mut GatherBatch::default(),
                    &mut col,
                    &mut deferred,
                );
                for (i, j, value) in deferred {
                    sparse.add_entry(i, j, value)?;
                }
                for i in block.row_targets(p).filter(|&i| i >= j) {
                    sparse.add_entry(i, j, std::mem::take(&mut col[i]))?;
                }
            }
        }
        Ok(())
    }
}
