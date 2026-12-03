//! Assembly of the block Schur matrix `M = B H B'` (`H` the block-diagonal
//! cone scaling) from sparse coefficients, without dense constraint
//! matrices.
//!
//! Each cone block's rows are assembled by one of these kernels:
//! - `diag`: runs of 1x1 (scalar or orthant) blocks, `A' D A` column by
//!   column; their longest columns as one dense Gram product (`gram::DenseCols`);
//! - `small`: PSD blocks of side 2..=8, all at once by `gram::SmallGram`;
//! - `gram`: larger blocks where the whole-block Gram (SYRK) kernel is
//!   estimated cheaper (`gram::GramBlock`);
//! - `rows`: the remaining blocks' singleton and general rows by the per-row
//!   F1/F2/F3 kernels.
//!
//! `dense` assembles into a dense matrix, `sparse` into a CSC pattern
//! (optionally with scalar columns split off); `par` holds the shared thread
//! helpers. Every path gives the same bits for every thread count.
use crate::block_diagonal::PsdBlockDiagonal;
use crate::linalg::{Matrix, check_symmetric};
use crate::{BlockPsdEquality, Error, Result};

mod block;
mod deferred;
mod dense;
mod diag;
mod gram;
mod par;
mod rows;
mod small;
mod sparse;
#[cfg(test)]
mod tests;

use block::{Block, Entry};
use diag::DiagPart;
use small::SmallPart;
pub(crate) use sparse::{AsmPhases, SparsePlan};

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

pub struct SparseSchur {
    /// Phase times of the last sparse assembly (`HF_SCHUR_LOG`).
    pub(crate) last_phase: std::sync::Mutex<AsmPhases>,
    m: usize,
    blocks: Vec<Block>,
    diag: DiagPart,
    small: SmallPart,
    /// Per block: its whole-block Gram kernel, where it can win.
    gram: Vec<Option<gram::GramBlock>>,
    /// Set by `release_fast_block_entries`: the entry lists of the blocks
    /// that `diag` and `small` assemble are gone.
    released: bool,
}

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
            let value = coef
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
                    value,
                },
            ));
        }
        crate::prof::mark("asm_new:rows");
        let blocks = block::build_blocks(rows, &form.blocks, threads);
        crate::prof::mark("asm_new:blocks");
        let diag = DiagPart::new(m, &blocks);
        crate::prof::mark("asm_new:diag");
        let small = SmallPart::new(m, &blocks, &diag.fast);
        crate::prof::mark("asm_new:small");
        let gram = blocks
            .iter()
            .enumerate()
            .map(|(b, block)| {
                let taken = diag.is_fast(b) || small.takes(b);
                (!taken && block.side >= 2 && gram::GramBlock::candidate(block))
                    .then(|| gram::GramBlock::new(block))
            })
            .collect();
        crate::prof::mark("asm_new:gram");
        let schur = Self {
            last_phase: std::sync::Mutex::new(AsmPhases::default()),
            m,
            blocks,
            diag,
            small,
            gram,
            released: false,
        };
        if crate::prof::on() {
            let gram = schur.gram.iter().flatten().filter(|g| g.wanted(1)).count();
            let psd = (0..schur.blocks.len())
                .filter(|&b| schur.blocks[b].side >= 2 && !schur.small.takes(b))
                .count();
            eprintln!(
                "HF_PROF kernels gram={gram} rows={} small={}",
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

    /// One symmetric scaling block of the right side per cone block.
    fn check_scalings(&self, blocks: &[&Matrix]) -> Result<()> {
        if blocks.len() != self.blocks.len() {
            return Err(Error::new("Schur scaling block count mismatch"));
        }
        for (block, &w) in self.blocks.iter().zip(blocks) {
            check_symmetric(w)?;
            if w.nrows() != block.side {
                return Err(Error::new("Schur scaling side mismatch"));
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
            if self.diag.is_fast(b) || self.small.takes(b) {
                *block = block.released();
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

    /// Number of equality rows (the Schur matrix order).
    pub(crate) fn equality_rows(&self) -> usize {
        self.m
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

    /// Whether block `b` is assembled by the Gram kernel (any storage).
    fn gram_takes(&self, b: usize) -> bool {
        !self.diag.is_fast(b)
            && !self.small.takes(b)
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
}
