//! Per-block coefficient storage: the equality rows of one cone block, split
//! into singleton rows (one off-diagonal coefficient) and general rows, with
//! the per-row kernel choice and the flat target lists the kernels read.
use super::par;

/// One upper-triangle matrix entry; off-diagonals imply the transpose entry.
#[derive(Clone)]
pub(super) struct Entry {
    pub(super) row: usize,
    pub(super) col: usize,
    pub(super) value: f64,
}

/// The singleton rows of a block whose coefficient sits in matrix column
/// `col`: Schur rows, matrix rows and values, in increasing Schur row.
pub(super) struct ColBucket {
    pub(super) col: usize,
    pub(super) rows: Vec<usize>,
    pub(super) r: Vec<usize>,
    pub(super) val: Vec<f64>,
}

pub(super) struct Block {
    pub(super) side: usize,
    /// General rows `(Schur row, entries)`, in increasing Schur row.
    pub(super) rows: Vec<(usize, Vec<Entry>)>,
    /// Singleton rows `(Schur row, entry)`, in increasing Schur row.
    pub(super) singletons: Vec<(usize, Entry)>,
    pub(super) sing_buckets: Vec<ColBucket>,
    /// Per general row: distinct matrix indices of its entries (first
    /// appearance order) and the contraction kernel chosen for it by
    /// estimated cost (sparse storage).
    pub(super) touched: Vec<Vec<usize>>,
    pub(super) kernels: Vec<RowKernel>,
    /// Kernel for every general row on dense storage: one triangular GEMM per
    /// row once the block is large enough, which measured faster than the
    /// per-row choice there (the cost model only pays off on sparse storage).
    pub(super) dense_kernel: RowKernel,
    /// Flat copy of the entries for the target contraction `<A_i, M>` of the
    /// GEMM kernel: column-major offset `row + col * side` into `M` and the
    /// coefficient, doubled off the diagonal (singletons: always doubled).
    /// General row `p` owns `tptr[p]..tptr[p + 1]`.
    pub(super) tptr: Vec<usize>,
    pub(super) tidx: Vec<u32>,
    pub(super) tval: Vec<f64>,
    pub(super) sidx: Vec<u32>,
    pub(super) sval: Vec<f64>,
}

/// Contraction kernel for one general row `j` of a block, after the F1/F2/F3
/// formulas of Fujisawa, Kojima and Nakata (Math. Program. 79, 1997). Each
/// computes `<A_i, W A_j W>` for the block's singleton rows and for the
/// general rows from `j` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RowKernel {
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
pub(super) const SMALL_BLOCK_SIDE: usize = 16;

/// Dense storage uses the per-row GEMM once a block has this many rows.
const DENSE_GEMM_MIN_ROWS: usize = 32;

impl RowKernel {
    /// Estimated cost of row work with this kernel (same model as `choose`).
    pub(super) fn cost(self, side: usize, nnz: usize, touched: usize, targets: usize) -> f64 {
        let (side, nnz, touched, targets) =
            (side as f64, nnz as f64, touched as f64, targets as f64);
        let setup = 2.0 * nnz * side + side * touched;
        match self {
            Self::Pairs => 3.0 * nnz * targets,
            Self::Products => setup + side * touched + targets * touched,
            Self::Gemm => setup + GEMM_FLOP_COST * 0.5 * side * side * touched + targets,
        }
    }

    /// The cheapest kernel for a row with `nnz` entries over `touched`
    /// distinct indices that contracts against `targets` entries.
    pub(super) fn choose(side: usize, nnz: usize, touched: usize, targets: usize) -> Self {
        // For small blocks the setup of F1/F2 dominates (the threshold of the
        // former whole-block GEMM path).
        if side < SMALL_BLOCK_SIDE {
            return Self::Pairs;
        }
        // Each coefficient pair reads four scattered entries of W.
        let [pairs, products, gemm] =
            [Self::Pairs, Self::Products, Self::Gemm].map(|k| k.cost(side, nnz, touched, targets));
        if pairs <= products && pairs <= gemm {
            Self::Pairs
        } else if products <= gemm {
            Self::Products
        } else {
            Self::Gemm
        }
    }
}

impl Block {
    /// The block without its entry lists (`SparseSchur::release_fast_block_entries`).
    pub(super) fn released(&self) -> Self {
        Self {
            side: self.side,
            rows: Vec::new(),
            singletons: Vec::new(),
            sing_buckets: Vec::new(),
            touched: Vec::new(),
            kernels: Vec::new(),
            dense_kernel: self.dense_kernel,
            tptr: Vec::new(),
            tidx: Vec::new(),
            tval: Vec::new(),
            sidx: Vec::new(),
            sval: Vec::new(),
        }
    }

    /// Schur rows that receive a value from general row `p`: every singleton
    /// row of the block, then the general rows from `p` on.
    pub(super) fn row_targets(&self, p: usize) -> impl Iterator<Item = usize> + '_ {
        self.singletons
            .iter()
            .map(|(i, _)| *i)
            .chain(self.rows[p..].iter().map(|(i, _)| *i))
    }

    /// Coefficient pairs the pair kernel contracts for the general rows.
    pub(super) fn general_pair_work(&self) -> usize {
        let general: usize = self.rows.iter().map(|(_, e)| e.len()).sum();
        let all = general + self.singletons.len();
        general.saturating_mul(all)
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
    let mut general = Vec::new();
    let mut singletons = Vec::new();
    let mut bucket_map: Vec<(Vec<usize>, Vec<usize>, Vec<f64>)> = (0..side)
        .map(|_| (Vec::new(), Vec::new(), Vec::new()))
        .collect();
    for (index, entries) in grouped {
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
            // First-appearance order: the GEMM kernel's `A_j W` rows follow
            // it, on every path and thread count.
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
pub(super) fn build_blocks(
    rows: Vec<Vec<(usize, Entry)>>,
    sides: &[usize],
    threads: usize,
) -> Vec<Block> {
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
    let mut runs: Vec<(usize, Run)> = vec![(0, Vec::new())];
    let mut acc = 0usize;
    for (list, &side) in rows.into_iter().zip(sides) {
        acc += list.len();
        runs.last_mut().unwrap().1.push((list, side));
        if runs.len() < nchunk && acc * nchunk >= total * runs.len() {
            runs.push((runs.len(), Vec::new()));
        }
    }
    let built: std::sync::Mutex<Vec<Vec<Block>>> =
        std::sync::Mutex::new((0..runs.len()).map(|_| Vec::new()).collect());
    par::for_each(workers, runs, |(i, run)| {
        let blocks: Vec<Block> = run
            .into_iter()
            .map(|(list, side)| build_block(list, side))
            .collect();
        built.lock().unwrap()[i] = blocks;
    });
    built.into_inner().unwrap().into_iter().flatten().collect()
}
