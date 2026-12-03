//! Small PSD blocks (side 2..=`SMALL_SIDE`) of the Schur assembly.
use super::block::{Block, Entry};
use super::{gram, par};
use crate::linalg::Matrix;
use colmat::MatMut;

/// Blocks up to this side are assembled by `SmallPart`.
pub(super) const SMALL_SIDE: usize = 8;

/// Blocks of side 2..=`SMALL_SIDE` (small PSD blocks, e.g. J=3 cap blocks).
/// All of them are assembled together by the Gram kernel
/// (`gram::SmallGram`) on either storage.
///
/// When a scaling block has no Cholesky factor, dense storage falls back to
/// the `K` kernel: row `i` of block `b` is its svec coefficient vector `f_i`
/// (length `t = s(s+1)/2`), and the block's Schur contribution is `F K F'`
/// with `K[(p,q),(r,u)] = tr(E_pq W E_ru W)`. Column `j` of the lower
/// triangle gets `f_i . (K f_j)` for the rows `i >= j` of every block that
/// contains `j`, so all writes for one column stay inside that column.
#[derive(Default)]
pub(super) struct SmallPart {
    /// Whether block `b` is handled here.
    fast: Vec<bool>,
    /// Per local block `k`: global block index and side.
    pub(super) block_of: Vec<usize>,
    side: Vec<usize>,
    /// Rows of local block `k` (sorted) live in `rptr[k]..rptr[k + 1]` of
    /// `rows`; their coefficient vectors at `fptr[k] + q * t` in `f`.
    rptr: Vec<usize>,
    rows: Vec<usize>,
    fptr: Vec<usize>,
    f: Vec<f64>,
    /// Per equality row `j`: `(k, position of j in block k's row list)`.
    jptr: Vec<usize>,
    jent: Vec<(usize, usize)>,
    /// The same blocks for the Gram kernel.
    pub(super) gram: gram::SmallGram,
}

#[inline]
fn svec_index(p: usize, q: usize) -> usize {
    let (p, q) = (p.min(q), p.max(q));
    q * (q + 1) / 2 + p
}

impl SmallPart {
    /// Takes the blocks of side 2..=`SMALL_SIDE` not marked in `skip`.
    pub(super) fn new(m: usize, blocks: &[Block], skip: &[bool]) -> Self {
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
        d.gram = gram::SmallGram::new(
            m,
            d.block_of
                .iter()
                .map(|&b| gram::GramBlock::new(&blocks[b]))
                .collect(),
        );
        d
    }

    pub(super) fn is_empty(&self) -> bool {
        self.block_of.is_empty()
    }

    pub(super) fn takes(&self, block: usize) -> bool {
        self.fast.get(block).copied().unwrap_or(false)
    }

    /// The scalings of the local blocks.
    pub(super) fn scalings<'a>(&self, blocks: &[&'a Matrix]) -> Vec<&'a Matrix> {
        self.block_of.iter().map(|&b| blocks[b]).collect()
    }

    /// Adds the small blocks' lower contribution into the dense `out`: the
    /// Gram kernel, or the `K` kernel when a scaling has no Cholesky factor.
    pub(super) fn assemble_dense(&self, blocks: &[&Matrix], out: &mut Matrix, workers: usize) {
        if self
            .gram
            .assemble_lower(
                &self.scalings(blocks),
                &mut gram::Target::Dense(out),
                workers,
            )
            .expect("a dense target has no pattern to miss")
        {
            return;
        }
        self.assemble_k(blocks, out, workers);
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

    /// The `K` kernel into the lower triangle of `out`, column chunks of
    /// about equal cost on `workers` threads.
    fn assemble_k(&self, blocks: &[&Matrix], out: &mut Matrix, workers: usize) {
        let m = out.nrows();
        let (kptr, kk) = self.kernels(blocks);
        let cost: Vec<f64> = (0..m)
            .map(|j| {
                self.jent[self.jptr[j]..self.jptr[j + 1]]
                    .iter()
                    .map(|&(k, pos)| {
                        let t = self.side[k] * (self.side[k] + 1) / 2;
                        (self.rptr[k + 1] - self.rptr[k] - pos) * t + t * t
                    })
                    .sum::<usize>() as f64
            })
            .collect();
        let fill = |(j0, mut cols): (usize, MatMut<'_, f64>)| {
            let mut g = [0.0f64; SMALL_SIDE * (SMALL_SIDE + 1) / 2];
            for c in 0..cols.ncols() {
                self.fill_column(j0 + c, &kptr, &kk, par::col_slice(cols.as_mut(), c), &mut g);
            }
        };
        if workers <= 1 || cost.iter().sum::<f64>() < (1 << 16) as f64 {
            fill((0, out.as_mut()));
            return;
        }
        let bounds = par::balanced_bounds(&cost, workers * 4);
        par::for_each(workers, par::column_ranges(out.as_mut(), &bounds), fill);
    }
}
