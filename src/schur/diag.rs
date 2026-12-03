//! The 1x1 blocks (scalar or orthant coordinates) of the Schur assembly.
use super::block::Block;
use super::{gram, par};
use crate::linalg::Matrix;
use colmat::MatMut;

/// The 1x1 blocks (scalar or orthant coordinates). Their lower Schur
/// contribution is A' D A with D diagonal. A large run of consecutive 1x1
/// blocks is assembled one Schur column at a time, so writes stay inside that
/// column and columns run in parallel; a small run keeps the per-block pair loop.
///
/// Each run is assembled at the position of its first block, and each entry
/// receives the same products, `(a_i a_j) w w`, in the same block order as the
/// per-block pair loop. The lower triangle is therefore bitwise identical to
/// that loop for every thread count.
#[derive(Default)]
pub(super) struct DiagPart {
    /// Whether block `b` is assembled here.
    pub(super) fast: Vec<bool>,
    /// Block index of each local coordinate `k`, in increasing order.
    pub(super) block_of: Vec<usize>,
    /// CSC over local coordinates: sorted equality rows and coefficients.
    pub(super) kptr: Vec<usize>,
    pub(super) krow: Vec<usize>,
    pub(super) kval: Vec<f64>,
    /// Per equality row `j`: `(k, a_jk, position of j in coordinate k's list)`,
    /// in increasing `k`.
    pub(super) jptr: Vec<usize>,
    pub(super) jent: Vec<(usize, f64, usize)>,
    /// Maximal ranges of local coordinates whose blocks are consecutive.
    pub(super) runs: Vec<std::ops::Range<usize>>,
    /// Per run: its longest columns, assembled as one dense Gram product.
    pub(super) dense: Vec<Option<gram::DenseCols>>,
    /// Whether local coordinate `k` is in a `dense` set.
    pub(super) dense_k: Vec<bool>,
    /// Proportional columns (same rows, `a_k = rho_k a_r`, e.g. the x+ / x-
    /// halves of a free variable) of one run add `(sum_k rho_k^2 h_k) a_r a_r'`
    /// to the Schur matrix: `rep[k]` is the first coordinate `r` of `k`'s
    /// group, `rho2[k]` is `rho_k^2`. Members (`rep[k] != k`) are left out of
    /// `jent` and of the dense Gram columns. `HF_ORTH_MERGE=0` disables.
    pub(super) rep: Vec<usize>,
    pub(super) rho2: Vec<f64>,
    /// Groups with more than one coordinate: `groups[g]` lists them, `rep` first.
    pub(super) groups: Vec<Vec<usize>>,
    /// Group index of each representative of a merged group.
    pub(super) group_of: std::collections::HashMap<usize, usize>,
}

impl DiagPart {
    /// Below this many lower-triangle products a run uses the pair loop.
    pub(super) const COLUMN_MIN_WORK: usize = 1 << 16;

    pub(super) fn new(m: usize, blocks: &[Block]) -> Self {
        let mut d = DiagPart {
            fast: vec![false; blocks.len()],
            kptr: vec![0],
            ..Default::default()
        };
        let mut per_row: Vec<Vec<(usize, f64, usize)>> = vec![Vec::new(); m];
        for (b, block) in blocks.iter().enumerate() {
            if block.side != 1
                || !block.singletons.is_empty()
                || block.rows.iter().any(|(_, e)| e.len() != 1)
            {
                continue;
            }
            d.fast[b] = true;
            let k = d.block_of.len();
            if k == 0 || d.block_of[k - 1] + 1 != b {
                d.runs.push(k..k);
            }
            d.runs.last_mut().unwrap().end = k + 1;
            d.block_of.push(b);
            for (pos, (j, e)) in block.rows.iter().enumerate() {
                per_row[*j].push((k, e[0].value, pos));
                d.krow.push(*j);
                d.kval.push(e[0].value);
            }
            d.kptr.push(d.krow.len());
        }
        if d.block_of.is_empty() {
            return DiagPart::default();
        }
        d.merge_proportional();
        d.jptr.push(0);
        for r in per_row {
            d.jent
                .extend(r.into_iter().filter(|&(k, _, _)| d.rep[k] == k));
            d.jptr.push(d.jent.len());
        }
        d.dense_k = vec![false; d.block_of.len()];
        d.dense = d
            .runs
            .iter()
            .map(|run| gram::DenseCols::choose(m, run.clone(), &d.kptr, &d.krow, &d.kval, &d.rep))
            .collect();
        for cols in d.dense.iter().flatten() {
            for &k in &cols.ks {
                d.dense_k[k] = true;
            }
        }
        d
    }

    pub(super) fn is_fast(&self, block: usize) -> bool {
        self.fast.get(block).copied().unwrap_or(false)
    }

    /// Finds the groups of proportional coordinates within each run (see `rep`).
    fn merge_proportional(&mut self) {
        let n = self.block_of.len();
        self.rep = (0..n).collect();
        self.rho2 = vec![1.0; n];
        if std::env::var("HF_ORTH_MERGE").as_deref() == Ok("0") {
            return;
        }
        for run in self.runs.clone() {
            let mut first: std::collections::HashMap<(&[usize], Vec<u64>), usize> =
                std::collections::HashMap::new();
            for k in run {
                let (rows, vals) = (
                    &self.krow[self.kptr[k]..self.kptr[k + 1]],
                    &self.kval[self.kptr[k]..self.kptr[k + 1]],
                );
                if vals.is_empty() || vals[0] == 0.0 || !vals[0].is_finite() {
                    continue;
                }
                let key: Vec<u64> = vals.iter().map(|&v| (v / vals[0]).to_bits()).collect();
                match first.entry((rows, key)) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(k);
                    }
                    std::collections::hash_map::Entry::Occupied(e) => {
                        let r = *e.get();
                        let rv = &self.kval[self.kptr[r]..self.kptr[r + 1]];
                        let rho = vals[0] / rv[0];
                        // Exactly proportional only (e.g. rho = -1).
                        if vals.iter().zip(rv).all(|(&v, &w)| v == rho * w) {
                            self.rep[k] = r;
                            self.rho2[k] = rho * rho;
                        }
                    }
                }
            }
        }
        for k in 0..n {
            let r = self.rep[k];
            if r != k {
                let g = match self.group_of.get(&r) {
                    Some(&g) => g,
                    None => {
                        self.groups.push(vec![r]);
                        self.group_of.insert(r, self.groups.len() - 1);
                        self.groups.len() - 1
                    }
                };
                self.groups[g].push(k);
            }
        }
        if std::env::var_os("HF_PROF").is_some() {
            let merged: usize = self.groups.iter().map(|g| g.len() - 1).sum();
            eprintln!(
                "HF_ORTH_MERGE {} groups absorb {merged} of {n} scalar coordinates",
                self.groups.len()
            );
        }
    }

    /// Diagonal scalings of the representatives: `h[k] = sum rho^2 w^2` over
    /// `k`'s group and `g[k] = sqrt(h[k])` (`w` itself, bitwise, when `k`
    /// is alone); members get 0.
    pub(super) fn scalings(&self, blocks: &[&Matrix]) -> (Vec<f64>, Vec<f64>) {
        let n = self.block_of.len();
        let mut g: Vec<f64> = self.block_of.iter().map(|&b| blocks[b][(0, 0)]).collect();
        let mut h: Vec<f64> = g.iter().map(|&w| w * w).collect();
        for members in &self.groups {
            let r = members[0];
            let mut sum = h[r];
            for &k in &members[1..] {
                sum += self.rho2[k] * h[k];
                h[k] = 0.0;
                g[k] = 0.0;
            }
            h[r] = sum;
            g[r] = sum.sqrt();
        }
        debug_assert_eq!((h.len(), g.len()), (n, n));
        (h, g)
    }

    /// Effective scaling `g` of representative block `b` (see `scalings`).
    pub(super) fn scalar_g(&self, b: usize, scale: impl Fn(usize) -> f64) -> f64 {
        let w = scale(b);
        let Ok(k) = self.block_of.binary_search(&b) else {
            return w;
        };
        let Some(&gi) = self.group_of.get(&k) else {
            return w;
        };
        let members = &self.groups[gi];
        let mut sum = w * w;
        for &q in &members[1..] {
            let wq = scale(self.block_of[q]);
            sum += self.rho2[q] * (wq * wq);
        }
        sum.sqrt()
    }

    /// The run whose first block is `block`, if any.
    pub(super) fn run_starting_at(&self, block: usize) -> Option<std::ops::Range<usize>> {
        self.runs
            .binary_search_by_key(&block, |run| self.block_of[run.start])
            .ok()
            .map(|i| self.runs[i].clone())
    }

    /// Run entries of Schur column `j`: `(k, a_jk, position)` with `k` in `run`.
    fn column_entries(
        &self,
        run: &std::ops::Range<usize>,
        j: usize,
    ) -> impl Iterator<Item = &(usize, f64, usize)> {
        let entries = &self.jent[self.jptr[j]..self.jptr[j + 1]];
        let first = entries.partition_point(|e| e.0 < run.start);
        entries[first..].iter().take_while(|e| e.0 < run.end)
    }

    fn fill_columns(
        &self,
        run: &std::ops::Range<usize>,
        w: &[f64],
        j0: usize,
        mut cols: MatMut<'_, f64>,
    ) {
        for c in 0..cols.ncols() {
            let j = j0 + c;
            let col = par::col_slice(cols.as_mut(), c);
            for &(k, a, pos) in self.column_entries(run, j) {
                if self.dense_k[k] {
                    continue;
                }
                let wk = w[k - run.start];
                for t in self.kptr[k] + pos..self.kptr[k + 1] {
                    // Same operands and order as the pair loop's (true, true) case.
                    col[self.krow[t]] += self.kval[t] * a * wk * wk;
                }
            }
        }
    }

    /// Adds the lower triangle of one run's A' D A into `out`, with D_k = w_k^2.
    pub(super) fn assemble_run(
        &self,
        run: std::ops::Range<usize>,
        blocks: &[&Matrix],
        out: &mut Matrix,
        workers: usize,
    ) {
        let w: Vec<f64> = self.scalings(blocks).1[run.clone()].to_vec();
        let work: usize = run
            .clone()
            .map(|k| {
                let n = self.kptr[k + 1] - self.kptr[k];
                n * (n + 1) / 2
            })
            .sum();
        if work < Self::COLUMN_MIN_WORK {
            for k in run.clone().filter(|&k| self.rep[k] == k) {
                let wk = w[k - run.start];
                for p in self.kptr[k]..self.kptr[k + 1] {
                    let (i, a) = (self.krow[p], self.kval[p]);
                    for q in self.kptr[k]..=p {
                        out[(i, self.krow[q])] += a * self.kval[q] * wk * wk;
                    }
                }
            }
            return;
        }
        if let Some(cols) = self
            .runs
            .iter()
            .position(|r| *r == run)
            .and_then(|i| self.dense[i].as_ref())
        {
            cols.assemble(&w, run.start, &[], &mut gram::Target::Dense(out), workers)
                .expect("a dense target has no pattern to miss");
        }
        if workers <= 1 {
            self.fill_columns(&run, &w, 0, out.as_mut());
            return;
        }
        // Several chunks of roughly equal cost per worker, handed out
        // dynamically; `cost` leaves out the dense columns.
        let cost: Vec<f64> = (0..out.nrows())
            .map(|j| {
                self.column_entries(&run, j)
                    .filter(|&&(k, _, _)| !self.dense_k[k])
                    .map(|&(k, _, pos)| self.kptr[k + 1] - self.kptr[k] - pos)
                    .sum::<usize>() as f64
            })
            .collect();
        let bounds = par::balanced_bounds(&cost, workers * 4);
        par::for_each(
            workers,
            par::column_ranges(out.as_mut(), &bounds),
            |(j0, cols)| self.fill_columns(&run, &w, j0, cols),
        );
    }
}
