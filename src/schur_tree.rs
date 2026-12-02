//! Tree-parallel numeric LLT on colmat's supernodal symbolic structure.
//!
//! colmat's `factorize_supernodal_numeric_llt` is left-looking: supernode `s`
//! starts from `A`, subtracts the updates of every descendant that touches
//! its columns, then factors its diagonal block and solves the block below.
//! It runs the supernodes one after another and parallelizes only inside the
//! dense kernels, which scales poorly when most supernodes are small. Here the
//! same steps run in the same storage (so colmat's solves read the result):
//!
//! * the supernodes below the top of the tree are tasks on `threads` workers,
//!   each serial; a supernode is ready once all its children are done, and
//!   then all its descendants are done, so it reads only finished columns
//!   and writes only its own;
//! * the top supernodes (subtrees larger than `1 / (TOP_SPLIT * threads)` of
//!   the work) run in order, their updates split by target columns across
//!   threads and their triangular solve split by rows.
//!
//! Every value receives its updates in increasing descendant order, as in
//! colmat; results differ from colmat's only by the rounding of the GEMM.
use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::cholesky::llt::factor::{
    LltError, cholesky_in_place, cholesky_in_place_scratch,
};
use colmat::sparse::SymbolicSparseColMat;
use colmat::sparse::linalg::cholesky::{SymbolicCholesky, SymbolicCholeskyRaw};
use colmat::{Accum, MatMut, MatRef, Par};
use std::sync::{Condvar, Mutex};

const NONE: usize = usize::MAX;
/// A subtree with more than `1 / (TOP_SPLIT * threads)` of the flops is
/// processed in the top phase.
const TOP_SPLIT: f64 = 8.0;
/// Top supernodes with less update work than this stay serial.
const PAR_MIN_FLOPS: f64 = 2e6;
/// Diagonal blocks at least this wide use a colmat thread team.
const TEAM_MIN_COLS: usize = 384;

/// Top supernodes at least this wide solve on the pool in a pipeline.
const PIPE_MIN_COLS: usize = 512;

/// Panel width of the pipelined solves.
fn pipe_nb() -> usize {
    static NB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *NB.get_or_init(|| {
        std::env::var("HF_PIPE_NB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(128)
    })
}

/// Spins, then yields, until `counter` reaches `at_least`.
fn wait_for(counter: &std::sync::atomic::AtomicUsize, at_least: usize) {
    let mut spins = 0u32;
    while counter.load(std::sync::atomic::Ordering::Acquire) < at_least {
        if spins < 4096 {
            spins += 1;
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

pub(crate) struct TreePlan {
    pub(crate) threads: usize,
    ns: usize,
    begin: Vec<usize>,
    val_ptr: Vec<usize>,
    pat_ptr: Vec<usize>,
    pat: Vec<usize>,
    parent: Vec<usize>,
    nchild: Vec<u32>,
    upd_ptr: Vec<usize>,
    upd: Vec<u32>,
    a_ptr: Vec<usize>,
    a_src: Vec<usize>,
    a_dst: Vec<usize>,
    top: Vec<bool>,
    top_order: Vec<usize>,
    n_low: usize,
    n: usize,
    /// Update flops received by each supernode.
    recv: Vec<f64>,
    /// Permutation of the factor: `fwd[new] = old`.
    fwd: Vec<usize>,
    /// Rows of the top supernodes.
    top_row: Vec<bool>,
    /// Maximal low subtrees per solve worker (each task in increasing order).
    solve_tasks: Vec<Vec<Vec<usize>>>,
    /// Panel width and minimum supernode width of the pipelined solves.
    pipe_nb: usize,
    pipe_min_cols: usize,
    /// Persistent workers for the solves' low phases (built on first use).
    pool: std::sync::OnceLock<Option<rayon::ThreadPool>>,
}

#[derive(Clone, Copy)]
struct Ptr(*mut f64);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

impl TreePlan {
    /// `None` unless the factor is supernodal.
    pub(crate) fn new(
        symbolic_a: &SymbolicSparseColMat<usize>,
        llt: &SymbolicCholesky<usize>,
        threads: usize,
    ) -> Option<Self> {
        let SymbolicCholeskyRaw::Supernodal(sym) = llt.raw() else {
            return None;
        };
        let ns = sym.n_supernodes();
        let n = symbolic_a.ncols();
        let begin: Vec<usize> = (0..=ns)
            .map(|s| {
                if s < ns {
                    sym.supernode_begin()[s]
                } else {
                    sym.supernode_end()[ns - 1]
                }
            })
            .collect();
        if *begin.last().unwrap() != n {
            return None;
        }
        let val_ptr = sym.col_ptr_for_val()[..=ns].to_vec();
        let mut pat_ptr = vec![0usize];
        let mut pat = Vec::new();
        for s in 0..ns {
            pat.extend_from_slice(sym.supernode(s).pattern());
            pat_ptr.push(pat.len());
        }
        let mut sn_of = vec![0usize; n];
        for s in 0..ns {
            sn_of[begin[s]..begin[s + 1]].fill(s);
        }
        let pattern = |s: usize| &pat[pat_ptr[s]..pat_ptr[s + 1]];
        let mut parent = vec![NONE; ns];
        let mut nchild = vec![0u32; ns];
        #[allow(clippy::needless_range_loop)] // the index is also used as a value
        for s in 0..ns {
            if let Some(&r) = pattern(s).first() {
                parent[s] = sn_of[r];
                nchild[sn_of[r]] += 1;
            }
        }
        // Descendants updating each supernode, increasing.
        let mut upd_cnt = vec![0usize; ns + 1];
        let mut pairs = Vec::new();
        let mut recv = vec![0.0f64; ns];
        for d in 0..ns {
            let dp = pattern(d);
            let dn = (begin[d + 1] - begin[d]) as f64;
            let mut q = 0;
            while q < dp.len() {
                let s = sn_of[dp[q]];
                let q1 = q + dp[q..].partition_point(|&r| r < begin[s + 1]);
                let (mid, bot) = ((q1 - q) as f64, (dp.len() - q) as f64);
                recv[s] += 2.0 * bot * mid * dn;
                pairs.push((s, d as u32));
                upd_cnt[s + 1] += 1;
                q = q1;
            }
        }
        for s in 0..ns {
            upd_cnt[s + 1] += upd_cnt[s];
        }
        let upd_ptr = upd_cnt.clone();
        let mut next = upd_cnt;
        let mut upd = vec![0u32; pairs.len()];
        for (s, d) in pairs {
            upd[next[s]] = d;
            next[s] += 1;
        }
        // Lower entries of P A P' by supernode, as offsets into its values.
        let (fwd, inv): (Vec<usize>, Vec<usize>) = match llt.perm() {
            Some(p) => (p.arrays().0.to_vec(), p.arrays().1.to_vec()),
            None => ((0..n).collect(), (0..n).collect()),
        };
        let col_ptr = symbolic_a.col_ptr();
        let row_idx = symbolic_a.row_idx();
        let mut a_cnt = vec![0usize; ns + 1];
        let mut owner = Vec::with_capacity(row_idx.len());
        for c in 0..n {
            for &r in &row_idx[col_ptr[c]..col_ptr[c + 1]] {
                let (pr, pc) = (inv[r], inv[c]);
                let (hi, lo) = (pr.max(pc), pr.min(pc));
                let s = sn_of[lo];
                let ncols = begin[s + 1] - begin[s];
                let nrows = ncols + pattern(s).len();
                let lr = if hi < begin[s + 1] {
                    hi - begin[s]
                } else {
                    ncols + pattern(s).binary_search(&hi).ok()?
                };
                owner.push((s, (lo - begin[s]) * nrows + lr));
                a_cnt[s + 1] += 1;
            }
        }
        for s in 0..ns {
            a_cnt[s + 1] += a_cnt[s];
        }
        let a_ptr = a_cnt.clone();
        let mut next = a_cnt;
        let mut a_src = vec![0usize; owner.len()];
        let mut a_dst = vec![0usize; owner.len()];
        for (t, (s, dst)) in owner.into_iter().enumerate() {
            a_src[next[s]] = t;
            a_dst[next[s]] = dst;
            next[s] += 1;
        }
        // Subtree work; supernodes are numbered children first.
        let own: Vec<f64> = (0..ns)
            .map(|s| {
                let ncols = begin[s + 1] - begin[s];
                let nrows = ncols + pattern(s).len();
                (0..ncols)
                    .map(|i| ((nrows - i) as f64).powi(2))
                    .sum::<f64>()
            })
            .collect();
        let mut sub = own.clone();
        for s in 0..ns {
            if parent[s] != NONE {
                debug_assert!(parent[s] > s);
                let v = sub[s];
                sub[parent[s]] += v;
            }
        }
        let total: f64 = (0..ns).filter(|&s| parent[s] == NONE).map(|s| sub[s]).sum();
        let cut = total / (TOP_SPLIT * threads.max(1) as f64);
        let top: Vec<bool> = sub.iter().map(|&w| w > cut).collect();
        let top_order: Vec<usize> = (0..ns).filter(|&s| top[s]).collect();
        let n_low = ns - top_order.len();
        let max_cols = (0..ns).map(|s| begin[s + 1] - begin[s]).max().unwrap_or(0);
        if std::env::var_os("HF_SCHUR_LOG").is_some() {
            let top_work: f64 = top_order.iter().map(|&s| recv[s] + own[s] / 3.0).sum();
            let all_work: f64 = (0..ns).map(|s| recv[s] + own[s] / 3.0).sum();
            let big = top_order
                .iter()
                .map(|&s| (begin[s + 1] - begin[s], pattern(s).len()))
                .max()
                .unwrap_or((0, 0));
            eprintln!(
                "HF_TREE supernodes {ns}, top {} (work share {:.2}), widest top {}x{}, widest {max_cols}, threads {threads}",
                top_order.len(),
                top_work / all_work.max(1.0),
                big.0 + big.1,
                big.0,
            );
        }
        // Maximal low subtrees, by their root, with the entries they hold;
        // largest first onto the least loaded solve worker.
        let mut task_of = vec![NONE; ns];
        let mut tasks: Vec<(Vec<usize>, usize)> = Vec::new();
        for s in (0..ns).rev() {
            if top[s] {
                continue;
            }
            let p = parent[s];
            task_of[s] = if p == NONE || top[p] {
                tasks.push((Vec::new(), 0));
                tasks.len() - 1
            } else {
                task_of[p]
            };
        }
        for s in 0..ns {
            if task_of[s] != NONE {
                let t = &mut tasks[task_of[s]];
                t.0.push(s);
                t.1 += val_ptr[s + 1] - val_ptr[s];
            }
        }
        let workers = threads.max(1);
        let mut order: Vec<usize> = (0..tasks.len()).collect();
        order.sort_by(|&a, &b| tasks[b].1.cmp(&tasks[a].1).then(a.cmp(&b)));
        let mut load = vec![0usize; workers];
        let mut solve_tasks: Vec<Vec<Vec<usize>>> = vec![Vec::new(); workers];
        for t in order {
            let w = (0..workers).min_by_key(|&w| (load[w], w)).unwrap();
            load[w] += tasks[t].1;
            solve_tasks[w].push(std::mem::take(&mut tasks[t].0));
        }
        let mut top_row = vec![false; n];
        for &s in &top_order {
            top_row[begin[s]..begin[s + 1]].fill(true);
        }
        Some(Self {
            fwd,
            top_row,
            pipe_nb: pipe_nb(),
            pipe_min_cols: PIPE_MIN_COLS,
            solve_tasks,
            pool: std::sync::OnceLock::new(),
            threads,
            ns,
            begin,
            val_ptr,
            pat_ptr,
            pat,
            parent,
            nchild,
            upd_ptr,
            upd,
            a_ptr,
            a_src,
            a_dst,
            top,
            top_order,
            n_low,
            n,
            recv,
        })
    }

    fn pattern(&self, s: usize) -> &[usize] {
        &self.pat[self.pat_ptr[s]..self.pat_ptr[s + 1]]
    }

    fn dims(&self, s: usize) -> (usize, usize) {
        let ncols = self.begin[s + 1] - self.begin[s];
        (ncols, ncols + self.pat_ptr[s + 1] - self.pat_ptr[s])
    }

    /// Zero supernode `s` and add its entries of `A`.
    unsafe fn init(&self, s: usize, values: &[f64], l: Ptr) {
        let len = self.val_ptr[s + 1] - self.val_ptr[s];
        let ls = unsafe { std::slice::from_raw_parts_mut(l.0.add(self.val_ptr[s]), len) };
        ls.fill(0.0);
        for t in self.a_ptr[s]..self.a_ptr[s + 1] {
            ls[self.a_dst[t]] += values[self.a_src[t]];
        }
    }

    /// `init` for a top supernode, split over `workers`: zero by value
    /// ranges, then scatter by entry ranges. Every entry of `A` has its own
    /// destination, so the result does not depend on the split.
    unsafe fn init_par(&self, s: usize, values: &[f64], l: Ptr, workers: usize) {
        let len = self.val_ptr[s + 1] - self.val_ptr[s];
        let ls = unsafe { std::slice::from_raw_parts_mut(l.0.add(self.val_ptr[s]), len) };
        crate::parallel::for_chunks_mut(ls, workers, |_, c| c.fill(0.0));
        let (lo, hi) = (self.a_ptr[s], self.a_ptr[s + 1]);
        let parts = workers.min((hi - lo) / (1 << 16)).max(1);
        if parts <= 1 {
            for t in lo..hi {
                ls[self.a_dst[t]] += values[self.a_src[t]];
            }
            return;
        }
        let base = Ptr(ls.as_mut_ptr());
        let base = &base;
        let chunk = (hi - lo).div_ceil(parts);
        std::thread::scope(|scope| {
            for p in 0..parts {
                let (a, b) = (lo + p * chunk, (lo + (p + 1) * chunk).min(hi));
                scope.spawn(move || {
                    for t in a..b {
                        // SAFETY: destinations are distinct and inside supernode `s`.
                        unsafe { *base.0.add(self.a_dst[t]) += values[self.a_src[t]] };
                    }
                });
            }
        });
    }

    fn set_local(&self, s: usize, g2l: &mut [usize]) {
        let ncols = self.begin[s + 1] - self.begin[s];
        for (i, &r) in self.pattern(s).iter().enumerate() {
            g2l[r] = ncols + i;
        }
    }

    /// Subtracts the descendants' updates to columns `c0..c1` of `s`;
    /// `g2l` holds the local rows of `s`'s pattern.
    unsafe fn update(
        &self,
        s: usize,
        c0: usize,
        c1: usize,
        l: Ptr,
        g2l: &[usize],
        buf: &mut Vec<f64>,
    ) {
        let (s0, s1) = (self.begin[s], self.begin[s + 1]);
        let (_, nrows) = self.dims(s);
        let ls = unsafe { l.0.add(self.val_ptr[s]) };
        for &d in &self.upd[self.upd_ptr[s]..self.upd_ptr[s + 1]] {
            let d = d as usize;
            let dp = self.pattern(d);
            let (dn, dr) = self.dims(d);
            let p0 = dp.partition_point(|&r| r < s0 + c0);
            let p1 = p0 + dp[p0..].partition_point(|&r| r < s0 + c1);
            if p1 == p0 {
                continue;
            }
            let (mid, bot) = (p1 - p0, dp.len() - p0);
            let ld = unsafe {
                std::slice::from_raw_parts(
                    l.0.add(self.val_ptr[d]) as *const f64,
                    self.val_ptr[d + 1] - self.val_ptr[d],
                )
            };
            let ld = MatRef::from_column_major_slice(ld, dr, dn);
            let lhs = ld.subrows(dn + p0, bot);
            let rhs = ld.subrows(dn + p0, mid);
            buf.clear();
            buf.resize(bot * mid, 0.0);
            let u = MatMut::from_column_major_slice_mut(&mut buf[..], bot, mid);
            colmat::linalg::matmul::matmul(u, Accum::Replace, lhs, rhs.transpose(), 1.0, Par::Seq);
            for jj in 0..mid {
                let base = (dp[p0 + jj] - s0) * nrows;
                let ucol = &buf[jj * bot..(jj + 1) * bot];
                for ii in jj..bot {
                    let r = dp[p0 + ii];
                    let lr = if r < s1 { r - s0 } else { g2l[r] };
                    unsafe { *ls.add(base + lr) -= ucol[ii] };
                }
            }
        }
    }

    /// Factors the diagonal block of `s` in place. Err: the permuted index of
    /// its first non-positive pivot.
    unsafe fn factor_diag(&self, s: usize, l: Ptr, par: Par) -> Result<(), usize> {
        let (ncols, nrows) = self.dims(s);
        let len = self.val_ptr[s + 1] - self.val_ptr[s];
        let ls = unsafe { std::slice::from_raw_parts_mut(l.0.add(self.val_ptr[s]), len) };
        let ls = MatMut::from_column_major_slice_mut(ls, nrows, ncols);
        let (top, _) = ls.split_at_row_mut(ncols);
        let mut mem = MemBuffer::new(cholesky_in_place_scratch::<f64>(
            ncols,
            par.shape(),
            Default::default(),
        ));
        match cholesky_in_place(
            top,
            Default::default(),
            par,
            MemStack::new(&mut mem),
            Default::default(),
        ) {
            Ok(_) => Ok(()),
            Err(LltError::NonPositivePivot { index }) => Err(self.begin[s] + index),
        }
    }

    /// Solves rows `r0..r1` (below the diagonal block) of `s` against its
    /// factored diagonal block.
    unsafe fn solve_below(&self, s: usize, r0: usize, r1: usize, l: Ptr) {
        let (ncols, nrows) = self.dims(s);
        let len = self.val_ptr[s + 1] - self.val_ptr[s];
        // Rows r0..r1 of every column: a strided view built from the raw base.
        let base = unsafe { l.0.add(self.val_ptr[s]) };
        let ls_ref = unsafe { std::slice::from_raw_parts(base as *const f64, len) };
        let diag = MatRef::from_column_major_slice(ls_ref, nrows, ncols).subrows(0, ncols);
        let mut rows = unsafe {
            MatMut::from_raw_parts_mut(base.add(ncols + r0), r1 - r0, ncols, 1, nrows as isize)
        };
        colmat::linalg::triangular_solve::solve_lower_triangular_in_place(
            diag,
            rows.as_mut().transpose_mut(),
            Par::Seq,
        );
    }

    /// Numeric factor into `l_values` (colmat's supernodal layout). Err: the
    /// smallest permuted index of a non-positive pivot.
    pub(crate) fn factor(&self, values: &[f64], l_values: &mut [f64]) -> Result<(), usize> {
        let l = Ptr(l_values.as_mut_ptr());
        let poisoned: Vec<std::sync::atomic::AtomicBool> = (0..self.ns)
            .map(|_| std::sync::atomic::AtomicBool::new(false))
            .collect();
        let fail = std::sync::atomic::AtomicUsize::new(NONE);
        let relaxed = std::sync::atomic::Ordering::Relaxed;
        let workers = self.threads.max(1);
        // Low phase: tasks over the subtrees below the top.
        let t_low = std::time::Instant::now();
        let mut tt = [0.0f64; 4];
        if self.n_low > 0 {
            let mut pending = self.nchild.clone();
            let ready: Vec<usize> = (0..self.ns)
                .filter(|&s| !self.top[s] && self.nchild[s] == 0)
                .collect();
            for s in 0..self.ns {
                if self.top[s] {
                    pending[s] = u32::MAX;
                }
            }
            let state = Mutex::new((ready, self.n_low, pending));
            let cv = Condvar::new();
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| {
                        let mut g2l = vec![0usize; self.n];
                        let mut buf = Vec::new();
                        loop {
                            let s = {
                                let mut g = state.lock().unwrap();
                                loop {
                                    if let Some(s) = g.0.pop() {
                                        break s;
                                    }
                                    if g.1 == 0 {
                                        return;
                                    }
                                    g = cv.wait(g).unwrap();
                                }
                            };
                            if !poisoned[s].load(relaxed) {
                                let (ncols, _) = self.dims(s);
                                unsafe {
                                    self.init(s, values, l);
                                    self.set_local(s, &mut g2l);
                                    self.update(s, 0, ncols, l, &g2l, &mut buf);
                                    match self.factor_diag(s, l, Par::Seq) {
                                        Ok(()) => {
                                            let below = self.dims(s).1 - ncols;
                                            self.solve_below(s, 0, below, l);
                                        }
                                        Err(i) => {
                                            fail.fetch_min(i, relaxed);
                                            poisoned[s].store(true, relaxed);
                                        }
                                    }
                                }
                            }
                            let p = self.parent[s];
                            if p != NONE && poisoned[s].load(relaxed) {
                                poisoned[p].store(true, relaxed);
                            }
                            let mut g = state.lock().unwrap();
                            g.1 -= 1;
                            let mut wake = g.1 == 0;
                            if p != NONE && !self.top[p] {
                                g.2[p] -= 1;
                                if g.2[p] == 0 {
                                    g.0.push(p);
                                    wake = true;
                                }
                            }
                            drop(g);
                            if wake {
                                cv.notify_all();
                            }
                        }
                    });
                }
            });
        }
        tt[0] = t_low.elapsed().as_secs_f64();
        // Top phase, in order.
        let mut g2l = vec![0usize; self.n];
        let mut buf = Vec::new();
        for &s in &self.top_order {
            let p = self.parent[s];
            if poisoned[s].load(relaxed) {
                if p != NONE {
                    poisoned[p].store(true, relaxed);
                }
                continue;
            }
            let (ncols, nrows) = self.dims(s);
            unsafe {
                self.init_par(s, values, l, workers);
                self.set_local(s, &mut g2l);
            }
            let t_u = std::time::Instant::now();
            let parts = if self.recv[s] < PAR_MIN_FLOPS {
                1
            } else {
                workers.min(ncols)
            };
            if parts <= 1 {
                unsafe { self.update(s, 0, ncols, l, &g2l, &mut buf) };
            } else {
                // Column ranges of about equal update work (rows below each column).
                let weight = |c: usize| (nrows - c) as f64;
                let total: f64 = (0..ncols).map(weight).sum();
                let mut bounds = vec![0usize];
                let mut acc = 0.0;
                for c in 0..ncols {
                    acc += weight(c);
                    if bounds.len() < parts && acc * parts as f64 >= total * bounds.len() as f64 {
                        bounds.push(c + 1);
                    }
                }
                if *bounds.last().unwrap() != ncols {
                    bounds.push(ncols);
                }
                let g2l = &g2l;
                std::thread::scope(|scope| {
                    for w in bounds.windows(2) {
                        let (c0, c1) = (w[0], w[1]);
                        scope.spawn(move || {
                            let mut buf = Vec::new();
                            unsafe { self.update(s, c0, c1, l, g2l, &mut buf) };
                        });
                    }
                });
            }
            tt[1] += t_u.elapsed().as_secs_f64();
            let t_d = std::time::Instant::now();
            let par_diag = ncols >= TEAM_MIN_COLS && workers > 1;
            let res = if par_diag {
                colmat::team::with_team(workers, |par| unsafe { self.factor_diag(s, l, par) })
            } else {
                unsafe { self.factor_diag(s, l, Par::Seq) }
            };
            if let Err(i) = res {
                fail.fetch_min(i, relaxed);
                if p != NONE {
                    poisoned[p].store(true, relaxed);
                }
                continue;
            }
            tt[2] += t_d.elapsed().as_secs_f64();
            let t_b = std::time::Instant::now();
            let below = nrows - ncols;
            let solve_flops = (below * ncols * ncols) as f64;
            if workers > 1 && below >= 2 * workers && solve_flops >= PAR_MIN_FLOPS {
                let chunk = below.div_ceil(workers);
                std::thread::scope(|scope| {
                    for r0 in (0..below).step_by(chunk) {
                        let r1 = (r0 + chunk).min(below);
                        scope.spawn(move || unsafe { self.solve_below(s, r0, r1, l) });
                    }
                });
            } else {
                unsafe { self.solve_below(s, 0, below, l) };
            }
            tt[3] += t_b.elapsed().as_secs_f64();
        }
        if crate::prof::on() {
            let root_cols = self.top_order.last().map_or(0, |&s| self.dims(s).0);
            eprintln!(
                "HF_TREE factor low {:.4} top_update {:.4} top_diag {:.4} top_below {:.4} (root {root_cols} cols, {:.0} GFLOP/s diag)",
                tt[0],
                tt[1],
                tt[2],
                tt[3],
                (root_cols as f64).powi(3) / 3.0 / tt[2].max(1e-9) * 1e-9
            );
        }
        match fail.into_inner() {
            NONE => Ok(()),
            i => Err(i),
        }
    }

    /// Forward step of supernode `s`: solves its diagonal block for `x[s]`
    /// and subtracts its block below from the pattern rows; rows of the top
    /// supernodes go into `acc` when given (subtracted after the low phase).
    unsafe fn forward(
        &self,
        s: usize,
        l: *const f64,
        x: Ptr,
        acc: Option<&mut [f64]>,
        tmp: &mut Vec<f64>,
        mut par: Par,
    ) {
        let (ncols, nrows) = self.dims(s);
        let len = self.val_ptr[s + 1] - self.val_ptr[s];
        let ls = unsafe { std::slice::from_raw_parts(l.add(self.val_ptr[s]), len) };
        let ls = MatRef::from_column_major_slice(ls, nrows, ncols);
        let xs = unsafe { std::slice::from_raw_parts_mut(x.0.add(self.begin[s]), ncols) };
        colmat::linalg::triangular_solve::solve_lower_triangular_in_place(
            ls.subrows(0, ncols),
            MatMut::from_column_major_slice_mut(&mut xs[..], ncols, 1),
            par.reborrow(),
        );
        let below = nrows - ncols;
        if below == 0 {
            return;
        }
        tmp.clear();
        tmp.resize(below, 0.0);
        colmat::linalg::matmul::matmul(
            MatMut::from_column_major_slice_mut(&mut tmp[..], below, 1),
            Accum::Replace,
            ls.subrows(ncols, below),
            MatRef::from_column_major_slice(&xs[..], ncols, 1),
            1.0,
            par.reborrow(),
        );
        let pattern = self.pattern(s);
        match acc {
            Some(acc) => {
                for (&r, &v) in pattern.iter().zip(tmp.iter()) {
                    if self.top_row[r] {
                        acc[r] += v;
                    } else {
                        unsafe { *x.0.add(r) -= v };
                    }
                }
            }
            None => {
                for (&r, &v) in pattern.iter().zip(tmp.iter()) {
                    unsafe { *x.0.add(r) -= v };
                }
            }
        }
    }

    /// Backward step of supernode `s`: subtracts its transposed block below
    /// applied to the pattern rows, then solves the transposed diagonal block.
    unsafe fn backward(&self, s: usize, l: *const f64, x: Ptr, tmp: &mut Vec<f64>, mut par: Par) {
        let (ncols, nrows) = self.dims(s);
        let len = self.val_ptr[s + 1] - self.val_ptr[s];
        let ls = unsafe { std::slice::from_raw_parts(l.add(self.val_ptr[s]), len) };
        let ls = MatRef::from_column_major_slice(ls, nrows, ncols);
        let xs = unsafe { std::slice::from_raw_parts_mut(x.0.add(self.begin[s]), ncols) };
        let below = nrows - ncols;
        if below > 0 {
            tmp.clear();
            tmp.extend(self.pattern(s).iter().map(|&r| unsafe { *x.0.add(r) }));
            colmat::linalg::matmul::matmul(
                MatMut::from_column_major_slice_mut(&mut xs[..], ncols, 1),
                Accum::Add,
                ls.subrows(ncols, below).transpose(),
                MatRef::from_column_major_slice(&tmp[..], below, 1),
                -1.0,
                par.reborrow(),
            );
        }
        colmat::linalg::triangular_solve::solve_upper_triangular_in_place(
            ls.subrows(0, ncols).transpose(),
            MatMut::from_column_major_slice_mut(&mut xs[..], ncols, 1),
            par.reborrow(),
        );
    }

    /// Moves every supernode into the top phase and pipelines it with
    /// `nb`-wide panels. Solves only: the factor must not reuse this plan.
    #[cfg(test)]
    pub(crate) fn pipeline_all(&mut self, nb: usize) {
        self.pipe_nb = nb;
        self.pipe_min_cols = 1;
        self.top = vec![true; self.ns];
        self.top_order = (0..self.ns).collect();
        self.n_low = 0;
        self.top_row = vec![true; self.n];
        for tasks in &mut self.solve_tasks {
            tasks.clear();
        }
    }

    /// Width of the widest top supernode.
    #[cfg(test)]
    pub(crate) fn widest_top(&self) -> usize {
        self.top_order
            .iter()
            .map(|&s| self.begin[s + 1] - self.begin[s])
            .max()
            .unwrap_or(0)
    }

    /// [`Self::forward`] of a wide supernode on every worker of `pool`.
    ///
    /// The diagonal block is cut into panels of `pipe_nb` columns. Row
    /// blocks (the panels' rows, then the rows below in blocks) belong to
    /// workers cyclically, and each worker applies the solved panels to its
    /// own row blocks in panel order. The owner of panel `k + 1` applies
    /// panel `k` to it first, solves it and publishes it; there is no barrier
    /// between panels. Every row block receives the same updates in the same
    /// order for a given worker count, so the result is deterministic.
    unsafe fn forward_pipelined(&self, s: usize, l: *const f64, x: Ptr, pool: &rayon::ThreadPool) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (ncols, nrows) = self.dims(s);
        let below = nrows - ncols;
        let nb = self.pipe_nb.max(1);
        let panels = ncols.div_ceil(nb);
        let below_nb = 4 * nb;
        let blocks = panels + below.div_ceil(below_nb);
        let rows = |b: usize| {
            if b < panels {
                b * nb..((b + 1) * nb).min(ncols)
            } else {
                let o = ncols + (b - panels) * below_nb;
                o..(o + below_nb).min(nrows)
            }
        };
        let workers = pool.current_num_threads();
        let ls = unsafe { l.add(self.val_ptr[s]) } as usize;
        let xs = unsafe { x.0.add(self.begin[s]) } as usize;
        let mut acc = vec![0.0; below];
        let accp = acc.as_mut_ptr() as usize;
        let done = AtomicUsize::new(0);
        let lmat = || unsafe {
            MatRef::from_column_major_slice(
                std::slice::from_raw_parts(ls as *const f64, nrows * ncols),
                nrows,
                ncols,
            )
        };
        // Row block `b` minus panel `k` applied to the solved x of panel `k`.
        let apply = |k: usize, b: usize| {
            let (cols, r) = (rows(k), rows(b));
            let xk =
                unsafe { std::slice::from_raw_parts((xs as *mut f64).add(cols.start), cols.len()) };
            let xk = MatRef::from_column_major_slice(xk, cols.len(), 1);
            let block = lmat().submatrix(r.start, cols.start, r.len(), cols.len());
            let (target, accum, alpha) = if b < panels {
                (unsafe { (xs as *mut f64).add(r.start) }, Accum::Add, -1.0)
            } else {
                (
                    unsafe { (accp as *mut f64).add(r.start - ncols) },
                    Accum::Add,
                    1.0,
                )
            };
            let out = unsafe { std::slice::from_raw_parts_mut(target, r.len()) };
            colmat::linalg::matmul::matmul(
                MatMut::from_column_major_slice_mut(out, r.len(), 1),
                accum,
                block,
                xk,
                alpha,
                Par::Seq,
            );
        };
        let solve = |k: usize| {
            let r = rows(k);
            let diag = lmat().submatrix(r.start, r.start, r.len(), r.len());
            let out =
                unsafe { std::slice::from_raw_parts_mut((xs as *mut f64).add(r.start), r.len()) };
            colmat::linalg::triangular_solve::solve_lower_triangular_in_place(
                diag,
                MatMut::from_column_major_slice_mut(out, r.len(), 1),
                Par::Seq,
            );
            done.store(k + 1, Ordering::Release);
        };
        pool.scope(|scope| {
            for w in 0..workers {
                let (apply, solve, done) = (&apply, &solve, &done);
                scope.spawn(move |_| {
                    if w == 0 {
                        solve(0);
                    }
                    for k in 0..panels {
                        wait_for(done, k + 1);
                        let next = k + 1;
                        if next < panels && next % workers == w {
                            apply(k, next);
                            solve(next);
                        }
                        let ahead = next < panels && next % workers == w;
                        // Own blocks after `k`, but `next` when done above.
                        let mut b = k + 1;
                        b += (w + workers - b % workers) % workers;
                        while b < blocks {
                            if !(ahead && b == next) {
                                apply(k, b);
                            }
                            b += workers;
                        }
                    }
                });
            }
        });
        for (&r, &v) in self.pattern(s).iter().zip(&acc) {
            unsafe { *x.0.add(r) -= v };
        }
    }

    /// [`Self::backward`] of a wide supernode on every worker of `pool`.
    ///
    /// Column panels belong to workers cyclically. Each worker first
    /// subtracts the rows below from its panels, then applies the solved
    /// panels, last to first, to its own earlier panels; the owner of panel
    /// `j - 1` applies panel `j` to it first, solves it and publishes it.
    unsafe fn backward_pipelined(&self, s: usize, l: *const f64, x: Ptr, pool: &rayon::ThreadPool) {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (ncols, nrows) = self.dims(s);
        let below = nrows - ncols;
        let nb = self.pipe_nb.max(1);
        let panels = ncols.div_ceil(nb);
        let cols = |k: usize| k * nb..((k + 1) * nb).min(ncols);
        let workers = pool.current_num_threads();
        let ls = unsafe { l.add(self.val_ptr[s]) } as usize;
        let xs = unsafe { x.0.add(self.begin[s]) } as usize;
        let gathered: Vec<f64> = self
            .pattern(s)
            .iter()
            .map(|&r| unsafe { *x.0.add(r) })
            .collect();
        // Number of panels solved, counted from the last.
        let done = AtomicUsize::new(0);
        let lmat = || unsafe {
            MatRef::from_column_major_slice(
                std::slice::from_raw_parts(ls as *const f64, nrows * ncols),
                nrows,
                ncols,
            )
        };
        let xk_mut = |k: usize| {
            let c = cols(k);
            unsafe { std::slice::from_raw_parts_mut((xs as *mut f64).add(c.start), c.len()) }
        };
        // x of panel `k` minus (rows `r` of its columns)ᵀ times `v`.
        let sub = |k: usize, r: std::ops::Range<usize>, v: &[f64]| {
            let c = cols(k);
            let out = xk_mut(k);
            colmat::linalg::matmul::matmul(
                MatMut::from_column_major_slice_mut(out, c.len(), 1),
                Accum::Add,
                lmat()
                    .submatrix(r.start, c.start, r.len(), c.len())
                    .transpose(),
                MatRef::from_column_major_slice(v, r.len(), 1),
                -1.0,
                Par::Seq,
            );
        };
        let solve = |k: usize| {
            let c = cols(k);
            let diag = lmat().submatrix(c.start, c.start, c.len(), c.len());
            colmat::linalg::triangular_solve::solve_upper_triangular_in_place(
                diag.transpose(),
                MatMut::from_column_major_slice_mut(xk_mut(k), c.len(), 1),
                Par::Seq,
            );
            done.store(panels - k, Ordering::Release);
        };
        let gathered = &gathered;
        pool.scope(|scope| {
            for w in 0..workers {
                let (sub, solve, done) = (&sub, &solve, &done);
                scope.spawn(move |_| {
                    let mut k = w;
                    while k < panels && below > 0 {
                        sub(k, ncols..nrows, gathered);
                        k += workers;
                    }
                    if (panels - 1) % workers == w {
                        solve(panels - 1);
                    }
                    for j in (1..panels).rev() {
                        wait_for(done, panels - j);
                        let c = cols(j);
                        let xj = unsafe {
                            std::slice::from_raw_parts(
                                (xs as *mut f64).add(c.start) as *const f64,
                                c.len(),
                            )
                        };
                        let prev = j - 1;
                        if prev % workers == w {
                            sub(prev, c.clone(), xj);
                            solve(prev);
                        }
                        // Own panels below `prev`, largest first.
                        for k in (w..prev).step_by(workers).rev() {
                            sub(k, c.clone(), xj);
                        }
                    }
                });
            }
        });
    }

    /// Solves `A x = b` in place with the factor in `l_values` (from
    /// `factor`). The low subtrees run in parallel and their contributions to
    /// the top rows are subtracted in worker order; wide top supernodes run in
    /// a pipeline on the pool. The result agrees with colmat's serial solve
    /// to rounding (not bitwise) and is the same for a given thread count.
    pub(crate) fn solve(&self, l_values: &[f64], b: &mut [f64]) {
        let n = self.n;
        let mut xv: Vec<f64> = (0..n).map(|i| b[self.fwd[i]]).collect();
        let x = Ptr(xv.as_mut_ptr());
        let l = l_values.as_ptr() as usize;
        let workers = self.solve_tasks.len();
        let pool = self
            .pool
            .get_or_init(|| {
                (workers > 1)
                    .then(|| {
                        rayon::ThreadPoolBuilder::new()
                            .num_threads(workers)
                            .build()
                            .ok()
                    })
                    .flatten()
            })
            .as_ref();
        // Runs `f(w)` for every solve worker `w`, on the pool when there is one.
        let each_worker = |f: &(dyn Fn(usize) + Sync)| match pool {
            Some(pool) => pool.scope(|scope| {
                for w in 0..workers {
                    scope.spawn(move |_| f(w));
                }
            }),
            None => (0..workers).for_each(f),
        };
        if self.n_low > 0 {
            let accs: Vec<std::sync::Mutex<Vec<f64>>> = (0..workers)
                .map(|_| std::sync::Mutex::new(Vec::new()))
                .collect();
            each_worker(&|w| {
                let l = l as *const f64;
                let mut acc = vec![0.0; n];
                let mut tmp = Vec::new();
                for task in &self.solve_tasks[w] {
                    for &s in task {
                        unsafe { self.forward(s, l, x, Some(&mut acc), &mut tmp, Par::Seq) };
                    }
                }
                *accs[w].lock().unwrap() = acc;
            });
            for acc in &accs {
                let acc = acc.lock().unwrap();
                for &s in &self.top_order {
                    for r in self.begin[s]..self.begin[s + 1] {
                        unsafe { *x.0.add(r) -= acc[r] };
                    }
                }
            }
        }
        let l_ptr = l as *const f64;
        let mut tmp = Vec::new();
        let wide = |s: usize| self.begin[s + 1] - self.begin[s] >= self.pipe_min_cols;
        for &s in &self.top_order {
            match pool {
                Some(pool) if wide(s) => unsafe { self.forward_pipelined(s, l_ptr, x, pool) },
                _ => unsafe { self.forward(s, l_ptr, x, None, &mut tmp, Par::Seq) },
            }
        }
        for &s in self.top_order.iter().rev() {
            match pool {
                Some(pool) if wide(s) => unsafe { self.backward_pipelined(s, l_ptr, x, pool) },
                _ => unsafe { self.backward(s, l_ptr, x, &mut tmp, Par::Seq) },
            }
        }
        if self.n_low > 0 {
            each_worker(&|w| {
                let l = l as *const f64;
                let mut tmp = Vec::new();
                for task in &self.solve_tasks[w] {
                    for &s in task.iter().rev() {
                        unsafe { self.backward(s, l, x, &mut tmp, Par::Seq) };
                    }
                }
            });
        }
        for i in 0..n {
            b[self.fwd[i]] = xv[i];
        }
    }
}
