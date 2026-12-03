//! Sparse Schur factorization with dense columns split off.
//!
//! The Schur matrix of the block KKT system is `M = F H F'`. A few scalar
//! (orthant) coordinates touch a large share of the equality rows, and each of
//! them alone makes a dense `rows x rows` block of `M`. Those coordinates are
//! taken out of the sparse pattern, so that
//!
//! `M = M_s + U U'`, with `U[:, c] = f_c * g_c` (`g_c^2 = h_c`),
//!
//! and `M_s` is assembled and factored with a sparse Cholesky.
//!
//! `M_s` can be singular (a row touched only by dense columns) or far more
//! ill-conditioned than `M`. It is therefore scaled by `D = diag(M)`
//! (`D^-1/2 M D^-1/2` has a unit diagonal), and a few rows are pinned:
//! `P = M_s + delta sum_p e_p e_p'`, with the same term subtracted again in the
//! low-rank part. Pinned are the rows that are zero in `M_s`, and rows whose
//! pivot breaks down or falls below `eps` in a factorization (then pinned and
//! factored again); the set is kept across refreshes.
//! With `V = [U, sqrt(delta) e_p]` and `S = diag(+1, -1)`, `M = P + V S V'`
//! exactly, and
//!
//! `M^-1 r = P^-1 r - W C^-1 V' P^-1 r`, `W = P^-1 V`, `C = S^-1 + V' W`.
//!
//! The capacitance matrix `C` is small and dense (`k + pinned` square) and is
//! factored by LU with partial pivoting, since pinned pivots make it indefinite.
use crate::linalg::{Matrix, check_finite};
use crate::schur_factor::SparseSchurSolver;
use crate::{Error, Result};

/// Pivots of the scaled `M_s` at or below this are pinned.
pub(crate) const DEFAULT_PIN_EPS: f64 = 1e-11;
/// Rows whose pivot comes within this factor of `pin_eps` are pinned up front
/// at the next refresh, which saves the second factorization a new small
/// pivot would force there. Rusty whole-node A/B (16 threads, port12):
/// pw_P3_n -1.8%, pw_P2_n -2.7%, pj_P2 neutral, same iterations.
const DEFAULT_PIN_AHEAD: f64 = 100.0;
/// Diagonal shifts tried, in order, by a regularized factorization (unit
/// diagonal scale).
const REG_LADDER: [f64; 3] = [1e-14, 1e-12, 1e-10];
/// Diagonal added to a pinned row of the scaled `M_s` (unit diagonal scale).
const PIN_DELTA: f64 = 1.0;

/// One scalar coordinate split off the sparse pattern.
#[derive(Clone, Debug)]
pub(crate) struct DenseColumn {
    /// Block index of the 1x1 block in the cone layout.
    pub(crate) block: usize,
    /// Sorted equality rows of the coordinate and their coefficients in `F`.
    pub(crate) rows: Vec<usize>,
    pub(crate) coef: Vec<f64>,
}

pub(crate) struct SplitSchur {
    pub(crate) sparse: SparseSchurSolver,
    pub(crate) dense: Vec<DenseColumn>,
    eq: usize,
    pin_eps: f64,
    /// `D^-1/2` of the last factorization.
    dinv: Vec<f64>,
    /// Columns of `V` (sparse) and their signs in `S`.
    v_rows: Vec<Vec<usize>>,
    v_vals: Vec<Vec<f64>>,
    signs: Vec<f64>,
    /// `W = P^-1 V`, dense `eq x rank`.
    w: Matrix,
    cap: SmallLu,
    uu: Vec<f64>,
    pinned: usize,
    /// `Some(delta)` in regularized mode: the diagonal shift of the last
    /// successful factorization (kept as the first one tried next time).
    reg_delta: Option<f64>,
    /// Rows pinned so far (kept across refreshes).
    pins_set: Vec<bool>,
    /// Rows whose pivot came within `pin_ahead` of the pin threshold in the
    /// last refresh; pinned up front in the next one.
    pin_next: Vec<bool>,
    /// `HF_PIN_AHEAD` (default `DEFAULT_PIN_AHEAD`; 1 = off).
    pin_ahead: f64,
    /// Seconds of the last refresh: factor (all rounds), W, capacitance; rounds.
    pub(crate) timings: [f64; 4],
    /// Relative residual `|M x - b| / |b|` of the scaled split solve on a
    /// probe right-hand side after the last factorization (diagnostic only,
    /// measured when `factorize` is asked to; NaN otherwise).
    pub(crate) probe_residual: f64,
    factored: bool,
}

impl SplitSchur {
    pub(crate) fn new(sparse: SparseSchurSolver, dense: Vec<DenseColumn>, eq: usize) -> Self {
        let pin_eps = std::env::var("HF_PIN_EPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_PIN_EPS);
        Self {
            sparse,
            dense,
            eq,
            pin_eps,
            dinv: vec![0.0; eq],
            v_rows: Vec::new(),
            v_vals: Vec::new(),
            signs: Vec::new(),
            w: Matrix::zeros(eq, 0),
            cap: SmallLu::default(),
            uu: vec![0.0; eq],
            pinned: 0,
            pins_set: vec![false; eq],
            pin_next: vec![false; eq],
            pin_ahead: std::env::var("HF_PIN_AHEAD")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&v: &f64| v >= 1.0)
                .unwrap_or(DEFAULT_PIN_AHEAD),
            timings: [0.0; 4],
            probe_residual: 0.0,
            reg_delta: None,
            factored: false,
        }
    }

    pub(crate) fn invalidate(&mut self) {
        self.factored = false;
        self.sparse.invalidate();
    }

    /// Frees the sparse factor and `W` once the solve uses dense storage for
    /// the rest of the run; only `invalidate` and the counters stay usable.
    pub(crate) fn release(&mut self) {
        self.sparse.release_numeric();
        self.w = Matrix::zeros(0, 0);
        self.factored = false;
    }

    /// Rank of the low-rank correction at the last factorization.
    pub(crate) fn rank(&self) -> usize {
        self.signs.len()
    }

    /// Rows pinned at the last factorization.
    pub(crate) fn pinned(&self) -> usize {
        self.pinned
    }

    /// Regularize instead of pinning: small pivots of the scaled matrix are
    /// handled by adding `delta` (from `REG_LADDER`) to the whole unit
    /// diagonal, and iterative refinement against the original KKT operator
    /// corrects the solves. Only for a split without dense columns.
    pub(crate) fn set_regularized(&mut self) {
        debug_assert!(self.dense.is_empty());
        self.reg_delta = Some(0.0);
    }

    /// Test hook: pin threshold of the scaled pivots.
    #[cfg(test)]
    pub(crate) fn set_pin_eps(&mut self, eps: f64) {
        self.pin_eps = eps;
    }

    pub(crate) fn is_regularized(&self) -> bool {
        self.reg_delta.is_some()
    }

    /// Completes a refresh after `M_s` was assembled into `self.sparse`:
    /// builds `U` from the scalar scalings `g(block)`, pins dominated rows,
    /// factors `P`, and forms `W` and the capacitance factor.
    pub(crate) fn factorize(
        &mut self,
        g: impl Fn(usize) -> f64,
        threads: usize,
        probe: bool,
    ) -> Result<()> {
        self.factored = false;
        self.probe_residual = f64::NAN;
        let eq = self.eq;
        self.v_rows.clear();
        self.v_vals.clear();
        self.signs.clear();
        self.uu.fill(0.0);
        for col in &self.dense {
            let gc = g(col.block);
            let vals: Vec<f64> = col.coef.iter().map(|&a| a * gc).collect();
            for (&r, &v) in col.rows.iter().zip(&vals) {
                self.uu[r] += v * v;
            }
            self.v_rows.push(col.rows.clone());
            self.v_vals.push(vals);
            self.signs.push(1.0);
        }
        crate::finite(&self.uu, "dense Schur columns")?;
        for j in 0..eq {
            let d = self.sparse.diag(j) + self.uu[j];
            if !(d > 0.0 && d.is_finite()) {
                return Err(Error::new("nonpositive split Schur diagonal"));
            }
            self.dinv[j] = 1.0 / d.sqrt();
        }
        self.sparse.scale_symmetric(&self.dinv, threads);
        for (rows, vals) in self.v_rows.iter().zip(&mut self.v_vals) {
            for (&r, v) in rows.iter().zip(vals.iter_mut()) {
                *v *= self.dinv[r];
            }
        }
        if let Some(start) = self.reg_delta {
            let t_factor = std::time::Instant::now();
            let mut added = 0.0;
            let mut ok = None;
            // Same shift as the dense Schur factor: delta * max(diag M) on every
            // row of M, i.e. delta * max(d) / d_j on the unit diagonal. (delta on
            // the unit diagonal alone, a far smaller shift on the rows with a
            // small diagonal, left pw_P3_n stalling at mu ~ 2e-7.)
            let max_d = self
                .dinv
                .iter()
                .fold(0.0f64, |m, &v| m.max((v * v).recip()));
            for d in std::iter::once(start).chain(REG_LADDER.into_iter().filter(|&d| d > start)) {
                let inc = d - added;
                if inc != 0.0 {
                    for j in 0..eq {
                        self.sparse
                            .add_diag(j, inc * max_d * self.dinv[j] * self.dinv[j]);
                    }
                    added = d;
                }
                if self.sparse.factorize_checked(threads, 0.0)?.is_ok() {
                    ok = Some(d);
                    break;
                }
            }
            self.timings[0] = t_factor.elapsed().as_secs_f64();
            let Some(d) = ok else {
                return Err(Error::new("regularized sparse Schur factor broke down"));
            };
            if d != start && crate::block_kkt::schur_log() {
                eprintln!("HF_SCHUR unsplit sparse factor regularized by {d:e} * max diag");
            }
            self.reg_delta = Some(d);
            self.pinned = 0;
            self.w = Matrix::zeros(eq, 0);
            self.factored = true;
            if probe {
                self.probe_residual = self.probe()?;
            }
            return Ok(());
        }
        // Pin up front, exactly: rows that are zero in M_s and rows pinned in
        // earlier refreshes (`P = M_s + delta sum_p e_p e_p'`). The regularized
        // LLT then only detects new near-zero pivots; those are added to the set
        // and the matrix is factored again (rare after the first refresh).
        let mut fresh: Vec<usize> = (0..eq)
            .filter(|&j| self.sparse.diag(j) == 0.0 || self.pins_set[j] || self.pin_next[j])
            .collect();
        self.pin_next.fill(false);
        let mut rounds = 0;
        let t_factor = std::time::Instant::now();
        loop {
            for &p in &fresh {
                self.sparse.add_diag(p, PIN_DELTA);
                self.pins_set[p] = true;
            }
            let detected = match self.sparse.factorize_checked(threads, self.pin_eps)? {
                Ok(small) => small,
                Err(breakdown) => vec![breakdown],
            };
            let detected: Vec<usize> = detected
                .into_iter()
                .filter(|&p| !self.pins_set[p])
                .collect();
            if detected.is_empty() {
                if !self.sparse.is_factored() {
                    return Err(Error::new("split Schur pivot breakdown on a pinned row"));
                }
                break;
            }
            rounds += 1;
            if rounds > 8 {
                return Err(Error::new("split Schur pivots keep breaking down"));
            }
            fresh = detected;
        }
        // Pivots close to the threshold will likely fall below it at the next
        // refresh and force another factorization there: pin them up front.
        if self.pin_ahead > 1.0 {
            for p in self.sparse.pivots_at_most(self.pin_eps * self.pin_ahead) {
                if !self.pins_set[p] {
                    self.pin_next[p] = true;
                }
            }
        }
        self.timings[0] = t_factor.elapsed().as_secs_f64();
        self.timings[3] = rounds as f64;
        let t_w = std::time::Instant::now();
        self.pinned = 0;
        for p in 0..eq {
            if self.pins_set[p] {
                self.v_rows.push(vec![p]);
                self.v_vals.push(vec![PIN_DELTA.sqrt()]);
                self.signs.push(-1.0);
                self.pinned += 1;
            }
        }
        let rank = self.signs.len();
        if rank == 0 {
            self.w = Matrix::zeros(eq, 0);
            self.factored = true;
            if probe {
                self.probe_residual = self.probe()?;
            }
            return Ok(());
        }
        let mut w = Matrix::zeros(eq, rank);
        for (c, (rows, vals)) in self.v_rows.iter().zip(&self.v_vals).enumerate() {
            let col = w.col_as_slice_mut(c);
            for (&r, &v) in rows.iter().zip(vals) {
                col[r] = v;
            }
        }
        self.sparse.solve_many_in_place(&mut w, threads)?;
        self.timings[1] = t_w.elapsed().as_secs_f64();
        let t_c = std::time::Instant::now();
        // C = S^-1 + V' W (row-major; S^-1 = S for signs +-1).
        let mut cap = vec![0.0; rank * rank];
        for a in 0..rank {
            let (rows, vals) = (&self.v_rows[a], &self.v_vals[a]);
            for b in 0..rank {
                let wb = w.col_as_slice(b);
                let mut sum = 0.0;
                for (&r, &v) in rows.iter().zip(vals) {
                    sum += v * wb[r];
                }
                cap[a * rank + b] = sum;
            }
            cap[a * rank + a] += self.signs[a];
        }
        // Symmetrize the rounding of V' P^-1 V.
        for a in 0..rank {
            for b in 0..a {
                let s = 0.5 * (cap[a * rank + b] + cap[b * rank + a]);
                cap[a * rank + b] = s;
                cap[b * rank + a] = s;
            }
        }
        self.cap = SmallLu::factor_par(cap, rank, threads)?;
        self.timings[2] = t_c.elapsed().as_secs_f64();
        self.w = w;
        self.factored = true;
        if probe {
            self.probe_residual = self.probe()?;
        }
        Ok(())
    }

    /// `out = (P + V S V') x` in the scaled space (`P` includes the pins).
    fn scaled_matvec(&self, x: &[f64], out: &mut [f64]) {
        self.sparse.sym_matvec(x, out);
        for ((rows, vals), &sign) in self.v_rows.iter().zip(&self.v_vals).zip(&self.signs) {
            let t: f64 = rows.iter().zip(vals).map(|(&r, &v)| v * x[r]).sum();
            if t != 0.0 {
                for (&r, &v) in rows.iter().zip(vals) {
                    out[r] += sign * v * t;
                }
            }
        }
    }

    /// Solves the scaled system `(P + V S V') y = r` in place.
    fn solve_scaled(&self, y: &mut [f64]) -> Result<()> {
        let mut col = Matrix::from_fn(self.eq, 1, |i, _| y[i]);
        self.sparse.solve_in_place(&mut col)?;
        y.copy_from_slice(col.col_as_slice(0));
        let rank = self.signs.len();
        if rank > 0 {
            let mut t: Vec<f64> = (0..rank)
                .map(|a| {
                    self.v_rows[a]
                        .iter()
                        .zip(&self.v_vals[a])
                        .map(|(&r, &v)| v * y[r])
                        .sum()
                })
                .collect();
            self.cap.solve_in_place(&mut t);
            for (a, &za) in t.iter().enumerate() {
                if za != 0.0 {
                    for (yi, &wi) in y.iter_mut().zip(self.w.col_as_slice(a)) {
                        *yi -= wi * za;
                    }
                }
            }
        }
        Ok(())
    }

    /// Relative residual of one scaled solve with a fixed right-hand side
    /// `b = M x0`. The factor of `P` alone is backward stable; the Woodbury
    /// correction is not when `C` is nearly singular (many pins), and this
    /// catches it before the IPM sees inaccurate directions.
    fn probe(&self) -> Result<f64> {
        let eq = self.eq;
        let x0: Vec<f64> = (0..eq)
            .map(|i| 1.0 + 0.5 * (((i * 7919) % 13) as f64 / 13.0 - 0.5))
            .collect();
        let mut b = vec![0.0; eq];
        self.scaled_matvec(&x0, &mut b);
        let mut x = b.clone();
        self.solve_scaled(&mut x)?;
        let mut r = vec![0.0; eq];
        self.scaled_matvec(&x, &mut r);
        let bn = crate::linalg::inf_norm(&b);
        let rn = r
            .iter()
            .zip(&b)
            .fold(0.0f64, |m, (&ri, &bi)| m.max((ri - bi).abs()));
        let rel = rn / bn;
        Ok(if rel.is_finite() { rel } else { f64::INFINITY })
    }

    pub(crate) fn solve_in_place(&self, rhs: &mut Matrix) -> Result<()> {
        if !self.factored {
            return Err(Error::new("missing split Schur factor"));
        }
        if rhs.nrows() != self.eq {
            return Err(Error::new("split Schur solve dimension mismatch"));
        }
        let mut y = vec![0.0; self.eq];
        for c in 0..rhs.ncols() {
            let out = rhs.col_as_slice_mut(c);
            for ((yi, &o), &di) in y.iter_mut().zip(out.iter()).zip(&self.dinv) {
                *yi = o * di;
            }
            self.solve_scaled(&mut y)?;
            for ((o, &yi), &di) in out.iter_mut().zip(&y).zip(&self.dinv) {
                *o = yi * di;
            }
        }
        check_finite(rhs)
    }
}

/// Capacitance matrices of at least this order are factored by colmat's
/// blocked partial-pivoting LU on a thread team (a high pin threshold makes
/// them large); smaller ones keep the plain loop.
const BIG_CAP: usize = 128;

/// Dense LU with partial pivoting of a small row-major square matrix.
#[derive(Default)]
struct SmallLu {
    n: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
    /// Blocked factor (column-major `L\U` and row permutation) when `n >= BIG_CAP`.
    big: Option<(Matrix, Vec<usize>, Vec<usize>)>,
}

impl SmallLu {
    fn factor_par(a: Vec<f64>, n: usize, threads: usize) -> Result<Self> {
        if n < BIG_CAP {
            return Self::factor(a, n);
        }
        let scale = a.iter().fold(0.0f64, |m, &x| m.max(x.abs()));
        if !scale.is_finite() || scale == 0.0 {
            return Err(Error::new("invalid split Schur capacitance matrix"));
        }
        let mut lu = Matrix::from_fn(n, n, |i, j| a[i * n + j]);
        let mut perm = vec![0usize; n];
        let mut perm_inv = vec![0usize; n];
        let req = colmat::linalg::lu::partial_pivoting::factor::lu_in_place_scratch::<usize, f64>(
            n,
            n,
            colmat::Par::Seq.shape(),
            Default::default(),
        );
        let mut mem = colmat::dyn_stack::MemBuffer::new(req);
        colmat::team::with_team(threads.max(1), |par| {
            colmat::linalg::lu::partial_pivoting::factor::lu_in_place(
                lu.as_mut(),
                &mut perm,
                &mut perm_inv,
                par,
                colmat::dyn_stack::MemStack::new(&mut mem),
                Default::default(),
            );
        });
        if (0..n).any(|i| {
            let v = lu[(i, i)].abs();
            v.is_nan() || v <= scale * 1e-300
        }) {
            return Err(Error::new("singular split Schur capacitance matrix"));
        }
        Ok(Self {
            n,
            lu: Vec::new(),
            piv: Vec::new(),
            big: Some((lu, perm, perm_inv)),
        })
    }

    fn factor(mut a: Vec<f64>, n: usize) -> Result<Self> {
        let mut piv: Vec<usize> = (0..n).collect();
        let scale = a.iter().fold(0.0f64, |m, &x| m.max(x.abs()));
        if !scale.is_finite() || scale == 0.0 {
            return Err(Error::new("invalid split Schur capacitance matrix"));
        }
        for k in 0..n {
            let (mut p, mut best) = (k, a[k * n + k].abs());
            for i in k + 1..n {
                let v = a[i * n + k].abs();
                if v > best {
                    best = v;
                    p = i;
                }
            }
            if best <= scale * 1e-300 {
                return Err(Error::new("singular split Schur capacitance matrix"));
            }
            if p != k {
                for j in 0..n {
                    a.swap(k * n + j, p * n + j);
                }
                piv.swap(k, p);
            }
            let d = a[k * n + k];
            for i in k + 1..n {
                let l = a[i * n + k] / d;
                a[i * n + k] = l;
                if l != 0.0 {
                    for j in k + 1..n {
                        a[i * n + j] -= l * a[k * n + j];
                    }
                }
            }
        }
        Ok(Self {
            n,
            lu: a,
            piv,
            big: None,
        })
    }

    fn solve_in_place(&self, b: &mut [f64]) {
        if let Some((lu, perm, perm_inv)) = &self.big {
            let n = self.n;
            let req = colmat::linalg::lu::partial_pivoting::solve::solve_in_place_scratch::<
                usize,
                f64,
            >(n, 1, colmat::Par::Seq.shape());
            let mut mem = colmat::dyn_stack::MemBuffer::new(req);
            let perm = unsafe { colmat::perm::PermRef::new_unchecked(perm, perm_inv, n) };
            colmat::linalg::lu::partial_pivoting::solve::solve_in_place(
                lu.as_ref(),
                lu.as_ref(),
                perm,
                colmat::MatMut::from_column_major_slice_mut(b, n, 1),
                colmat::Par::Seq,
                colmat::dyn_stack::MemStack::new(&mut mem),
            );
            return;
        }
        let n = self.n;
        let mut x: Vec<f64> = self.piv.iter().map(|&p| b[p]).collect();
        for i in 0..n {
            let mut s = x[i];
            for j in 0..i {
                s -= self.lu[i * n + j] * x[j];
            }
            x[i] = s;
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for j in i + 1..n {
                s -= self.lu[i * n + j] * x[j];
            }
            x[i] = s / self.lu[i * n + i];
        }
        b.copy_from_slice(&x);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocked_lu_matches_small_lu_on_indefinite_system() {
        let n = 300;
        let a: Vec<f64> = (0..n * n)
            .map(|k| {
                let (i, j) = (k / n, k % n);
                let v = (((i * 31 + j * 17) % 97) as f64 / 97.0) - 0.5;
                if i == j {
                    v + if i % 2 == 0 { 3.0 } else { -3.0 }
                } else {
                    v
                }
            })
            .collect();
        let x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
        let b: Vec<f64> = (0..n)
            .map(|i| (0..n).map(|j| a[i * n + j] * x[j]).sum())
            .collect();
        for threads in [1, 4] {
            let lu = SmallLu::factor_par(a.clone(), n, threads).unwrap();
            assert!(lu.big.is_some());
            let mut y = b.clone();
            lu.solve_in_place(&mut y);
            let err = y
                .iter()
                .zip(&x)
                .fold(0.0f64, |m, (p, q)| m.max((p - q).abs()));
            assert!(err < 1e-10, "threads {threads}: error {err}");
        }
    }

    #[test]
    fn small_lu_solves_indefinite_system() {
        let a = vec![0.0, 2.0, 1.0, 2.0, -1.0, 0.5, 1.0, 0.5, -3.0];
        let lu = SmallLu::factor(a.clone(), 3).unwrap();
        let x = [1.0, -2.0, 0.5];
        let mut b: Vec<f64> = (0..3)
            .map(|i| (0..3).map(|j| a[i * 3 + j] * x[j]).sum())
            .collect();
        lu.solve_in_place(&mut b);
        for i in 0..3 {
            assert!((b[i] - x[i]).abs() < 1e-14);
        }
    }
}
