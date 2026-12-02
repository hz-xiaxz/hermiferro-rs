//! Real symmetric positive semidefinite cone in upper-column `svec` coordinates,
//! backed directly by `colmat 0.34.0`.
use colmat::linalg::matmul::matmul;
use colmat::{Accum, MatMut, MatRef, Par, Side};
use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

#[inline]
pub(crate) fn triangular_number(n: usize) -> usize {
    n * (n + 1) / 2
}

#[inline]
pub(crate) fn triangular_index(k: usize) -> usize {
    (k + 1) * (k + 2) / 2 - 1
}

fn svec_to_mat(n: usize, out: &mut [f64], v: &[f64]) {
    let mut idx = 0;
    for j in 0..n {
        for i in 0..j {
            let val = v[idx] * FRAC_1_SQRT_2;
            out[i + j * n] = val;
            out[j + i * n] = val;
            idx += 1;
        }
        out[j + j * n] = v[idx];
        idx += 1;
    }
}

fn mat_to_svec(n: usize, out: &mut [f64], mat: &[f64]) {
    let mut idx = 0;
    for j in 0..n {
        for i in 0..j {
            out[idx] = 0.5 * SQRT_2 * (mat[i + j * n] + mat[j + i * n]);
            idx += 1;
        }
        out[idx] = mat[j + j * n];
        idx += 1;
    }
}

fn set_identity(n: usize, mat: &mut [f64]) {
    mat.fill(0.0);
    for i in 0..n {
        mat[i + i * n] = 1.0;
    }
}

struct CachedRealStep {
    valid: bool,
    entries: Vec<(u64, f64)>,
}

impl CachedRealStep {
    fn new(len: usize) -> Self {
        Self {
            valid: false,
            entries: vec![(0, 0.0); len],
        }
    }

    fn remember(&mut self, input: &[f64], output: &[f64]) {
        for (slot, (&inp, &out)) in self.entries.iter_mut().zip(input.iter().zip(output)) {
            *slot = (inp.to_bits(), out);
        }
        self.valid = true;
    }

    fn matches(&self, input: &[f64]) -> bool {
        self.valid
            && self.entries.len() == input.len()
            && self
                .entries
                .iter()
                .zip(input)
                .all(|(&(bits, _), &v)| bits == v.to_bits())
    }
}

struct RealPsdData {
    lambda: Vec<f64>,
    lambda_inv_sqrt: Vec<f64>,
    r: Vec<f64>,
    r_inv: Vec<f64>,
    g: Vec<f64>,
    implicit: bool,
    hs_packed: Vec<f64>,
    w1: Vec<f64>,
    w2: Vec<f64>,
    w3: Vec<f64>,
    wvec: Vec<f64>,
    dual_step: CachedRealStep,
    primal_step: CachedRealStep,
}

/// Real symmetric PSD cone of matrix side `n` (`numel = n(n+1)/2`, `degree = n`).
pub struct RealPsdCone {
    pub(super) threads: usize,
    n: usize,
    numel: usize,
    data: Box<RealPsdData>,
}

impl RealPsdCone {
    pub fn new(n: usize, implicit: bool) -> Self {
        let numel = triangular_number(n);
        let area = n.checked_mul(n).expect("real PSD cone dimension overflow");
        let hs_len = if implicit {
            0
        } else {
            triangular_number(numel)
        };
        let mut g = vec![0.0; area];
        let mut r = vec![0.0; area];
        let mut r_inv = vec![0.0; area];
        set_identity(n, &mut g);
        set_identity(n, &mut r);
        set_identity(n, &mut r_inv);
        let mut cone = Self {
            threads: 1,
            n,
            numel,
            data: Box::new(RealPsdData {
                lambda: vec![0.0; n],
                lambda_inv_sqrt: vec![0.0; n],
                r,
                r_inv,
                g,
                implicit,
                hs_packed: vec![0.0; hs_len],
                w1: vec![0.0; area],
                w2: vec![0.0; area],
                w3: vec![0.0; area],
                wvec: vec![0.0; numel],
                dual_step: CachedRealStep::new(numel),
                primal_step: CachedRealStep::new(numel),
            }),
        };
        cone.set_identity_scaling();
        cone
    }

    pub(crate) fn degree(&self) -> usize {
        self.n
    }

    pub(crate) fn numel(&self) -> usize {
        self.numel
    }

    /// Full column-major symmetric `G = R R^T` for congruence map `X -> G X G`.
    pub fn congruence_scaling(&self) -> &[f64] {
        &self.data.g
    }

    /// Column-major NT factor `R` satisfying `G = R R^T` with half the log-condition number of `G`.
    pub(crate) fn scaling_factor(&self) -> &[f64] {
        &self.data.r
    }

    pub(crate) fn rectify_equilibration(&self, delta: &mut [f64], e: &[f64]) -> bool {
        if e.is_empty() {
            return false;
        }
        let mean = e.iter().sum::<f64>() / (e.len() as f64);
        for (d, &ei) in delta.iter_mut().zip(e) {
            *d = mean / ei;
        }
        true
    }

    pub(crate) fn margins(&mut self, z: &[f64]) -> (f64, f64) {
        let n = self.n;
        if n == 0 {
            return (f64::MAX, 0.0);
        }
        if n == 1 {
            let v = z[0];
            return if v.is_finite() {
                (v, v.max(0.0))
            } else {
                (f64::NAN, f64::NAN)
            };
        }
        let d = &mut *self.data;
        svec_to_mat(n, &mut d.w1, z);
        let Ok(eigs) = crate::parallel::with_psd_par(self.threads, n, |par| {
            MatRef::from_column_major_slice(&d.w1, n, n).self_adjoint_eigenvalues(Side::Lower, par)
        }) else {
            return (f64::NAN, f64::NAN);
        };
        let mut min_eig = f64::INFINITY;
        let mut pos_sum = 0.0;
        for &ev in &eigs {
            if !ev.is_finite() {
                return (f64::NAN, f64::NAN);
            }
            min_eig = min_eig.min(ev);
            pos_sum += ev.max(0.0);
        }
        (min_eig, pos_sum)
    }

    pub(crate) fn scaled_unit_shift(&self, z: &mut [f64], alpha: f64) {
        for k in 0..self.n {
            z[triangular_index(k)] += alpha;
        }
    }

    pub(crate) fn set_identity_scaling(&mut self) {
        let n = self.n;
        let d = &mut *self.data;
        d.dual_step.valid = false;
        d.primal_step.valid = false;
        set_identity(n, &mut d.r);
        set_identity(n, &mut d.r_inv);
        set_identity(n, &mut d.g);
        if !d.implicit {
            d.hs_packed.fill(0.0);
            for k in 0..self.numel {
                d.hs_packed[triangular_index(k)] = 1.0;
            }
        }
    }

    pub fn update_scaling(&mut self, s: &[f64], z: &[f64]) -> bool {
        let n = self.n;
        if n == 0 {
            return true;
        }
        let d = &mut *self.data;
        d.dual_step.valid = false;
        d.primal_step.valid = false;
        if n == 1 {
            let (s0, z0) = (s[0], z[0]);
            if !s0.is_finite() || !z0.is_finite() || s0 <= 0.0 || z0 <= 0.0 {
                return false;
            }
            let ls = s0.sqrt();
            let lz = z0.sqrt();
            let lam = ls * lz;
            let inv_sqrt = lam.sqrt().recip();
            let r = ls * inv_sqrt;
            let r_inv = lz * inv_sqrt;
            let g = r * r;
            if ![lam, inv_sqrt, r, r_inv, g]
                .into_iter()
                .all(|v| v.is_finite() && v > 0.0)
            {
                return false;
            }
            d.lambda[0] = lam;
            d.lambda_inv_sqrt[0] = inv_sqrt;
            d.r[0] = r;
            d.r_inv[0] = r_inv;
            d.g[0] = g;
            if !d.implicit {
                d.hs_packed[0] = g * g;
            }
            return true;
        }

        svec_to_mat(n, &mut d.w1, s);
        svec_to_mat(n, &mut d.w2, z);
        crate::parallel::with_psd_par(self.threads, n, |mut par| {
            let Ok(c1) =
                MatRef::from_column_major_slice(&d.w1, n, n).llt(Side::Lower, par.reborrow())
            else {
                return false;
            };
            let Ok(c2) =
                MatRef::from_column_major_slice(&d.w2, n, n).llt(Side::Lower, par.reborrow())
            else {
                return false;
            };
            // Copy lower Cholesky factors with zeroed upper triangles into w1 (L1) and w2 (L2).
            let (l1_ref, l2_ref) = (c1.L(), c2.L());
            d.w1.fill(0.0);
            d.w2.fill(0.0);
            for j in 0..n {
                for i in j..n {
                    d.w1[i + j * n] = l1_ref[(i, j)];
                    d.w2[i + j * n] = l2_ref[(i, j)];
                }
            }
            // w3 = L2^T * L1
            matmul(
                MatMut::from_column_major_slice_mut(&mut d.w3, n, n),
                Accum::Replace,
                MatRef::from_column_major_slice(&d.w2, n, n).transpose(),
                MatRef::from_column_major_slice(&d.w1, n, n),
                1.0,
                par.reborrow(),
            );
            let Ok(svd) = MatRef::from_column_major_slice(&d.w3, n, n).thin_svd(par.reborrow())
            else {
                return false;
            };
            let s_col = svd.S().column_vector();
            for i in 0..n {
                let v = s_col[i];
                if !v.is_finite() || v <= 0.0 {
                    return false;
                }
                d.lambda[i] = v;
                d.lambda_inv_sqrt[i] = v.sqrt().recip();
            }
            // R = L1 * V * diag(lambda^-1/2)
            matmul(
                MatMut::from_column_major_slice_mut(&mut d.r, n, n),
                Accum::Replace,
                MatRef::from_column_major_slice(&d.w1, n, n),
                svd.V(),
                1.0,
                par.reborrow(),
            );
            for (col, &scale) in d.r.chunks_exact_mut(n).zip(&d.lambda_inv_sqrt) {
                for v in col {
                    *v *= scale;
                }
            }
            // Rinv = diag(lambda^-1/2) * U^T * L2^T
            matmul(
                MatMut::from_column_major_slice_mut(&mut d.r_inv, n, n),
                Accum::Replace,
                svd.U().transpose(),
                MatRef::from_column_major_slice(&d.w2, n, n).transpose(),
                1.0,
                par.reborrow(),
            );
            for col in d.r_inv.chunks_exact_mut(n) {
                for (v, &scale) in col.iter_mut().zip(&d.lambda_inv_sqrt) {
                    *v *= scale;
                }
            }
            // G = R * R^T (symmetrized)
            matmul(
                MatMut::from_column_major_slice_mut(&mut d.w1, n, n),
                Accum::Replace,
                MatRef::from_column_major_slice(&d.r, n, n),
                MatRef::from_column_major_slice(&d.r, n, n).transpose(),
                1.0,
                par.reborrow(),
            );
            if d.r
                .iter()
                .chain(&d.r_inv)
                .chain(&d.w1)
                .any(|v| !v.is_finite())
            {
                return false;
            }
            for j in 0..n {
                for i in 0..=j {
                    let sym = 0.5 * (d.w1[i + j * n] + d.w1[j + i * n]);
                    d.g[i + j * n] = sym;
                    d.g[j + i * n] = sym;
                }
            }
            if !d.implicit {
                pack_skron_triu(n, &d.g, &mut d.hs_packed);
            }
            true
        })
    }

    pub(crate) fn get_hs(&self, packed: &mut [f64]) {
        assert!(
            !self.data.implicit,
            "get_hs requires explicit real PSD scaling"
        );
        packed.copy_from_slice(&self.data.hs_packed);
    }

    pub fn mul_hs(&mut self, y: &mut [f64], x: &[f64]) {
        let n = self.n;
        if n == 0 {
            return;
        }
        if n == 1 {
            let g = self.data.g[0];
            y[0] = (g * g) * x[0];
            return;
        }
        let d = &mut *self.data;
        svec_to_mat(n, &mut d.w1, x);
        // Evaluate H(X) = R (R^T X R) R^T using the half-log-condition factor R.
        crate::parallel::with_psd_par(self.threads, n, |mut par| {
            let r = MatRef::from_column_major_slice(&d.r, n, n);
            matmul(
                MatMut::from_column_major_slice_mut(&mut d.w2, n, n),
                Accum::Replace,
                r.transpose(),
                MatRef::from_column_major_slice(&d.w1, n, n),
                1.0,
                par.reborrow(),
            );
            matmul(
                MatMut::from_column_major_slice_mut(&mut d.w3, n, n),
                Accum::Replace,
                MatRef::from_column_major_slice(&d.w2, n, n),
                r,
                1.0,
                par.reborrow(),
            );
            for j in 0..n {
                for i in 0..j {
                    let sym = 0.5 * (d.w3[i + j * n] + d.w3[j + i * n]);
                    d.w3[i + j * n] = sym;
                    d.w3[j + i * n] = sym;
                }
            }
            matmul(
                MatMut::from_column_major_slice_mut(&mut d.w2, n, n),
                Accum::Replace,
                r,
                MatRef::from_column_major_slice(&d.w3, n, n),
                1.0,
                par.reborrow(),
            );
            matmul(
                MatMut::from_column_major_slice_mut(&mut d.w1, n, n),
                Accum::Replace,
                MatRef::from_column_major_slice(&d.w2, n, n),
                r.transpose(),
                1.0,
                par.reborrow(),
            );
            mat_to_svec(n, y, &d.w1);
        })
    }

    /// Exact nonnegative quadratic form `<z, H z> = ||R^T Z R||_F^2`.
    pub(crate) fn quad_form_hs(&mut self, z: &[f64]) -> f64 {
        let n = self.n;
        if n == 0 {
            return 0.0;
        }
        if n == 1 {
            let v = self.data.g[0] * z[0];
            return v * v;
        }
        let d = &mut *self.data;
        congruence(
            self.threads,
            n,
            &d.r,
            false,
            z,
            &mut d.wvec,
            &mut d.w1,
            &mut d.w2,
            &mut d.w3,
        );
        d.wvec.iter().map(|&v| v * v).sum()
    }

    pub(crate) fn affine_ds(&self, ds: &mut [f64]) {
        ds.fill(0.0);
        for (k, &lam) in self.data.lambda.iter().enumerate() {
            ds[triangular_index(k)] = lam * lam;
        }
    }

    /// `y = W x` (`transpose = false`: `R^T X R`) or `W^T x` (`transpose = true`: `R X R^T`).
    pub(crate) fn mul_w(&mut self, transpose: bool, y: &mut [f64], x: &[f64]) {
        let n = self.n;
        if n == 0 {
            return;
        }
        if n == 1 {
            let r = self.data.r[0];
            y[0] = (r * r) * x[0];
            return;
        }
        let d = &mut *self.data;
        congruence(
            self.threads,
            n,
            &d.r,
            transpose,
            x,
            y,
            &mut d.w1,
            &mut d.w2,
            &mut d.w3,
        );
    }

    /// `y = W^-1 x` (`transpose = false`: `Rinv^T X Rinv`) or `W^-T x` (`transpose = true`: `Rinv X Rinv^T`).
    pub(crate) fn mul_winv(&mut self, transpose: bool, y: &mut [f64], x: &[f64]) {
        let n = self.n;
        if n == 0 {
            return;
        }
        if n == 1 {
            let ri = self.data.r_inv[0];
            y[0] = (ri * ri) * x[0];
            return;
        }
        let d = &mut *self.data;
        congruence(
            self.threads,
            n,
            &d.r_inv,
            transpose,
            x,
            y,
            &mut d.w1,
            &mut d.w2,
            &mut d.w3,
        );
    }

    /// `shift = W^-T(step_s) o W(step_z) - sigma_mu * e`
    pub(crate) fn combined_ds_shift(
        &mut self,
        shift: &mut [f64],
        step_z: &mut [f64],
        step_s: &mut [f64],
        sigma_mu: f64,
    ) {
        shift.copy_from_slice(step_z);
        self.mul_w(false, step_z, shift);
        shift.copy_from_slice(step_s);
        self.mul_winv(true, step_s, shift);
        self.circ_op(shift, step_s, step_z);
        self.scaled_unit_shift(shift, -sigma_mu);
    }

    /// `out = W^T (lambda \ ds)`
    pub(crate) fn ds_from_dz_offset(&mut self, out: &mut [f64], ds: &[f64], work: &mut [f64]) {
        self.lambda_inv_circ_op(work, ds);
        self.mul_w(true, out, work);
    }

    /// Gondzio centrality corrector shift `out = -(proj_{[lo, hi]}(V) - V)` where
    /// `V = 1/2 (S_hat Z_hat + Z_hat S_hat)` at trial step `alpha`.
    pub(crate) fn gondzio_rhs_shift(
        &mut self,
        out: &mut [f64],
        dz: &[f64],
        ds: &[f64],
        alpha: f64,
        lo: f64,
        hi: f64,
    ) -> bool {
        let n = self.n;
        if n == 0 {
            return true;
        }
        let d = &mut *self.data;
        if n == 1 {
            let lam = d.lambda[0];
            let z_hat = lam + alpha * (d.r[0] * d.r[0]) * dz[0];
            let s_hat = lam + alpha * (d.r_inv[0] * d.r_inv[0]) * ds[0];
            let v = s_hat * z_hat;
            if !v.is_finite() {
                return false;
            }
            out[0] = super::gondzio_delta(v, lo, hi);
            return true;
        }
        // Store W(dz) in `out` temporarily and W^-T(ds) in `d.wvec`, hitting the
        // step-length congruence cache whenever `dz` and `ds` were just evaluated.
        if d.dual_step.matches(dz) {
            for (dst, &(_, val)) in out.iter_mut().zip(&d.dual_step.entries) {
                *dst = val;
            }
        } else {
            congruence(
                self.threads,
                n,
                &d.r,
                false,
                dz,
                out,
                &mut d.w1,
                &mut d.w2,
                &mut d.w3,
            );
        }
        if d.primal_step.matches(ds) {
            for (dst, &(_, val)) in d.wvec.iter_mut().zip(&d.primal_step.entries) {
                *dst = val;
            }
        } else {
            congruence(
                self.threads,
                n,
                &d.r_inv,
                true,
                ds,
                &mut d.wvec,
                &mut d.w1,
                &mut d.w2,
                &mut d.w3,
            );
        }
        // d.w1 = Z_hat = diag(lambda) + alpha * W(dz)
        svec_to_mat(n, &mut d.w1, out);
        for v in &mut d.w1 {
            *v *= alpha;
        }
        for (i, &lam) in d.lambda.iter().enumerate() {
            d.w1[i + i * n] += lam;
        }
        // d.w2 = S_hat = diag(lambda) + alpha * W^-T(ds)
        svec_to_mat(n, &mut d.w2, &d.wvec);
        for v in &mut d.w2 {
            *v *= alpha;
        }
        for (i, &lam) in d.lambda.iter().enumerate() {
            d.w2[i + i * n] += lam;
        }
        // d.w3 = S_hat * Z_hat
        crate::parallel::with_psd_par(self.threads, n, |mut par| {
            matmul(
                MatMut::from_column_major_slice_mut(&mut d.w3, n, n),
                Accum::Replace,
                MatRef::from_column_major_slice(&d.w2, n, n),
                MatRef::from_column_major_slice(&d.w1, n, n),
                1.0,
                par.reborrow(),
            );
            // d.w1 = 0.5 * (S_hat Z_hat + Z_hat S_hat)
            for j in 0..n {
                for i in 0..=j {
                    let sym = 0.5 * (d.w3[i + j * n] + d.w3[j + i * n]);
                    if !sym.is_finite() {
                        return false;
                    }
                    d.w1[i + j * n] = sym;
                    d.w1[j + i * n] = sym;
                }
            }
            let Ok(eig) = MatRef::from_column_major_slice(&d.w1, n, n)
                .self_adjoint_eigen(Side::Lower, par.reborrow())
            else {
                return false;
            };
            let vals = eig.S().column_vector();
            let u = eig.U();
            let mut any_nonzero = false;
            for j in 0..n {
                let ev = vals[j];
                if !ev.is_finite() {
                    return false;
                }
                let neg_delta = super::gondzio_delta(ev, lo, hi);
                if neg_delta != 0.0 {
                    any_nonzero = true;
                }
                let col = &mut d.w2[j * n..(j + 1) * n];
                for (i, dst) in col.iter_mut().enumerate() {
                    *dst = neg_delta * u[(i, j)];
                }
            }
            if !any_nonzero {
                out.fill(0.0);
                return true;
            }
            matmul(
                MatMut::from_column_major_slice_mut(&mut d.w3, n, n),
                Accum::Replace,
                MatRef::from_column_major_slice(&d.w2, n, n),
                u.transpose(),
                1.0,
                par.reborrow(),
            );
            mat_to_svec(n, out, &d.w3);
            out.iter().all(|v| v.is_finite())
        })
    }

    pub fn step_length(&mut self, dz: &[f64], ds: &[f64], cap: f64) -> (f64, f64) {
        let n = self.n;
        if n == 0 {
            return (cap, cap);
        }
        let check_cap = self.data.implicit && (4..=16).contains(&n);
        if n == 1 {
            let isq = self.data.lambda_inv_sqrt[0];
            let r = self.data.r[0];
            let ri = self.data.r_inv[0];
            let az = scalar_step(dz[0] * (r * r) * (isq * isq), cap);
            let a_s = scalar_step(ds[0] * (ri * ri) * (isq * isq), cap);
            return (az, a_s);
        }
        let d = &mut *self.data;
        d.dual_step.valid = false;
        d.primal_step.valid = false;
        congruence(
            self.threads,
            n,
            &d.r,
            false,
            dz,
            &mut d.wvec,
            &mut d.w1,
            &mut d.w2,
            &mut d.w3,
        );
        d.dual_step.remember(dz, &d.wvec);
        let az = psd_step_component(
            self.threads,
            n,
            &d.wvec,
            &d.lambda_inv_sqrt,
            cap,
            check_cap,
            &mut d.w1,
            &mut d.w2,
        );
        congruence(
            self.threads,
            n,
            &d.r_inv,
            true,
            ds,
            &mut d.wvec,
            &mut d.w1,
            &mut d.w2,
            &mut d.w3,
        );
        d.primal_step.remember(ds, &d.wvec);
        let a_s = psd_step_component(
            self.threads,
            n,
            &d.wvec,
            &d.lambda_inv_sqrt,
            cap,
            check_cap,
            &mut d.w1,
            &mut d.w2,
        );
        (az, a_s)
    }

    fn circ_op(&mut self, out: &mut [f64], y: &[f64], z: &[f64]) {
        let n = self.n;
        if n == 0 {
            return;
        }
        if n == 1 {
            out[0] = y[0] * z[0];
            return;
        }
        let d = &mut *self.data;
        svec_to_mat(n, &mut d.w1, y);
        svec_to_mat(n, &mut d.w2, z);
        // (Y Z + Z Y) / 2; mat_to_svec averages (i,j) and (j,i) so Y*Z suffices because (Y*Z)^T = Z*Y.
        crate::parallel::with_psd_par(self.threads, n, |mut par| {
            matmul(
                MatMut::from_column_major_slice_mut(&mut d.w3, n, n),
                Accum::Replace,
                MatRef::from_column_major_slice(&d.w1, n, n),
                MatRef::from_column_major_slice(&d.w2, n, n),
                1.0,
                par.reborrow(),
            );
            mat_to_svec(n, out, &d.w3);
        })
    }

    fn lambda_inv_circ_op(&mut self, out: &mut [f64], z: &[f64]) {
        let n = self.n;
        let lam = &self.data.lambda;
        let mut idx = 0;
        for j in 0..n {
            for i in 0..=j {
                out[idx] = (2.0 * z[idx]) / (lam[i] + lam[j]);
                idx += 1;
            }
        }
    }
}

#[inline]
fn scalar_step(gamma: f64, cap: f64) -> f64 {
    if !gamma.is_finite() {
        0.0
    } else if gamma < 0.0 {
        cap.min(-gamma.recip())
    } else {
        cap
    }
}

#[allow(clippy::too_many_arguments)]
fn congruence(
    threads: usize,
    n: usize,
    rx: &[f64],
    transpose: bool,
    x: &[f64],
    y: &mut [f64],
    w1: &mut [f64],
    w2: &mut [f64],
    w3: &mut [f64],
) {
    svec_to_mat(n, w1, x);
    let r_ref = MatRef::from_column_major_slice(rx, n, n);
    let x_ref = MatRef::from_column_major_slice(w1, n, n);
    crate::parallel::with_psd_par(threads, n, |mut par| {
        if transpose {
            // R * X * R^T
            matmul(
                MatMut::from_column_major_slice_mut(w2, n, n),
                Accum::Replace,
                x_ref,
                r_ref.transpose(),
                1.0,
                par.reborrow(),
            );
            matmul(
                MatMut::from_column_major_slice_mut(w3, n, n),
                Accum::Replace,
                r_ref,
                MatRef::from_column_major_slice(w2, n, n),
                1.0,
                par.reborrow(),
            );
        } else {
            // R^T * X * R
            matmul(
                MatMut::from_column_major_slice_mut(w2, n, n),
                Accum::Replace,
                r_ref.transpose(),
                x_ref,
                1.0,
                par.reborrow(),
            );
            matmul(
                MatMut::from_column_major_slice_mut(w3, n, n),
                Accum::Replace,
                MatRef::from_column_major_slice(w2, n, n),
                r_ref,
                1.0,
                par.reborrow(),
            );
        }
        mat_to_svec(n, y, w3);
    })
}

#[allow(clippy::too_many_arguments)]
fn psd_step_component(
    threads: usize,
    n: usize,
    d_svec: &[f64],
    lambda_inv_sqrt: &[f64],
    cap: f64,
    check_cap: bool,
    delta: &mut [f64],
    scratch: &mut [f64],
) -> f64 {
    svec_to_mat(n, delta, d_svec);
    for (j, &rj) in lambda_inv_sqrt.iter().enumerate() {
        for (i, &li) in lambda_inv_sqrt.iter().enumerate() {
            delta[i + j * n] *= li * rj;
        }
    }
    if check_cap && step_cap_feasible(n, delta, cap, scratch) {
        return cap;
    }
    let Ok(eigs) = crate::parallel::with_psd_par(threads, n, |par| {
        MatRef::from_column_major_slice(delta, n, n).self_adjoint_eigenvalues(Side::Lower, par)
    }) else {
        return 0.0;
    };
    let mut min_eig = f64::INFINITY;
    for &ev in &eigs {
        if !ev.is_finite() {
            return 0.0;
        }
        min_eig = min_eig.min(ev);
    }
    if min_eig < 0.0 {
        cap.min(-min_eig.recip())
    } else {
        cap
    }
}

fn step_cap_feasible(n: usize, delta: &[f64], cap: f64, scratch: &mut [f64]) -> bool {
    if !cap.is_finite() || cap <= 0.0 || !cap.is_normal() {
        return false;
    }
    let mut norm = 0.0_f64;
    for i in 0..n {
        let mut row_sum = 0.0;
        for j in 0..n {
            let v = delta[i.min(j) + i.max(j) * n];
            if !v.is_finite() || (v != 0.0 && !v.is_normal()) {
                return false;
            }
            row_sum += v.abs();
        }
        if !row_sum.is_finite() {
            return false;
        }
        norm = norm.max(row_sum);
    }
    let scaled_norm = cap * norm;
    if !scaled_norm.is_finite() || (norm != 0.0 && !scaled_norm.is_normal()) {
        return false;
    }
    let beta = (1.0 + scaled_norm).max(1.0);
    let shift = 64.0 * (n as f64) * (n as f64) * f64::EPSILON * beta;
    if !beta.is_finite() || !shift.is_finite() || !shift.is_normal() || shift <= 0.0 {
        return false;
    }
    for j in 0..n {
        for i in 0..=j {
            let orig = delta[i + j * n];
            let scaled = cap * orig;
            if !scaled.is_finite() || (orig != 0.0 && !scaled.is_normal()) {
                return false;
            }
            let val = if i == j { 1.0 + scaled - shift } else { scaled };
            if !val.is_finite() || (val != 0.0 && !val.is_normal()) {
                return false;
            }
            scratch[i + j * n] = val;
            scratch[j + i * n] = val;
        }
    }
    let Ok(llt) = MatRef::from_column_major_slice(scratch, n, n).llt(Side::Lower, Par::Seq) else {
        return false;
    };
    let l = llt.L();
    for j in 0..n {
        if !l[(j, j)].is_finite() || l[(j, j)] <= 0.0 {
            return false;
        }
        for i in j + 1..n {
            if !l[(i, j)].is_finite() {
                return false;
            }
        }
    }
    true
}

/// Pack upper triangle of `G ⊗_s G` in column-major packed triangular order.
fn pack_skron_triu(n: usize, g: &[f64], out: &mut [f64]) {
    let mut offset = 0usize;
    let mut col = 0usize;
    for l in 0..n {
        for k in 0..=l {
            let mut row = 0usize;
            let kl_eq = k == l;
            for j in 0..n {
                let gjl = g[j + l * n];
                let gjk = g[j + k * n];
                for i in 0..=j {
                    if row > col {
                        break;
                    }
                    let ij_eq = i == j;
                    out[offset] = match (ij_eq, kl_eq) {
                        (false, false) => g[i + k * n] * gjl + g[i + l * n] * gjk,
                        (true, false) => SQRT_2 * gjl * gjk,
                        (false, true) => SQRT_2 * g[i + l * n] * gjk,
                        (true, true) => gjl * gjl,
                    };
                    offset += 1;
                    row += 1;
                }
            }
            col += 1;
        }
    }
}
