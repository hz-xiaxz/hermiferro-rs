//! Native complex Hermitian positive semidefinite cone in trace-orthonormal
//! upper-column interleaved `hvec` coordinates, backed directly by `colmat 0.34.0`
//! and optional system LP64 `zheevd_`.
#[cfg(feature = "native-lapack")]
use super::native_eigen::NativeHermitianEigenWorkspace;
use crate::{Error, Result};
use colmat::linalg::matmul::matmul;
use colmat::{Accum, MatMut, MatRef, Par, Side};
use num_complex::Complex64;
use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

#[derive(Clone, Copy)]
enum Coordinate {
    Diagonal(usize),
    Real(usize, usize),
    Imaginary(usize, usize),
}

impl Coordinate {
    fn location(self) -> (usize, usize) {
        match self {
            Self::Diagonal(i) => (i, i),
            Self::Real(i, j) | Self::Imaginary(i, j) => (i, j),
        }
    }

    fn pack(self, value: Complex64) -> f64 {
        match self {
            Self::Diagonal(_) => value.re,
            Self::Real(_, _) => SQRT_2 * value.re,
            Self::Imaginary(_, _) => SQRT_2 * value.im,
        }
    }
}

#[inline]
fn diagonal_index(j: usize) -> usize {
    (j + 1) * (j + 1) - 1
}

#[inline]
fn idx(n: usize, i: usize, j: usize) -> usize {
    i + n * j
}

fn unpack(n: usize, coordinates: &[Coordinate], values: &[f64], out: &mut [Complex64]) {
    for (&coordinate, &value) in coordinates.iter().zip(values) {
        match coordinate {
            Coordinate::Diagonal(i) => out[idx(n, i, i)] = Complex64::new(value, 0.0),
            Coordinate::Real(i, j) => {
                let v = FRAC_1_SQRT_2 * value;
                out[idx(n, i, j)].re = v;
                out[idx(n, j, i)].re = v;
            }
            Coordinate::Imaginary(i, j) => {
                let v = FRAC_1_SQRT_2 * value;
                out[idx(n, i, j)].im = v;
                out[idx(n, j, i)].im = -v;
            }
        }
    }
}

#[inline]
fn symmetrized(n: usize, matrix: &[Complex64], i: usize, j: usize) -> Complex64 {
    0.5 * matrix[idx(n, i, j)] + 0.5 * matrix[idx(n, j, i)].conj()
}

#[derive(Clone, Copy)]
enum Op {
    Normal,
    Adjoint,
}

fn matmul_into(
    par: Par<'_>,
    n: usize,
    a: &[Complex64],
    op_a: Op,
    b: &[Complex64],
    op_b: Op,
    out: &mut [Complex64],
) {
    let a = MatRef::from_column_major_slice(a, n, n);
    let b = MatRef::from_column_major_slice(b, n, n);
    let out = MatMut::from_column_major_slice_mut(out, n, n);
    let one = Complex64::new(1.0, 0.0);
    match (op_a, op_b) {
        (Op::Normal, Op::Normal) => matmul(out, Accum::Replace, a, b, one, par),
        (Op::Normal, Op::Adjoint) => matmul(out, Accum::Replace, a, b.adjoint(), one, par),
        (Op::Adjoint, Op::Normal) => matmul(out, Accum::Replace, a.adjoint(), b, one, par),
        (Op::Adjoint, Op::Adjoint) => {
            matmul(out, Accum::Replace, a.adjoint(), b.adjoint(), one, par)
        }
    }
}

fn congruence_into(
    threads: usize,
    n: usize,
    a: &[Complex64],
    op: Op,
    x: &[Complex64],
    scratch: &mut [Complex64],
    out: &mut [Complex64],
) {
    crate::parallel::with_psd_par(threads, n, |mut par| {
        matmul_into(par.reborrow(), n, a, op, x, Op::Normal, scratch);
        let left = MatRef::from_column_major_slice(scratch, n, n);
        let a = MatRef::from_column_major_slice(a, n, n);
        let out = MatMut::from_column_major_slice_mut(out, n, n);
        match op {
            Op::Normal => crate::linalg::hermitian_product(out, left, a.adjoint(), par),
            Op::Adjoint => crate::linalg::hermitian_product(out, left, a, par),
        }
    })
}

fn set_identity(n: usize, matrix: &mut [Complex64]) {
    matrix.fill(Complex64::default());
    for i in 0..n {
        matrix[idx(n, i, i)].re = 1.0;
    }
}

fn packed_congruence<'a>(
    n: usize,
    coordinates: &'a [Coordinate],
    matrix: &'a [Complex64],
) -> impl Iterator<Item = f64> + 'a {
    coordinates.iter().map(move |&coordinate| {
        let (i, j) = coordinate.location();
        coordinate.pack(symmetrized(n, matrix, i, j))
    })
}

struct StepCongruence {
    entries: Vec<(u64, f64)>,
    valid: bool,
}

impl StepCongruence {
    fn new(width: usize) -> Self {
        Self {
            entries: vec![(0, 0.0); width],
            valid: false,
        }
    }

    fn remember(&mut self, input: &[f64], packed: impl Iterator<Item = f64>) {
        self.valid = input.len() == self.entries.len()
            && self
                .entries
                .iter_mut()
                .zip(input)
                .zip(packed)
                .all(|((entry, &inp), packed)| {
                    *entry = (inp.to_bits(), packed);
                    inp.is_finite() && packed.is_finite()
                });
    }

    fn matches(&self, input: &[f64]) -> bool {
        self.valid
            && input.len() == self.entries.len()
            && self
                .entries
                .iter()
                .zip(input)
                .all(|(&(bits, _), &inp)| bits == inp.to_bits())
    }
}

#[derive(Clone, Copy)]
enum Scaling {
    R,
    Inverse,
}

struct HermitianConeData {
    cap_llt: super::StepCholesky,
    coordinates: Vec<Coordinate>,
    lambda: Vec<f64>,
    lambda_inv_sqrt: Vec<f64>,
    r: Vec<Complex64>,
    r_inv: Vec<Complex64>,
    g: Vec<Complex64>,
    x: Vec<Complex64>,
    y: Vec<Complex64>,
    tmp1: Vec<Complex64>,
    tmp2: Vec<Complex64>,
    primal_step: StepCongruence,
    dual_step: StepCongruence,
    #[cfg(feature = "native-lapack")]
    eigen_workspace: NativeHermitianEigenWorkspace,
}

impl HermitianConeData {
    fn clear_step_congruences(&mut self) {
        self.primal_step.valid = false;
        self.dual_step.valid = false;
    }
}

/// Complex Hermitian PSD cone of matrix side `n` (`numel = n^2`, `degree = n`).
pub(crate) struct HermitianPsdCone {
    pub(super) threads: usize,
    n: usize,
    data: Box<HermitianConeData>,
}

impl HermitianPsdCone {
    pub(crate) fn new(n: usize) -> Self {
        let width = n
            .checked_mul(n)
            .expect("Hermitian PSD cone dimension overflow");
        let mut coordinates = Vec::with_capacity(width);
        for j in 0..n {
            for i in 0..j {
                coordinates.push(Coordinate::Real(i, j));
                coordinates.push(Coordinate::Imaginary(i, j));
            }
            coordinates.push(Coordinate::Diagonal(j));
        }
        let matrix = || vec![Complex64::default(); width];
        let scratch = || if n > 1 { matrix() } else { Vec::new() };
        let mut cone = Self {
            threads: 1,
            n,
            data: Box::new(HermitianConeData {
                cap_llt: super::StepCholesky::new::<Complex64>(n),
                coordinates,
                lambda: vec![0.0; n],
                lambda_inv_sqrt: vec![0.0; n],
                r: matrix(),
                r_inv: matrix(),
                g: matrix(),
                x: scratch(),
                y: scratch(),
                tmp1: scratch(),
                tmp2: scratch(),
                primal_step: StepCongruence::new(if n > 1 { width } else { 0 }),
                dual_step: StepCongruence::new(if n > 1 { width } else { 0 }),
                #[cfg(feature = "native-lapack")]
                eigen_workspace: NativeHermitianEigenWorkspace::default(),
            }),
        };
        cone.set_identity_scaling();
        cone
    }

    pub(crate) fn degree(&self) -> usize {
        self.n
    }

    pub(crate) fn numel(&self) -> usize {
        self.data.coordinates.len()
    }

    /// Column-major Hermitian matrix `G = R R^H` for congruence map `X -> G X G`.
    pub(crate) fn congruence_scaling(&self) -> &[Complex64] {
        &self.data.g
    }

    /// Column-major NT factor `R` satisfying `G = R R^H` with half the log-condition number of `G`.
    pub(crate) fn scaling_factor(&self) -> &[Complex64] {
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
        let f = &mut *self.data;
        unpack(n, &f.coordinates, z, &mut f.x);
        #[cfg(not(feature = "native-lapack"))]
        let spectrum = eigenvalues::<true>(self.threads, n, &f.x);
        #[cfg(feature = "native-lapack")]
        let spectrum = f
            .eigen_workspace
            .values(n, &f.x)
            .and_then(summarize::<true>);
        spectrum.unwrap_or((f64::NAN, f64::NAN))
    }

    pub(crate) fn scaled_unit_shift(&self, z: &mut [f64], alpha: f64) {
        for j in 0..self.n {
            z[diagonal_index(j)] += alpha;
        }
    }

    pub(crate) fn set_identity_scaling(&mut self) {
        self.data.clear_step_congruences();
        set_identity(self.n, &mut self.data.r);
        set_identity(self.n, &mut self.data.r_inv);
        set_identity(self.n, &mut self.data.g);
    }

    pub(crate) fn update_scaling(&mut self, s: &[f64], z: &[f64]) -> bool {
        self.n == 0 || self.factor_scaling(s, z).is_some()
    }

    fn factor_scaling(&mut self, s: &[f64], z: &[f64]) -> Option<()> {
        let n = self.n;
        let f = &mut *self.data;
        f.clear_step_congruences();
        if n == 1 {
            let (s0, z0) = (s[0], z[0]);
            if !s0.is_finite() || !z0.is_finite() || s0 <= 0.0 || z0 <= 0.0 {
                return None;
            }
            let ls = s0.sqrt();
            let lz = z0.sqrt();
            let lambda = lz * ls;
            let inv_sqrt = lambda.sqrt().recip();
            let r = ls * inv_sqrt;
            let r_inv = lz * inv_sqrt;
            let g = r * r;
            if ![lambda, inv_sqrt, r, r_inv, g]
                .into_iter()
                .all(|v| v.is_finite() && v > 0.0)
            {
                return None;
            }
            f.lambda[0] = lambda;
            f.lambda_inv_sqrt[0] = inv_sqrt;
            f.r[0] = Complex64::new(r, 0.0);
            f.r_inv[0] = Complex64::new(r_inv, 0.0);
            f.g[0] = Complex64::new(g, 0.0);
            return Some(());
        }
        unpack(n, &f.coordinates, s, &mut f.x);
        unpack(n, &f.coordinates, z, &mut f.y);
        crate::parallel::with_psd_par(self.threads, n, |mut par| {
            let ls_llt = MatRef::from_column_major_slice(&f.x, n, n)
                .llt(Side::Lower, par.reborrow())
                .ok()?;
            let lz_llt = MatRef::from_column_major_slice(&f.y, n, n)
                .llt(Side::Lower, par.reborrow())
                .ok()?;
            let (ls_ref, lz_ref) = (ls_llt.L(), lz_llt.L());
            f.x.fill(Complex64::default());
            f.y.fill(Complex64::default());
            for j in 0..n {
                for i in j..n {
                    f.x[i + j * n] = ls_ref[(i, j)];
                    f.y[i + j * n] = lz_ref[(i, j)];
                }
            }
            matmul_into(
                par.reborrow(),
                n,
                &f.y,
                Op::Adjoint,
                &f.x,
                Op::Normal,
                &mut f.tmp1,
            );
            let svd = MatRef::from_column_major_slice(&f.tmp1, n, n)
                .thin_svd(par.reborrow())
                .ok()?;
            let s_col = svd.S().column_vector();
            for i in 0..n {
                let value = s_col[i].re;
                if !value.is_finite() || value <= 0.0 {
                    return None;
                }
                f.lambda[i] = value;
                f.lambda_inv_sqrt[i] = value.sqrt().recip();
            }
            matmul(
                MatMut::from_column_major_slice_mut(&mut f.tmp1, n, n),
                Accum::Replace,
                MatRef::from_column_major_slice(&f.x, n, n),
                svd.V(),
                Complex64::new(1.0, 0.0),
                par.reborrow(),
            );
            matmul(
                MatMut::from_column_major_slice_mut(&mut f.tmp2, n, n),
                Accum::Replace,
                svd.U().adjoint(),
                MatRef::from_column_major_slice(&f.y, n, n).adjoint(),
                Complex64::new(1.0, 0.0),
                par.reborrow(),
            );
            for (column, &scale) in f.tmp1.chunks_exact_mut(n).zip(&f.lambda_inv_sqrt) {
                for value in column {
                    *value *= scale;
                }
            }
            for column in f.tmp2.chunks_exact_mut(n) {
                for (value, &scale) in column.iter_mut().zip(&f.lambda_inv_sqrt) {
                    *value *= scale;
                }
            }
            let r = MatRef::from_column_major_slice(&f.tmp1, n, n);
            crate::linalg::hermitian_product(
                MatMut::from_column_major_slice_mut(&mut f.x, n, n),
                r,
                r.adjoint(),
                par,
            );
            if [f.tmp1.as_slice(), f.tmp2.as_slice(), f.x.as_slice()]
                .into_iter()
                .flatten()
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
            {
                return None;
            }
            f.r.copy_from_slice(&f.tmp1);
            f.r_inv.copy_from_slice(&f.tmp2);
            f.g.copy_from_slice(&f.x);
            Some(())
        })
    }

    pub(crate) fn get_hs(&self, packed: &mut [f64]) {
        let n = self.n;
        let f = &self.data;
        if n == 1 {
            let g = f.g[0].re;
            packed[0] = g * g;
            return;
        }
        let g = |i, j| f.g[idx(n, i, j)];
        let mut offset = 0;
        for (column, &source) in f.coordinates.iter().enumerate() {
            let (k, l) = source.location();
            for &target in &f.coordinates[..=column] {
                let (i, j) = target.location();
                let a = g(i, k) * g(j, l).conj();
                let value = match source {
                    Coordinate::Diagonal(_) => a,
                    Coordinate::Real(_, _) => FRAC_1_SQRT_2 * (a + g(i, l) * g(j, k).conj()),
                    Coordinate::Imaginary(_, _) => {
                        let diff = a - g(i, l) * g(j, k).conj();
                        FRAC_1_SQRT_2 * Complex64::new(-diff.im, diff.re)
                    }
                };
                packed[offset] = target.pack(value);
                offset += 1;
            }
        }
    }

    pub(crate) fn scaling_is_ill_conditioned(&self) -> bool {
        let r_sq: f64 = self.data.r.iter().map(|v| v.norm_sqr()).sum();
        let rinv_sq: f64 = self.data.r_inv.iter().map(|v| v.norm_sqr()).sum();
        crate::linalg::nt_scaling_ill_conditioned(self.n, r_sq, rinv_sq)
    }

    pub(crate) fn mul_hs(&mut self, y: &mut [f64], x: &[f64]) {
        let n = self.n;
        if n == 0 {
            return;
        }
        let use_factor = self.scaling_is_ill_conditioned();
        let f = &mut *self.data;
        if n == 1 {
            y[0] = (f.g[0].re * f.g[0].re) * x[0];
            return;
        }
        unpack(n, &f.coordinates, x, &mut f.x);
        crate::parallel::with_psd_par(self.threads, n, |par| {
            crate::linalg::nt_congruence(
                MatRef::from_column_major_slice(&f.g, n, n),
                use_factor.then(|| MatRef::from_column_major_slice(&f.r, n, n)),
                MatMut::from_column_major_slice_mut(&mut f.x, n, n),
                MatMut::from_column_major_slice_mut(&mut f.tmp1, n, n),
                MatMut::from_column_major_slice_mut(&mut f.tmp2, n, n),
                par,
            );
        });
        for (dest, val) in y
            .iter_mut()
            .zip(packed_congruence(n, &f.coordinates, &f.tmp2))
        {
            *dest = val;
        }
    }

    /// Exact nonnegative quadratic form `<z, H z> = ||R^H Z R||_F^2`.
    pub(crate) fn quad_form_hs(&mut self, z: &[f64]) -> f64 {
        let n = self.n;
        if n == 0 {
            return 0.0;
        }
        let f = &mut *self.data;
        if n == 1 {
            let v = f.g[0].re * z[0];
            return v * v;
        }
        unpack(n, &f.coordinates, z, &mut f.x);
        congruence_into(
            self.threads,
            n,
            &f.r,
            Op::Adjoint,
            &f.x,
            &mut f.tmp1,
            &mut f.tmp2,
        );
        f.tmp2.iter().map(|c| c.norm_sqr()).sum()
    }

    pub(crate) fn affine_ds(&self, ds: &mut [f64]) {
        ds.fill(0.0);
        for (j, &value) in self.data.lambda.iter().enumerate() {
            ds[diagonal_index(j)] = value * value;
        }
    }

    pub(crate) fn combined_ds_shift(
        &mut self,
        shift: &mut [f64],
        step_z: &mut [f64],
        step_s: &mut [f64],
        sigma_mu: f64,
    ) {
        shift.copy_from_slice(step_z);
        self.apply_congruence(Scaling::R, Op::Adjoint, step_z, shift);
        shift.copy_from_slice(step_s);
        self.apply_congruence(Scaling::Inverse, Op::Normal, step_s, shift);
        self.circ_op(shift, step_s, step_z);
        self.scaled_unit_shift(shift, -sigma_mu);
    }

    pub(crate) fn ds_from_dz_offset(&mut self, out: &mut [f64], ds: &[f64], work: &mut [f64]) {
        let f = &self.data;
        for ((value, &coordinate), &rhs) in work.iter_mut().zip(&f.coordinates).zip(ds) {
            let (i, j) = coordinate.location();
            *value = (2.0 * rhs) / (f.lambda[i] + f.lambda[j]);
        }
        self.apply_congruence(Scaling::R, Op::Normal, out, work);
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
        if n == 1 {
            let f = &self.data;
            let lam = f.lambda[0];
            let z_hat = lam + alpha * (f.r[0].re * f.r[0].re) * dz[0];
            let s_hat = lam + alpha * (f.r_inv[0].re * f.r_inv[0].re) * ds[0];
            let v = s_hat * z_hat;
            if !v.is_finite() {
                return false;
            }
            out[0] = super::gondzio_delta(v, lo, hi);
            return true;
        }
        // 1. W(dz) -> `out` (hits `dual_step` cache after `step_length`), unpack into `f.y`.
        self.apply_congruence(Scaling::R, Op::Adjoint, out, dz);
        {
            let f = &mut *self.data;
            unpack(n, &f.coordinates, out, &mut f.y);
            for v in &mut f.y {
                *v *= alpha;
            }
            for (i, &lam) in f.lambda.iter().enumerate() {
                f.y[i + i * n].re += lam;
            }
        }
        // 2. W^-T(ds) -> `out` (hits `primal_step` cache after `step_length`), unpack into `f.x`.
        self.apply_congruence(Scaling::Inverse, Op::Normal, out, ds);
        let f = &mut *self.data;
        unpack(n, &f.coordinates, out, &mut f.x);
        for v in &mut f.x {
            *v *= alpha;
        }
        for (i, &lam) in f.lambda.iter().enumerate() {
            f.x[i + i * n].re += lam;
        }
        // 3. tmp1 = S_hat * Z_hat; x = 0.5 * (tmp1 + tmp1^H)
        crate::parallel::with_psd_par(self.threads, n, |par| {
            matmul_into(par, n, &f.x, Op::Normal, &f.y, Op::Normal, &mut f.tmp1)
        });
        for j in 0..n {
            for i in 0..=j {
                let sym = symmetrized(n, &f.tmp1, i, j);
                if !sym.re.is_finite() || !sym.im.is_finite() {
                    return false;
                }
                f.x[i + j * n] = sym;
                f.x[j + i * n] = sym.conj();
            }
        }
        #[cfg(feature = "native-lapack")]
        {
            let Some((vals, vecs)) = f.eigen_workspace.eigenvectors(n, &f.x) else {
                return false;
            };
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
                let src = &vecs[j * n..(j + 1) * n];
                let dst = &mut f.tmp1[j * n..(j + 1) * n];
                for (d, &u) in dst.iter_mut().zip(src) {
                    *d = u * neg_delta;
                }
            }
            if !any_nonzero {
                out.fill(0.0);
                return true;
            }
            crate::parallel::with_psd_par(self.threads, n, |par| {
                matmul(
                    MatMut::from_column_major_slice_mut(&mut f.tmp2, n, n),
                    Accum::Replace,
                    MatRef::from_column_major_slice(&f.tmp1, n, n),
                    MatRef::from_column_major_slice(vecs, n, n).adjoint(),
                    Complex64::new(1.0, 0.0),
                    par,
                )
            });
        }
        #[cfg(not(feature = "native-lapack"))]
        {
            let Ok(eig) = crate::parallel::with_psd_par(self.threads, n, |par| {
                MatRef::from_column_major_slice(&f.x, n, n).self_adjoint_eigen(Side::Lower, par)
            }) else {
                return false;
            };
            let vals = eig.S().column_vector();
            let u = eig.U();
            let mut any_nonzero = false;
            for j in 0..n {
                let ev = vals[j].re;
                if !ev.is_finite() {
                    return false;
                }
                let neg_delta = super::gondzio_delta(ev, lo, hi);
                if neg_delta != 0.0 {
                    any_nonzero = true;
                }
                let dst = &mut f.tmp1[j * n..(j + 1) * n];
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = u[(i, j)] * neg_delta;
                }
            }
            if !any_nonzero {
                out.fill(0.0);
                return true;
            }
            crate::parallel::with_psd_par(self.threads, n, |par| {
                matmul(
                    MatMut::from_column_major_slice_mut(&mut f.tmp2, n, n),
                    Accum::Replace,
                    MatRef::from_column_major_slice(&f.tmp1, n, n),
                    u.adjoint(),
                    Complex64::new(1.0, 0.0),
                    par,
                )
            });
        }
        for (dest, val) in out
            .iter_mut()
            .zip(packed_congruence(n, &f.coordinates, &f.tmp2))
        {
            *dest = val;
        }
        out.iter().all(|v| v.is_finite())
    }

    pub(crate) fn step_length(&mut self, dz: &[f64], ds: &[f64], cap: f64) -> (f64, f64) {
        (
            self.step_component(dz, false, cap),
            self.step_component(ds, true, cap),
        )
    }

    fn apply_congruence(&mut self, scaling: Scaling, op: Op, y: &mut [f64], x: &[f64]) {
        let n = self.n;
        if n == 0 {
            return;
        }
        let f = &mut *self.data;
        if n == 1 {
            let m = match scaling {
                Scaling::R => f.r[0].re,
                Scaling::Inverse => f.r_inv[0].re,
            };
            y[0] = (m * m) * x[0];
            return;
        }
        let cached = match (&scaling, op) {
            (Scaling::R, Op::Adjoint) => Some(&f.dual_step),
            (Scaling::Inverse, Op::Normal) => Some(&f.primal_step),
            _ => None,
        };
        if let Some(cached) = cached.filter(|c| c.matches(x)) {
            for (dest, &(_, val)) in y.iter_mut().zip(&cached.entries) {
                *dest = val;
            }
            return;
        }
        let matrix = match scaling {
            Scaling::R => &f.r,
            Scaling::Inverse => &f.r_inv,
        };
        unpack(n, &f.coordinates, x, &mut f.x);
        congruence_into(self.threads, n, matrix, op, &f.x, &mut f.tmp1, &mut f.tmp2);
        for (dest, val) in y
            .iter_mut()
            .zip(packed_congruence(n, &f.coordinates, &f.tmp2))
        {
            *dest = val;
        }
    }

    fn step_component(&mut self, direction: &[f64], primal: bool, cap: f64) -> f64 {
        let n = self.n;
        if n == 0 {
            return cap;
        }
        let f = &mut *self.data;
        if n == 1 {
            let d0 = direction[0];
            if !d0.is_finite() {
                return 0.0;
            }
            let m = if primal { f.r_inv[0].re } else { f.r[0].re };
            let inv_sqrt = f.lambda_inv_sqrt[0];
            let minimum = ((m * m) * d0) * inv_sqrt * inv_sqrt;
            if !minimum.is_finite() {
                return 0.0;
            }
            return if minimum < 0.0 {
                cap.min(-minimum.recip())
            } else {
                cap
            };
        }
        let (matrix, op, cached) = if primal {
            (&f.r_inv, Op::Normal, &mut f.primal_step)
        } else {
            (&f.r, Op::Adjoint, &mut f.dual_step)
        };
        cached.valid = false;
        unpack(n, &f.coordinates, direction, &mut f.x);
        congruence_into(self.threads, n, matrix, op, &f.x, &mut f.tmp1, &mut f.tmp2);
        cached.remember(direction, packed_congruence(n, &f.coordinates, &f.tmp2));
        for (column, &right) in f.tmp2.chunks_exact_mut(n).zip(&f.lambda_inv_sqrt) {
            for (value, &left) in column.iter_mut().zip(&f.lambda_inv_sqrt) {
                *value = (*value * left) * right;
            }
        }
        if step_cap_feasible(n, &f.tmp2, cap, &mut f.x, &mut f.cap_llt) {
            return cap;
        }
        #[cfg(not(feature = "native-lapack"))]
        let spectrum = eigenvalues::<false>(self.threads, n, &f.tmp2);
        #[cfg(feature = "native-lapack")]
        let spectrum = f
            .eigen_workspace
            .values(n, &f.tmp2)
            .and_then(summarize::<false>);
        let Some((minimum, _)) = spectrum else {
            return 0.0;
        };
        if minimum < 0.0 {
            cap.min(-minimum.recip())
        } else {
            cap
        }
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
        let f = &mut *self.data;
        unpack(n, &f.coordinates, y, &mut f.x);
        unpack(n, &f.coordinates, z, &mut f.y);
        crate::parallel::with_psd_par(self.threads, n, |par| {
            matmul_into(par, n, &f.x, Op::Normal, &f.y, Op::Normal, &mut f.tmp1)
        });
        for (value, &coordinate) in out.iter_mut().zip(&f.coordinates) {
            let (i, j) = coordinate.location();
            *value = coordinate.pack(symmetrized(n, &f.tmp1, i, j));
        }
    }
}

fn step_cap_feasible(
    n: usize,
    delta: &[Complex64],
    cap: f64,
    scratch: &mut [Complex64],
    cap_llt: &mut super::StepCholesky,
) -> bool {
    if !cap.is_finite() || cap <= 0.0 {
        return false;
    }
    let mut largest = 0.0_f64;
    for j in 0..n {
        for i in j..n {
            let value = delta[i + j * n] * cap;
            let magnitude = value.re.abs() + value.im.abs();
            if !magnitude.is_finite() {
                return false;
            }
            largest = largest.max(magnitude);
            scratch[i + j * n] = value;
        }
    }
    // A successful factorization must clear the roundoff margin even when
    // I + cap * delta is almost singular. The lower triangle defines delta.
    let nf = n as f64;
    let margin = (64.0 * nf * nf * f64::EPSILON) * (1.0 + nf * largest);
    if !margin.is_finite() {
        return false;
    }
    for j in 0..n {
        let d = &mut scratch[j * (n + 1)];
        *d = Complex64::new((1.0 + d.re) - margin, 0.0);
    }
    cap_llt.positive(n, scratch)
}

#[cfg(not(feature = "native-lapack"))]
fn eigenvalues<const POSITIVE_SUM: bool>(
    threads: usize,
    n: usize,
    x: &[Complex64],
) -> Option<(f64, f64)> {
    let values = crate::parallel::with_psd_par(threads, n, |par| {
        MatRef::from_column_major_slice(x, n, n).self_adjoint_eigenvalues(Side::Lower, par)
    })
    .ok()?;
    summarize::<POSITIVE_SUM>(&values)
}

fn summarize<const POSITIVE_SUM: bool>(values: &[f64]) -> Option<(f64, f64)> {
    let mut minimum = f64::INFINITY;
    let mut positive_sum = 0.0;
    for &value in values {
        if !value.is_finite() {
            return None;
        }
        minimum = minimum.min(value);
        if POSITIVE_SUM {
            positive_sum += value.max(0.0);
        }
    }
    Some((minimum, positive_sum))
}

/// Reusable Hermitian minimum-eigenvalue checker for original-data cone verification.
#[derive(Default)]
pub(crate) struct HermitianEigenChecker {
    matrix: Vec<Complex64>,
    #[cfg(feature = "native-lapack")]
    eigen: NativeHermitianEigenWorkspace,
}

impl HermitianEigenChecker {
    /// Minimum eigenvalue of a Hermitian matrix stored in upper-column interleaved
    /// `hvec` coordinates (`sqrt(2)` off-diagonal scaling).
    pub(crate) fn min_eigenvalue(&mut self, v: &[f64], n: usize) -> Result<f64> {
        if n == 0 || n.checked_mul(n) != Some(v.len()) {
            return Err(Error::new("Hermitian vector dimension mismatch"));
        }
        crate::finite(v, "Hermitian cone vector")?;
        if n == 1 {
            return Ok(v[0]);
        }
        self.matrix.resize(v.len(), Complex64::new(0.0, 0.0));
        let mut k = 0;
        for j in 0..n {
            for i in 0..j {
                let z = Complex64::new(v[k], v[k + 1]) * FRAC_1_SQRT_2;
                self.matrix[j + i * n] = z.conj();
                #[cfg(not(feature = "native-lapack"))]
                {
                    self.matrix[i + j * n] = z;
                }
                k += 2;
            }
            self.matrix[j + j * n] = Complex64::new(v[k], 0.0);
            k += 1;
        }
        #[cfg(feature = "native-lapack")]
        let values = self
            .eigen
            .values(n, &self.matrix)
            .ok_or_else(|| Error::new("native Hermitian eigenvalue computation failed"))?;
        #[cfg(not(feature = "native-lapack"))]
        let owned_values = MatRef::from_column_major_slice(&self.matrix, n, n)
            .self_adjoint_eigenvalues(Side::Lower, Par::Seq)
            .map_err(|_| Error::new("colmat Hermitian eigenvalue computation failed"))?;
        #[cfg(not(feature = "native-lapack"))]
        let values = owned_values.as_slice();
        crate::finite(values, "Hermitian eigenvalues")?;
        Ok(values.iter().copied().fold(f64::INFINITY, f64::min))
    }
}

#[cfg(test)]
mod step_tests {
    use super::*;

    #[test]
    fn complex_cap_must_clear_the_psd_boundary() {
        // Eigenvalues of [[0, 2i], [-2i, 0]] are +2 and -2.
        let delta = [
            Complex64::ZERO,
            Complex64::new(0.0, -2.0),
            Complex64::new(0.0, 2.0),
            Complex64::ZERO,
        ];
        let mut matrix = delta;
        let mut chol = super::super::StepCholesky::new::<Complex64>(2);
        for (cap, expected) in [(0.49, true), (0.5, false), (0.51, false), (f64::NAN, false)] {
            assert_eq!(
                step_cap_feasible(2, &delta, cap, &mut matrix, &mut chol),
                expected
            );
        }
    }
}
