//! Checked real symmetric matrix utilities. Upper-column svec uses sqrt(2).
use crate::{Error, Result};
pub type Matrix = colmat::Mat<f64>;

/// Compute a product known to be self-adjoint and complete it from its upper triangle.
pub(crate) fn hermitian_product<T, R>(
    mut out: colmat::MatMut<'_, T>,
    lhs: colmat::MatRef<'_, T>,
    rhs: colmat::MatRef<'_, R>,
    par: colmat::Par<'_>,
) where
    T: colmat::traits::ComplexField,
    R: colmat::traits::Conjugate<Canonical = T>,
{
    use colmat::linalg::matmul::triangular::{
        BlockStructure::{Rectangular, TriangularUpper},
        matmul,
    };
    matmul(
        out.as_mut(),
        TriangularUpper,
        colmat::Accum::Replace,
        lhs,
        Rectangular,
        rhs,
        Rectangular,
        T::one_impl(),
        par,
    );
    for j in 0..out.ncols() {
        if !T::IS_REAL {
            out[(j, j)] = T::from_real_impl(&T::real_part_impl(&out[(j, j)]));
        }
        for i in 0..j {
            out[(j, i)] = T::conj_impl(&out[(i, j)]);
        }
    }
}

/// For `G = R R^H`, `||R||_F^2 * ||R^-1||_F^2 = tr(G) * tr(G^-1) >= kappa_2(G)`.
/// This rotation-invariant check detects ill-conditioning even when all diagonals
/// of `G` are O(1), switching to factored `R (R^H X R) R^H` before `G X G` loses digits.
pub(crate) fn nt_scaling_ill_conditioned(side: usize, r_frob_sq: f64, r_inv_frob_sq: f64) -> bool {
    if side <= 1 {
        return false;
    }
    let n = side as f64;
    let prod = r_frob_sq * r_inv_frob_sq;
    !prod.is_finite() || prod >= 1e3 * n * n
}

pub(crate) fn nt_congruence<T: colmat::traits::ComplexField>(
    g: colmat::MatRef<'_, T>,
    factor: Option<colmat::MatRef<'_, T>>,
    mut x: colmat::MatMut<'_, T>,
    mut scratch: colmat::MatMut<'_, T>,
    out: colmat::MatMut<'_, T>,
    mut par: colmat::Par<'_>,
) {
    use colmat::Accum::Replace;
    use colmat::linalg::matmul::matmul;
    if let Some(r) = factor {
        matmul(
            scratch.as_mut(),
            Replace,
            r.adjoint(),
            x.as_ref(),
            T::one_impl(),
            par.reborrow(),
        );
        hermitian_product(x.as_mut(), scratch.as_ref(), r, par.reborrow());
        matmul(
            scratch.as_mut(),
            Replace,
            r,
            x.as_ref(),
            T::one_impl(),
            par.reborrow(),
        );
        hermitian_product(out, scratch.as_ref(), r.adjoint(), par);
    } else {
        matmul(
            scratch.as_mut(),
            Replace,
            g,
            x.as_ref(),
            T::one_impl(),
            par.reborrow(),
        );
        hermitian_product(out, scratch.as_ref(), g, par);
    }
}

/// Inner product of two slices of equal length.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

/// Infinity norm of a slice.
pub(crate) fn inf_norm(a: &[f64]) -> f64 {
    a.iter().fold(0.0_f64, |m, &x| m.max(x.abs()))
}

/// Overflow- and underflow-safe Euclidean norm using max scaling.
pub(crate) fn norm(a: &[f64]) -> f64 {
    let scale = inf_norm(a);
    if !scale.is_finite() || scale == 0.0 {
        return scale;
    }
    let inv = scale.recip();
    let sum_sq: f64 = a.iter().map(|&x| (x * inv).powi(2)).sum();
    scale * sum_sq.sqrt()
}

/// Compile-time Cholesky selection; solves and refinement continue to use colmat.
pub const fn cholesky_backend() -> &'static str {
    #[cfg(not(feature = "native-lapack"))]
    {
        "colmat-0.34.0"
    }
    #[cfg(all(feature = "native-lapack", target_os = "macos"))]
    {
        "accelerate-lp64-dpotrf"
    }
    #[cfg(all(feature = "native-lapack", target_os = "linux"))]
    {
        "openblas-lp64-dpotrf"
    }
    #[cfg(all(
        feature = "native-lapack",
        not(any(target_os = "macos", target_os = "linux"))
    ))]
    {
        "unsupported"
    }
}

pub fn check_finite(a: &Matrix) -> Result<()> {
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if !a[(i, j)].is_finite() {
                return Err(Error::new("matrix entries must be finite"));
            }
        }
    }
    Ok(())
}
pub fn check_symmetric(a: &Matrix) -> Result<()> {
    check_finite(a)?;
    if a.nrows() != a.ncols() || a.nrows() == 0 {
        return Err(Error::new("expected nonempty square matrix"));
    }
    // Relative symmetry check permits roundoff from congruences, not asymmetric input.
    for j in 0..a.ncols() {
        for i in 0..j {
            let scale = 1.0_f64.max(a[(i, j)].abs()).max(a[(j, i)].abs());
            if (a[(i, j)] - a[(j, i)]).abs() > 64.0 * f64::EPSILON * scale {
                return Err(Error::new("matrix must be symmetric"));
            }
        }
    }
    Ok(())
}
pub fn symmetrize(a: &Matrix) -> Result<Matrix> {
    check_finite(a)?;
    if a.nrows() != a.ncols() {
        return Err(Error::new("symmetrize requires square matrix"));
    }
    let out = Matrix::from_fn(a.nrows(), a.ncols(), |i, j| {
        0.5 * a[(i, j)] + 0.5 * a[(j, i)]
    });
    check_finite(&out)?;
    Ok(out)
}
pub fn transpose(a: &Matrix) -> Matrix {
    Matrix::from_fn(a.ncols(), a.nrows(), |i, j| a[(j, i)])
}
pub fn matmul(a: &Matrix, b: &Matrix) -> Result<Matrix> {
    check_finite(a)?;
    check_finite(b)?;
    if a.ncols() != b.nrows() {
        return Err(Error::new("matrix product dimension mismatch"));
    }
    let out = a * b;
    check_finite(&out)?;
    Ok(out)
}
pub fn svec(a: &Matrix) -> Result<Vec<f64>> {
    check_symmetric(a)?;
    let mut out = Vec::new();
    for j in 0..a.ncols() {
        for i in 0..=j {
            out.push(
                a[(i, j)]
                    * if i == j {
                        1.0
                    } else {
                        std::f64::consts::SQRT_2
                    },
            );
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(Error::new("svec overflow"));
    }
    Ok(out)
}
pub fn smat(x: &[f64], n: usize) -> Result<Matrix> {
    if n == 0 || crate::psd_width(n)? != x.len() {
        return Err(Error::new("smat dimension mismatch"));
    }
    crate::finite(x, "svec")?;
    let mut out = Matrix::zeros(n, n);
    let mut k = 0;
    for j in 0..n {
        for i in 0..=j {
            let v = x[k]
                / if i == j {
                    1.0
                } else {
                    std::f64::consts::SQRT_2
                };
            out[(i, j)] = v;
            out[(j, i)] = v;
            k += 1;
        }
    }
    Ok(out)
}
pub fn pack_blocks(blocks: &[Matrix]) -> Result<Vec<f64>> {
    let mut out = Vec::new();
    for a in blocks {
        out.extend(svec(a)?);
    }
    Ok(out)
}
pub fn unpack_blocks(x: &[f64], sides: &[usize]) -> Result<Vec<Matrix>> {
    crate::finite(x, "block coordinates")?;
    let mut cursor = 0usize;
    let mut out = Vec::new();
    for &n in sides {
        let end = cursor
            .checked_add(crate::psd_width(n)?)
            .ok_or_else(|| Error::new("block size overflow"))?;
        if end > x.len() {
            return Err(Error::new("block vector too short"));
        }
        out.push(smat(&x[cursor..end], n)?);
        cursor = end;
    }
    if cursor != x.len() {
        return Err(Error::new("block vector too long"));
    }
    Ok(out)
}
pub struct SpdFactor {
    l: Matrix,
    threads: usize,
}
impl SpdFactor {
    /// Read-only Cholesky lower factor.
    pub fn lower(&self) -> &Matrix {
        &self.l
    }
    pub fn new(a: &Matrix) -> Result<Self> {
        check_symmetric(a)?;
        Self::from_checked_symmetric(a)
    }
    /// Validate and factor a symmetric matrix in its original allocation.
    pub fn new_owned(a: Matrix) -> Result<Self> {
        check_symmetric(&a)?;
        Self::from_checked_symmetric_owned(a)
    }
    /// Consume the lower triangle as a symmetric matrix. All lower entries are
    /// checked for finiteness; the upper triangle is ignored, including NaNs.
    /// Use `new_owned` when both input triangles must agree.
    pub fn from_lower_triangle_owned(a: Matrix) -> Result<Self> {
        if a.nrows() == 0 || a.nrows() != a.ncols() {
            return Err(Error::new("expected nonempty square matrix"));
        }
        for j in 0..a.ncols() {
            if a.col_as_slice(j)[j..].iter().any(|x| !x.is_finite()) {
                return Err(Error::new("lower triangle entries must be finite"));
            }
        }
        Self::from_checked_symmetric_owned(a)
    }
    /// Factor a copy of an internally validated symmetric matrix.
    pub(crate) fn from_checked_symmetric(a: &Matrix) -> Result<Self> {
        Self::from_checked_symmetric_owned(a.clone())
    }

    pub(crate) fn from_checked_symmetric_owned(a: Matrix) -> Result<Self> {
        let mut factor = Self::from_checked_lower_owned_with_threads(a, 1)?;
        for j in 0..factor.l.ncols() {
            let (upper, lower) = factor.l.col_as_slice_mut(j).split_at_mut(j);
            upper.fill(0.0);
            crate::finite(lower, "Cholesky factor")?;
        }
        Ok(factor)
    }

    /// The assembler has checked the lower triangle. Neither the factor nor
    /// the downstream triangular solves need the strict upper triangle.
    pub(crate) fn from_checked_lower_owned_with_threads(a: Matrix, threads: usize) -> Result<Self> {
        let mut a = a;
        if !Self::try_factor_lower(&mut a, threads)? {
            return Err(Error::new("matrix is not positive definite"));
        }
        Self::from_lower_diag_checked(a, threads)
    }

    /// Reuse the same allocation on retry. A failed pivot destroys the lower
    /// triangle, so reassemble before shifting. Only the preconditioner sees
    /// the shift; refinement still evaluates the original KKT operator.
    pub(crate) fn factor_schur(
        buffer: &mut Option<Matrix>,
        n: usize,
        threads: usize,
        mut assemble: impl FnMut(&mut Matrix) -> Result<()>,
    ) -> Result<Self> {
        assemble(buffer.get_or_insert_with(|| Matrix::zeros(n, n)))?;
        let mut a = buffer.take().expect("assembled Schur matrix");
        for relative_shift in [0.0, 1e-13, 1e-12] {
            if relative_shift != 0.0 {
                assemble(&mut a)?;
                let mut largest = 0.0_f64;
                for j in 0..a.nrows() {
                    let d = a[(j, j)];
                    if !d.is_finite() || d <= 0.0 {
                        return Err(Error::new(
                            "Schur regularization requires positive finite diagonals",
                        ));
                    }
                    largest = largest.max(d);
                }
                for j in 0..a.nrows() {
                    a[(j, j)] += relative_shift * largest;
                }
            }
            if Self::try_factor_lower(&mut a, threads)? {
                return Self::from_lower_diag_checked(a, threads);
            }
        }
        Err(Error::new(
            "Schur matrix is not positive definite after regularization",
        ))
    }

    fn try_factor_lower(a: &mut Matrix, threads: usize) -> Result<bool> {
        let n = a.nrows();
        if n == 0 || n != a.ncols() {
            return Err(Error::new("expected nonempty square matrix"));
        }
        #[cfg(feature = "native-lapack")]
        {
            let _ = threads;
            crate::native_lapack::try_factor_lower_in_place(a)
        }
        #[cfg(not(feature = "native-lapack"))]
        {
            use colmat::dyn_stack::{MemBuffer, MemStack};
            use colmat::linalg::cholesky::llt::factor::{
                cholesky_in_place, cholesky_in_place_scratch,
            };
            crate::parallel::with_par(threads.min(n.div_ceil(256)), n >= 512, |par| {
                let req = cholesky_in_place_scratch::<f64>(n, par.shape(), Default::default());
                let mut scratch = MemBuffer::try_new(req)
                    .map_err(|_| Error::new("cannot allocate dense Schur factor scratch"))?;
                Ok(cholesky_in_place(
                    a.as_mut(),
                    Default::default(),
                    par,
                    MemStack::new(&mut scratch),
                    Default::default(),
                )
                .is_ok())
            })
        }
    }
    pub(crate) fn schur_qr_fits(rows: usize, cols: usize, limit: usize) -> bool {
        use colmat::linalg::qr::no_pivoting::factor::{
            qr_in_place_scratch, recommended_block_size,
        };
        use colmat::linalg::temp_mat_scratch;
        // First rule out overflow or a basis larger than the budget. The
        // allocation queries below use a padded column stride.
        if cols == 0
            || rows < cols
            || rows
                .checked_add(15)
                .and_then(|r| r.checked_mul(cols))
                .and_then(|v| v.checked_mul(8))
                .is_none_or(|v| v > limit)
        {
            return false;
        }
        let block = recommended_block_size::<f64>(rows, cols);
        let req = qr_in_place_scratch::<f64>(
            rows,
            cols,
            block,
            colmat::Par::Seq.shape(),
            Default::default(),
        );
        [
            temp_mat_scratch::<f64>(rows, cols),
            temp_mat_scratch::<f64>(cols, cols),
            temp_mat_scratch::<f64>(block, cols),
            req,
        ]
        .iter()
        .try_fold(0usize, |sum, r| sum.checked_add(r.size_bytes()))
        .is_some_and(|bytes| bytes <= limit)
    }

    /// Recover the allocation only when the old factor is no longer needed.
    pub(crate) fn into_matrix(self) -> Matrix {
        self.l
    }
    fn from_lower_diag_checked(l: Matrix, threads: usize) -> Result<Self> {
        for j in 0..l.ncols() {
            let diag = l.col_as_slice(j)[j];
            if diag <= 0.0 || !diag.is_finite() {
                return Err(Error::new(if !diag.is_finite() {
                    "nonfinite Cholesky factor"
                } else {
                    "nonpositive Cholesky pivot"
                }));
            }
        }
        Ok(Self { l, threads })
    }
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        if b.len() != self.l.nrows() {
            return Err(Error::new("SPD solve dimension mismatch"));
        }
        crate::finite(b, "solve RHS")?;
        let mut out = Matrix::from_fn(b.len(), 1, |i, _| b[i]);
        self.solve_in_place(&mut out)?;
        let x: Vec<_> = (0..b.len()).map(|i| out[(i, 0)]).collect();
        crate::finite(&x, "SPD solution")?;
        Ok(x)
    }
    pub fn solve_matrix(&self, b: &Matrix) -> Result<Matrix> {
        check_finite(b)?;
        if b.nrows() != self.l.nrows() {
            return Err(Error::new("SPD solve matrix dimension mismatch"));
        }
        let mut out = b.clone();
        self.solve_in_place(&mut out)?;
        check_finite(&out)?;
        Ok(out)
    }
    pub(crate) fn solve_matrix_in_place(&self, rhs: &mut Matrix) -> Result<()> {
        check_finite(rhs)?;
        if rhs.nrows() != self.l.nrows() {
            return Err(Error::new("SPD solve matrix dimension mismatch"));
        }
        self.solve_in_place(rhs)?;
        check_finite(rhs)
    }
    fn solve_in_place(&self, rhs: &mut Matrix) -> Result<()> {
        #[cfg(feature = "native-lapack")]
        {
            crate::native_lapack::solve_lower_in_place(&self.l, rhs)
        }
        #[cfg(not(feature = "native-lapack"))]
        {
            // A single RHS streams the factor. Only the largest systems in
            // the Schur benchmarks amortize splitting this work two ways.
            let width = if rhs.ncols() == 1 {
                self.threads.min(2)
            } else {
                self.threads
            };
            crate::parallel::with_par(
                width,
                (rhs.ncols() == 1 && rhs.nrows() >= 2560)
                    || (rhs.ncols() >= 4 && rhs.nrows() >= 128),
                |mut par| {
                    colmat::linalg::triangular_solve::solve_lower_triangular_in_place(
                        self.l.as_ref(),
                        rhs.as_mut(),
                        par.reborrow(),
                    );
                    colmat::linalg::triangular_solve::solve_upper_triangular_in_place(
                        self.l.as_ref().transpose(),
                        rhs.as_mut(),
                        par,
                    );
                },
            );
            Ok(())
        }
    }
    pub fn inverse_lower(&self) -> Result<Matrix> {
        let n = self.l.nrows();
        let mut out = Matrix::identity(n, n);
        crate::parallel::with_par(self.threads, n >= 128, |par| {
            colmat::linalg::triangular_solve::solve_lower_triangular_in_place(
                self.l.as_ref(),
                out.as_mut(),
                par,
            );
        });
        check_finite(&out)?;
        Ok(out)
    }
}
/// Packed QR of W F' for a Schur system whose normal equations lose pivots.
pub(crate) struct SchurQr {
    basis: Matrix,
    coeff: Matrix,
    scratch: colmat::dyn_stack::MemBuffer,
}
impl SchurQr {
    pub(crate) fn new(mut basis: Matrix, threads: usize) -> Result<Self> {
        use colmat::dyn_stack::{MemBuffer, MemStack};
        use colmat::linalg::qr::no_pivoting::factor::{
            qr_in_place, qr_in_place_scratch, recommended_block_size,
        };
        let (m, n) = basis.shape();
        let block = recommended_block_size::<f64>(m, n);
        let mut coeff = Matrix::zeros(block, n);
        crate::parallel::with_par(threads, n >= 512, |par| -> Result<()> {
            let req = qr_in_place_scratch::<f64>(m, n, block, par.shape(), Default::default());
            let mut mem = MemBuffer::try_new(req)
                .map_err(|_| Error::new("cannot allocate Schur QR workspace"))?;
            qr_in_place(
                basis.as_mut(),
                coeff.as_mut(),
                par,
                MemStack::new(&mut mem),
                Default::default(),
            );
            Ok(())
        })?;
        for j in 0..n {
            crate::finite(&basis.col_as_slice(j)[..=j], "Schur QR factor")?;
            if basis[(j, j)] == 0.0 {
                return Err(Error::new("singular Schur square root"));
            }
        }
        let scratch = MemBuffer::new(colmat::linalg::temp_mat_scratch::<f64>(block, 1));
        Ok(Self {
            basis,
            coeff,
            scratch,
        })
    }

    /// Solve R' w_head = -(t + F u), R y = w_head + (Q' W q)_head.
    /// Q [w_head; -(Q' W q)_tail] is W v without subtraction in H v.
    pub(crate) fn solve(&mut self, w: &mut [f64], y: &mut Matrix) {
        use colmat::linalg::householder::{
            apply_block_householder_sequence_on_the_left_in_place_with_conj as apply_q,
            apply_block_householder_sequence_transpose_on_the_left_in_place_with_conj as apply_qt,
        };
        use colmat::{Conj, MatMut, Par, dyn_stack::MemStack};
        let (m, n) = self.basis.shape();
        let qr = self.basis.as_ref();
        let r = qr.subrows(0, n);
        apply_qt(
            qr,
            self.coeff.as_ref(),
            Conj::No,
            MatMut::from_column_major_slice_mut(w, m, 1),
            Par::Seq,
            MemStack::new(&mut self.scratch),
        );
        colmat::linalg::triangular_solve::solve_lower_triangular_in_place(
            r.transpose(),
            y.as_mut(),
            Par::Seq,
        );
        for (wi, yi) in w[..n].iter_mut().zip(y.col_as_slice_mut(0)) {
            let head = *yi;
            *yi += *wi;
            *wi = head;
        }
        for v in &mut w[n..] {
            *v = -*v;
        }
        colmat::linalg::triangular_solve::solve_upper_triangular_in_place(r, y.as_mut(), Par::Seq);
        apply_q(
            qr,
            self.coeff.as_ref(),
            Conj::No,
            MatMut::from_column_major_slice_mut(w, m, 1),
            Par::Seq,
            MemStack::new(&mut self.scratch),
        );
    }
}

pub fn min_eigenvalue(a: &Matrix) -> Result<f64> {
    check_symmetric(a)?;
    let eigen = a
        .as_ref()
        .self_adjoint_eigenvalues(colmat::Side::Lower, colmat::Par::Seq)
        .map_err(|_| Error::new("symmetric eigenvalue computation failed"))?;
    crate::finite(&eigen, "eigenvalues")?;
    Ok(eigen[0])
}
/// Largest nonnegative alpha for X+alpha*dX PSD; +infinity if unbounded.
pub fn max_step(x: &Matrix, dx: &Matrix) -> Result<f64> {
    check_symmetric(dx)?;
    if dx.nrows() != x.nrows() {
        return Err(Error::new("PSD step dimension mismatch"));
    }
    let li = SpdFactor::new(x)?.inverse_lower()?;
    let scaled = symmetrize(&matmul(&matmul(&li, dx)?, &transpose(&li))?)?;
    let eig = min_eigenvalue(&scaled)?;
    Ok(if eig < 0.0 { -1.0 / eig } else { f64::INFINITY })
}

#[cfg(test)]
mod owned_factor_tests {
    use super::*;

    fn nontrivial_spd(n: usize) -> Matrix {
        let b = |i: usize, j: usize| ((3 * i + 5 * j + 1) % 11) as f64 / 7. - 0.6;
        Matrix::from_fn(n, n, |i, j| {
            (0..n).map(|k| b(i, k) * b(j, k)).sum::<f64>()
                + if i == j { 0.5 + i as f64 / 10. } else { 0. }
        })
    }

    #[test]
    fn parallel_cholesky_solves_from_the_lower_triangle() {
        let n = 600;
        // SPD diagonal plus a dense rank-one update. Poison the unused triangle.
        let u: Vec<_> = (0..n).map(|i| (1 + i % 17) as f64 / 64.0).collect();
        let sum: f64 = u.iter().sum();
        let rhs: Vec<_> = u.iter().map(|&v| 1.0 + v * sum).collect();
        for threads in [2, 4] {
            let a = Matrix::from_fn(n, n, |i, j| {
                if i < j {
                    f64::NAN
                } else {
                    f64::from(i == j) + u[i] * u[j]
                }
            });
            let factor = SpdFactor::from_checked_lower_owned_with_threads(a, threads).unwrap();
            for x in factor.solve(&rhs).unwrap() {
                assert!((x - 1.0).abs() < 2e-12, "threads={threads}, x={x}");
            }
        }
    }

    #[test]
    fn schur_shift_reassembles_only_after_a_failed_pivot() {
        for (off, expected_assemblies, succeeds) in [
            (0.5, 1, true),
            (1.0 + 1e-14, 2, true),
            (1.0 + 5e-13, 3, true),
            (1.01, 3, false),
        ] {
            let mut attempts = 0;
            let factor = SpdFactor::factor_schur(&mut None, 2, 1, |a| {
                attempts += 1;
                a[(0, 0)] = 1.0;
                a[(1, 0)] = off;
                a[(1, 1)] = 1.0;
                Ok(())
            });
            assert_eq!(factor.is_ok(), succeeds);
            assert_eq!(attempts, expected_assemblies);
        }
        assert!(SpdFactor::factor_schur(&mut None, 2, 1, |_| Ok(())).is_err());
    }

    #[test]
    fn internal_factor_reuses_poisoned_upper_storage_and_solves_from_lower() {
        let mut a = nontrivial_spd(17);
        let rhs: Vec<_> = (0..17).map(|i| (0..17).map(|j| a[(i, j)]).sum()).collect();
        for j in 0..17 {
            a.col_as_slice_mut(j)[..j].fill(f64::NAN);
        }
        let ptr = a.as_ptr();
        let factor = SpdFactor::from_checked_lower_owned_with_threads(a, 4).unwrap();
        assert_eq!(ptr, factor.lower().as_ptr());
        assert!(
            factor
                .solve(&rhs)
                .unwrap()
                .iter()
                .all(|x| (x - 1.0).abs() < 1e-12)
        );
        assert!(factor.lower()[(0, 16)].is_nan());
    }

    #[test]
    fn lower_triangle_factor_ignores_upper_and_validates_lower() {
        let original = nontrivial_spd(7);
        let mut lower = original.clone();
        for j in 0..7 {
            for i in 0..j {
                lower[(i, j)] = f64::NAN;
            }
        }
        let factor = SpdFactor::from_lower_triangle_owned(lower).unwrap();
        let x = factor.solve(&[1., -2., 3., -4., 5., -6., 7.]).unwrap();
        for i in 0..7 {
            let value: f64 = (0..7).map(|j| original[(i, j)] * x[j]).sum();
            let expected = (i as f64 + 1.) * if i % 2 == 0 { 1. } else { -1. };
            assert!((value - expected).abs() < 1e-11);
        }
        for value in [f64::NAN, f64::INFINITY] {
            let mut bad = original.clone();
            bad[(3, 0)] = value;
            assert!(SpdFactor::from_lower_triangle_owned(bad).is_err());
        }
        assert!(SpdFactor::from_lower_triangle_owned(Matrix::zeros(0, 0)).is_err());
        assert!(SpdFactor::from_lower_triangle_owned(Matrix::zeros(2, 3)).is_err());
        assert!(SpdFactor::from_lower_triangle_owned(-original).is_err());
    }

    #[test]
    fn public_owned_factor_checks_both_triangles_and_preserves_allocation() {
        let a = nontrivial_spd(7);
        let allocation = a.as_ptr();
        let rhs: Vec<_> = (0..7).map(|i| (i as f64 - 2.0) / 3.0).collect();
        let original = a.clone();
        let factor = SpdFactor::new_owned(a).unwrap();
        assert_eq!(factor.lower().as_ptr(), allocation);
        let x = factor.solve(&rhs).unwrap();
        for i in 0..7 {
            let value: f64 = (0..7).map(|j| original[(i, j)] * x[j]).sum();
            assert!((value - rhs[i]).abs() < 1e-12);
        }
        for value in [f64::NAN, f64::INFINITY, 5.0] {
            let mut bad = original.clone();
            bad[(0, 3)] = value;
            assert!(SpdFactor::new_owned(bad).is_err());
        }
        assert!(SpdFactor::new_owned(Matrix::zeros(0, 0)).is_err());
        assert!(SpdFactor::new_owned(Matrix::zeros(2, 3)).is_err());
        assert!(SpdFactor::new_owned(-original).is_err());
    }

    #[test]
    fn owned_and_borrowed_spd_factors_match_and_owned_storage_can_be_recycled() {
        for n in [1, 3, 7, 8, 9, 17] {
            let a = nontrivial_spd(n);
            let original = a.clone();
            let borrowed = SpdFactor::new(&a).unwrap();
            let input = a.clone();
            let allocation = input.as_ptr();
            let owned = SpdFactor::from_checked_symmetric_owned(input).unwrap();
            assert_eq!(
                owned.lower().as_ptr(),
                allocation,
                "owned factor must not clone"
            );
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(a[(i, j)], original[(i, j)], "borrowed input changed");
                    assert_eq!(owned.lower()[(i, j)], borrowed.lower()[(i, j)]);
                }
            }
            let expected = Matrix::from_fn(n, 3, |i, j| (i as f64 - 2. * j as f64 + 1.) / 9.);
            let rhs = Matrix::from_fn(n, 3, |i, j| {
                (0..n)
                    .map(|k| original[(i, k)] * expected[(k, j)])
                    .sum::<f64>()
            });
            let actual = owned.solve_matrix(&rhs).unwrap();
            let reference = borrowed.solve_matrix(&rhs).unwrap();
            for j in 0..3 {
                for i in 0..n {
                    assert_eq!(actual[(i, j)], reference[(i, j)]);
                    assert!((actual[(i, j)] - expected[(i, j)]).abs() < 2e-12);
                    let residual = (0..n)
                        .map(|k| original[(i, k)] * actual[(k, j)])
                        .sum::<f64>()
                        - rhs[(i, j)];
                    assert!(residual.abs() < 2e-12 * (1. + rhs[(i, j)].abs()));
                }
            }
            let mut recycled = owned.into_matrix();
            assert_eq!(recycled.as_ptr(), allocation);
            // Assembly overwrites both triangles before reusing the factor.
            for j in 0..n {
                for i in 0..n {
                    recycled[(i, j)] = original[(i, j)];
                }
            }
            let refreshed = SpdFactor::from_checked_symmetric_owned(recycled).unwrap();
            assert_eq!(refreshed.lower().as_ptr(), allocation);
            let again = refreshed.solve_matrix(&rhs).unwrap();
            for j in 0..3 {
                for i in 0..n {
                    assert_eq!(again[(i, j)], actual[(i, j)]);
                }
            }
        }
    }

    #[test]
    fn owned_factor_rejects_invalid_shapes_and_nonpositive_matrices() {
        assert!(SpdFactor::from_checked_symmetric_owned(Matrix::zeros(0, 0)).is_err());
        assert!(SpdFactor::from_checked_symmetric_owned(Matrix::zeros(2, 3)).is_err());
        assert!(SpdFactor::from_checked_symmetric_owned(Matrix::zeros(3, 3)).is_err());
        let indefinite = Matrix::from_fn(3, 3, |i, j| {
            if i == j {
                if i == 1 { -1. } else { 1. }
            } else {
                0.
            }
        });
        assert!(SpdFactor::from_checked_symmetric_owned(indefinite).is_err());
        // A failed consumed factor does not affect a later independent input.
        assert!(SpdFactor::from_checked_symmetric_owned(nontrivial_spd(3)).is_ok());
    }
}
