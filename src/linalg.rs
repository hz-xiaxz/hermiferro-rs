//! Checked real symmetric matrix utilities. Upper-column svec uses sqrt(2).
use crate::{Error, Result};
pub type Matrix = colmat::Mat<f64>;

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
    /// Validate and consume a symmetric matrix. The native backend factors its
    /// allocation in place; the borrowed constructor preserves its input.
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
    /// Factor the lower triangle of an internally validated symmetric matrix.
    /// The Schur assembler checks finite contractions; its internal lower-only
    /// path leaves the ignored upper triangle unspecified. External callers
    /// use `new`, which validates the full matrix.
    pub(crate) fn from_checked_symmetric(a: &Matrix) -> Result<Self> {
        if a.nrows() == 0 || a.nrows() != a.ncols() {
            return Err(Error::new("expected nonempty square matrix"));
        }
        #[cfg(feature = "native-lapack")]
        let l = crate::native_lapack::factor_lower(a)?;
        #[cfg(not(feature = "native-lapack"))]
        let l = {
            let factor = a
                .as_ref()
                .llt(colmat::Side::Lower, colmat::Par::Seq)
                .map_err(|_| Error::new("matrix is not positive definite"))?;
            Matrix::from_fn(a.nrows(), a.ncols(), |i, j| {
                if i >= j { factor.L()[(i, j)] } else { 0.0 }
            })
        };
        Self::from_lower(l)
    }
    /// Consume an internally checked Schur lower triangle. The upper triangle
    /// is ignored. Native DPOTRF overwrites this allocation; the portable
    /// backend retains its existing factor path.
    pub(crate) fn from_checked_symmetric_owned(a: Matrix) -> Result<Self> {
        if a.nrows() == 0 || a.nrows() != a.ncols() {
            return Err(Error::new("expected nonempty square matrix"));
        }
        #[cfg(feature = "native-lapack")]
        {
            Self::from_lower(crate::native_lapack::factor_lower_owned(a)?)
        }
        #[cfg(not(feature = "native-lapack"))]
        {
            Self::from_checked_symmetric(&a)
        }
    }
    /// Consume an internally checked Schur lower triangle for internal KKT
    /// triangular solves, which never read the upper triangle.
    pub(crate) fn from_checked_lower_owned(a: Matrix) -> Result<Self> {
        if a.nrows() == 0 || a.nrows() != a.ncols() {
            return Err(Error::new("expected nonempty square matrix"));
        }
        #[cfg(feature = "native-lapack")]
        {
            Self::from_lower_diag_checked(crate::native_lapack::factor_lower_owned_unzeroed(a)?)
        }
        #[cfg(not(feature = "native-lapack"))]
        {
            Self::from_checked_symmetric(&a)
        }
    }
    /// Like `from_checked_lower_owned`, but the portable backend factors the
    /// allocation in place on a colmat thread team of `threads` participants.
    /// One thread keeps the serial path. Native LAPACK ignores `threads` and
    /// keeps its own threading.
    pub(crate) fn from_checked_lower_owned_par(a: Matrix, threads: usize) -> Result<Self> {
        #[cfg(feature = "native-lapack")]
        {
            let _ = threads;
            Self::from_checked_lower_owned(a)
        }
        #[cfg(not(feature = "native-lapack"))]
        {
            if threads <= 1 {
                return Self::from_checked_lower_owned(a);
            }
            let mut a = a;
            let n = a.nrows();
            if n == 0 || n != a.ncols() {
                return Err(Error::new("expected nonempty square matrix"));
            }
            let res = colmat::team::with_team(threads, |par| {
                let req = colmat::linalg::cholesky::llt::factor::cholesky_in_place_scratch::<f64>(
                    n,
                    par.shape(),
                    Default::default(),
                );
                let mut mem = colmat::dyn_stack::MemBuffer::new(req);
                colmat::linalg::cholesky::llt::factor::cholesky_in_place(
                    a.as_mut(),
                    Default::default(),
                    par,
                    colmat::dyn_stack::MemStack::new(&mut mem),
                    Default::default(),
                )
            });
            res.map_err(|_| Error::new("matrix is not positive definite"))?;
            // The triangular solves read only the lower triangle; zero the
            // upper one to match the serial path's factor.
            for j in 1..n {
                a.col_as_slice_mut(j)[..j].fill(0.0);
            }
            Self::from_lower(a)
        }
    }
    /// Recover the allocation only when the old factor is no longer needed.
    pub(crate) fn into_matrix(self) -> Matrix {
        self.l
    }
    #[cfg(feature = "native-lapack")]
    fn from_lower_diag_checked(l: Matrix) -> Result<Self> {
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
        Ok(Self { l })
    }
    fn from_lower(l: Matrix) -> Result<Self> {
        for j in 0..l.ncols() {
            let column = &l.col_as_slice(j)[j..];
            if column[0] <= 0.0 || !column[0].is_finite() {
                return Err(Error::new(if !column[0].is_finite() {
                    "nonfinite Cholesky factor"
                } else {
                    "nonpositive Cholesky pivot"
                }));
            }
            if column[1..].iter().any(|x| !x.is_finite()) {
                return Err(Error::new("nonfinite Cholesky factor"));
            }
        }
        Ok(Self { l })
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
            colmat::linalg::triangular_solve::solve_lower_triangular_in_place(
                self.l.as_ref(),
                rhs.as_mut(),
                colmat::Par::Seq,
            );
            colmat::linalg::triangular_solve::solve_upper_triangular_in_place(
                self.l.as_ref().transpose(),
                rhs.as_mut(),
                colmat::Par::Seq,
            );
            Ok(())
        }
    }
    pub fn inverse_lower(&self) -> Result<Matrix> {
        let n = self.l.nrows();
        let mut out = Matrix::identity(n, n);
        colmat::linalg::triangular_solve::solve_lower_triangular_in_place(
            self.l.as_ref(),
            out.as_mut(),
            colmat::Par::Seq,
        );
        check_finite(&out)?;
        Ok(out)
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
    fn public_owned_factor_checks_both_triangles_and_preserves_native_allocation() {
        let a = nontrivial_spd(7);
        #[cfg(feature = "native-lapack")]
        let allocation = a.as_ptr();
        let rhs: Vec<_> = (0..7).map(|i| (i as f64 - 2.0) / 3.0).collect();
        let original = a.clone();
        let factor = SpdFactor::new_owned(a).unwrap();
        #[cfg(feature = "native-lapack")]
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
            #[cfg(feature = "native-lapack")]
            let allocation = input.as_ptr();
            let owned = SpdFactor::from_checked_symmetric_owned(input).unwrap();
            #[cfg(feature = "native-lapack")]
            assert_eq!(
                owned.lower().as_ptr(),
                allocation,
                "native factor must not clone"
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
            #[cfg(feature = "native-lapack")]
            assert_eq!(recycled.as_ptr(), allocation);
            // Assembly overwrites both triangles before reusing the factor.
            for j in 0..n {
                for i in 0..n {
                    recycled[(i, j)] = original[(i, j)];
                }
            }
            let refreshed = SpdFactor::from_checked_symmetric_owned(recycled).unwrap();
            #[cfg(feature = "native-lapack")]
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

    #[test]
    fn team_lower_factor_matches_serial_factor_and_ignores_upper() {
        let n = 384;
        let original = nontrivial_spd(n);
        let mut lower = original.clone();
        for j in 0..n {
            for i in 0..j {
                lower[(i, j)] = f64::NAN;
            }
        }
        let serial = SpdFactor::from_checked_lower_owned(lower.clone()).unwrap();
        // One participant takes the serial path unchanged.
        let single = SpdFactor::from_checked_lower_owned_par(lower.clone(), 1).unwrap();
        for j in 0..n {
            for i in 0..n {
                assert_eq!(single.l[(i, j)].to_bits(), serial.l[(i, j)].to_bits());
            }
        }
        let rhs: Vec<_> = (0..n).map(|i| ((7 * i) % 13) as f64 / 5. - 1.).collect();
        let expected = serial.solve(&rhs).unwrap();
        for threads in [2, 4] {
            let team = SpdFactor::from_checked_lower_owned_par(lower.clone(), threads).unwrap();
            for j in 0..n {
                for i in 0..n {
                    let (a, b) = (team.l[(i, j)], serial.l[(i, j)]);
                    if i < j {
                        assert_eq!(a.to_bits(), 0f64.to_bits(), "upper ({i},{j}) not zeroed");
                    } else {
                        assert!(
                            (a - b).abs() <= 1e-12 * (1. + b.abs()),
                            "L({i},{j}) {a} vs {b}"
                        );
                    }
                }
            }
            let x = team.solve(&rhs).unwrap();
            for i in 0..n {
                assert!((x[i] - expected[i]).abs() <= 1e-10 * (1. + expected[i].abs()));
                let value: f64 = (0..n).map(|j| original[(i, j)] * x[j]).sum();
                assert!((value - rhs[i]).abs() < 1e-9 * (1. + rhs[i].abs()));
            }
        }
        let mut indefinite = original.clone();
        indefinite[(n / 2, n / 2)] = -1.;
        assert!(SpdFactor::from_checked_lower_owned_par(indefinite, 4).is_err());
        assert!(SpdFactor::from_checked_lower_owned_par(Matrix::zeros(0, 0), 4).is_err());
        assert!(SpdFactor::from_checked_lower_owned_par(Matrix::zeros(2, 3), 4).is_err());
    }
}
