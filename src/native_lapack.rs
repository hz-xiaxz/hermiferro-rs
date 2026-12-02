//! Optional LP64 DPOTRF, DPOTRS, and CBLAS DTRSV FFI. No native-library source is incorporated.
//!
//! Apple declarations follow the installed macOS SDK's vecLib/lapack.h and vecLib/cblas_new.h
//! (`ACCELERATE_NEW_LAPACK`, LP64 `__LAPACK_int` = `int`).
//! Linux declarations follow OpenBLAS v0.3.30 lapack.h and cblas.h:
//! <https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.30/lapack-netlib/LAPACKE/include/lapack.h>
//! See docs/native-lapack.md for the ABI and platform contract.
use crate::linalg::Matrix;
use crate::{Error, Result};
use std::ffi::{c_char, c_int};

#[cfg(not(all(
    target_pointer_width = "64",
    any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))
)))]
compile_error!("native-lapack supports 64-bit macOS Accelerate and GNU/Linux LP64 OpenBLAS only");

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    // Apple SDK Accelerate NEWLAPACK LP64 signatures (__LAPACK_int is int, return type void).
    #[link_name = "dpotrf$NEWLAPACK"]
    fn dpotrf_new(
        uplo: *const c_char,
        n: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        info: *mut c_int,
    );
    #[link_name = "dpotrs$NEWLAPACK"]
    fn dpotrs_new(
        uplo: *const c_char,
        n: *const c_int,
        nrhs: *const c_int,
        a: *const f64,
        lda: *const c_int,
        b: *mut f64,
        ldb: *const c_int,
        info: *mut c_int,
    );
    #[link_name = "cblas_dtrsv$NEWLAPACK"]
    fn cblas_dtrsv_lp64(
        order: c_int,
        uplo: c_int,
        trans: c_int,
        diag: c_int,
        n: c_int,
        a: *const f64,
        lda: c_int,
        x: *mut f64,
        incx: c_int,
    );
}
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[link(name = "openblas")]
unsafe extern "C" {
    // OpenBLAS LAPACK header: LP64 int32_t plus trailing Fortran character length.
    fn dpotrf_(
        uplo: *const c_char,
        n: *const c_int,
        a: *mut f64,
        lda: *const c_int,
        info: *mut c_int,
        uplo_len: usize,
    );
    fn dpotrs_(
        uplo: *const c_char,
        n: *const c_int,
        nrhs: *const c_int,
        a: *const f64,
        lda: *const c_int,
        b: *mut f64,
        ldb: *const c_int,
        info: *mut c_int,
        uplo_len: usize,
    );
    #[link_name = "cblas_dtrsv"]
    fn cblas_dtrsv_lp64(
        order: c_int,
        uplo: c_int,
        trans: c_int,
        diag: c_int,
        n: c_int,
        a: *const f64,
        lda: c_int,
        x: *mut f64,
        incx: c_int,
    );
}

const CBLAS_COL_MAJOR: c_int = 102;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;
const CBLAS_LOWER: c_int = 122;
const CBLAS_NON_UNIT: c_int = 131;

fn checked_layout(n: usize) -> Result<(c_int, usize)> {
    if n == 0 {
        return Err(Error::new("LAPACK requires nonempty matrix"));
    }
    let dimension =
        c_int::try_from(n).map_err(|_| Error::new("matrix exceeds LAPACK LP64 i32 dimension"))?;
    let entries = n
        .checked_mul(n)
        .ok_or_else(|| Error::new("LAPACK matrix size overflow"))?;
    let bytes = entries
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| Error::new("LAPACK buffer byte size overflow"))?;
    if bytes > isize::MAX as usize {
        return Err(Error::new("LAPACK buffer exceeds addressable allocation"));
    }
    Ok((dimension, entries))
}
fn check_info(info: c_int) -> Result<()> {
    if info < 0 {
        Err(Error::new(format!(
            "LAPACK DPOTRF invalid argument {} (INFO={info})",
            info.unsigned_abs()
        )))
    } else if info > 0 {
        Err(Error::new(format!(
            "matrix is not positive definite: LAPACK DPOTRF leading minor {info}"
        )))
    } else {
        Ok(())
    }
}
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub(crate) fn check_openblas_lp64() -> Result<()> {
    if crate::ipm::cones::native_eigen::openblas_lp64() {
        Ok(())
    } else {
        Err(Error::new(
            "native-lapack requires LP64 OpenBLAS; USE64BITINT/ILP64 is unsupported",
        ))
    }
}

/// Factor only the lower triangle in place without touching the upper triangle.
/// Only for internal triangular solves that strictly read the lower triangle.
pub(crate) fn try_factor_lower_in_place(factor: &mut Matrix) -> Result<bool> {
    let n = factor.nrows();
    if n != factor.ncols() {
        return Err(Error::new("LAPACK requires square matrix"));
    }
    let (dimension, _) = checked_layout(n)?;
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    check_openblas_lp64()?;
    // An owned faer matrix is column-major with unit row stride. LAPACK accepts
    // its padded leading dimension, so the factor stays in this allocation.
    let leading = c_int::try_from(factor.col_stride())
        .map_err(|_| Error::new("matrix stride exceeds LAPACK LP64 i32 range"))?;
    if leading < dimension {
        return Err(Error::new("invalid LAPACK matrix leading dimension"));
    }
    let span = (n - 1)
        .checked_mul(leading as usize)
        .and_then(|v| v.checked_add(n))
        .and_then(|v| v.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| Error::new("LAPACK strided buffer byte size overflow"))?;
    if span > isize::MAX as usize {
        return Err(Error::new(
            "LAPACK strided buffer exceeds addressable allocation",
        ));
    }
    let uplo = b'L' as c_char;
    let mut info: c_int = 0;
    // SAFETY: checked n>0, i32 n/lda and addressable span. Owned faer storage has
    // unit row stride and lda>=n. Each column's n logical doubles is initialized;
    // LAPACK accesses these elements, not the padding. The owned factor is
    // exclusively borrowed and stays allocated for the entire synchronous call.
    // Integer pointers are valid for the entire synchronous call. The selected
    // platform ABI is documented above; Linux additionally rejects ILP64 first.
    #[cfg(target_os = "macos")]
    unsafe {
        dpotrf_new(&uplo, &dimension, factor.as_ptr_mut(), &leading, &mut info);
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        dpotrf_(
            &uplo,
            &dimension,
            factor.as_ptr_mut(),
            &leading,
            &mut info,
            1,
        );
    }
    if info > 0 {
        return Ok(false);
    }
    check_info(info)?;
    Ok(true)
}

/// Solve `L L^T X = B` in place using the lower Cholesky factor `L` via native LAPACK `dpotrs`.
pub(crate) fn solve_lower_in_place(factor: &Matrix, rhs: &mut Matrix) -> Result<()> {
    let n = factor.nrows();
    let nrhs = rhs.ncols();
    if n == 0 || n != factor.ncols() || rhs.nrows() != n {
        return Err(Error::new("LAPACK DPOTRS dimension mismatch"));
    }
    if nrhs == 0 {
        return Ok(());
    }
    let (dimension, _) = checked_layout(n)?;
    let rhs_cols = c_int::try_from(nrhs)
        .map_err(|_| Error::new("RHS column count exceeds LAPACK LP64 i32 range"))?;
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    check_openblas_lp64()?;
    let lda = c_int::try_from(factor.col_stride())
        .map_err(|_| Error::new("factor stride exceeds LAPACK LP64 i32 range"))?;
    let ldb = c_int::try_from(rhs.col_stride())
        .map_err(|_| Error::new("RHS stride exceeds LAPACK LP64 i32 range"))?;
    if lda < dimension || ldb < dimension {
        return Err(Error::new("invalid LAPACK DPOTRS leading dimension"));
    }
    let factor_span = (n - 1)
        .checked_mul(lda as usize)
        .and_then(|v| v.checked_add(n))
        .and_then(|v| v.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| Error::new("LAPACK factor span overflow"))?;
    let rhs_span = (nrhs - 1)
        .checked_mul(ldb as usize)
        .and_then(|v| v.checked_add(n))
        .and_then(|v| v.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| Error::new("LAPACK RHS span overflow"))?;
    if factor_span > isize::MAX as usize || rhs_span > isize::MAX as usize {
        return Err(Error::new("LAPACK buffer exceeds addressable allocation"));
    }
    if nrhs == 1 {
        let x = rhs.col_as_slice_mut(0).as_mut_ptr();
        unsafe {
            cblas_dtrsv_lp64(
                CBLAS_COL_MAJOR,
                CBLAS_LOWER,
                CBLAS_NO_TRANS,
                CBLAS_NON_UNIT,
                dimension,
                factor.as_ptr(),
                lda,
                x,
                1,
            );
            cblas_dtrsv_lp64(
                CBLAS_COL_MAJOR,
                CBLAS_LOWER,
                CBLAS_TRANS,
                CBLAS_NON_UNIT,
                dimension,
                factor.as_ptr(),
                lda,
                x,
                1,
            );
        }
        return Ok(());
    }
    let uplo = b'L' as c_char;
    let mut info: c_int = 0;
    #[cfg(target_os = "macos")]
    unsafe {
        dpotrs_new(
            &uplo,
            &dimension,
            &rhs_cols,
            factor.as_ptr(),
            &lda,
            rhs.as_ptr_mut(),
            &ldb,
            &mut info,
        );
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        dpotrs_(
            &uplo,
            &dimension,
            &rhs_cols,
            factor.as_ptr(),
            &lda,
            rhs.as_ptr_mut(),
            &ldb,
            &mut info,
            1,
        );
    }
    if info != 0 {
        return Err(Error::new(format!("LAPACK DPOTRS failed with INFO={info}")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout_and_info_failures_are_checked_without_calling_ffi() {
        assert!(checked_layout(0).is_err());
        assert_eq!(checked_layout(3).unwrap(), (3, 9));
        assert!(checked_layout(i32::MAX as usize + 1).is_err());
        assert!(checked_layout(i32::MAX as usize).is_err());
        assert!(checked_layout(usize::MAX).is_err());
        assert!(
            check_info(-2)
                .unwrap_err()
                .to_string()
                .contains("invalid argument 2")
        );
        assert!(
            check_info(2)
                .unwrap_err()
                .to_string()
                .contains("leading minor 2")
        );
        check_info(0).unwrap();
    }

    #[test]
    fn padded_faer_storage_factors_without_mutating_input() {
        for n in [1, 3, 7, 8, 9, 17] {
            let a = Matrix::from_fn(n, n, |i, j| if i == j { n as f64 + 1.0 } else { 0.25 });
            let original = a.clone();
            let l = crate::linalg::SpdFactor::new(&a).unwrap().into_matrix();
            let recovered = &l * l.as_ref().transpose();
            for j in 0..n {
                for i in 0..n {
                    assert_eq!(a[(i, j)], original[(i, j)]);
                    if i < j {
                        assert_eq!(l[(i, j)], 0.0);
                    }
                    assert!((recovered[(i, j)] - a[(i, j)]).abs() < 1e-12);
                }
            }
            for nrhs in [1, 3] {
                let rhs = Matrix::from_fn(n, nrhs, |i, j| ((i + 1) as f64) * 0.3 - (j as f64));
                let mut sol = rhs.clone();
                solve_lower_in_place(&l, &mut sol).unwrap();
                let check = &original * &sol;
                for j in 0..nrhs {
                    for i in 0..n {
                        assert!((check[(i, j)] - rhs[(i, j)]).abs() < 1e-11);
                    }
                }
            }
        }
    }
}
