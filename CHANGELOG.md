# Changelog

## Unreleased

- Add opt-in `drop_tolerance` (`GeneralSettings`, `SolveOptions`, ABI settings, CLI `--drop-tolerance`). Equality coefficients with `|a_ij| < drop_tolerance * ||row i||_2` are left out of the IPM model, so cancellation residues (about 1e-15) no longer make a row touch a whole PSD block and densify the Schur pattern. Points and certificates are still checked against the unmodified `A`. The default `0` keeps every coefficient. `CanonicalProblem::drop_small_equality_coefficients` exposes the same filter.

## 0.1.2

- Fix premature `validation_failed` termination on `KktBackend::RealSchur` (reproduced on order-3 I3322) by enabling original-data candidate checking (`check_points = true`) on `RealSchur` just like `HermitianSchur` and retaining the lowest-error rejected candidate if an iteration or progress limit is reached.
- Enable `colmat` `threadteam` (`Par::Team`) multi-threading across dense Cholesky factorization (`n >= 512`), large sparse numeric Cholesky (`nnz_l >= 100_000`), equality rank QR, large single-block PSD cone operations (`side >= 128`), and `IpmSolver::new_with_threads`.
- Parallelize multi-block PSD cone updates/step lengths, real and Hermitian Schur assembly (including GEMM general contractions and sparse CSC column panels), and switch portable `SpdFactor` to in-place `colmat` `cholesky_in_place` (removing two full-matrix copies per IPM iteration).

## 0.1.1

- Add dense Bunch-Kaufman `LBL^T` fallback (`colmat::MatRef::lblt`) when sparse QDLDL triggers dynamic regularization on small ill-conditioned KKT matrices (`dim <= 512`), fixing cross-architecture convergence on degenerate real-PSD regressions.
- Evaluate `RealPsdCone::mul_hs` through factored congruence `R (R^T X R) R^T` for improved numerical accuracy near optimality.
- Remove the unused `experimental-projection` engine, static site generator, vendored transitive license files, and Typst PDF build pipeline to keep the crate and CI minimal.
- Rewrite `README.md` with key features, 10-case MOSEK 11.2.8 benchmark table, and quick start guide.

## 0.1.0

Initial public release of `hermiferro` on crates.io and GitHub Releases.

- Native pure-Rust homogeneous self-dual interior-point solver (`src/ipm/`) built on `colmat 0.34.0` supporting `Zero`, `Nonnegative`, `SecondOrderCone`, real symmetric PSD, and native complex Hermitian PSD cones.
- Matrix-free block-Schur KKT solver with factored Nesterov-Todd congruence `R (R^H X R) R^H`, Gondzio centrality correction, sparse/dense Cholesky selection, and checked original-coordinate solutions and Farkas certificates.
- Optional `ffi` feature (JSON ABI 1 + Binary ABI v2) and optional `native-lapack` feature (macOS Accelerate `NEWLAPACK` LP64 / Linux LP64 OpenBLAS).
