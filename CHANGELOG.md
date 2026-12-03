# Changelog

## Unreleased

- `schur.rs` is split into the `schur/` modules `block` (per-block storage and kernel choice), `rows` (per-row F1/F2/F3 and singleton kernels), `diag`, `small`, `gram`, `dense`, `sparse`, `deferred` and `par` (shared thread helpers). The serial dense GEMM and pair loops now use the same per-row kernels as the threaded and sparse paths. The assembled Schur matrices are bitwise unchanged (golden hashes recorded before the split, `schur_golden`). Removed A/B switches whose default path was measured faster and gives the same bits: `HF_OLD_TARGETS`, `HF_GATHER_BATCH`, `HF_DEFER_CACHE`, `HF_GRAM_FORM`, and the superseded kernels behind `HF_SPARSE_GRAM=0`, `HF_SPARSE_KERNEL=dense`, `HF_SMALL_KERNEL=k` and `HF_NO_SMALL`; also the local diagnostics `HF_PROF_BLOCKS` and `HF_GRAM_DEBUG`, and `HF_UNSPLIT=0` (the dense block-Schur endgame). `HF_SCHUR_LOG` phases no longer list `small` (always 0 since the small blocks moved to the Gram kernel).
- Accept Gram models whose equality rows share cone coordinates on the real and Hermitian block-Schur paths, instead of falling back to QDLDL. Overlapping rows are rank-checked by a shifted Gram Cholesky test, with the existing exact QR reduction as fallback. If the real block-Schur solve then breaks down, the generic QDLDL path is tried and the better candidate kept. The real path no longer applies its identity-scaling diagonal shortcut when rows overlap ([#4](https://github.com/GiggleLiu/hermiferro-rs/issues/4)).

- Real block-Schur assembly: runs of 1x1 (orthant) blocks are assembled as `A' D A` column by column (`DiagPart`), PSD blocks of side 2..15 by their svec kernel `F K F'` with sparse coefficient rows (`SmallPart`), both column-parallel. Sparse Schur storage chooses an SDPA-style F1/F2/F3 contraction kernel per equality row. `PsdBlockDiagonal::apply` has a 1x1 fast path.

- Sparse block-Schur storage with dense-column splitting: the 1x1 coordinates touching the most equality rows are split off as `M = M_s + U U'`; `M_s` is assembled column-parallel into CSC, Jacobi-scaled and factored by colmat's supernodal LLT under AMD, and `U` (plus pivots pinned on breakdown) is added back by a Woodbury correction. A per-refresh cost model (assembly, factor, low-rank setup, solves) chooses dense or sparse storage and the number of split columns. Overrides: `HF_SCHUR=auto|dense|sparse`, `HF_DENSE_COLS`, `HF_PIN_EPS`; `HF_SCHUR_LOG=1` prints the choice and per-refresh timings.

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
