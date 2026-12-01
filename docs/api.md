# Library API and command status

See [the runnable example](../examples/solve_trace.rs):

```rust
use hermiferro::CanonicalProblem;
use hermiferro::general::{GeneralSettings, solve};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = std::fs::read_to_string("examples/fixtures/trace-2x2.json")?;
    let problem = CanonicalProblem::from_json(&input)?;
    let solution = solve(&problem, &GeneralSettings::default())?;
    if solution.status != "solved" {
        return Err(format!("solver returned {}", solution.status).into());
    }
    Ok(())
}
```

`CanonicalProblem::read(path)` reads the same JSON from disk. `validate()` checks canonical dimensions and data. `to_block_psd()` performs exact real Gram conversion for `inspect` and `export`. Its `BlockPsdEquality::recover_x` maps svec primal coordinates back to raw upper-entry variables.

`GeneralSettings` fields and defaults:

| Field | Default | Meaning |
|---|---:|---|
| `tolerance` | `1e-9` | Original-data residual acceptance threshold, strictly between 0 and 1 |
| `max_iterations` | `200` | Positive interior-point iteration limit |
| `seconds` | `30.0` | Positive finite elapsed-time limit, checked between iterations |
| `chordal_decomposition` | `false` | Reserved; setting `true` is rejected (decompose term sparsity upstream) |
| `block_schur` | `true` | Use unified block-Schur KKT for eligible Gram models (falls back to QDLDL automatically) |
| `num_threads` | `1` | Positive CPU thread budget for Schur, equality QR, and PSD kernels |
| `block_schur_bytes` | `None` | Optional byte cap on dense Schur storage (defaults to 512 MiB) |
| `verbose` | `false` | Print per-iteration IPM progress table to stderr |

The CLI uses exit 0 for normal JSON output, including limit and certificate results; callers must inspect `status` and `solution_kind`. Help and version also exit 0. Errors print `hermiferro: ...` to stderr and exit 1. `inspect` validates all supplied files before writing any stdout; `export` requires exactly one file. Solver options require explicit values.

The portable build uses scoped colmat thread teams for large matrix operations and distributes independent PSD blocks across CPU workers. Small operations run serially. Low-level callers can pass a positive budget to `IpmSolver::new_with_threads`. The existing `IpmSolver::new` uses one thread. Native callers should set their library's thread environment before process startup. Time and Schur limits are not hard process bounds. Callers needing strict resource enforcement should supervise the process externally.

Feature `ffi` adds a versioned [JSON and Binary C ABI](ffi.md). The `NCTSSoS.Hermiferro` Julia/MathOptInterface submodule in [NCTSSoS.jl](https://github.com/QuantumSOS/NCTSSoS.jl) calls that ABI directly in process.

## General engine (`ipm`)

All builds include `general::solve(&problem, &GeneralSettings::default())`, backed by hermiferro's native pure-Rust HSD-IPM (`src/ipm/`). It is the default engine for the CLI, C ABI, and Julia package and accepts arbitrary affine maps into the canonical zero, nonnegative, second-order (`soc_blocks`), real PSD, and native Hermitian PSD (`hermitian_blocks`) cones.

`engine::SolveOptions` shares the CLI and ABI dispatch. Setting `chordal_decomposition = true` is rejected; decompose term sparsity upstream.

`GeneralSolution` reports `engine` (`"hermiferro-ipm"`), `upstream_status`, validated `status`, `solution_kind`, original-coordinate vectors `x`, `s`, `z`, `kkt_backend`, `blas_backend`, and optional `schur_backend`. `seconds` includes setup and original-data checks; `optimizer_seconds` is the inner HSD-IPM timer.

The general adapter removes only exactly identical or sign-reversed equality rows with matching right-hand sides, and redundant `0=0` rows. It does not use approximate rank thresholds or change cone constraints. Dual multipliers return to the retained original rows with zeros on removed rows; all checks use the full original model. `equality_rows_removed` records the reduction.

`tolerance` is the original-data acceptance target. The native IPM uses an internal stopping target of `0.1 * tolerance` because its scaled stopping tests differ from the original-data residuals. `requested_tolerance` and `optimizer_tolerance` record both. On block-Schur solves, `candidate_check_tol` probes original-data acceptance once iterates enter `tolerance` and stops as soon as all six checks pass. If a Hermitian block-Schur run does not satisfy the acceptance gate, the adapter retries with generic QDLDL within the remaining time and iteration budgets and keeps whichever candidate has strictly smaller maximum original-data residual whenever neither reaches `"solved"` or a valid certificate. When a generic QDLDL solve with real PSD blocks stops near a solution or fails original-data validation, the adapter can retry once using affine slack recovery.

For `solution_kind="point"`, `internal_errors` includes canonical objectives with their offset. Only a full solved result passing original-data affine, cone, and gap checks is reported as `solved`. Complementarity is reported in `internal_errors` but not gated: s·z = (pobj − dobj) + r_p·z − r_d·x, so with large variable norms it measures the affine residuals times that norm (the MOSEK and Clarabel stopping rules do not use it either). Reduced accuracy is never promoted. An iteration or time limit retains a candidate when available, without claiming feasibility. A candidate that fails the original-data gate returns `validation_failed`, mapped to a numerical error in Julia, with diagnostics.

For `primal_infeasibility_certificate`, only `z` is available, normalized to `b'z = -1`, with `A'z = 0` and dual-cone checks. For `dual_infeasibility_certificate`, `x` and `s` describe a recession direction normalized to `c'x = -1`, with `Ax + s = 0` and primal-cone checks. Objective fields are null for certificates. `certificate_residuals` records the checks. Failed checks expose no valid certificate. `solution_kind="none"` has no usable result.

Caller-side conic and polynomial verification remains required for benchmarking. This integration does not promise classification of every degenerate or weakly infeasible SDP.

## Block Schur path

`GeneralSettings.block_schur` defaults to `true`. Eligibility requires a linear Gram model with `A = [E; -D]`, positive diagonal `D`, zero cone offsets, PSD, nonnegative, or SOC cones, and nonempty equality supports. Equality rows may share cone coordinates (as moment-form Gram models do). When they do, each connected group of rows must have full row rank, shown by a shifted Cholesky test on the Gram matrix `E E'` (unscaled, so it never accepts rows that the QR conditioning check would reject) or, failing that, after exact removal of verified dependent rows by column-pivoted QR; otherwise the model uses the generic solver. Because overlapping rows pass only a numerical rank test, a real block-Schur solve on them that ends in `numerical_error`, `insufficient_progress` or `unsolved` is retried with the generic solver when its packed PSD Hessian fits the 512 MiB guard, and the candidate with smaller original residuals is kept. Time spent on this rank check counts against `seconds` for every later attempt. Equality-free models are supported. Unsupported forms automatically use the native compensated sparse QDLDL solver (`colmat::sparse::linalg::amd`) at setup.

`block_diagonal::PsdBlockDiagonal` owns symmetric matrices `G_b` and reusable work buffers. `apply` evaluates `svec(G_b X_b G_b)` for each block, using the upper-column `sqrt(2)` convention. `set_block_column_major` updates a block in place after dimension, finite-value, and symmetry checks. Constraint indices are prepared once. No dense Kronecker scaling matrix is formed.

The KKT solver forms `F H F'`, where `F = E D^-1`. On dense Schur storage it evaluates `W A_j W` for each general equality row by one triangular GEMM once a PSD block has order at least 16 and at least 32 rows, and contracts coefficient pairs otherwise. On sparse Schur storage it chooses per equality row among the F1/F2/F3 contraction formulas of Fujisawa, Kojima and Nakata (the triangular GEMM, dot products against `A_j W`, or direct coefficient pairs) by estimated cost. It factors the Schur matrix with unregularized Cholesky (switching automatically to `colmat::sparse` LLT when symbolic fill-in is smaller than the dense lower triangle). Singleton equality coordinates are recovered directly from the equality equation. Iterative refinement accumulates `H(v + dv) = H v + H dv` against the original sparse KKT operator, while the Hermitian block KKT path evaluates each nonscalar PSD congruence in factored form `R_b (R_b^H X_b R_b) R_b^H` via direct serial `colmat 0.34.0` matrix products to avoid squaring the NT condition number during refinement. For unregularized block-Schur solves, the `tau` denominator switches from `-q'x_2 - b'z_2` to the nonnegative sum-of-squares form `||W z_2||_2^2` whenever cancellation erodes precision near optimality. On each non-asymptotic iteration, the native IPM applies one Gondzio centrality corrector with a 1-step refinement cap.

Results report `kkt_backend="block-schur"` and reduced Schur triangle counts in the KKT nonzero fields. `schur_backend` identifies the selected dense or sparse factor and triangular solve provider. Direct QDLDL results omit this field. `blas_backend` identifies the backend used by the cone kernels. Native LAPACK threading follows the [process environment](native-lapack.md#threading-and-licensing).

| Build features | `schur_backend` (dense / sparse) |
|---|---|
| Default or `ffi` | `colmat-0.34.0` / `sparse-colmat-0.34.0-llt` |
| With `native-lapack` on macOS | `accelerate-lp64-dpotrf+dpotrs` / `sparse-colmat-0.34.0-llt` |
| With `native-lapack` on GNU/Linux | `openblas-lp64-dpotrf+dpotrs` / `sparse-colmat-0.34.0-llt` |

Build with `--features native-lapack` for native LAPACK Schur factorization and Hermitian cone eigensolves. Hermitian models report `blas_backend="colmat-0.34.0+accelerate-lp64-zheevd"` on macOS and `blas_backend="colmat-0.34.0+openblas-lp64-zheevd"` on GNU/Linux. Models without Hermitian blocks report `blas_backend="colmat-0.34.0"` in this build. A default 512 MiB cap covers the dense Schur matrix allocation (configurable via `block_schur_bytes`).
