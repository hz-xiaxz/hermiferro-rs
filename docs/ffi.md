# Optional C ABI (version 1 + Binary ABI v2)

Build the shared library with `cargo build --release --locked -j1 --features ffi`.
Add `native-lapack` to the feature list for the documented system LAPACK backend. The library is `libhermiferro.dylib` on macOS, `libhermiferro.so` on Linux, and `hermiferro.dll` on Windows. The numerical native backend's target restrictions still apply. No additional dependencies are introduced by `ffi`.

```c
#include <stddef.h>
#include <stdint.h>
uint32_t hermiferro_abi_version(void);             /* returns 1 */
uint32_t hermiferro_supports_hermitian_psd(void);  /* returns 1 */
uint32_t hermiferro_supports_binary_abi(void);     /* returns 1 */
uint32_t hermiferro_supports_soc(void);            /* returns 1 */
char *hermiferro_solve_json(const unsigned char *problem, size_t problem_len,
                          const unsigned char *settings, size_t settings_len);
void hermiferro_string_free(char *result);
int32_t hermiferro_solve_binary(const HermiferroBinaryProblem *problem,
                              const unsigned char *settings, size_t settings_len,
                              HermiferroBinaryResult *out);
int32_t hermiferro_solve_binary_v2(const HermiferroBinaryProblemV2 *problem,
                                 const unsigned char *settings, size_t settings_len,
                                 HermiferroBinaryResult *out);
void hermiferro_binary_result_free(HermiferroBinaryResult *result);
```

JSON inputs are borrowed UTF-8 byte slices. They need no trailing NUL; lengths exclude any terminator. Every non-null pointer must designate a readable allocation of at least the stated length, stable throughout the synchronous call. The slices may overlap. Null with length zero represents an empty string; it does not mean `{}`. Null with nonzero length returns an error. Each input is limited to 256 MiB, checked before constructing a slice. Invalid pointers, concurrent modification, and double frees violate the caller contract.

Every JSON call returns an owned NUL-terminated UTF-8 JSON string. Copy or consume it, then call `hermiferro_string_free` exactly once using the same loaded library. For binary solves (`hermiferro_solve_binary` or `hermiferro_solve_binary_v2` with `soc_blocks`), consume `meta_json`, `x`, `s`, and `z`, then call `hermiferro_binary_result_free` once using the same loaded library. Do not modify returned allocations, use C `free`, or unload the library before freeing its outputs. Freeing null is a no-op. No Rust layouts or allocator are exposed.

Problem JSON follows [the canonical input format](input-format.md). The engines share the parser. A settings object accepts these optional fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `engine` | `"ipm"` | Explicit engine (`"ipm"`) |
| `tolerance` | `1e-9` | Original-data residual tolerance, strictly between 0 and 1 |
| `seconds` | `30` | Positive time limit, checked between iterations |
| `max_iterations` | `200` | Positive solver iteration limit |
| `chordal_decomposition` | `false` | Reserved; setting `true` is rejected by all engines |
| `block_schur` | `true` | Block Schur KKT for eligible `ipm` Gram models (falls back to QDLDL automatically) |
| `block_schur_bytes` | omitted | Optional Schur matrix byte cap for `ipm` with `block_schur: true` |
| `num_threads` | `1` | Positive CPU thread budget for Schur, equality QR, and PSD kernels |
| `verbose` | `false` | Print per-iteration IPM progress table to stderr (`ipm` only) |
| `drop_tolerance` | `0` | Leave equality coefficients below this fraction of their row's 2-norm out of the IPM model, in `[0, 1)`; checks use the unmodified data |

`{}` selects defaults. Unknown or duplicate fields, wrong types, malformed JSON, and invalid limits return errors. Native BLAS threading is controlled via process environment variables before loading the library. This interface does not supply process isolation, asynchronous cancellation, or an external RSS supervisor.

Parser, validation, numerical, and caught Rust panic errors return:

```json
{"status":"error","error":"diagnostic message"}
```

The default native HSD-IPM engine (`{"engine":"ipm"}`) is built into every `ffi` build. Its [general result contract](api.md#general-engine-ipm) distinguishes points, checked infeasibility certificates, and unavailable results. Inspect `solution_kind` before reading vectors or objective fields. Engine (`"hermiferro-ipm"`) and inner status are retained.

The boundary catches unwinding Rust panics; it cannot catch undefined behavior, process aborts, allocation failure aborts, or native-library faults. Diagnostics and internal solver success do not replace independent application checks.

Rust callers with the feature enabled may use `hermiferro::ffi::solve_json(problem: &str, settings: &str) -> String`, which returns the same JSON without raw-pointer ownership. The ABI version is separate from the package version. Check it before calling the solve entry point.

## Shared-library validation

The host smoke test loads the release shared library with Python's `ctypes`, resolves its public symbols, checks ABI version 1, Binary ABI v2, Hermitian PSD, and SOC capability probes, and solves the packaged analytic fixture on `ipm` (both `block_schur: true` and `block_schur: false`). It checks original-coordinate primal and dual residuals, both PSD cones, complementarity, and the known optimum.

```sh
make ffi-smoke FEATURES=ffi
make ffi-smoke FEATURES=ffi,native-lapack
```

For an already built library:

```sh
python3 tools/test_ffi_library.py --library target/release/libhermiferro.dylib --backend portable
```

Use `.so` on Linux and `.dll` on Windows. Native smoke tests require the documented platform library.
