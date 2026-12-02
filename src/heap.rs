//! Returning freed heap memory to the OS.
//!
//! glibc keeps freed small chunks in its arenas (one per thread that
//! allocated), so memory released after setup (per-block entry lists, pattern
//! buffers) and per-refresh scratch stays resident. `malloc_trim(0)` walks all
//! arenas and gives their free pages back.

/// `HF_TRIM`: 0 = never, 1 = after setup (default), 2 = also after every
/// Schur refresh.
pub(crate) fn trim_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("HF_TRIM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    })
}

/// Gives free heap pages back to the OS (glibc only; a no-op elsewhere and
/// with the mimalloc allocator).
pub(crate) fn trim() {
    #[cfg(all(target_os = "linux", target_env = "gnu", not(feature = "mimalloc")))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        // SAFETY: glibc's malloc_trim takes no pointers and is thread-safe.
        unsafe {
            malloc_trim(0);
        }
    }
}
