//! Local-only HF_PROF timers (not for upstream).
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub const NAMES: [&str; 21] = [
    "assemble",
    "factor",
    "schur_solve",
    "kkt_solve",
    "kkt_update",
    "cone_scaling",
    "step_len",
    "residuals",
    "rhs",
    "iter_total",
    "apply_scaling",
    "f_mul",
    "asm_diag",
    "asm_small",
    "asm_psd",
    "n_schur_solves",
    "n_kkt_solves",
    "candidate_check",
    "gondzio_all",
    "info_update",
    "take_step",
];
pub const ASSEMBLE: usize = 0;
pub const FACTOR: usize = 1;
pub const SCHUR_SOLVE: usize = 2;
pub const KKT_SOLVE: usize = 3;
pub const KKT_UPDATE: usize = 4;
pub const CONE_SCALING: usize = 5;
pub const STEP_LEN: usize = 6;
pub const RESIDUALS: usize = 7;
pub const RHS: usize = 8;
pub const ITER: usize = 9;
pub const APPLY: usize = 10;
pub const FMUL: usize = 11;
pub const ASM_DIAG: usize = 12;
pub const ASM_SMALL: usize = 13;
pub const ASM_PSD: usize = 14;
pub const N_SCHUR: usize = 15;
pub const N_KKT: usize = 16;
pub const CHECK: usize = 17;
pub const GONDZIO: usize = 18;
pub const INFO: usize = 19;
pub const TAKE_STEP: usize = 20;
const NN: usize = 21;

static ACC: [AtomicU64; NN] = [const { AtomicU64::new(0) }; NN];
static TOT: [AtomicU64; NN] = [const { AtomicU64::new(0) }; NN];

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("HF_PROF").is_some())
}
pub fn add(i: usize, t0: Instant) {
    if on() {
        ACC[i].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}
pub fn count(i: usize) {
    if on() {
        ACC[i].fetch_add(1, Ordering::Relaxed);
    }
}
fn fmt(i: usize, v: u64) -> String {
    if i == N_SCHUR || i == N_KKT {
        format!("{}={}", NAMES[i], v)
    } else {
        format!("{}={:.4}", NAMES[i], v as f64 * 1e-9)
    }
}
/// Print and reset the per-iteration accumulators.
pub fn flush(iter: u32) {
    if !on() {
        return;
    }
    let mut s = format!("HF_PROF it={iter}");
    for i in 0..NN {
        let v = ACC[i].swap(0, Ordering::Relaxed);
        TOT[i].fetch_add(v, Ordering::Relaxed);
        s.push(' ');
        s.push_str(&fmt(i, v));
    }
    s.push_str(&heap_report());
    eprintln!("{s}");
}
pub fn summary() {
    if !on() {
        return;
    }
    let mut s = "HF_PROF total".to_string();
    for i in 0..NN {
        s.push(' ');
        s.push_str(&fmt(
            i,
            TOT[i].load(Ordering::Relaxed) + ACC[i].load(Ordering::Relaxed),
        ));
    }
    eprintln!("{s}");
}

static T0: OnceLock<Instant> = OnceLock::new();
pub fn start() {
    let _ = T0.get_or_init(Instant::now);
}
pub fn mark(label: &str) {
    if on() {
        eprintln!(
            "HF_PROF mark {label} t={:.3}{}",
            T0.get_or_init(Instant::now).elapsed().as_secs_f64(),
            heap_report()
        );
    }
}

/// Live heap bytes and the peak since the last report, kept by the `memtrack`
/// global allocator (diagnostics only; zero without the feature).
pub static HEAP_LIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub static HEAP_PEAK: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// ` heap=.. heap_peak=.. rss=..` in MiB with `memtrack`, else empty.
fn heap_report() -> String {
    if !cfg!(feature = "memtrack") {
        return String::new();
    }
    let live = HEAP_LIVE.load(Ordering::Relaxed);
    let peak = HEAP_PEAK.swap(live, Ordering::Relaxed).max(live);
    let rss = std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1)?.parse::<usize>().ok())
        .map_or(0, |pages| pages * 4096);
    const M: usize = 1 << 20;
    format!(" heap={} heap_peak={} rss={}", live / M, peak / M, rss / M)
}

/// Counting wrapper around the system allocator (`--features memtrack`).
#[cfg(feature = "memtrack")]
pub struct TrackingAlloc;

#[cfg(feature = "memtrack")]
impl TrackingAlloc {
    fn grow(n: usize) {
        let live = HEAP_LIVE.fetch_add(n, Ordering::Relaxed) + n;
        HEAP_PEAK.fetch_max(live, Ordering::Relaxed);
    }
}

#[cfg(feature = "memtrack")]
// SAFETY: forwards every call to `System` unchanged; only counts sizes.
unsafe impl std::alloc::GlobalAlloc for TrackingAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { std::alloc::System.alloc(layout) };
        if !p.is_null() {
            Self::grow(layout.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        let p = unsafe { std::alloc::System.alloc_zeroed(layout) };
        if !p.is_null() {
            Self::grow(layout.size());
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) };
        HEAP_LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, new: usize) -> *mut u8 {
        let p = unsafe { std::alloc::System.realloc(ptr, layout, new) };
        if !p.is_null() {
            if new >= layout.size() {
                Self::grow(new - layout.size());
            } else {
                HEAP_LIVE.fetch_sub(layout.size() - new, Ordering::Relaxed);
            }
        }
        p
    }
}

pub struct Guard(pub usize, pub Instant);
impl Drop for Guard {
    fn drop(&mut self) {
        add(self.0, self.1);
    }
}
