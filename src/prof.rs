//! Local-only HF_PROF timers (not for upstream).
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub const NAMES: [&str; 17] = [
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
const NN: usize = 17;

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
    if i >= N_SCHUR {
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
            "HF_PROF mark {label} t={:.3}",
            T0.get_or_init(Instant::now).elapsed().as_secs_f64()
        );
    }
}

pub struct Guard(pub usize, pub Instant);
impl Drop for Guard {
    fn drop(&mut self) {
        add(self.0, self.1);
    }
}
