//! Thread budgets for disjoint block work and scoped colmat kernels.
use colmat::Par;
use std::sync::{Mutex, OnceLock, TryLockError};

pub(crate) fn worker_count(requested: usize) -> usize {
    static AVAILABLE: OnceLock<usize> = OnceLock::new();
    if requested <= 1 {
        return 1;
    }
    requested
        .min(*AVAILABLE.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from)))
}

/// Reserve a team only for a colmat compute phase. Concurrent solves can
/// continue sequentially while another solve holds the process's team.
#[inline]
pub(crate) fn with_par<R>(threads: usize, large: bool, f: impl FnOnce(Par<'_>) -> R) -> R {
    static TEAM: Mutex<()> = Mutex::new(());
    if threads <= 1 || !large {
        return f(Par::Seq);
    }
    let guard = match TEAM.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    };
    if let Some(_guard) = guard {
        colmat::team::with_team(threads, f)
    } else {
        f(Par::Seq)
    }
}

/// A small dense block has little work per worker, especially in SVD and
/// eigensolves. Reserve wider teams deterministically as block side grows.
#[inline]
pub(crate) fn with_psd_par<R>(threads: usize, side: usize, f: impl FnOnce(Par<'_>) -> R) -> R {
    if threads <= 1 || side < 128 {
        return f(Par::Seq);
    }
    let width = threads.min(side.div_ceil(96).max(2));
    with_par(width, true, f)
}

/// Partition adjacent blocks by cubic PSD work. Small products run inline.
pub(crate) fn block_groups(costs: impl Iterator<Item = usize>, threads: usize) -> Vec<usize> {
    let costs: Vec<_> = costs.collect();
    let nontrivial = costs.iter().filter(|&&c| c > 0).count();
    let total: usize = costs.iter().copied().fold(0, usize::saturating_add);
    if nontrivial < 2 || total < 4096 || threads <= 1 {
        return Vec::new();
    }
    // Small PSD products spend a substantial fraction of a phase starting
    // workers. Increase the number of groups as their cubic work grows.
    let workers = threads.min(nontrivial).min(total.div_ceil(8192).max(2));
    let target = total.div_ceil(workers);
    let mut groups = Vec::new();
    let mut work = 0usize;
    let mut start = 0;
    for (i, &cost) in costs.iter().enumerate() {
        work = work.saturating_add(cost);
        if work >= target && groups.len() + 1 < workers && i + 1 < costs.len() {
            groups.push(i + 1 - start);
            start = i + 1;
            work = 0;
        }
    }
    groups.push(costs.len() - start);
    if groups.len() == 1 {
        groups.clear();
    }
    groups
}

/// Lend disjoint contiguous panels of a column-major Schur matrix.
pub(crate) fn dense_columns(
    out: &mut crate::linalg::Matrix,
    workers: usize,
    f: impl Fn(usize, colmat::MatMut<'_, f64>) -> crate::Result<()> + Sync,
) -> crate::Result<()> {
    let width = out.ncols();
    let chunk = width.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut jobs = Vec::with_capacity(workers);
        let mut remaining = out.as_mut();
        for first in (0..width).step_by(chunk) {
            let (panel, rest) = remaining.split_at_col_mut(chunk.min(width - first));
            remaining = rest;
            let f = &f;
            jobs.push(scope.spawn(move || f(first, panel)));
        }
        for job in jobs {
            job.join().unwrap()?;
        }
        Ok(())
    })
}

/// Minimum slice length per worker for the memory-bound passes below.
const PAR_PASS_MIN: usize = 1 << 18;

fn pass_workers(len: usize, threads: usize) -> usize {
    worker_count(threads).min(len / PAR_PASS_MIN).max(1)
}

/// Whether every value is finite, checked by up to `threads` workers.
pub(crate) fn all_finite(values: &[f64], threads: usize) -> bool {
    let workers = pass_workers(values.len(), threads);
    if workers <= 1 {
        return values.iter().all(|v| v.is_finite());
    }
    let chunk = values.len().div_ceil(workers);
    std::thread::scope(|scope| {
        let handles: Vec<_> = values
            .chunks(chunk)
            .map(|c| scope.spawn(move || c.iter().all(|v| v.is_finite())))
            .collect();
        handles
            .into_iter()
            .all(|h| h.join().expect("finite-check worker panicked"))
    })
}

/// Runs `f(offset, chunk)` on disjoint chunks of `values` with up to
/// `threads` workers. Each element is touched by exactly one call, so the
/// result does not depend on the thread count.
pub(crate) fn for_chunks_mut(
    values: &mut [f64],
    threads: usize,
    f: impl Fn(usize, &mut [f64]) + Sync,
) {
    let workers = pass_workers(values.len(), threads);
    if workers <= 1 {
        f(0, values);
        return;
    }
    let chunk = values.len().div_ceil(workers);
    let f = &f;
    std::thread::scope(|scope| {
        for (i, c) in values.chunks_mut(chunk).enumerate() {
            scope.spawn(move || f(i * chunk, c));
        }
    });
}

#[cfg(test)]
mod pass_tests {
    use super::*;

    #[test]
    fn chunked_passes_match_serial_at_every_thread_count() {
        let n = 3 * PAR_PASS_MIN + 17;
        let base: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let serial: Vec<f64> = base
            .iter()
            .enumerate()
            .map(|(i, v)| v * (i as f64 + 0.5))
            .collect();
        for threads in [1, 2, 3, 5, 16] {
            let mut v = base.clone();
            for_chunks_mut(&mut v, threads, |off, c| {
                for (k, x) in c.iter_mut().enumerate() {
                    *x *= (off + k) as f64 + 0.5;
                }
            });
            assert_eq!(v, serial, "threads={threads}");
            assert!(all_finite(&v, threads));
            let mut bad = v.clone();
            bad[n - 1] = f64::NAN;
            assert!(!all_finite(&bad, threads));
            bad[n - 1] = 0.0;
            bad[PAR_PASS_MIN + 3] = f64::INFINITY;
            assert!(!all_finite(&bad, threads));
        }
    }
}
