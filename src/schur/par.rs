//! Thread helpers shared by the Schur assembly kernels: cost-balanced column
//! ranges, a scoped pool that hands out work items in order, and disjoint
//! mutable views of dense columns or CSC column ranges.
//!
//! None of them changes any arithmetic: a work item is always processed by
//! exactly one thread, whatever the number of threads.
use crate::linalg::Matrix;
use colmat::MatMut;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Boundaries `0 = b[0] < ... < b[last] = cost.len()` of at most `nchunk`
/// contiguous ranges of about equal summed `cost`.
pub(super) fn balanced_bounds(cost: &[f64], nchunk: usize) -> Vec<usize> {
    let len = cost.len();
    let total: f64 = cost.iter().sum();
    let mut bounds = vec![0usize];
    let mut acc = 0.0;
    for (j, &c) in cost.iter().enumerate() {
        acc += c;
        if bounds.len() < nchunk && acc * nchunk as f64 >= total * bounds.len() as f64 {
            bounds.push(j + 1);
        }
    }
    if bounds.last() != Some(&len) {
        bounds.push(len);
    }
    bounds
}

/// Runs `f(&mut state, item)` for every item on up to `workers` threads, the
/// items handed out in order, each thread with its own `init()` state.
/// Returns the states (one when it ran inline).
pub(super) fn run_pool<T: Send, S: Send>(
    workers: usize,
    items: Vec<T>,
    init: impl Fn() -> S + Sync,
    f: impl Fn(&mut S, T) + Sync,
) -> Vec<S> {
    if workers <= 1 || items.len() <= 1 {
        let mut state = init();
        for item in items {
            f(&mut state, item);
        }
        return vec![state];
    }
    let slots: Vec<Mutex<Option<T>>> = items.into_iter().map(|t| Mutex::new(Some(t))).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers.min(slots.len()))
            .map(|_| {
                scope.spawn(|| {
                    let mut state = init();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(slot) = slots.get(i) else { break };
                        let item = slot.lock().unwrap().take().unwrap();
                        f(&mut state, item);
                    }
                    state
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("Schur assembly worker panicked"))
            .collect()
    })
}

/// `run_pool` without per-thread state.
pub(super) fn for_each<T: Send>(workers: usize, items: Vec<T>, f: impl Fn(T) + Sync) {
    run_pool(workers, items, || (), |(), item| f(item));
}

/// Column `c` of a column-major view as a slice.
pub(super) fn col_slice<'a>(cols: MatMut<'a, f64>, c: usize) -> &'a mut [f64] {
    cols.col_mut(c)
        .try_as_col_major_mut()
        .expect("Schur matrix columns are contiguous")
        .as_slice_mut()
}

/// Consecutive column ranges `bounds[c]..bounds[c + 1]` of `out`, each with
/// its first column index.
pub(super) fn column_ranges<'a>(
    out: MatMut<'a, f64>,
    bounds: &[usize],
) -> Vec<(usize, MatMut<'a, f64>)> {
    let mut chunks = Vec::with_capacity(bounds.len().saturating_sub(1));
    let mut rest = out;
    for edge in bounds.windows(2) {
        let (left, right) = rest.split_at_col_mut(edge[1] - edge[0]);
        chunks.push((edge[0], left));
        rest = right;
    }
    chunks
}

/// The distinct, increasing columns `cols` of `out` as slices.
pub(super) fn columns<'a>(
    out: MatMut<'a, f64>,
    cols: impl IntoIterator<Item = usize>,
) -> Vec<&'a mut [f64]> {
    let mut slices = Vec::new();
    let mut rest = out;
    let mut offset = 0usize;
    for j in cols {
        let (_, right) = rest.split_at_col_mut(j - offset);
        let (col, tail) = right.split_at_col_mut(1);
        slices.push(col_slice(col, 0));
        rest = tail;
        offset = j + 1;
    }
    slices
}

/// The CSC values of the column ranges `bounds[c]..bounds[c + 1]`.
pub(super) fn value_ranges<'a>(
    values: &'a mut [f64],
    col_ptr: &[usize],
    bounds: &[usize],
) -> Vec<&'a mut [f64]> {
    let mut chunks = Vec::with_capacity(bounds.len().saturating_sub(1));
    let mut rest = values;
    for edge in bounds.windows(2) {
        let (left, right) =
            std::mem::take(&mut rest).split_at_mut(col_ptr[edge[1]] - col_ptr[edge[0]]);
        chunks.push(left);
        rest = right;
    }
    chunks
}

/// Runs `f(j, column j)` over all columns of `out` on up to `workers`
/// threads, in contiguous column ranges of about equal lower-triangle area.
/// Returns whether every call returned `true`.
pub(super) fn lower_columns(
    out: &mut Matrix,
    workers: usize,
    f: impl Fn(usize, &mut [f64]) -> bool + Sync,
) -> bool {
    let m = out.ncols();
    let area = m * (m + 1) / 2;
    let workers = workers.min(area / (1 << 18)).max(1);
    let run = |j0: usize, mut cols: MatMut<'_, f64>| {
        let mut ok = true;
        for c in 0..cols.ncols() {
            ok &= f(j0 + c, col_slice(cols.as_mut(), c));
        }
        ok
    };
    if workers <= 1 {
        return run(0, out.as_mut());
    }
    let mut bounds = vec![0usize];
    let (mut j1, mut done) = (0usize, 0usize);
    for w in 1..=workers {
        let target = area * w / workers;
        while j1 < m && (done < target || w == workers) {
            done += m - j1;
            j1 += 1;
        }
        bounds.push(j1);
    }
    let chunks = column_ranges(out.as_mut(), &bounds);
    std::thread::scope(|scope| {
        let handles: Vec<_> = chunks
            .into_iter()
            .map(|(j0, cols)| scope.spawn(move || run(j0, cols)))
            .collect();
        handles
            .into_iter()
            .all(|h| h.join().expect("Schur column worker panicked"))
    })
}
