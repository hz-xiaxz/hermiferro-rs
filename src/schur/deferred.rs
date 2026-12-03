//! The deferred entries of the column-parallel sparse assembly: contributions
//! of a general row `j` to singleton rows `i < j` of its block, which belong
//! to an earlier column chunk. Each column chunk lists them as
//! `(i, j, value)` (Schur column `i`, row `j`) in column order; they are
//! added afterwards, list by list, so every value receives its additions in
//! the same order on any number of threads.
use super::par;
use crate::{Error, Result};
use std::sync::Mutex;

/// Below this many deferred entries the adds stay serial.
const PAR_MIN: usize = 1 << 15;

/// Value positions of the deferred entries, recorded at the first assembly
/// with a plan and reused while the chunk bounds and list lengths match:
/// the entries come in the same order every refresh for the same chunks.
#[derive(Default)]
pub(super) struct DeferredCache(Mutex<Option<Positions>>);

struct Positions {
    bounds: Vec<usize>,
    lens: Vec<usize>,
    /// Per chunk list: value position of each entry.
    pos: Vec<Vec<u32>>,
    /// Per destination chunk, per source list: entry indices in list order.
    by_dest: Vec<Vec<Vec<u32>>>,
}

fn outside() -> Error {
    Error::new("sparse Schur entry outside symbolic pattern")
}

fn chunk_of(bounds: &[usize]) -> Vec<u32> {
    let mut chunk_of = vec![0u32; *bounds.last().unwrap()];
    for (d, edge) in bounds.windows(2).enumerate() {
        chunk_of[edge[0]..edge[1]].fill(d as u32);
    }
    chunk_of
}

impl DeferredCache {
    /// Adds the chunk lists into the CSC `values` over `(col_ptr, row_idx)`
    /// for the column chunks `bounds`. Patterns too large for `u32`
    /// positions are searched every time (`add_uncached`).
    pub(super) fn add(
        &self,
        lists: &[Vec<(usize, usize, f64)>],
        bounds: &[usize],
        col_ptr: &[usize],
        row_idx: &[usize],
        values: &mut [f64],
        workers: usize,
    ) -> Result<()> {
        if values.len() >= u32::MAX as usize {
            return add_uncached(lists, bounds, col_ptr, row_idx, values, workers);
        }
        let nch = bounds.len() - 1;
        let lens: Vec<usize> = lists.iter().map(Vec::len).collect();
        let mut guard = self.0.lock().unwrap();
        if !guard
            .as_ref()
            .is_some_and(|c| c.bounds == bounds && c.lens == lens)
        {
            let chunk_of = chunk_of(bounds);
            let mut pos = Vec::with_capacity(lists.len());
            let mut by_dest = vec![vec![Vec::new(); lists.len()]; nch];
            for (c, list) in lists.iter().enumerate() {
                let mut p = Vec::with_capacity(list.len());
                for (k, &(i, j, _)) in list.iter().enumerate() {
                    let rows = &row_idx[col_ptr[i]..col_ptr[i + 1]];
                    let at = rows.binary_search(&j).map_err(|_| outside())?;
                    p.push((col_ptr[i] + at) as u32);
                    by_dest[chunk_of[i] as usize][c].push(k as u32);
                }
                pos.push(p);
            }
            *guard = Some(Positions {
                bounds: bounds.to_vec(),
                lens,
                pos,
                by_dest,
            });
        }
        let cache = guard.as_ref().unwrap();
        let total: usize = cache.lens.iter().sum();
        if workers <= 1 || nch <= 1 || total < PAR_MIN {
            for (list, pos) in lists.iter().zip(&cache.pos) {
                for (&(_, _, value), &p) in list.iter().zip(pos) {
                    values[p as usize] += value;
                }
            }
            return Ok(());
        }
        let dest: Vec<_> = par::value_ranges(values, col_ptr, bounds)
            .into_iter()
            .enumerate()
            .collect();
        par::for_each(workers, dest, |(d, vals)| {
            let base = col_ptr[bounds[d]];
            for (c, ks) in cache.by_dest[d].iter().enumerate() {
                let (list, pos) = (&lists[c], &cache.pos[c]);
                for &k in ks {
                    vals[pos[k as usize] as usize - base] += list[k as usize].2;
                }
            }
        });
        Ok(())
    }
}

/// `DeferredCache::add` with a binary search of every entry's row. With
/// several workers, each list is first split by destination chunk (keeping
/// its order), then each destination chunk applies its parts in list order.
pub(super) fn add_uncached(
    lists: &[Vec<(usize, usize, f64)>],
    bounds: &[usize],
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &mut [f64],
    workers: usize,
) -> Result<()> {
    let nch = bounds.len() - 1;
    let total: usize = lists.iter().map(Vec::len).sum();
    if workers <= 1 || nch <= 1 || total < PAR_MIN {
        for list in lists {
            for &(i, j, value) in list {
                let rows = &row_idx[col_ptr[i]..col_ptr[i + 1]];
                let pos = rows.binary_search(&j).map_err(|_| outside())?;
                values[col_ptr[i] + pos] += value;
            }
        }
        return Ok(());
    }
    let chunk_of = chunk_of(bounds);
    type Parts = Vec<Vec<(usize, usize, f64)>>;
    let split: Vec<Mutex<Parts>> = (0..nch).map(|_| Mutex::new(Vec::new())).collect();
    par::for_each(workers, (0..nch).collect(), |c| {
        let mut parts: Parts = vec![Vec::new(); nch];
        for &(i, j, value) in &lists[c] {
            parts[chunk_of[i] as usize].push((i, j, value));
        }
        *split[c].lock().unwrap() = parts;
    });
    let split: Vec<Parts> = split.into_iter().map(|p| p.into_inner().unwrap()).collect();
    let bad = std::sync::atomic::AtomicBool::new(false);
    let dest: Vec<_> = par::value_ranges(values, col_ptr, bounds)
        .into_iter()
        .enumerate()
        .collect();
    par::for_each(workers, dest, |(d, vals)| {
        let base = col_ptr[bounds[d]];
        for parts in &split {
            for &(i, j, value) in &parts[d] {
                let rows = &row_idx[col_ptr[i]..col_ptr[i + 1]];
                match rows.binary_search(&j) {
                    Ok(pos) => vals[col_ptr[i] - base + pos] += value,
                    Err(_) => bad.store(true, std::sync::atomic::Ordering::Relaxed),
                }
            }
        }
    });
    if bad.into_inner() {
        return Err(outside());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Threaded deferred adds give bitwise the serial sums; an entry outside
    /// the pattern is an error on both paths.
    #[test]
    fn threaded_and_cached_adds_match_serial() {
        let m = 600usize;
        let mut state = 0x2545f4914f6cdd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut col_ptr = vec![0usize];
        let mut row_idx = Vec::new();
        for j in 0..m {
            let mut rows: Vec<usize> = vec![j];
            for _ in 0..20 {
                rows.push(j + (next() % (m - j) as u64) as usize);
            }
            rows.sort_unstable();
            rows.dedup();
            row_idx.extend(rows);
            col_ptr.push(row_idx.len());
        }
        let bounds = vec![0, 37, 150, 151, 400, m];
        // Each chunk lists entries for rows j in its range, columns i < j.
        let mut lists = vec![Vec::new(); bounds.len() - 1];
        for _ in 0..60_000 {
            let i = (next() % m as u64) as usize;
            let rows = &row_idx[col_ptr[i]..col_ptr[i + 1]];
            let j = rows[(next() % rows.len() as u64) as usize];
            if j == i {
                continue;
            }
            let c = bounds
                .windows(2)
                .position(|e| e[0] <= j && j < e[1])
                .unwrap();
            lists[c].push((i, j, (next() % 2001) as f64 / 997.0 - 1.0));
        }
        let base: Vec<f64> = (0..row_idx.len()).map(|k| k as f64 * 0.25).collect();
        let mut serial = base.clone();
        add_uncached(&lists, &bounds, &col_ptr, &row_idx, &mut serial, 1).unwrap();
        for workers in [2, 3, 8] {
            let mut par = base.clone();
            add_uncached(&lists, &bounds, &col_ptr, &row_idx, &mut par, workers).unwrap();
            assert!(
                serial
                    .iter()
                    .zip(&par)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        // The cached positions: recorded on the first call, reused on the
        // next ones, bitwise the uncached result at every worker count.
        for workers in [1, 2, 3, 8] {
            let cache = DeferredCache::default();
            for _round in 0..3 {
                let mut cached = base.clone();
                cache
                    .add(&lists, &bounds, &col_ptr, &row_idx, &mut cached, workers)
                    .unwrap();
                assert!(cache.0.lock().unwrap().is_some());
                assert!(
                    serial
                        .iter()
                        .zip(&cached)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "workers {workers}"
                );
            }
        }
        let mut bad = lists.clone();
        let missing = (0..m)
            .find_map(|i| {
                let rows = &row_idx[col_ptr[i]..col_ptr[i + 1]];
                (i + 1..m)
                    .find(|j| rows.binary_search(j).is_err())
                    .map(|j| (i, j))
            })
            .unwrap();
        bad.last_mut().unwrap().push((missing.0, missing.1, 1.0));
        let mut v = base.clone();
        assert!(add_uncached(&bad, &bounds, &col_ptr, &row_idx, &mut v, 1).is_err());
        let mut v = base;
        assert!(add_uncached(&bad, &bounds, &col_ptr, &row_idx, &mut v, 4).is_err());
        let mut v = vec![0.0; row_idx.len()];
        assert!(
            DeferredCache::default()
                .add(&bad, &bounds, &col_ptr, &row_idx, &mut v, 4)
                .is_err()
        );
    }
}
