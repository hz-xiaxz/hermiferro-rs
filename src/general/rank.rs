use super::EqualityReduction;
use crate::affine_rows::{self, RowComponent};
use crate::hermitian_kkt::Coefficient;
use crate::ipm::CscMatrix;
use crate::{CanonicalProblem, Error, Result, linalg::Matrix};
use std::time::Instant;

impl EqualityReduction {
    /// Removes verified dependent equality rows among overlapping supports.
    /// `terms` lists the equality coefficients in column order.
    pub(super) fn reduce_rank(
        &self,
        p: &CanonicalProblem,
        terms: &[Coefficient],
        started: Instant,
        seconds: f64,
        max_bytes: usize,
        threads: usize,
    ) -> Result<Option<Self>> {
        let mut kept = vec![true; self.zero_rows];
        let mut local_row = vec![0; self.zero_rows];
        let t_comp = Instant::now();
        let comps = affine_rows::components(terms, self.zero_rows);
        if crate::prof::on() {
            eprintln!(
                "HF_RANK components {} in {:.3}s (terms {})",
                comps.len(),
                t_comp.elapsed().as_secs_f64(),
                terms.len()
            );
        }
        for RowComponent { rows, columns } in comps {
            if started.elapsed().as_secs_f64() >= seconds {
                return Err(Error::new("equality rank reduction reached the time limit"));
            }
            let height = columns.len();
            let width = rows.len();
            if width == 1 {
                continue;
            }
            for (local, &row) in rows.iter().enumerate() {
                local_row[row] = local;
            }
            let t_g = Instant::now();
            let ok = self.well_conditioned_rows(&columns, &local_row, width, max_bytes, threads);
            if crate::prof::on() && width >= PAR_GRAM_MIN_WIDTH {
                eprintln!(
                    "HF_RANK component width {width} height {height} gram_ok {ok} in {:.3}s",
                    t_g.elapsed().as_secs_f64()
                );
            }
            if ok {
                continue;
            }
            let t_qr = Instant::now();
            // Count the transpose, its QR copy, and factorization workspace.
            let bytes = height
                .saturating_add(15)
                .saturating_mul(width)
                .saturating_mul(4 * size_of::<f64>());
            // The serial dense QR stays under the fixed guard: a larger one
            // would cost far more than the generic fallback it is meant to avoid.
            if bytes > crate::schur::MAX_SCHUR_BYTES {
                return Err(Error::new(
                    "equality QR exceeds the 512 MiB allocation guard",
                ));
            }
            let columns: Vec<_> = columns.iter().map(|terms| terms[0].column).collect();
            let mut transpose = Matrix::zeros(height, width);
            for (i, &column) in columns.iter().enumerate() {
                for (row, value) in equality_column(&self.a, column, self.zero_rows) {
                    transpose[(i, local_row[row])] = value;
                }
            }
            let qr = crate::parallel::with_par(threads, height.min(width) >= 128, |par| {
                transpose.col_piv_qr(par)
            });
            drop(transpose);
            let upper = qr.thin_R();
            let rank = affine_rows::qr_rank(upper, height, width);
            if crate::prof::on() {
                eprintln!(
                    "HF_RANK qr rank {rank} in {:.3}s",
                    t_qr.elapsed().as_secs_f64()
                );
            }
            // Forming the Schur matrix squares the conditioning of the rows.
            if rank == 0
                || upper[(rank - 1, rank - 1)].abs() <= f64::EPSILON.sqrt() * upper[(0, 0)].abs()
            {
                return Err(Error::new("equality QR found an ill-conditioned row basis"));
            }
            let permutation = qr.P().arrays().0;
            let mut weights = vec![0.0; rank];
            for j in rank..width {
                for i in (0..rank).rev() {
                    let mut residual = upper[(i, j)];
                    for k in i + 1..rank {
                        residual -= upper[(i, k)] * weights[k];
                    }
                    weights[i] = residual / upper[(i, i)];
                }
                let roundoff = affine_rows::qr_roundoff(height, width);
                let identity = integer_relation(&weights, permutation, j, 128.0 * roundoff)
                    .ok_or_else(|| {
                        Error::new("could not verify dependent equality coefficients")
                    })?;
                // Check the identity in original Float64 coordinates. Rank and
                // rational reconstruction are proposals, never acceptance tests.
                for &column in &columns {
                    let values = equality_column(&self.a, column, self.zero_rows)
                        .map(|(row, value)| (value, identity[local_row[row]]));
                    if exact_zero(values) != Some(true) {
                        return Err(Error::new(
                            "could not verify dependent equality coefficients",
                        ));
                    }
                }
                match exact_zero(
                    rows.iter()
                        .zip(&identity)
                        .map(|(&row, &w)| (self.b[row], w)),
                ) {
                    Some(true) => kept[rows[permutation[j]]] = false,
                    Some(false) => return Err(Error::new("inconsistent dependent equality RHS")),
                    None => return Err(Error::new("could not verify dependent equality RHS")),
                }
            }
        }
        if crate::prof::on() {
            eprintln!(
                "HF_RANK done, dropped {}",
                kept.iter().filter(|&&k| !k).count()
            );
        }
        if kept.iter().all(|&keep| keep) {
            return Ok(None);
        }
        let independent = self.kept_rows[..self.zero_rows]
            .iter()
            .zip(kept)
            .filter_map(|(&row, keep)| keep.then_some(row))
            .collect();
        Ok(Some(Self::from_kept_equalities(p, independent)))
    }

    /// Shows full row rank of one component from its Gram matrix `G = E E'`
    /// before trying the larger column-pivoted QR, whose transpose copy grows
    /// with the number of columns. Cholesky of `G - GRAM_SHIFT * max(diag G) I`
    /// succeeds only if `sigma_min(E) > 1e-4 * max row norm`. The test is not
    /// row-scaled on purpose: since `|R_rr| >= sigma_min(E)` and
    /// `|R_00| <= sqrt(width) * max row norm`, an accepted component also
    /// passes the QR rank and conditioning checks, so this shortcut never
    /// accepts rows that QR would reject. `false` means only that this cheap
    /// test is inconclusive.
    fn well_conditioned_rows(
        &self,
        columns: &[&[Coefficient]],
        local_row: &[usize],
        width: usize,
        max_bytes: usize,
        threads: usize,
    ) -> bool {
        const GRAM_SHIFT: f64 = 1e-8;
        if width
            .checked_mul(width)
            .and_then(|n| n.checked_mul(size_of::<f64>()))
            .is_none_or(|bytes| bytes > max_bytes)
        {
            return false;
        }
        let t_b = Instant::now();
        let mut gram = lower_gram(&self.a, columns, local_row, width, self.zero_rows, threads);
        if crate::prof::on() && width >= PAR_GRAM_MIN_WIDTH {
            eprintln!(
                "HF_RANK gram build {:.3}s over {} columns",
                t_b.elapsed().as_secs_f64(),
                columns.len()
            );
        }
        let largest = (0..width).map(|i| gram[(i, i)]).fold(0.0, f64::max);
        let shift = GRAM_SHIFT * largest;
        if !shift.is_finite() || shift <= 0.0 {
            return false;
        }
        for j in 0..width {
            gram[(j, j)] -= shift;
        }
        // A thread team costs more than a small factorization.
        let threads = if width < PAR_GRAM_MIN_WIDTH {
            1
        } else {
            threads
        };
        crate::linalg::SpdFactor::from_checked_lower_owned_with_threads(gram, threads).is_ok()
    }
}

/// Lower triangle of `G = E E'` over the component's columns (the Cholesky
/// below reads only the lower triangle). Column `j` of `G` sums, in column
/// order, the products of row `j`'s entry with the entries at rows `>= j` of
/// every column holding row `j`; each entry gets the same additions in the
/// same order as the plain loop over columns, for any thread count.
/// Components narrower than this build and factor their Gram matrix serially.
const PAR_GRAM_MIN_WIDTH: usize = 256;

fn lower_gram(
    a: &CscMatrix,
    columns: &[&[Coefficient]],
    local_row: &[usize],
    width: usize,
    zero_rows: usize,
    threads: usize,
) -> Matrix {
    let mut ptr = Vec::with_capacity(columns.len() + 1);
    ptr.push(0);
    let mut entries: Vec<(usize, f64)> = Vec::new();
    for terms in columns {
        let start = entries.len();
        entries.extend(
            equality_column(a, terms[0].column, zero_rows)
                .map(|(row, value)| (local_row[row], value)),
        );
        entries[start..].sort_unstable_by_key(|e| e.0);
        ptr.push(entries.len());
    }
    // For each row j, the (position of j, end of its column) in column order.
    let mut row_ptr = vec![0usize; width + 1];
    for e in &entries {
        row_ptr[e.0 + 1] += 1;
    }
    for j in 0..width {
        row_ptr[j + 1] += row_ptr[j];
    }
    let mut next = row_ptr.clone();
    let mut occ = vec![(0usize, 0usize); entries.len()];
    for c in 0..columns.len() {
        #[allow(clippy::needless_range_loop)] // the index is also used as a value
        for p in ptr[c]..ptr[c + 1] {
            let j = entries[p].0;
            occ[next[j]] = (p, ptr[c + 1]);
            next[j] += 1;
        }
    }
    drop(next);
    let work: Vec<usize> = (0..width)
        .map(|j| {
            occ[row_ptr[j]..row_ptr[j + 1]]
                .iter()
                .map(|&(p, e)| e - p)
                .sum()
        })
        .collect();
    let fill = |j0: usize, mut cols: colmat::MatMut<'_, f64>| {
        for c in 0..cols.ncols() {
            let j = j0 + c;
            let g = cols
                .as_mut()
                .col_mut(c)
                .try_as_col_major_mut()
                .unwrap()
                .as_slice_mut();
            for &(p, end) in &occ[row_ptr[j]..row_ptr[j + 1]] {
                let vj = entries[p].1;
                for &(i, vi) in &entries[p..end] {
                    g[i] += vi * vj;
                }
            }
        }
    };
    let mut gram = Matrix::zeros(width, width);
    let total: usize = work.iter().sum();
    let workers = threads.max(1);
    if workers == 1 || width < PAR_GRAM_MIN_WIDTH || total < 1 << 16 {
        fill(0, gram.as_mut());
        return gram;
    }
    let nchunk = (8 * workers).min(width);
    let mut bounds = vec![0usize];
    let mut acc = 0usize;
    for (j, &w) in work.iter().enumerate() {
        acc += w;
        if bounds.len() < nchunk && acc * nchunk >= total * bounds.len() {
            bounds.push(j + 1);
        }
    }
    if bounds.last() != Some(&width) {
        bounds.push(width);
    }
    let mut chunks = Vec::with_capacity(bounds.len() - 1);
    let mut rem = gram.as_mut();
    for edge in bounds.windows(2) {
        let (left, right) = rem.split_at_col_mut(edge[1] - edge[0]);
        chunks.push(std::sync::Mutex::new(Some((edge[0], left))));
        rem = right;
    }
    let counter = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..workers.min(chunks.len()) {
            scope.spawn(|| {
                loop {
                    let i = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(chunk) = chunks.get(i) else { break };
                    let (j0, cols) = chunk.lock().unwrap().take().unwrap();
                    fill(j0, cols);
                }
            });
        }
    });
    drop(chunks);
    gram
}

fn equality_column(
    a: &CscMatrix,
    column: usize,
    zero_rows: usize,
) -> impl Iterator<Item = (usize, f64)> + '_ {
    (a.colptr[column]..a.colptr[column + 1])
        .map(|k| (a.rowval[k], a.nzval[k]))
        .take_while(move |&(row, _)| row < zero_rows)
        .filter(|&(_, value)| value != 0.0)
}

fn integer_relation(
    weights: &[f64],
    permutation: &[usize],
    j: usize,
    tol: f64,
) -> Option<Vec<i128>> {
    let mut denominator = 1_i128;
    let mut fractions = Vec::with_capacity(weights.len());
    for &weight in weights {
        let (p, q) = fraction(weight, tol)?;
        denominator = (denominator / gcd(denominator, q)).checked_mul(q)?;
        fractions.push((p, q));
    }
    let mut identity = vec![0; permutation.len()];
    for ((p, q), &row) in fractions.into_iter().zip(permutation) {
        identity[row] = p.checked_mul(denominator / q)?;
    }
    identity[permutation[j]] = -denominator;
    Some(identity)
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

// Search continued-fraction convergents for a small rational multiplier.
fn fraction(value: f64, tol: f64) -> Option<(i128, i128)> {
    const LIMIT: i128 = 1_000_000;
    let target = value.abs();
    let mut remainder = target;
    let (mut prev_p, mut p) = (0, 1);
    let (mut prev_q, mut q) = (1, 0);
    loop {
        let integer = remainder.floor();
        if !integer.is_finite() || integer > LIMIT as f64 {
            return None;
        }
        let a = integer as i128;
        (prev_p, p) = (p, a * p + prev_p);
        (prev_q, q) = (q, a * q + prev_q);
        if p > LIMIT || q > LIMIT {
            return None;
        }
        if (p as f64 / q as f64 - target).abs() <= tol * target.max(1.0) {
            return Some((if value < 0.0 { -p } else { p }, q));
        }
        remainder = 1.0 / (remainder - integer);
    }
}

/// Sum weighted binary rationals exactly while the aligned mantissas fit i128.
fn exact_zero(terms: impl Iterator<Item = (f64, i128)>) -> Option<bool> {
    let mut sum = 0_i128;
    let mut exponent = 0;
    for (value, weight) in terms {
        if value == 0.0 || weight == 0 {
            continue;
        }
        let bits = value.to_bits();
        let encoded_exp = ((bits >> 52) & 0x7ff) as i32;
        let significand = (bits & ((1 << 52) - 1)) | (u64::from(encoded_exp != 0) << 52);
        let trailing = significand.trailing_zeros();
        let term_exp = encoded_exp.max(1) - 1075 + trailing as i32;
        let mantissa = i128::from(significand >> trailing);
        let term = (if value < 0.0 { -mantissa } else { mantissa }).checked_mul(weight)?;
        if sum == 0 {
            (sum, exponent) = (term, term_exp);
        } else {
            let base = exponent.min(term_exp);
            let align =
                |m: i128, e| m.checked_mul(1_i128.checked_shl((e - base) as u32)?.checked_abs()?);
            sum = align(sum, exponent)?.checked_add(align(term, term_exp)?)?;
            exponent = base;
        }
    }
    Some(sum == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The threaded lower Gram matches the plain loop over columns bitwise.
    #[test]
    fn lower_gram_matches_column_loop() {
        let (rows, ncols, zero_rows) = (300usize, 4000usize, 300usize);
        let mut state = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let (mut colptr, mut rowval, mut nzval) = (vec![0], Vec::new(), Vec::new());
        for _ in 0..ncols {
            let len = 1 + (next() % 40) as usize;
            let mut rs: Vec<usize> = (0..len).map(|_| (next() % rows as u64) as usize).collect();
            rs.sort_unstable();
            rs.dedup();
            for r in rs {
                rowval.push(r);
                nzval.push((next() % 2001) as f64 / 1000.0 - 1.0);
            }
            colptr.push(rowval.len());
        }
        let a = CscMatrix {
            m: rows,
            n: ncols,
            colptr,
            rowval,
            nzval,
        };
        let terms: Vec<Coefficient> = (0..ncols)
            .map(|column| Coefficient {
                row: 0,
                column,
                value: 1.0,
            })
            .collect();
        let columns: Vec<&[Coefficient]> = terms.chunks(1).collect();
        // A permuted local numbering, as the component search produces.
        let local_row: Vec<usize> = (0..rows).map(|r| (r * 7 + 3) % rows).collect();
        let mut naive = Matrix::zeros(rows, rows);
        for c in 0..ncols {
            let entries: Vec<_> = equality_column(&a, c, zero_rows)
                .map(|(r, v)| (local_row[r], v))
                .collect();
            for &(i, vi) in &entries {
                for &(j, vj) in &entries {
                    naive[(i, j)] += vi * vj;
                }
            }
        }
        for threads in [1, 3, 16] {
            let g = lower_gram(&a, &columns, &local_row, rows, zero_rows, threads);
            for j in 0..rows {
                for i in j..rows {
                    assert_eq!(
                        g[(i, j)].to_bits(),
                        naive[(i, j)].to_bits(),
                        "({i},{j}) threads {threads}"
                    );
                }
            }
        }
    }
}
