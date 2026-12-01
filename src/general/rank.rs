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
        for RowComponent { rows, columns } in affine_rows::components(terms, self.zero_rows) {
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
            let __t = Instant::now();
            let __ok = self.well_conditioned_rows(&columns, &local_row, width, max_bytes, threads);
            if crate::prof::on() && width >= 64 {
                eprintln!(
                    "HF_PROF rank component rows={width} columns={height} gram_test={:.3}s ok={__ok}",
                    __t.elapsed().as_secs_f64()
                );
            }
            if __ok {
                continue;
            }
            let __tq = Instant::now();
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
            if crate::prof::on() {
                eprintln!("HF_PROF rank qr rows={width} columns={height} {:.3}s", __tq.elapsed().as_secs_f64());
            }
            let upper = qr.thin_R();
            let rank = affine_rows::qr_rank(upper, height, width);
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

    /// Lower triangle of `G = E E'` for one component. Each column's entries
    /// are sorted by local row; workers own contiguous ranges of Schur columns
    /// cut by pair count, and every entry sums its terms in column order, so
    /// the result does not depend on the thread count. The upper triangle stays
    /// zero (the Cholesky reads the lower one only).
    fn lower_gram(
        &self,
        columns: &[&[Coefficient]],
        local_row: &[usize],
        width: usize,
        threads: usize,
    ) -> Matrix {
        let entries: Vec<Vec<(usize, f64)>> = columns
            .iter()
            .map(|terms| {
                let mut e: Vec<_> = equality_column(&self.a, terms[0].column, self.zero_rows)
                    .map(|(row, value)| (local_row[row], value))
                    .collect();
                e.sort_unstable_by_key(|&(i, _)| i);
                e
            })
            .collect();
        let mut work = vec![0usize; width];
        for e in &entries {
            for (p, &(j, _)) in e.iter().enumerate() {
                work[j] += e.len() - p;
            }
        }
        let total: usize = work.iter().sum();
        let workers = if total < 1 << 20 { 1 } else { threads.clamp(1, width) };
        let mut bounds = vec![0];
        let mut acc = 0usize;
        for (j, &w) in work.iter().enumerate() {
            acc += w;
            if bounds.len() < workers && acc * workers >= total * bounds.len() {
                bounds.push(j + 1);
            }
        }
        if *bounds.last().unwrap() != width {
            bounds.push(width);
        }
        let fill = |mut block: colmat::MatMut<'_, f64>, j0: usize, j1: usize| {
            for e in &entries {
                let first = e.partition_point(|&(i, _)| i < j0);
                for p in first..e.len() {
                    let (j, vj) = e[p];
                    if j >= j1 {
                        break;
                    }
                    let column = colmat::reborrow::ReborrowMut::rb_mut(&mut block).col_mut(j - j0).try_as_col_major_mut().unwrap().as_slice_mut();
                    for &(i, vi) in &e[p..] {
                        column[i] += vi * vj;
                    }
                }
            }
        };
        let mut gram = Matrix::zeros(width, width);
        if bounds.len() <= 2 {
            fill(gram.as_mut(), 0, width);
            return gram;
        }
        let mut blocks = Vec::with_capacity(bounds.len() - 1);
        let mut rest = gram.as_mut();
        for w in bounds.windows(2) {
            let (left, right) = rest.split_at_col_mut(w[1] - w[0]);
            blocks.push((left, w[0], w[1]));
            rest = right;
        }
        std::thread::scope(|scope| {
            for (block, j0, j1) in blocks {
                let fill = &fill;
                scope.spawn(move || fill(block, j0, j1));
            }
        });
        gram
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
        let __tb = Instant::now();
        let gram = self.lower_gram(columns, local_row, width, threads);
        let mut gram = gram;
        if crate::prof::on() {
            eprintln!("HF_PROF rank gram_build rows={width} {:.3}s", __tb.elapsed().as_secs_f64());
        }
        let largest = (0..width).map(|i| gram[(i, i)]).fold(0.0, f64::max);
        let shift = GRAM_SHIFT * largest;
        if !shift.is_finite() || shift <= 0.0 {
            return false;
        }
        for j in 0..width {
            gram[(j, j)] -= shift;
        }
        crate::linalg::SpdFactor::from_checked_lower_owned_with_threads(gram, threads).is_ok()
    }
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

    #[test]
    fn lower_gram_matches_pairs_and_is_thread_independent() {
        // 300 equality rows, 2000 columns of 40 pseudo-random rows each (plus a
        // cone row below), enough pairs to take the threaded path.
        let (m, n, per) = (300usize, 2000usize, 40usize);
        let mut state = 12345u64;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state >> 33
        };
        let (mut colptr, mut rowval, mut nzval) = (vec![0], Vec::new(), Vec::new());
        for c in 0..n {
            let mut rows: Vec<usize> = (0..per).map(|_| next() as usize % m).collect();
            rows.sort_unstable();
            rows.dedup();
            for r in rows {
                rowval.push(r);
                nzval.push((next() % 1000) as f64 / 250.0 - 2.0);
            }
            rowval.push(m + c);
            nzval.push(-1.0);
            colptr.push(rowval.len());
        }
        let reduction = EqualityReduction {
            kept_rows: (0..m + n).collect(),
            zero_rows: m,
            a: CscMatrix { m: m + n, n, colptr, rowval, nzval },
            b: vec![0.0; m + n],
        };
        // Local rows in reverse order, so the per-column sort matters.
        let local_row: Vec<usize> = (0..m).rev().collect();
        let terms: Vec<[Coefficient; 1]> =
            (0..n).map(|column| [Coefficient { row: 0, column, value: 0.0 }]).collect();
        let columns: Vec<&[Coefficient]> = terms.iter().map(|t| &t[..]).collect();
        let serial = reduction.lower_gram(&columns, &local_row, m, 1);
        let mut pairs = Matrix::zeros(m, m);
        for c in 0..n {
            let e: Vec<_> = equality_column(&reduction.a, c, m)
                .map(|(r, v)| (local_row[r], v))
                .collect();
            for &(i, vi) in &e {
                for &(j, vj) in &e {
                    if i >= j {
                        pairs[(i, j)] += vi * vj;
                    }
                }
            }
        }
        for j in 0..m {
            for i in 0..m {
                if i >= j {
                    assert!((serial[(i, j)] - pairs[(i, j)]).abs() <= 1e-12 * (1.0 + pairs[(i, j)].abs()));
                } else {
                    assert_eq!(serial[(i, j)], 0.0);
                }
            }
        }
        for threads in [2, 5, 16] {
            let threaded = reduction.lower_gram(&columns, &local_row, m, threads);
            for j in 0..m {
                for i in 0..m {
                    assert_eq!(threaded[(i, j)].to_bits(), serial[(i, j)].to_bits(), "threads={threads}");
                }
            }
        }
    }
}
