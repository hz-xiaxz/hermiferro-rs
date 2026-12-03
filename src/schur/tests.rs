//! Unit tests of the Schur assembly kernels against the pair-loop reference.
use super::block::RowKernel;
use super::rows::{GATHER_BATCH, GatherBatch, RowWork, general_row_values};
use super::small::SMALL_SIDE;
use super::*;
use crate::linalg::SpdFactor;

fn fixture() -> (BlockPsdEquality, PsdBlockDiagonal) {
    // Interleaved singleton/general rows in both non-scalar blocks.
    // Several row pairs receive contributions from all three blocks.
    let rows: [&[(usize, f64)]; 7] = [
        &[(0, 1.2), (1, -0.4), (4, 0.7), (11, -0.8), (16, 0.3)],
        &[(3, -0.9), (10, 0.5), (14, 1.1), (16, -0.2)],
        &[(7, 0.6), (13, -1.2), (16, 0.4)],
        &[
            (2, 0.8),
            (5, -0.3),
            (9, 1.3),
            (11, 0.2),
            (15, -0.7),
            (16, 0.),
        ],
        &[(1, -0.5), (10, 0.9), (12, 0.4)],
        &[(6, 0.7), (8, -0.6), (14, 0.8)],
        &[(0, -0.2), (11, 0.6), (16, -0.9)],
    ];
    let mut b_matrix = crate::SparseCoo {
        shape: [rows.len(), 17],
        row: Vec::new(),
        col: Vec::new(),
        value: Vec::new(),
    };
    for (row, entries) in rows.iter().enumerate() {
        for &(col, value) in *entries {
            b_matrix.row.push(row);
            b_matrix.col.push(col);
            b_matrix.value.push(value);
        }
    }
    let blocks = vec![4, 3, 1];
    let form = BlockPsdEquality {
        b_matrix,
        b: vec![0.; rows.len()],
        c: vec![0.; 17],
        scales: crate::expected_scales(&blocks, 17).unwrap(),
        blocks: blocks.clone(),
        objective_offset: 0.,
        source_objective_sign: 1,
    };
    let scaling = PsdBlockDiagonal::identity(&blocks).unwrap();
    (form, scaling)
}

fn update_scaling(scaling: &mut PsdBlockDiagonal, generation: usize) {
    for block in 0..scaling.blocks().len() {
        let n = scaling.blocks()[block].nrows();
        let v = |i: usize| {
            let sign = if i.is_multiple_of(2) { 1. } else { -1. };
            sign * (i + 1) as f64 / (7. * n as f64)
        };
        let values: Vec<_> = (0..n)
            .flat_map(|j| {
                (0..n).map(move |i| {
                    v(i) * v(j)
                        + if i == j {
                            1. + i as f64 / 5. + generation as f64 / 9.
                        } else {
                            0.
                        }
                })
            })
            .collect();
        scaling.set_block_column_major(block, &values).unwrap();
    }
}

// Independent sparse B * H(B' * x) action, without Schur contraction.
fn operator(form: &BlockPsdEquality, scaling: &mut PsdBlockDiagonal, x: &[f64]) -> Vec<f64> {
    let b = &form.b_matrix;
    let mut bt_x = vec![0.; b.shape[1]];
    for k in 0..b.value.len() {
        bt_x[b.col[k]] += b.value[k] * x[b.row[k]];
    }
    let mut h = vec![0.; bt_x.len()];
    scaling.apply(&bt_x, &mut h).unwrap();
    let mut result = vec![0.; b.shape[0]];
    for k in 0..b.value.len() {
        result[b.row[k]] += b.value[k] * h[b.col[k]];
    }
    result
}

#[test]
fn lower_assembly_matches_symmetric_and_factorization_ignores_poisoned_upper() {
    let (form, mut scaling) = fixture();
    let kernel = SparseSchur::new(&form).unwrap();
    assert!(
        kernel.blocks[..2]
            .iter()
            .all(|b| !b.rows.is_empty() && !b.singletons.is_empty())
    );
    let m = form.b.len();
    let poison = f64::from_bits(0x7ff8_0000_0000_0042);
    let mut lower = Matrix::zeros(m, m);
    for generation in 0..5 {
        update_scaling(&mut scaling, generation);
        for j in 0..m {
            for i in 0..m {
                lower[(i, j)] = if i < j { poison } else { -987. };
            }
        }
        let mut symmetric = Matrix::from_fn(m, m, |_, _| f64::NAN);
        kernel
            .assemble_blocks_into(&scaling, &mut symmetric)
            .unwrap();
        kernel
            .assemble_blocks_lower_into(&scaling, &mut lower)
            .unwrap();
        for j in 0..m {
            for i in 0..m {
                assert!(symmetric[(i, j)].is_finite());
                assert_eq!(symmetric[(i, j)].to_bits(), symmetric[(j, i)].to_bits());
                if i >= j {
                    // Lower assembly may use F1/F2 kernels with different rounding.
                    let (actual, expected) = (lower[(i, j)], symmetric[(i, j)]);
                    assert!(
                        (actual - expected).abs() <= 1e-13 * (1. + expected.abs()),
                        "lower mismatch at ({i},{j}), generation {generation}"
                    );
                } else {
                    assert_eq!(
                        lower[(i, j)].to_bits(),
                        poison.to_bits(),
                        "upper was touched"
                    );
                }
            }
        }
        #[cfg(feature = "native-lapack")]
        let allocation = lower.as_ptr();
        let factor = SpdFactor::from_checked_symmetric_owned(lower).unwrap();
        #[cfg(feature = "native-lapack")]
        assert_eq!(factor.lower().as_ptr(), allocation);
        let reference = SpdFactor::new(&symmetric).unwrap();
        let known: Vec<_> = (0..m).map(|i| i as f64 / 6. - 0.3).collect();
        let rhs = operator(&form, &mut scaling, &known);
        let actual = factor.solve(&rhs).unwrap();
        let expected = reference.solve(&rhs).unwrap();
        let product = operator(&form, &mut scaling, &actual);
        for i in 0..m {
            assert!((actual[i] - expected[i]).abs() < 1e-12 * (1. + expected[i].abs()));
            assert!((actual[i] - known[i]).abs() < 2e-11);
            assert!((product[i] - rhs[i]).abs() < 2e-11 * (1. + rhs[i].abs()));
        }
        lower = factor.into_matrix();
    }
}

#[test]
fn lower_assembly_keeps_shape_finite_guards_and_recovers_after_partial_failure() {
    let (form, mut scaling) = fixture();
    update_scaling(&mut scaling, 0);
    let kernel = SparseSchur::new(&form).unwrap();
    let m = form.b.len();
    let poison = f64::from_bits(0x7ff8_0000_0000_0063);
    let mut lower = Matrix::from_fn(m, m, |i, j| if i < j { poison } else { 91. });
    let wrong = PsdBlockDiagonal::identity(&[4, 3]).unwrap();
    assert!(
        kernel
            .assemble_blocks_lower_into(&wrong, &mut lower)
            .is_err()
    );
    assert!(
        kernel
            .assemble_blocks_lower_into(&scaling, &mut Matrix::zeros(m, m - 1))
            .is_err()
    );
    let mut overflowing = form.clone();
    overflowing.b_matrix.value.fill(f64::MAX);
    let bad = SparseSchur::new(&overflowing).unwrap();
    assert!(
        bad.assemble_blocks_lower_into(&scaling, &mut lower)
            .is_err()
    );
    assert!(
        bad.assemble_blocks_into(&scaling, &mut Matrix::zeros(m, m))
            .is_err()
    );
    for j in 0..m {
        for i in 0..j {
            assert_eq!(lower[(i, j)].to_bits(), poison.to_bits());
        }
    }
    kernel
        .assemble_blocks_lower_into(&scaling, &mut lower)
        .unwrap();
    let mut symmetric = Matrix::zeros(m, m);
    kernel
        .assemble_blocks_into(&scaling, &mut symmetric)
        .unwrap();
    for j in 0..m {
        for i in j..m {
            let (actual, expected) = (lower[(i, j)], symmetric[(i, j)]);
            assert!((actual - expected).abs() <= 1e-13 * (1. + expected.abs()));
        }
    }
}

#[test]
fn every_row_kernel_matches_reference_dense_and_sparse() {
    let (form, mut scaling) = fixture();
    update_scaling(&mut scaling, 3);
    let m = form.b.len();
    let mut reference = Matrix::zeros(m, m);
    SparseSchur::new(&form)
        .unwrap()
        .assemble_blocks_into(&scaling, &mut reference)
        .unwrap();
    let all_rows: Vec<Vec<usize>> = (0..m).map(|j| (j..m).collect()).collect();
    for kernel in [RowKernel::Pairs, RowKernel::Products, RowKernel::Gemm] {
        let mut forced = SparseSchur::new(&form).unwrap();
        for block in &mut forced.blocks {
            block.kernels.fill(kernel);
            block.dense_kernel = kernel;
        }
        assert!(forced.blocks.iter().any(|b| !b.rows.is_empty()));
        let mut lower = Matrix::zeros(m, m);
        forced
            .assemble_blocks_lower_into(&scaling, &mut lower)
            .unwrap();
        let mut sparse =
            crate::schur_factor::SparseSchurSolver::try_new(m, &all_rows, MAX_SCHUR_BYTES, 1)
                .unwrap();
        forced
            .assemble_blocks_sparse_into(&scaling, &mut sparse)
            .unwrap();
        sparse.factorize().unwrap();
        let dense = crate::linalg::SpdFactor::from_checked_symmetric(&reference).unwrap();
        let rhs = Matrix::from_fn(m, 1, |i, _| i as f64 / 3. - 1.);
        let mut from_sparse = rhs.clone();
        sparse.solve_in_place(&mut from_sparse).unwrap();
        let from_dense = dense.solve_matrix(&rhs).unwrap();
        for j in 0..m {
            for i in j..m {
                let (actual, expected) = (lower[(i, j)], reference[(i, j)]);
                assert!(
                    (actual - expected).abs() <= 1e-13 * (1. + expected.abs()),
                    "{kernel:?} ({i},{j}): {actual} != {expected}"
                );
            }
            let (actual, expected) = (from_sparse[(j, 0)], from_dense[(j, 0)]);
            assert!((actual - expected).abs() <= 1e-11 * (1. + expected.abs()));
        }
    }
}

#[test]
fn row_kernel_choice_follows_row_density() {
    // Few targets favour pair contraction; dense rows against many targets
    // favour products, and the GEMM once most of W A_j W is needed.
    assert_eq!(RowKernel::choose(76, 2, 3, 40), RowKernel::Pairs);
    // Small blocks keep pair contraction, whatever the row density.
    assert_eq!(RowKernel::choose(11, 60, 11, 5_000), RowKernel::Pairs);
    assert_eq!(RowKernel::choose(76, 80, 60, 400), RowKernel::Products);
    assert_eq!(RowKernel::choose(76, 300, 76, 12_000), RowKernel::Gemm);
}

#[test]
fn bucketed_singletons_and_general_rows_match_reference_serial_and_parallel() {
    let side = 20usize;
    let width = side * (side + 1) / 2;
    let svec_of = |i: usize, j: usize| {
        let (r, c) = if i <= j { (i, j) } else { (j, i) };
        c * (c + 1) / 2 + r
    };
    let mut row_entries: Vec<Vec<(usize, f64)>> = Vec::new();
    // Mix >= 128 off-diagonal singletons interleaved with multi-entry general rows
    // (containing diagonal, off-diagonal, and shared-index entries).
    let mut singleton_count = 0usize;
    for j in 1..side {
        for i in 0..j {
            if singleton_count < 140 && !(i + j).is_multiple_of(7) {
                let v = 0.4 + ((i * 5 + j * 3) % 11) as f64 / 10.0;
                row_entries.push(vec![(svec_of(i, j), v)]);
                singleton_count += 1;
            }
            if singleton_count > 0 && singleton_count.is_multiple_of(14) {
                let d = (singleton_count / 14) % side;
                let d2 = (d + 3) % side;
                let d3 = (d + 7) % side;
                row_entries.push(vec![
                    (svec_of(d, d), 1.1),
                    (svec_of(d, d2), -0.6),
                    (svec_of(d2, d3), 0.8),
                    (svec_of(d3, d3), -0.3),
                ]);
            }
        }
    }
    // Add a single-diagonal general row too.
    row_entries.push(vec![(svec_of(0, 0), 1.0)]);

    let m = row_entries.len();
    let mut b_matrix = crate::SparseCoo {
        shape: [m, width],
        row: Vec::new(),
        col: Vec::new(),
        value: Vec::new(),
    };
    for (r, entries) in row_entries.iter().enumerate() {
        for &(c, v) in entries {
            b_matrix.row.push(r);
            b_matrix.col.push(c);
            b_matrix.value.push(v);
        }
    }
    let blocks = vec![side];
    let form = BlockPsdEquality {
        b_matrix,
        b: vec![0.0; m],
        c: vec![0.0; width],
        scales: crate::expected_scales(&blocks, width).unwrap(),
        blocks: blocks.clone(),
        objective_offset: 0.0,
        source_objective_sign: 1,
    };
    let mut scaling = PsdBlockDiagonal::identity(&blocks).unwrap();
    update_scaling(&mut scaling, 2);
    let kernel = SparseSchur::new(&form).unwrap();
    assert!(kernel.blocks[0].singletons.len() >= 128);
    assert!(!kernel.blocks[0].rows.is_empty());

    let mut reference = Matrix::zeros(m, m);
    kernel
        .assemble_blocks_into(&scaling, &mut reference)
        .unwrap();

    let poison = f64::from_bits(0x7ff8_0000_0000_0055);
    // Two or more threads split both singleton columns and general rows
    // (each general row is a source for singletons on both sides of it).
    let general = kernel.blocks[0].rows.len();
    assert!(general >= 8, "fixture needs enough general rows to split");
    let mut serial = None;
    for threads in [1usize, 2, 3, 4] {
        let mut lower = Matrix::from_fn(m, m, |i, j| if i < j { poison } else { -123.0 });
        kernel
            .assemble_blocks_lower_parallel_into(&scaling, &mut lower, threads)
            .unwrap();
        let serial = serial.get_or_insert_with(|| lower.clone());
        for j in 0..m {
            for i in 0..m {
                if i >= j {
                    assert_eq!(
                        lower[(i, j)].to_bits(),
                        serial[(i, j)].to_bits(),
                        "threads={threads} differs from serial at ({i},{j})"
                    );
                    let expected = reference[(i, j)];
                    let actual = lower[(i, j)];
                    let diff = (actual - expected).abs();
                    assert!(
                        diff <= 1e-12 * (1.0 + expected.abs()),
                        "threads={threads} mismatch at ({i},{j}): actual={actual} expected={expected} diff={diff}"
                    );
                } else {
                    assert_eq!(lower[(i, j)].to_bits(), poison.to_bits());
                }
            }
        }
    }
}

/// Gram blocks of the given sides plus pseudo-random sparse rows; every
/// scaling block gets a distinct SPD value.
fn diag_fixture(blocks: &[usize], m: usize) -> (BlockPsdEquality, PsdBlockDiagonal) {
    let ncols: usize = blocks.iter().map(|&n| n * (n + 1) / 2).sum();
    let mut b_matrix = crate::SparseCoo {
        shape: [m, ncols],
        row: Vec::new(),
        col: Vec::new(),
        value: Vec::new(),
    };
    for col in 0..ncols {
        for row in 0..m {
            let h = (row * 2_654_435_761 + col * 40_503 + 17) % 97;
            if h < 25 {
                b_matrix.row.push(row);
                b_matrix.col.push(col);
                b_matrix.value.push((h as f64 - 12.) / 7.);
            }
        }
    }
    let form = BlockPsdEquality {
        b_matrix,
        b: vec![0.; m],
        c: vec![0.; ncols],
        scales: crate::expected_scales(blocks, ncols).unwrap(),
        blocks: blocks.to_vec(),
        objective_offset: 0.,
        source_objective_sign: 1,
    };
    let mut scaling = PsdBlockDiagonal::identity(blocks).unwrap();
    for (b, &n) in blocks.iter().enumerate() {
        let values: Vec<_> = (0..n * n)
            .map(|t| {
                let (i, j) = (t % n, t / n);
                let off = 0.1 / (1 + i + j) as f64;
                if i == j {
                    0.4 + (b % 11) as f64 / 7. + off
                } else {
                    off
                }
            })
            .collect();
        scaling.set_block_column_major(b, &values).unwrap();
    }
    (form, scaling)
}

#[test]
fn scalar_block_assembly_matches_pair_loop_at_every_thread_count() {
    let m = 120;
    // One run of 1x1 blocks between Gram blocks, and four runs separated by
    // Gram blocks, mixing column-assembled (large) and pair-loop (small) runs.
    let contiguous: Vec<usize> = [vec![3], vec![1; 400], vec![4, 2]].concat();
    let mixed: Vec<usize> = [
        vec![1; 200],
        vec![3],
        vec![1; 5],
        vec![2],
        vec![1; 250],
        vec![4],
        vec![1; 3],
    ]
    .concat();
    for (blocks, runs) in [(contiguous, 1), (mixed, 4)] {
        let (form, scaling) = diag_fixture(&blocks, m);
        let kernel = SparseSchur::new(&form).unwrap();
        let diag = &kernel.diag;
        assert_eq!(
            diag.block_of.len(),
            blocks.iter().filter(|&&n| n == 1).count()
        );
        assert_eq!(diag.runs.len(), runs);
        let work = |run: &std::ops::Range<usize>| {
            run.clone()
                .map(|k| {
                    (diag.kptr[k + 1] - diag.kptr[k]) * (diag.kptr[k + 1] - diag.kptr[k] + 1) / 2
                })
                .sum::<usize>()
        };
        // The column split (threaded or not) is exercised; so is the pair loop
        // when there are several runs.
        assert!(
            diag.runs
                .iter()
                .any(|r| work(r) >= DiagPart::COLUMN_MIN_WORK)
        );
        assert_eq!(
            diag.runs
                .iter()
                .any(|r| work(r) < DiagPart::COLUMN_MIN_WORK),
            runs > 1
        );
        let mut reference = Matrix::zeros(m, m);
        kernel
            .assemble_blocks_into(&scaling, &mut reference)
            .unwrap();
        let poison = f64::from_bits(0x7ff8_0000_0000_0077);
        // The scalar runs add the same products as the pair loop but in a
        // different order, so they agree with it to rounding; every thread
        // count must give the same bits as one thread.
        let mut first: Option<Matrix> = None;
        for threads in [1usize, 3, 8] {
            let mut lower = Matrix::from_fn(m, m, |i, j| if i < j { poison } else { 5. });
            kernel
                .assemble_blocks_lower_parallel_into(&scaling, &mut lower, threads)
                .unwrap();
            for j in 0..m {
                for i in 0..m {
                    let (actual, expected) = (lower[(i, j)], reference[(i, j)]);
                    if i < j {
                        assert_eq!(actual.to_bits(), poison.to_bits(), "upper was touched");
                        continue;
                    }
                    assert!(
                        (actual - expected).abs() <= 1e-13 * expected.abs().max(1.0),
                        "threads={threads} ({i},{j}): {actual} vs {expected}"
                    );
                    if let Some(first) = &first {
                        assert_eq!(
                            actual.to_bits(),
                            first[(i, j)].to_bits(),
                            "threads={threads} ({i},{j}) differs from one thread"
                        );
                    }
                }
            }
            first.get_or_insert(lower);
        }
    }
}

/// A side-10 block with singleton and general rows, a side-4 block, a
/// side-12 block, and scalar coordinates touching many rows.
fn split_assembly_fixture() -> (BlockPsdEquality, PsdBlockDiagonal) {
    let m = 72;
    let blocks = vec![10, 1, 1, 4, 1, 12, 1, 1, 1];
    let widths: Vec<usize> = blocks.iter().map(|&n| n * (n + 1) / 2).collect();
    let offsets: Vec<usize> = widths
        .iter()
        .scan(0, |acc, &w| {
            let o = *acc;
            *acc += w;
            Some(o)
        })
        .collect();
    let ncols: usize = widths.iter().sum();
    let svec_of = |i: usize, j: usize| {
        let (r, c) = if i <= j { (i, j) } else { (j, i) };
        c * (c + 1) / 2 + r
    };
    let mut b_matrix = crate::SparseCoo {
        shape: [m, ncols],
        row: Vec::new(),
        col: Vec::new(),
        value: Vec::new(),
    };
    let mut push = |r: usize, c: usize, v: f64| {
        b_matrix.row.push(r);
        b_matrix.col.push(c);
        b_matrix.value.push(v);
    };
    for r in 0..m {
        let v = |k: usize| 0.3 + ((r * 7 + k * 5) % 11) as f64 / 9.0;
        // Large blocks: singletons on most rows, general rows on every third.
        for (b, side) in [(0usize, 10usize), (5, 12)] {
            if (r + b) % 4 == 3 {
                continue;
            }
            let (i, j) = (r % side, (r * 3 + 1 + b) % side);
            if r % 3 == 0 || i == j {
                push(r, offsets[b] + svec_of(i, i), v(1));
                push(r, offsets[b] + svec_of(i, (i + 2) % side), -v(2));
                push(
                    r,
                    offsets[b] + svec_of((i + 5) % side, (i + 5) % side),
                    v(3),
                );
            } else {
                push(r, offsets[b] + svec_of(i, j), v(4));
            }
        }
        if r % 2 == 0 {
            push(r, offsets[3] + svec_of(r % 4, (r / 2) % 4), v(5));
        }
        // Scalar coordinates: blocks 1, 2 touch most rows (dense columns).
        for (b, period) in [(1usize, 1usize), (2, 2), (4, 5), (6, 7), (7, 3), (8, 11)] {
            if r % period == 0 || (b <= 2 && r % 3 != 1) {
                push(r, offsets[b], v(b) - 0.6);
            }
        }
    }
    let form = BlockPsdEquality {
        b_matrix,
        b: vec![0.; m],
        c: vec![0.; ncols],
        scales: crate::expected_scales(&blocks, ncols).unwrap(),
        blocks: blocks.clone(),
        objective_offset: 0.,
        source_objective_sign: 1,
    };
    let mut scaling = PsdBlockDiagonal::identity(&blocks).unwrap();
    update_scaling(&mut scaling, 3);
    (form, scaling)
}

#[test]
fn batched_gather_is_bitwise_the_per_row_gather() {
    let (form, scaling) = split_assembly_fixture();
    let kernel = SparseSchur::new(&form).unwrap();
    let mut checked = 0;
    for (b, block) in kernel.blocks.iter().enumerate() {
        let rows = block.rows.len();
        if rows < 2 || block.tptr.is_empty() {
            continue;
        }
        let w = &scaling.blocks()[b];
        let mut work = RowWork::default();
        let mut batch = GatherBatch::default();
        for p0 in 0..rows {
            let count = GATHER_BATCH.min(rows - p0);
            batch.fill(block, w, p0, count, &mut work);
            for p in p0..p0 + count {
                assert!(batch.holds(p));
                general_row_values(block, w, p, RowKernel::Gemm, &mut work);
                let batched: Vec<f64> = batch.row_values(block, p).collect();
                assert_eq!(batched.len(), work.vals.len());
                for (a, e) in batched.iter().zip(&work.vals) {
                    assert_eq!(a.to_bits(), e.to_bits(), "block {b} p0 {p0} p {p}");
                }
                checked += 1;
            }
            assert!(!batch.holds(p0 + count));
        }
    }
    assert!(checked > 100, "{checked}");
}

#[test]
fn parallel_sparse_assembly_matches_dense_with_and_without_dense_columns() {
    let (form, scaling) = split_assembly_fixture();
    let kernel = SparseSchur::new(&form).unwrap();
    let m = form.b.len();
    // Large blocks with many singletons take the bucketed singleton kernel.
    assert!(
        kernel
            .blocks
            .iter()
            .any(|b| b.side > SMALL_SIDE && b.singletons.len() >= 32)
    );
    let mut dense = Matrix::zeros(m, m);
    kernel
        .assemble_blocks_lower_parallel_into(&scaling, &mut dense, 1)
        .unwrap();
    let nb = kernel.blocks.len();
    for excluded in [vec![], vec![1usize, 2]] {
        let mut exclude = vec![false; nb];
        for &b in &excluded {
            exclude[b] = true;
        }
        let col_rows = kernel.row_cooccurrence_excluding(&exclude, None).unwrap();
        let plan = kernel.sparse_plan(&exclude).unwrap();
        let mut reference: Option<Vec<f64>> = None;
        for threads in [1, 2, 5] {
            let mut solver =
                crate::schur_factor::SparseSchurSolver::try_new(m, &col_rows, MAX_SCHUR_BYTES, 1)
                    .unwrap();
            let (col_ptr, row_idx, values) = solver.pattern_and_values_mut();
            values.fill(f64::NAN);
            kernel
                .assemble_sparse_parallel(&plan, &scaling, col_ptr, row_idx, values, threads)
                .unwrap();
            // Bitwise identical for every thread count.
            match &reference {
                None => reference = Some(values.to_vec()),
                Some(r) => assert!(
                    r.iter()
                        .zip(values.iter())
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "threads={threads}"
                ),
            }
            // M_s + U U' equals the dense lower triangle.
            let mut full = Matrix::zeros(m, m);
            for j in 0..m {
                for t in col_ptr[j]..col_ptr[j + 1] {
                    full[(row_idx[t], j)] = values[t];
                }
            }
            for &b in &excluded {
                let (rows, coef) = kernel.scalar_block_column(b).unwrap();
                let g = scaling.blocks()[b][(0, 0)];
                for (p, &i) in rows.iter().enumerate() {
                    for (q, &j) in rows.iter().enumerate() {
                        if i >= j {
                            full[(i, j)] += coef[p] * coef[q] * g * g;
                        }
                    }
                }
            }
            for j in 0..m {
                for i in j..m {
                    let (a, e) = (full[(i, j)], dense[(i, j)]);
                    assert!(
                        (a - e).abs() <= 1e-12 * (1.0 + e.abs()),
                        "excluded {excluded:?} t={threads} ({i},{j}): {a} vs {e}"
                    );
                }
            }
        }
    }
    // Only scalar blocks can be split off.
    let mut bad = vec![false; nb];
    bad[0] = true;
    assert!(kernel.sparse_plan(&bad).is_err());
}

// x+/x- (proportional) orthant columns merged in `DiagPart`.

/// A side-3 block, 400 scalar coordinates in x+/x- pairs, a side-2 block.
/// Odd coordinate `k` copies `k - 1` times -1 (0.5 when `k % 8 == 1`),
/// except `k % 16 == 15`, which has the same rows but is not proportional.
/// Pairs with `(k / 2) % 20 == 0` touch most rows.
fn pair_fixture() -> (BlockPsdEquality, PsdBlockDiagonal) {
    let m = 120;
    let blocks: Vec<usize> = [vec![3], vec![1; 400], vec![2]].concat();
    let ncols: usize = blocks.iter().map(|&n| n * (n + 1) / 2).sum();
    let mut b_matrix = crate::SparseCoo {
        shape: [m, ncols],
        row: Vec::new(),
        col: Vec::new(),
        value: Vec::new(),
    };
    for col in 0..ncols {
        let scalar = (6..406).contains(&col);
        let (base, k) = if scalar {
            (6 + (col - 6) / 2 * 2, col - 6)
        } else {
            (col, 0)
        };
        for row in 0..m {
            let h = (row * 2_654_435_761 + base * 40_503 + 17) % 1_000_003 % 97;
            let cut = if scalar && (k / 2) % 20 == 0 { 80 } else { 25 };
            if h < cut {
                let mut v = (h as f64 - 12.) / 7.;
                if v == 0.0 {
                    v = 0.25;
                }
                if scalar && k % 2 == 1 {
                    v *= if k % 8 == 1 { 0.5 } else { -1.0 };
                    if k % 16 == 15
                        && row
                            == (0..m)
                                .find(|&r| {
                                    (r * 2_654_435_761 + base * 40_503 + 17) % 1_000_003 % 97 < cut
                                })
                                .unwrap()
                    {
                        v *= 1.5;
                    }
                }
                b_matrix.row.push(row);
                b_matrix.col.push(col);
                b_matrix.value.push(v);
            }
        }
    }
    let form = BlockPsdEquality {
        b_matrix,
        b: vec![0.; m],
        c: vec![0.; ncols],
        scales: crate::expected_scales(&blocks, ncols).unwrap(),
        blocks: blocks.clone(),
        objective_offset: 0.,
        source_objective_sign: 1,
    };
    let mut scaling = PsdBlockDiagonal::identity(&blocks).unwrap();
    for (b, &n) in blocks.iter().enumerate() {
        let values: Vec<_> = (0..n * n)
            .map(|t| {
                let (i, j) = (t % n, t / n);
                let off = 0.1 / (1 + i + j) as f64;
                if i == j {
                    0.4 + (b % 11) as f64 / 7. + off
                } else {
                    off
                }
            })
            .collect();
        scaling.set_block_column_major(b, &values).unwrap();
    }
    (form, scaling)
}

#[test]
fn merged_orthant_pairs_match_reference_dense_and_split() {
    if std::env::var("HF_ORTH_MERGE").as_deref() == Ok("0") {
        return;
    }
    let (form, scaling) = pair_fixture();
    let m = form.b.len();
    let kernel = SparseSchur::new(&form).unwrap();
    let diag = &kernel.diag;
    // Pairs merge (scalar k sits at block k + 1); the perturbed ones do not.
    assert_eq!(diag.block_of.len(), 400);
    for k in 0..400 {
        let merged = k % 2 == 1 && k % 16 != 15;
        assert_eq!(diag.rep[k], if merged { k - 1 } else { k }, "k={k}");
        if merged {
            let rho = if k % 8 == 1 { 0.25 } else { 1.0 };
            assert_eq!(diag.rho2[k], rho);
        }
    }
    assert_eq!(kernel.scalar_blocks().len(), 400 - 175);
    let mut reference = Matrix::zeros(m, m);
    kernel
        .assemble_blocks_into(&scaling, &mut reference)
        .unwrap();
    let close = |a: f64, e: f64| (a - e).abs() <= 1e-12 * (1.0 + e.abs());
    for threads in [1usize, 3, 8] {
        let mut lower = Matrix::zeros(m, m);
        kernel
            .assemble_blocks_lower_parallel_into(&scaling, &mut lower, threads)
            .unwrap();
        for j in 0..m {
            for i in j..m {
                assert!(
                    close(lower[(i, j)], reference[(i, j)]),
                    "threads={threads} ({i},{j}): {} vs {}",
                    lower[(i, j)],
                    reference[(i, j)]
                );
            }
        }
    }
    // Split off the three longest scalar groups as Woodbury columns
    // scaled by `scalar_g`.
    let mut scalars = kernel.scalar_blocks();
    scalars.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let split: Vec<usize> = scalars[..3].iter().map(|s| s.0).collect();
    let mut exclude = vec![false; kernel.block_count()];
    for &b in &split {
        let group = kernel.scalar_group_blocks(b);
        assert_eq!(group[0], b);
        assert_eq!(group.len(), 2, "longest columns are merged pairs");
        for q in group {
            exclude[q] = true;
        }
    }
    let col_rows = kernel.row_cooccurrence_excluding(&exclude, None).unwrap();
    let plan = kernel.sparse_plan(&exclude).unwrap();
    let mut solver =
        crate::schur_factor::SparseSchurSolver::try_new(m, &col_rows, MAX_SCHUR_BYTES, 1).unwrap();
    let (col_ptr, row_idx, values) = solver.pattern_and_values_mut();
    kernel
        .assemble_sparse_parallel(&plan, &scaling, col_ptr, row_idx, values, 3)
        .unwrap();
    let mut full = Matrix::zeros(m, m);
    for j in 0..m {
        for t in col_ptr[j]..col_ptr[j + 1] {
            full[(row_idx[t], j)] = values[t];
        }
    }
    for &b in &split {
        let (rows, coef) = kernel.scalar_block_column(b).unwrap();
        let g = kernel.scalar_g(b, |q| scaling.blocks()[q][(0, 0)]);
        for (p, &i) in rows.iter().enumerate() {
            for (q, &j) in rows.iter().enumerate() {
                if i >= j {
                    full[(i, j)] += coef[p] * coef[q] * g * g;
                }
            }
        }
    }
    for j in 0..m {
        for i in j..m {
            assert!(
                close(full[(i, j)], reference[(i, j)]),
                "split ({i},{j}): {} vs {}",
                full[(i, j)],
                reference[(i, j)]
            );
        }
    }
}
