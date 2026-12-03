//! Bitwise fingerprints of the Schur assembly on a mixed fixture: dense lower
//! triangle and sparse CSC values, at several thread counts, with and without
//! split-off scalar columns, and with an indefinite scaling (the kernels'
//! no-Cholesky fallbacks). The expected hashes were recorded on `bc87319`
//! before the `schur` module was split up; a refactor of the assembly must
//! keep every bit.
use crate::block_diagonal::PsdBlockDiagonal;
use crate::linalg::Matrix;
use crate::schur::{MAX_SCHUR_BYTES, SparseSchur};
use crate::{BlockPsdEquality, SparseCoo};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() % 2001) as f64 / 1000.0 - 1.0
    }
}

/// PSD blocks of every kernel class (per-row GEMM, Gram, pair loop,
/// `SmallPart`), runs of 1x1 coordinates with long (dense Gram) columns and
/// proportional x+/x- pairs, and isolated 1x1 blocks between PSD blocks.
fn fixture() -> BlockPsdEquality {
    let m = 420usize;
    let mut sides = vec![40usize, 20, 1, 12, 9, 1, 5, 3, 8, 2, 24, 30];
    sides.extend(std::iter::repeat_n(1, 260));
    sides.push(6);
    sides.extend(std::iter::repeat_n(1, 30));
    let widths: Vec<usize> = sides.iter().map(|&n| n * (n + 1) / 2).collect();
    let mut offsets = vec![0usize];
    for w in &widths {
        offsets.push(offsets.last().unwrap() + w);
    }
    let ncols = *offsets.last().unwrap();
    let svec = |i: usize, j: usize| {
        let (r, c) = (i.min(j), i.max(j));
        c * (c + 1) / 2 + r
    };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut entries: Vec<(usize, usize, f64)> = Vec::new();
    for r in 0..m {
        for (b, &n) in sides.iter().enumerate() {
            if n == 1 {
                continue;
            }
            let p = match n {
                40 | 30 => 70,
                24 | 20 => 45,
                _ => 30,
            };
            if rng.below(100) >= p {
                continue;
            }
            let count = match if n == 30 { rng.below(40) } else { rng.below(4) } {
                0 => 1,
                1 => 1 + rng.below(4),
                2 => 2 + rng.below(n.min(12)),
                3 => 3 + rng.below(3 * n),
                _ => 1,
            };
            for _ in 0..count {
                let (i, j) = (rng.below(n), rng.below(n));
                if count == 1 && i == j {
                    continue;
                }
                let v = rng.unit();
                entries.push((r, offsets[b] + svec(i, j), if v == 0.0 { 0.25 } else { v }));
            }
        }
    }
    // 1x1 coordinates: column lengths from 1 to ~m, some exactly
    // proportional to the previous column (a merged group).
    let mut prev: Option<Vec<(usize, f64)>> = None;
    for (b, &n) in sides.iter().enumerate() {
        if n != 1 {
            prev = None;
            continue;
        }
        let col: Vec<(usize, f64)> = match (&prev, rng.below(5)) {
            (Some(p), 0) => p.iter().map(|&(r, v)| (r, -v)).collect(),
            (Some(p), 1) => p.iter().map(|&(r, v)| (r, 0.5 * v)).collect(),
            _ => {
                let len = match rng.below(10) {
                    0..=1 => 70 + rng.below(m - 70),
                    2..=4 => 1,
                    _ => 2 + rng.below(12),
                };
                let mut rows: Vec<usize> = (0..len).map(|_| rng.below(m)).collect();
                rows.sort_unstable();
                rows.dedup();
                rows.into_iter()
                    .map(|r| (r, 0.2 + rng.unit().abs()))
                    .collect()
            }
        };
        for &(r, v) in &col {
            entries.push((r, offsets[b], v));
        }
        prev = Some(col);
    }
    // Every row gets at least one entry.
    for r in 0..m {
        entries.push((r, offsets[2], 0.5 + (r % 7) as f64 / 7.0));
    }
    entries.sort_by_key(|&(r, c, _)| (c, r));
    entries.dedup_by_key(|e| (e.0, e.1));
    let mut b_matrix = SparseCoo {
        shape: [m, ncols],
        row: Vec::new(),
        col: Vec::new(),
        value: Vec::new(),
    };
    for (r, c, v) in entries {
        b_matrix.row.push(r);
        b_matrix.col.push(c);
        b_matrix.value.push(v);
    }
    BlockPsdEquality {
        b_matrix,
        b: vec![0.0; m],
        c: vec![0.0; ncols],
        scales: crate::expected_scales(&sides, ncols).unwrap(),
        blocks: sides,
        objective_offset: 0.0,
        source_objective_sign: 1,
    }
}

/// Positive definite scalings, or with `indefinite` a symmetric scaling whose
/// blocks of side >= 2 have no Cholesky factor.
fn scaling(sides: &[usize], seed: u64, indefinite: bool) -> PsdBlockDiagonal {
    let mut rng = Rng(seed);
    let mut s = PsdBlockDiagonal::identity(sides).unwrap();
    for (b, &n) in sides.iter().enumerate() {
        let v: Vec<f64> = (0..n).map(|_| rng.unit() / (n as f64).sqrt()).collect();
        let d: Vec<f64> = (0..n).map(|_| 0.6 + rng.unit().abs()).collect();
        let values: Vec<f64> = (0..n)
            .flat_map(|j| {
                let (v, d) = (&v, &d);
                (0..n).map(move |i| {
                    let mut x = v[i] * v[j];
                    if i == j {
                        x += if indefinite && n >= 2 && i == n - 1 {
                            -3.0
                        } else {
                            d[i]
                        };
                    }
                    x
                })
            })
            .collect();
        s.set_block_column_major(b, &values).unwrap();
    }
    s
}

fn fnv(bits: impl Iterator<Item = f64>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for x in bits {
        for byte in x.to_bits().to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

fn lower_hash(out: &Matrix) -> u64 {
    let m = out.nrows();
    fnv((0..m).flat_map(|j| (j..m).map(move |i| out[(i, j)])))
}

fn dense_hash(kernel: &SparseSchur, s: &PsdBlockDiagonal, m: usize, threads: usize) -> u64 {
    let mut out = Matrix::from_fn(m, m, |i, j| if i < j { 7.0 } else { -3.0 });
    kernel
        .assemble_blocks_lower_parallel_into(s, &mut out, threads)
        .unwrap();
    lower_hash(&out)
}

#[test]
fn schur_assembly_bits_are_unchanged() {
    let form = fixture();
    let sides = form.blocks.clone();
    let m = form.b.len();
    let pd = scaling(&sides, 0x1234_5678_9abc_def1, false);
    let indef = scaling(&sides, 0x0fed_cba9_8765_4321, true);
    let mut got: Vec<(String, u64)> = Vec::new();

    let kernel = SparseSchur::new_threaded(&form, 3).unwrap();
    let mut full = Matrix::zeros(m, m);
    kernel.assemble_blocks_into(&pd, &mut full).unwrap();
    got.push(("full".into(), lower_hash(&full)));
    for threads in [1, 2, 4, 16] {
        got.push((
            format!("dense t{threads}"),
            dense_hash(&kernel, &pd, m, threads),
        ));
    }
    for threads in [1, 4] {
        got.push((
            format!("dense indefinite t{threads}"),
            dense_hash(&kernel, &indef, m, threads),
        ));
    }
    // Sparse storage, with none and with the five longest scalar columns
    // split off.
    let mut scalars = kernel.scalar_blocks();
    scalars.sort_by_key(|&(b, n)| (std::cmp::Reverse(n), b));
    let nb = sides.len();
    for k in [0usize, 5] {
        let mut exclude = vec![false; nb];
        for &(b, _) in &scalars[..k] {
            for q in kernel.scalar_group_blocks(b) {
                exclude[q] = true;
            }
        }
        let col_rows = kernel.row_cooccurrence_excluding(&exclude, None).unwrap();
        let plan = kernel.sparse_plan(&exclude).unwrap();
        for threads in [1, 3, 8] {
            for round in 0..2 {
                let mut solver = crate::schur_factor::SparseSchurSolver::try_new(
                    m,
                    &col_rows,
                    MAX_SCHUR_BYTES,
                    1,
                )
                .unwrap();
                let (col_ptr, row_idx, values) = solver.pattern_and_values_mut();
                values.fill(f64::NAN);
                kernel
                    .assemble_sparse_parallel(&plan, &pd, col_ptr, row_idx, values, threads)
                    .unwrap();
                got.push((
                    format!("sparse k{k} t{threads} r{round}"),
                    fnv(values.iter().copied()),
                ));
            }
        }
    }
    // After setup the block-KKT backend releases the fast blocks' entries.
    let mut released = SparseSchur::new_threaded(&form, 1).unwrap();
    released.release_fast_block_entries();
    for threads in [1, 4] {
        got.push((
            format!("dense released t{threads}"),
            dense_hash(&released, &pd, m, threads),
        ));
    }

    // `HF_ASM_KERNEL=rows|gram` sends every eligible block through one
    // kernel family; the test is run once per setting.
    let expected = match std::env::var("HF_ASM_KERNEL").as_deref() {
        Ok("rows") => ROWS,
        Ok("gram") => GRAM,
        _ => AUTO,
    };
    assert_eq!(got.len(), expected.len());
    for ((name, h), (en, eh)) in got.iter().zip(expected) {
        assert_eq!(name, en);
        assert_eq!(*h, *eh, "{name}: 0x{h:016x} != 0x{eh:016x}");
    }
}

const AUTO: &[(&str, u64)] = &[
    ("full", 0xef3c3f194e7cdaa5),
    ("dense t1", 0xe4d6a1e799faaafc),
    ("dense t2", 0xe4d6a1e799faaafc),
    ("dense t4", 0xe4d6a1e799faaafc),
    ("dense t16", 0xe4d6a1e799faaafc),
    ("dense indefinite t1", 0x27b087a3dbdeeff0),
    ("dense indefinite t4", 0x27b087a3dbdeeff0),
    ("sparse k0 t1 r0", 0x58f023121e57271c),
    ("sparse k0 t1 r1", 0x58f023121e57271c),
    ("sparse k0 t3 r0", 0x58f023121e57271c),
    ("sparse k0 t3 r1", 0x58f023121e57271c),
    ("sparse k0 t8 r0", 0x58f023121e57271c),
    ("sparse k0 t8 r1", 0x58f023121e57271c),
    ("sparse k5 t1 r0", 0x697e068f7b538a5a),
    ("sparse k5 t1 r1", 0x697e068f7b538a5a),
    ("sparse k5 t3 r0", 0x697e068f7b538a5a),
    ("sparse k5 t3 r1", 0x697e068f7b538a5a),
    ("sparse k5 t8 r0", 0x697e068f7b538a5a),
    ("sparse k5 t8 r1", 0x697e068f7b538a5a),
    ("dense released t1", 0xe4d6a1e799faaafc),
    ("dense released t4", 0xe4d6a1e799faaafc),
];
const ROWS: &[(&str, u64)] = &[
    ("full", 0xef3c3f194e7cdaa5),
    ("dense t1", 0xefed36c298c0bcc6),
    ("dense t2", 0xefed36c298c0bcc6),
    ("dense t4", 0xefed36c298c0bcc6),
    ("dense t16", 0xefed36c298c0bcc6),
    ("dense indefinite t1", 0x27b087a3dbdeeff0),
    ("dense indefinite t4", 0x27b087a3dbdeeff0),
    ("sparse k0 t1 r0", 0xc7be26628b977d24),
    ("sparse k0 t1 r1", 0xc7be26628b977d24),
    ("sparse k0 t3 r0", 0xc7be26628b977d24),
    ("sparse k0 t3 r1", 0xc7be26628b977d24),
    ("sparse k0 t8 r0", 0xc7be26628b977d24),
    ("sparse k0 t8 r1", 0xc7be26628b977d24),
    ("sparse k5 t1 r0", 0x90fb15ca05113adc),
    ("sparse k5 t1 r1", 0x90fb15ca05113adc),
    ("sparse k5 t3 r0", 0x90fb15ca05113adc),
    ("sparse k5 t3 r1", 0x90fb15ca05113adc),
    ("sparse k5 t8 r0", 0x90fb15ca05113adc),
    ("sparse k5 t8 r1", 0x90fb15ca05113adc),
    ("dense released t1", 0xefed36c298c0bcc6),
    ("dense released t4", 0xefed36c298c0bcc6),
];
const GRAM: &[(&str, u64)] = &[
    ("full", 0xef3c3f194e7cdaa5),
    ("dense t1", 0x6782617c935f8c30),
    ("dense t2", 0x6782617c935f8c30),
    ("dense t4", 0x6782617c935f8c30),
    ("dense t16", 0x6782617c935f8c30),
    ("dense indefinite t1", 0x27b087a3dbdeeff0),
    ("dense indefinite t4", 0x27b087a3dbdeeff0),
    ("sparse k0 t1 r0", 0x1854dc147538b769),
    ("sparse k0 t1 r1", 0x1854dc147538b769),
    ("sparse k0 t3 r0", 0x1854dc147538b769),
    ("sparse k0 t3 r1", 0x1854dc147538b769),
    ("sparse k0 t8 r0", 0x1854dc147538b769),
    ("sparse k0 t8 r1", 0x1854dc147538b769),
    ("sparse k5 t1 r0", 0xfaa1305ed1fcd2d6),
    ("sparse k5 t1 r1", 0xfaa1305ed1fcd2d6),
    ("sparse k5 t3 r0", 0xfaa1305ed1fcd2d6),
    ("sparse k5 t3 r1", 0xfaa1305ed1fcd2d6),
    ("sparse k5 t8 r0", 0xfaa1305ed1fcd2d6),
    ("sparse k5 t8 r1", 0xfaa1305ed1fcd2d6),
    ("dense released t1", 0x6782617c935f8c30),
    ("dense released t4", 0x6782617c935f8c30),
];
