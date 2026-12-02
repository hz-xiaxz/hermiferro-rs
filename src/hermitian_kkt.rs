//! Gram KKT elimination with implicit real and Hermitian PSD congruences.
use crate::ipm::{
    CompositeCone, ConeBlock, ConeSpec, CscMatrix, IpmSettings, KktSolver, LinearSolverInfo,
    ProblemData,
};
use crate::linalg::{Matrix, SpdFactor as SchurFactor};
use crate::schur::MAX_SCHUR_BYTES;
use crate::schur_factor::{
    SPARSE_DENSITY_DENOMINATOR, SPARSE_DENSITY_NUMERATOR, SparseSchurSolver,
    lower_cooccurrence_from_blocks,
};
use crate::structured_kkt::{SchurBackend, StructuredKkt};
use crate::{Error, Result, finite};
use colmat::{
    Accum, MatMut, MatRef, Par,
    linalg::matmul::triangular::{BlockStructure, matmul as triangular_matmul},
};
use num_complex::Complex64;
use std::{
    collections::{BTreeMap, btree_map::Entry},
    f64::consts::{FRAC_1_SQRT_2, SQRT_2},
    ops::Range,
};

#[derive(Clone, Copy)]
enum BlockKind {
    Real(usize),
    Hermitian(usize),
    Orthant,
    SecondOrder(usize),
}

struct BlockSpec {
    kind: BlockKind,
    range: Range<usize>,
}

#[derive(Clone, Copy)]
pub(crate) struct Coefficient {
    pub(crate) row: usize,
    pub(crate) column: usize,
    pub(crate) value: f64,
}

pub(crate) struct Layout {
    n: usize,
    eq: usize,
    blocks: Vec<BlockSpec>,
    pub(crate) d: Vec<f64>,
    // F = E D^-1 in column order.
    pub(crate) f: Vec<Coefficient>,
    pub(crate) overlapping_equalities: bool,
    // Original coefficients in E for equality rows with one nonzero.
    singleton_equalities: Vec<Coefficient>,
}

impl Layout {
    pub(crate) fn new(a: &CscMatrix, cones: &[ConeSpec]) -> Result<Self> {
        let mut eq = 0;
        let mut n = 0usize;
        let mut blocks = Vec::new();
        for (index, cone) in cones.iter().enumerate() {
            let (kind, width) = match *cone {
                ConeSpec::Zero(m) if index == 0 => {
                    eq = m;
                    continue;
                }
                ConeSpec::RealPsd(side) if side > 0 => {
                    (BlockKind::Real(side), crate::psd_width(side)?)
                }
                ConeSpec::HermitianPsd(side) if side > 0 => {
                    let width = side
                        .checked_mul(side)
                        .ok_or_else(|| Error::new("Hermitian Schur cone dimension overflow"))?;
                    (BlockKind::Hermitian(side), width)
                }
                ConeSpec::Nonnegative(m) => (BlockKind::Orthant, m),
                ConeSpec::SecondOrder(d) if d > 0 => (BlockKind::SecondOrder(d), d),
                _ => {
                    return Err(Error::new(
                        "Hermitian Schur requires equality and PSD/SOC/diagonal cones",
                    ));
                }
            };
            let end = n
                .checked_add(width)
                .ok_or_else(|| Error::new("Hermitian Schur cone dimension overflow"))?;
            blocks.push(BlockSpec {
                kind,
                range: n..end,
            });
            n = end;
        }
        if n == 0 || a.n != n || eq.checked_add(n) != Some(a.m) {
            return Err(Error::new(
                "Hermitian Schur requires one variable per cone coordinate",
            ));
        }
        let mut d = vec![0.0; a.n];
        let mut counts = vec![0usize; eq];
        let mut f = Vec::new();
        let mut overlapping_equalities = false;
        for (column, diagonal) in d.iter_mut().enumerate() {
            let first = f.len();
            for k in a.colptr[column]..a.colptr[column + 1] {
                let row = a.rowval[k];
                let value = a.nzval[k];
                if !value.is_finite() {
                    return Err(Error::new("nonfinite Hermitian Schur data"));
                }
                if value == 0.0 {
                    continue;
                }
                if row < eq {
                    overlapping_equalities |= f.len() != first;
                    counts[row] += 1;
                    f.push(Coefficient { row, column, value });
                } else if row == eq + column && *diagonal == 0.0 && value < 0.0 {
                    *diagonal = -value;
                } else {
                    return Err(Error::new(
                        "Hermitian Schur requires an exact negative diagonal cone selector",
                    ));
                }
            }
            if *diagonal == 0.0 {
                return Err(Error::new("Hermitian Schur cone selector omits a variable"));
            }
        }
        if counts.contains(&0) {
            return Err(Error::new("Hermitian Schur equality support is empty"));
        }
        let mut singleton_equalities = Vec::new();
        for term in &mut f {
            if counts[term.row] == 1 {
                singleton_equalities.push(*term);
            }
            term.value /= d[term.column];
            if !term.value.is_finite() {
                return Err(Error::new("nonfinite scaled Hermitian Schur constraint"));
            }
        }
        Ok(Self {
            n,
            eq,
            blocks,
            d,
            f,
            overlapping_equalities,
            singleton_equalities,
        })
    }

    pub(crate) fn f_mul(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for term in &self.f {
            out[term.row] += term.value * x[term.column];
        }
    }

    pub(crate) fn ft_mul(&self, y: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        if self.overlapping_equalities {
            for term in &self.f {
                out[term.column] += term.value * y[term.row];
            }
        } else {
            for term in &self.f {
                out[term.column] = term.value * y[term.row];
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Coordinate {
    Diagonal(usize),
    Real(usize, usize),
    Imaginary(usize, usize),
}

impl Coordinate {
    #[inline]
    fn indices(self) -> (usize, usize) {
        match self {
            Self::Diagonal(i) => (i, i),
            Self::Real(i, j) | Self::Imaginary(i, j) => (i, j),
        }
    }

    fn write(self, n: usize, x: &mut [Complex64], value: f64) {
        match self {
            Self::Diagonal(i) => x[i + i * n] = Complex64::new(value, 0.0),
            Self::Real(i, j) => {
                let value = FRAC_1_SQRT_2 * value;
                x[i + j * n] = Complex64::new(value, 0.0);
                x[j + i * n] = Complex64::new(value, 0.0);
            }
            Self::Imaginary(i, j) => {
                let value = FRAC_1_SQRT_2 * value;
                x[i + j * n].im = value;
                x[j + i * n].im = -value;
            }
        }
    }

    #[inline]
    fn pack(self, value: Complex64) -> f64 {
        match self {
            Self::Diagonal(_) => value.re,
            Self::Real(_, _) => SQRT_2 * value.re,
            Self::Imaginary(_, _) => SQRT_2 * value.im,
        }
    }
}

struct EqualitySupport {
    row: usize,
    entries: Vec<(Coordinate, f64)>,
}

struct PhaseEntry {
    row: usize,
    i: usize,
    j: usize,
    coefficient: f64,
}

enum SchurTarget<'a> {
    Dense(&'a mut Matrix),
    Sparse(crate::schur_factor::SparseColumns<'a>),
    Columns {
        first: usize,
        columns: MatMut<'a, f64>,
    },
}

impl SchurTarget<'_> {
    #[inline]
    fn with_col(&mut self, col: usize, f: impl FnOnce(&mut [f64])) {
        match self {
            Self::Dense(matrix) => f(matrix.col_as_slice_mut(col)),
            Self::Sparse(sparse) => sparse.with_col(col, f),
            Self::Columns { first, columns } => {
                if let Some(j) = col.checked_sub(*first).filter(|&j| j < columns.ncols()) {
                    f(columns
                        .as_mut()
                        .col_mut(j)
                        .try_as_col_major_mut()
                        .unwrap()
                        .as_slice_mut());
                }
            }
        }
    }

    #[inline]
    fn add_diag(&mut self, row: usize, value: f64) {
        match self {
            Self::Sparse(panel) => panel.add_diag(row, value),
            _ => self.with_col(row, |column| column[row] += value),
        }
    }
}

struct PhaseRows {
    real: Vec<PhaseEntry>,
    imaginary: Vec<PhaseEntry>,
}

impl PhaseRows {
    fn from_supports(supports: &[EqualitySupport]) -> Option<Self> {
        let mut real = Vec::new();
        let mut imaginary = Vec::new();
        for support in supports {
            let &[(coordinate, coefficient)] = support.entries.as_slice() else {
                return None;
            };
            let (phase, i, j) = match coordinate {
                Coordinate::Real(i, j) => (&mut real, i, j),
                Coordinate::Imaginary(i, j) => (&mut imaginary, i, j),
                Coordinate::Diagonal(_) => return None,
            };
            phase.push(PhaseEntry {
                row: support.row,
                i,
                j,
                coefficient,
            });
        }
        Some(Self { real, imaginary })
    }

    fn add_to_schur(&self, n: usize, g: &[Complex64], target: &mut SchurTarget<'_>) {
        for source in &self.real {
            let products = PhaseColumn::new(n, g, source);
            target.with_col(source.row, |column| {
                products.add::<false, false>(&self.real, column);
                products.add::<true, false>(&self.imaginary, column);
            });
        }
        for source in &self.imaginary {
            let products = PhaseColumn::new(n, g, source);
            target.with_col(source.row, |column| {
                products.add::<false, true>(&self.real, column);
                products.add::<true, true>(&self.imaginary, column);
            });
        }
    }
}

struct PhaseColumn<'a> {
    n: usize,
    g: &'a [Complex64],
    source: &'a PhaseEntry,
    g_k: &'a [Complex64],
    g_l: &'a [Complex64],
}

impl<'a> PhaseColumn<'a> {
    fn new(n: usize, g: &'a [Complex64], source: &'a PhaseEntry) -> Self {
        let k = source.i * n;
        let l = source.j * n;
        Self {
            n,
            g,
            source,
            g_k: &g[k..k + n],
            g_l: &g[l..l + n],
        }
    }

    fn add<const TARGET_IMAG: bool, const SOURCE_IMAG: bool>(
        &self,
        targets: &[PhaseEntry],
        column: &mut [f64],
    ) {
        let start = targets.partition_point(|target| target.row < self.source.row);
        for target in &targets[start..] {
            let (i, j) = (target.i, target.j);
            let p_left = self.g_k[i];
            let p_right = self.g[self.source.j + j * self.n];
            let q_left = self.g_l[i];
            let q_right = self.g[self.source.i + j * self.n];
            let component = if TARGET_IMAG == SOURCE_IMAG {
                let p = p_left.re * p_right.re - p_left.im * p_right.im;
                let q = q_left.re * q_right.re - q_left.im * q_right.im;
                if TARGET_IMAG { p - q } else { p + q }
            } else {
                let p = p_left.re * p_right.im + p_left.im * p_right.re;
                let q = q_left.re * q_right.im + q_left.im * q_right.re;
                if TARGET_IMAG { p + q } else { -(p - q) }
            };
            // Keep the sparse path's hvec rounding and its initial +0 sum.
            let value = SQRT_2 * (FRAC_1_SQRT_2 * component);
            let entry = 0.0 + (target.coefficient * self.source.coefficient) * value;
            column[target.row] += entry;
        }
    }
}

const MAX_ACTIVE_HESSIAN_DIM: usize = 512;

/// Reusable scratch buffers for block Schur assembly across all PSD blocks.
#[derive(Default)]
struct SchurWork {
    h_buf: Vec<f64>,
    y_buf: Vec<f64>,
    g_real_full: Vec<f64>,
    g_f64: Vec<f64>,
    t_f64: Vec<f64>,
    w_f64: Vec<f64>,
    g_c64: Vec<Complex64>,
    t_c64: Vec<Complex64>,
    w_c64: Vec<Complex64>,
}

/// Active-coordinate Hessian assembly: form the small symmetric d×d congruence
/// matrix H on the active block coordinates, then accumulate F (H Fᵀ).
struct ActiveHessianPlan {
    active: Vec<Coordinate>,
    rows: Vec<usize>,
    offsets: Vec<usize>,
    local_idx: Vec<usize>,
    coefs: Vec<f64>,
}

impl ActiveHessianPlan {
    fn from_supports(supports: &[EqualitySupport], side: usize, pair_evals: usize) -> Option<Self> {
        if side <= 1 || supports.is_empty() {
            return None;
        }
        let mut coord_to_local: BTreeMap<(u8, usize, usize), usize> = BTreeMap::new();
        let mut active = Vec::new();
        let total_entries: usize = supports.iter().map(|s| s.entries.len()).sum();
        let mut rows = Vec::with_capacity(supports.len());
        let mut offsets = Vec::with_capacity(supports.len() + 1);
        let mut local_idx = Vec::with_capacity(total_entries);
        let mut coefs = Vec::with_capacity(total_entries);
        offsets.push(0);
        for support in supports {
            rows.push(support.row);
            for &(coord, coef) in &support.entries {
                let key = match coord {
                    Coordinate::Diagonal(i) => (0, i, i),
                    Coordinate::Real(i, j) => (1, i, j),
                    Coordinate::Imaginary(i, j) => (2, i, j),
                };
                let idx = match coord_to_local.entry(key) {
                    Entry::Occupied(entry) => *entry.get(),
                    Entry::Vacant(entry) => {
                        let next = active.len();
                        if next >= MAX_ACTIVE_HESSIAN_DIM {
                            return None;
                        }
                        active.push(coord);
                        *entry.insert(next)
                    }
                };
                local_idx.push(idx);
                coefs.push(coef);
            }
            offsets.push(local_idx.len());
        }
        let d = active.len();
        let h_entries = d * (d + 1) / 2;
        if h_entries.saturating_mul(2) >= pair_evals {
            return None;
        }
        Some(Self {
            active,
            rows,
            offsets,
            local_idx,
            coefs,
        })
    }
}

/// Expanded sparse matrix row term for computing T_q = A_q G.
#[derive(Clone, Copy)]
struct MatrixRowTerm {
    local_row: usize,
    col: usize,
    coef: f64,
    imag: bool,
}

/// Matrix-space FKN Formula-3 assembly: for each row q, form W_q = G (A_q G)
/// via a skinny triangular GEMM and dot sparsely with target rows p >= q.
struct MatrixSpacePlan {
    rows: Vec<usize>,
    // Per-row touched matrix indices for complex G (union of real & imag rows).
    touched_offsets: Vec<usize>,
    touched_rows: Vec<usize>,
    term_offsets: Vec<usize>,
    terms: Vec<MatrixRowTerm>,
    // Separate real/imag touched rows & terms for the decoupled real-G fast path.
    real_touched_offsets: Vec<usize>,
    real_touched_rows: Vec<usize>,
    real_term_offsets: Vec<usize>,
    real_terms: Vec<(usize, usize, f64)>,
    imag_touched_offsets: Vec<usize>,
    imag_touched_rows: Vec<usize>,
    imag_term_offsets: Vec<usize>,
    imag_terms: Vec<(usize, usize, f64)>,
    // Pre-scaled target entries for <A_p, W_q>: (upper_flat_idx, scaled_coef).
    real_target_offsets: Vec<usize>,
    real_targets: Vec<(usize, f64)>,
    imag_target_offsets: Vec<usize>,
    imag_targets: Vec<(usize, f64)>,
}

impl MatrixSpacePlan {
    fn from_supports(supports: &[EqualitySupport], side: usize, pair_evals: usize) -> Option<Self> {
        if side < 16 || supports.len() < 32 {
            return None;
        }
        let mut rows = Vec::with_capacity(supports.len());
        let mut touched_offsets = Vec::with_capacity(supports.len() + 1);
        let mut touched_rows = Vec::new();
        let mut term_offsets = Vec::with_capacity(supports.len() + 1);
        let mut terms = Vec::new();

        let mut real_touched_offsets = Vec::with_capacity(supports.len() + 1);
        let mut real_touched_rows = Vec::new();
        let mut real_term_offsets = Vec::with_capacity(supports.len() + 1);
        let mut real_terms = Vec::new();

        let mut imag_touched_offsets = Vec::with_capacity(supports.len() + 1);
        let mut imag_touched_rows = Vec::new();
        let mut imag_term_offsets = Vec::with_capacity(supports.len() + 1);
        let mut imag_terms = Vec::new();

        let mut real_target_offsets = Vec::with_capacity(supports.len() + 1);
        let mut real_targets = Vec::new();
        let mut imag_target_offsets = Vec::with_capacity(supports.len() + 1);
        let mut imag_targets = Vec::new();

        touched_offsets.push(0);
        term_offsets.push(0);
        real_touched_offsets.push(0);
        real_term_offsets.push(0);
        imag_touched_offsets.push(0);
        imag_term_offsets.push(0);
        real_target_offsets.push(0);
        imag_target_offsets.push(0);

        let mut scratch_all = Vec::new();
        let mut scratch_re = Vec::new();
        let mut scratch_im = Vec::new();
        let mut row_map = vec![usize::MAX; side];

        for support in supports {
            rows.push(support.row);
            scratch_all.clear();
            scratch_re.clear();
            scratch_im.clear();
            for &(coord, coef) in &support.entries {
                match coord {
                    Coordinate::Diagonal(i) => {
                        scratch_all.push(i);
                        scratch_re.push(i);
                        real_targets.push((i + i * side, coef));
                    }
                    Coordinate::Real(i, j) => {
                        scratch_all.push(i);
                        scratch_all.push(j);
                        scratch_re.push(i);
                        scratch_re.push(j);
                        real_targets.push((i + j * side, SQRT_2 * coef));
                    }
                    Coordinate::Imaginary(i, j) => {
                        scratch_all.push(i);
                        scratch_all.push(j);
                        scratch_im.push(i);
                        scratch_im.push(j);
                        imag_targets.push((i + j * side, SQRT_2 * coef));
                    }
                }
            }
            real_target_offsets.push(real_targets.len());
            imag_target_offsets.push(imag_targets.len());

            // Union touched rows for complex G.
            scratch_all.sort_unstable();
            scratch_all.dedup();
            for (local, &r) in scratch_all.iter().enumerate() {
                row_map[r] = local;
            }
            touched_rows.extend_from_slice(&scratch_all);
            touched_offsets.push(touched_rows.len());
            for &(coord, coef) in &support.entries {
                match coord {
                    Coordinate::Diagonal(i) => terms.push(MatrixRowTerm {
                        local_row: row_map[i],
                        col: i,
                        coef,
                        imag: false,
                    }),
                    Coordinate::Real(i, j) => {
                        let s = FRAC_1_SQRT_2 * coef;
                        terms.push(MatrixRowTerm {
                            local_row: row_map[i],
                            col: j,
                            coef: s,
                            imag: false,
                        });
                        terms.push(MatrixRowTerm {
                            local_row: row_map[j],
                            col: i,
                            coef: s,
                            imag: false,
                        });
                    }
                    Coordinate::Imaginary(i, j) => {
                        let s = FRAC_1_SQRT_2 * coef;
                        terms.push(MatrixRowTerm {
                            local_row: row_map[i],
                            col: j,
                            coef: s,
                            imag: true,
                        });
                        terms.push(MatrixRowTerm {
                            local_row: row_map[j],
                            col: i,
                            coef: -s,
                            imag: true,
                        });
                    }
                }
            }
            term_offsets.push(terms.len());
            for &r in &scratch_all {
                row_map[r] = usize::MAX;
            }

            // Real-only touched rows for decoupled real-G fast path.
            scratch_re.sort_unstable();
            scratch_re.dedup();
            for (local, &r) in scratch_re.iter().enumerate() {
                row_map[r] = local;
            }
            real_touched_rows.extend_from_slice(&scratch_re);
            real_touched_offsets.push(real_touched_rows.len());
            for &(coord, coef) in &support.entries {
                match coord {
                    Coordinate::Diagonal(i) => real_terms.push((row_map[i], i, coef)),
                    Coordinate::Real(i, j) => {
                        let s = FRAC_1_SQRT_2 * coef;
                        real_terms.push((row_map[i], j, s));
                        real_terms.push((row_map[j], i, s));
                    }
                    Coordinate::Imaginary(_, _) => {}
                }
            }
            real_term_offsets.push(real_terms.len());
            for &r in &scratch_re {
                row_map[r] = usize::MAX;
            }

            // Imaginary-only touched rows for decoupled real-G fast path.
            scratch_im.sort_unstable();
            scratch_im.dedup();
            for (local, &r) in scratch_im.iter().enumerate() {
                row_map[r] = local;
            }
            imag_touched_rows.extend_from_slice(&scratch_im);
            imag_touched_offsets.push(imag_touched_rows.len());
            for &(coord, coef) in &support.entries {
                if let Coordinate::Imaginary(i, j) = coord {
                    let s = FRAC_1_SQRT_2 * coef;
                    imag_terms.push((row_map[i], j, s));
                    imag_terms.push((row_map[j], i, -s));
                }
            }
            imag_term_offsets.push(imag_terms.len());
            for &r in &scratch_im {
                row_map[r] = usize::MAX;
            }
        }

        // Only engage matrix-space assembly when BLAS-3 triangular GEMM beats
        // direct scalar pairwise evaluation (dense multi-entry blocks).
        let total_mq = touched_rows.len();
        let tri = side * (side + 1) / 2;
        let matrix_work = total_mq.saturating_mul(tri);
        if matrix_work >= pair_evals.saturating_mul(4) {
            return None;
        }
        Some(Self {
            rows,
            touched_offsets,
            touched_rows,
            term_offsets,
            terms,
            real_touched_offsets,
            real_touched_rows,
            real_term_offsets,
            real_terms,
            imag_touched_offsets,
            imag_touched_rows,
            imag_term_offsets,
            imag_terms,
            real_target_offsets,
            real_targets,
            imag_target_offsets,
            imag_targets,
        })
    }
}

/// Compact 16-byte target entry for branchless sparse Schur accumulation.
#[derive(Clone, Copy)]
struct SparseTarget {
    coef: f64,
    row: u32,
    i: u16,
    j: u16,
}

/// Pre-scaled source entry `(kind, k, l, b_scaled)` where `kind`: 0 = Diagonal,
/// 1 = Real, 2 = Imaginary; `b_scaled` absorbs `FRAC_1_SQRT_2` for off-diagonals.
#[derive(Clone, Copy)]
struct SparseSource {
    coef: f64,
    k: u16,
    l: u16,
    kind: u8,
}

/// Flattened, phase-split sparse Schur plan. Keeping `source` outer hoists the
/// two columns `G[:, k]` and `G[:, l]` into L1 cache and eliminates enum
/// branching in the inner target loops.
struct SparsePlan {
    rows: Vec<usize>,
    source_offsets: Vec<usize>,
    sources: Vec<SparseSource>,
    re_offsets: Vec<usize>,
    re_entries: Vec<SparseTarget>,
    im_offsets: Vec<usize>,
    im_entries: Vec<SparseTarget>,
}

impl SparsePlan {
    fn from_supports(supports: &[EqualitySupport], side: usize) -> Option<Self> {
        if u16::try_from(side).is_err() {
            return None;
        }
        let mut rows = Vec::with_capacity(supports.len());
        let mut source_offsets = Vec::with_capacity(supports.len() + 1);
        let mut sources = Vec::new();
        let mut re_offsets = Vec::with_capacity(supports.len() + 1);
        let mut re_entries = Vec::new();
        let mut im_offsets = Vec::with_capacity(supports.len() + 1);
        let mut im_entries = Vec::new();
        source_offsets.push(0);
        re_offsets.push(0);
        im_offsets.push(0);
        for support in supports {
            let row = u32::try_from(support.row).ok()?;
            rows.push(support.row);
            for &(coord, coef) in &support.entries {
                match coord {
                    Coordinate::Diagonal(i) => {
                        let i16 = i as u16;
                        sources.push(SparseSource {
                            coef,
                            k: i16,
                            l: i16,
                            kind: 0,
                        });
                        re_entries.push(SparseTarget {
                            coef,
                            row,
                            i: i16,
                            j: i16,
                        });
                    }
                    Coordinate::Real(i, j) => {
                        let (i16, j16) = (i as u16, j as u16);
                        sources.push(SparseSource {
                            coef: FRAC_1_SQRT_2 * coef,
                            k: i16,
                            l: j16,
                            kind: 1,
                        });
                        re_entries.push(SparseTarget {
                            coef: SQRT_2 * coef,
                            row,
                            i: i16,
                            j: j16,
                        });
                    }
                    Coordinate::Imaginary(i, j) => {
                        let (i16, j16) = (i as u16, j as u16);
                        sources.push(SparseSource {
                            coef: FRAC_1_SQRT_2 * coef,
                            k: i16,
                            l: j16,
                            kind: 2,
                        });
                        im_entries.push(SparseTarget {
                            coef: SQRT_2 * coef,
                            row,
                            i: i16,
                            j: j16,
                        });
                    }
                }
            }
            source_offsets.push(sources.len());
            re_offsets.push(re_entries.len());
            im_offsets.push(im_entries.len());
        }
        Some(Self {
            rows,
            source_offsets,
            sources,
            re_offsets,
            re_entries,
            im_offsets,
            im_entries,
        })
    }
}

enum SchurAssembly {
    Scalar(Vec<(usize, f64)>),
    Sparse(Vec<EqualitySupport>),
    SparsePlan(SparsePlan),
    Singleton(PhaseRows),
    ActiveHessian(ActiveHessianPlan),
    MatrixSpace(Box<MatrixSpacePlan>),
}

struct PsdBlock {
    side: usize,
    coordinates: Vec<Coordinate>,
    assembly: SchurAssembly,
    g: Vec<Complex64>,
    r: Vec<Complex64>,
    has_r: bool,
    is_real_g: bool,
}

impl PsdBlock {
    fn new(n: usize, hermitian: bool, spec: &BlockSpec, terms: &[Coefficient]) -> Result<Self> {
        let area = n
            .checked_mul(n)
            .filter(|&size| size <= isize::MAX as usize / size_of::<Complex64>())
            .ok_or_else(|| Error::new("Hermitian Schur scaling allocation overflow"))?;
        let mut coordinates = Vec::with_capacity(spec.range.len());
        for j in 0..n {
            for i in 0..j {
                coordinates.push(Coordinate::Real(i, j));
                if hermitian {
                    coordinates.push(Coordinate::Imaginary(i, j));
                }
            }
            coordinates.push(Coordinate::Diagonal(j));
        }
        let mut terms = terms.to_vec();
        terms.sort_unstable_by_key(|term| (term.row, term.column));
        let supports: Vec<_> = terms
            .chunk_by(|left, right| left.row == right.row)
            .map(|row| EqualitySupport {
                row: row[0].row,
                entries: row
                    .iter()
                    .map(|term| (coordinates[term.column - spec.range.start], term.value))
                    .collect(),
            })
            .collect();
        let assembly = if n == 1 {
            let scalar_rows = supports
                .into_iter()
                .map(|support| {
                    let sum: f64 = support.entries.iter().map(|&(_, c)| c).sum();
                    (support.row, sum)
                })
                .collect();
            SchurAssembly::Scalar(scalar_rows)
        } else if hermitian && let Some(rows) = PhaseRows::from_supports(&supports) {
            SchurAssembly::Singleton(rows)
        } else {
            let total_entries: usize = supports.iter().map(|s| s.entries.len()).sum();
            let sum_sq: usize = supports
                .iter()
                .map(|s| s.entries.len().saturating_mul(s.entries.len()))
                .sum();
            let pair_evals = total_entries
                .saturating_mul(total_entries)
                .saturating_add(sum_sq)
                / 2;
            if let Some(plan) = ActiveHessianPlan::from_supports(&supports, n, pair_evals) {
                SchurAssembly::ActiveHessian(plan)
            } else if let Some(plan) = MatrixSpacePlan::from_supports(&supports, n, pair_evals) {
                SchurAssembly::MatrixSpace(Box::new(plan))
            } else if let Some(plan) = SparsePlan::from_supports(&supports, n) {
                SchurAssembly::SparsePlan(plan)
            } else {
                SchurAssembly::Sparse(supports)
            }
        };
        Ok(Self {
            side: n,
            coordinates,
            assembly,
            g: vec![Complex64::default(); area],
            r: vec![Complex64::default(); area],
            has_r: false,
            is_real_g: true,
        })
    }

    fn set_scaling_factor(
        &mut self,
        values: impl ExactSizeIterator<Item = Complex64>,
        ill_conditioned: bool,
    ) -> Result<()> {
        if values.len() != self.r.len() {
            return Err(Error::new("changed PSD scaling factor dimensions"));
        }
        for (dest, value) in self.r.iter_mut().zip(values) {
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err(Error::new("nonfinite PSD scaling factor"));
            }
            *dest = value;
        }
        self.has_r = ill_conditioned && self.side > 1;
        Ok(())
    }

    fn set_scaling(&mut self, values: impl ExactSizeIterator<Item = Complex64>) -> Result<()> {
        if values.len() != self.g.len() {
            return Err(Error::new("changed PSD scaling dimensions"));
        }
        let mut is_real = true;
        for (dest, value) in self.g.iter_mut().zip(values) {
            if !value.re.is_finite() || !value.im.is_finite() {
                return Err(Error::new("nonfinite PSD scaling"));
            }
            if value.im != 0.0 {
                is_real = false;
            }
            *dest = value;
        }
        let n = self.side;
        for j in 0..n {
            for i in 0..=j {
                let a = self.g[i + j * n];
                let b = self.g[j + i * n].conj();
                let scale = 1.0_f64
                    .max(a.re.abs())
                    .max(a.im.abs())
                    .max(b.re.abs())
                    .max(b.im.abs());
                if (a.re - b.re).abs().max((a.im - b.im).abs()) > 64.0 * f64::EPSILON * scale {
                    return Err(Error::new("PSD congruence scaling must be Hermitian"));
                }
            }
        }
        self.has_r = false;
        self.is_real_g = is_real;
        Ok(())
    }

    // Fast component-only evaluation of <U, G V G> exploiting Hermitian symmetry
    // G[l, j] = conj(G[j, l]) for contiguous column reads and avoiding unused parts.
    #[inline(always)]
    fn scaling_entry_fast(&self, target: Coordinate, source: Coordinate) -> f64 {
        let n = self.side;
        let (i, j) = target.indices();
        let (k, l) = source.indices();
        let gk = &self.g[k * n..(k + 1) * n];
        let gl = &self.g[l * n..(l + 1) * n];
        // first = G[i, k] * G[l, j] = gk[i] * conj(gl[j])
        let a = gk[i];
        let b = gl[j];
        let target_imag = matches!(target, Coordinate::Imaginary(_, _));
        let raw = match source {
            Coordinate::Diagonal(_) => {
                if target_imag {
                    a.im * b.re - a.re * b.im
                } else {
                    a.re * b.re + a.im * b.im
                }
            }
            Coordinate::Real(_, _) => {
                // second = G[i, l] * G[k, j] = gl[i] * conj(gk[j])
                let c = gl[i];
                let d = gk[j];
                let part = if target_imag {
                    (a.im * b.re - a.re * b.im) + (c.im * d.re - c.re * d.im)
                } else {
                    (a.re * b.re + a.im * b.im) + (c.re * d.re + c.im * d.im)
                };
                FRAC_1_SQRT_2 * part
            }
            Coordinate::Imaginary(_, _) => {
                let c = gl[i];
                let d = gk[j];
                let part = if target_imag {
                    // Im(i * (first - second)) = Re(first - second)
                    (a.re * b.re + a.im * b.im) - (c.re * d.re + c.im * d.im)
                } else {
                    // Re(i * (first - second)) = -Im(first - second)
                    -((a.im * b.re - a.re * b.im) - (c.im * d.re - c.re * d.im))
                };
                FRAC_1_SQRT_2 * part
            }
        };
        match target {
            Coordinate::Diagonal(_) => raw,
            Coordinate::Real(_, _) | Coordinate::Imaginary(_, _) => SQRT_2 * raw,
        }
    }

    fn distinct_rows(&self) -> Vec<usize> {
        match &self.assembly {
            SchurAssembly::Scalar(rows) => rows.iter().map(|&(r, _)| r).collect(),
            SchurAssembly::Sparse(supports) => supports.iter().map(|s| s.row).collect(),
            SchurAssembly::SparsePlan(plan) => plan.rows.clone(),
            SchurAssembly::Singleton(phase) => {
                let mut rows: Vec<usize> = phase
                    .real
                    .iter()
                    .chain(&phase.imaginary)
                    .map(|e| e.row)
                    .collect();
                rows.sort_unstable();
                rows.dedup();
                rows
            }
            SchurAssembly::ActiveHessian(plan) => plan.rows.clone(),
            SchurAssembly::MatrixSpace(plan) => plan.rows.clone(),
        }
    }

    fn add_active_hessian(
        &self,
        plan: &ActiveHessianPlan,
        work: &mut SchurWork,
        target: &mut SchurTarget<'_>,
    ) {
        let n = self.side;
        let g = &self.g;
        let d = plan.active.len();
        work.h_buf.resize(d * d, 0.0);
        work.y_buf.resize(d, 0.0);
        let h = &mut work.h_buf[..d * d];
        let y = &mut work.y_buf[..d];
        for (col_u, &v) in plan.active.iter().enumerate() {
            let base = col_u * d;
            let (k, l) = v.indices();
            let gk = &g[k * n..(k + 1) * n];
            let gl = &g[l * n..(l + 1) * n];
            if self.is_real_g {
                match v {
                    Coordinate::Diagonal(_) => {
                        for (row_offset, &u) in plan.active[col_u..].iter().enumerate() {
                            let val = match u {
                                Coordinate::Diagonal(i) => gk[i].re * gk[i].re,
                                Coordinate::Real(i, j) => SQRT_2 * (gk[i].re * gk[j].re),
                                Coordinate::Imaginary(_, _) => 0.0,
                            };
                            let r = col_u + row_offset;
                            h[base + r] = val;
                            h[r * d + col_u] = val;
                        }
                    }
                    Coordinate::Real(_, _) => {
                        for (row_offset, &u) in plan.active[col_u..].iter().enumerate() {
                            let val = match u {
                                Coordinate::Diagonal(i) => SQRT_2 * (gk[i].re * gl[i].re),
                                Coordinate::Real(i, j) => gk[i].re * gl[j].re + gl[i].re * gk[j].re,
                                Coordinate::Imaginary(_, _) => 0.0,
                            };
                            let r = col_u + row_offset;
                            h[base + r] = val;
                            h[r * d + col_u] = val;
                        }
                    }
                    Coordinate::Imaginary(_, _) => {
                        for (row_offset, &u) in plan.active[col_u..].iter().enumerate() {
                            let val = match u {
                                Coordinate::Imaginary(i, j) => {
                                    gk[i].re * gl[j].re - gl[i].re * gk[j].re
                                }
                                Coordinate::Diagonal(_) | Coordinate::Real(_, _) => 0.0,
                            };
                            let r = col_u + row_offset;
                            h[base + r] = val;
                            h[r * d + col_u] = val;
                        }
                    }
                }
            } else {
                match v {
                    Coordinate::Diagonal(_) => {
                        for (row_offset, &u) in plan.active[col_u..].iter().enumerate() {
                            let val = match u {
                                Coordinate::Diagonal(i) => {
                                    let a = gk[i];
                                    a.re * a.re + a.im * a.im
                                }
                                Coordinate::Real(i, j) => {
                                    let (a, b) = (gk[i], gk[j]);
                                    SQRT_2 * (a.re * b.re + a.im * b.im)
                                }
                                Coordinate::Imaginary(i, j) => {
                                    let (a, b) = (gk[i], gk[j]);
                                    SQRT_2 * (a.im * b.re - a.re * b.im)
                                }
                            };
                            let r = col_u + row_offset;
                            h[base + r] = val;
                            h[r * d + col_u] = val;
                        }
                    }
                    Coordinate::Real(_, _) => {
                        for (row_offset, &u) in plan.active[col_u..].iter().enumerate() {
                            let val = match u {
                                Coordinate::Diagonal(i) => {
                                    let (a, b) = (gk[i], gl[i]);
                                    SQRT_2 * (a.re * b.re + a.im * b.im)
                                }
                                Coordinate::Real(i, j) => {
                                    let (a, b, c, d) = (gk[i], gl[j], gl[i], gk[j]);
                                    (a.re * b.re + a.im * b.im) + (c.re * d.re + c.im * d.im)
                                }
                                Coordinate::Imaginary(i, j) => {
                                    let (a, b, c, d) = (gk[i], gl[j], gl[i], gk[j]);
                                    (a.im * b.re - a.re * b.im) + (c.im * d.re - c.re * d.im)
                                }
                            };
                            let r = col_u + row_offset;
                            h[base + r] = val;
                            h[r * d + col_u] = val;
                        }
                    }
                    Coordinate::Imaginary(_, _) => {
                        for (row_offset, &u) in plan.active[col_u..].iter().enumerate() {
                            let val = match u {
                                Coordinate::Diagonal(i) => {
                                    let (a, b) = (gk[i], gl[i]);
                                    SQRT_2 * (a.re * b.im - a.im * b.re)
                                }
                                Coordinate::Real(i, j) => {
                                    let (a, b, c, d) = (gk[i], gl[j], gl[i], gk[j]);
                                    (c.im * d.re - c.re * d.im) - (a.im * b.re - a.re * b.im)
                                }
                                Coordinate::Imaginary(i, j) => {
                                    let (a, b, c, d) = (gk[i], gl[j], gl[i], gk[j]);
                                    (a.re * b.re + a.im * b.im) - (c.re * d.re + c.im * d.im)
                                }
                            };
                            let r = col_u + row_offset;
                            h[base + r] = val;
                            h[r * d + col_u] = val;
                        }
                    }
                }
            }
        }
        let num_rows = plan.rows.len();
        for q in 0..num_rows {
            target.with_col(plan.rows[q], |column| {
                y.fill(0.0);
                for k in plan.offsets[q]..plan.offsets[q + 1] {
                    let coef = plan.coefs[k];
                    let h_col = &h[plan.local_idx[k] * d..(plan.local_idx[k] + 1) * d];
                    for (yi, &hi) in y.iter_mut().zip(h_col) {
                        *yi += coef * hi;
                    }
                }
                for p in q..num_rows {
                    let mut acc = 0.0;
                    for k in plan.offsets[p]..plan.offsets[p + 1] {
                        acc += plan.coefs[k] * y[plan.local_idx[k]];
                    }
                    column[plan.rows[p]] += acc;
                }
            });
        }
    }

    fn add_matrix_space_col_real(
        n: usize,
        plan: &MatrixSpacePlan,
        g_full: &[f64],
        q: usize,
        work: &mut SchurWork,
        column: &mut [f64],
    ) {
        let num_rows = plan.rows.len();
        // Real symmetric part G R_q G -> dots with real_targets(p) for p >= q.
        let r_start = plan.real_touched_offsets[q];
        let r_end = plan.real_touched_offsets[q + 1];
        let mr = r_end - r_start;
        if mr > 0 {
            work.g_f64.resize(n * mr, 0.0);
            work.t_f64.resize(mr * n, 0.0);
            for (local, &row_a) in plan.real_touched_rows[r_start..r_end].iter().enumerate() {
                work.g_f64[local * n..(local + 1) * n]
                    .copy_from_slice(&g_full[row_a * n..(row_a + 1) * n]);
            }
            let t_slice = &mut work.t_f64[..mr * n];
            t_slice.fill(0.0);
            for &(local_r, col_b, coef) in
                &plan.real_terms[plan.real_term_offsets[q]..plan.real_term_offsets[q + 1]]
            {
                let g_col = &g_full[col_b * n..(col_b + 1) * n];
                let t_row = &mut t_slice[local_r * n..(local_r + 1) * n];
                for (t, &gv) in t_row.iter_mut().zip(g_col) {
                    *t += coef * gv;
                }
            }
            triangular_matmul(
                MatMut::from_column_major_slice_mut(&mut work.w_f64[..n * n], n, n),
                BlockStructure::TriangularUpper,
                Accum::Replace,
                MatRef::from_column_major_slice(&work.g_f64[..n * mr], n, mr),
                BlockStructure::Rectangular,
                MatRef::from_row_major_slice(t_slice, mr, n),
                BlockStructure::Rectangular,
                1.0,
                Par::Seq,
            );
            let w = &work.w_f64[..n * n];
            for p in q..num_rows {
                let ts = &plan.real_targets
                    [plan.real_target_offsets[p]..plan.real_target_offsets[p + 1]];
                if !ts.is_empty() {
                    let mut acc = 0.0;
                    for &(idx, coef) in ts {
                        acc += coef * w[idx];
                    }
                    column[plan.rows[p]] += acc;
                }
            }
        }
        // Imaginary skew-symmetric part G I_q G -> dots with imag_targets(p) for p >= q.
        let i_start = plan.imag_touched_offsets[q];
        let i_end = plan.imag_touched_offsets[q + 1];
        let mi = i_end - i_start;
        if mi > 0 {
            work.g_f64.resize(n * mi, 0.0);
            work.t_f64.resize(mi * n, 0.0);
            for (local, &row_a) in plan.imag_touched_rows[i_start..i_end].iter().enumerate() {
                work.g_f64[local * n..(local + 1) * n]
                    .copy_from_slice(&g_full[row_a * n..(row_a + 1) * n]);
            }
            let t_slice = &mut work.t_f64[..mi * n];
            t_slice.fill(0.0);
            for &(local_r, col_b, coef) in
                &plan.imag_terms[plan.imag_term_offsets[q]..plan.imag_term_offsets[q + 1]]
            {
                let g_col = &g_full[col_b * n..(col_b + 1) * n];
                let t_row = &mut t_slice[local_r * n..(local_r + 1) * n];
                for (t, &gv) in t_row.iter_mut().zip(g_col) {
                    *t += coef * gv;
                }
            }
            triangular_matmul(
                MatMut::from_column_major_slice_mut(&mut work.w_f64[..n * n], n, n),
                BlockStructure::TriangularUpper,
                Accum::Replace,
                MatRef::from_column_major_slice(&work.g_f64[..n * mi], n, mi),
                BlockStructure::Rectangular,
                MatRef::from_row_major_slice(t_slice, mi, n),
                BlockStructure::Rectangular,
                1.0,
                Par::Seq,
            );
            let w = &work.w_f64[..n * n];
            for p in q..num_rows {
                let ts = &plan.imag_targets
                    [plan.imag_target_offsets[p]..plan.imag_target_offsets[p + 1]];
                if !ts.is_empty() {
                    let mut acc = 0.0;
                    for &(idx, coef) in ts {
                        acc += coef * w[idx];
                    }
                    column[plan.rows[p]] += acc;
                }
            }
        }
    }

    fn add_matrix_space_col_complex(
        n: usize,
        plan: &MatrixSpacePlan,
        g: &[Complex64],
        q: usize,
        work: &mut SchurWork,
        column: &mut [f64],
    ) {
        let num_rows = plan.rows.len();
        let start = plan.touched_offsets[q];
        let end = plan.touched_offsets[q + 1];
        let mq = end - start;
        if mq == 0 {
            return;
        }
        work.g_c64.resize(n * mq, Complex64::default());
        work.t_c64.resize(mq * n, Complex64::default());
        for (local, &row_a) in plan.touched_rows[start..end].iter().enumerate() {
            work.g_c64[local * n..(local + 1) * n].copy_from_slice(&g[row_a * n..(row_a + 1) * n]);
        }
        let t_slice = &mut work.t_c64[..mq * n];
        t_slice.fill(Complex64::default());
        for term in &plan.terms[plan.term_offsets[q]..plan.term_offsets[q + 1]] {
            let g_col = &g[term.col * n..(term.col + 1) * n];
            let t_row = &mut t_slice[term.local_row * n..(term.local_row + 1) * n];
            let coef = term.coef;
            if term.imag {
                // (i * coef) * conj(g_col[j]) = (coef * im, coef * re)
                for (t, &gv) in t_row.iter_mut().zip(g_col) {
                    t.re += coef * gv.im;
                    t.im += coef * gv.re;
                }
            } else {
                // coef * conj(g_col[j]) = (coef * re, -coef * im)
                for (t, &gv) in t_row.iter_mut().zip(g_col) {
                    t.re += coef * gv.re;
                    t.im -= coef * gv.im;
                }
            }
        }
        triangular_matmul(
            MatMut::from_column_major_slice_mut(&mut work.w_c64[..n * n], n, n),
            BlockStructure::TriangularUpper,
            Accum::Replace,
            MatRef::from_column_major_slice(&work.g_c64[..n * mq], n, mq),
            BlockStructure::Rectangular,
            MatRef::from_row_major_slice(t_slice, mq, n),
            BlockStructure::Rectangular,
            Complex64::new(1.0, 0.0),
            Par::Seq,
        );
        let w = &work.w_c64[..n * n];
        for p in q..num_rows {
            let mut acc = 0.0;
            for &(idx, coef) in
                &plan.real_targets[plan.real_target_offsets[p]..plan.real_target_offsets[p + 1]]
            {
                acc += coef * w[idx].re;
            }
            for &(idx, coef) in
                &plan.imag_targets[plan.imag_target_offsets[p]..plan.imag_target_offsets[p + 1]]
            {
                acc += coef * w[idx].im;
            }
            column[plan.rows[p]] += acc;
        }
    }

    fn add_matrix_space(
        &self,
        plan: &MatrixSpacePlan,
        work: &mut SchurWork,
        target: &mut SchurTarget<'_>,
    ) {
        let n = self.side;
        let num_rows = plan.rows.len();
        if self.is_real_g {
            work.g_real_full.resize(n * n, 0.0);
            for (dst, src) in work.g_real_full[..n * n].iter_mut().zip(&self.g) {
                *dst = src.re;
            }
            work.w_f64.resize(n * n, 0.0);
            let g_full = std::mem::take(&mut work.g_real_full);
            for q in 0..num_rows {
                target.with_col(plan.rows[q], |column| {
                    Self::add_matrix_space_col_real(n, plan, &g_full, q, work, column);
                });
            }
            work.g_real_full = g_full;
            return;
        }
        work.w_c64.resize(n * n, Complex64::default());
        for q in 0..num_rows {
            target.with_col(plan.rows[q], |column| {
                Self::add_matrix_space_col_complex(n, plan, &self.g, q, work, column);
            });
        }
    }

    fn add_matrix_space_dense_parallel(
        &self,
        plan: &MatrixSpacePlan,
        schur: &mut Matrix,
        threads: usize,
    ) {
        let n = self.side;
        let num_rows = plan.rows.len();
        let workers = threads.min(num_rows).max(1);
        let mut rem = schur.as_mut();
        let mut offset = 0usize;
        let mut cols: Vec<&mut [f64]> = Vec::with_capacity(num_rows);
        for &r in &plan.rows {
            let (_, right) = rem.split_at_col_mut(r - offset);
            let (col, rest) = right.split_at_col_mut(1);
            cols.push(
                col.col_mut(0)
                    .try_as_col_major_mut()
                    .unwrap()
                    .as_slice_mut(),
            );
            rem = rest;
            offset = r + 1;
        }
        // Balance per-column work across workers using touched-row + dot-product weight.
        let mut prefix = Vec::with_capacity(num_rows + 1);
        prefix.push(0usize);
        for q in 0..num_rows {
            let mq = plan.touched_offsets[q + 1] - plan.touched_offsets[q];
            let cost = mq.saturating_mul(n).saturating_add(num_rows - q).max(1);
            prefix.push(prefix[q].saturating_add(cost));
        }
        let total_cost = prefix[num_rows];
        let mut bounds = Vec::with_capacity(workers + 1);
        bounds.push(0usize);
        for w in 1..workers {
            let target_cost = total_cost.saturating_mul(w) / workers;
            let idx = prefix
                .partition_point(|&c| c < target_cost)
                .clamp(1, num_rows);
            bounds.push(idx.max(*bounds.last().unwrap()));
        }
        bounds.push(num_rows);

        let g_real: Option<Vec<f64>> = self
            .is_real_g
            .then(|| self.g.iter().map(|z| z.re).collect());
        let g_complex = &self.g;
        let mut slice_rest = cols.as_mut_slice();
        std::thread::scope(|scope| {
            for w in 0..workers {
                let start = bounds[w];
                let end = bounds[w + 1];
                let len = end - start;
                let (chunk, rest) = slice_rest.split_at_mut(len);
                slice_rest = rest;
                if len == 0 {
                    continue;
                }
                let g_real_ref = g_real.as_deref();
                scope.spawn(move || {
                    let mut local_work = SchurWork::default();
                    if let Some(g_full) = g_real_ref {
                        local_work.w_f64.resize(n * n, 0.0);
                        for (local, column) in chunk.iter_mut().enumerate() {
                            Self::add_matrix_space_col_real(
                                n,
                                plan,
                                g_full,
                                start + local,
                                &mut local_work,
                                column,
                            );
                        }
                    } else {
                        local_work.w_c64.resize(n * n, Complex64::default());
                        for (local, column) in chunk.iter_mut().enumerate() {
                            Self::add_matrix_space_col_complex(
                                n,
                                plan,
                                g_complex,
                                start + local,
                                &mut local_work,
                                column,
                            );
                        }
                    }
                });
            }
        });
    }

    fn add_sparse_plan(&self, plan: &SparsePlan, target: &mut SchurTarget<'_>) {
        let n = self.side;
        let g = &self.g;
        for q in 0..plan.rows.len() {
            target.with_col(plan.rows[q], |column| {
                let re_targets = &plan.re_entries[plan.re_offsets[q]..];
                let im_targets = &plan.im_entries[plan.im_offsets[q]..];
                let sources = &plan.sources[plan.source_offsets[q]..plan.source_offsets[q + 1]];
                if self.is_real_g {
                    for src in sources {
                        let gk = &g[src.k as usize * n..(src.k as usize + 1) * n];
                        match src.kind {
                            0 => {
                                for t in re_targets {
                                    column[t.row as usize] += (src.coef * t.coef)
                                        * (gk[t.i as usize].re * gk[t.j as usize].re);
                                }
                            }
                            1 => {
                                let gl = &g[src.l as usize * n..(src.l as usize + 1) * n];
                                for t in re_targets {
                                    let (i, j) = (t.i as usize, t.j as usize);
                                    column[t.row as usize] += (src.coef * t.coef)
                                        * (gk[i].re * gl[j].re + gl[i].re * gk[j].re);
                                }
                            }
                            _ => {
                                let gl = &g[src.l as usize * n..(src.l as usize + 1) * n];
                                for t in im_targets {
                                    let (i, j) = (t.i as usize, t.j as usize);
                                    column[t.row as usize] += (src.coef * t.coef)
                                        * (gk[i].re * gl[j].re - gl[i].re * gk[j].re);
                                }
                            }
                        }
                    }
                } else {
                    for src in sources {
                        let gk = &g[src.k as usize * n..(src.k as usize + 1) * n];
                        match src.kind {
                            0 => {
                                for t in re_targets {
                                    let (a, b) = (gk[t.i as usize], gk[t.j as usize]);
                                    column[t.row as usize] +=
                                        (src.coef * t.coef) * (a.re * b.re + a.im * b.im);
                                }
                                for t in im_targets {
                                    let (a, b) = (gk[t.i as usize], gk[t.j as usize]);
                                    column[t.row as usize] +=
                                        (src.coef * t.coef) * (a.im * b.re - a.re * b.im);
                                }
                            }
                            1 => {
                                let gl = &g[src.l as usize * n..(src.l as usize + 1) * n];
                                for t in re_targets {
                                    let (i, j) = (t.i as usize, t.j as usize);
                                    let (a, b, c, d) = (gk[i], gl[j], gl[i], gk[j]);
                                    column[t.row as usize] += (src.coef * t.coef)
                                        * ((a.re * b.re + a.im * b.im)
                                            + (c.re * d.re + c.im * d.im));
                                }
                                for t in im_targets {
                                    let (i, j) = (t.i as usize, t.j as usize);
                                    let (a, b, c, d) = (gk[i], gl[j], gl[i], gk[j]);
                                    column[t.row as usize] += (src.coef * t.coef)
                                        * ((a.im * b.re - a.re * b.im)
                                            + (c.im * d.re - c.re * d.im));
                                }
                            }
                            _ => {
                                let gl = &g[src.l as usize * n..(src.l as usize + 1) * n];
                                for t in re_targets {
                                    let (i, j) = (t.i as usize, t.j as usize);
                                    let (a, b, c, d) = (gk[i], gl[j], gl[i], gk[j]);
                                    column[t.row as usize] += (src.coef * t.coef)
                                        * ((c.im * d.re - c.re * d.im)
                                            - (a.im * b.re - a.re * b.im));
                                }
                                for t in im_targets {
                                    let (i, j) = (t.i as usize, t.j as usize);
                                    let (a, b, c, d) = (gk[i], gl[j], gl[i], gk[j]);
                                    column[t.row as usize] += (src.coef * t.coef)
                                        * ((a.re * b.re + a.im * b.im)
                                            - (c.re * d.re + c.im * d.im));
                                }
                            }
                        }
                    }
                }
            });
        }
    }

    fn add_to_schur(&self, work: &mut SchurWork, target: &mut SchurTarget<'_>) {
        let supports = match &self.assembly {
            SchurAssembly::Scalar(rows) => {
                let scale = self.g[0].re * self.g[0].re;
                for (j, &(row_j, coef_j)) in rows.iter().enumerate() {
                    let scaled = scale * coef_j;
                    target.with_col(row_j, |column| {
                        for &(row_i, coef_i) in &rows[j..] {
                            column[row_i] += scaled * coef_i;
                        }
                    });
                }
                return;
            }
            SchurAssembly::Singleton(rows) => {
                rows.add_to_schur(self.side, &self.g, target);
                return;
            }
            SchurAssembly::ActiveHessian(plan) => {
                self.add_active_hessian(plan, work, target);
                return;
            }
            SchurAssembly::MatrixSpace(plan) => {
                self.add_matrix_space(plan, work, target);
                return;
            }
            SchurAssembly::SparsePlan(plan) => {
                self.add_sparse_plan(plan, target);
                return;
            }
            SchurAssembly::Sparse(supports) => supports,
        };
        for (j, source) in supports.iter().enumerate() {
            target.with_col(source.row, |column| {
                for target_row in &supports[j..] {
                    let mut entry = 0.0;
                    for &(u, a) in &target_row.entries {
                        for &(v, b) in &source.entries {
                            entry += a * b * self.scaling_entry_fast(u, v);
                        }
                    }
                    column[target_row.row] += entry;
                }
            });
        }
    }
}

struct SocBlock {
    dim: usize,
    eta2: f64,
    w: Vec<f64>,
    /// Per local coordinate `k in 0..dim`, sorted list of `(eq_row, F[eq_row, col])`.
    col_terms: Vec<Vec<(usize, f64)>>,
    /// Sorted distinct equality rows touching this SOC block.
    rows: Vec<usize>,
    /// Row-major grouping `row_pos -> [(local_k, F[row, col])]` for `F_b w`.
    row_terms: Vec<Vec<(usize, f64)>>,
}

impl SocBlock {
    fn new(dim: usize, spec: &BlockSpec, terms: &[Coefficient]) -> Self {
        let mut col_terms = vec![Vec::new(); dim];
        let mut rows_map: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
        for term in terms {
            let local = term.column - spec.range.start;
            col_terms[local].push((term.row, term.value));
            rows_map
                .entry(term.row)
                .or_default()
                .push((local, term.value));
        }
        for col in &mut col_terms {
            col.sort_unstable_by_key(|&(row, _)| row);
        }
        let rows: Vec<usize> = rows_map.keys().copied().collect();
        let row_terms: Vec<Vec<(usize, f64)>> = rows_map.into_values().collect();
        let mut w = vec![0.0; dim];
        if dim > 0 {
            w[0] = 1.0;
        }
        Self {
            dim,
            eta2: 1.0,
            w,
            col_terms,
            rows,
            row_terms,
        }
    }

    fn set_scaling(&mut self, eta2: f64, w: &[f64]) -> Result<()> {
        if !eta2.is_finite() || eta2 <= 0.0 || w.len() != self.dim {
            return Err(Error::new("invalid SOC Schur scaling"));
        }
        finite(w, "SOC Schur scaling")?;
        self.eta2 = eta2;
        self.w.copy_from_slice(w);
        Ok(())
    }

    fn apply(&self, x: &[f64], out: &mut [f64]) {
        if self.dim == 0 {
            return;
        }
        if self.dim == 1 {
            out[0] = self.eta2 * x[0];
            return;
        }
        let two_wx = 2.0 * crate::linalg::dot(&self.w, x);
        out[0] = self.eta2 * (two_wx * self.w[0] - x[0]);
        for ((dst, &wi), &xi) in out[1..].iter_mut().zip(&self.w[1..]).zip(&x[1..]) {
            *dst = self.eta2 * (two_wx * wi + xi);
        }
    }

    fn add_to_schur(&self, target: &mut SchurTarget<'_>) {
        if self.rows.is_empty() {
            return;
        }
        let eta2 = self.eta2;
        // H = eta^2 * (2 w w^T - J), where J = diag(1, -1, ..., -1).
        // Rank-1 contribution: 2 * eta^2 * (F_b w)(F_b w)^T.
        let mut u = Vec::with_capacity(self.rows.len());
        for terms in &self.row_terms {
            let mut acc = 0.0;
            for &(k, val) in terms {
                acc += val * self.w[k];
            }
            u.push(acc);
        }
        let two_eta2 = 2.0 * eta2;
        for (j_idx, &col_row) in self.rows.iter().enumerate() {
            let uj = two_eta2 * u[j_idx];
            if uj == 0.0 {
                continue;
            }
            target.with_col(col_row, |column| {
                for (&row_i, &ui) in self.rows[j_idx..].iter().zip(&u[j_idx..]) {
                    column[row_i] += uj * ui;
                }
            });
        }
        // Diagonal -J contribution: -eta^2 * f_0 f_0^T + eta^2 * sum_{k>=1} f_k f_k^T.
        for (k, terms) in self.col_terms.iter().enumerate() {
            if terms.is_empty() {
                continue;
            }
            let sign_eta2 = if k == 0 && self.dim > 1 { -eta2 } else { eta2 };
            for (j_pos, &(col_row, val_j)) in terms.iter().enumerate() {
                let scaled = sign_eta2 * val_j;
                target.with_col(col_row, |column| {
                    for &(row_i, val_i) in &terms[j_pos..] {
                        column[row_i] += scaled * val_i;
                    }
                });
            }
        }
    }
}

enum BlockScaling {
    Psd(PsdBlock),
    Orthant {
        scaling: Vec<f64>,
        support: Vec<Coefficient>,
    },
    Soc(SocBlock),
}

struct Scaling {
    blocks: Vec<BlockScaling>,
    workspaces: Vec<(usize, PsdWorkspace)>,
    schur_work: SchurWork,
}

impl Scaling {
    fn new(layout: &Layout, threads: usize) -> Result<Self> {
        let mut blocks = Vec::with_capacity(layout.blocks.len());
        let mut remaining = &layout.f[..];
        for spec in &layout.blocks {
            let end = remaining.partition_point(|term| term.column < spec.range.end);
            let (terms, rest) = remaining.split_at(end);
            remaining = rest;
            let block = match spec.kind {
                BlockKind::Real(n) | BlockKind::Hermitian(n) => {
                    let psd = PsdBlock::new(
                        n,
                        matches!(spec.kind, BlockKind::Hermitian(_)),
                        spec,
                        terms,
                    )?;
                    BlockScaling::Psd(psd)
                }
                BlockKind::Orthant => BlockScaling::Orthant {
                    scaling: vec![0.0; spec.range.len()],
                    support: terms.to_vec(),
                },
                BlockKind::SecondOrder(dim) => BlockScaling::Soc(SocBlock::new(dim, spec, terms)),
            };
            blocks.push(block);
        }
        let mut groups = if threads > 1 {
            crate::parallel::block_groups(
                blocks.iter().map(|block| match block {
                    BlockScaling::Psd(p) if p.side > 1 => p.side.saturating_pow(3),
                    _ => 0,
                }),
                threads,
            )
        } else {
            Vec::new()
        };
        let inner_threads = if groups.is_empty() {
            groups.push(blocks.len());
            threads
        } else {
            1
        };
        let mut first = 0;
        let workspaces = groups
            .into_iter()
            .map(|count| {
                let end = first + count;
                let area = blocks[first..end]
                    .iter()
                    .filter_map(|b| match b {
                        BlockScaling::Psd(p) => Some(p.g.len()),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(0);
                first = end;
                let mut workspace = PsdWorkspace::new(area);
                workspace.threads = inner_threads;
                (count, workspace)
            })
            .collect();
        Ok(Self {
            blocks,
            workspaces,
            schur_work: SchurWork::default(),
        })
    }

    fn row_cooccurrence(
        &self,
        layout: &Layout,
        abort_if_nnz_exceeds: Option<usize>,
    ) -> Option<Vec<Vec<usize>>> {
        if self.blocks.len() <= 1 || layout.eq == 0 {
            return None;
        }
        let block_rows: Vec<Vec<usize>> = self
            .blocks
            .iter()
            .filter_map(|block| match block {
                BlockScaling::Psd(psd) => {
                    let rows = psd.distinct_rows();
                    (!rows.is_empty()).then_some(rows)
                }
                BlockScaling::Soc(soc) => (!soc.rows.is_empty()).then(|| soc.rows.clone()),
                BlockScaling::Orthant { .. } => None,
            })
            .chain(self.blocks.iter().flat_map(|block| {
                match block {
                    // An orthant coordinate shared by several rows couples them.
                    BlockScaling::Orthant { support, .. } => support
                        .chunk_by(|a, b| a.column == b.column)
                        .filter(|terms| terms.len() > 1)
                        .map(|terms| {
                            let mut rows: Vec<_> = terms.iter().map(|term| term.row).collect();
                            rows.sort_unstable();
                            rows
                        })
                        .collect(),
                    _ => Vec::new(),
                }
            }))
            .collect();
        lower_cooccurrence_from_blocks(
            layout.eq,
            block_rows.iter().map(Vec::as_slice),
            abort_if_nnz_exceeds,
        )
    }

    fn refresh(&mut self, cones: &CompositeCone) -> Result<()> {
        let mut cones = cones.iter().peekable();
        if matches!(cones.peek(), Some(ConeBlock::Zero(_))) {
            cones.next();
        }
        if cones.len() != self.blocks.len() {
            return Err(Error::new("changed Hermitian Schur cone layout"));
        }
        for (block, cone) in self.blocks.iter_mut().zip(cones) {
            match (block, cone) {
                (BlockScaling::Psd(block), ConeBlock::HermitianPsd(psd))
                    if psd.numel() == block.coordinates.len() =>
                {
                    block.set_scaling(psd.congruence_scaling().iter().copied())?;
                    block.set_scaling_factor(
                        psd.scaling_factor().iter().copied(),
                        psd.scaling_is_ill_conditioned(),
                    )?;
                }
                (BlockScaling::Psd(block), ConeBlock::RealPsd(psd))
                    if psd.numel() == block.coordinates.len() =>
                {
                    block.set_scaling(
                        psd.congruence_scaling()
                            .iter()
                            .map(|&v| Complex64::new(v, 0.0)),
                    )?;
                    block.set_scaling_factor(
                        psd.scaling_factor().iter().map(|&v| Complex64::new(v, 0.0)),
                        psd.scaling_is_ill_conditioned(),
                    )?;
                }
                (BlockScaling::Orthant { scaling, .. }, ConeBlock::Nonnegative(orthant))
                    if orthant.numel() == scaling.len() =>
                {
                    orthant.get_hs(scaling);
                    if scaling.iter().any(|&h| !h.is_finite() || h <= 0.0) {
                        return Err(Error::new("invalid diagonal cone scaling"));
                    }
                }
                (BlockScaling::Soc(block), ConeBlock::SecondOrder(soc))
                    if soc.numel() == block.dim =>
                {
                    let (eta2, w) = soc.scaling_factors();
                    block.set_scaling(eta2, w)?;
                }
                _ => return Err(Error::new("changed Hermitian Schur cone layout")),
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn assemble(&mut self, layout: &Layout, schur: &mut Matrix) -> Result<()> {
        self.assemble_dense(layout, schur, 1)
    }

    fn assemble_dense(
        &mut self,
        layout: &Layout,
        schur: &mut Matrix,
        threads: usize,
    ) -> Result<()> {
        let eq = layout.eq;
        for j in 0..eq {
            schur.col_as_slice_mut(j)[j..].fill(0.0);
        }
        // At exact identity NT scaling the Schur matrix is F F^T. The
        // coefficients are grouped by input column, including overlapping
        // equality rows, so each column contributes a sparse outer product.
        if eq >= 32 && self.is_identity() {
            for terms in layout.f.chunk_by(|a, b| a.column == b.column) {
                for (q, a) in terms.iter().enumerate() {
                    for b in &terms[q..] {
                        schur[(a.row.max(b.row), a.row.min(b.row))] += a.value * b.value;
                    }
                }
            }
            for j in 0..eq {
                finite(&schur.col_as_slice(j)[j..], "Hermitian Schur matrix")?;
            }
            return Ok(());
        }
        let workers = threads.max(1);
        let is_matrix_space = |block: &BlockScaling| {
            matches!(
                block,
                BlockScaling::Psd(PsdBlock {
                    assembly: SchurAssembly::MatrixSpace(_),
                    ..
                })
            )
        };
        let blocks = self.blocks.iter().zip(&layout.blocks);
        let parallel_other = workers > 1
            && eq >= 128
            && self
                .blocks
                .iter()
                .filter(|b| !is_matrix_space(b))
                .take(4)
                .count()
                == 4;
        for (block, spec) in blocks.clone() {
            if workers > 1
                && let BlockScaling::Psd(psd) = block
                && let SchurAssembly::MatrixSpace(plan) = &psd.assembly
            {
                psd.add_matrix_space_dense_parallel(plan, schur, workers);
            } else if !parallel_other {
                Self::accumulate_block(
                    block,
                    spec,
                    &mut self.schur_work,
                    &mut SchurTarget::Dense(schur),
                );
            }
        }
        if parallel_other {
            crate::parallel::dense_columns(schur, workers, |first, columns| {
                let mut work = SchurWork::default();
                let mut target = SchurTarget::Columns { first, columns };
                for (block, spec) in blocks.clone().filter(|(b, _)| !is_matrix_space(b)) {
                    Self::accumulate_block(block, spec, &mut work, &mut target);
                }
                Ok(())
            })?;
        }
        for j in 0..eq {
            finite(&schur.col_as_slice(j)[j..], "Hermitian Schur matrix")?;
        }
        Ok(())
    }

    fn assemble_sparse(&mut self, layout: &Layout, sparse: &mut SparseSchurSolver) -> Result<()> {
        sparse.assemble(|panel| {
            let mut work = SchurWork::default();
            let mut target = SchurTarget::Sparse(panel);
            for (block, spec) in self.blocks.iter().zip(&layout.blocks) {
                Self::accumulate_block(block, spec, &mut work, &mut target);
            }
            Ok(())
        })
    }

    #[inline]
    fn accumulate_block(
        block: &BlockScaling,
        spec: &BlockSpec,
        work: &mut SchurWork,
        target: &mut SchurTarget<'_>,
    ) {
        match block {
            BlockScaling::Psd(psd) => psd.add_to_schur(work, target),
            BlockScaling::Orthant { support, scaling } => {
                for terms in support.chunk_by(|a, b| a.column == b.column) {
                    let h = scaling[terms[0].column - spec.range.start];
                    if let [term] = terms {
                        target.add_diag(term.row, term.value * h * term.value);
                        continue;
                    }
                    // Rows sharing this coordinate couple through h F_ic F_jc.
                    for (p, source) in terms.iter().enumerate() {
                        for (q, other) in terms.iter().enumerate().skip(p) {
                            let low = source.row.min(other.row);
                            let high = source.row.max(other.row);
                            // A repeated row is one diagonal entry visited twice.
                            let pairs = if q != p && low == high { 2.0 } else { 1.0 };
                            let value = pairs * h * source.value * other.value;
                            target.with_col(low, |column| column[high] += value);
                        }
                    }
                }
            }
            BlockScaling::Soc(soc) => soc.add_to_schur(target),
        }
    }

    fn is_identity(&self) -> bool {
        self.blocks.iter().all(|block| match block {
            BlockScaling::Psd(p) => {
                let identity = |matrix: &[Complex64]| {
                    matrix.chunks_exact(p.side).enumerate().all(|(j, column)| {
                        column
                            .iter()
                            .enumerate()
                            .all(|(i, v)| v.im == 0.0 && v.re == f64::from(i == j))
                    })
                };
                identity(&p.g) && (!p.has_r || identity(&p.r))
            }
            BlockScaling::Orthant { scaling, .. } => scaling.iter().all(|&v| v == 1.0),
            BlockScaling::Soc(_) => false,
        })
    }

    fn apply(&mut self, layout: &Layout, x: &[f64], out: &mut [f64]) -> Result<()> {
        finite(x, "Hermitian Schur congruence input")?;
        if self.is_identity() {
            out.copy_from_slice(x);
            return Ok(());
        }
        let apply_group = |work: &mut PsdWorkspace,
                           blocks: &[BlockScaling],
                           specs: &[BlockSpec],
                           mut output: &mut [f64]| {
            for (block, spec) in blocks.iter().zip(specs) {
                let input = &x[spec.range.clone()];
                let dst = output.split_off_mut(..input.len()).unwrap();
                match block {
                    BlockScaling::Psd(p) => work.apply(p, input, dst)?,
                    BlockScaling::Orthant { scaling, .. } => {
                        for ((y, &v), &h) in dst.iter_mut().zip(input).zip(scaling) {
                            *y = h * v;
                        }
                    }
                    BlockScaling::Soc(soc) => soc.apply(input, dst),
                }
            }
            Ok(())
        };
        if let [(_, work)] = self.workspaces.as_mut_slice() {
            apply_group(work, &self.blocks, &layout.blocks, out)?;
        } else {
            std::thread::scope(|scope| -> Result<()> {
                let mut first = 0;
                let mut rest = &mut *out;
                let mut jobs = Vec::with_capacity(self.workspaces.len());
                for (count, work) in &mut self.workspaces {
                    let end = first + *count;
                    let specs = &layout.blocks[first..end];
                    let blocks = &self.blocks[first..end];
                    let width = specs[*count - 1].range.end - specs[0].range.start;
                    let dst = rest.split_off_mut(..width).unwrap();
                    jobs.push(scope.spawn(move || apply_group(work, blocks, specs, dst)));
                    first = end;
                }
                for job in jobs {
                    job.join().unwrap()?;
                }
                Ok(())
            })?;
        }
        finite(out, "Hermitian Schur congruence output")
    }
}

struct PsdWorkspace {
    threads: usize,
    x: Vec<Complex64>,
    gx: Vec<Complex64>,
    gxg: Vec<Complex64>,
}

impl PsdWorkspace {
    fn new(area: usize) -> Self {
        let matrix = || vec![Complex64::default(); area];
        Self {
            threads: 1,
            x: matrix(),
            gx: matrix(),
            gxg: matrix(),
        }
    }

    fn congruence(
        par: Par<'_>,
        n: usize,
        g: &[Complex64],
        factor: Option<&[Complex64]>,
        x: &mut [Complex64],
        gx: &mut [Complex64],
        gxg: &mut [Complex64],
    ) -> Result<()> {
        let size = n
            .checked_mul(n)
            .ok_or_else(|| Error::new("Hermitian Schur GEMM dimension overflow"))?;
        if [g.len(), x.len(), gx.len(), gxg.len()]
            .into_iter()
            .any(|len| len < size)
            || factor.is_some_and(|r| r.len() < size)
        {
            return Err(Error::new("Hermitian Schur GEMM slice too short"));
        }
        crate::linalg::nt_congruence(
            MatRef::from_column_major_slice(&g[..size], n, n),
            factor.map(|r| MatRef::from_column_major_slice(&r[..size], n, n)),
            MatMut::from_column_major_slice_mut(&mut x[..size], n, n),
            MatMut::from_column_major_slice_mut(&mut gx[..size], n, n),
            MatMut::from_column_major_slice_mut(&mut gxg[..size], n, n),
            par,
        );
        Ok(())
    }

    fn apply(&mut self, block: &PsdBlock, input: &[f64], out: &mut [f64]) -> Result<()> {
        if block.side == 1 {
            let g = block.g[0].re;
            out[0] = g * (g * input[0]);
            return Ok(());
        }
        let n = block.side;
        let area = block.g.len();
        let (x, gx, gxg) = (
            &mut self.x[..area],
            &mut self.gx[..area],
            &mut self.gxg[..area],
        );
        for (&coordinate, &value) in block.coordinates.iter().zip(input) {
            coordinate.write(n, x, value);
        }
        crate::parallel::with_psd_par(self.threads, n, |par| {
            Self::congruence(
                par,
                n,
                &block.g,
                block.has_r.then_some(block.r.as_slice()),
                x,
                gx,
                gxg,
            )
        })?;
        for (&coordinate, target) in block.coordinates.iter().zip(out) {
            let (i, j) = coordinate.indices();
            let symmetric = gxg[i + j * n];
            if !symmetric.re.is_finite() || !symmetric.im.is_finite() {
                return Err(Error::new("nonfinite Hermitian Schur congruence"));
            }
            *target = coordinate.pack(symmetric);
        }
        Ok(())
    }
}

enum HermitianSchurStorage {
    Dense {
        buffer: Option<Matrix>,
        factor: Option<SchurFactor>,
    },
    Sparse(Box<SparseSchurSolver>),
}

struct HermitianKktBackend {
    layout: Layout,
    scaling: Scaling,
    schur_storage: HermitianSchurStorage,
    threads: usize,
}

impl HermitianKktBackend {
    fn new_with_options(
        data: &ProblemData,
        max_schur_bytes: usize,
        threads: usize,
    ) -> Result<Self> {
        let layout = Layout::new(&data.a, &data.cones)?;
        if data.b.len() != data.a.m || data.b[layout.eq..].iter().any(|&v| v != 0.0) {
            return Err(Error::new("Hermitian Schur requires zero cone offsets"));
        }
        let (n, eq) = (layout.n, layout.eq);
        n.checked_add(data.a.m)
            .ok_or_else(|| Error::new("Hermitian Schur system dimension overflow"))?;
        let scaling = Scaling::new(&layout, threads)?;
        let dense_bytes = crate::schur::required_bytes(eq)?;
        let dense_fits = dense_bytes <= max_schur_bytes;
        let dense_lower = eq.saturating_mul(eq.saturating_add(1)) / 2;
        let mut sparse_selected = None;
        if eq > 0 && scaling.blocks.len() > 1 {
            let abort_nnz = dense_fits.then_some(
                dense_lower.saturating_mul(SPARSE_DENSITY_NUMERATOR) / SPARSE_DENSITY_DENOMINATOR,
            );
            if let Some(col_rows) = scaling.row_cooccurrence(&layout, abort_nnz)
                && let Ok(solver) =
                    SparseSchurSolver::try_new(eq, &col_rows, max_schur_bytes, threads)
                && (!dense_fits || (eq >= 128 && solver.nnz_l().saturating_mul(4) < dense_lower))
            {
                sparse_selected = Some(solver);
            }
        }
        let schur_storage = if let Some(sparse) = sparse_selected {
            HermitianSchurStorage::Sparse(Box::new(sparse))
        } else if dense_fits {
            HermitianSchurStorage::Dense {
                buffer: Some(Matrix::zeros(eq, eq)),
                factor: None,
            }
        } else if max_schur_bytes == MAX_SCHUR_BYTES {
            return Err(Error::new(
                "Hermitian Schur matrix exceeds the 512 MiB allocation guard",
            ));
        } else {
            return Err(Error::new(format!(
                "Hermitian Schur matrix requires {dense_bytes} bytes, exceeding guard {max_schur_bytes}"
            )));
        };
        Ok(Self {
            layout,
            scaling,
            schur_storage,
            threads: threads.max(1),
        })
    }
}

impl SchurBackend for HermitianKktBackend {
    fn dims(&self) -> (usize, usize) {
        (self.layout.n, self.layout.eq)
    }

    fn diagonal(&self) -> &[f64] {
        &self.layout.d
    }

    fn f_mul(&self, x: &[f64], out: &mut [f64]) {
        self.layout.f_mul(x, out);
    }

    fn ft_mul(&self, y: &[f64], out: &mut [f64]) {
        self.layout.ft_mul(y, out);
    }

    fn recover_singletons(&self, t: &[f64], out_x: &mut [f64]) {
        // Recover pinned coordinates from E x = t, avoiding cancellation in
        // H v + u. The reduced residual still checks every cone equation.
        for term in &self.layout.singleton_equalities {
            out_x[term.column] = t[term.row] / term.value;
        }
    }

    fn use_affine_slack_recovery(&self) -> bool {
        // The exact Gram selector allows slack recovery without applying
        // the increasingly ill-conditioned congruence to the combined step.
        true
    }

    fn refresh(&mut self, cones: &CompositeCone) -> Result<()> {
        match &mut self.schur_storage {
            HermitianSchurStorage::Dense { buffer, factor } => {
                if let Some(old_factor) = factor.take() {
                    *buffer = Some(old_factor.into_matrix());
                }
            }
            HermitianSchurStorage::Sparse(sparse) => sparse.invalidate(),
        }
        self.scaling.refresh(cones)?;
        let eq = self.layout.eq;
        match &mut self.schur_storage {
            HermitianSchurStorage::Dense { buffer, factor } => {
                if eq > 0 {
                    *factor = Some(SchurFactor::factor_schur(
                        buffer,
                        eq,
                        self.threads,
                        |schur| {
                            self.scaling
                                .assemble_dense(&self.layout, schur, self.threads)
                        },
                    )?);
                }
            }
            HermitianSchurStorage::Sparse(sparse) => {
                self.scaling.assemble_sparse(&self.layout, sparse)?;
                if eq > 0 {
                    sparse.factorize()?;
                }
            }
        }
        Ok(())
    }

    fn solve_schur_in_place(&self, rhs: &mut Matrix) -> Result<()> {
        match &self.schur_storage {
            HermitianSchurStorage::Dense { factor, .. } => factor
                .as_ref()
                .ok_or_else(|| Error::new("missing Hermitian Schur factor"))?
                .solve_matrix_in_place(rhs),
            HermitianSchurStorage::Sparse(sparse) => sparse.solve_in_place(rhs),
        }
    }

    fn apply_scaling(&mut self, x: &[f64], out: &mut [f64]) -> Result<()> {
        self.scaling.apply(&self.layout, x, out)
    }

    fn solver_info(&self) -> LinearSolverInfo {
        let nnz_l = match &self.schur_storage {
            HermitianSchurStorage::Dense { .. } => self.layout.eq * (self.layout.eq + 1) / 2,
            HermitianSchurStorage::Sparse(sparse) => sparse.nnz_l(),
        };
        LinearSolverInfo {
            name: "block-schur",
            nnz_l,
        }
    }
}

#[cfg(test)]
type HermitianKkt = StructuredKkt<HermitianKktBackend>;

pub(crate) fn factory_with_options(
    data: &ProblemData,
    _cones: &CompositeCone,
    _settings: &IpmSettings,
    max_schur_bytes: usize,
    threads: usize,
) -> std::result::Result<Box<dyn KktSolver>, String> {
    let backend = HermitianKktBackend::new_with_options(data, max_schur_bytes, threads)
        .map_err(|e| e.to_string())?;
    let solver = StructuredKkt::new(backend).map_err(|e| e.to_string())?;
    Ok(Box::new(solver))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn new_solver(data: &ProblemData) -> Result<HermitianKkt> {
        let backend = HermitianKktBackend::new_with_options(data, MAX_SCHUR_BYTES, 1)?;
        HermitianKkt::new(backend)
    }

    fn eligible(a: &CscMatrix, b: &[f64], cones: &[ConeSpec]) -> bool {
        let data = ProblemData::new(&vec![0.0; a.n], a, b, cones, &IpmSettings::default());
        new_solver(&data).is_ok()
    }

    #[test]
    fn congruence_matches_dense_oracle_and_checks_slice_spans() {
        let sides = [2, 3, 5, 53];
        let workspace = PsdWorkspace::new(53 * 53);
        assert_eq!(workspace.x.len(), 53 * 53);
        for side in sides {
            let area = side * side;
            let mut gx = vec![Complex64::default(); area];
            let mut gxg = gx.clone();
            let mut g: Vec<_> = (0..area)
                .map(|i| Complex64::new((i as f64 - 1.25) / 7.0, (i as f64 + 2.0) / 9.0))
                .collect();
            let make_hermitian = |a: &mut [Complex64]| {
                for j in 0..side {
                    a[j + j * side].im = 0.0;
                    for i in 0..j {
                        a[j + i * side] = a[i + j * side].conj();
                    }
                }
            };
            make_hermitian(&mut g);
            for shift in [0.0, 0.7] {
                let mut x: Vec<_> = (0..area)
                    .map(|i| Complex64::new(shift + (i as f64 - 2.0) / 3.0, 1.0 - i as f64 / 11.0))
                    .collect();
                make_hermitian(&mut x);
                PsdWorkspace::congruence(Par::Seq, side, &g, None, &mut x, &mut gx, &mut gxg)
                    .unwrap();
                let saved_gx = gx.clone();
                let saved_gxg = gxg.clone();
                if side <= 5 {
                    let dense_product = |a: &[Complex64], b: &[Complex64]| {
                        (0..area)
                            .map(|flat| {
                                let (row, column) = (flat % side, flat / side);
                                (0..side)
                                    .map(|k| a[row + k * side] * b[k + column * side])
                                    .sum()
                            })
                            .collect::<Vec<Complex64>>()
                    };
                    let dense_gx = dense_product(&g, &x);
                    let dense_gxg = dense_product(&dense_gx, &g);
                    for (actual, expected) in [(&gx, &dense_gx), (&gxg, &dense_gxg)] {
                        for (a, e) in actual.iter().zip(expected) {
                            assert!((a - e).norm() <= 1e-13 * e.norm().max(1.0));
                        }
                    }
                }
                assert!(
                    PsdWorkspace::congruence(
                        Par::Seq,
                        side,
                        &g,
                        None,
                        &mut x[..area - 1],
                        &mut gx,
                        &mut gxg
                    )
                    .is_err()
                );
                assert_eq!(gx, saved_gx);
                assert_eq!(gxg, saved_gxg);
                assert!(
                    PsdWorkspace::congruence(
                        Par::Seq,
                        side,
                        &g,
                        None,
                        &mut x,
                        &mut gx,
                        &mut gxg[..area - 1]
                    )
                    .is_err()
                );
                assert_eq!(gxg, saved_gxg);
            }
        }
    }
    fn selector(e: &[Vec<f64>], d: &[f64]) -> CscMatrix {
        let mut colptr = vec![0];
        let mut rowval = Vec::new();
        let mut nzval = Vec::new();
        for (j, &diagonal) in d.iter().enumerate() {
            for (i, row) in e.iter().enumerate() {
                if row[j] != 0.0 {
                    rowval.push(i);
                    nzval.push(row[j]);
                }
            }
            rowval.push(e.len() + j);
            nzval.push(-diagonal);
            colptr.push(nzval.len());
        }
        CscMatrix::new(e.len() + d.len(), d.len(), colptr, rowval, nzval)
    }

    // Independent scalar dense congruence with explicit upper-triangle packing.
    fn reference_h(layout: &Layout, scaling: &Scaling, input: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(input.len());
        for (spec, scaled) in layout.blocks.iter().zip(&scaling.blocks) {
            let input = &input[spec.range.clone()];
            let g = match scaled {
                BlockScaling::Psd(psd) => &psd.g,
                BlockScaling::Orthant { scaling, .. } => {
                    out.extend(input.iter().zip(scaling).map(|(x, h)| x * h));
                    continue;
                }
                BlockScaling::Soc(soc) => {
                    let mut y = vec![0.0; soc.dim];
                    soc.apply(input, &mut y);
                    out.extend(y);
                    continue;
                }
            };
            let (n, complex) = match spec.kind {
                BlockKind::Real(n) => (n, false),
                BlockKind::Hermitian(n) => (n, true),
                BlockKind::Orthant | BlockKind::SecondOrder(_) => unreachable!(),
            };
            let mut x = vec![Complex64::default(); n * n];
            let mut k = 0;
            for j in 0..n {
                for i in 0..j {
                    let re = input[k];
                    k += 1;
                    let im = if complex {
                        k += 1;
                        input[k - 1]
                    } else {
                        0.0
                    };
                    let v = Complex64::new(re, im) / SQRT_2;
                    x[i + n * j] = v;
                    x[j + n * i] = v.conj();
                }
                x[j + n * j] = Complex64::new(input[k], 0.0);
                k += 1;
            }
            for j in 0..n {
                for i in 0..=j {
                    let mut v = Complex64::default();
                    for b in 0..n {
                        for a in 0..n {
                            v += g[i + n * a] * x[a + n * b] * g[b + n * j];
                        }
                    }
                    if i == j {
                        out.push(v.re);
                    } else {
                        out.push(SQRT_2 * v.re);
                        if complex {
                            out.push(SQRT_2 * v.im);
                        }
                    }
                }
            }
        }
        out
    }

    fn assert_close(actual: &[f64], want: &[f64], tol: f64) {
        assert_eq!(actual.len(), want.len());
        for (i, (&a, &b)) in actual.iter().zip(want).enumerate() {
            assert!((a - b).abs() < tol * (1.0 + b.abs()), "row {i}: {a} != {b}");
        }
    }

    fn assert_schur_matches_reference(layout: &Layout, scaling: &mut Scaling, f: &[Vec<f64>]) {
        let eq = layout.eq;
        let poison = f64::from_bits(0x7ff8_0000_0000_0037);
        let mut schur = Matrix::from_fn(eq, eq, |_, _| poison);
        scaling.assemble(layout, &mut schur).unwrap();
        for j in 0..eq {
            let hfj = reference_h(layout, scaling, &f[j]);
            for i in 0..j {
                assert_eq!(schur[(i, j)].to_bits(), poison.to_bits());
            }
            for i in j..eq {
                let expected = f[i].iter().zip(&hfj).map(|(a, b)| a * b).sum();
                assert_close(&[schur[(i, j)]], &[expected], 1e-12);
            }
        }
    }

    #[test]
    fn singleton_phase_schur_matches_dense_congruence_with_signed_weights() {
        use ConeSpec::{HermitianPsd, Zero};
        let n = 3;
        let coefficients = [
            (5, -3.25),
            (1, 0.125),
            (7, 2.75),
            (6, -0.72),
            (2, 1.4),
            (4, 31.),
        ];
        let e: Vec<_> = coefficients
            .iter()
            .map(|&(coordinate, value)| {
                let mut row = vec![0.0; n * n];
                row[coordinate] = value;
                row
            })
            .collect();
        let d = [0.7, 1.5, 2.0, 0.3, 3.0, 0.55, 2.25, 0.99, 1.2];
        let types = [Zero(e.len()), HermitianPsd(n)];
        let layout = Layout::new(&selector(&e, &d), &types).unwrap();
        let mut scaling = Scaling::new(&layout, 1).unwrap();
        let BlockScaling::Psd(block) = &mut scaling.blocks[0] else {
            panic!("expected a PSD block");
        };
        let SchurAssembly::Singleton(phase) = &block.assembly else {
            panic!("expected a singleton phase assembly");
        };
        assert_eq!(phase.real.len(), 3);
        assert_eq!(phase.imaginary.len(), 3);
        let dense = [
            Complex64::new(2.1, 0.0),
            Complex64::new(0.24, -0.41),
            Complex64::new(-0.28, -0.37),
            Complex64::new(0.24, 0.41),
            Complex64::new(1.7, 0.0),
            Complex64::new(0.39, 0.26),
            Complex64::new(-0.28, 0.37),
            Complex64::new(0.39, -0.26),
            Complex64::new(3.2, 0.0),
        ];
        let mut sparse = PsdBlock {
            side: n,
            coordinates: block.coordinates.clone(),
            assembly: SchurAssembly::Sparse(
                coefficients
                    .iter()
                    .enumerate()
                    .map(|(row, &(coordinate, value))| EqualitySupport {
                        row,
                        entries: vec![(block.coordinates[coordinate], value / d[coordinate])],
                    })
                    .collect(),
            ),
            g: block.g.clone(),
            r: block.r.clone(),
            has_r: block.has_r,
            is_real_g: block.is_real_g,
        };
        let mut diagonal = [Complex64::new(-0.0, -0.0); 9];
        for j in 0..n {
            diagonal[j + j * n] = dense[j + j * n];
        }
        let eq = layout.eq;
        let initial = Matrix::from_fn(eq, eq, |i, j| {
            if (i + j) % 3 == 0 {
                -0.0
            } else {
                (i as f64 - j as f64) / 17.0
            }
        });
        let mut work = SchurWork::default();
        for g in [diagonal, dense] {
            block.set_scaling(g.into_iter()).unwrap();
            sparse.set_scaling(g.into_iter()).unwrap();
            let (mut actual, mut expected) = (initial.clone(), initial.clone());
            block.add_to_schur(&mut work, &mut SchurTarget::Dense(&mut actual));
            sparse.add_to_schur(&mut work, &mut SchurTarget::Dense(&mut expected));
            for j in 0..eq {
                for i in j..eq {
                    assert_eq!(
                        actual[(i, j)].to_bits(),
                        expected[(i, j)].to_bits(),
                        "Schur entry ({i}, {j})"
                    );
                }
            }
        }
        let f: Vec<Vec<f64>> = e
            .iter()
            .map(|row| row.iter().zip(d).map(|(&v, d)| v / d).collect())
            .collect();
        assert_schur_matches_reference(&layout, &mut scaling, &f);
    }

    #[test]
    fn mixed_sparse_schur_and_newton_directions_match_original_congruence() {
        use ConeSpec::{HermitianPsd, Nonnegative, RealPsd, Zero};
        let types = [Zero(3), HermitianPsd(3), RealPsd(2), Nonnegative(2)];
        let e = [
            vec![
                1.0, 0.0, -0.7, 0.0, 0.0, 2.1, 0.0, 0.0, 0.0, -0.2, 0.0, 0.0, 0.6, 0.0,
            ],
            vec![
                0.0, 1.3, 0.0, 0.5, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, -0.6, 0.0, 0.0, -1.1,
            ],
            vec![
                0.0, 0.0, 0.0, 0.0, -0.8, 0.0, 0.0, 0.9, 1.6, 0.0, 0.0, -0.5, 0.0, 0.0,
            ],
        ];
        let d = [
            0.4, 1.3, 2.0, 0.6, 0.7, 0.9, 2.3, 0.91, 1.81, 0.55, 1.11, 2.52, 0.82, 1.93,
        ];
        let (n, eq) = (d.len(), e.len());
        let a = selector(&e, &d);
        let b = vec![0.0; n + eq];
        let settings = IpmSettings::default();
        assert!(eligible(&a, &b, &types));
        let data = ProblemData::new(&vec![0.3; n], &a, &b, &types, &settings);
        let mut cones = CompositeCone::new(&types, true);
        let mut solver = new_solver(&data).unwrap();
        assert_eq!(solver.backend.scaling.workspaces[0].1.x.len(), 9);
        // The Hermitian S and Z each have genuine complex off-diagonal values.
        let s = [
            0., 0., 0., 3., 0.4, -0.7, 2., -0.2, 0.6, 0.3, 0.4, 1.5, 2., 0.3, 1.8, 1.3, 2.8,
        ];
        let z = [
            0., 0., 0., 1.8, -0.3, 0.5, 2.7, 0.2, -0.4, 0.5, -0.2, 2.1, 1.6, -0.6, 1.7, 0.7, 1.6,
        ];
        assert!(cones.update_scaling(&s, &z));
        let HermitianSchurStorage::Dense { buffer, .. } = &mut solver.backend.schur_storage else {
            panic!("expected dense storage");
        };
        let buffer = buffer.as_mut().unwrap();
        for j in 0..eq {
            for i in 0..j {
                buffer[(i, j)] = f64::NAN;
            }
        }
        assert!(!solver.solve(None, None, &settings));
        assert!(solver.update(&cones, &settings));

        assert!(matches!(
            &solver.backend.scaling.blocks[0],
            BlockScaling::Psd(PsdBlock {
                assembly: SchurAssembly::Sparse(_) | SchurAssembly::SparsePlan(_),
                ..
            })
        ));
        let f: Vec<Vec<f64>> = e
            .iter()
            .map(|row| row.iter().zip(d).map(|(&v, d)| v / d).collect())
            .collect();
        assert_schur_matches_reference(&solver.backend.layout, &mut solver.backend.scaling, &f);
        for seed in 0..4 {
            let rhs: Vec<_> = (0..2 * n + eq)
                .map(|i| ((i * 13 + seed * 7) % 23) as f64 / 7.0 - 1.0)
                .collect();
            let v = &rhs[..n];
            let mut hv = vec![0.0; n];
            solver
                .backend
                .scaling
                .apply(&solver.backend.layout, v, &mut hv)
                .unwrap();
            assert_close(
                &hv,
                &reference_h(&solver.backend.layout, &solver.backend.scaling, v),
                1e-12,
            );

            solver.set_rhs(&rhs[..n], &rhs[n..]);
            let mut x = vec![0.0; n];
            let mut dual = vec![0.0; n + eq];
            assert!(solver.solve(Some(&mut x), Some(&mut dual), &settings));
            let (y, v) = dual.split_at(eq);
            let hv = reference_h(&solver.backend.layout, &solver.backend.scaling, v);
            let mut actual = vec![0.0; rhs.len()];
            for j in 0..n {
                actual[j] = e.iter().zip(y).map(|(row, &y)| row[j] * y).sum::<f64>() - d[j] * v[j];
                actual[n + eq + j] = -d[j] * x[j] - hv[j];
            }
            for (i, row) in e.iter().enumerate() {
                actual[n + i] = row.iter().zip(&x).map(|(v, x)| v * x).sum();
            }
            assert_close(&actual, &rhs, 5e-11);
        }

        // Replace the actual NT scaling and verify that one more solve succeeds.
        cones.set_identity_scaling();
        assert!(solver.update(&cones, &settings));
        assert!(solver.solve(None, None, &settings));
    }

    #[test]
    fn overlapping_hermitian_equalities_match_original_congruence() {
        use ConeSpec::{HermitianPsd, Zero};
        let types = [Zero(2), HermitianPsd(2)];
        let e = [vec![0., 0., -1.25, 0.], vec![0.6, 1.4, 0.9, 0.]];
        let d = [0.7, 1.3, 2.1, 0.9];
        let (n, eq) = (d.len(), e.len());
        let a = selector(&e, &d);
        let b = [0.; 6];
        let settings = IpmSettings::default();
        assert!(eligible(&a, &b, &types));
        assert!(!eligible(&a, &[0., 0., 0., 0., 0., 1.], &types));
        let data = ProblemData::new(&[0.; 4], &a, &b, &types, &settings);
        let mut solver = new_solver(&data).unwrap();
        assert!(solver.backend.layout.overlapping_equalities);
        let mut cones = CompositeCone::new(&types, true);
        let s = [0., 0., 2.8, 0.4, -0.7, 1.8];
        let z = [0., 0., 1.7, -0.3, 0.5, 2.4];
        assert!(cones.update_scaling(&s, &z));
        assert!(solver.update(&cones, &settings));
        let f: Vec<Vec<f64>> = e
            .iter()
            .map(|row| row.iter().zip(d).map(|(&v, d)| v / d).collect())
            .collect();
        assert_schur_matches_reference(&solver.backend.layout, &mut solver.backend.scaling, &f);

        let rhs = [0.5, -0.1, 0.3, 0.8, -0.2, 0.4, -0.8, 0.7, 0.1, -0.6];
        solver.set_rhs(&rhs[..n], &rhs[n..]);
        let mut x = [0.; 4];
        let mut dual = [0.; 6];
        assert!(solver.solve(Some(&mut x), Some(&mut dual), &settings));
        let (y, v) = dual.split_at(eq);
        let hv = reference_h(&solver.backend.layout, &solver.backend.scaling, v);
        let mut actual = [0.; 10];
        for j in 0..n {
            actual[j] = e.iter().zip(y).map(|(row, &y)| row[j] * y).sum::<f64>() - d[j] * v[j];
            actual[n + eq + j] = -d[j] * x[j] - hv[j];
        }
        for (i, row) in e.iter().enumerate() {
            actual[n + i] = row.iter().zip(x).map(|(v, x)| v * x).sum();
        }
        assert_close(&actual, &rhs, 1e-11);
    }

    #[test]
    fn singleton_recovery_keeps_cone_defect_visible_to_refinement() {
        use ConeSpec::{HermitianPsd, Nonnegative, Zero};
        let types = [Zero(2), HermitianPsd(2), Nonnegative(1)];
        let e = [vec![0., -1.7, 0., 0., 0.], vec![0.8, 0., 0., 0., -0.65]];
        let d = [0.4, 1.3, 2., 0.6, 0.7];
        let (n, eq) = (d.len(), e.len());
        let a = selector(&e, &d);
        let settings = IpmSettings::default();
        let data = ProblemData::new(&[0.; 5], &a, &[0.; 7], &types, &settings);
        let mut solver = new_solver(&data).unwrap();
        let [term] = solver.backend.layout.singleton_equalities.as_slice() else {
            panic!("expected only one singleton across all cone blocks");
        };
        assert_eq!((term.row, term.column, term.value), (0, 1, e[0][1]));

        let mut cones = CompositeCone::new(&types, true);
        cones.set_identity_scaling();
        assert!(solver.update(&cones, &settings));
        let mut schur = Matrix::zeros(eq, eq);
        solver
            .backend
            .scaling
            .assemble(&solver.backend.layout, &mut schur)
            .unwrap();
        for j in 0..eq {
            for i in j..eq {
                schur[(i, j)] *= 1.002;
            }
        }
        solver.backend.schur_storage = HermitianSchurStorage::Dense {
            buffer: None,
            factor: Some(SchurFactor::from_checked_lower_owned_with_threads(schur, 1).unwrap()),
        };
        let rhs = [
            0.3, 0.7, 0.1, 0.4, -0.8, 0.9, -0.45, 0.2, -0.1, 0.6, 0.7, -0.3,
        ];
        let mut first = vec![0.; rhs.len()];
        HermitianKkt::solve_once(&mut solver.backend, &rhs, &mut first, &mut solver.work).unwrap();
        assert_eq!(first[1].to_bits(), (rhs[n] / e[0][1]).to_bits());
        let hv = reference_h(
            &solver.backend.layout,
            &solver.backend.scaling,
            &first[n + eq..],
        );
        for j in [0, 2, 3, 4] {
            assert_close(&[first[j]], &[-(hv[j] + rhs[n + eq + j]) / d[j]], 1e-12);
        }
        let expected_cone_defect = rhs[n + eq + 1] + d[1] * first[1] + hv[1];
        assert!(expected_cone_defect.abs() > 1e-4);
        let mut defect = vec![0.; rhs.len()];
        HermitianKkt::residual_with_congruence(
            &solver.backend,
            &rhs,
            &first,
            &mut defect,
            &mut solver.work,
        )
        .unwrap();
        assert_close(&[defect[n + eq + 1]], &[expected_cone_defect], 1e-12);

        solver.set_rhs(&rhs[..n], &rhs[n..]);
        let mut x = vec![0.; n];
        let mut dual = vec![0.; n + eq];
        assert!(solver.solve(Some(&mut x), Some(&mut dual), &settings));
        let (y, v) = dual.split_at(eq);
        let hv = reference_h(&solver.backend.layout, &solver.backend.scaling, v);
        let mut actual = vec![0.; rhs.len()];
        for j in 0..n {
            actual[j] = e.iter().zip(y).map(|(row, &y)| row[j] * y).sum::<f64>() - d[j] * v[j];
            actual[n + eq + j] = -d[j] * x[j] - hv[j];
        }
        for (i, row) in e.iter().enumerate() {
            actual[n + i] = row.iter().zip(&x).map(|(v, x)| v * x).sum();
        }
        assert_close(&actual, &rhs, 1e-11);
    }

    #[test]
    fn zero_equality_and_ineligible_layouts() {
        let types = [ConeSpec::HermitianPsd(2)];
        let d = [0.5, 1.1, 1.7, 2.0];
        let a = selector(&[], &d);
        let b = [0.0; 4];
        let settings = IpmSettings::default();
        assert!(eligible(&a, &b, &types));
        assert!(!eligible(&a, &[0.0, 0.0, 1.0, 0.0], &types));
        let data = ProblemData::new(&[1.0; 4], &a, &b, &types, &settings);
        let mut solver = new_solver(&data).unwrap();
        let cones = CompositeCone::new(&types, true);
        assert!(solver.update(&cones, &settings));
        solver.set_rhs(&d, &[0.0; 4]);
        let mut x = [0.0; 4];
        let mut z = [0.0; 4];
        assert!(solver.solve(Some(&mut x), Some(&mut z), &settings));
        assert_close(&x, &d.map(f64::recip), 1e-12);
        assert_close(&z, &[-1.0; 4], 1e-12);

        let types = [ConeSpec::Zero(2), ConeSpec::HermitianPsd(2)];
        let overlap = [vec![1., 0., 0., 0., 0.], vec![1., 1., 0., 0., 0.]];
        let d_mixed = [0.5, 1.1, 1.7, 2., 1.0];
        let mixed = [
            ConeSpec::Zero(2),
            ConeSpec::HermitianPsd(2),
            ConeSpec::Nonnegative(1),
        ];
        // Shared coordinates are allowed in every block kind.
        assert!(eligible(&selector(&overlap, &d_mixed), &[0.0; 7], &mixed));
        let empty_support = [vec![1., 0., 0., 0.], vec![0.; 4]];
        assert!(!eligible(&selector(&empty_support, &d), &[0.0; 6], &types));
    }

    #[test]
    fn hybrid_schur_strategies_match_sparse_reference_for_real_and_complex_g() {
        let make_hermitian_g = |n: usize, complex: bool| -> Vec<Complex64> {
            // Construct SPD Hermitian G = A^H A + 0.5 I.
            let mut a = vec![Complex64::default(); n * n];
            for j in 0..n {
                for i in 0..n {
                    let re = (((i * 7 + j * 13 + 3) % 19) as f64 - 9.0) / 11.0;
                    let im = if complex {
                        (((i * 11 + j * 5 + 1) % 17) as f64 - 8.0) / 13.0
                    } else {
                        0.0
                    };
                    a[i + j * n] = Complex64::new(re, im);
                }
            }
            let mut g = vec![Complex64::default(); n * n];
            for j in 0..n {
                for i in 0..n {
                    let mut sum = if i == j {
                        Complex64::new(0.5, 0.0)
                    } else {
                        Complex64::default()
                    };
                    for k in 0..n {
                        sum += a[k + i * n].conj() * a[k + j * n];
                    }
                    g[i + j * n] = sum;
                }
            }
            g
        };

        let check_block = |n: usize, terms: &[Coefficient], eq: usize, expect: &str| {
            let spec = BlockSpec {
                kind: BlockKind::Hermitian(n),
                range: 0..n * n,
            };
            let mut block = PsdBlock::new(n, true, &spec, terms).unwrap();
            let actual_kind = match &block.assembly {
                SchurAssembly::Scalar(_) => "scalar",
                SchurAssembly::Singleton(_) => "singleton",
                SchurAssembly::ActiveHessian(_) => "active_hessian",
                SchurAssembly::MatrixSpace(_) => "matrix_space",
                SchurAssembly::SparsePlan(_) => "sparse_plan",
                SchurAssembly::Sparse(_) => "sparse",
            };
            assert_eq!(actual_kind, expect, "unexpected strategy for n={n}");

            // Build sparse reference block from the same terms.
            let mut sorted_terms = terms.to_vec();
            sorted_terms.sort_unstable_by_key(|t| (t.row, t.column));
            let supports: Vec<_> = sorted_terms
                .chunk_by(|l, r| l.row == r.row)
                .map(|row| EqualitySupport {
                    row: row[0].row,
                    entries: row
                        .iter()
                        .map(|t| (block.coordinates[t.column], t.value))
                        .collect(),
                })
                .collect();
            let mut reference = PsdBlock {
                side: n,
                coordinates: block.coordinates.clone(),
                assembly: SchurAssembly::Sparse(supports),
                g: vec![Complex64::default(); n * n],
                r: vec![Complex64::default(); n * n],
                has_r: false,
                is_real_g: true,
            };

            let mut work = SchurWork::default();
            for complex in [false, true] {
                let g = make_hermitian_g(n, complex);
                block.set_scaling(g.iter().copied()).unwrap();
                reference.set_scaling(g.iter().copied()).unwrap();
                assert_eq!(block.is_real_g, n == 1 || !complex);
                let mut actual = Matrix::zeros(eq, eq);
                let mut expected = Matrix::zeros(eq, eq);
                block.add_to_schur(&mut work, &mut SchurTarget::Dense(&mut actual));
                reference.add_to_schur(&mut work, &mut SchurTarget::Dense(&mut expected));
                for j in 0..eq {
                    for i in j..eq {
                        let scale = 1.0_f64.max(expected[(i, j)].abs());
                        assert!(
                            (actual[(i, j)] - expected[(i, j)]).abs() <= 1e-11 * scale,
                            "{expect} complex={complex} mismatch at ({i}, {j}): {} vs {}",
                            actual[(i, j)],
                            expected[(i, j)]
                        );
                    }
                }
                if let SchurAssembly::MatrixSpace(plan) = &block.assembly {
                    let mut parallel = Matrix::zeros(eq, eq);
                    block.add_matrix_space_dense_parallel(plan, &mut parallel, 4);
                    for j in 0..eq {
                        for i in j..eq {
                            assert_eq!(
                                parallel[(i, j)].to_bits(),
                                actual[(i, j)].to_bits(),
                                "parallel MatrixSpace mismatch at ({i}, {j})"
                            );
                        }
                    }
                }
            }
        };

        // 1. Scalar strategy (n = 1)
        let scalar_terms = [
            Coefficient {
                row: 0,
                column: 0,
                value: 1.5,
            },
            Coefficient {
                row: 2,
                column: 0,
                value: -0.75,
            },
        ];
        check_block(1, &scalar_terms, 3, "scalar");

        // 2. ActiveHessian strategy (small active set, many rows)
        let mut active_terms = Vec::new();
        for row in 0..10 {
            active_terms.push(Coefficient {
                row,
                column: 0,
                value: 1.0 + 0.1 * row as f64,
            });
            active_terms.push(Coefficient {
                row,
                column: 1 + (row % 3),
                value: -0.5 - 0.2 * (row % 5) as f64,
            });
            active_terms.push(Coefficient {
                row,
                column: 2 + (row % 2),
                value: 0.7 - 0.15 * (row % 4) as f64,
            });
        }
        check_block(3, &active_terms, 10, "active_hessian");

        // 3. MatrixSpace strategy (n = 24, 40 rows touching all coordinates incl. imag)
        let n = 24;
        let eq = 40;
        let mut ms_terms = Vec::new();
        let total_coords = n * n; // 576 > 512
        for c in 0..total_coords {
            let row = c % eq;
            ms_terms.push(Coefficient {
                row,
                column: c,
                value: (((c * 13 + 5) % 17) as f64 - 8.0) / 5.0,
            });
            let row2 = (c + 7) % eq;
            if row2 != row {
                ms_terms.push(Coefficient {
                    row: row2,
                    column: c,
                    value: (((c * 3 + 11) % 13) as f64 - 6.0) / 7.0,
                });
            }
        }
        check_block(n, &ms_terms, eq, "matrix_space");

        // 4. SparsePlan strategy (unique coordinates across rows, mixing Diag/Real/Imag)
        let sp_n = 4;
        let sp_eq = 6;
        let mut sp_terms = Vec::new();
        for c in 0..(sp_n * sp_n) {
            sp_terms.push(Coefficient {
                row: c % sp_eq,
                column: c,
                value: (((c * 7 + 3) % 11) as f64 - 5.0) / 3.0,
            });
        }
        check_block(sp_n, &sp_terms, sp_eq, "sparse_plan");
    }

    #[test]
    fn mixed_dense_panels_include_each_psd_block_once() {
        let eq = 128;
        let side = 32;
        let small_blocks = 5;
        let n = side * side + small_blocks * 4;
        let mut cones = vec![ConeSpec::Zero(eq), ConeSpec::HermitianPsd(side)];
        cones.extend(std::iter::repeat_n(ConeSpec::HermitianPsd(2), small_blocks));
        let mut e = vec![vec![0.; n]; eq];
        for k in 0..side * side {
            e[k % eq][k] = 1.0;
            e[(k + 11) % eq][k] = -0.3;
        }
        for b in 0..small_blocks {
            for k in 0..4 {
                e[(b * 17 + k) % eq][side * side + 4 * b + k] = 0.7;
            }
        }
        let layout = Layout::new(&selector(&e, &vec![1.0; n]), &cones).unwrap();
        let mut scaling = Scaling::new(&layout, 4).unwrap();
        assert!(matches!(
            &scaling.blocks[0],
            BlockScaling::Psd(PsdBlock {
                assembly: SchurAssembly::MatrixSpace(_),
                ..
            })
        ));
        for block in &mut scaling.blocks {
            let BlockScaling::Psd(p) = block else {
                unreachable!()
            };
            let n = p.side;
            p.set_scaling(
                (0..n * n).map(|k| Complex64::new(if k / n == k % n { 2.0 } else { 0.01 }, 0.0)),
            )
            .unwrap();
        }
        let mut serial = Matrix::zeros(eq, eq);
        let mut parallel = Matrix::zeros(eq, eq);
        scaling.assemble_dense(&layout, &mut serial, 1).unwrap();
        scaling.assemble_dense(&layout, &mut parallel, 4).unwrap();
        for j in 0..eq {
            assert_close(
                &parallel.col_as_slice(j)[j..],
                &serial.col_as_slice(j)[j..],
                1e-12,
            );
        }
    }

    #[test]
    fn sparse_and_multithreaded_hermitian_schur_match_serial_dense() {
        use ConeSpec::{HermitianPsd, Zero};
        let num_blocks = 20;
        let eq = num_blocks * 2;
        let n = num_blocks * 4; // 2x2 Hermitian blocks (width 4 each)
        let mut cones = vec![Zero(eq)];
        cones.extend(std::iter::repeat_n(HermitianPsd(2), num_blocks));
        let mut e = vec![vec![0.0; n]; eq];
        for b in 0..num_blocks {
            e[2 * b][4 * b] = 1.0;
            e[2 * b][4 * b + 1] = 0.3;
            e[2 * b + 1][4 * b + 2] = -0.9;
            let next_b = (b + 1) % num_blocks;
            e[2 * b + 1][4 * next_b + 3] = 0.8;
        }
        let d = vec![1.1; n];
        let a = selector(&e, &d);
        let b_vec = vec![0.0; eq + n];
        let settings = IpmSettings::default();
        let data = ProblemData::new(&vec![0.2; n], &a, &b_vec, &cones, &settings);
        let mut comp = CompositeCone::new(&cones, true);
        comp.set_identity_scaling();

        let dense_bytes = crate::schur::required_bytes(eq).unwrap();
        let sparse_backend =
            HermitianKktBackend::new_with_options(&data, dense_bytes / 2, 1).unwrap();
        assert!(matches!(
            sparse_backend.schur_storage,
            HermitianSchurStorage::Sparse(_)
        ));
        let mut sparse_solver = HermitianKkt::new(sparse_backend).unwrap();
        assert!(sparse_solver.linear_solver_info().nnz_l < eq * (eq + 1) / 2);

        let dense_serial_backend =
            HermitianKktBackend::new_with_options(&data, MAX_SCHUR_BYTES, 1).unwrap();
        assert!(matches!(
            dense_serial_backend.schur_storage,
            HermitianSchurStorage::Dense { .. }
        ));
        let mut dense_serial = HermitianKkt::new(dense_serial_backend).unwrap();

        let dense_parallel_backend =
            HermitianKktBackend::new_with_options(&data, MAX_SCHUR_BYTES, 4).unwrap();
        let mut dense_parallel = HermitianKkt::new(dense_parallel_backend).unwrap();

        assert!(sparse_solver.update(&comp, &settings));
        assert!(dense_serial.update(&comp, &settings));
        assert!(dense_parallel.update(&comp, &settings));

        let rhs: Vec<f64> = (0..2 * n + eq)
            .map(|i| ((i * 11 % 19) as f64 - 9.0) / 5.0)
            .collect();
        for solver in [&mut sparse_solver, &mut dense_serial, &mut dense_parallel] {
            solver.set_rhs(&rhs[..n], &rhs[n..]);
        }
        let (mut xs, mut zs) = (vec![0.0; n], vec![0.0; eq + n]);
        let (mut xd, mut zd) = (vec![0.0; n], vec![0.0; eq + n]);
        let (mut xp, mut zp) = (vec![0.0; n], vec![0.0; eq + n]);
        assert!(sparse_solver.solve(Some(&mut xs), Some(&mut zs), &settings));
        assert!(dense_serial.solve(Some(&mut xd), Some(&mut zd), &settings));
        assert!(dense_parallel.solve(Some(&mut xp), Some(&mut zp), &settings));
        assert_close(&xs, &xd, 1e-11);
        assert_close(&zs, &zd, 1e-11);
        assert_close(&xp, &xd, 1e-12);
        assert_close(&zp, &zd, 1e-12);
    }

    #[test]
    fn overlapping_real_hermitian_and_orthant_rows_match_reference_dense_and_sparse() {
        use ConeSpec::{HermitianPsd, Nonnegative, RealPsd, Zero};
        // Four rows share each Hermitian and each real PSD block, including
        // one common coordinate, and neighbouring rows share an orthant
        // coordinate, so every block kind has shared coordinates while the
        // row co-occurrence stays sparse.
        let eq = 40;
        let groups = eq / 4;
        let (real_start, orthant_start) = (4 * groups, 7 * groups);
        let n = orthant_start + eq;
        let mut types = vec![Zero(eq)];
        types.extend(std::iter::repeat_n(HermitianPsd(2), groups));
        types.extend(std::iter::repeat_n(RealPsd(2), groups));
        types.push(Nonnegative(eq));
        let mut e = vec![vec![0.0; n]; eq];
        for (i, row) in e.iter_mut().enumerate() {
            let (group, local) = (i / 4, i % 4);
            row[4 * group + local] = 1.0 + 0.05 * i as f64;
            if local != 0 {
                row[4 * group] = 0.3;
            }
            row[real_start + 3 * group + local % 3] = -0.6;
            row[orthant_start + i] = 1.3;
            row[orthant_start + (i + 1) % eq] = -0.4;
        }
        let d: Vec<f64> = (0..n).map(|j| 0.6 + 0.02 * j as f64).collect();
        let a = selector(&e, &d);
        let b = vec![0.0; eq + n];
        let settings = IpmSettings::default();
        assert!(eligible(&a, &b, &types));
        let data = ProblemData::new(&vec![0.2; n], &a, &b, &types, &settings);
        let mut cones = CompositeCone::new(&types, true);
        let mut s = vec![0.0; eq + n];
        let mut z = vec![0.0; eq + n];
        for g in 0..groups {
            let h = eq + 4 * g;
            s[h..h + 4].copy_from_slice(&[2.0, 0.3, -0.2, 1.5 + 0.1 * g as f64]);
            z[h..h + 4].copy_from_slice(&[1.2, -0.1, 0.4, 2.2]);
            let r = eq + real_start + 3 * g;
            s[r..r + 3].copy_from_slice(&[1.8, 0.2, 1.1]);
            z[r..r + 3].copy_from_slice(&[0.9 + 0.05 * g as f64, -0.3, 1.6]);
        }
        for k in 0..eq {
            s[eq + orthant_start + k] = 1.0 + 0.05 * k as f64;
            z[eq + orthant_start + k] = 2.0 - 0.02 * k as f64;
        }
        assert!(cones.update_scaling(&s, &z));

        let mut dense = new_solver(&data).unwrap();
        assert!(dense.backend.layout.overlapping_equalities);
        assert!(dense.update(&cones, &settings));
        let f: Vec<Vec<f64>> = e
            .iter()
            .map(|row| row.iter().zip(&d).map(|(&v, d)| v / d).collect())
            .collect();
        assert_schur_matches_reference(&dense.backend.layout, &mut dense.backend.scaling, &f);

        let dense_bytes = crate::schur::required_bytes(eq).unwrap();
        let sparse_backend =
            HermitianKktBackend::new_with_options(&data, dense_bytes / 2, 1).unwrap();
        assert!(matches!(
            sparse_backend.schur_storage,
            HermitianSchurStorage::Sparse(_)
        ));
        let mut sparse = HermitianKkt::new(sparse_backend).unwrap();
        let parallel_backend =
            HermitianKktBackend::new_with_options(&data, MAX_SCHUR_BYTES, 4).unwrap();
        let mut parallel = HermitianKkt::new(parallel_backend).unwrap();
        assert!(sparse.update(&cones, &settings));
        assert!(parallel.update(&cones, &settings));

        let rhs: Vec<f64> = (0..2 * n + eq)
            .map(|i| ((i * 11 % 19) as f64 - 9.0) / 5.0)
            .collect();
        let mut solutions = Vec::new();
        for solver in [&mut dense, &mut sparse, &mut parallel] {
            solver.set_rhs(&rhs[..n], &rhs[n..]);
            let mut x = vec![0.0; n];
            let mut dual = vec![0.0; n + eq];
            assert!(solver.solve(Some(&mut x), Some(&mut dual), &settings));
            solutions.push((x, dual));
        }
        for (x, dual) in &solutions[1..] {
            assert_close(x, &solutions[0].0, 1e-10);
            assert_close(dual, &solutions[0].1, 1e-10);
        }
        let (x, dual) = &solutions[0];
        let (y, v) = dual.split_at(eq);
        let hv = reference_h(&dense.backend.layout, &dense.backend.scaling, v);
        let mut actual = vec![0.0; rhs.len()];
        for j in 0..n {
            actual[j] = e.iter().zip(y).map(|(row, &y)| row[j] * y).sum::<f64>() - d[j] * v[j];
            actual[n + eq + j] = -d[j] * x[j] - hv[j];
        }
        for (i, row) in e.iter().enumerate() {
            actual[n + i] = row.iter().zip(x).map(|(v, x)| v * x).sum();
        }
        assert_close(&actual, &rhs, 5e-11);
    }
}
