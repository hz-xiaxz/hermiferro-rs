#![doc = include_str!("../README.md")]
mod affine_rows;
pub mod block_diagonal;
mod block_kkt;
pub mod engine;
#[cfg(feature = "ffi")]
pub mod ffi;
pub mod general;
mod heap;
mod hermitian_kkt;
pub mod ipm;
#[cfg(feature = "native-lapack")]
mod native_lapack;
mod parallel;
pub mod prof;
mod schur_factor;
mod schur_split;
mod schur_tree;
mod structured_kkt;

pub mod linalg;
pub mod schur;
#[cfg(test)]
mod schur_golden;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fmt;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(String);

impl Error {
    fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// Zero-based COO. Repeated coordinates are rejected, including explicit zeros.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SparseCoo {
    pub shape: [usize; 2],
    pub row: Vec<usize>,
    pub col: Vec<usize>,
    pub value: Vec<f64>,
}

impl SparseCoo {
    pub fn validate(&self) -> Result<()> {
        if self.row.len() != self.col.len() || self.row.len() != self.value.len() {
            return Err(Error::new("COO arrays have different lengths"));
        }
        finite(&self.value, "COO values")?;
        let mut previous: Option<(usize, usize)> = None;
        let mut sorted = true;
        for (&row, &col) in self.row.iter().zip(&self.col) {
            if row >= self.shape[0] || col >= self.shape[1] {
                return Err(Error::new("COO index out of bounds"));
            }
            if let Some(prev) = previous {
                if (row, col) == prev {
                    return Err(Error::new("duplicate COO coordinate"));
                }
                if (row, col) < prev {
                    sorted = false;
                }
            }
            previous = Some((row, col));
        }
        if sorted {
            return Ok(());
        }
        // Bucket rows by column, then mark rows seen in the current column.
        let mut ptr = vec![0usize; self.shape[1] + 1];
        for &col in &self.col {
            ptr[col + 1] += 1;
        }
        for j in 0..self.shape[1] {
            ptr[j + 1] += ptr[j];
        }
        let mut next = ptr.clone();
        let mut rows = vec![0usize; self.row.len()];
        for (&row, &col) in self.row.iter().zip(&self.col) {
            rows[next[col]] = row;
            next[col] += 1;
        }
        drop(next);
        let mut seen = vec![usize::MAX; self.shape[0]];
        for (col, w) in ptr.windows(2).enumerate() {
            for &row in &rows[w[0]..w[1]] {
                if seen[row] == col {
                    return Err(Error::new("duplicate COO coordinate"));
                }
                seen[row] = col;
            }
        }
        Ok(())
    }
}

/// min c'x + offset, A x + s = b; equality coordinates precede cone blocks.
/// Positive blocks are PSD orders (or Hermitian/SOC when marked); negative blocks are nonnegative dimensions.
#[derive(Debug, Clone)]
pub struct CanonicalProblem {
    pub a: SparseCoo,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub blocks: Vec<i64>,
    /// Zero-based indices of positive blocks using native Hermitian n² coordinates.
    pub hermitian_blocks: Vec<usize>,
    /// Zero-based indices of positive blocks representing second-order (Lorentz) cones of dimension `n`.
    pub soc_blocks: Vec<usize>,
    pub zero_rows: usize,
    pub objective_offset: f64,
    pub source_objective_sign: i8,
    /// Complete input, including source/certificate metadata for external checkers.
    /// The transformation does not use metadata to make acceptance decisions.
    pub original_document: Value,
}

#[derive(Deserialize)]
struct Input {
    schema_version: u32,
    format: String,
    #[serde(rename = "A")]
    a: SparseCoo,
    b: Vec<f64>,
    c: Vec<f64>,
    blocks: Vec<i64>,
    #[serde(default)]
    hermitian_blocks: Vec<usize>,
    #[serde(default)]
    soc_blocks: Vec<usize>,
    zero_rows: usize,
    objective_offset: f64,
    source_objective_sign: f64,
    source: Value,
}

fn finite(values: &[f64], name: &str) -> Result<()> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::new(format!("{name} must be finite")));
    }
    Ok(())
}

fn psd_width(side: usize) -> Result<usize> {
    // Divide before multiplying, avoiding an unnecessary intermediate overflow.
    let next = side
        .checked_add(1)
        .ok_or_else(|| Error::new("PSD dimension overflow"))?;
    let (a, b) = if side.is_multiple_of(2) {
        (side / 2, next)
    } else {
        (side, next / 2)
    };
    a.checked_mul(b)
        .ok_or_else(|| Error::new("PSD dimension overflow"))
}

fn block_width(block: i64) -> Result<usize> {
    if block == 0 {
        return Err(Error::new("zero-size cone block"));
    }
    let side =
        usize::try_from(block.unsigned_abs()).map_err(|_| Error::new("cone dimension overflow"))?;
    if block > 0 { psd_width(side) } else { Ok(side) }
}

/// Relative threshold for `CanonicalProblem::drop_rounding_noise` when reading
/// JSON: 1e-14, or `HF_DROPTOL` (0 disables).
pub const DEFAULT_READ_DROP_TOLERANCE: f64 = 1e-14;

fn read_drop_tolerance() -> f64 {
    std::env::var("HF_DROPTOL")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(DEFAULT_READ_DROP_TOLERANCE)
}

fn sign_valid(sign: i8) -> Result<()> {
    if !matches!(sign, -1 | 1) {
        return Err(Error::new("source_objective_sign must be +1 or -1"));
    }
    Ok(())
}

impl CanonicalProblem {
    pub fn from_json(input: &str) -> Result<Self> {
        Self::parse_json(input, true)
    }

    /// Parse and validate canonical JSON without constructing the untyped
    /// `original_document` DOM tree. Intended for CLI and FFI solve entry points
    /// that do not inspect source/certificate metadata.
    pub fn from_json_without_document(input: &str) -> Result<Self> {
        Self::parse_json(input, false)
    }

    fn parse_json(input: &str, retain_document: bool) -> Result<Self> {
        // Deserialize typed fields directly, so duplicate named fields are errors.
        let raw: Input = serde_json::from_str(input)
            .map_err(|e| Error::new(format!("invalid conic JSON: {e}")))?;
        if raw.schema_version != 1 || raw.format != "nctssos-conic-v1" {
            return Err(Error::new("unsupported conic schema_version or format"));
        }
        if !matches!(raw.source_objective_sign, -1.0 | 1.0) {
            return Err(Error::new("source_objective_sign must be +1 or -1"));
        }
        let source = raw
            .source
            .as_object()
            .ok_or_else(|| Error::new("source must be an object"))?;
        for name in ["revision", "case_id", "family", "n", "mode", "formulation"] {
            if !source.contains_key(name) {
                return Err(Error::new(format!("missing source.{name}")));
            }
        }
        let original_document = if retain_document {
            serde_json::from_str(input).map_err(|e| Error::new(e.to_string()))?
        } else {
            Value::Null
        };
        let problem = Self {
            a: raw.a,
            b: raw.b,
            c: raw.c,
            blocks: raw.blocks,
            hermitian_blocks: raw.hermitian_blocks,
            soc_blocks: raw.soc_blocks,
            zero_rows: raw.zero_rows,
            objective_offset: raw.objective_offset,
            source_objective_sign: raw.source_objective_sign as i8,
            original_document,
        };
        problem.validate()?;
        let mut problem = problem;
        let dropped = problem.drop_rounding_noise(read_drop_tolerance());
        if dropped > 0 && std::env::var_os("HF_PROF").is_some() {
            eprintln!("HF_PROF read: dropped {dropped} rounding-noise equality coefficients");
        }
        Ok(problem)
    }

    /// Remove equality-row coefficients with `|a_ij| < rtol * ||row i||_2`.
    ///
    /// Exported problems can carry cancellation residues of about 1e-15
    /// relative to their row. Each one makes its row touch a whole PSD block,
    /// which adds a dense clique to the Schur pattern. MOSEK treats such
    /// entries as zero (`MSK_DPAR_DATA_SYM_MAT_TOL` = 1e-12). Cone rows are left
    /// untouched. Returns the number of entries removed.
    pub fn drop_rounding_noise(&mut self, rtol: f64) -> usize {
        if rtol.is_nan() || rtol <= 0.0 || self.zero_rows == 0 {
            return 0;
        }
        let m = self.zero_rows;
        let mut norm2 = vec![0.0_f64; m];
        for (&row, &value) in self.a.row.iter().zip(&self.a.value) {
            if row < m {
                norm2[row] += value * value;
            }
        }
        let threshold: Vec<f64> = norm2.iter().map(|&s| rtol * s.sqrt()).collect();
        let before = self.a.value.len();
        let mut kept = 0usize;
        for k in 0..before {
            let (row, value) = (self.a.row[k], self.a.value[k]);
            if row < m && value.abs() < threshold[row] {
                continue;
            }
            self.a.row[kept] = row;
            self.a.col[kept] = self.a.col[k];
            self.a.value[kept] = value;
            kept += 1;
        }
        self.a.row.truncate(kept);
        self.a.col.truncate(kept);
        self.a.value.truncate(kept);
        before - kept
    }

    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let input = std::fs::read_to_string(path.as_ref())
            .map_err(|e| Error::new(format!("{}: {e}", path.as_ref().display())))?;
        Self::from_json(&input)
    }

    /// Read canonical JSON from disk without retaining `original_document`.
    pub fn read_without_document(path: impl AsRef<Path>) -> Result<Self> {
        let input = std::fs::read_to_string(path.as_ref())
            .map_err(|e| Error::new(format!("{}: {e}", path.as_ref().display())))?;
        Self::from_json_without_document(&input)
    }

    pub fn validate(&self) -> Result<()> {
        self.a.validate()?;
        if self.a.shape[0] == 0 || self.a.shape[1] == 0 {
            return Err(Error::new("canonical problem dimensions must be positive"));
        }
        if self.b.len() != self.a.shape[0] || self.c.len() != self.a.shape[1] {
            return Err(Error::new("canonical vector dimensions do not match A"));
        }
        finite(&self.b, "b")?;
        finite(&self.c, "c")?;
        finite(&[self.objective_offset], "objective_offset")?;
        sign_valid(self.source_objective_sign)?;
        let hermitian = self.hermitian_mask()?;
        let soc = self.soc_mask(&hermitian)?;
        let width = (0..self.blocks.len()).try_fold(0usize, |sum, index| {
            sum.checked_add(self.cone_block_width(index, hermitian[index], soc[index])?)
                .ok_or_else(|| Error::new("cone row count overflow"))
        })?;
        let rows = self
            .zero_rows
            .checked_add(width)
            .ok_or_else(|| Error::new("canonical row count overflow"))?;
        if rows != self.a.shape[0] {
            return Err(Error::new(
                "canonical row count does not match cone dimensions",
            ));
        }
        Ok(())
    }

    pub(crate) fn hermitian_mask(&self) -> Result<Vec<bool>> {
        let mut marked = vec![false; self.blocks.len()];
        for &index in &self.hermitian_blocks {
            if index >= self.blocks.len() || self.blocks[index] <= 0 || marked[index] {
                return Err(Error::new(
                    "hermitian_blocks must contain distinct indices of positive PSD blocks",
                ));
            }
            marked[index] = true;
        }
        Ok(marked)
    }

    pub(crate) fn soc_mask(&self, hermitian: &[bool]) -> Result<Vec<bool>> {
        let mut marked = vec![false; self.blocks.len()];
        for &index in &self.soc_blocks {
            if index >= self.blocks.len()
                || self.blocks[index] <= 0
                || marked[index]
                || hermitian[index]
            {
                return Err(Error::new(
                    "soc_blocks must contain distinct indices of positive blocks disjoint from hermitian_blocks",
                ));
            }
            marked[index] = true;
        }
        Ok(marked)
    }

    pub(crate) fn cone_block_width(
        &self,
        index: usize,
        hermitian: bool,
        soc: bool,
    ) -> Result<usize> {
        let block = *self
            .blocks
            .get(index)
            .ok_or_else(|| Error::new("cone index out of bounds"))?;
        if hermitian {
            let n =
                usize::try_from(block).map_err(|_| Error::new("invalid Hermitian block order"))?;
            if n == 0 {
                return Err(Error::new("zero-size Hermitian block"));
            }
            n.checked_mul(n)
                .ok_or_else(|| Error::new("Hermitian dimension overflow"))
        } else if soc {
            let d = usize::try_from(block).map_err(|_| Error::new("invalid SOC dimension"))?;
            if d == 0 {
                return Err(Error::new("zero-size SOC block"));
            }
            Ok(d)
        } else {
            block_width(block)
        }
    }

    /// Require A_cone=-D exactly, where D maps raw Gram upper entries to svec.
    /// Then s=D x and x=D^-1 s, with no elimination or relaxation change.
    pub fn to_block_psd(&self) -> Result<BlockPsdEquality> {
        self.validate()?;
        if !self.hermitian_blocks.is_empty() {
            return Err(Error::new("native Hermitian blocks require the ipm engine"));
        }
        if !self.soc_blocks.is_empty() {
            return Err(Error::new(
                "second-order cone blocks require the ipm engine",
            ));
        }
        let blocks: Vec<usize> = self
            .blocks
            .iter()
            .map(|&block| {
                if block <= 0 {
                    return Err(Error::new(
                        "block-PSD conversion supports positive PSD blocks only",
                    ));
                }
                usize::try_from(block).map_err(|_| Error::new("PSD dimension overflow"))
            })
            .collect::<Result<_>>()?;
        let scales = expected_scales(&blocks, self.c.len())?;
        if self.b[self.zero_rows..].iter().any(|&v| v != 0.0) {
            return Err(Error::new(
                "affine cone offsets are unsupported: b_cone must be zero",
            ));
        }
        let mut b_matrix = SparseCoo {
            shape: [self.zero_rows, self.c.len()],
            row: Vec::new(),
            col: Vec::new(),
            value: Vec::new(),
        };
        let mut cone_entries = 0usize;
        for ((&row, &col), &value) in self.a.row.iter().zip(&self.a.col).zip(&self.a.value) {
            if row < self.zero_rows {
                b_matrix.row.push(row);
                b_matrix.col.push(col);
                b_matrix.value.push(value / scales[col]);
            } else {
                if row - self.zero_rows != col || value != -scales[col] {
                    return Err(Error::new(
                        "unsupported cone selector: expected exact negative svec diagonal",
                    ));
                }
                cone_entries = cone_entries
                    .checked_add(1)
                    .ok_or_else(|| Error::new("cone entry count overflow"))?;
            }
        }
        if cone_entries != self.c.len() {
            return Err(Error::new("cone selector omits decision variables"));
        }
        let form = BlockPsdEquality {
            b_matrix,
            b: self.b[..self.zero_rows].to_vec(),
            c: self.c.iter().zip(&scales).map(|(&c, &d)| c / d).collect(),
            blocks,
            objective_offset: self.objective_offset,
            source_objective_sign: self.source_objective_sign,
            scales,
        };
        form.validate()?;
        Ok(form)
    }
}

fn expected_scales(blocks: &[usize], variables: usize) -> Result<Vec<f64>> {
    let mut total = 0usize;
    for &side in blocks {
        if side == 0 {
            return Err(Error::new("zero-size PSD block"));
        }
        total = total
            .checked_add(psd_width(side)?)
            .ok_or_else(|| Error::new("PSD variable count overflow"))?;
    }
    if total != variables {
        return Err(Error::new(
            "PSD coordinates do not cover all decision variables",
        ));
    }
    let mut scales = Vec::new();
    scales
        .try_reserve_exact(total)
        .map_err(|_| Error::new("cannot allocate PSD scales"))?;
    for &side in blocks {
        for j in 0..side {
            for i in 0..=j {
                scales.push(if i == j {
                    1.0
                } else {
                    std::f64::consts::SQRT_2
                });
            }
        }
    }
    Ok(scales)
}

/// min c's + offset, B s = b, s in the listed block-PSD svec cones.
/// This numerical export excludes source/certificate metadata. Retain the input
/// file or CanonicalProblem.original_document for external certificate checking.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BlockPsdEquality {
    #[serde(rename = "B")]
    pub b_matrix: SparseCoo,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub blocks: Vec<usize>,
    pub objective_offset: f64,
    pub source_objective_sign: i8,
    /// `s[i] = scales[i] * x[i]`; raw candidate recovery divides by these scales.
    pub scales: Vec<f64>,
}

impl BlockPsdEquality {
    pub fn validate(&self) -> Result<()> {
        self.b_matrix.validate()?;
        if self.b_matrix.shape != [self.b.len(), self.c.len()] || self.c.is_empty() {
            return Err(Error::new("block-PSD vector dimensions do not match B"));
        }
        finite(&self.b, "block-PSD b")?;
        finite(&self.c, "block-PSD c")?;
        finite(&[self.objective_offset], "objective_offset")?;
        sign_valid(self.source_objective_sign)?;
        if self.scales != expected_scales(&self.blocks, self.c.len())? {
            return Err(Error::new("invalid block-PSD recovery scales"));
        }
        Ok(())
    }

    pub fn recover_x(&self, s: &[f64]) -> Result<Vec<f64>> {
        self.validate()?;
        if s.len() != self.c.len() {
            return Err(Error::new("candidate vector dimension mismatch"));
        }
        finite(s, "candidate vector")?;
        let x: Vec<f64> = s.iter().zip(&self.scales).map(|(&s, &d)| s / d).collect();
        finite(&x, "recovered candidate")?;
        Ok(x)
    }
}

#[cfg(test)]
mod read_tests {
    use super::*;

    fn problem_with_noise() -> CanonicalProblem {
        // Two equality rows over a 1x1 orthant and a 2x2 PSD block (3 svec coordinates).
        // Row 0 has a 1e-16 coefficient on a PSD coordinate; row 1 a small but real 1e-9.
        let json = r#"{"schema_version":1,"format":"nctssos-conic-v1",
          "source":{"revision":"t","case_id":"t","family":"t","n":4,"mode":"standalone","formulation":"sos"},
          "source_objective_sign":1,"objective_offset":0.0,"blocks":[-1,2],"zero_rows":2,
          "A":{"shape":[6,4],"row":[0,0,0,1,1,2,3,4,5],"col":[0,1,3,0,2,0,1,2,3],
               "value":[1.0,0.5,1e-16,2.0,1e-9,-1.0,-1.0,-1.4142135623730951,-1.0]},
          "b":[1.0,2.0,0,0,0,0],"c":[1.0,0.0,0.0,0.0]}"#;
        CanonicalProblem::parse_json(json, false).unwrap()
    }

    #[test]
    fn rounding_noise_is_dropped_only_from_equality_rows() {
        let mut p = problem_with_noise();
        // parse_json already applied the default tolerance (unless HF_DROPTOL is set).
        if std::env::var_os("HF_DROPTOL").is_none() {
            assert_eq!(p.a.value.len(), 8);
            assert!(!p.a.value.contains(&1e-16));
            assert!(p.a.value.contains(&1e-9));
        }
        assert_eq!(p.drop_rounding_noise(DEFAULT_READ_DROP_TOLERANCE), 0);
        assert_eq!(p.a.row.iter().filter(|&&r| r >= 2).count(), 4);
        p.validate().unwrap();
    }

    #[test]
    fn zero_tolerance_keeps_everything() {
        let mut p = problem_with_noise();
        let n = p.a.value.len();
        assert_eq!(p.drop_rounding_noise(0.0), 0);
        assert_eq!(p.a.value.len(), n);
    }
}
