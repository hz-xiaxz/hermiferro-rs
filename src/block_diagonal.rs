//! Reusable block congruences in upper-column sqrt(2) svec coordinates.
use crate::linalg::Matrix;
use crate::{Error, Result};

/// Owned symmetric blocks G and workspace for H(X) = G X G.
/// No dense svec operator or Kronecker matrix is materialized.
pub struct PsdBlockDiagonal {
    blocks: Vec<Matrix>,
    work: Vec<CongruenceWork>,
    offsets: Vec<usize>,
}

struct CongruenceWork {
    x: Matrix,
    gx: Matrix,
    gxg: Matrix,
}

impl CongruenceWork {
    fn new(side: usize) -> Self {
        Self {
            x: Matrix::zeros(side, side),
            gx: Matrix::zeros(side, side),
            gxg: Matrix::zeros(side, side),
        }
    }
}

impl PsdBlockDiagonal {
    pub fn identity(sides: &[usize]) -> Result<Self> {
        let mut offsets = Vec::with_capacity(sides.len() + 1);
        offsets.push(0);
        let mut blocks = Vec::with_capacity(sides.len());
        let mut work = Vec::with_capacity(sides.len());
        let mut cursor = 0usize;
        for &n in sides {
            if n == 0 {
                return Err(Error::new("zero-size PSD block"));
            }
            let width = crate::psd_width(n)?;
            cursor = cursor
                .checked_add(width)
                .ok_or_else(|| Error::new("PSD block dimension overflow"))?;
            offsets.push(cursor);
            blocks.push(Matrix::identity(n, n));
            // `apply` handles 1x1 blocks without the workspace.
            work.push(CongruenceWork::new(if n == 1 { 0 } else { n }));
        }
        Ok(Self {
            blocks,
            work,
            offsets,
        })
    }

    pub fn blocks(&self) -> &[Matrix] {
        &self.blocks
    }

    /// Replace one block from column-major values after validating the entire input.
    pub fn set_block_column_major(&mut self, index: usize, values: &[f64]) -> Result<()> {
        let block = self
            .blocks
            .get_mut(index)
            .ok_or_else(|| Error::new("PSD block index out of range"))?;
        let n = block.nrows();
        if values.len() != n * n {
            return Err(Error::new("PSD block data dimension mismatch"));
        }
        crate::finite(values, "PSD block")?;
        for j in 0..n {
            for i in 0..j {
                let a = values[i + j * n];
                let b = values[j + i * n];
                if (a - b).abs() > 64.0 * f64::EPSILON * 1.0_f64.max(a.abs()).max(b.abs()) {
                    return Err(Error::new("PSD block must be symmetric"));
                }
            }
        }
        for j in 0..n {
            for i in 0..n {
                block[(i, j)] = values[i + j * n];
            }
        }
        Ok(())
    }

    /// Apply all block congruences, reusing the matrices allocated by `identity`.
    pub fn apply(&mut self, input: &[f64], output: &mut [f64]) -> Result<()> {
        self.apply_with_threads(input, output, 1)
    }

    pub(crate) fn apply_with_threads(
        &mut self,
        input: &[f64],
        output: &mut [f64],
        threads: usize,
    ) -> Result<()> {
        let width = *self.offsets.last().unwrap();
        if input.len() != width || output.len() != width {
            return Err(Error::new("PSD operator dimension mismatch"));
        }
        crate::finite(input, "PSD operator input")?;
        for (b, (g, work)) in self.blocks.iter().zip(&mut self.work).enumerate() {
            let CongruenceWork { x, gx, gxg } = work;
            let n = g.nrows();
            if n == 1 {
                // 1x1 block: G x G = (g x) g, the same two roundings as the 1x1 matmuls.
                let k = self.offsets[b];
                let gv = g[(0, 0)];
                let v = (gv * input[k]) * gv;
                if !v.is_finite() {
                    return Err(Error::new("PSD operator output overflow"));
                }
                output[k] = v;
                continue;
            }
            let mut k = self.offsets[b];
            for j in 0..n {
                for i in 0..=j {
                    let v = input[k]
                        / if i == j {
                            1.0
                        } else {
                            std::f64::consts::SQRT_2
                        };
                    x[(i, j)] = v;
                    x[(j, i)] = v;
                    k += 1;
                }
            }
            crate::parallel::with_psd_par(threads, n, |mut par| {
                colmat::linalg::matmul::matmul(
                    gx.as_mut(),
                    colmat::Accum::Replace,
                    g.as_ref(),
                    x.as_ref(),
                    1.0,
                    par.reborrow(),
                );
                colmat::linalg::matmul::matmul(
                    gxg.as_mut(),
                    colmat::Accum::Replace,
                    gx.as_ref(),
                    g.as_ref(),
                    1.0,
                    par,
                );
            });
            crate::linalg::check_finite(gxg)?;
            k = self.offsets[b];
            for j in 0..n {
                for i in 0..=j {
                    // Average the two triangles, as NT congruences do, to remove roundoff asymmetry.
                    output[k] = if i == j {
                        gxg[(i, j)]
                    } else {
                        (0.5 * gxg[(i, j)] + 0.5 * gxg[(j, i)]) * std::f64::consts::SQRT_2
                    };
                    if !output[k].is_finite() {
                        return Err(Error::new("PSD operator output overflow"));
                    }
                    k += 1;
                }
            }
        }
        Ok(())
    }
}
