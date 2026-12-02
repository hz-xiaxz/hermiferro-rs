//! Reusable block congruences in upper-column sqrt(2) svec coordinates.
use crate::linalg::Matrix;
use crate::{Error, Result};

/// Owned symmetric blocks G and workspace for H(X) = G X G.
/// No dense svec operator or Kronecker matrix is materialized.
pub struct PsdBlockDiagonal {
    blocks: Vec<Matrix>,
    work: Vec<CongruenceWork>,
    offsets: Vec<usize>,
    /// 1x1 blocks: their coordinate and value, kept in step with `blocks`,
    /// so `apply` reads them from two flat arrays (pw_P3_n has 80k of them;
    /// reaching each through its own `Matrix` cost about 50 ns).
    scalar_at: Vec<usize>,
    scalar_g: Vec<f64>,
    /// Position of each block in `scalar_at`, or `usize::MAX`.
    scalar_slot: Vec<usize>,
    /// Blocks of side 2 or more.
    dense: Vec<usize>,
}

#[derive(Clone, Copy)]
enum Operator {
    Full,
    Root,
    RootAdjoint,
}

struct CongruenceWork {
    factor: Option<Matrix>,
    use_factor: bool,
    x: Matrix,
    gx: Matrix,
    gxg: Matrix,
}

/// `G X G` (or `R' X R` with an ill-conditioned NT factor) for one block, or
/// the root operators, from and to its packed (scaled lower triangle) slice.
fn apply_block(
    g: &Matrix,
    work: &mut CongruenceWork,
    input: &[f64],
    output: &mut [f64],
    threads: usize,
    op: Operator,
) -> Result<()> {
    let n = g.nrows();
    let CongruenceWork {
        factor,
        use_factor,
        x,
        gx,
        gxg,
    } = work;
    let mut k = 0;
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
    match op {
        Operator::Full => crate::parallel::with_psd_par(threads, n, |par| {
            crate::linalg::nt_congruence(
                g.as_ref(),
                factor.as_ref().filter(|_| *use_factor).map(Matrix::as_ref),
                x.as_mut(),
                gx.as_mut(),
                gxg.as_mut(),
                par,
            );
        }),
        Operator::Root | Operator::RootAdjoint => {
            let r = factor
                .as_ref()
                .ok_or_else(|| Error::new("missing NT factor"))?
                .as_ref();
            let right = if matches!(op, Operator::Root) {
                r
            } else {
                r.transpose()
            };
            colmat::linalg::matmul::matmul(
                gx.as_mut(),
                colmat::Accum::Replace,
                right.transpose(),
                x.as_ref(),
                1.0,
                colmat::Par::Seq,
            );
            crate::linalg::hermitian_product(gxg.as_mut(), gx.as_ref(), right, colmat::Par::Seq);
        }
    }
    k = 0;
    for j in 0..n {
        for i in 0..=j {
            output[k] = gxg[(i, j)]
                * if i == j {
                    1.0
                } else {
                    std::f64::consts::SQRT_2
                };
            if !output[k].is_finite() {
                return Err(Error::new("PSD operator output overflow"));
            }
            k += 1;
        }
    }
    Ok(())
}

impl CongruenceWork {
    fn new(side: usize) -> Self {
        Self {
            factor: None,
            use_factor: false,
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
        let mut scalar_at = Vec::new();
        let mut scalar_slot = vec![usize::MAX; sides.len()];
        let mut dense = Vec::new();
        for (b, &n) in sides.iter().enumerate() {
            if n == 1 {
                scalar_slot[b] = scalar_at.len();
                scalar_at.push(offsets[b]);
            } else {
                dense.push(b);
            }
        }
        let scalar_g = vec![1.0; scalar_at.len()];
        Ok(Self {
            blocks,
            work,
            offsets,
            scalar_at,
            scalar_g,
            scalar_slot,
            dense,
        })
    }

    pub(crate) fn uses_nt_factor(&self) -> bool {
        self.work.iter().any(|w| w.use_factor)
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
        if n == 1 {
            self.scalar_g[self.scalar_slot[index]] = values[0];
        }
        self.work[index].factor = None;
        self.work[index].use_factor = false;
        Ok(())
    }

    pub(crate) fn set_nt_scaling(
        &mut self,
        index: usize,
        g: &[f64],
        r: &[f64],
        ill_conditioned: bool,
    ) -> Result<()> {
        let cached = self
            .work
            .get_mut(index)
            .ok_or_else(|| Error::new("PSD block index out of range"))?;
        if r.len() != g.len() {
            return Err(Error::new("NT factor dimension mismatch"));
        }
        crate::finite(r, "real NT factor")?;
        let factor = cached.factor.take();
        self.set_block_column_major(index, g)?;
        let n = self.blocks[index].nrows();
        if n > 1 {
            let mut factor = factor.unwrap_or_else(|| Matrix::zeros(n, n));
            for (j, column) in r.chunks_exact(n).enumerate() {
                factor.col_as_slice_mut(j).copy_from_slice(column);
            }
            let work = &mut self.work[index];
            work.use_factor = ill_conditioned;
            work.factor = Some(factor);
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
        self.apply_pooled(input, output, threads, None)
    }

    pub(crate) fn apply_root(
        &mut self,
        input: &[f64],
        output: &mut [f64],
        adjoint: bool,
    ) -> Result<()> {
        self.apply_operator(
            input,
            output,
            1,
            None,
            if adjoint {
                Operator::RootAdjoint
            } else {
                Operator::Root
            },
        )
    }

    /// [`Self::apply`] with up to `threads` threads for wide blocks' products
    /// and, given a pool, contiguous groups of blocks below side 128 (whose
    /// products are sequential anyway) on the pool's workers.
    pub(crate) fn apply_pooled(
        &mut self,
        input: &[f64],
        output: &mut [f64],
        threads: usize,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<()> {
        self.apply_operator(input, output, threads, pool, Operator::Full)
    }

    fn apply_operator(
        &mut self,
        input: &[f64],
        output: &mut [f64],
        threads: usize,
        pool: Option<&rayon::ThreadPool>,
        op: Operator,
    ) -> Result<()> {
        let width = *self.offsets.last().unwrap();
        if input.len() != width || output.len() != width {
            return Err(Error::new("PSD operator dimension mismatch"));
        }
        crate::finite(input, "PSD operator input")?;
        for (&k, &gv) in self.scalar_at.iter().zip(&self.scalar_g) {
            // 1x1 block: G x G = (g x) g, the same two roundings as the 1x1
            // matmuls, or g x for the root operators.
            let v = gv * input[k];
            let v = if matches!(op, Operator::Full) {
                v * gv
            } else {
                v
            };
            if !v.is_finite() {
                return Err(Error::new("PSD operator output overflow"));
            }
            output[k] = v;
        }
        let groups = match pool {
            Some(pool) if self.dense.iter().all(|&b| self.blocks[b].nrows() < 128) => {
                let groups = crate::parallel::block_groups(
                    self.dense.iter().map(|&b| {
                        let n = self.blocks[b].nrows();
                        2 * n * n * n + 64 * n * n
                    }),
                    pool.current_num_threads(),
                );
                (!groups.is_empty()).then_some((pool, groups))
            }
            _ => None,
        };
        let Some((pool, groups)) = groups else {
            for &b in &self.dense {
                let range = self.offsets[b]..self.offsets[b + 1];
                apply_block(
                    &self.blocks[b],
                    &mut self.work[b],
                    &input[range.clone()],
                    &mut output[range],
                    threads,
                    op,
                )?;
            }
            return Ok(());
        };
        // Group g owns the blocks from its first dense block up to the next
        // group's first one, so the output and workspace split at block bounds.
        let mut bounds = vec![0];
        let mut first = 0;
        for &len in &groups[..groups.len() - 1] {
            first += len;
            bounds.push(self.dense[first]);
        }
        bounds.push(self.blocks.len());
        let offsets = &self.offsets;
        let blocks = &self.blocks;
        let dense = &self.dense;
        let mut results = vec![Ok(()); groups.len()];
        pool.scope(|scope| {
            let mut work = &mut self.work[..];
            let mut out = &mut output[..];
            let mut slots = &mut results[..];
            let mut dense_start = 0;
            for (g, &len) in groups.iter().enumerate() {
                let (lo, hi) = (bounds[g], bounds[g + 1]);
                let (w, rest) = work.split_at_mut(hi - lo);
                work = rest;
                let (o, rest) = out.split_at_mut(offsets[hi] - offsets[lo]);
                out = rest;
                let (slot, rest) = slots.split_at_mut(1);
                slots = rest;
                let mine = &dense[dense_start..dense_start + len];
                dense_start += len;
                scope.spawn(move |_| {
                    slot[0] = mine.iter().try_for_each(|&b| {
                        let range = offsets[b] - offsets[lo]..offsets[b + 1] - offsets[lo];
                        apply_block(
                            &blocks[b],
                            &mut w[b - lo],
                            &input[offsets[b]..offsets[b + 1]],
                            &mut o[range],
                            1,
                            op,
                        )
                    });
                });
            }
        });
        results.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The flat 1x1 path and the dense blocks, serial and on a pool, match
    /// each block applied on its own, after the blocks are replaced.
    #[test]
    fn apply_matches_blocks_applied_one_at_a_time() {
        let sides: Vec<usize> = (0..400)
            .map(|i| match i % 50 {
                0 => 40,
                7 => 23,
                13 => 2,
                _ => 1,
            })
            .collect();
        let mut state = 0x2545f4914f6cdd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % 2001) as f64 / 1000.0 - 1.0
        };
        let mut op = PsdBlockDiagonal::identity(&sides).unwrap();
        let mut values = Vec::new();
        for (b, &n) in sides.iter().enumerate() {
            let mut g = vec![0.0; n * n];
            for j in 0..n {
                for i in 0..=j {
                    let v = next() + if i == j { n as f64 } else { 0.0 };
                    g[i + j * n] = v;
                    g[j + i * n] = v;
                }
            }
            op.set_block_column_major(b, &g).unwrap();
            values.push(g);
        }
        let width = *op.offsets.last().unwrap();
        let input: Vec<f64> = (0..width).map(|_| next()).collect();
        let mut out = vec![0.0; width];
        op.apply_with_threads(&input, &mut out, 4).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(5)
            .build()
            .unwrap();
        let mut pooled = vec![0.0; width];
        op.apply_pooled(&input, &mut pooled, 5, Some(&pool))
            .unwrap();
        assert!(
            out.iter()
                .zip(&pooled)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        for (b, &n) in sides.iter().enumerate() {
            let mut one = PsdBlockDiagonal::identity(&[n]).unwrap();
            one.set_block_column_major(0, &values[b]).unwrap();
            let range = op.offsets[b]..op.offsets[b + 1];
            let mut expected = vec![0.0; range.len()];
            one.apply(&input[range.clone()], &mut expected).unwrap();
            assert!(
                out[range]
                    .iter()
                    .zip(&expected)
                    .all(|(a, e)| a.to_bits() == e.to_bits()),
                "block {b}"
            );
            if n == 1 {
                let g = values[b][0];
                assert_eq!(
                    expected[0].to_bits(),
                    ((g * input[op.offsets[b]]) * g).to_bits()
                );
            }
        }
    }

    #[test]
    fn unsquared_nt_factor_preserves_the_small_eigenspace() {
        // Orthogonal columns with singular-value ratio 1e5. For u=(1,-3),
        // G u = (10 b^2) u, hence H(u u') = (10 b^2)^2 u u'.
        let (a, b) = (1e4, 0.1);
        let r = [3.0 * a, a, b, -3.0 * b];
        let cross = 3.0 * a * a - 3.0 * b * b;
        let g = [9.0 * a * a + b * b, cross, cross, a * a + 9.0 * b * b];
        let x = [1.0, -3.0 * std::f64::consts::SQRT_2, 9.0];
        let mut scaling = PsdBlockDiagonal::identity(&[2]).unwrap();
        scaling.set_nt_scaling(0, &g, &r, true).unwrap();
        let mut result = [0.0; 3];
        scaling.apply(&x, &mut result).unwrap();
        for (v, xi) in result.iter().zip(x) {
            assert!((v - 100.0 * b.powi(4) * xi).abs() < 1e-10, "{result:?}");
        }
        scaling.set_block_column_major(0, &g).unwrap();
        assert!(!scaling.uses_nt_factor());
        scaling.apply(&x, &mut result).unwrap();
        assert!((result[0] - 100.0 * b.powi(4)).abs() > 1e-8);
    }
}
