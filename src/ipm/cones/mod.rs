//! Symmetric cone product for the native SDP IPM:
//! `Zero`, `Nonnegative`, `SecondOrder`, `RealPsd`, and `HermitianPsd`.
pub(crate) mod hermitian_psd;
#[cfg(feature = "native-lapack")]
pub(crate) mod native_eigen;
pub(crate) mod real_psd;
pub(crate) mod soc;

pub(crate) use hermitian_psd::{HermitianEigenChecker, HermitianPsdCone};
pub use real_psd::RealPsdCone;
pub(crate) use real_psd::triangular_number;
pub use soc::SecondOrderCone;
pub(crate) use soc::soc_violation;

use colmat::dyn_stack::{MemBuffer, MemStack};
use colmat::linalg::cholesky::llt::factor::{cholesky_in_place, cholesky_in_place_scratch};
use colmat::traits::ComplexField;
use std::ops::Range;

/// The cap test overwrites one cone-owned matrix and reuses this LLT workspace.
struct StepCholesky(MemBuffer);
impl StepCholesky {
    fn new<T: ComplexField>(side: usize) -> Self {
        Self(MemBuffer::new(cholesky_in_place_scratch::<T>(
            side,
            colmat::Par::Seq.shape(),
            Default::default(),
        )))
    }

    fn positive<T: ComplexField<Real = f64>>(&mut self, side: usize, a: &mut [T]) -> bool {
        cholesky_in_place(
            colmat::MatMut::from_column_major_slice_mut(a, side, side),
            Default::default(),
            colmat::Par::Seq,
            MemStack::new(&mut self.0),
            Default::default(),
        )
        .is_ok()
            && a.chunks_exact(side).enumerate().all(|(j, col)| {
                T::real_part_impl(&col[j]) > 0.0 && col[j..].iter().all(T::is_finite_impl)
            })
    }
}

/// Specification of one primitive cone in a canonical SDP problem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConeSpec {
    /// Zero cone (equality constraints).
    Zero(usize),
    /// Nonnegative orthant.
    Nonnegative(usize),
    /// Second-order (Lorentz) cone of dimension `d` (`t >= ||u||_2`).
    SecondOrder(usize),
    /// Real symmetric PSD cone of order `n` (packed upper triangle `n(n+1)/2`).
    RealPsd(usize),
    /// Complex Hermitian PSD cone of order `n` (packed real/imag `n^2`).
    HermitianPsd(usize),
}

impl ConeSpec {
    pub(crate) fn nvars(self) -> usize {
        match self {
            Self::Zero(d) | Self::Nonnegative(d) | Self::SecondOrder(d) => d,
            Self::RealPsd(n) => triangular_number(n),
            Self::HermitianPsd(n) => n * n,
        }
    }
}

/// Collapse consecutive `Zero` or `Nonnegative` cones and drop zero-dimensional entries.
pub(crate) fn collapse_cones(specs: &[ConeSpec]) -> Vec<ConeSpec> {
    let mut out: Vec<ConeSpec> = Vec::with_capacity(specs.len());
    for &spec in specs {
        if spec.nvars() == 0 {
            continue;
        }
        match (out.last_mut(), spec) {
            (Some(ConeSpec::Zero(a)), ConeSpec::Zero(b)) => *a += b,
            (Some(ConeSpec::Nonnegative(a)), ConeSpec::Nonnegative(b)) => *a += b,
            _ => out.push(spec),
        }
    }
    out
}

pub(crate) struct NonnegativeCone {
    dim: usize,
    w: Vec<f64>,
    lambda: Vec<f64>,
}

impl NonnegativeCone {
    pub(crate) fn new(dim: usize) -> Self {
        Self {
            dim,
            w: vec![0.0; dim],
            lambda: vec![0.0; dim],
        }
    }

    pub(crate) fn numel(&self) -> usize {
        self.dim
    }

    pub(crate) fn get_hs(&self, out: &mut [f64]) {
        for (dst, &wi) in out.iter_mut().zip(&self.w) {
            *dst = wi * wi;
        }
    }
}

pub(crate) enum ConeBlock {
    Zero(usize),
    Nonnegative(NonnegativeCone),
    SecondOrder(SecondOrderCone),
    RealPsd(RealPsdCone),
    HermitianPsd(HermitianPsdCone),
}

impl ConeBlock {
    pub(crate) fn degree(&self) -> usize {
        match self {
            Self::Zero(_) => 0,
            Self::Nonnegative(c) => c.dim,
            Self::SecondOrder(c) => c.degree(),
            Self::RealPsd(c) => c.degree(),
            Self::HermitianPsd(c) => c.degree(),
        }
    }

    pub(crate) fn numel(&self) -> usize {
        match self {
            Self::Zero(d) => *d,
            Self::Nonnegative(c) => c.dim,
            Self::SecondOrder(c) => c.numel(),
            Self::RealPsd(c) => c.numel(),
            Self::HermitianPsd(c) => c.numel(),
        }
    }

    pub(crate) fn hs_is_diagonal(&self) -> bool {
        matches!(self, Self::Zero(_) | Self::Nonnegative(_))
    }

    pub(crate) fn hs_entries(&self) -> usize {
        if self.hs_is_diagonal() {
            self.numel()
        } else {
            triangular_number(self.numel())
        }
    }
}

/// Composite product of symmetric cones in contiguous row order.
pub(crate) struct CompositeCone {
    pub(crate) cones: Vec<ConeBlock>,
    pub(crate) ranges: Vec<Range<usize>>,
    degree: usize,
    numel: usize,
    groups: Vec<usize>,
}

impl CompositeCone {
    #[cfg(test)]
    pub(crate) fn new(specs: &[ConeSpec], implicit_psd: bool) -> Self {
        Self::with_threads(specs, implicit_psd, 1)
    }

    pub(crate) fn with_threads(specs: &[ConeSpec], implicit_psd: bool, threads: usize) -> Self {
        let threads = crate::parallel::worker_count(threads);
        let groups = if threads > 1 {
            crate::parallel::block_groups(
                specs.iter().map(|spec| match spec {
                    ConeSpec::RealPsd(n) | ConeSpec::HermitianPsd(n) if *n > 1 => {
                        n.saturating_pow(3)
                    }
                    _ => 0,
                }),
                threads,
            )
        } else {
            Vec::new()
        };
        let inner_threads = if groups.is_empty() { threads } else { 1 };
        let mut cones = Vec::with_capacity(specs.len());
        let mut ranges = Vec::with_capacity(specs.len());
        let mut offset = 0usize;
        let mut degree = 0usize;
        for &spec in specs {
            let mut block = match spec {
                ConeSpec::Zero(d) => ConeBlock::Zero(d),
                ConeSpec::Nonnegative(d) => ConeBlock::Nonnegative(NonnegativeCone::new(d)),
                ConeSpec::SecondOrder(d) => ConeBlock::SecondOrder(SecondOrderCone::new(d)),
                ConeSpec::RealPsd(n) => ConeBlock::RealPsd(RealPsdCone::new(n, implicit_psd)),
                ConeSpec::HermitianPsd(n) => ConeBlock::HermitianPsd(HermitianPsdCone::new(n)),
            };
            match &mut block {
                ConeBlock::RealPsd(c) => c.threads = inner_threads,
                ConeBlock::HermitianPsd(c) => c.threads = inner_threads,
                _ => {}
            }
            let len = block.numel();
            degree += block.degree();
            ranges.push(offset..offset + len);
            offset += len;
            cones.push(block);
        }
        Self {
            cones,
            ranges,
            degree,
            numel: offset,
            groups,
        }
    }

    /// Each worker owns consecutive cones and the corresponding segments of
    /// every output. Input ranges remain in the original row coordinates.
    fn fold_blocks<const N: usize, T: Send + Sync + Copy>(
        &mut self,
        mut outputs: [&mut [f64]; N],
        initial: T,
        combine: impl Fn(T, T) -> T,
        op: impl Fn(T, &mut ConeBlock, Range<usize>, [&mut [f64]; N]) -> T + Sync,
    ) -> T {
        let run =
            |cones: &mut [ConeBlock], ranges: &[Range<usize>], mut outputs: [&mut [f64]; N]| {
                let mut acc = initial;
                for (cone, rng) in cones.iter_mut().zip(ranges) {
                    let parts = outputs
                        .each_mut()
                        .map(|buf| buf.split_off_mut(..rng.len()).unwrap());
                    acc = op(acc, cone, rng.clone(), parts);
                }
                acc
            };
        if self.groups.is_empty() {
            return run(&mut self.cones, &self.ranges, outputs);
        }
        std::thread::scope(|scope| {
            let mut workers = Vec::with_capacity(self.groups.len() - 1);
            let mut cones = self.cones.as_mut_slice();
            let mut ranges = self.ranges.as_slice();
            for &count in &self.groups[..self.groups.len() - 1] {
                let (group, rest) = cones.split_at_mut(count);
                cones = rest;
                let (rows, rest) = ranges.split_at(count);
                ranges = rest;
                let width = rows[count - 1].end - rows[0].start;
                let parts = outputs
                    .each_mut()
                    .map(|buf| buf.split_off_mut(..width).unwrap());
                let run = &run;
                workers.push(scope.spawn(move || run(group, rows, parts)));
            }
            let tail = run(cones, ranges, outputs);
            workers
                .into_iter()
                .map(|w| w.join().unwrap())
                .fold(tail, combine)
        })
    }

    pub(crate) fn degree(&self) -> usize {
        self.degree
    }

    pub(crate) fn numel(&self) -> usize {
        self.numel
    }

    pub(crate) fn iter(&self) -> std::slice::Iter<'_, ConeBlock> {
        self.cones.iter()
    }

    pub(crate) fn rectify_equilibration(&self, delta: &mut [f64], e: &[f64]) -> bool {
        let mut any = false;
        for (cone, rng) in self.cones.iter().zip(&self.ranges) {
            let d = &mut delta[rng.clone()];
            let es = &e[rng.clone()];
            let changed = match cone {
                ConeBlock::Zero(_) | ConeBlock::Nonnegative(_) => {
                    d.fill(1.0);
                    false
                }
                ConeBlock::SecondOrder(c) => c.rectify_equilibration(d, es),
                ConeBlock::RealPsd(c) => c.rectify_equilibration(d, es),
                ConeBlock::HermitianPsd(c) => c.rectify_equilibration(d, es),
            };
            any |= changed;
        }
        any
    }

    pub(crate) fn margins(&mut self, z: &[f64]) -> (f64, f64) {
        let mut min_margin = f64::MAX;
        let mut pos_margin = 0.0;
        for (cone, rng) in self.cones.iter_mut().zip(&self.ranges) {
            let zs = &z[rng.clone()];
            let (a, b) = match cone {
                ConeBlock::Zero(_) => (f64::MAX, 0.0),
                ConeBlock::Nonnegative(_) => {
                    let mut mn = f64::INFINITY;
                    let mut ps = 0.0;
                    for &v in zs {
                        mn = mn.min(v);
                        ps += v.max(0.0);
                    }
                    (mn, ps)
                }
                ConeBlock::SecondOrder(c) => c.margins(zs),
                ConeBlock::RealPsd(c) => c.margins(zs),
                ConeBlock::HermitianPsd(c) => c.margins(zs),
            };
            if a.is_nan() || b.is_nan() {
                return (f64::NAN, f64::NAN);
            }
            min_margin = min_margin.min(a);
            pos_margin += b;
        }
        (min_margin, pos_margin)
    }

    pub(crate) fn scaled_unit_shift(&self, z: &mut [f64], alpha: f64, primal: bool) {
        for (cone, rng) in self.cones.iter().zip(&self.ranges) {
            let zs = &mut z[rng.clone()];
            match cone {
                ConeBlock::Zero(_) => {
                    if primal {
                        zs.fill(0.0);
                    }
                }
                ConeBlock::Nonnegative(_) => {
                    for v in zs {
                        *v += alpha;
                    }
                }
                ConeBlock::SecondOrder(c) => c.scaled_unit_shift(zs, alpha),
                ConeBlock::RealPsd(c) => c.scaled_unit_shift(zs, alpha),
                ConeBlock::HermitianPsd(c) => c.scaled_unit_shift(zs, alpha),
            }
        }
    }

    pub(crate) fn set_identity_scaling(&mut self) {
        for cone in &mut self.cones {
            match cone {
                ConeBlock::Zero(_) => {}
                ConeBlock::Nonnegative(c) => c.w.fill(1.0),
                ConeBlock::SecondOrder(c) => c.set_identity_scaling(),
                ConeBlock::RealPsd(c) => c.set_identity_scaling(),
                ConeBlock::HermitianPsd(c) => c.set_identity_scaling(),
            }
        }
    }

    pub(crate) fn update_scaling(&mut self, s: &[f64], z: &[f64]) -> bool {
        self.fold_blocks(
            [],
            true,
            |a, b| a && b,
            |ok, cone, rng, []| {
                let ss = &s[rng.clone()];
                let zs = &z[rng.clone()];
                ok && match cone {
                    ConeBlock::Zero(_) => true,
                    ConeBlock::Nonnegative(c) => {
                        let mut valid = true;
                        for ((lam, w), (&si, &zi)) in
                            c.lambda.iter_mut().zip(&mut c.w).zip(ss.iter().zip(zs))
                        {
                            if !si.is_finite() || !zi.is_finite() || si <= 0.0 || zi <= 0.0 {
                                valid = false;
                                break;
                            }
                            *lam = (si * zi).sqrt();
                            *w = (si / zi).sqrt();
                        }
                        valid
                    }
                    ConeBlock::SecondOrder(c) => c.update_scaling(ss, zs),
                    ConeBlock::RealPsd(c) => c.update_scaling(ss, zs),
                    ConeBlock::HermitianPsd(c) => c.update_scaling(ss, zs),
                }
            },
        )
    }

    pub(crate) fn get_hs(&self, hs_blocks: &mut [f64]) {
        let mut ptr = 0usize;
        for cone in &self.cones {
            let len = cone.hs_entries();
            let dst = &mut hs_blocks[ptr..ptr + len];
            match cone {
                ConeBlock::Zero(_) => dst.fill(0.0),
                ConeBlock::Nonnegative(c) => c.get_hs(dst),
                ConeBlock::SecondOrder(c) => c.get_hs(dst),
                ConeBlock::RealPsd(c) => c.get_hs(dst),
                ConeBlock::HermitianPsd(c) => c.get_hs(dst),
            }
            ptr += len;
        }
        debug_assert_eq!(ptr, hs_blocks.len());
    }

    pub(crate) fn mul_hs(&mut self, y: &mut [f64], x: &[f64]) {
        self.fold_blocks(
            [y],
            (),
            |(), ()| (),
            |(), cone, rng, [ys]| {
                let xs = &x[rng.clone()];
                match cone {
                    ConeBlock::Zero(_) => ys.fill(0.0),
                    ConeBlock::Nonnegative(c) => {
                        for (yi, (&wi, &xi)) in ys.iter_mut().zip(c.w.iter().zip(xs)) {
                            *yi = wi * (wi * xi);
                        }
                    }
                    ConeBlock::SecondOrder(c) => c.mul_hs(ys, xs),
                    ConeBlock::RealPsd(c) => c.mul_hs(ys, xs),
                    ConeBlock::HermitianPsd(c) => c.mul_hs(ys, xs),
                }
            },
        )
    }

    /// Exact nonnegative quadratic form `z^T H_s z = ||W z||_2^2`.
    pub(crate) fn quad_form_hs(&mut self, z: &[f64]) -> f64 {
        let mut total = 0.0;
        for (cone, rng) in self.cones.iter_mut().zip(&self.ranges) {
            let zs = &z[rng.clone()];
            total += match cone {
                ConeBlock::Zero(_) => 0.0,
                ConeBlock::Nonnegative(c) => {
                    c.w.iter()
                        .zip(zs)
                        .map(|(&wi, &zi)| {
                            let v = wi * zi;
                            v * v
                        })
                        .sum()
                }
                ConeBlock::SecondOrder(c) => c.quad_form_hs(zs),
                ConeBlock::RealPsd(c) => c.quad_form_hs(zs),
                ConeBlock::HermitianPsd(c) => c.quad_form_hs(zs),
            };
        }
        total
    }

    pub(crate) fn affine_ds(&self, ds: &mut [f64]) {
        for (cone, rng) in self.cones.iter().zip(&self.ranges) {
            let d = &mut ds[rng.clone()];
            match cone {
                ConeBlock::Zero(_) => d.fill(0.0),
                ConeBlock::Nonnegative(c) => {
                    for (di, &li) in d.iter_mut().zip(&c.lambda) {
                        *di = li * li;
                    }
                }
                ConeBlock::SecondOrder(c) => c.affine_ds(d),
                ConeBlock::RealPsd(c) => c.affine_ds(d),
                ConeBlock::HermitianPsd(c) => c.affine_ds(d),
            }
        }
    }

    pub(crate) fn combined_ds_shift(
        &mut self,
        shift: &mut [f64],
        step_z: &mut [f64],
        step_s: &mut [f64],
        sigma_mu: f64,
    ) {
        self.fold_blocks(
            [shift, step_z, step_s],
            (),
            |(), ()| (),
            |(), cone, _, [sh, dz, ds]| match cone {
                ConeBlock::Zero(_) => sh.fill(0.0),
                ConeBlock::Nonnegative(c) => {
                    for (((shi, dzi), dsi), &wi) in sh
                        .iter_mut()
                        .zip(dz.iter_mut())
                        .zip(ds.iter_mut())
                        .zip(&c.w)
                    {
                        let wz = wi * *dzi;
                        let wis = *dsi / wi;
                        *shi = wz * wis - sigma_mu;
                    }
                }
                ConeBlock::SecondOrder(c) => c.combined_ds_shift(sh, dz, ds, sigma_mu),
                ConeBlock::RealPsd(c) => c.combined_ds_shift(sh, dz, ds, sigma_mu),
                ConeBlock::HermitianPsd(c) => c.combined_ds_shift(sh, dz, ds, sigma_mu),
            },
        )
    }

    pub(crate) fn ds_from_dz_offset(
        &mut self,
        out: &mut [f64],
        ds: &[f64],
        work: &mut [f64],
        z: &[f64],
    ) {
        self.fold_blocks(
            [out, work],
            (),
            |(), ()| (),
            |(), cone, rng, [o, w]| {
                let d = &ds[rng.clone()];
                let zs = &z[rng.clone()];
                match cone {
                    ConeBlock::Zero(_) => o.fill(0.0),
                    ConeBlock::Nonnegative(_) => {
                        for (oi, (&di, &zi)) in o.iter_mut().zip(d.iter().zip(zs)) {
                            *oi = di / zi;
                        }
                    }
                    ConeBlock::SecondOrder(c) => c.ds_from_dz_offset(o, d, w),
                    ConeBlock::RealPsd(c) => c.ds_from_dz_offset(o, d, w),
                    ConeBlock::HermitianPsd(c) => c.ds_from_dz_offset(o, d, w),
                }
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gondzio_rhs_shift(
        &mut self,
        out: &mut [f64],
        dz: &[f64],
        ds: &[f64],
        z: &[f64],
        s: &[f64],
        alpha: f64,
        lo: f64,
        hi: f64,
    ) -> bool {
        self.fold_blocks(
            [out],
            true,
            |a, b| a && b,
            |ok, cone, rng, [o]| {
                let dzs = &dz[rng.clone()];
                let dss = &ds[rng.clone()];
                let zs = &z[rng.clone()];
                let ss = &s[rng.clone()];
                ok && match cone {
                    ConeBlock::Zero(_) => {
                        o.fill(0.0);
                        true
                    }
                    ConeBlock::Nonnegative(_) => {
                        let mut finite = true;
                        for i in 0..o.len() {
                            let v = (ss[i] + alpha * dss[i]) * (zs[i] + alpha * dzs[i]);
                            if !v.is_finite() {
                                finite = false;
                                break;
                            }
                            o[i] = gondzio_delta(v, lo, hi);
                        }
                        finite
                    }
                    ConeBlock::SecondOrder(c) => c.gondzio_rhs_shift(o, dzs, dss, alpha, lo, hi),
                    ConeBlock::RealPsd(c) => c.gondzio_rhs_shift(o, dzs, dss, alpha, lo, hi),
                    ConeBlock::HermitianPsd(c) => c.gondzio_rhs_shift(o, dzs, dss, alpha, lo, hi),
                }
            },
        )
    }

    pub(crate) fn step_length(
        &mut self,
        dz: &[f64],
        ds: &[f64],
        z: &[f64],
        s: &[f64],
        cap: f64,
    ) -> (f64, f64) {
        self.fold_blocks(
            [],
            (cap, cap),
            |(az, a_s), (bz, b_s)| (az.min(bz), a_s.min(b_s)),
            |(az, a_s), cone, rng, []| {
                let dzs = &dz[rng.clone()];
                let dss = &ds[rng.clone()];
                let zs = &z[rng.clone()];
                let ss = &s[rng.clone()];
                let (lz, ls) = match cone {
                    ConeBlock::Zero(_) => (az, a_s),
                    ConeBlock::Nonnegative(_) => {
                        let mut tz = az;
                        let mut ts = a_s;
                        for i in 0..zs.len() {
                            if dzs[i] < 0.0 {
                                tz = tz.min(-zs[i] / dzs[i]);
                            }
                            if dss[i] < 0.0 {
                                ts = ts.min(-ss[i] / dss[i]);
                            }
                        }
                        (tz, ts)
                    }
                    ConeBlock::SecondOrder(c) => c.step_length(dzs, dss, zs, ss, az.min(a_s)),
                    ConeBlock::RealPsd(c) => c.step_length(dzs, dss, az.min(a_s)),
                    ConeBlock::HermitianPsd(c) => c.step_length(dzs, dss, az.min(a_s)),
                };
                (az.min(lz), a_s.min(ls))
            },
        )
    }
}

/// Negative of the Gondzio corrector's target change for one complementarity
/// product (or eigenvalue) `v` of the trial point: `v - clamp(v, lo, hi)`,
/// except that a product far above `hi` is asked to fall by at most `hi`
/// (Gondzio 1996). Without that cap a few products at 1e3 times the target
/// dominate the corrector, which then rarely lengthens the step: on pw_P3_n,
/// pw_P2_n and pj_P2 the two block-Schur correctors saved 6 iterations
/// against none (48 -> 42 on pw_P3_n); with the cap and four correctors
/// the three take 33 / 29 / 46 instead of 42 / 32 / 49.
pub(crate) fn gondzio_delta(v: f64, lo: f64, hi: f64) -> f64 {
    (v - v.clamp(lo, hi)).min(hi)
}

#[cfg(test)]
mod gondzio_tests {
    use super::gondzio_delta;

    #[test]
    fn gondzio_target_change_is_capped_above() {
        let (lo, hi) = (0.1, 10.0);
        // Inside the band: no change.
        assert_eq!(gondzio_delta(1.0, lo, hi), 0.0);
        // Below: raised to `lo`.
        assert!((gondzio_delta(0.04, lo, hi) - (0.04 - 0.1)).abs() < 1e-15);
        // Somewhat above: lowered to `hi`.
        assert_eq!(gondzio_delta(15.0, lo, hi), 5.0);
        // Far above: lowered by at most `hi`.
        assert_eq!(gondzio_delta(1e3, lo, hi), 10.0);
    }
}
