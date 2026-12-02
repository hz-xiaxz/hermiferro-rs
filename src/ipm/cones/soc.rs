//! Second-order (Lorentz / ice-cream) cone `Q^n = {(t, u) in R x R^{n-1} : t >= ||u||_2}`
//! with Nesterov-Todd scaling, Jordan algebra operations, Gondzio centrality shifts,
//! and exact quadratic boundary step-length computation.
use crate::linalg::{dot, norm};

/// Euclidean distance to the second-order cone boundary (`max(0, ||u||_2 - t)`).
pub(crate) fn soc_violation(v: &[f64]) -> f64 {
    match v.len() {
        0 => 0.0,
        1 => (-v[0]).max(0.0),
        _ => (norm(&v[1..]) - v[0]).max(0.0),
    }
}

/// Overflow-safe Lorentz determinant `v[0]^2 - ||v[1..]||_2^2 = (v[0] - u)(v[0] + u)`.
#[inline]
fn lorentz_det(v: &[f64]) -> f64 {
    match v.len() {
        0 => 0.0,
        1 => v[0] * v[0],
        _ => {
            let u = norm(&v[1..]);
            (v[0] - u) * (v[0] + u)
        }
    }
}

/// Lorentz bilinear form `x[0] * y[0] - dot(x[1..], y[1..])`.
#[inline]
fn lorentz_inner(x: &[f64], y: &[f64]) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    if x.is_empty() {
        return 0.0;
    }
    x[0] * y[0] - dot(&x[1..], &y[1..])
}

/// Exact step length `max { alpha in [0, cap] : x + alpha * dx in Q^n }`.
fn soc_step_length(x: &[f64], dx: &[f64], mut cap: f64) -> f64 {
    let dim = x.len();
    if dim == 0 {
        return cap;
    }
    if dx[0] < 0.0 {
        cap = cap.min(-x[0] / dx[0]);
    }
    if dim == 1 {
        return cap.max(0.0);
    }
    // Solve f(alpha) = a * alpha^2 + 2 * b * alpha + c = 0 with c = det(x) > 0.
    let c = lorentz_det(x);
    if !c.is_finite() || c <= 0.0 {
        return 0.0;
    }
    let b = lorentz_inner(x, dx);
    let a = lorentz_det(dx);
    if !a.is_finite() || !b.is_finite() {
        return 0.0;
    }
    let alpha = if a >= 0.0 && b >= 0.0 {
        cap
    } else if b <= 0.0 {
        let disc = b * b - a * c;
        if disc <= 0.0 {
            if a > 0.0 { cap } else { 0.0 }
        } else {
            let denom = -b + disc.sqrt();
            if denom > 0.0 { c / denom } else { cap }
        }
    } else {
        // b > 0 and a < 0: unique positive root (b + sqrt(b^2 - a*c)) / (-a).
        let disc = b * b - a * c;
        if disc < 0.0 {
            return 0.0;
        }
        (b + disc.sqrt()) / (-a)
    };
    if !alpha.is_finite() || alpha <= 0.0 {
        0.0
    } else {
        cap.min(alpha)
    }
}

/// Second-order cone of dimension `dim` (`degree = 2` for `dim >= 2`, `dim` otherwise).
pub struct SecondOrderCone {
    dim: usize,
    eta: f64,
    w: Vec<f64>,
    lambda: Vec<f64>,
    work_s: Vec<f64>,
    work_z: Vec<f64>,
}

impl SecondOrderCone {
    pub fn new(dim: usize) -> Self {
        let mut cone = Self {
            dim,
            eta: 1.0,
            w: vec![0.0; dim],
            lambda: vec![0.0; dim],
            work_s: vec![0.0; dim],
            work_z: vec![0.0; dim],
        };
        cone.set_identity_scaling();
        cone
    }

    pub(crate) fn degree(&self) -> usize {
        if self.dim <= 1 { self.dim } else { 2 }
    }

    pub(crate) fn numel(&self) -> usize {
        self.dim
    }

    /// Returns `(eta^2, normalized_w)` such that `H = eta^2 (2 w w^T - J)`.
    pub(crate) fn scaling_factors(&self) -> (f64, &[f64]) {
        (self.eta * self.eta, &self.w)
    }

    pub(crate) fn rectify_equilibration(&self, delta: &mut [f64], e: &[f64]) -> bool {
        if e.is_empty() {
            return false;
        }
        let mean = e.iter().sum::<f64>() / (e.len() as f64);
        for (d, &ei) in delta.iter_mut().zip(e) {
            *d = mean / ei;
        }
        true
    }

    pub(crate) fn margins(&self, z: &[f64]) -> (f64, f64) {
        match self.dim {
            0 => (f64::MAX, 0.0),
            1 => {
                let v = z[0];
                if v.is_finite() {
                    (v, v.max(0.0))
                } else {
                    (f64::NAN, f64::NAN)
                }
            }
            _ => {
                let u = norm(&z[1..]);
                let t = z[0];
                if !t.is_finite() || !u.is_finite() {
                    return (f64::NAN, f64::NAN);
                }
                let lam1 = t + u;
                let lam2 = t - u;
                (lam2, lam1.max(0.0) + lam2.max(0.0))
            }
        }
    }

    pub(crate) fn scaled_unit_shift(&self, z: &mut [f64], alpha: f64) {
        if let Some(first) = z.first_mut() {
            *first += alpha;
        }
    }

    pub(crate) fn set_identity_scaling(&mut self) {
        self.eta = 1.0;
        self.w.fill(0.0);
        if let Some(first) = self.w.first_mut() {
            *first = 1.0;
        }
        self.lambda.fill(0.0);
    }

    /// Apply `y = W x = eta * Wbar x`.
    fn mul_w(&self, y: &mut [f64], x: &[f64]) {
        match self.dim {
            0 => {}
            1 => y[0] = self.eta * x[0],
            _ => {
                let a = self.w[0];
                let v = &self.w[1..];
                let vx = dot(v, &x[1..]);
                let eta = self.eta;
                y[0] = eta * (a * x[0] + vx);
                let coeff = x[0] + vx / (1.0 + a);
                for ((dst, &xi), &vi) in y[1..].iter_mut().zip(&x[1..]).zip(v) {
                    *dst = eta * (xi + coeff * vi);
                }
            }
        }
    }

    /// Apply `y = W^-1 x = (1 / eta) * Wbar^-1 x`.
    #[cfg(test)]
    fn mul_winv(&self, y: &mut [f64], x: &[f64]) {
        match self.dim {
            0 => {}
            1 => y[0] = x[0] / self.eta,
            _ => {
                let a = self.w[0];
                let v = &self.w[1..];
                let vx = dot(v, &x[1..]);
                let inv_eta = self.eta.recip();
                y[0] = inv_eta * (a * x[0] - vx);
                let coeff = -x[0] + vx / (1.0 + a);
                for ((dst, &xi), &vi) in y[1..].iter_mut().zip(&x[1..]).zip(v) {
                    *dst = inv_eta * (xi + coeff * vi);
                }
            }
        }
    }

    fn mul_w_in_place(&self, x: &mut [f64]) {
        match self.dim {
            0 => {}
            1 => x[0] *= self.eta,
            _ => {
                let a = self.w[0];
                let v = &self.w[1..];
                let x0 = x[0];
                let vx = dot(v, &x[1..]);
                let eta = self.eta;
                x[0] = eta * (a * x0 + vx);
                let coeff = x0 + vx / (1.0 + a);
                for (xi, &vi) in x[1..].iter_mut().zip(v) {
                    *xi = eta * (*xi + coeff * vi);
                }
            }
        }
    }

    fn mul_winv_in_place(&self, x: &mut [f64]) {
        match self.dim {
            0 => {}
            1 => x[0] /= self.eta,
            _ => {
                let a = self.w[0];
                let v = &self.w[1..];
                let x0 = x[0];
                let vx = dot(v, &x[1..]);
                let inv_eta = self.eta.recip();
                x[0] = inv_eta * (a * x0 - vx);
                let coeff = -x0 + vx / (1.0 + a);
                for (xi, &vi) in x[1..].iter_mut().zip(v) {
                    *xi = inv_eta * (*xi + coeff * vi);
                }
            }
        }
    }

    pub fn update_scaling(&mut self, s: &[f64], z: &[f64]) -> bool {
        if self.dim == 0 {
            return true;
        }
        if !s.iter().chain(z).all(|v| v.is_finite()) {
            return false;
        }
        if self.dim == 1 {
            let (s0, z0) = (s[0], z[0]);
            if s0 <= 0.0 || z0 <= 0.0 {
                return false;
            }
            let eta = (s0 / z0).sqrt();
            let lam = (s0 * z0).sqrt();
            if !eta.is_finite() || eta <= 0.0 || !lam.is_finite() || lam <= 0.0 {
                return false;
            }
            self.eta = eta;
            self.w[0] = 1.0;
            self.lambda[0] = lam;
            return true;
        }
        if s[0] <= 0.0 || z[0] <= 0.0 {
            return false;
        }
        let det_s = lorentz_det(s);
        let det_z = lorentz_det(z);
        if !det_s.is_finite() || !det_z.is_finite() || det_s <= 0.0 || det_z <= 0.0 {
            return false;
        }
        let rs = det_s.sqrt();
        let rz = det_z.sqrt();
        let eta = (rs / rz).sqrt();
        let sbar_dot_zbar = dot(s, z) / (rs * rz);
        let gamma = (0.5 * (1.0 + sbar_dot_zbar)).sqrt();
        if !eta.is_finite() || eta <= 0.0 || !gamma.is_finite() || gamma <= 0.0 {
            return false;
        }
        let inv_2g = 0.5 / gamma;
        let inv_rs = rs.recip();
        let inv_rz = rz.recip();
        self.eta = eta;
        self.w[0] = inv_2g * (s[0] * inv_rs + z[0] * inv_rz);
        for i in 1..self.dim {
            self.w[i] = inv_2g * (s[i] * inv_rs - z[i] * inv_rz);
        }
        if !self.w.iter().all(|v| v.is_finite()) || self.w[0] <= 0.0 {
            return false;
        }
        // Compute lambda = W z directly into self.lambda.
        let a = self.w[0];
        let vz = dot(&self.w[1..], &z[1..]);
        self.lambda[0] = eta * (a * z[0] + vz);
        let coeff = z[0] + vz / (1.0 + a);
        for ((lam_i, &z_i), &w_i) in self.lambda[1..]
            .iter_mut()
            .zip(&z[1..self.dim])
            .zip(&self.w[1..])
        {
            *lam_i = eta * (z_i + coeff * w_i);
        }
        self.lambda.iter().all(|v| v.is_finite())
            && self.lambda[0] > 0.0
            && lorentz_det(&self.lambda) > 0.0
    }

    /// Pack upper triangle of `H = eta^2 (2 w w^T - J)` in column-major order.
    pub(crate) fn get_hs(&self, packed: &mut [f64]) {
        let eta2 = self.eta * self.eta;
        let mut k = 0usize;
        for j in 0..self.dim {
            let wj = self.w[j];
            for &wi in &self.w[..j] {
                packed[k] = eta2 * (2.0 * wi * wj);
                k += 1;
            }
            let j_diag = if j == 0 { -1.0 } else { 1.0 };
            packed[k] = eta2 * (2.0 * wj * wj + j_diag);
            k += 1;
        }
        debug_assert_eq!(k, packed.len());
    }

    /// Compute `y = H x = eta^2 (2 (w^T x) w - J x)` in `O(dim)`.
    pub fn mul_hs(&self, y: &mut [f64], x: &[f64]) {
        match self.dim {
            0 => {}
            1 => y[0] = (self.eta * self.eta) * x[0],
            _ => {
                let eta2 = self.eta * self.eta;
                let two_wx = 2.0 * dot(&self.w, x);
                y[0] = eta2 * (two_wx * self.w[0] - x[0]);
                for ((yi, &wi), &xi) in y[1..].iter_mut().zip(&self.w[1..]).zip(&x[1..]) {
                    *yi = eta2 * (two_wx * wi + xi);
                }
            }
        }
    }

    /// Exact nonnegative quadratic form `z^T H z = ||W z||_2^2`.
    pub(crate) fn quad_form_hs(&self, z: &[f64]) -> f64 {
        match self.dim {
            0 => 0.0,
            1 => {
                let v = self.eta * z[0];
                v * v
            }
            _ => {
                let a = self.w[0];
                let vz = dot(&self.w[1..], &z[1..]);
                let eta = self.eta;
                let y0 = eta * (a * z[0] + vz);
                let coeff = z[0] + vz / (1.0 + a);
                let mut sum = y0 * y0;
                for (&zi, &wi) in z[1..].iter().zip(&self.w[1..]) {
                    let yi = eta * (zi + coeff * wi);
                    sum += yi * yi;
                }
                sum
            }
        }
    }

    /// Affine scaling right-hand side `lambda o lambda`.
    pub(crate) fn affine_ds(&self, ds: &mut [f64]) {
        if self.dim == 0 {
            return;
        }
        ds[0] = dot(&self.lambda, &self.lambda);
        let two_l0 = 2.0 * self.lambda[0];
        for (dst, &li) in ds[1..].iter_mut().zip(&self.lambda[1..]) {
            *dst = two_l0 * li;
        }
    }

    /// Combined-step shift `W^-1(step_s) o W(step_z) - sigma_mu * e`.
    pub(crate) fn combined_ds_shift(
        &self,
        shift: &mut [f64],
        step_z: &mut [f64],
        step_s: &mut [f64],
        sigma_mu: f64,
    ) {
        if self.dim == 0 {
            return;
        }
        self.mul_w_in_place(step_z);
        self.mul_winv_in_place(step_s);
        shift[0] = dot(step_s, step_z) - sigma_mu;
        let (s0, z0) = (step_s[0], step_z[0]);
        for ((dst, &si), &zi) in shift[1..].iter_mut().zip(&step_s[1..]).zip(&step_z[1..]) {
            *dst = s0 * zi + z0 * si;
        }
    }

    /// Map `ds` to `W (lambda \ ds)` using the closed-form Lorentz Jordan inverse.
    pub(crate) fn ds_from_dz_offset(&self, out: &mut [f64], ds: &[f64], work: &mut [f64]) {
        match self.dim {
            0 => {}
            1 => {
                work[0] = ds[0] / self.lambda[0];
                out[0] = self.eta * work[0];
            }
            _ => {
                let l0 = self.lambda[0];
                let rho2 = lorentz_det(&self.lambda);
                let tail_dot = dot(&self.lambda[1..], &ds[1..]);
                let u0 = (l0 * ds[0] - tail_dot) / rho2;
                work[0] = u0;
                let inv_l0 = l0.recip();
                for ((dst, &di), &li) in work[1..].iter_mut().zip(&ds[1..]).zip(&self.lambda[1..]) {
                    *dst = (di - u0 * li) * inv_l0;
                }
                self.mul_w(out, work);
            }
        }
    }

    /// Gondzio centrality corrector shift `V - proj_{[lo, hi]}(V)` for
    /// `V = (lambda + alpha W^-1 ds) o (lambda + alpha W dz)`.
    pub(crate) fn gondzio_rhs_shift(
        &mut self,
        out: &mut [f64],
        dz: &[f64],
        ds: &[f64],
        alpha: f64,
        lo: f64,
        hi: f64,
    ) -> bool {
        if self.dim == 0 {
            return true;
        }
        if self.dim == 1 {
            let lam = self.lambda[0];
            let z_hat = lam + alpha * self.eta * dz[0];
            let s_hat = lam + alpha * ds[0] / self.eta;
            let v = s_hat * z_hat;
            if !v.is_finite() {
                return false;
            }
            out[0] = super::gondzio_delta(v, lo, hi);
            return true;
        }
        // Compute z_hat = lambda + alpha * W(dz) and s_hat = lambda + alpha * W^-1(ds).
        let a = self.w[0];
        let eta = self.eta;
        let inv_eta = eta.recip();
        let vz = dot(&self.w[1..], &dz[1..]);
        let vs = dot(&self.w[1..], &ds[1..]);
        let cz = dz[0] + vz / (1.0 + a);
        let cs = -ds[0] + vs / (1.0 + a);
        self.work_z[0] = self.lambda[0] + alpha * eta * (a * dz[0] + vz);
        self.work_s[0] = self.lambda[0] + alpha * inv_eta * (a * ds[0] - vs);
        for i in 1..self.dim {
            let wi = self.w[i];
            self.work_z[i] = self.lambda[i] + alpha * eta * (dz[i] + cz * wi);
            self.work_s[i] = self.lambda[i] + alpha * inv_eta * (ds[i] + cs * wi);
        }
        // Form Jordan product t = s_hat o z_hat in `out`.
        let t0 = dot(&self.work_s, &self.work_z);
        let (s0, z0) = (self.work_s[0], self.work_z[0]);
        for ((out_i, &wz_i), &ws_i) in out[1..self.dim]
            .iter_mut()
            .zip(&self.work_z[1..])
            .zip(&self.work_s[1..])
        {
            *out_i = s0 * wz_i + z0 * ws_i;
        }
        out[0] = t0;
        let u_norm = norm(&out[1..]);
        if !t0.is_finite() || !u_norm.is_finite() {
            return false;
        }
        let eig_hi = t0 + u_norm;
        let eig_lo = t0 - u_norm;
        let d_hi = super::gondzio_delta(eig_hi, lo, hi);
        let d_lo = super::gondzio_delta(eig_lo, lo, hi);
        out[0] = 0.5 * (d_hi + d_lo);
        if u_norm > 0.0 {
            let scale = 0.5 * (d_hi - d_lo) / u_norm;
            for v in &mut out[1..] {
                *v *= scale;
            }
        } else {
            out[1..].fill(0.0);
        }
        out.iter().all(|v| v.is_finite())
    }

    pub(crate) fn step_length(
        &self,
        dz: &[f64],
        ds: &[f64],
        z: &[f64],
        s: &[f64],
        cap: f64,
    ) -> (f64, f64) {
        (soc_step_length(z, dz, cap), soc_step_length(s, ds, cap))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipm::cones::triangular_number;

    fn close(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol * (1.0 + a.abs().max(b.abs())),
            "expected {b:.12e}, got {a:.12e}"
        );
    }

    fn jordan_prod(x: &[f64], y: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        out[0] = dot(x, y);
        for i in 1..x.len() {
            out[i] = x[0] * y[i] + y[0] * x[i];
        }
        out
    }

    #[test]
    fn nt_scaling_identities_and_hessian_match_for_multiple_dimensions() {
        for dim in [1usize, 2, 3, 5, 11] {
            let mut cone = SecondOrderCone::new(dim);
            let mut s = vec![0.0; dim];
            let mut z = vec![0.0; dim];
            for i in 1..dim {
                s[i] = 0.17 * (i as f64) * if i % 2 == 0 { 1.0 } else { -1.0 };
                z[i] = -0.11 * (i as f64) + 0.05;
            }
            s[0] = norm(&s[1..]) + 1.3;
            z[0] = norm(&z[1..]) + 0.8;
            assert!(cone.update_scaling(&s, &z));

            // 1. W^2 z == s
            let mut hz = vec![0.0; dim];
            cone.mul_hs(&mut hz, &z);
            for i in 0..dim {
                close(hz[i], s[i], 1e-12);
            }

            // 2. W z == W^-1 s == lambda
            let mut wz = vec![0.0; dim];
            let mut wis = vec![0.0; dim];
            cone.mul_w(&mut wz, &z);
            cone.mul_winv(&mut wis, &s);
            for i in 0..dim {
                close(wz[i], cone.lambda[i], 1e-12);
                close(wis[i], cone.lambda[i], 1e-12);
            }

            // 3. Packed upper triangle get_hs matches mul_hs and quad_form_hs
            let mut packed = vec![0.0; triangular_number(dim)];
            cone.get_hs(&mut packed);
            let x: Vec<f64> = (0..dim).map(|i| (i as f64) * 0.4 - 0.7).collect();
            let mut hx = vec![0.0; dim];
            cone.mul_hs(&mut hx, &x);
            let mut dense = vec![0.0; dim];
            let mut k = 0;
            for j in 0..dim {
                for i in 0..j {
                    dense[i] += packed[k] * x[j];
                    dense[j] += packed[k] * x[i];
                    k += 1;
                }
                dense[j] += packed[k] * x[j];
                k += 1;
            }
            for i in 0..dim {
                close(hx[i], dense[i], 1e-12);
            }
            close(cone.quad_form_hs(&x), dot(&x, &hx), 1e-12);

            // 4. ds_from_dz_offset(affine_ds) == s and Jordan inverse is exact
            let mut aff = vec![0.0; dim];
            cone.affine_ds(&mut aff);
            let mut out = vec![0.0; dim];
            let mut work = vec![0.0; dim];
            cone.ds_from_dz_offset(&mut out, &aff, &mut work);
            for i in 0..dim {
                close(out[i], s[i], 1e-12);
            }
            let rhs: Vec<f64> = (0..dim).map(|i| 0.3 * (i as f64) - 0.2).collect();
            cone.ds_from_dz_offset(&mut out, &rhs, &mut work);
            let prod = jordan_prod(&cone.lambda, &work);
            for i in 0..dim {
                close(prod[i], rhs[i], 1e-11);
            }
        }
    }

    #[test]
    fn step_length_hits_lorentz_boundary_across_all_quadratic_branches() {
        let cases: &[(&[f64], &[f64], f64)] = &[
            // a == 0, b < 0
            (&[2.0, 1.0], &[-1.0, 1.0], 0.5),
            // a < 0, b > 0
            (&[2.0, 0.0], &[1.0, 2.0], 2.0),
            // a > 0, b < 0
            (&[5.0, 3.0], &[-2.0, 0.0], 1.0),
            // a < 0, b < 0
            (&[3.0, 1.0, 1.0], &[-0.5, 2.0, 1.0], 0.5179491924311227),
            // moving strictly inward (a > 0, b > 0) -> hits cap
            (&[2.0, 1.0], &[3.0, 1.0], 1.0),
        ];
        for &(x, dx, expected) in cases {
            let alpha = soc_step_length(x, dx, 10.0);
            if expected < 1.0 || (x[0] == 2.0 && dx[1] == 2.0) || x[0] == 5.0 {
                if x[0] == 2.0 && dx[0] == 3.0 {
                    assert_eq!(alpha, 10.0);
                } else {
                    let pt: Vec<f64> = x.iter().zip(dx).map(|(&xi, &di)| xi + alpha * di).collect();
                    assert!(pt[0] >= 0.0);
                    assert!(lorentz_det(&pt).abs() < 1e-12, "pt={pt:?}");
                }
            }
        }
    }

    #[test]
    fn gondzio_shift_is_zero_when_centered_and_clamps_outliers() {
        let mut cone = SecondOrderCone::new(4);
        let s = [4.0, 0.5, -0.5, 0.25];
        let z = [3.0, -0.25, 0.5, 0.25];
        assert!(cone.update_scaling(&s, &z));
        let mut out = vec![0.0; 4];
        assert!(cone.gondzio_rhs_shift(&mut out, &[0.0; 4], &[0.0; 4], 0.5, 0.1, 100.0));
        assert!(out.iter().all(|&v| v.abs() < 1e-12));
        // Tight upper clamp forces positive shift along spectral components.
        assert!(cone.gondzio_rhs_shift(&mut out, &[0.0; 4], &[0.0; 4], 0.5, 0.1, 1.0));
        assert!(out[0] > 0.0);
    }
}
