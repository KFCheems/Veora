//! Pure-Rust cache-friendly `f32` neural primitives with exact analytical reverse-mode
//! backpropagation and AdamW optimization — zero Python, zero PyTorch, zero external BLAS.

/// Deterministic XorShift64 PRNG for reproducible neural weight initialization & mini-batching.
#[derive(Debug, Clone)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.max(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    #[inline]
    pub fn next_uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp());
    x * s
}

#[inline]
pub fn silu_grad(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x.clamp(-30.0, 30.0)).exp());
    s * (1.0 + x * (1.0 - s))
}

/// Dense affine layer stored row-major (`w[o * in_dim + i]`).
#[derive(Debug, Clone)]
pub struct LinearLayer {
    pub in_dim: usize,
    pub out_dim: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl LinearLayer {
    pub fn xavier(in_dim: usize, out_dim: usize, rng: &mut Rng64) -> Self {
        let limit = (6.0 / (in_dim + out_dim) as f32).sqrt();
        let mut w = Vec::with_capacity(in_dim * out_dim);
        for _ in 0..(in_dim * out_dim) {
            w.push(rng.next_uniform(-limit, limit));
        }
        Self {
            in_dim,
            out_dim,
            w,
            b: vec![0.0; out_dim],
        }
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.w.len() + self.b.len()
    }

    #[inline]
    pub fn forward(&self, x: &[f32], out: &mut [f32]) {
        for (o, dst) in out.iter_mut().enumerate().take(self.out_dim) {
            let row = &self.w[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.b[o];
            for (&wi, &xi) in row.iter().zip(x.iter()) {
                acc += wi * xi;
            }
            *dst = acc;
        }
    }

    #[inline]
    pub fn backward(
        &self,
        x: &[f32],
        dy: &[f32],
        dw: &mut [f32],
        db: &mut [f32],
        dx: &mut [f32],
    ) {
        dx.fill(0.0);
        for (o, &dyo) in dy.iter().enumerate().take(self.out_dim) {
            db[o] += dyo;
            let base = o * self.in_dim;
            let w_row = &self.w[base..base + self.in_dim];
            let dw_row = &mut dw[base..base + self.in_dim];
            for i in 0..self.in_dim {
                dw_row[i] += dyo * x[i];
                dx[i] += dyo * w_row[i];
            }
        }
    }

    pub fn copy_to(&self, dst: &mut Vec<f32>) {
        dst.extend_from_slice(&self.w);
        dst.extend_from_slice(&self.b);
    }

    pub fn load_from(&mut self, src: &[f32], cursor: &mut usize) -> bool {
        let wn = self.w.len();
        let bn = self.b.len();
        if *cursor + wn + bn > src.len() {
            return false;
        }
        self.w.copy_from_slice(&src[*cursor..*cursor + wn]);
        *cursor += wn;
        self.b.copy_from_slice(&src[*cursor..*cursor + bn]);
        *cursor += bn;
        true
    }
}

/// 1D Layer Normalization with learnable scale (`gamma`) and shift (`beta`).
#[derive(Debug, Clone)]
pub struct LayerNorm1D {
    pub dim: usize,
    pub gamma: Vec<f32>,
    pub beta: Vec<f32>,
}

impl LayerNorm1D {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            gamma: vec![1.0; dim],
            beta: vec![0.0; dim],
        }
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.dim * 2
    }

    /// Returns `(inv_std, mean)` needed for exact analytical backward pass.
    #[inline]
    pub fn forward(&self, x: &[f32], x_hat: &mut [f32], out: &mut [f32]) -> (f32, f32) {
        let n = self.dim as f32;
        let mean: f32 = x.iter().take(self.dim).sum::<f32>() / n;
        let mut var = 0.0_f32;
        for &xi in x.iter().take(self.dim) {
            let d = xi - mean;
            var += d * d;
        }
        let inv_std = 1.0 / (var / n + 1.0e-5).sqrt();
        for i in 0..self.dim {
            let xh = (x[i] - mean) * inv_std;
            x_hat[i] = xh;
            out[i] = self.gamma[i] * xh + self.beta[i];
        }
        (inv_std, mean)
    }

    #[inline]
    pub fn backward(
        &self,
        x_hat: &[f32],
        inv_std: f32,
        dy: &[f32],
        dgamma: &mut [f32],
        dbeta: &mut [f32],
        dx: &mut [f32],
    ) {
        let n = self.dim as f32;
        let mut sum_dyg = 0.0_f32;
        let mut sum_dyg_xh = 0.0_f32;
        for i in 0..self.dim {
            dgamma[i] += dy[i] * x_hat[i];
            dbeta[i] += dy[i];
            let dyg = dy[i] * self.gamma[i];
            sum_dyg += dyg;
            sum_dyg_xh += dyg * x_hat[i];
        }
        for i in 0..self.dim {
            let dyg = dy[i] * self.gamma[i];
            dx[i] = (inv_std / n) * (n * dyg - sum_dyg - x_hat[i] * sum_dyg_xh);
        }
    }

    pub fn copy_to(&self, dst: &mut Vec<f32>) {
        dst.extend_from_slice(&self.gamma);
        dst.extend_from_slice(&self.beta);
    }

    pub fn load_from(&mut self, src: &[f32], cursor: &mut usize) -> bool {
        if *cursor + self.dim * 2 > src.len() {
            return false;
        }
        self.gamma.copy_from_slice(&src[*cursor..*cursor + self.dim]);
        *cursor += self.dim;
        self.beta.copy_from_slice(&src[*cursor..*cursor + self.dim]);
        *cursor += self.dim;
        true
    }
}

/// First- and second-moment AdamW optimizer buffer.
#[derive(Debug, Clone)]
pub struct AdamWState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u32,
}

impl AdamWState {
    pub fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
            step: 0,
        }
    }

    pub fn step_params(&mut self, params: &mut [f32], grads: &[f32], lr: f32, weight_decay: f32) {
        self.step += 1;
        let b1 = 0.9_f32;
        let b2 = 0.999_f32;
        let eps = 1.0e-8_f32;
        let bc1 = 1.0 - b1.powi(self.step as i32);
        let bc2 = 1.0 - b2.powi(self.step as i32);
        let step_size = lr / bc1;

        for i in 0..params.len() {
            let g = grads[i].clamp(-5.0, 5.0);
            let m = b1 * self.m[i] + (1.0 - b1) * g;
            let v = b2 * self.v[i] + (1.0 - b2) * g * g;
            self.m[i] = m;
            self.v[i] = v;
            let denom = (v / bc2).sqrt() + eps;
            params[i] -= step_size * (m / denom) + lr * weight_decay * params[i];
        }
    }
}
